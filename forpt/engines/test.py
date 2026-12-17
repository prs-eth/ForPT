import os
import time
import zipfile
import numpy as np
from collections import OrderedDict
import torch
import torch.distributed as dist
import torch.utils.data

from .defaults import create_ddp_model
import forpt.utils.comm as comm
from forpt.datasets import build_dataset, collate_fn
from forpt.models import build_model
from forpt.utils.logger import get_root_logger
from forpt.utils.registry import Registry
from forpt.utils.misc import (
    AverageMeter,
    intersection_and_union_gpu,
    make_dirs,
)

import wandb

TESTERS = Registry("testers")


class TesterBase:
    def __init__(self, cfg, model=None, test_loader=None, verbose=False) -> None:
        torch.multiprocessing.set_sharing_strategy("file_system")
        self.logger = get_root_logger(
            log_file=os.path.join(cfg.save_path, "test.log"),
            file_mode="a" if cfg.resume else "w",
        )
        self.logger.info("=> Loading config ...")
        self.cfg = cfg
        self.verbose = verbose
        if self.verbose:
            self.logger.info(f"Save path: {cfg.save_path}")
            self.logger.info(f"Config:\n{cfg.pretty_text}")
        if model is None:
            self.logger.info("=> Building model ...")
            self.model = self.build_model()
        else:
            self.model = model
        if test_loader is None:
            self.logger.info("=> Building test dataset & dataloader ...")
            self.test_loader = self.build_test_loader()
        else:
            self.test_loader = test_loader

    def build_model(self):
        model = build_model(self.cfg.model)
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"Num params: {n_parameters}")
        model = create_ddp_model(
            model.cuda(),
            broadcast_buffers=False,
            find_unused_parameters=self.cfg.find_unused_parameters,
        )
        if os.path.isfile(self.cfg.weight):
            self.logger.info(f"Loading weight at: {self.cfg.weight}")
            checkpoint = torch.load(self.cfg.weight, weights_only=False)
            weight = OrderedDict()
            for key, value in checkpoint["state_dict"].items():
                if key.startswith("module."):
                    if comm.get_world_size() == 1:
                        key = key[7:]  # module.xxx.xxx -> xxx.xxx
                else:
                    if comm.get_world_size() > 1:
                        key = "module." + key  # xxx.xxx -> module.xxx.xxx
                weight[key] = value
            model.load_state_dict(weight, strict=True)
            self.logger.info(
                "=> Loaded weight '{}' (epoch {})".format(
                    self.cfg.weight, checkpoint["epoch"]
                )
            )
        else:
            raise RuntimeError("=> No checkpoint found at '{}'".format(self.cfg.weight))
        return model

    def build_test_loader(self):
        test_dataset = build_dataset(self.cfg.data.test)
        if comm.get_world_size() > 1:
            # Every sample is tested exactly once: DistributedSampler would pad the
            # dataset with duplicates to split it evenly across GPUs.
            test_sampler = list(
                range(comm.get_rank(), len(test_dataset), comm.get_world_size())
            )
        else:
            test_sampler = None
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.cfg.batch_size_test_per_gpu,
            shuffle=False,
            num_workers=self.cfg.batch_size_test_per_gpu,
            pin_memory=True,
            sampler=test_sampler,
            collate_fn=self.__class__.collate_fn,
        )
        return test_loader

    def test(self):
        raise NotImplementedError

    @staticmethod
    def collate_fn(batch):
        raise collate_fn(batch)


@TESTERS.register_module()
class SemSegSimpleTester(TesterBase):
    """Simple tester without fragment voting — single forward pass per sample,
    consistent with SemSegEvaluator used during training validation."""

    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        for i, input_dict in enumerate(self.test_loader):
            end = time.time()
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                output_dict = self.model(input_dict)
            output = output_dict["seg_logits"]
            pred = output.max(1)[1]
            segment = input_dict["segment"]
            if "inverse" in input_dict.keys():
                assert "origin_segment" in input_dict.keys()
                pred = pred[input_dict["inverse"]]
                segment = input_dict["origin_segment"]
            intersection, union, target = intersection_and_union_gpu(
                pred,
                segment,
                self.cfg.data.num_classes,
                self.cfg.data.ignore_index,
            )
            # GPUs may test different numbers of scenes, so the counts are summed
            # across GPUs once, after the loop; the progress shows this GPU's scenes.
            intersection, union, target = (
                intersection.cpu().numpy(),
                union.cpu().numpy(),
                target.cpu().numpy(),
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = np.mean(iou_class[mask])
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_iou = np.mean(intersection_meter.sum / (union_meter.sum + 1e-10))
            m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - end)
            logger.info(
                "Test: [{iter}/{max_iter}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    iter=i + 1,
                    max_iter=len(self.test_loader),
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

        sums = np.stack([intersection_meter.sum, union_meter.sum, target_meter.sum])
        if comm.get_world_size() > 1:
            sums = torch.from_numpy(sums).cuda()
            dist.all_reduce(sums)
            sums = sums.cpu().numpy()
        intersection_sum, union_sum, target_sum = sums
        iou_class = intersection_sum / (union_sum + 1e-10)
        accuracy_class = intersection_sum / (target_sum + 1e-10)
        mIoU = np.mean(iou_class)
        mAcc = np.mean(accuracy_class)
        allAcc = sum(intersection_sum) / (sum(target_sum) + 1e-10)

        logger.info(
            "Test result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                mIoU, mAcc, allAcc
            )
        )
        for i in range(self.cfg.data.num_classes):
            logger.info(
                "Class_{idx}-{name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                    idx=i,
                    name=self.cfg.data.names[i],
                    iou=iou_class[i],
                    accuracy=accuracy_class[i],
                )
            )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        # wandb runs only when testing at the end of training, not with tools/test.py
        if self.cfg.enable_wandb and comm.is_main_process() and wandb.run is not None:
            log_dict = {
                "test/mIoU": mIoU,
                "test/mAcc": mAcc,
                "test/allAcc": allAcc,
            }
            for i in range(self.cfg.data.num_classes):
                log_dict[f"test/cls_{i}-{self.cfg.data.names[i]} IoU"] = iou_class[i]
            wandb.log(
                log_dict,
                step=wandb.run.step,
            )

    @staticmethod
    def collate_fn(batch):
        return collate_fn(batch)


@TESTERS.register_module()
class ClsTesterSubmit(TesterBase):
    """Run classification inference on unlabeled test data and write a submission CSV."""

    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Inference (Submit) >>>>>>>>>>>>>>>>")
        batch_time = AverageMeter()
        self.model.eval()

        class_names = self.cfg.data.names  # list indexed by class id

        predictions = []  # list of (tree_id, pred_class_name)

        for i, input_dict in enumerate(self.test_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            end = time.time()
            with torch.no_grad():
                output_dict = self.model(input_dict)
            preds = output_dict["cls_logits"].max(1)[1].cpu().numpy()
            batch_time.update(time.time() - end)

            # one tree ID per sample of the batch
            for tree_id, pred in zip(input_dict["tree_id"].tolist(), preds):
                predictions.append((tree_id, class_names[pred]))

            logger.info(
                "Test: [{}/{}] Batch {batch_time.val:.3f} ({batch_time.avg:.3f})".format(
                    i + 1, len(self.test_loader), batch_time=batch_time
                )
            )

        # Gather predictions from all ranks before writing
        if comm.get_world_size() > 1:
            all_predictions = comm.all_gather(predictions)
            predictions = [item for rank_preds in all_predictions for item in rank_preds]

        if not comm.is_main_process():
            return

        # Sort by treeID (numeric suffix of filename, e.g. test_00069 -> 69)
        predictions.sort(key=lambda x: int(x[0]))

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        csv_path = os.path.join(save_path, "predictions_test.csv")
        with open(csv_path, "w") as f:
            f.write("treeID,predicted_species\n")
            for tree_id, pred_name in predictions:
                f.write(f"{tree_id},{pred_name}\n")

        zip_path = os.path.join(save_path, "predictions_test.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, "predictions_test.csv")

        logger.info(f"Submission saved to {zip_path} ({len(predictions)} samples)")
        logger.info("<<<<<<<<<<<<<<<<< End Inference <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return collate_fn(batch)


@TESTERS.register_module()
class RegTesterSubmit(TesterBase):
    """Run regression inference on unlabeled test data and write a Codabench submission CSV."""

    def test(self):
        import math

        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Regression Evaluation (Submit) >>>>>>>>>>>>>>>>")
        batch_time = AverageMeter()
        self.model.eval()

        sum_sq_err = torch.zeros(1, device="cuda")
        sum_abs_err = torch.zeros(1, device="cuda")
        sum_err = torch.zeros(1, device="cuda")
        sum_y = torch.zeros(1, device="cuda")
        sum_y2 = torch.zeros(1, device="cuda")
        count = torch.zeros(1, device="cuda")

        dataset = self.test_loader.dataset
        predictions = []  # list of (sample_id, predicted_age)

        # The hidden Codabench test set has no reference ages (NaN, or one constant
        # placeholder), so metrics and the scatter plot are only computed when the
        # split carries real reference ages (e.g. val).
        targets_np = np.array([item[1] for item in dataset.data_list], dtype=np.float64)
        has_reference = (
            targets_np.size > 0
            and np.isfinite(targets_np).all()
            and np.unique(targets_np).size > 1
        )

        for i, input_dict in enumerate(self.test_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            end = time.time()
            with torch.no_grad():
                output_dict = self.model(input_dict)

            target = input_dict["regression"].reshape(-1).float()
            preds = output_dict["reg_logits"].reshape(-1).float()
            err = preds - target

            sum_sq_err += torch.sum(err ** 2)
            sum_abs_err += torch.sum(torch.abs(err))
            sum_err += torch.sum(err)
            sum_y += torch.sum(target)
            sum_y2 += torch.sum(target ** 2)
            count += target.numel()

            data_names = input_dict["data_name"]  # list of strings from collate_fn
            species = input_dict.get("species", [""] * len(data_names))
            for sample_id, pred, tgt, sp in zip(
                data_names, preds.cpu().numpy(), target.cpu().numpy(), species
            ):
                predictions.append((sample_id, float(pred), float(tgt), sp))

            batch_time.update(time.time() - end)
            progress = "Test: [{}/{}] Batch {batch_time.val:.3f} ({batch_time.avg:.3f})".format(
                i + 1, len(self.test_loader), batch_time=batch_time
            )
            if has_reference:
                progress += " MAE {:.4f}".format((sum_abs_err / count).item())
            logger.info(progress)

        if comm.get_world_size() > 1:
            dist.all_reduce(sum_sq_err)
            dist.all_reduce(sum_abs_err)
            dist.all_reduce(sum_err)
            dist.all_reduce(sum_y)
            dist.all_reduce(sum_y2)
            dist.all_reduce(count)
            all_predictions = comm.all_gather(predictions)
            # each sample is tested on exactly one GPU; keyed by sample_id as a safeguard
            merged = {}
            for rank_preds in all_predictions:
                for sample_id, pred, tgt, sp in rank_preds:
                    merged.setdefault(sample_id, (pred, tgt, sp))
            # rows in the order of the metadata CSV, as on a single GPU
            order = [item[2] for item in dataset.data_list]  # sampleIDs
            predictions = [(sid, *merged[sid]) for sid in order if sid in merged]

        n = count.item()
        mse = (sum_sq_err / count).item() if n > 0 else float("nan")
        rmse = math.sqrt(mse) if not math.isnan(mse) else float("nan")
        mae = (sum_abs_err / count).item() if n > 0 else float("nan")
        mbe = (sum_err / count).item() if n > 0 else float("nan")
        ss_res = sum_sq_err.item()
        ss_tot = (sum_y2 - (sum_y ** 2) / count).item() if n > 0 else float("nan")
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

        if comm.is_main_process() and not has_reference:
            logger.info(
                "Reference ages look like placeholders; skipping metrics. "
                "Submit predictions_test.zip to Codabench for scoring."
            )
        elif comm.is_main_process():
            logger.info(
                "Test result: MSE: {:.4f}, RMSE: {:.4f}, MAE: {:.4f}, MBE: {:.4f}, R2: {:.4f}".format(
                    mse, rmse, mae, mbe, r2
                )
            )
            if self.cfg.enable_wandb and wandb.run is not None:
                wandb.log(
                    {
                        "test/MSE": mse,
                        "test/RMSE": rmse,
                        "test/MAE": mae,
                        "test/MBE": mbe,
                        "test/R2": r2,
                    }
                )

        if not comm.is_main_process():
            return

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        csv_path = os.path.join(save_path, "predictions_test.csv")
        with open(csv_path, "w") as f:
            f.write("sampleID,age_pred\n")
            for sample_id, age_pred, _, _ in predictions:
                f.write(f"{sample_id},{age_pred}\n")

        zip_path = os.path.join(save_path, "predictions_test.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, "predictions_test.csv")

        logger.info(f"Submission saved to {zip_path} ({len(predictions)} samples)")

        # Scatter plot of predicted vs reference age, coloured by species.
        if has_reference:
            plot_path = self.plot_pred_vs_ref(predictions, rmse, mbe, r2, save_path)
            logger.info(f"Scatter plot saved to: {plot_path}")
            if self.cfg.enable_wandb and wandb.run is not None:
                wandb.log({"test/pred_vs_ref": wandb.Image(plot_path)})

        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def plot_pred_vs_ref(predictions, rmse, mbe, r2, save_path):
        """Scatter of predicted vs reference age with a dashed 1:1 line, coloured by species.

        predictions: list of (sample_id, pred, target, species).
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sample_ids = np.array([sid for sid, _, _, _ in predictions])
        preds = np.array([p for _, p, _, _ in predictions], dtype=np.float64)
        targets = np.array([t for _, _, t, _ in predictions], dtype=np.float64)
        species_arr = np.array([str(s) for _, _, _, s in predictions])

        # save raw values so plots for all benchmarked methods can be regenerated later
        np.savez(
            os.path.join(save_path, "pred_vs_ref.npz"),
            sample_ids=sample_ids,
            preds=preds,
            targets=targets,
            species=species_arr,
        )

        # display name and colour per raw species label in the CSV
        species_style = {
            "pine": ("Pinus sylvestris", "#e08a3c"),
            "spruce": ("Picea abies", "#5aa2dd"),
        }

        fig, ax = plt.subplots(figsize=(6, 6))
        plotted = set()
        for key, (label, color) in species_style.items():
            mask = species_arr == key
            if not mask.any():
                continue
            ax.scatter(
                targets[mask], preds[mask], s=28, c=color, alpha=0.75,
                edgecolors="none", label=label,
            )
            plotted.add(key)
        # anything without a known species label -> neutral grey, unlabeled
        other = ~np.isin(species_arr, list(plotted))
        if other.any():
            ax.scatter(
                targets[other], preds[other], s=28, c="#999999", alpha=0.6,
                edgecolors="none",
            )

        lim_max = max(targets.max(), preds.max()) * 1.05 if targets.size > 0 else 1.0
        ax.plot([0, lim_max], [0, lim_max], "k--", linewidth=1)
        ax.set_xlim(0, lim_max)
        ax.set_ylim(0, lim_max)
        ax.set_aspect("equal")
        ax.set_xlabel("Reference Age (years)", fontsize=13)
        ax.set_ylabel("Predicted Age (years)", fontsize=13)
        ax.text(
            0.03, 0.97,
            "RMSE = {:.0f} years\nMD = {:.0f} years\n$R^2$ = {:.2f}".format(rmse, mbe, r2),
            transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left",
        )
        if plotted:
            leg = ax.legend(
                loc="upper left", bbox_to_anchor=(0.03, 0.80), frameon=False,
                fontsize=12, handletextpad=0.3,
            )
            for txt in leg.get_texts():
                txt.set_fontstyle("italic")
        fig.tight_layout()
        plot_path = os.path.join(save_path, "pred_vs_ref_scatter.png")
        fig.savefig(plot_path, dpi=300)
        plt.close(fig)
        return plot_path

    @staticmethod
    def collate_fn(batch):
        return collate_fn(batch)


def _write_ply(path, fields):
    """Write a binary little-endian ply with one vertex property per field."""
    ply_types = {np.dtype("float32"): "float", np.dtype("int32"): "int"}
    num_points = len(next(iter(fields.values())))
    data = np.empty(num_points, dtype=[(k, v.dtype.newbyteorder("<")) for k, v in fields.items()])
    for k, v in fields.items():
        data[k] = v
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {num_points}"]
    header += [f"property {ply_types[v.dtype]} {k}" for k, v in fields.items()]
    header += ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(data.tobytes())


def evaluate_instance_segmentation(model, dataset, step, logger, save_path=None, eval_file=None):
    """Segment every scene of ``dataset`` with ``model.inference`` and score it.

    Scenes are split over the ranks and the statistics gathered, so every
    rank returns the same metrics; the per-scene results of all ranks are
    logged once the statistics are gathered. With ``save_path``, every scene is also
    written to ``<save_path>/<scene>.ply`` (points, predictions, per-point
    instance score and ground truth). With ``eval_file``, the overall and
    per-scene metrics are written to that text file.
    """
    from forpt.metrics.instance import scene_statistics, summarize

    net = model.module if hasattr(model, "module") else model
    model.eval()
    if save_path is not None:
        make_dirs(save_path)
    stats = []
    indices = range(comm.get_rank(), len(dataset), comm.get_world_size())
    for idx in indices:
        data = dataset.prepare_test_data(idx)
        name = data["name"]
        coord = torch.as_tensor(data["coord"]).float().cuda()
        segment = np.asarray(data["segment"]).reshape(-1)
        instance = np.asarray(data["instance"]).reshape(-1)
        start = time.time()
        result = net.inference(coord, step)
        torch.cuda.empty_cache()
        stat = scene_statistics(
            result["semantic"], result["instance"], result["instance_scores"], segment, instance
        )
        stats.append((name, stat, len(coord), time.time() - start))
        if save_path is not None:
            coord_np = coord.cpu().numpy().astype(np.float32)
            _write_ply(
                os.path.join(save_path, f"{name}.ply"),
                dict(
                    x=coord_np[:, 0],
                    y=coord_np[:, 1],
                    z=coord_np[:, 2],
                    semantic_pred=result["semantic"].astype(np.int32),
                    instance_pred=result["instance"].astype(np.int32),
                    score=result["point_scores"].astype(np.float32),
                    semantic_gt=segment.astype(np.int32),
                    instance_gt=instance.astype(np.int32),
                ),
            )
    stats = sorted(sum(comm.all_gather(stats), []), key=lambda s: s[0])
    per_scene = []
    for n, (name, stat, num_points, seconds) in enumerate(stats):
        m = summarize([stat])
        per_scene.append((name, num_points, m))
        logger.info(
            "[{}/{}] {} ({} points, {:.1f}s): mIoU {:.4f} F1 {:.4f} "
            "Precision {:.4f} Recall {:.4f} mAP50 {:.4f}".format(
                n + 1, len(stats), name, num_points, seconds,
                m["mIoU"], m["F1"], m["Precision"], m["Recall"], m["mAP50"],
            )
        )
    metrics = summarize([s[1] for s in stats])
    if eval_file is not None and comm.is_main_process():
        _write_evaluation(eval_file, metrics, per_scene, step)
        logger.info(f"Metrics saved to {eval_file}")
    return metrics


def _write_evaluation(path, metrics, per_scene, step):
    """Write the overall metrics and a table of per-scene metrics."""
    make_dirs(os.path.dirname(path))
    keys = list(metrics)
    width = max(len(name) for name, _, _ in per_scene)
    with open(path, "w") as f:
        f.write(f"Instance segmentation: {len(per_scene)} scenes, cylinder step {step} m\n\n")
        f.write("Overall\n")
        for k in keys:
            f.write(f"  {k:<12} {metrics[k]:.4f}\n")
        f.write("\nPer scene\n")
        f.write(f"{'scene':<{width}} {'points':>9} " + " ".join(f"{k:>10}" for k in keys) + "\n")
        for name, num_points, m in per_scene:
            f.write(f"{name:<{width}} {num_points:>9} " + " ".join(f"{m[k]:>10.4f}" for k in keys) + "\n")


@TESTERS.register_module()
class InsSegTester(TesterBase):
    """Tree instance segmentation of whole plots with sliding cylinders.

    Settings read from ``cfg.test``:
        step (float): distance between neighbouring cylinder centres.
        save_pred (bool): save a ply per plot under ``<save_path>/result``.
    """

    def __init__(self, cfg, model=None, test_loader=None, verbose=False):
        self.step = cfg.test.get("step", 4.0)
        self.save_pred = cfg.test.get("save_pred", True)
        super().__init__(cfg, model, test_loader, verbose)

    def build_test_loader(self):
        # Plots are read one at a time from the dataset, see test().
        return None

    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Instance Segmentation Test >>>>>>>>>>>>>>>>")
        dataset = build_dataset(self.cfg.data.test)
        save_path = os.path.join(self.cfg.save_path, "result") if self.save_pred else None
        eval_file = os.path.join(self.cfg.save_path, "evaluation_test.txt")
        metrics = evaluate_instance_segmentation(self.model, dataset, self.step, logger, save_path, eval_file)
        logger.info("Test result: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
        logger.info("<<<<<<<<<<<<<<<<< End Instance Segmentation Test <<<<<<<<<<<<<<<<<")
        if self.cfg.enable_wandb and comm.is_main_process() and wandb.run is not None:
            wandb.log({f"test/{k}": v for k, v in metrics.items()}, step=wandb.run.step)
        return metrics

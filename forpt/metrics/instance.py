"""Tree instance and semantic segmentation metrics.

Semantic labels are ground (0), wood (1) and leaf (2); -1 marks unlabeled
predictions. Instance metrics are computed for trees (wood + leaf) on the
points that are tree in the ground truth or in the prediction:

* MUCov: mean over ground-truth trees of the best IoU with a prediction.
* Precision / Recall / F1: a predicted tree is a true positive when its best
  IoU with a ground-truth tree is at least 0.5.
* mAP25 / mAP50 / mAP: COCO-style average precision (101-point
  interpolation) at IoU 0.25, 0.5 and averaged over 0.5:0.05:0.95.

The semantic IoU, MUCov, Precision, Recall and F1 follow the evaluation of
ForestFormer3D exactly. mAP25 / mAP50 / mAP are not part of it: we add them,
as is standard in 3D instance segmentation, and encourage reporting them for
tree instance segmentation too.

Usage: compute ``scene_statistics`` for every plot and pass the list to
``summarize``.
"""

import numpy as np

# Classes after shifting labels by one: 0 unlabeled, 1 ground, 2 wood, 3 leaf.
_NUM_SEM = 4
_SEM_CLASSES = [1, 2, 3]
_TREE = 2  # stuff/thing class of trees after collapsing wood and leaf


def _collapse(sem):
    """0 unlabeled -> 0, ground -> 1, wood/leaf -> 2."""
    return np.where(sem >= 2, _TREE, sem)


def _group_instances(instance, sem):
    """Ids, point counts and majority class of every instance (-1 skipped)."""
    ids, inverse, counts = np.unique(instance, return_inverse=True, return_counts=True)
    class_counts = np.zeros((len(ids), 3), dtype=np.int64)
    np.add.at(class_counts, (inverse, sem), 1)
    # argmax returns the smallest class on ties, like scipy.stats.mode
    classes = class_counts.argmax(1)
    valid = ids != -1
    return ids, inverse, counts, classes, valid


def scene_statistics(sem_pred, ins_pred, ins_scores, sem_gt, ins_gt):
    """Per-plot statistics.

    Args:
        sem_pred (N,): predicted semantic labels (-1 for unlabeled).
        ins_pred (N,): predicted instance ids, 0..K-1 or -1.
        ins_scores (K,): confidence of every predicted instance.
        sem_gt (N,): ground-truth semantic labels.
        ins_gt (N,): ground-truth instance ids.
    """
    sem_pred = np.asarray(sem_pred).astype(np.int64) + 1
    sem_gt = np.asarray(sem_gt).astype(np.int64) + 1
    ins_pred = np.asarray(ins_pred).astype(np.int64)
    ins_gt = np.asarray(ins_gt).astype(np.int64)

    stats = dict(
        sem_gt=np.bincount(sem_gt, minlength=_NUM_SEM)[:_NUM_SEM].astype(float),
        sem_pred=np.bincount(sem_pred, minlength=_NUM_SEM)[:_NUM_SEM].astype(float),
        sem_tp=np.bincount(sem_gt[sem_gt == sem_pred], minlength=_NUM_SEM)[
            :_NUM_SEM
        ].astype(float),
    )

    # The k-th score belongs to the k-th smallest predicted instance id.
    ins_scores = np.asarray(ins_scores, dtype=float)
    full_ids = np.unique(ins_pred)
    full_ids = full_ids[full_ids >= 0]
    score_by_id = (
        dict(zip(full_ids.tolist(), ins_scores.tolist()))
        if len(ins_scores) >= len(full_ids)
        else {}
    )

    # Instance metrics on points that are trees in the gt or the prediction.
    tree = (sem_gt >= 2) | (sem_pred >= 2)
    pred_sem, gt_sem = _collapse(sem_pred[tree]), _collapse(sem_gt[tree])
    ins_pred, ins_gt = ins_pred[tree], ins_gt[tree]

    p_ids, p_inv, p_counts, p_cls, p_valid = _group_instances(ins_pred, pred_sem)
    g_ids, g_inv, g_counts, g_cls, g_valid = _group_instances(ins_gt, gt_sem)
    p_sel = np.where(p_valid & (p_cls == _TREE))[0]
    g_sel = np.where(g_valid & (g_cls == _TREE))[0]

    scores = np.array([score_by_id.get(i, 0.0) for i in p_ids[p_sel].tolist()], dtype=np.float32)

    # IoU matrix between predicted and ground-truth trees.
    p_row = np.full(len(p_ids), -1)
    p_row[p_sel] = np.arange(len(p_sel))
    g_col = np.full(len(g_ids), -1)
    g_col[g_sel] = np.arange(len(g_sel))
    rows, cols = p_row[p_inv], g_col[g_inv]
    both = (rows >= 0) & (cols >= 0)
    inter = np.zeros((len(p_sel), len(g_sel)))
    np.add.at(inter, (rows[both], cols[both]), 1)
    union = p_counts[p_sel][:, None] + g_counts[g_sel][None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)

    if len(p_sel) and len(g_sel):
        mucov = iou.max(0).mean()
        best = iou.max(1)
    else:
        mucov = 0.0
        best = np.full(len(p_sel), -1.0)
    tp = best >= 0.5
    stats.update(
        num_gt=len(g_sel),
        num_pred=len(p_sel),
        tp=int(tp.sum()),
        iou_tp=float(best[tp].sum()),
        mucov=float(mucov),
        ap_entry=(scores, iou.astype(np.float32), len(g_sel)),
    )
    return stats


def _average_precision(entries, iou_thr):
    """COCO 101-point AP over all plots jointly."""
    total_gt = sum(e[2] for e in entries)
    if total_gt == 0:
        return 0.0
    preds = [(float(s), si, pi) for si, e in enumerate(entries) for pi, s in enumerate(e[0])]
    if not preds:
        return 0.0
    preds.sort(key=lambda x: -x[0])
    matched = [np.zeros(e[2], dtype=bool) for e in entries]
    tp = np.zeros(len(preds))
    for rank, (_, si, pi) in enumerate(preds):
        iou = entries[si][1]
        if iou.shape[1] == 0:
            continue
        ious = np.where(~matched[si], iou[pi], -1.0)
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr:
            tp[rank] = 1
            matched[si][j] = True
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1 - tp)
    recall = tp_cum / total_gt
    precision = tp_cum / (tp_cum + fp_cum + 1e-8)
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        p = precision[recall >= r]
        ap += float(p.max()) if len(p) else 0.0
    return ap / 101.0


def summarize(stats_list):
    """Aggregate ``scene_statistics`` of several plots."""
    sem_gt = sum(s["sem_gt"] for s in stats_list)
    sem_pred = sum(s["sem_pred"] for s in stats_list)
    sem_tp = sum(s["sem_tp"] for s in stats_list)
    present = [c for c in _SEM_CLASSES if sem_gt[c] > 0]
    iou = np.array(
        [
            sem_tp[c] / (sem_gt[c] + sem_pred[c] - sem_tp[c]) if sem_gt[c] > 0 else 0.0
            for c in range(_NUM_SEM)
        ]
    )

    num_gt = sum(s["num_gt"] for s in stats_list)
    num_pred = sum(s["num_pred"] for s in stats_list)
    tp = sum(s["tp"] for s in stats_list)
    precision = tp / num_pred if num_pred else 0.0
    recall = tp / num_gt if (num_pred and num_gt) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    entries = [s["ap_entry"] for s in stats_list]
    return dict(
        oAcc=float(sem_tp.sum() / sem_pred.sum()),
        mAcc=float(np.mean(sem_tp[present] / sem_gt[present])),
        mIoU=float(np.mean(iou[present])),
        IoU_ground=float(iou[1]),
        IoU_wood=float(iou[2]),
        IoU_leaf=float(iou[3]),
        MUCov=float(np.mean([s["mucov"] for s in stats_list])),
        Precision=float(precision),
        Recall=float(recall),
        F1=float(f1),
        SQ=float(sum(s["iou_tp"] for s in stats_list) / tp) if tp else 0.0,
        mAP25=_average_precision(entries, 0.25),
        mAP50=_average_precision(entries, 0.5),
        mAP=float(
            np.mean([_average_precision(entries, t) for t in np.arange(0.5, 1.0, 0.05)])
        ),
    )

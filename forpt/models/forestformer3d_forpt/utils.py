import numpy as np
import torch
from torch_scatter import scatter_add, scatter_mean


def voxelize(coord, voxel_size):
    """Quantize one point cloud into voxels and build the input features.

    The grid is anchored at the minimum corner of the cloud. The input
    feature of a point is its xy offset to the centre of the cloud's xy
    bounding box plus its absolute z; voxel features are the average over
    the points falling into the voxel.

    Returns:
        grid_coord (V, 3) int: voxel coordinates.
        feat (V, 3) float: voxel features.
        inverse (N,) long: voxel index of every point.
    """
    # floor(x / s), not floor division: they differ on cell borders
    grid_coord = torch.floor((coord - coord.min(0)[0]) / voxel_size).int()
    xy = coord[:, :2]
    xy_center = (xy.min(0)[0] + xy.max(0)[0]) / 2
    feat = torch.cat([xy - xy_center, coord[:, 2:3]], dim=1)
    grid_coord, inverse = torch.unique(grid_coord, dim=0, return_inverse=True)
    feat = scatter_mean(feat, inverse, dim=0, dim_size=grid_coord.shape[0])
    return grid_coord, feat, inverse


def grid_sample_mean(coord, index, grid_size):
    """Downsample a point cloud to the mean point of each grid cell.

    Returns the averaged coordinates, one original index per cell and the
    cell index of every input point.
    """
    grid = torch.floor(coord / grid_size).to(torch.int32)
    _, inverse = torch.unique(grid, return_inverse=True, dim=0)
    num_cells = int(inverse.max()) + 1
    mean_coord = scatter_mean(coord, inverse, dim=0, dim_size=num_cells)
    cell_index = torch.full((num_cells,), -1, device=index.device, dtype=index.dtype)
    cell_index.index_copy_(0, inverse, index)
    return mean_coord, cell_index, inverse


def majority_instance_per_voxel(instance, inverse):
    """Most frequent instance id of every voxel, -1 for background.

    Background points (-1) vote as a class of their own, so a voxel is
    background when most of its points are background. Instance ids are
    re-indexed to 0..K-1 in sorted order.
    """
    instance = instance.clone()
    background = None
    if torch.any(instance == -1):
        background = instance.max() + 1
        instance[instance == -1] = background
    instance = torch.unique(instance, return_inverse=True)[1]
    one_hot = torch.nn.functional.one_hot(instance).float()
    voxel = torch.unique(inverse, return_inverse=True)[1]
    labels = scatter_add(one_hot, voxel, dim=0).argmax(-1)
    if background is not None:
        labels[labels == background] = -1
    return labels


def voxel_semantic_masks(segment, inverse, num_classes):
    """One-hot (num_classes, V) mask of the majority class of every voxel."""
    one_hot = torch.nn.functional.one_hot(segment, num_classes=num_classes).float()
    majority = scatter_add(one_hot, inverse, dim=0).argmax(-1)
    return torch.nn.functional.one_hot(majority, num_classes=num_classes).float().T


def voxel_instance_masks(instance, inverse):
    """(K, V) bool masks: voxel belongs to instance k if most of its points do.

    Instance ids are expected to be 0..K-1, with -1 for background.
    """
    instance = instance.clone()
    if torch.any(instance == -1):
        instance[instance == -1] = instance.max() + 1
        one_hot = torch.nn.functional.one_hot(instance)[:, :-1]
    else:
        one_hot = torch.nn.functional.one_hot(instance)
    return scatter_mean(one_hot.T, inverse, dim=-1) > 0.5


def mask_matrix_nms(masks, labels, scores, kernel="linear", sigma=2.0):
    """Matrix NMS (SOLOv2) on flattened masks of shape (n, m).

    Adapted from mmdet. Returns the decayed scores sorted in descending
    order together with the matching labels, masks and input indices.
    """
    assert len(labels) == len(masks) == len(scores)
    if len(labels) == 0:
        return (
            scores.new_zeros(0),
            labels.new_zeros(0),
            masks.new_zeros(0, *masks.shape[-1:]),
            labels.new_zeros(0),
        )
    mask_area = masks.sum(1).float()
    scores, sort_inds = torch.sort(scores, descending=True)
    keep_inds = sort_inds
    masks = masks[sort_inds]
    mask_area = mask_area[sort_inds]
    labels = labels[sort_inds]

    num_masks = len(labels)
    flatten_masks = masks.reshape(num_masks, -1).float()
    inter_matrix = torch.mm(flatten_masks, flatten_masks.transpose(1, 0))
    expanded_mask_area = mask_area.expand(num_masks, num_masks)
    iou_matrix = (
        inter_matrix
        / (expanded_mask_area + expanded_mask_area.transpose(1, 0) - inter_matrix)
    ).triu(diagonal=1)
    expanded_labels = labels.expand(num_masks, num_masks)
    label_matrix = (expanded_labels == expanded_labels.transpose(1, 0)).triu(diagonal=1)

    compensate_iou, _ = (iou_matrix * label_matrix).max(0)
    compensate_iou = compensate_iou.expand(num_masks, num_masks).transpose(1, 0)
    decay_iou = iou_matrix * label_matrix
    if kernel == "gaussian":
        decay_matrix = torch.exp(-1 * sigma * (decay_iou**2))
        compensate_matrix = torch.exp(-1 * sigma * (compensate_iou**2))
        decay_coefficient, _ = (decay_matrix / compensate_matrix).min(0)
    elif kernel == "linear":
        decay_matrix = (1 - decay_iou) / (1 - compensate_iou)
        decay_coefficient, _ = decay_matrix.min(0)
    else:
        raise NotImplementedError(f"Unknown matrix NMS kernel {kernel}")
    scores = scores * decay_coefficient

    scores, sort_inds = torch.sort(scores, descending=True)
    keep_inds = keep_inds[sort_inds]
    return scores, labels[sort_inds], masks[sort_inds], keep_inds


def cylinder_centers(coord, step):
    """Centres of the xy grid of overlapping cylinders covering a scene."""
    x_min, x_max = coord[:, 0].min().item(), coord[:, 0].max().item()
    y_min, y_max = coord[:, 1].min().item(), coord[:, 1].max().item()
    centers = []
    x = x_min
    while x <= x_max:
        y = y_min
        while y <= y_max:
            centers.append((x, y))
            y += step
        x += step
    return centers


def merge_instances_by_score(num_points, masks, overlap_thr):
    """Greedy cross-window merge of candidate instances.

    Candidates are visited by descending score. A candidate is dropped when
    more than ``overlap_thr`` of its points are already claimed by a kept
    candidate; kept candidates write their id and score to all their points.

    Args:
        num_points (int): number of points of the scene.
        masks (list): (point indices, instance id, score) per candidate.

    Returns:
        labels (num_points,) int: instance id per point, -1 if none.
        scores (num_points,) float: score of the instance of each point.
    """
    labels = np.full(num_points, -1, dtype=int)
    scores = np.full(num_points, -1.0, dtype=float)
    taken = np.zeros(num_points, dtype=bool)
    for points, instance_id, score in sorted(masks, key=lambda m: -m[2]):
        if taken[points].mean() > overlap_thr:
            continue
        labels[points] = instance_id
        scores[points] = score
        taken[points] = True
    return labels, scores

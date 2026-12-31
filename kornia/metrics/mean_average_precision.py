# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from collections import Counter
from typing import Dict, List, Set, Tuple

import torch

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SAME_SIZE

from .mean_iou import mean_iou_bbox

# The most detection-object pairs per IoU matrix, to bound the memory of an image with thousands of boxes.
_MAX_IOU_PAIRS = 2**20


def _match_detections(
    pred_boxes: torch.Tensor,
    pred_labels: List[int],
    pred_counts: List[int],
    gt_boxes: torch.Tensor,
    gt_labels: List[int],
    gt_counts: List[int],
) -> Tuple[List[float], List[int]]:
    """Return, for each detection, its largest IoU with an object of its image and class, and that object's row.

    The boxes and labels are concatenated image by image, with the number of rows of each image in the counts. A
    detection without such an object gets a NaN overlap, which exceeds no threshold. Background (class 0) and boxes
    without a counterpart of their class in the image are left out of the IoU, so they are not validated either.
    """
    pred_rows: List[int] = []
    gt_rows: List[List[int]] = []
    max_ious: List[torch.Tensor] = []
    max_inds: List[torch.Tensor] = []
    pred_start = gt_start = 0
    for n_pred, n_gt in zip(pred_counts, gt_counts):
        pred_end, gt_end = pred_start + n_pred, gt_start + n_gt
        classes = (set(pred_labels[pred_start:pred_end]) & set(gt_labels[gt_start:gt_end])) - {0}
        if classes:
            image_rows = [i for i in range(pred_start, pred_end) if pred_labels[i] in classes]
            cols = [j for j in range(gt_start, gt_end) if gt_labels[j] in classes]
            objects = gt_boxes[cols]
            step = max(1, _MAX_IOU_PAIRS // len(cols))
            for k in range(0, len(image_rows), step):
                rows = image_rows[k : k + step]
                iou = mean_iou_bbox(pred_boxes[rows], objects)
                if len(classes) > 1:
                    row_labels = torch.tensor([pred_labels[i] for i in rows], device=iou.device)
                    col_labels = torch.tensor([gt_labels[j] for j in cols], device=iou.device)
                    iou = iou.masked_fill(row_labels[:, None] != col_labels, -1.0)
                max_iou, ind = iou.max(1)
                max_ious.append(max_iou)
                max_inds.append(ind)
                pred_rows += rows
                gt_rows += [cols] * len(rows)
        pred_start, gt_start = pred_end, gt_end

    overlaps = [float("nan")] * len(pred_labels)
    matched_objects = [-1] * len(pred_labels)
    if max_ious:
        for i, cols, overlap, j in zip(pred_rows, gt_rows, torch.cat(max_ious).tolist(), torch.cat(max_inds).tolist()):
            overlaps[i] = overlap
            matched_objects[i] = cols[j]
    return overlaps, matched_objects


def mean_average_precision(
    pred_boxes: List[torch.Tensor],
    pred_labels: List[torch.Tensor],
    pred_scores: List[torch.Tensor],
    gt_boxes: List[torch.Tensor],
    gt_labels: List[torch.Tensor],
    n_classes: int,
    threshold: float = 0.5,
) -> Tuple[torch.Tensor, Dict[int, float]]:
    """Compute the PASCAL VOC mean average precision (mAP) of detections over a set of images.

    ``mAP, ap = mean_average_precision(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, n_classes)`` takes
    one tensor per image in each list. It returns the mean over the scored classes of their 11-point interpolated AP
    as a 0-d tensor, and a dict of the per-class APs. Both are fractions in :math:`[0, 1]`, or ``-1.0`` where there
    is no object to score.

    Convention:
        - The call raises when the five lists differ in length, when the boxes, labels and scores of an image differ
          in their number of rows, or when a label lies outside ``[0, n_classes)`` or is not a whole number: a
          floating-point label such as ``1.0`` counts as class 1, and ``1.5`` raises. Boxes are exclusive ``xyxy``,
          the default format of :func:`~kornia.metrics.mean_iou_bbox`, which computes the overlaps.
        - Class 0 is background: its objects and detections are never scored, and ``n_classes`` counts it, so the
          classes ``1`` to ``n_classes - 1`` are scored.
        - The detections of a class are ranked by score over all images at once, so the AP is not a mean of
          per-image APs. In that order, a detection takes the object of its image and class that it overlaps most;
          it is a true positive when that IoU is strictly greater than ``threshold`` and the object is not taken
          yet, and a false positive otherwise. A class with objects and no detection has AP 0.
        - A class without objects in any image has no AP: its entry is ``-1.0`` and it stays out of the mean, so
          neither a larger ``n_classes`` nor detections of such a class change the mAP. Without any foreground
          object the mAP is ``-1.0`` too.
        - The AP is the 11-point interpolated AP of PASCAL VOC2007: the mean, over the recall levels
          ``0, 0.1, ..., 1``, of the highest precision at a recall of at least that level.
        - The mAP takes the floating dtype of the boxes: integer boxes count as float32, and predicted and
          ground-truth boxes of different dtypes give the promotion of those two floating dtypes (float32 when one
          set is integer and the other float16). :ref:`Losses and metrics <losses-metrics-conventions>` compares the
          match rule with the VOC devkit and COCO.
        - Matching IoUs, detection counts, precision and recall use at least float32 before each class's AP is rounded
          to the output dtype. Rounding before the threshold comparisons can change the match or recall decision.

    Args:
        pred_boxes: per-image predicted boxes, each with shape ``(N, 4)``.
        pred_labels: per-image predicted class labels, each with shape ``(N,)``.
        pred_scores: per-image confidence scores, each with shape ``(N,)``.
        gt_boxes: per-image ground-truth boxes, each with shape ``(M, 4)``.
        gt_labels: per-image ground-truth class labels, each with shape ``(M,)``.
        n_classes: the number of classes, background (class 0) included.
        threshold: the IoU a detection must exceed to be a true positive.

    Returns:
        the mAP and a dict mapping each foreground class id, 1 to ``n_classes - 1``, to its AP.

    See Also:
        - :func:`~kornia.metrics.mean_iou_bbox`: the pairwise box IoU the matching uses, as a matrix.

    Examples:
        >>> boxes, labels, scores = torch.tensor([[100, 50, 150, 100.]]), torch.tensor([1]), torch.tensor([.7])
        >>> gt_boxes, gt_labels = torch.tensor([[100, 50, 150, 100.]]), torch.tensor([1])
        >>> mean_average_precision([boxes], [labels], [scores], [gt_boxes], [gt_labels], 2)
        (tensor(1.), {1: 1.0})

    Reference:
        Adapted from https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection/blob/master/utils.py#L271.

    """
    # these are all lists of tensors of the same length, i.e. number of images
    KORNIA_CHECK(
        len(pred_boxes) == len(pred_labels) == len(pred_scores) == len(gt_boxes) == len(gt_labels),
        "The five per-image lists must have the same length. Got: "
        f"pred_boxes {len(pred_boxes)}, pred_labels {len(pred_labels)}, pred_scores {len(pred_scores)}, "
        f"gt_boxes {len(gt_boxes)}, gt_labels {len(gt_labels)}",
    )

    if len(pred_boxes) == 0:
        return torch.tensor(-1.0), dict.fromkeys(range(1, n_classes), -1.0)

    # Store all (true) objects in a single continuous torch.Tensor, image by image.
    # The counts are checked per image: totals that agree can still pair the rows of one image with another's.
    for i, (boxes, labels) in enumerate(zip(gt_boxes, gt_labels)):
        KORNIA_CHECK_SAME_SIZE(
            boxes, labels, msg=f"gt_boxes and gt_labels must have one row per object in every image (image {i})."
        )
    # (n_objects), n_objects is the total no. of objects across all images
    _gt_boxes = torch.cat(gt_boxes, 0)  # (n_objects, 4)
    _gt_labels = torch.cat(gt_labels, 0)  # (n_objects)

    # Store all detections in a single continuous torch.Tensor, image by image
    for i, (boxes, labels, scores) in enumerate(zip(pred_boxes, pred_labels, pred_scores)):
        for name, other in (("pred_labels", labels), ("pred_scores", scores)):
            KORNIA_CHECK_SAME_SIZE(
                boxes, other, msg=f"pred_boxes and {name} must have one row per detection in every image (image {i})."
            )
    _pred_boxes = torch.cat(pred_boxes, 0)  # (n_detections, 4)
    _pred_labels = torch.cat(pred_labels, 0)  # (n_detections)
    _pred_scores = torch.cat(pred_scores, 0)  # (n_detections)

    # The precisions need a floating dtype. Integer boxes count as float32, as mean_iou_bbox computes their overlaps,
    # and the two sets meet in their promoted dtype: integer and float16 boxes give float32, not float16.
    ap_dtype = torch.promote_types(
        _pred_boxes.dtype if _pred_boxes.is_floating_point() else torch.float32,
        _gt_boxes.dtype if _gt_boxes.is_floating_point() else torch.float32,
    )
    # Recall comparisons are discrete decisions: bfloat16 rounds 512/513 to 1 and incorrectly gives a missed
    # object full recall. Keep counts and their ratios in at least float32, rounding only the final class AP.
    statistics_dtype = torch.promote_types(ap_dtype, torch.float32)
    # mean_iou_bbox returns the promoted box dtype. Widen half-precision boxes once so a true overlap just above
    # the matching threshold cannot round down to it before the strict comparison.
    if ap_dtype in (torch.float16, torch.bfloat16):
        _pred_boxes = _pred_boxes.float()
        _gt_boxes = _gt_boxes.float()

    # These data-dependent checks break the compiled graph; in a helper function they would also break it at each call.
    for name, labels in (("pred_labels", _pred_labels), ("gt_labels", _gt_labels)):
        KORNIA_CHECK(
            bool(((labels >= 0) & (labels < n_classes)).all()),
            lambda: f"{name} must satisfy 0 <= label < n_classes ({n_classes}).",  # noqa: B023 - called at once
        )
        if labels.is_floating_point():
            KORNIA_CHECK(bool((labels == labels.round()).all()), f"{name} must contain integer-valued labels.")

    # The labels are matched on the host: with a few boxes per image, masking and indexing tensors costs more than the
    # IoU. The boxes need no graph, as the APs depend on them only through comparisons.
    pred_label_list: List[int] = _pred_labels.tolist()
    gt_label_list: List[int] = _gt_labels.tolist()
    max_overlaps, matched_objects = _match_detections(
        _pred_boxes.detach(),
        pred_label_list,
        [labels.size(0) for labels in pred_labels],
        _gt_boxes.detach(),
        gt_label_list,
        [labels.size(0) for labels in gt_labels],
    )
    object_counts = Counter(gt_label_list)
    pred_inds_by_class: Dict[int, List[int]] = {}
    for i, label in enumerate(pred_label_list):
        pred_inds_by_class.setdefault(label, []).append(i)

    # Calculate APs for each class (except background)
    average_precisions = torch.zeros((n_classes - 1), device=_pred_boxes.device, dtype=ap_dtype)  # (n_classes - 1)
    for c in range(1, n_classes):
        n_class_objects = object_counts[c]

        if n_class_objects == 0:
            average_precisions[c - 1] = -1.0
            continue

        # Extract only detections with this class
        pred_class_inds = pred_inds_by_class.get(c)
        if pred_class_inds is None:
            continue
        pred_class_scores = _pred_scores[pred_class_inds]  # (n_class_detections)

        # Sort detections in decreasing order of confidence/scores
        sort_ind = torch.sort(pred_class_scores, dim=0, descending=True)[1]  # (n_class_detections)

        # In the order of decreasing scores, a detection is a true positive if it overlaps its object by more than the
        # threshold and no earlier detection took that object, and a false positive otherwise
        detected: Set[int] = set()
        is_match: List[bool] = []
        for i in sort_ind.tolist():
            d = pred_class_inds[i]
            matched = max_overlaps[d] > threshold and matched_objects[d] not in detected
            if matched:
                detected.add(matched_objects[d])
            is_match.append(matched)
        gt_positives = torch.tensor(is_match, dtype=statistics_dtype, device=_pred_boxes.device)
        false_positives = 1 - gt_positives

        # Compute cumulative precision and recall at each detection in the order of decreasing scores
        cumul_gt_positives = torch.cumsum(gt_positives, dim=0)  # (n_class_detections)
        cumul_false_positives = torch.cumsum(false_positives, dim=0)  # (n_class_detections)
        cumul_precision = cumul_gt_positives / (
            cumul_gt_positives + cumul_false_positives + 1e-10
        )  # (n_class_detections)
        cumul_recall = cumul_gt_positives / n_class_objects  # (n_class_detections)

        # Find the mean of the maximum of the precisions corresponding to recalls above the threshold 't'
        # Exact tenths, rounded once to the recall dtype. A float32 arange widened to float64 gives 0.10000000149...,
        # which a float64 recall of exactly 1/10 never reaches (#5083).
        recall_thresholds = cumul_recall.new_tensor([i / 10 for i in range(11)])  # (11)
        recalls_above_t = cumul_recall >= recall_thresholds[:, None]  # (11, n_class_detections)
        precisions = cumul_precision.masked_fill(~recalls_above_t, 0.0).max(1)[0]  # (11)
        average_precisions[c - 1] = precisions.mean()  # c is in [1, n_classes - 1]

    # Calculate Mean Average Precision (mAP)
    defined_precisions = average_precisions[average_precisions >= 0]
    mean_ap = defined_precisions.mean() if defined_precisions.numel() else average_precisions.new_tensor(-1.0)

    # Keep class-wise average precisions in a dictionary
    ap_dict = {c + 1: float(v) for c, v in enumerate(average_precisions.tolist())}

    return mean_ap, ap_dict

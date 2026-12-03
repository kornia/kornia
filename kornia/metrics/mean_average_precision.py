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

from typing import Dict, List, Tuple

import torch

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SAME_SIZE

from .mean_iou import mean_iou_bbox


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
        - Labels are compared as int64 class indices, so a class number cannot wrap or round to another label
          in a narrow integer or floating-point dtype.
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

    # Store all (true) objects in a single continuous torch.Tensor while keeping track of the image it is from.
    # The counts are checked per image: totals that agree can still pair the rows of one image with another's.
    gt_images = []
    for i, (boxes, labels) in enumerate(zip(gt_boxes, gt_labels)):
        KORNIA_CHECK_SAME_SIZE(
            boxes, labels, msg=f"gt_boxes and gt_labels must have one row per object in every image (image {i})."
        )
        gt_images.extend([i] * labels.size(0))
    # (n_objects), n_objects is the total no. of objects across all images
    _gt_boxes = torch.cat(gt_boxes, 0)  # (n_objects, 4)
    # Normalize each image before concatenating: cat(int64, bfloat16) would already round class 257 to 256.
    # Leave unsupported complex labels to the range comparisons, which reject them as before.
    _gt_labels = torch.cat([labels if labels.is_complex() else labels.long() for labels in gt_labels], 0)  # (n_objects)
    _gt_images = torch.tensor(gt_images, device=_gt_boxes.device, dtype=torch.long)

    # Store all detections in a single continuous torch.Tensor while keeping track of the image it is from
    pred_images = []
    for i, (boxes, labels, scores) in enumerate(zip(pred_boxes, pred_labels, pred_scores)):
        for name, other in (("pred_labels", labels), ("pred_scores", scores)):
            KORNIA_CHECK_SAME_SIZE(
                boxes, other, msg=f"pred_boxes and {name} must have one row per detection in every image (image {i})."
            )
        pred_images.extend([i] * labels.size(0))
    _pred_boxes = torch.cat(pred_boxes, 0)  # (n_detections, 4)
    _pred_labels = torch.cat([labels if labels.is_complex() else labels.long() for labels in pred_labels], 0)
    _pred_scores = torch.cat(pred_scores, 0)  # (n_detections)
    _pred_images = torch.tensor(pred_images, device=_pred_boxes.device, dtype=torch.long)  # (n_detections)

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

    # Python class ids and n_classes are cast to the tensor dtype by comparisons: 256 wraps to 0 in uint8, and
    # 257 rounds to 256 in bfloat16. Compare int64 indices instead, retaining the original floats for validation.
    # These data-dependent checks break the compiled graph; in a helper function they would also break it at each call.
    for name, originals, indices in (("pred_labels", pred_labels, _pred_labels), ("gt_labels", gt_labels, _gt_labels)):
        in_range = ((indices >= 0) & (indices < n_classes)).all()
        floating_labels = [labels for labels in originals if labels.is_floating_point()]
        values = torch.cat(floating_labels, 0) if floating_labels else None
        if values is not None:
            # A negative fraction can truncate to zero, and non-finite values have no valid integer conversion.
            in_range = in_range & ((values >= 0) & values.isfinite()).all()
        KORNIA_CHECK(
            bool(in_range),
            lambda: f"{name} must satisfy 0 <= label < n_classes ({n_classes}).",  # noqa: B023 - called at once
        )
        if values is not None:
            KORNIA_CHECK(bool((values == values.round()).all()), f"{name} must contain integer-valued labels.")

    # Calculate APs for each class (except background)
    average_precisions = torch.zeros((n_classes - 1), device=_pred_boxes.device, dtype=ap_dtype)  # (n_classes - 1)
    for c in range(1, n_classes):
        # Extract only objects with this class
        gt_class_images = _gt_images[_gt_labels == c]  # (n_class_objects)
        gt_class_boxes = _gt_boxes[_gt_labels == c]  # (n_class_objects, 4)

        if gt_class_images.size(0) == 0:
            average_precisions[c - 1] = -1.0
            continue

        # Keep track of which true objects with this class have already been 'detected'
        # (n_class_objects)
        gt_class_boxes_detected = torch.zeros(
            (gt_class_images.size(0)), dtype=torch.uint8, device=gt_class_images.device
        )

        # Extract only detections with this class
        pred_class_images = _pred_images[_pred_labels == c]  # (n_class_detections)
        pred_class_boxes = _pred_boxes[_pred_labels == c]  # (n_class_detections, 4)
        pred_class_scores = _pred_scores[_pred_labels == c]  # (n_class_detections)
        n_class_detections = pred_class_boxes.size(0)
        if n_class_detections == 0:
            continue

        # Sort detections in decreasing order of confidence/scores
        pred_class_scores, sort_ind = torch.sort(pred_class_scores, dim=0, descending=True)  # (n_class_detections)
        pred_class_images = pred_class_images[sort_ind]  # (n_class_detections)
        pred_class_boxes = pred_class_boxes[sort_ind]  # (n_class_detections, 4)

        # Ground truth was concatenated image by image, and the class mask preserves that order. Its image groups
        # are therefore contiguous slices. Record their bounds once instead of scanning every class object and
        # allocating a full class-sized index tensor for every detection, including detections in other images.
        gt_image_ids: List[int] = gt_class_images.tolist()
        image_ranges: Dict[int, Tuple[int, int]] = {}
        start = 0
        for end in range(1, len(gt_image_ids) + 1):
            if end == len(gt_image_ids) or gt_image_ids[end] != gt_image_ids[start]:
                image_ranges[gt_image_ids[start]] = (start, end)
                start = end
        pred_image_ids: List[int] = pred_class_images.tolist()

        # In the order of decreasing scores, check if true or false positive
        gt_positives = torch.zeros((n_class_detections,), dtype=statistics_dtype, device=pred_class_boxes.device)
        false_positives = torch.zeros((n_class_detections,), dtype=statistics_dtype, device=pred_class_boxes.device)
        for d, this_image in enumerate(pred_image_ids):
            this_detection_box = pred_class_boxes[d].unsqueeze(0)  # (1, 4)

            # If no such object in this image, then the detection is a false positive
            bounds = image_ranges.get(this_image)
            if bounds is None:
                false_positives[d] = 1
                continue
            start, end = bounds
            object_boxes = gt_class_boxes[start:end]  # (n_class_objects_in_img), a view

            # Find maximum overlap of this detection with objects in this image of this class
            overlaps = mean_iou_bbox(this_detection_box, object_boxes)  # (1, n_class_objects_in_img)
            max_overlap, ind = torch.max(overlaps.squeeze(0), dim=0)  # (), () - scalars

            # Convert the image-local index back to the class-level detected-object flags.
            original_ind = ind + start

            # If the maximum overlap is greater than the threshold of 0.5, it's a match
            if max_overlap.item() > threshold:
                # If this object has already not been detected, it's a true positive
                if gt_class_boxes_detected[original_ind] == 0:
                    gt_positives[d] = 1
                    gt_class_boxes_detected[original_ind] = 1  # this object has now been detected/accounted for
                # Otherwise, it's a false positive (since this object is already accounted for)
                else:
                    false_positives[d] = 1
            # Otherwise, the detection occurs in a different location than the actual object, and is a false positive
            else:
                false_positives[d] = 1

        # Compute cumulative precision and recall at each detection in the order of decreasing scores
        cumul_gt_positives = torch.cumsum(gt_positives, dim=0)  # (n_class_detections)
        cumul_false_positives = torch.cumsum(false_positives, dim=0)  # (n_class_detections)
        cumul_precision = cumul_gt_positives / (
            cumul_gt_positives + cumul_false_positives + 1e-10
        )  # (n_class_detections)
        cumul_recall = cumul_gt_positives / gt_class_images.size(0)  # (n_class_detections)

        # Find the mean of the maximum of the precisions corresponding to recalls above the threshold 't'
        # Exact tenths as Python floats: each comparison below casts them to the recall dtype. A float32 arange widened
        # to Python floats gives 0.10000000149..., which a float64 recall of exactly 1/10 never reaches (#5083).
        recall_thresholds = [i / 10 for i in range(11)]  # (11)
        precisions = torch.zeros((len(recall_thresholds)), device=_gt_boxes.device, dtype=statistics_dtype)  # (11)
        for i, t in enumerate(recall_thresholds):
            recalls_above_t = cumul_recall >= t
            if recalls_above_t.any():
                precisions[i] = cumul_precision[recalls_above_t].max()
            else:
                precisions[i] = 0.0
        average_precisions[c - 1] = precisions.mean()  # c is in [1, n_classes - 1]

    # Calculate Mean Average Precision (mAP)
    defined_precisions = average_precisions[average_precisions >= 0]
    mean_ap = defined_precisions.mean() if defined_precisions.numel() else average_precisions.new_tensor(-1.0)

    # Keep class-wise average precisions in a dictionary
    ap_dict = {c + 1: float(v) for c, v in enumerate(average_precisions.tolist())}

    return mean_ap, ap_dict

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

"""Detect faces and five facial landmarks in RGB images with the pretrained YuNet network.

A detection is a row of 15 values: the box ``xmin, ymin, xmax, ymax`` and five ``(x, y)`` landmarks in the input
image's pixels, and the score.

Which class to use:

- Detect the faces of a batch of RGB images in :math:`[0, 255]`: :class:`FaceDetector`.
- Read the box, the landmarks and the score of its detections by name: :class:`FaceDetectorResult`, with
  :class:`FaceKeypoint` naming the landmarks.
"""

from enum import Enum
from typing import Dict, List, Optional

import torch
from torch import nn

from kornia.color.rgb import rgb_to_bgr
from kornia.geometry.bbox import nms as nms_kornia
from kornia.models.yunet import YuNet
from kornia.models.yunet.processors import PriorBox
from kornia.models.yunet.processors import decode as _decode

__all__ = ["FaceDetector", "FaceDetectorResult", "FaceKeypoint"]


class FaceKeypoint(Enum):
    r"""Name the five facial landmarks of a FaceDetector detection, left and right as the viewer sees them.

    ``FaceDetectorResult(dets).get_keypoint(FaceKeypoint.NOSE)`` returns the ``(x, y)`` pixel of that landmark for
    each detection. ``EYE_LEFT`` and ``MOUTH_LEFT`` are the ones on the left of the image, the subject's right side
    for a face that looks at the camera.

    See Also:
        - :class:`FaceDetectorResult`: reads these landmarks, the box and the score of a detection.
        - :class:`FaceDetector`: returns the detections.

    """

    EYE_LEFT = 0
    EYE_RIGHT = 1
    NOSE = 2
    MOUTH_LEFT = 3
    MOUTH_RIGHT = 4


class FaceDetectorResult:
    r"""Read the box, the five landmarks and the score of FaceDetector detections by name.

    ``result = FaceDetectorResult(dets)`` wraps the ``(N, 15)`` detections of one image from :class:`FaceDetector`,
    or one ``(15,)`` row. Its properties (``xmin``, ``width``, ``top_left``, ``score``, ...) and
    ``result.get_keypoint(FaceKeypoint.NOSE)`` return ``(N,)`` values and ``(N, 2)`` points, or 0-d values and
    ``(2,)`` points for a single row. The box and the landmarks are in the pixels of the image the detector saw.

    Args:
        data: the detections returned by :class:`FaceDetector`, one row of 15 values per face with
            shape ``(15,)`` or ``(N, 15)``: the box ``xmin, ymin, xmax, ymax``, five ``(x, y)`` landmarks
            (see :class:`FaceKeypoint`) and the score.

    Raises:
        ValueError: If the last dimension of ``data`` is shorter than 15.

    See Also:
        - :class:`FaceDetector`: returns the detections this reads.
        - :class:`FaceKeypoint`: names the landmarks for :meth:`get_keypoint`.

    """

    def __init__(self, data: torch.Tensor) -> None:
        if data.shape[-1] < 15:
            raise ValueError(f"Result must come as a row of 15 values in its last dimension. Got: {data.shape}.")
        self._data = data

    def to(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "FaceDetectorResult":
        """Move the detections to ``device`` and cast them to ``dtype`` in place, and return this result."""
        self._data = self._data.to(device=device, dtype=dtype)
        return self

    @property
    def xmin(self) -> torch.Tensor:
        """The bounding box top-left x-coordinate."""
        return self._data[..., 0]

    @property
    def ymin(self) -> torch.Tensor:
        """The bounding box top-left y-coordinate."""
        return self._data[..., 1]

    @property
    def xmax(self) -> torch.Tensor:
        """The bounding box bottom-right x-coordinate."""
        return self._data[..., 2]

    @property
    def ymax(self) -> torch.Tensor:
        """The bounding box bottom-right y-coordinate."""
        return self._data[..., 3]

    def get_keypoint(self, keypoint: FaceKeypoint) -> torch.Tensor:
        """Get the [x y] position of a given facial keypoint.

        Args:
            keypoint: the keypoint type to return the position.

        """
        if keypoint == FaceKeypoint.EYE_LEFT:
            out = self._data[..., (4, 5)]
        elif keypoint == FaceKeypoint.EYE_RIGHT:
            out = self._data[..., (6, 7)]
        elif keypoint == FaceKeypoint.NOSE:
            out = self._data[..., (8, 9)]
        elif keypoint == FaceKeypoint.MOUTH_LEFT:
            out = self._data[..., (10, 11)]
        elif keypoint == FaceKeypoint.MOUTH_RIGHT:
            out = self._data[..., (12, 13)]
        else:
            raise ValueError(f"Not valid keypoint type. Got: {keypoint}.")
        return out

    @property
    def score(self) -> torch.Tensor:
        """The detection score."""
        return self._data[..., 14]

    @property
    def width(self) -> torch.Tensor:
        """The bounding box width."""
        return self.xmax - self.xmin

    @property
    def height(self) -> torch.Tensor:
        """The bounding box height."""
        return self.ymax - self.ymin

    @property
    def top_left(self) -> torch.Tensor:
        """The [x y] position of the top-left coordinate of the bounding box."""
        return self._data[..., (0, 1)]

    @property
    def top_right(self) -> torch.Tensor:
        """The [x y] position of the top-right coordinate of the bounding box."""
        out = self.top_left
        out[..., 0] += self.width
        return out

    @property
    def bottom_right(self) -> torch.Tensor:
        """The [x y] position of the bottom-right coordinate of the bounding box."""
        return self._data[..., (2, 3)]

    @property
    def bottom_left(self) -> torch.Tensor:
        """The [x y] position of the bottom-left coordinate of the bounding box."""
        out = self.top_left
        out[..., 1] += self.height
        return out


class FaceDetector(nn.Module):
    r"""Detect faces and five facial landmarks in RGB images in [0, 255] with the pretrained YuNet network.

    ``detect = FaceDetector()`` downloads the pretrained YuNet weights on first use. ``dets = detect(images)`` takes
    floating-point RGB images ``(B, 3, H, W)`` in :math:`[0, 255]`, ``H`` and ``W`` at least 63. It returns a list of
    ``B`` tensors ``(N, 15)``, one row per face in the input's pixels, to read with :class:`FaceDetectorResult`.
    Scale a :math:`[0, 1]` image by 255 first. See :cite:`facedetect-yu`.

    Convention:
        - The score is ``sqrt(class_score * iou_score.clamp(0, 1))``. The detections scoring strictly above
          ``confidence_threshold`` are kept, the ``top_k`` best of them go through non-maximum suppression at the IoU
          ``nms_threshold``, and the ``keep_top_k`` best survivors are returned, highest score first.
        - Boxes and landmarks are not clipped: they can extend past the image border.

    Args:
        top_k: the maximum number of detections to return before the nms.
        confidence_threshold: the threshold used to discard detections.
        nms_threshold: the threshold used by the nms for iou.
        keep_top_k: the maximum number of detections to return after the nms.

    See Also:
        - :class:`FaceDetectorResult`: named access to the box, landmarks and score of the rows.
        - :class:`FaceKeypoint`: the names and order of the five landmarks.

    Example:
        >>> img = torch.rand(1, 3, 320, 320) * 255  # RGB in [0, 255]
        >>> detect = FaceDetector()
        >>> res = detect(img)

    """

    def __init__(
        self, top_k: int = 5000, confidence_threshold: float = 0.3, nms_threshold: float = 0.3, keep_top_k: int = 750
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.keep_top_k = keep_top_k
        self.config = {
            "name": "YuNet",
            "min_sizes": [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]],
            "steps": [8, 16, 32, 64],
            "variance": [0.1, 0.2],
            "clip": False,
        }
        self.min_sizes = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
        self.steps = [8, 16, 32, 64]
        self.variance = [0.1, 0.2]
        self.clip = False
        self.model = YuNet("test", pretrained=True)
        self.nms = nms_kornia

    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        """Preprocess input images before feeding them to YuNet.

        Args:
            image: Batch of RGB images with pixel values in :math:`[0, 255]` and shape ``(B, 3, H, W)``, where:
                - ``B`` is batch size,
                - ``3`` is the RGB channel dimension,
                - ``H`` is image height,
                - ``W`` is image width.

        Returns:
            The same images in BGR channel order, still in :math:`[0, 255]`: the input YuNet was trained on.

        Raises:
            ValueError: If the image is not of shape ``(*, 3, H, W)``.
        """
        return rgb_to_bgr(image)

    def postprocess(self, data: Dict[str, torch.Tensor], height: int, width: int) -> List[torch.Tensor]:
        """Decode model outputs into filtered face detections.

        Args:
            data: Raw output dictionary from YuNet containing ``loc``, ``conf``,
                and ``iou`` tensors.
            height: Input image height used to scale decoded box coordinates.
            width: Input image width used to scale decoded box coordinates.

        Returns:
            A list with one tensor per batch element. Each tensor is shaped
            ``(N, 15)``, where ``N`` is the number of detections kept after
            confidence filtering and non-maximum suppression (NMS).

            The 15 values per detection are:
            - 14 geometry values (bounding box + five keypoints),
            - 1 confidence score.
        """
        loc, conf, iou = data["loc"], data["conf"], data["iou"]

        scale = torch.tensor(
            [width, height, width, height, width, height, width, height, width, height, width, height, width, height],
            device=loc.device,
            dtype=loc.dtype,
        )  # 14

        priors = PriorBox(self.min_sizes, self.steps, self.clip, image_size=(height, width))
        priors = priors.to(loc.device, loc.dtype)

        batched_dets: List[torch.Tensor] = []
        for batch_elem in range(loc.shape[0]):
            boxes = _decode(loc[batch_elem], priors(), self.variance)  # Nx14
            boxes = boxes * scale

            # clamp here for the compatibility for ONNX
            cls_scores, iou_scores = conf[batch_elem, :, 1], iou[batch_elem, :, 0]
            squared_scores = cls_scores * iou_scores.clamp(0.0, 1.0)
            # Rejected zero scores must not send 0 * inf from sqrt's backward into the selected detections.
            zero_scores = squared_scores == 0
            scores = squared_scores.masked_fill(zero_scores, 1.0).sqrt().masked_fill(zero_scores, 0.0)

            # ignore low scores
            inds = scores > self.confidence_threshold
            boxes, scores = boxes[inds], scores[inds]

            # keep top-K before NMS
            order = scores.sort(descending=True)[1][: self.top_k]
            boxes, scores = boxes[order], scores[order]

            # performd NMS
            # NOTE: nms need to be revise since does not export well to onnx
            dets = torch.cat((boxes, scores[:, None]), dim=-1)  # Nx15
            keep = self.nms(boxes[:, :4], scores, self.nms_threshold)
            if len(keep) > 0:
                dets = dets[keep, :]

            # keep top-K faster NMS
            batched_dets.append(dets[: self.keep_top_k])
        return batched_dets

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        r"""Detect faces in a given batch of images.

        Args:
            image: batch of RGB images with pixel values in :math:`[0, 255]` and shape ``(B,3,H,W)``.

        Return:
            A list of ``B`` tensors ``(N, 15)``, the detections of each image.

        """
        img = self.preprocess(image)
        out = self.model(img)
        return self.postprocess(out, img.shape[-2], img.shape[-1])

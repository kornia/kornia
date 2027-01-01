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

from typing import Any, Dict, Optional, Tuple, Union

import torch

from kornia.augmentation._2d.base import AugmentationBase2D
from kornia.augmentation.utils.random import _generator_kwargs
from kornia.constants import Resample
from kornia.core.utils import _to_device_nonblocking
from kornia.geometry.boxes import Boxes, _corners_to_polygons
from kornia.geometry.keypoints import Keypoints
from kornia.geometry.transform import elastic_transform2d
from kornia.geometry.transform.elastic_transform import _elastic_transform_points2d

# Points per box edge, fixed so shapes stay static under torch.compile. They sit at most 1/32 of an edge apart, closer
# than sigma on edges up to 32 sigma (1024 px at the default), so a bend between two points stays small.
_BOX_EDGE_POINTS = 32


class RandomElasticTransform(AugmentationBase2D):
    r"""Warp images with a random elastic displacement field, applied per sample with probability ``p`` (default 0.5).

    ``output = RandomElasticTransform(kernel_size, sigma, alpha, ...)(input)`` displaces pixels in selected images
    of shape ``(B, C, H, W)``.

    Args:
        kernel_size: the size of the Gaussian kernel, in the y and x directions, respectively.
        sigma: The standard deviation of the Gaussian in the y and x directions,
          respectively. Larger sigma results in smaller pixel displacements.
        alpha: The scaling factor that controls the intensity of the deformation
          in the x and y directions, respectively -- the opposite order to ``kernel_size`` and ``sigma``.
        align_corners: Interpolation flag used by `grid_sample`.
        resample: Interpolation mode used by `grid_sample`. Either 'nearest' (0) or 'bilinear' (1).
        padding_mode: The padding used by ``grid_sample``. Either 'zeros', 'border' or 'reflection'.
        same_on_batch: apply the same transformation across the batch.
        p: probability of applying the transformation to each sample.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
            to the batch form (False).

    .. note::
        This function internally uses :func:`kornia.geometry.transform.elastic_transform2d`.

    .. image:: _static/img/RandomElasticTransform.png

    .. note::
        Unlike torchvision's ``ElasticTransform``, which warps every image, this class warps each sample with
        probability ``p``, 0.5 by default; with ``same_on_batch=True`` one draw decides for the whole batch. Pass
        ``p=1.0`` to warp every sample.

    Convention:
        This is a dense backward sampling field with no ``transform_matrix`` or ``inverse``: output pixel ``q``
        samples the input at ``q + D(q)``, with ``D`` the displacement in pixels, bilinear between pixel centres and
        held at its border value outside them. A ``mask`` data key is resampled through the same field, and keypoints
        and boxes move with it (`#4420 <https://github.com/kornia/kornia/issues/4420>`_):

        - a keypoint ``p`` moves to the ``q`` that solves ``q + D(q) = p``. The solver scores ``q = p`` and the next
          39 averaged fixed-point steps ``q <- (q + p - D(q)) / 2``, and returns the one with the smallest residual
          ``|q + D(q) - p|``. Where the Jacobian of ``D`` has norm ``L < 1`` everywhere the warp is one to one and each
          step shrinks the error by at least ``(1 + L) / 2``. No iterate is further from ``p`` than the largest
          displacement.
        - where the field folds, a keypoint can have several preimages. The one on the folded-over part, where the
          warp mirrors the image, repels the steps. The solver returns it only when ``p`` already solves
          ``q + D(q) = p`` at ``q = p``. Otherwise it settles on a preimage that keeps orientation and where the
          sampling map stretches less than four times, the one whose basin holds ``p``, which is not always the
          nearest. If none attracts it within those steps it returns its closest iterate, which is not an exact
          preimage. It never raises.
        - keypoints outside the image move with the border displacement and are not clipped.
        - a box moves 32 points on each edge with the same solver and becomes the axis-aligned box around them,
          clipped to the image, unlike in :class:`~kornia.augmentation.RandomAffine`, whose boxes can reach past the
          edge. With no inverse to restore the whole box, the clipped box is the visible part of the object. Over a
          fold it bounds the moved edges, not every moved interior point. The clip is ``[0, W]`` in the edge frame
          and ``[-1/2, W - 1/2]`` in the pixel-centre frame. Under ``bbox_xywh`` and the ``_edge`` and ``_index``
          keys, and for a :class:`~kornia.geometry.boxes.Boxes` object, a box moved wholly outside the image is
          removed and exports as zeros, as in ``RandomMosaic``. The bare ``bbox`` and ``bbox_xyxy`` keys keep it on
          the border with zero width or height. Some detectors reject such a box. Filter it out before training.
        - ``.inverse()`` is not available, and a container's ``.inverse()`` leaves this warp applied to every key.

        Noise has shape ``(B, 2, H, W)`` with channels ``(x, y)``; ``alpha`` scales displacement in
        normalized sampling coordinates, whereas ``kernel_size`` and ``sigma`` use ``(y, x)`` order.
        Coordinates displaced outside the image are filled by ``padding_mode`` as in ``grid_sample``. Zero
        ``alpha`` is an identity warp up to interpolation roundoff for either ``align_corners``. Its defaults and
        the ``align_corners`` split across classes (`#4412 <https://github.com/kornia/kornia/issues/4412>`_) are
        listed on :class:`~kornia.augmentation.GeometricAugmentationBase2D`.

    See Also:
        - :class:`RandomThinPlateSpline`: warps from sampled thin-plate-spline control points.

    Examples:
        >>> import torch
        >>> img = torch.ones(1, 1, 2, 2)
        >>> out = RandomElasticTransform()(img)
        >>> out.shape
        torch.Size([1, 1, 2, 2])

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.randn(1, 3, 32, 32)
        >>> aug = RandomElasticTransform(p=1.)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        kernel_size: Tuple[int, int] = (63, 63),
        sigma: Tuple[float, float] = (32.0, 32.0),
        alpha: Tuple[float, float] = (1.0, 1.0),
        align_corners: bool = False,
        resample: Union[str, int, Resample] = Resample.BILINEAR.name,
        padding_mode: str = "zeros",
        same_on_batch: bool = False,
        p: float = 0.5,
        keepdim: bool = False,
    ) -> None:
        super().__init__(p=p, same_on_batch=same_on_batch, p_batch=1.0, keepdim=keepdim)

        self.flags = {
            "kernel_size": kernel_size,
            "sigma": sigma,
            "alpha": alpha,
            "align_corners": align_corners,
            "resample": Resample.get(resample),
            "padding_mode": padding_mode,
        }

    def generate_parameters(self, shape: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
        B, _, H, W = shape
        if self.same_on_batch:
            noise = torch.rand(
                1, 2, H, W, device=self.device, dtype=self.dtype, **_generator_kwargs(self._generator)
            ).expand(B, 2, H, W)
        else:
            noise = torch.rand(B, 2, H, W, device=self.device, dtype=self.dtype, **_generator_kwargs(self._generator))
        return {"noise": noise * 2 - 1}

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return elastic_transform2d(
            input,
            _to_device_nonblocking(params["noise"], input.device, input.dtype),
            flags["kernel_size"],
            flags["sigma"],
            flags["alpha"],
            flags["align_corners"],
            flags["resample"].name.lower(),
            flags["padding_mode"],
        )

    def apply_non_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return input

    def apply_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Warp masks with the module's corner alignment unless the caller overrides it."""
        # The container sends None by default. Passing it on would scale x displacements by W/2
        # even when the image uses (W - 1)/2, and likewise for y.
        if flags["align_corners"] is None:
            flags = {**flags, "align_corners": self.flags["align_corners"]}
        return self.apply_transform(input, params=params, flags=flags, transform=transform)

    def _move_points(
        self, points: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any]
    ) -> torch.Tensor:
        return _elastic_transform_points2d(
            points, params["noise"], flags["kernel_size"], flags["sigma"], flags["alpha"], flags["align_corners"]
        )

    def apply_transform_keypoint(
        self,
        input: Keypoints,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Keypoints:
        """Move keypoints to where the displacement field moves their content."""
        batched = input.data.ndim == 3
        # The field maps pixel centres, half a pixel off the edge frame of ``keypoints_edge``.
        offset = 0.5 if input._edge_frame else 0.0
        points = input.data if batched else input.data[None]
        moved = self._move_points(points - offset, params, flags) + offset
        output = input.clone()
        output._data = moved if batched else moved[0]
        return output

    def apply_transform_box(
        self,
        input: Boxes,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Boxes:
        """Move points along each box edge and return the clipped axis-aligned box around them."""
        batched = input.data.ndim == 4
        # Half precision would round the half pixel offsets and the edge points.
        corners = input.data.to(torch.promote_types(input.data.dtype, torch.float32))
        corners = corners if batched else corners[None]
        batch, count = corners.shape[:2]
        # Vertices can come in any order: sort them around their centre, so neighbours share an edge.
        x, y = (corners - corners.mean(dim=-2, keepdim=True)).unbind(-1)
        order = torch.atan2(y, x).argsort(dim=-1, stable=True)
        corners = corners.gather(-2, order[..., None].expand_as(corners))
        steps = torch.arange(_BOX_EDGE_POINTS, device=corners.device, dtype=corners.dtype) / _BOX_EDGE_POINTS
        samples = corners[..., None, :] + steps[:, None] * (corners[..., [1, 2, 3, 0], :] - corners)[..., None, :]
        # Edge-frame vertices are half a pixel off the pixel centres the field maps.
        offset = 0.0 if input._inclusive or input._index_frame else 0.5
        moved = self._move_points(samples.reshape(batch, -1, 2) - offset, params, flags) + offset
        moved = moved.reshape(batch, count, 4 * _BOX_EDGE_POINTS, 2)
        height, width = params["noise"].shape[-2:]
        # The image reaches half a pixel past its outer centres; a pickled inclusive box ends on them.
        margin = 0.0 if input._inclusive and not input._index_frame else 0.5
        start, end = offset - margin, offset + margin - 1
        low, high = moved.amin(dim=-2), moved.amax(dim=-2)
        x0, x1 = (t.clamp(start, width + end) for t in (low[..., 0], high[..., 0]))
        y0, y1 = (t.clamp(start, height + end) for t in (low[..., 1], high[..., 1]))
        boxes = _corners_to_polygons(x0, y0, x1, y1).to(input.data.dtype)
        output = input.clone()
        output._rebind_data(boxes if batched else boxes[0])
        if not output._inclusive:
            # A box the image clips away has zero width or height: remove it, as RandomMosaic does (#6710).
            output._drop_empty()
        return output

    def apply_transform_class(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process class tags corresponding to the inputs that are transformed."""
        return input

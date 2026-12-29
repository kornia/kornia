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

from typing import Any, Dict, Optional

import torch

from kornia.augmentation import random_generator as rg
from kornia.augmentation._2d.base import AugmentationBase2D
from kornia.core.utils import _normalize_to_float32_or_float64, _samples_half_in_float32, _to_device_nonblocking
from kornia.geometry.boxes import Boxes
from kornia.geometry.grid import create_meshgrid
from kornia.geometry.keypoints import Keypoints
from kornia.geometry.linalg import euclidean_distance
from kornia.geometry.transform import remap

_COARSE_STEPS = 8
_BISECTION_STEPS = 12
_NEWTON_STEPS = 2


def _fisheye_preimage(points: torch.Tensor, center: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Return the source point of each target point under the fisheye sampling map.

    The image samples the input at ``(1 + r**gamma) * q``, where ``r`` is the distance from ``q`` to the sampled
    center. Moving an annotation forward needs the preimage ``q`` of a point ``p``. With ``q = t * p`` this is the
    scalar equation ``t * (1 + ||t * p - center||**gamma) = 1`` for ``t`` in ``(0, 1]``: its left side is 0 at
    ``t = 0`` and at least 1 at ``t = 1``. A coarse scan finds the first bracket, then bisection and two clamped
    Newton steps refine it. Where the map folds and the bracket holds several roots, the smallest ``t`` wins, that
    is the preimage closest to the coordinate origin.
    """
    grid = torch.linspace(0.0, 1.0, _COARSE_STEPS + 1, device=points.device, dtype=points.dtype)

    def residual(t: torch.Tensor) -> torch.Tensor:
        distance = (t * points - center).norm(dim=-1, keepdim=True)
        return t * (1.0 + distance**gamma) - 1.0

    lower = torch.zeros_like(points[..., :1])
    upper = torch.ones_like(points[..., :1])
    pending = torch.ones_like(points[..., :1], dtype=torch.bool)
    previous = torch.zeros_like(lower)
    for step in range(1, _COARSE_STEPS + 1):
        current = torch.full_like(lower, float(grid[step]))
        crossing = pending & (residual(current) >= 0)
        lower = torch.where(crossing, previous, lower)
        upper = torch.where(crossing, current, upper)
        pending = pending & ~crossing
        previous = current

    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (lower + upper)
        below = residual(middle) < 0
        lower = torch.where(below, middle, lower)
        upper = torch.where(below, upper, middle)

    t = 0.5 * (lower + upper)
    eps = torch.finfo(points.dtype).eps
    for _ in range(_NEWTON_STEPS):
        delta = t * points - center
        distance = delta.norm(dim=-1, keepdim=True)
        safe = distance.clamp_min(eps)
        radial = (delta * points).sum(dim=-1, keepdim=True) / safe
        derivative = 1.0 + safe**gamma + t * gamma * safe ** (gamma - 1.0) * radial
        usable = derivative.abs() > eps
        step = torch.where(usable, residual(t) / derivative, torch.zeros_like(t))
        t = (t - step).clamp(lower, upper)
    return t * points


def _fisheye_warp_points(points: torch.Tensor, params: Dict[str, torch.Tensor], size: torch.Tensor) -> torch.Tensor:
    """Map pixel coordinates through the fisheye warp, keeping singleton axes in place."""
    span = (size - 1).clamp_min(1)
    offset = torch.where(size > 1, 0.0, 0.5)
    target = 2 * (points + offset) / span - 1
    center = (
        torch.stack((params["center_x"].view(-1), params["center_y"].view(-1)), dim=-1)
        .view(-1, 1, 2)
        .to(device=points.device, dtype=points.dtype)
    )
    gamma = params["gamma"].view(-1, 1, 1).to(device=points.device, dtype=points.dtype)
    source = _fisheye_preimage(target, center, gamma)
    mapped = (source + 1) * span / 2 - offset
    return torch.where(size > 1, mapped, points)


class RandomFisheye(AugmentationBase2D):
    r"""Add a random radial (fisheye) distortion, applied per sample with probability ``p`` (default 0.5).

    ``output = RandomFisheye(...)(input)`` radially distorts each selected image of shape ``(B, C, H, W)``.

    Args:
        center_x: Ranges to sample respect to x-coordinate center with shape (2,).
        center_y: Ranges to sample respect to y-coordinate center with shape (2,).
        gamma: Ranges to sample for the gamma values respect to optical center with shape (2,).
        same_on_batch: apply the same transformation across the batch.
        p: probability of applying the transformation to each sample.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
                 to the batch form (False).

    .. image:: _static/img/RandomFisheye.png

    Convention:
        Coordinates are normalized to ``[-1, 1]`` with corner pixel centers at the endpoints.
        At output coordinate ``(x, y)``, let ``r`` be its distance from the sampled center.
        The input sampling coordinate is ``(x * (1 + r**gamma), y * (1 + r**gamma))``:
        the center changes the distance, but scaling is about the coordinate origin.
        Images use bilinear sampling. In ``AugmentationSequential``, masks use the same mapping with nearest
        sampling to preserve class labels. Both use zero padding and ``align_corners=True``. Mask pixels sampled from
        outside the image receive label 0. These settings are fixed.
        For mask-only replay, pass the sequence's saved ``_params`` from the image call to retain mask precision.
        If the original masks used different working dtypes, supply all of them in the original order.
        Parameters generated from a shape alone do not record a dtype.
        There is no ``transform_matrix`` or ``inverse``. For ``gamma > 0``, keypoints and boxes move with the image:
        each point is solved back through the sampling map to the input coordinate it samples, and a box is the
        enclosure of eight samples along each of its four edges, clipped to the image. Where the map folds, the
        preimage closest to the coordinate origin is chosen. A configured ``gamma`` range that includes a value
        ``<= 0`` keeps the refusal of keypoints and boxes, even at ``p=0``
        (`#4420 <https://github.com/kornia/kornia/issues/4420>`_).

    See Also:
        - :class:`RandomPerspective`: samples a projective rather than radial warp.

    Examples:
        >>> import torch
        >>> img = torch.ones(1, 1, 2, 2)
        >>> center_x = torch.tensor([-.3, .3])
        >>> center_y = torch.tensor([-.3, .3])
        >>> gamma = torch.tensor([.9, 1.])
        >>> out = RandomFisheye(center_x, center_y, gamma)(img)
        >>> out.shape
        torch.Size([1, 1, 2, 2])

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.randn(1, 3, 32, 32)
        >>> aug = RandomFisheye(center_x, center_y, gamma, p=1.)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        center_x: torch.Tensor,
        center_y: torch.Tensor,
        gamma: torch.Tensor,
        same_on_batch: bool = False,
        p: float = 0.5,
        keepdim: bool = False,
    ) -> None:
        super().__init__(p=p, same_on_batch=same_on_batch, p_batch=1.0, keepdim=keepdim)
        self._check_tensor(center_x)
        self._check_tensor(center_y)
        self._check_tensor(gamma)
        self._coordinates_supported = bool((gamma > 0).all())
        self._param_generator = rg.PlainUniformGenerator(
            (center_x[:, None], "center_x", None, None),
            (center_y[:, None], "center_y", None, None),
            (gamma[:, None], "gamma", None, None),
        )

    def _check_tensor(self, data: torch.Tensor) -> None:
        if not isinstance(data, torch.Tensor):
            raise TypeError(f"Invalid input type. Expected torch.Tensor - got: {type(data)}")

        if len(data.shape) != 1 and data.shape[0] != 2:
            raise ValueError(f"torch.Tensor must be of shape (2,). Got: {data.shape}.")

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._warp(input, params, mode="bilinear")

    def _warp(self, input: torch.Tensor, params: Dict[str, torch.Tensor], mode: str) -> torch.Tensor:
        # A half image is warped in float32: a half-precision sampling field is off by half a pixel or more at 256 px.
        out_dtype = input.dtype
        if _samples_half_in_float32(input):
            input = input.float()
        # create the initial sampling fields
        B, _, H, W = input.shape
        # Keep the default grid precision unless it is below float32. Float64 inputs always get a float64 grid.
        if input.dtype == torch.float64:
            grid_dtype = torch.float64
        elif torch.get_default_dtype() in (torch.float16, torch.bfloat16):
            grid_dtype = torch.float32
        else:
            grid_dtype = None
        grid = create_meshgrid(H, W, normalized_coordinates=True, dtype=grid_dtype)
        field_x = _to_device_nonblocking(grid[..., 0], input.device, input.dtype)  # 1xHxW
        field_y = _to_device_nonblocking(grid[..., 1], input.device, input.dtype)  # 1xHxW
        # vectorize the random parameters
        center_x = _to_device_nonblocking(params["center_x"].view(B, 1, 1), input.device, input.dtype)
        center_y = _to_device_nonblocking(params["center_y"].view(B, 1, 1), input.device, input.dtype)
        gamma = _to_device_nonblocking(params["gamma"].view(B, 1, 1), input.device, input.dtype)
        # compute and apply the distances respect to the camera optical center
        distance = euclidean_distance(
            torch.stack((center_x, center_y), dim=-1), torch.stack((field_x, field_y), dim=-1)
        )
        field_x = field_x + field_x * distance**gamma  # BxHxw
        field_y = field_y + field_y * distance**gamma  # BxHxW
        return remap(input, field_x, field_y, mode=mode, normalized_coordinates=True, align_corners=True).to(out_dtype)

    def _check_coordinates_supported(self, kind: str) -> None:
        if not self._coordinates_supported:
            raise NotImplementedError(
                f"{type(self).__name__} does not support {kind} inputs when the gamma range includes values <= 0. "
                "See https://github.com/kornia/kornia/issues/4420."
            )

    def apply_transform_keypoint(
        self,
        input: Keypoints,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Keypoints:
        """Move keypoints to the input coordinate each output pixel samples."""
        self._check_coordinates_supported("keypoint")
        data = input.data
        points = data.to(_normalize_to_float32_or_float64(data.dtype))
        size = _to_device_nonblocking(params["forward_input_shape"][-2:].flip(0), points.device, points.dtype)
        points = points if points.ndim == 3 else points.unsqueeze(0)
        # Both explicit keypoint frames describe the same pixel centres.
        edge_shift = 0.5 if input._edge_frame else 0.0
        warped = _fisheye_warp_points(points - edge_shift, params, size) + edge_shift
        output = input.clone()
        output._data = warped.reshape(data.shape).to(data.dtype)
        return output

    def apply_transform_box(
        self,
        input: Boxes,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Boxes:
        """Enclose the warped box perimeter within the output image."""
        self._check_coordinates_supported("box")
        data = input.data
        points = data.to(_normalize_to_float32_or_float64(data.dtype))
        size = _to_device_nonblocking(params["forward_input_shape"][-2:].flip(0), points.device, points.dtype)
        # Explicit index boxes can store continuous, exclusive bounds without using the edge frame.
        edge_shift = 0.0 if input._inclusive or input._index_frame else 0.5
        points = (points.unsqueeze(0) if points.ndim == 3 else points) - edge_shift
        # Eight samples per edge, a corner plus seven interior points. A radial warp bends edges, so the corners
        # alone are not enough: at gamma = 1 the midpoint of a long edge moves further than both corners.
        centroid = points.mean(dim=-2, keepdim=True)
        delta = points - centroid
        angles = torch.atan2(delta[..., 1], delta[..., 0])
        order = angles.argsort(dim=-1)
        points = points.gather(-2, order.unsqueeze(-1).expand_as(points))
        step = torch.arange(8, device=data.device, dtype=points.dtype).view(8, 1) / 8
        perimeter = torch.lerp(points.unsqueeze(-2), points.roll(-1, dims=-2).unsqueeze(-2), step)
        warped = _fisheye_warp_points(perimeter.flatten(1, 3), params, size)
        warped = warped.reshape(*points.shape[:2], 32, 2) + edge_shift
        # Inclusive index bounds cover pixel centres; exclusive index bounds cover the full pixel extent.
        minimum = -0.5 if input._index_frame and not input._inclusive else 0.0
        limit = size - 1 if input._inclusive else size + minimum
        lower = warped.amin(dim=-2).clamp_min(minimum).minimum(limit)
        upper = warped.amax(dim=-2).clamp_min(minimum).minimum(limit)
        xmin, ymin = lower.unbind(-1)
        xmax, ymax = upper.unbind(-1)
        corners = torch.stack((xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax), dim=-1).reshape(data.shape)
        output = input.clone()
        output._data = torch.where(input._valid_without_padding()[..., None, None], corners, 0.0).to(data.dtype)
        if not output._inclusive:
            output._drop_empty()
        return output

    def apply_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample categorical labels at the image's source coordinates."""
        return self._warp(input, params, mode="nearest")

    def apply_non_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Keep labels for samples skipped by the probability gate."""
        return input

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
from kornia.augmentation.utils.helpers import _constant_tensor
from kornia.augmentation.utils.random import _sample_distribution
from kornia.constants import SamplePadding
from kornia.core.utils import _normalize_to_float32_or_float64, _to_device_nonblocking
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints
from kornia.geometry.transform import warp_points_tps
from kornia.geometry.transform.thin_plate_spline import _warp_image_tps, get_tps_transform


def _tps_pullback(
    params: Dict[str, torch.Tensor], reference: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = _normalize_to_float32_or_float64(reference.dtype)
    src = _to_device_nonblocking(params["src"], reference.device, dtype)
    dst = _to_device_nonblocking(params["dst"], reference.device, dtype)
    kernel, affine = get_tps_transform(dst, src)
    return dst, kernel, affine


def _invert_tps(
    target: torch.Tensor, centres: torch.Tensor, kernel: torch.Tensor, affine: torch.Tensor, active_axes: torch.Tensor
) -> torch.Tensor:
    # Follow the local inverse from the identity estimate. Keep the smallest-residual iterate when a fold
    # or a nearly singular Jacobian prevents a Newton step from improving the estimate.
    # Freeze singleton axes at the image grid centre. On those axes, replace the TPS
    # equation with the identity constraint so the same solve handles 2D, 1D and 1x1 inputs.
    points = best = torch.where(active_axes, target, 0.0)
    active_jacobian = active_axes[:, None] & active_axes[None, :]
    fixed_jacobian = torch.diag((~active_axes).to(target.dtype))
    residual = torch.where(active_axes, warp_points_tps(points, centres, kernel, affine) - target, 0.0)
    best_error = residual.square().sum(dim=-1, keepdim=True)
    for _ in range(8):
        # d(0.5 * r^2 * log(r^2))/d(point) = (point - centre) * (log(r^2) + 1).
        delta = points.unsqueeze(-2) - centres.unsqueeze(-3)
        r2 = delta.square().sum(dim=-1, keepdim=True)
        radial_gradient = delta * (torch.where(r2 > 0, r2, 1.0).log() + 1.0)
        jacobian = (radial_gradient.unsqueeze(-1) * kernel[:, None, :, None, :]).sum(dim=-3)
        jacobian = torch.where(active_jacobian, jacobian + affine[:, None, 1:], fixed_jacobian)
        # The Jacobian stores input axes as rows, like the affine TPS weights.
        dx, dy = jacobian.unbind(-2)
        a, c = dx.unbind(-1)
        b, d = dy.unbind(-1)
        rx, ry = residual.unbind(-1)
        determinant = a * d - b * c
        regular = determinant.abs() > torch.finfo(target.dtype).eps
        safe_det = torch.where(regular, determinant, 1.0)
        update = torch.stack((d * rx - b * ry, a * ry - c * rx), dim=-1) / safe_det.unsqueeze(-1)
        update = torch.where(regular.unsqueeze(-1), update, residual)
        # Limit steps near folds so an ill-conditioned derivative cannot send points far off the image.
        points = points - update / (2 * update.abs().amax(dim=-1, keepdim=True)).clamp_min(1.0)
        residual = torch.where(active_axes, warp_points_tps(points, centres, kernel, affine) - target, 0.0)
        error = residual.square().sum(dim=-1, keepdim=True)
        # Prefer the latest iterate on a tie so an exact initial guess still gets the inverse derivative.
        best = torch.where(error <= best_error, points, best)
        best_error = torch.where(error <= best_error, error, best_error)
    return best


def _warp_annotations(
    points: torch.Tensor, params: Dict[str, torch.Tensor], align_corners: bool, size: torch.Tensor
) -> torch.Tensor:
    centres, kernel, affine = _tps_pullback(params, points)
    # The size comes from replay parameters. Keeping it a tensor avoids scalar extraction under fullgraph.
    # A singleton axis has its centre at zero in either convention. Keep its unit extent for exclusive boxes.
    offset: Union[float, torch.Tensor]
    if align_corners:
        span = (size - 1).clamp_min(1)
        offset = torch.where(size > 1, 0.0, 0.5)
    else:
        span, offset = size.clamp_min(1), 0.5
    target = 2 * (points + offset) / span - 1
    active_axes = size > 1
    warped = _invert_tps(target, centres, kernel, affine, active_axes)
    # Restore the original extent on a singleton axis, including exclusive box edges.
    return torch.where(active_axes, (warped + 1) * span / 2 - offset, points)


# NOTE: This NEEDS to be updated. It is out of the random generator controller.
class RandomThinPlateSpline(AugmentationBase2D):
    r"""Warp images with a random thin plate spline, applied per sample with probability ``p`` (default 0.5).

    ``output = RandomThinPlateSpline(...)(input)`` deforms selected images of shape ``(B, C, H, W)`` using a sampled
    thin-plate spline.

    Args:
        scale: the non-negative scale factor to apply to the destination points.
            Zero leaves the control points unchanged.
        align_corners: Interpolation flag used by ``grid_sample``.
        padding_mode: Padding used by ``grid_sample``: 'zeros', 'border' or 'reflection'.
        same_on_batch: apply the same transformation across the batch.
        p: probability of applying the transformation to each sample.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
                 to the batch form (False).

    .. image:: _static/img/RandomThinPlateSpline.png

    Convention:
        Five control points use normalized ``(x, y)`` coordinates: ``(-1, -1)``, ``(-1, 1)``,
        ``(1, -1)``, ``(1, 1)``, and ``(0, 0)``. Each destination coordinate receives uniform
        noise between ``-scale`` and ``scale``; zero scale leaves these points unchanged.
        Image sampling is bilinear. Zero scale is an identity warp up to
        interpolation roundoff for either ``align_corners``. There is no ``transform_matrix`` or ``inverse``.
        Keypoints and boxes follow the image in :class:`~kornia.augmentation.container.AugmentationSequential`.
        Keypoints use eight bounded Newton steps from the original position to invert the image sampling map,
        returning the iterate with the smallest residual. At folds, this tracks a local preimage when one is found.
        Boxes enclose samples along all four warped edges and are clipped to the image. A box moved wholly outside
        has zero width or height at the border with ``bbox`` and ``bbox_xyxy``, and is exported as an all-zero row
        with ``bbox_xywh``. Unlike ``RandomAffine``, TPS clips boxes because it provides no annotation inverse.
        Filter out these boxes before passing them to detectors that reject degenerate boxes.
        Box corners are ordered cyclically around their centroid before edge sampling, so any accepted vertex
        order follows the same four edges.
        On a singleton spatial axis, annotations keep their coordinate along that axis and follow the
        image sampling grid along the other axis. When reusing TPS parameters at different canvas sizes,
        each invocation must have its own parameter dictionary so replay records the corresponding frame.
        Categorical masks use nearest-neighbor sampling with the image's spline, padding and pixel convention.
        With zero padding, samples outside the image receive label 0. Skipped samples retain their labels.
        Half-precision images and coordinates use float32 for the spline and keep their original dtype.
        Its defaults and the ``align_corners`` split across classes
        (`#4412 <https://github.com/kornia/kornia/issues/4412>`_) are listed on
        :class:`~kornia.augmentation.GeometricAugmentationBase2D`.

    See Also:
        - :class:`RandomElasticTransform`: samples a smooth pixel displacement field.

    Examples:
        >>> img = torch.ones(1, 1, 2, 2)
        >>> out = RandomThinPlateSpline()(img)
        >>> out.shape
        torch.Size([1, 1, 2, 2])

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.randn(1, 3, 32, 32)
        >>> aug = RandomThinPlateSpline(p=1.)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        scale: float = 0.2,
        align_corners: bool = False,
        padding_mode: Union[str, int, SamplePadding] = SamplePadding.ZEROS.name,
        same_on_batch: bool = False,
        p: float = 0.5,
        keepdim: bool = False,
    ) -> None:
        super().__init__(p=p, same_on_batch=same_on_batch, p_batch=1.0, keepdim=keepdim)
        self.flags = {
            "align_corners": align_corners,
            "padding_mode": SamplePadding.get(padding_mode),
        }
        self.dist = None if scale == 0 else torch.distributions.Uniform(-scale, scale)

    def generate_parameters(self, shape: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
        B, _, _, _ = shape

        device = self.device
        dtype = self.dtype
        dist = self.dist
        if dist is not None and self._generator is not None:
            # Explicit draws must use the configured sampling device. Keep the
            # historical CPU distribution and draw order on the global RNG path.
            dist = torch.distributions.Uniform(
                dist.low.to(device=device), dist.high.to(device=device), validate_args=False
            )

        # 5 TPS control points in normalized coordinates
        src = _constant_tensor(
            [[[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]],
            device=device,
            dtype=dtype,
        ).expand(B, 5, 2)

        if dist is None:
            noise = torch.zeros_like(src)
        elif self.same_on_batch:
            noise = _sample_distribution(dist, torch.Size((1, 5, 2)), self._generator, True).to(
                device=device, dtype=dtype
            )
            noise = noise.expand(B, 5, 2)
        else:
            noise = _sample_distribution(dist, torch.Size((B, 5, 2)), self._generator, True).to(
                device=device, dtype=dtype
            )

        dst = src + noise

        return {"src": src, "dst": dst}

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._warp(input, params, flags, mode="bilinear")

    def _warp(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any], mode: str
    ) -> torch.Tensor:
        centres, kernel, affine = _tps_pullback(params, input)
        warped = _warp_image_tps(
            input.to(centres.dtype),
            centres,
            kernel,
            affine,
            flags["align_corners"],
            flags["padding_mode"].name.lower(),
            mode,
        )
        return warped.to(input.dtype)

    def apply_transform_keypoint(
        self,
        input: Keypoints,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Keypoints:
        """Move keypoints to the corresponding positions in the warped image."""
        data = input.data
        points = data.to(_normalize_to_float32_or_float64(data.dtype))
        size = _to_device_nonblocking(params["forward_input_shape"][-2:].flip(0), points.device, points.dtype)
        points = points if points.ndim == 3 else points.unsqueeze(0)
        # Both explicit keypoint frames describe the same pixel centres.
        edge_shift = 0.5 if input._edge_frame else 0.0
        warped = _warp_annotations(points - edge_shift, params, flags["align_corners"], size) + edge_shift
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
        data = input.data
        points = data.to(_normalize_to_float32_or_float64(data.dtype))
        size = _to_device_nonblocking(params["forward_input_shape"][-2:].flip(0), points.device, points.dtype)
        # Explicit index boxes can store continuous, exclusive bounds without using the edge frame.
        edge_shift = 0.0 if input._inclusive or input._index_frame else 0.5
        points = (points.unsqueeze(0) if points.ndim == 3 else points) - edge_shift
        # Use the starting corner and seven interior points per edge. In a 480 x 640 comparison at the default scale,
        # the largest measured side difference versus 256 samples per edge was 0.43 px (1.7 px with four points).
        # Corner tensors accept any vertex order; sort around the centroid so adjacent entries are always edges.
        centroid = points.mean(dim=-2, keepdim=True)
        delta = points - centroid
        angles = torch.atan2(delta[..., 1], delta[..., 0])
        order = angles.argsort(dim=-1)
        points = points.gather(-2, order.unsqueeze(-1).expand_as(points))
        t = torch.arange(8, device=data.device, dtype=points.dtype).view(8, 1) / 8
        perimeter = torch.lerp(points.unsqueeze(-2), points.roll(-1, dims=-2).unsqueeze(-2), t)
        warped = _warp_annotations(perimeter.flatten(1, 3), params, flags["align_corners"], size)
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

    def _transform_wrapped_masks(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        # OperationBase selects every positive weight. Its selection still applies when
        # the inner TPS has p=1 and would otherwise transform skipped rows as well.
        gate = torch.atleast_1d(params["batch_prob"] > 0)
        hard_params = {**params, "batch_prob": gate.to(params["batch_prob"].dtype)}
        warped = self.transform_masks(input, hard_params, flags, **kwargs)
        return self._blend_by_prob(warped, input.reshape_as(warped), gate)

    def apply_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample discrete labels at the same source positions as the image."""
        return self._warp(input, params, flags, mode="nearest")

    def apply_non_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Keep the original labels on skipped rows."""
        return input

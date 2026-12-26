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
from kornia.augmentation.utils import override_parameters
from kornia.augmentation.utils.param_validation import _range_bound
from kornia.augmentation.utils.random import _generator_kwargs, _with_generator
from kornia.constants import Resample, SamplePadding
from kornia.core.ops import _constant_tensor
from kornia.core.utils import _samples_half_in_float32, _to_device_nonblocking
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints
from kornia.geometry.transform import remap


def _build_axis_map(
    steps: torch.Tensor,
    length: int,
    num_steps: int,
    normalized: bool,
) -> torch.Tensor:
    """Build 1D source pixel coordinates of shape ``(B, length)`` from cell scale steps."""
    batch_size = steps.shape[0]
    device = steps.device
    dtype = steps.dtype

    if length == 0:
        return torch.empty((batch_size, 0), device=device, dtype=dtype)
    if length == 1:
        return torch.zeros((batch_size, 1), device=device, dtype=dtype)

    zeros = torch.zeros((batch_size, 1), device=device, dtype=dtype)
    raw_cum = torch.cumsum(steps, dim=-1)
    if normalized:
        total = raw_cum[:, -1:]
        positive = total > 0
        safe_total = torch.where(positive, total, torch.ones_like(total))
        norm_nodes = raw_cum / safe_total
        uniform_nodes = torch.arange(1, num_steps + 1, device=device, dtype=dtype).unsqueeze(0).expand(
            batch_size, num_steps
        ) / float(num_steps)
        cum_suffix = torch.where(positive, norm_nodes, uniform_nodes)
        cum_nodes = torch.cat([zeros, cum_suffix], dim=-1) * float(length - 1)
    else:
        cum_nodes = torch.cat([zeros, raw_cum], dim=-1) * (float(length - 1) / float(num_steps))

    u = torch.arange(length, device=device, dtype=dtype)
    u_norm = u * (float(num_steps) / float(length - 1))
    cell_idx = torch.clamp(u_norm.long(), 0, num_steps - 1)
    frac = u_norm - cell_idx.to(dtype)

    start = cum_nodes[:, cell_idx]
    end = cum_nodes[:, cell_idx + 1]
    return start + frac * (end - start)


class RandomGridDistortion(AugmentationBase2D):
    r"""Warp images with a random grid distortion, applied per sample with probability ``p`` (default 0.5).

    ``output = RandomGridDistortion(...)(input)`` splits each image of shape ``(B, C, H, W)`` into a coarse
    ``num_steps x num_steps`` grid, stretches or squeezes each grid cell independently along x and y by a sampled
    distortion factor, and resamples with :func:`kornia.geometry.transform.remap`.

    Args:
        num_steps: Number of grid cells along each spatial axis. Must be an integer ``>= 1``.
        distort_limit: Range ``(min, max)`` or symmetric bound for per-cell distortion factors added to ``1.0``.
            An explicit pair must satisfy ``min >= -1.0``. A scalar ``d >= 0`` expands to ``(-d, d)`` with the
            lower bound floored at ``-1.0``.
        normalized: If ``True``, rescale cumulative cell widths so total extent keeps the image borders pinned at
            ``0`` and ``size - 1``. If ``False``, cells expand or contract around the top-left origin without
            renormalizing total length.
        resample: Interpolation mode used by ``remap``. Either ``'nearest'`` (0), ``'bilinear'`` (1), or
            ``'bicubic'`` (2).
        padding_mode: Padding mode for out-of-bounds coordinates: ``'zeros'``, ``'border'``, or ``'reflection'``.
        align_corners: Interpolation flag forwarded to ``remap``.
        same_on_batch: Apply the same grid distortion across every sample in the batch.
        p: Probability of applying the transformation to each sample.
        keepdim: Whether to keep the input rank when passing ``(H, W)`` or ``(C, H, W)`` tensors.

    .. note::
        This augmentation uses :func:`kornia.geometry.transform.remap` with absolute pixel coordinate maps.

    Convention:
        This is a dense backward sampling warp with no ``transform_matrix`` or ``inverse``. A ``mask`` data key is
        resampled through the same pixel maps (defaulting to ``'nearest'`` interpolation); ``keypoints`` and
        ``bbox``/``boxes`` data keys raise ``NotImplementedError``, even at ``p=0``
        (`#4420 <https://github.com/kornia/kornia/issues/4420>`_).
        Zero distortion (``distort_limit=(0.0, 0.0)``) produces an exact identity map for both ``normalized=True``
        and ``normalized=False`` up to interpolation roundoff under either ``align_corners`` setting.

    See Also:
        - :class:`RandomElasticTransform`: warps with a smoothed random displacement field.
        - :class:`RandomThinPlateSpline`: warps from sampled thin-plate-spline control points.

    Examples:
        >>> import torch
        >>> img = torch.ones(1, 1, 4, 4)
        >>> out = RandomGridDistortion(num_steps=2, p=1.0)(img)
        >>> out.shape
        torch.Size([1, 1, 4, 4])

    To replay the exact distortion:
        >>> input = torch.randn(1, 3, 16, 16)
        >>> aug = RandomGridDistortion(p=1.0)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        num_steps: int = 5,
        distort_limit: Union[float, Tuple[float, float]] = (-0.3, 0.3),
        normalized: bool = True,
        resample: Union[str, int, Resample] = Resample.BILINEAR.name,
        padding_mode: Union[str, int, SamplePadding] = SamplePadding.REFLECTION.name,
        align_corners: bool = True,
        same_on_batch: bool = False,
        p: float = 0.5,
        keepdim: bool = False,
    ) -> None:
        super().__init__(p=p, same_on_batch=same_on_batch, p_batch=1.0, keepdim=keepdim)

        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
            raise ValueError(f"num_steps must be an integer >= 1, got {num_steps!r}.")

        bound = _range_bound(distort_limit, "distort_limit", center=0.0, bounds=(-1.0, float("inf")))
        padding_enum = SamplePadding.get(padding_mode)
        if padding_enum == SamplePadding.FILL:
            raise ValueError(f"Unsupported padding_mode {padding_mode!r}; use 'zeros', 'border', or 'reflection'.")

        self.flags: Dict[str, Any] = {
            "num_steps": num_steps,
            "distort_limit": (float(bound[0]), float(bound[1])),
            "normalized": normalized,
            "resample": Resample.get(resample),
            "padding_mode": padding_enum,
            "align_corners": align_corners,
        }

    @staticmethod
    def _validate_num_steps(num_steps: Any) -> int:
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
            raise ValueError(f"num_steps must be an integer >= 1, got {num_steps!r}.")
        return num_steps

    def _resolve_sampling_config(self, flags: Optional[Dict[str, Any]] = None) -> Tuple[int, Tuple[float, float]]:
        effective = self.flags if flags is None else flags
        if effective is self.flags:
            # Checked in the constructor. Checking a range reads tensor values, which breaks a compiled graph.
            return effective["num_steps"], effective["distort_limit"]
        num_steps = self._validate_num_steps(effective["num_steps"])
        bound = _range_bound(effective["distort_limit"], "distort_limit", center=0.0, bounds=(-1.0, float("inf")))
        return num_steps, (float(bound[0]), float(bound[1]))

    def _generate_parameters_for_flags(
        self, shape: Tuple[int, ...], flags: Optional[Dict[str, Any]] = None
    ) -> Dict[str, torch.Tensor]:
        B = shape[0]
        num_steps, (low, high) = self._resolve_sampling_config(flags)
        sample_b = 1 if self.same_on_batch else B
        span = high - low

        steps_x = (
            1.0
            + low
            + span
            * torch.rand(
                sample_b, num_steps, device=self.device, dtype=self.dtype, **_generator_kwargs(self._generator)
            )
        )
        steps_y = (
            1.0
            + low
            + span
            * torch.rand(
                sample_b, num_steps, device=self.device, dtype=self.dtype, **_generator_kwargs(self._generator)
            )
        )
        if self.same_on_batch and B != 1:
            steps_x = steps_x.expand(B, num_steps)
            steps_y = steps_y.expand(B, num_steps)
        return {"steps_x": steps_x, "steps_y": steps_y}

    def generate_parameters(self, shape: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
        return self._generate_parameters_for_flags(shape, self.flags)

    @_with_generator
    def forward(
        self,
        input: torch.Tensor,
        params: Optional[Dict[str, torch.Tensor]] = None,
        *,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if params is None and ("num_steps" in kwargs or "distort_limit" in kwargs):
            in_tensor = self.transform_tensor(self.__unpack_input__(input))
            batch_shape = in_tensor.shape
            effective_flags = override_parameters(self.flags, kwargs, in_place=False)
            generated = self._generate_parameters_for_flags(batch_shape, effective_flags)
            generated["batch_prob"] = self.__batch_prob_generator__(
                batch_shape, self.p, self.p_batch, self.same_on_batch
            )
            generated["forward_input_shape"] = _constant_tensor(batch_shape, dtype=torch.long)
            params = generated
        return super().forward(input, params=params, **kwargs)

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out_dtype = input.dtype
        if _samples_half_in_float32(input):
            input = input.float()

        B, _, H, W = input.shape
        num_steps = self._validate_num_steps(flags["num_steps"])
        work_dtype = torch.float64 if input.dtype == torch.float64 else torch.float32
        steps_x = _to_device_nonblocking(params["steps_x"], input.device, work_dtype)
        steps_y = _to_device_nonblocking(params["steps_y"], input.device, work_dtype)
        if steps_x.shape[-1] != num_steps or steps_y.shape[-1] != num_steps:
            raise ValueError(
                f"Expected parameter step length {num_steps}, got steps_x={steps_x.shape[-1]} "
                f"and steps_y={steps_y.shape[-1]}."
            )

        normalized = flags["normalized"]
        map_x_1d = _build_axis_map(steps_x, W, num_steps, normalized)
        map_y_1d = _build_axis_map(steps_y, H, num_steps, normalized)

        map_x = map_x_1d[:, None, :].expand(B, H, W)
        map_y = map_y_1d[:, :, None].expand(B, H, W)

        resample_mode = Resample.get(flags["resample"]).name.lower()
        padding_mode = SamplePadding.get(flags["padding_mode"]).name.lower()
        return remap(
            input,
            map_x,
            map_y,
            mode=resample_mode,
            padding_mode=padding_mode,
            align_corners=flags["align_corners"],
            normalized_coordinates=False,
        ).to(out_dtype)

    def apply_non_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return masks unchanged when the probability gate skips the sample."""
        return input

    def transform_masks(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Default mask interpolation to ``'nearest'`` and keep ``align_corners`` unless explicitly overridden."""
        if kwargs.get("resample") is None and "resample" in (self.flags if flags is None else flags):
            kwargs["resample"] = Resample.get("nearest")
        if kwargs.get("align_corners") is None:
            kwargs.pop("align_corners", None)
        return super().transform_masks(input, params, flags, transform=transform, **kwargs)

    def apply_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Warp masks using the same pixel maps sampled for the input image."""
        return self.apply_transform(input, params=params, flags=flags, transform=transform)

    def apply_transform_box(
        self,
        input: Boxes,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Boxes:
        """Reject box inputs, which this non-rigid augmentation does not move."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support box inputs. See https://github.com/kornia/kornia/issues/4420."
        )

    def apply_transform_keypoint(
        self,
        input: Keypoints,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Keypoints:
        """Reject keypoint inputs, which this non-rigid augmentation does not move."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support keypoint inputs. See https://github.com/kornia/kornia/issues/4420."
        )

    def apply_transform_class(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return class labels unchanged."""
        return input

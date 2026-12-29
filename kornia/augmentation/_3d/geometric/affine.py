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

import math
import warnings
from typing import Any, Dict, Optional, Tuple, Union

import torch

from kornia.augmentation import random_generator as rg
from kornia.augmentation._3d.geometric.base import GeometricAugmentationBase3D
from kornia.constants import Resample
from kornia.core.check import _check_async
from kornia.core.utils import _to_device_nonblocking, _torch_grid_sample, is_compiling
from kornia.geometry.transform.imgwarp import (
    _get_affine_matrix3d,
    _pad_one_pixel_axes,
    _warp_affine3d_with_grid,
    warp_affine3d,
)

_RANDOM_AFFINE3D_ROTATION_SIGN_MESSAGE = (
    "Constructing `RandomAffine3D` with an asymmetric `degrees` range currently negates the sampled angles relative "
    "to `RandomRotation3D` and `rotate3d`. A future minor release will drop the negation so positive angles follow "
    "the right-hand rule like `RandomRotation3D` and `rotate3d`; replace each asymmetric `(a, b)` range with "
    "`(-b, -a)` after the flip to keep the current direction (kornia#4408)."
)


class RandomAffine3D(GeometricAugmentationBase3D):
    r"""Warp volumes by a random 3D affine transformation, applied per sample with probability ``p`` (default 0.5).

    ``output = RandomAffine3D(degrees, ...)(input)`` warps volumes of shape ``(B, C, D, H, W)`` about their center.

    Args:
        degrees: Range of yaw (x-axis), pitch (y-axis), roll (z-axis) to select from. The three
            are sampled independently and concatenated into one axis-angle vector, not composed
            as per-axis Euler rotations; see :class:`RandomRotation3D` for the convention.
            If degrees is a number, then yaw, pitch, roll will be generated from the range of (-degrees, +degrees).
            If degrees is a tuple of (min, max), then yaw, pitch, roll will be generated from the range of (min, max).
            If degrees is a list of floats [a, b, c], then yaw, pitch, roll will be generated from (-a, a), (-b, b)
            and (-c, c).
            If degrees is a list of tuple ((a, b), (m, n), (x, y)), then yaw, pitch, roll will be generated from
            (a, b), (m, n) and (x, y).
            Set to 0 to deactivate rotations.
        translate: tuple of maximum absolute fraction for horizontal, vertical and
            depthical translations (dx,dy,dz). For example translate=(a, b, c), then
            horizontal shift will be randomly sampled in the range -img_width * a < dx < img_width * a
            vertical shift will be randomly sampled in the range -img_height * b < dy < img_height * b.
            depthical shift will be randomly sampled in the range -img_depth * c < dz < img_depth * c.
            Will not translate by default.
        scale: scaling factor interval.
            If (a, b) represents isotropic scaling, the scale is randomly sampled from the range a <= scale <= b.
            If ((a, b), (c, d), (e, f)), the scale is randomly sampled from the range a <= scale_x <= b,
            c <= scale_y <= d, e <= scale_z <= f. Will keep original scale by default.
        shears: Range of degrees to select from.
            If shear is a number, a shear to the 6 facets in the range (-shear, +shear) will be applied.
            If shear is a tuple of 2 values, a shear to the 6 facets in the range (shear[0], shear[1]) will be applied.
            If shear is a tuple of 6 values, a shear to the i-th facet in the range (-shear[i], shear[i])
            will be applied.
            If shear is a tuple of 6 tuples, a shear to the i-th facet in the range (shear[i, 0], shear[i, 1])
            will be applied.
        resample: resample mode from "nearest" (0) or "bilinear" (1).
        same_on_batch: apply the same transformation across the batch.
        align_corners: interpolation flag.
        p: probability of applying the transformation to each sample.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
          to the batch form (False). Default: False.

    Shape:
        - Input: ``(C, D, H, W)`` or ``(B, C, D, H, W)``
        - Output: ``(B, C, D, H, W)``

    Note:
        Input torch.Tensor must be float and normalized into [0, 1] for the best differentiability support.

    Convention:
        See :class:`~kornia.augmentation.GeometricAugmentationBase3D` for the shared 3D geometry contract.

        - each sampled ``degrees`` triple ``(yaw, pitch, roll) = (rx, ry, rz)`` is **one axis-angle vector**
          in degrees and is converted into a single Rodrigues rotation, not composed as per-axis Euler
          rotations; see :class:`RandomRotation3D` for the convention.
        - A positive roll turns a displayed ``H x W`` slice counter-clockwise, and the rotation
          block is the transpose of :class:`RandomRotation3D`'s
          (`#4408 <https://github.com/kornia/kornia/issues/4408>`_).
        - the default is bilinear resampling with ``align_corners=False``.
        - a two-value ``scale=(a, b)`` is isotropic: one factor per sample is drawn from ``[a, b]`` and applied
          to all three axes, as the 2D :class:`~kornia.augmentation.RandomAffine` does. The three-pair form
          ``((a, b), (c, d), (e, f))`` draws each axis independently.
        - in :class:`~kornia.augmentation.container.AugmentationSequential` with ``data_keys=["input", "mask"]``,
          a categorical mask of shape ``(B, 1, D, H, W)`` follows the volume's sampling grid with nearest
          interpolation. Replaying the pair with ``params=`` uses the same per-sample decisions.

    .. warning::
        Constructing ``RandomAffine3D`` with an asymmetric ``degrees`` range emits a ``FutureWarning``: a future minor
        release will drop the internal angle negation so positive angles follow the right-hand rule like
        :class:`RandomRotation3D` and :func:`~kornia.geometry.transform.rotate3d`
        (`#4408 <https://github.com/kornia/kornia/issues/4408>`_). Symmetric ranges draw the same distribution before
        and after the flip and do not warn.

    See Also:
        - :class:`RandomRotation3D`: samples a 3D rotation without translation, scale or shear.
        - :class:`RandomAffine`: applies the corresponding transform to 2D images.

    Examples:
        >>> import torch
        >>> rng = torch.manual_seed(0)
        >>> input = torch.rand(1, 1, 3, 3, 3)
        >>> aug = RandomAffine3D((15., 20., 20.), p=1.)
        >>> aug(input), aug.transform_matrix
        (tensor([[[[[0.4503, 0.4763, 0.1680],
                   [0.2029, 0.4267, 0.3515],
                   [0.3195, 0.5436, 0.3706]],
        <BLANKLINE>
                  [[0.5255, 0.3508, 0.4858],
                   [0.0795, 0.1689, 0.4220],
                   [0.5306, 0.7234, 0.6879]],
        <BLANKLINE>
                  [[0.2971, 0.2746, 0.3471],
                   [0.4924, 0.4960, 0.6460],
                   [0.3187, 0.4556, 0.7596]]]]]), tensor([[[ 0.9722, -0.0603,  0.2262, -0.1381],
                 [ 0.1131,  0.9669, -0.2286,  0.1486],
                 [-0.2049,  0.2478,  0.9469,  0.0102],
                 [ 0.0000,  0.0000,  0.0000,  1.0000]]]))

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.rand(1, 3, 32, 32, 32)
        >>> aug = RandomAffine3D((15., 20., 20.), p=1.)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        degrees: Union[
            torch.Tensor,
            float,
            Tuple[float, float],
            Tuple[float, float, float],
            Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        ],
        translate: Optional[Union[torch.Tensor, Tuple[float, float, float]]] = None,
        scale: Optional[
            Union[
                torch.Tensor, Tuple[float, float], Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
            ]
        ] = None,
        shears: Union[
            torch.Tensor,
            float,
            Tuple[float, float],
            Tuple[float, float, float, float, float, float],
            Tuple[
                Tuple[float, float],
                Tuple[float, float],
                Tuple[float, float],
                Tuple[float, float],
                Tuple[float, float],
                Tuple[float, float],
            ],
            None,
        ] = None,
        resample: Union[str, int, Resample] = Resample.BILINEAR.name,
        same_on_batch: bool = False,
        align_corners: bool = False,
        p: float = 0.5,
        keepdim: bool = False,
    ) -> None:
        super().__init__(p=p, same_on_batch=same_on_batch, keepdim=keepdim)
        self.degrees = degrees
        self.shears = shears
        self.translate = translate
        self.scale = scale

        self.flags = {"resample": Resample.get(resample), "align_corners": align_corners}
        self._param_generator = rg.AffineGenerator3D(degrees, translate, scale, shears)
        if not torch.jit.is_scripting() and not torch.jit.is_tracing() and not is_compiling():
            samplers = (
                self._param_generator.yaw_sampler,
                self._param_generator.pitch_sampler,
                self._param_generator.roll_sampler,
            )
            if any(s.low.device.type != "meta" and bool((s.low + s.high != 0).any()) for s in samplers):
                warnings.warn(_RANDOM_AFFINE3D_ROTATION_SIGN_MESSAGE, FutureWarning, stacklevel=2)

    def compute_transformation(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any]
    ) -> torch.Tensor:
        # Inline ``deg2rad`` so the trace lowers to plain multiply (legacy ONNX has
        # no symbolic for ``aten::deg2rad`` at opset 20).
        deg2rad_factor: float = math.pi / 180.0
        transform: torch.Tensor = _get_affine_matrix3d(
            params["translations"],
            params["center"],
            params["scale"],
            params["angles"],
            params["sxy"] * deg2rad_factor,
            params["sxz"] * deg2rad_factor,
            params["syx"] * deg2rad_factor,
            params["syz"] * deg2rad_factor,
            params["szx"] * deg2rad_factor,
            params["szy"] * deg2rad_factor,
        )
        # Built from the CPU parameters, then moved once without waiting for the queued kernels.
        return _to_device_nonblocking(transform, input.device, input.dtype)

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not isinstance(transform, torch.Tensor):
            raise TypeError(f"Expected the transform to be a torch.Tensor. Got {type(transform)}")

        return warp_affine3d(
            input,
            transform[:, :3, :],
            (input.shape[-3], input.shape[-2], input.shape[-1]),
            flags["resample"].name.lower(),
            align_corners=flags["align_corners"],
        )

    def _transform_pair(
        self,
        input: torch.Tensor,
        mask: torch.Tensor,
        params: Dict[str, torch.Tensor],
        image_args: Dict[str, Any],
        mask_args: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a volume and its categorical mask at the same voxel coordinates."""
        if input.ndim != 5 or mask.shape != (input.shape[0], 1, *input.shape[-3:]) or mask.device != input.device:
            raise ValueError("A volume mask must have shape (B, 1, D, H, W) matching the volume on the same device.")
        self.validate_tensor(input)
        align = image_args.get("align_corners", self.flags["align_corners"])
        if (
            Resample.get(mask_args.get("resample", Resample.NEAREST)) != Resample.NEAREST
            or mask_args.get("align_corners") not in (None, align)
            or mask_args.keys() - {"resample", "align_corners"}
        ):
            raise ValueError("A categorical volume mask uses nearest sampling and the volume's affine parameters.")

        # Recomputing the matrix from float32 mask data misses the rounding of a half-precision image.
        params, flags = self._process_kwargs_to_params_and_flags(params, self.flags, **image_args)
        matrix = self.generate_transformation_matrix(input, params, flags)
        volume, grid = _warp_affine3d_with_grid(
            input, matrix[:, :3], input.shape[-3:], flags["resample"].name.lower(), "zeros", align
        )
        labels = mask
        if grid is not None:
            source = mask.to(grid.dtype)
            # An earlier child can narrow the volume after the container checked the labels.
            if mask.dtype == torch.float64 and grid.dtype == torch.float32:
                _check_async((source == mask).all(), "Volume mask labels must be exactly representable in float32.")
            if align:
                source = _pad_one_pixel_axes(source, "zeros")
            labels = _torch_grid_sample(source, grid, mode="nearest", align_corners=align).to(mask.dtype)
            # Release the three-coordinate grid before allocating the blended volume.
            del grid, source
        if self.p != 1.0 or self.p_batch != 1.0:
            gate = self._gate(params)
            volume = self._blend_by_prob(volume, input, gate)
            labels = self._blend_by_prob(labels, mask, gate)
        self._commit_state(transform_matrix=matrix)
        return volume, labels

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

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from kornia.augmentation import random_generator as rg
from kornia.augmentation._3d.geometric.base import GeometricAugmentationBase3D
from kornia.augmentation.utils.helpers import _pad_with_fill
from kornia.augmentation.utils.random import _with_generator
from kornia.constants import Resample
from kornia.core.utils import _to_device_nonblocking
from kornia.geometry import crop_by_transform_mat3d


def _crop_translation3d(input: torch.Tensor, params: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Return the matrix of a crop, which only moves the first ``src`` vertex onto the first ``dst`` vertex.

    Solving the perspective system from the eight vertices instead fails for a crop with a size-1 axis, whose
    vertices are coplanar (#4705).
    """
    # Half precision would round voxel offsets such as 257 (bfloat16) or 2049 (float16) before sampling.
    work_dtype = torch.promote_types(input.dtype, torch.float32)
    src = _to_device_nonblocking(params["src"], input.device, work_dtype)
    dst = _to_device_nonblocking(params["dst"], input.device, work_dtype)
    transform = torch.eye(4, device=src.device, dtype=src.dtype).repeat(src.shape[0], 1, 1)
    transform[:, :3, 3] = dst[:, 0] - src[:, 0]
    return transform


class RandomCrop3D(GeometricAugmentationBase3D):
    r"""Crop random 3D subvolumes, applied to a batch with probability ``p`` (default 1.0).

    ``output = RandomCrop3D(size, ...)(input)`` selects patches of ``(D, H, W)`` voxels.

    Args:
        p: probability of applying the transformation for the whole batch.
            When skipped, the input is returned without padding or cropping.
        size: Desired output size (out_d, out_h, out_w) of the crop.
            Must be a three-element tuple or list of integers, then
            out_d = size[0], out_h = size[1], out_w = size[2].
        padding: Optional padding on each border of the image.
            Default is None, i.e no padding. If a sequence of length 6 is provided, it is passed to F.pad as
            left, right, top, bottom, front, back borders respectively.
            If a sequence of length 3 is provided, it is used to F.pad left/right,
            top/bottom, front/back borders, respectively.
        pad_if_needed: It will F.pad the image if smaller than the
            desired size to avoid raising an exception. Since cropping is done
            after padding, the padding seems to be done at a random offset.
        fill: Voxel fill value for constant fill. Default is 0. A sequence gives one value per channel,
            so it must be as long as the input's channel dimension. This value is only used when the
            padding_mode is constant, and a sequence requires it.
        padding_mode: Type of padding, passed to F.pad. Should be: constant, reflect, replicate or circular.
            Default is constant.
        resample: resample mode from "nearest" (0) or "bilinear" (1).
        same_on_batch: apply the same transformation across the batch.
        align_corners: interpolation flag.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
          to the batch form (False).

    Shape:
        - Input: ``(C, D, H, W)`` or ``(B, C, D, H, W)``
        - Output: ``(B, C, out_d, out_h, out_w)``

    Note:
        Input torch.Tensor must be float and normalized into [0, 1] for the best differentiability support.

    Convention:
        See :class:`~kornia.augmentation.GeometricAugmentationBase3D` for the shared 3D geometry contract.

        - ``size`` and the output shape are ordered ``(D, H, W)``. A scalar ``padding`` expands to every side;
          three values expand as ``(left/right, top/bottom, front/back)``, and six are passed to
          :func:`torch.nn.functional.pad` as ``(left, right, top, bottom, front, back)`` before the crop is drawn.
        - ``transform_matrix`` maps original input ``(x, y, z)`` coordinates to the crop, including the
          left, top, and front translation from explicit padding and ``pad_if_needed``.
        - its ``p`` is a call-wide gate. Size validation uses the padded input even when the call is skipped: a
          crop larger than the padded volume along any axis, even by one voxel, raises; a crop equal to it is
          valid. An oversized crop raises ``ValueError`` naming ``size`` and the padded input spatial size.
          Unsupported size types, sequences with other than three elements, or Python or NumPy float elements
          raise ``TypeError`` naming ``size`` and the required integer ``(D, H, W)`` values (NumPy integers and
          0-d integer tensors are accepted);
          unlike :class:`CenterCrop3D`, an integer ``size`` remains unsupported
          (`#4417 <https://github.com/kornia/kornia/issues/4417>`_).
          A valid gated-off call returns the input unchanged -- unpadded, at the input shape rather than ``size`` --
          with an identity ``transform_matrix``.
          Defaults are bilinear resampling and ``align_corners=True``.

    See Also:
        - :class:`CenterCrop3D`: extracts the deterministic centered subvolume.
        - :class:`RandomCrop`: samples a fixed-size patch from a 2D image.

    Examples:
        >>> import torch
        >>> rng = torch.manual_seed(0)
        >>> inputs = torch.randn(1, 1, 3, 3, 3)
        >>> aug = RandomCrop3D((2, 2, 2), p=1.)
        >>> aug(inputs)
        tensor([[[[[-1.1258, -1.1524],
                   [-0.4339,  0.8487]],
        <BLANKLINE>
                  [[-1.2633,  0.3500],
                   [ 0.1665,  0.8744]]]]])

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.rand(1, 3, 32, 32, 32)
        >>> aug = RandomCrop3D((24, 24, 24), p=1.)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        size: Union[Tuple[int, int, int], List[int]],
        padding: Optional[Union[int, Tuple[int, int, int], Tuple[int, int, int, int, int, int]]] = None,
        pad_if_needed: Optional[bool] = False,
        fill: Union[float, Sequence[float]] = 0,
        padding_mode: str = "constant",
        resample: Union[str, int, Resample] = Resample.BILINEAR.name,
        same_on_batch: bool = False,
        align_corners: bool = True,
        p: float = 1.0,
        keepdim: bool = False,
    ) -> None:
        # Since PyTorch does not support ragged torch.Tensor. So cropping function happens batch-wisely.
        """Initialize the crop and validate its three integer dimensions."""
        super().__init__(p=1.0, same_on_batch=same_on_batch, p_batch=p, keepdim=keepdim)
        # `__index__` admits NumPy integers and 0-d integer tensors along with `int`, and rejects a Python or NumPy
        # float here rather than in grid sampling.
        if not isinstance(size, (tuple, list)) or len(size) != 3 or not all(hasattr(v, "__index__") for v in size):
            raise TypeError(f"`size` must be a three-element (D, H, W) sequence of integers. Got {size!r}.")
        self.flags = {
            "size": size,
            "padding": padding,
            "pad_if_needed": pad_if_needed,
            "padding_mode": padding_mode,
            "fill": fill,
            "resample": Resample.get(resample),
            "align_corners": align_corners,
        }
        self._param_generator = rg.CropGenerator3D(size, None)

    def _compute_padding(self, shape: Tuple[int, ...], flags: Dict[str, Any]) -> List[List[int]]:
        """Compute successive padding steps without modifying the input volume."""
        padding_steps: List[List[int]] = []
        depth, height, width = shape[-3:]
        padding = flags["padding"]
        if padding is not None:
            if isinstance(padding, int):
                padding = [padding, padding, padding, padding, padding, padding]
            elif isinstance(padding, (tuple, list)) and len(padding) == 3:
                padding = [padding[0], padding[0], padding[1], padding[1], padding[2], padding[2]]
            elif isinstance(padding, (tuple, list)) and len(padding) == 6:
                padding = [padding[0], padding[1], padding[2], padding[3], padding[4], padding[5]]
            else:
                raise ValueError(f"`padding` must be an integer, 3-element-list or 6-element-list. Got {padding}.")
            padding_steps.append(padding)
            depth += padding[4] + padding[5]
            height += padding[2] + padding[3]
            width += padding[0] + padding[1]

        if flags["pad_if_needed"] and depth < flags["size"][0]:
            padding_steps.append([0, 0, 0, 0, flags["size"][0] - depth, flags["size"][0] - depth])

        if flags["pad_if_needed"] and height < flags["size"][1]:
            padding_steps.append([0, 0, flags["size"][1] - height, flags["size"][1] - height, 0, 0])

        if flags["pad_if_needed"] and width < flags["size"][2]:
            padding_steps.append([flags["size"][2] - width, flags["size"][2] - width, 0, 0, 0, 0])

        return padding_steps

    def precrop_padding(self, input: torch.Tensor, flags: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        flags = self.flags if flags is None else flags
        # Keep fixed and automatic padding separate to preserve non-constant boundary values.
        for padding in self._compute_padding(tuple(input.shape), flags):
            input = _pad_with_fill(input, padding, flags["fill"], flags["padding_mode"])

        return input

    def compute_transformation(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any]
    ) -> torch.Tensor:
        transform = _crop_translation3d(input, params)
        for padding in self._compute_padding(tuple(input.shape), flags):
            transform[:, 0, 3] += padding[0]
            transform[:, 1, 3] += padding[2]
            transform[:, 2, 3] += padding[4]
        return transform.expand(input.shape[0], -1, -1)

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not isinstance(transform, torch.Tensor):
            raise TypeError(f"Expected the transform to be a torch.Tensor. Got {type(transform)}")

        # Resampling starts from the padded volume; the public matrix starts from the original input.
        transform = transform.clone()
        for padding in self._compute_padding(tuple(input.shape), flags):
            transform[:, :3, 3] -= (
                transform[:, :3, 0] * padding[0] + transform[:, :3, 1] * padding[2] + transform[:, :3, 2] * padding[4]
            )
        input = self.precrop_padding(input, flags)
        return crop_by_transform_mat3d(
            input.to(transform.dtype),
            transform,
            flags["size"],
            mode=flags["resample"].name.lower(),
            align_corners=flags["align_corners"],
        ).to(input.dtype)

    @_with_generator
    def forward_parameters(
        self, batch_shape: Tuple[int, ...], *, generator: torch.Generator | None = None
    ) -> Dict[str, torch.Tensor]:
        # Sample crop coordinates on the padded canvas, while keeping the skip path unpadded.
        padded_shape = list(batch_shape)
        for padding in self._compute_padding(batch_shape, self.flags):
            padded_shape[-3] += padding[4] + padding[5]
            padded_shape[-2] += padding[2] + padding[3]
            padded_shape[-1] += padding[0] + padding[1]
        return super().forward_parameters(tuple(padded_shape))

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

from kornia.augmentation import random_generator as rg
from kornia.augmentation._2d.geometric.base import GeometricAugmentationBase2D
from kornia.constants import Resample
from kornia.core.utils import _samples_half_in_float32, _to_device_nonblocking
from kornia.geometry.transform import crop_by_transform_mat
from kornia.geometry.transform.crop2d import _crop_translation


class CenterCrop(GeometricAugmentationBase2D):
    r"""Crop the centered patch of each image, applied to a batch with probability ``p`` (default 1.0).

    ``output = CenterCrop(size)(input)`` extracts a centered patch of size ``size`` from images of shape
    ``(B, C, H, W)``. Use :class:`RandomCrop` to sample the crop position instead.

    Args:
        size: Desired output size (out_h, out_w) of the crop.
            If integer,  out_h = out_w = size.
            If Tuple[int, int], out_h = size[0], out_w = size[1].
        align_corners: interpolation flag.
        resample: The interpolation mode.
        p: probability of applying the transformation for the whole batch.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
                        to the batch form (False).
        cropping_mode: The used algorithm to crop. ``slice`` will use advanced slicing to extract the torch.Tensor based
                       on the sampled indices. ``resample`` will use `warp_affine` using the affine transformation
                       to extract and resize at once. Use `slice` for efficiency, or `resample` for proper
                       differentiability.

    Shape:
        - Input: ``(C, H, W)`` or ``(B, C, H, W)``, Optional: ``(B, 3, 3)``
        - Output: ``(B, C, out_h, out_w)``

    .. note::
        This function internally uses :func:`kornia.geometry.transform.crop_by_boxes`.

    Convention:
        See :class:`~kornia.augmentation.GeometricAugmentationBase2D` for coordinates, defaults and inverse.
        ``size`` accepts an integer for a square crop or an ``(height, width)`` tuple, unlike
        :class:`RandomCrop` and :class:`RandomResizedCrop` (`#4417 <https://github.com/kornia/kornia/issues/4417>`_).

        ``cropping_mode="slice"`` indexes the input and returns a copy, so writing to the result leaves the input
        unchanged. ``cropping_mode="resample"`` warps with the configured ``resample`` and ``align_corners``. Both
        modes support ``inverse()``, which warps the crop back onto the original canvas with the inverse of
        ``transform_matrix`` (zero padding unless the call passes ``padding_mode``) and cannot restore discarded
        data.

    .. image:: _static/img/CenterCrop.png

    See Also:
        - :class:`RandomCrop`: samples a crop position for each selected image.
        - :class:`CenterCrop3D`: extracts a centered subvolume.

    Examples:
        >>> import torch
        >>> rng = torch.manual_seed(0)
        >>> inputs = torch.randn(1, 1, 4, 4)
        >>> inputs
        tensor([[[[-1.1258, -1.1524, -0.2506, -0.4339],
                  [ 0.8487,  0.6920, -0.3160, -2.1152],
                  [ 0.3223, -1.2633,  0.3500,  0.3081],
                  [ 0.1198,  1.2377,  1.1168, -0.2473]]]])
        >>> aug = CenterCrop(2, p=1., cropping_mode="resample")
        >>> out = aug(inputs)
        >>> out
        tensor([[[[ 0.6920, -0.3160],
                  [-1.2633,  0.3500]]]])
        >>> aug.inverse(out, padding_mode="border")
        tensor([[[[ 0.6920,  0.6920, -0.3160, -0.3160],
                  [ 0.6920,  0.6920, -0.3160, -0.3160],
                  [-1.2633, -1.2633,  0.3500,  0.3500],
                  [-1.2633, -1.2633,  0.3500,  0.3500]]]])

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.randn(1, 3, 32, 32)
        >>> aug = CenterCrop(2, p=1., cropping_mode="resample")
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        size: Union[int, Tuple[int, int]],
        align_corners: bool = True,
        resample: Union[str, int, Resample] = Resample.BILINEAR.name,
        p: float = 1.0,
        keepdim: bool = False,
        cropping_mode: str = "slice",
    ) -> None:
        # same_on_batch is always True for CenterCrop
        # Since PyTorch does not support ragged torch.Tensor. So cropping function happens batch-wisely.
        super().__init__(p=1.0, same_on_batch=True, p_batch=p, keepdim=keepdim)
        if isinstance(size, tuple):
            self.size = (size[0], size[1])
        elif isinstance(size, int):
            self.size = (size, size)
        else:
            raise TypeError(f"Invalid size type. Expected int or tuple[int, int]. Got: {type(size)}.")

        self.flags = {
            "resample": Resample.get(resample),
            "cropping_mode": cropping_mode,
            "align_corners": align_corners,
            "size": self.size,
            "padding_mode": "zeros",
        }

    def generate_parameters(self, batch_shape: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
        return rg.center_crop_generator(batch_shape[0], batch_shape[-2], batch_shape[-1], self.size, self.device)

    def compute_transformation(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any]
    ) -> torch.Tensor:
        if flags["cropping_mode"] in ("resample", "slice"):
            # Half corners cannot hold a start past 256 (bfloat16) or 2048 (float16), so the matrix stays float32.
            coord_dtype = torch.promote_types(input.dtype, torch.float32)
            src = _to_device_nonblocking(params["src"], input.device, coord_dtype)
            dst = _to_device_nonblocking(params["dst"], input.device, coord_dtype)
            transform = _crop_translation(src, dst)
            return transform.expand(input.shape[0], -1, -1)
        raise NotImplementedError(f"Not supported type: {flags['cropping_mode']}.")

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if flags["cropping_mode"] == "resample":  # uses bilinear interpolation to crop
            if not isinstance(transform, torch.Tensor):
                raise TypeError(f"Expected the `transform` be a torch.Tensor. Got {type(transform)}.")

            # crop_by_transform_mat casts the matrix to the image dtype, which would round the float32 crop again.
            out_dtype = input.dtype
            if _samples_half_in_float32(input):
                input = input.float()
            return crop_by_transform_mat(
                input,
                transform[:, :2, :],
                self.size,
                flags["resample"].name.lower(),
                "zeros",
                flags["align_corners"],
            ).to(out_dtype)
        if flags["cropping_mode"] == "slice":  # uses advanced slicing to crop
            # A centered crop of a static size is deterministic: the crop box is uniform across
            # the batch and depends only on the (symbolic) input shape, so slice directly instead
            # of routing through `crop_by_indices`, whose `x.unique()` uniformity probe and
            # `int(coord_tensor[i])` indexing break torch.compile fullgraph. The offsets match
            # `center_crop_generator` (`int(dim/2 - size/2)` == `(dim - size) // 2` for size <=
            # dim, which the generator guarantees) and the slice equals the requested size, so
            # this is byte-identical. The slice is a view of the caller's tensor, so return a copy:
            # writing to the output must not modify the input, matching `RandomCrop`/`RandomResizedCrop`
            # in slice mode and `resample` mode (#4413). `contiguous()` is not enough, because a
            # full-size or rows-only crop can already be contiguous and would come back as the view.
            crop_h, crop_w = int(flags["size"][0]), int(flags["size"][1])
            top = (input.shape[-2] - crop_h) // 2
            left = (input.shape[-1] - crop_w) // 2
            return input[..., top : top + crop_h, left : left + crop_w].clone()
        raise NotImplementedError(f"Not supported type: {flags['cropping_mode']}.")

    def inverse_transform(
        self,
        input: torch.Tensor,
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
        size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if size is None:
            size = self.size
        if not isinstance(transform, torch.Tensor):
            raise TypeError(f"Expected the `transform` be a torch.Tensor. Got {type(transform)}.")
        out_dtype = input.dtype
        if _samples_half_in_float32(input):
            input = input.float()
        return crop_by_transform_mat(
            input,
            transform[:, :2, :],
            size,
            flags["resample"].name.lower(),
            flags["padding_mode"],
            flags["align_corners"],
        ).to(out_dtype)

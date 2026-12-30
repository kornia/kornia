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
from kornia.geometry.boxes import Boxes
from kornia.geometry.transform import elastic_transform2d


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
        This is a dense backward sampling field with no ``transform_matrix`` or ``inverse``. A ``mask`` data key
        is resampled through the same field; keypoint and box data keys raise ``NotImplementedError``, even at
        ``p=0`` (`#4420 <https://github.com/kornia/kornia/issues/4420>`_).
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

    def apply_transform_box(
        self,
        input: Boxes,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Boxes:
        """Reject box inputs, which this augmentation does not move."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support box inputs. See https://github.com/kornia/kornia/issues/4420."
        )

    def apply_transform_class(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process class tags corresponding to the inputs that are transformed."""
        return input

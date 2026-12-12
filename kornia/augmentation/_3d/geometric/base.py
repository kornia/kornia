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

from kornia.augmentation._3d.base import RigidAffineAugmentationBase3D
from kornia.constants import Resample


class GeometricAugmentationBase3D(RigidAffineAugmentationBase3D):
    r"""Build a 3D coordinate transform, applied per sample with probability ``p`` (default 0.5).

    ``output = MyAugmentation(...)(input)`` warps volumes of shape ``(B, C, D, H, W)`` once a subclass implements
    ``compute_transformation`` and ``apply_transform``. The 3D base does not support image inversion.
    Use :class:`IntensityAugmentationBase3D` for an operation that changes voxel values without moving coordinates.

    See the Convention block on :class:`~kornia.augmentation.AugmentationBase3D`.

    Args:
        p: probability for applying an augmentation. This param controls the augmentation probabilities
          element-wise for a batch.
        p_batch: probability for applying an augmentation to a batch. This param controls the augmentation
          probabilities batch-wise.
        same_on_batch: apply the same transformation across the batch.
        keepdim: whether to keep the output shape the same as input ``True`` or broadcast it to the batch
          form ``False``.

    Convention:
        - subclasses record a source-to-destination ``(B, 4, 4)`` voxel-coordinate matrix. Coordinates are
          ordered ``(x, y, z)``, while volume tensor axes are ``(D, H, W)``. The source frame is the original
          input, including for crops with pre-padding. Resampling follows the matrix under either
          ``align_corners`` setting.
          Matrices use the input dtype, so integer voxel translations are rounded when that dtype cannot represent
          them exactly.
        - a zero-parameter :class:`RandomAffine3D` or :class:`RandomRotation3D` warp reproduces its input up to
          roundoff in every floating dtype: a ``float16``/``bfloat16`` warp builds its grid and samples in
          ``float32`` on every device (`#5751 <https://github.com/kornia/kornia/issues/5751>`_,
          `#5814 <https://github.com/kornia/kornia/issues/5814>`_).

    See Also:
        - :class:`AugmentationBase3D`: base class for general 3D augmentations.

    """

    def apply_non_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process masks corresponding to the inputs that are no transformation applied."""
        return input

    def transform_masks(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if "resample" not in kwargs and "resample" in (self.flags if flags is None else flags):
            kwargs["resample"] = Resample.get("nearest")

        return super().transform_masks(input, params, flags, transform=transform, **kwargs)

    def apply_transform_mask(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process masks corresponding to the inputs that are transformed."""
        mask_flags = dict(flags)
        mask_flags.setdefault("resample", Resample.get("nearest"))
        if "align_corners" in mask_flags and mask_flags["align_corners"] is None:
            mask_flags["align_corners"] = self.flags.get("align_corners", False)

        return self.apply_transform(input, params, mask_flags, transform)

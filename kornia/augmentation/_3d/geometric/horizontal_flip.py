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
from torch import Tensor

from kornia.augmentation._3d.geometric.base import GeometricAugmentationBase3D
from kornia.constants import DataKey
from kornia.core.check import _UNSIGNED_AS_SIGNED
from kornia.core.ops import _device_literal


class RandomHorizontalFlip3D(GeometricAugmentationBase3D):
    r"""Flip 3D volumes horizontally, applied per sample with probability ``p`` (default 0.5).

    ``output = RandomHorizontalFlip3D(...)(input)`` reverses the ``W`` axis of selected volumes shaped
    ``(B, C, D, H, W)``.

    Args:
        p: probability of applying the transformation to each sample.
        same_on_batch: apply the same transformation across the batch.
        keepdim: whether to keep the output shape the same as input ``True`` or broadcast it
          to the batch form ``False``.

    Shape:
        - Input: ``(C, D, H, W)`` or ``(B, C, D, H, W)``
        - Output: ``(B, C, D, H, W)``

    Note:
        Input tensor must be float and normalized into [0, 1] for the best differentiability support.

    Convention:
        See :class:`~kornia.augmentation.GeometricAugmentationBase3D` for the shared 3D geometry contract.

        - flips the width ``W`` axis (tensor axis ``-1``, coordinate ``x``). Its matrix maps ``x`` to
          ``W - 1 - x`` in inclusive voxel coordinates, rounded where the dtype cannot
          represent it (see the base).
        - in :class:`~kornia.augmentation.container.AugmentationSequential` with ``data_keys=["input", "mask"]``,
          a categorical mask of shape ``(B, 1, D, H, W)`` reuses the volume's per-sample flip decisions and
          reverses its width axis exactly, preserving labels and dtype. Replaying the pair with ``params=`` uses
          the same decisions.

    See Also:
        - :class:`RandomHorizontalFlip`: reverses image columns in 2D.
        - :class:`RandomVerticalFlip3D`: reverses the height axis.
        - :class:`RandomDepthicalFlip3D`: reverses the depth axis.

    Examples:
        >>> import torch
        >>> x = torch.eye(3).repeat(3, 1, 1)
        >>> seq = RandomHorizontalFlip3D(p=1.0)
        >>> seq(x), seq.transform_matrix
        (tensor([[[[[0., 0., 1.],
                   [0., 1., 0.],
                   [1., 0., 0.]],
        <BLANKLINE>
                  [[0., 0., 1.],
                   [0., 1., 0.],
                   [1., 0., 0.]],
        <BLANKLINE>
                  [[0., 0., 1.],
                   [0., 1., 0.],
                   [1., 0., 0.]]]]]), tensor([[[-1.,  0.,  0.,  2.],
                 [ 0.,  1.,  0.,  0.],
                 [ 0.,  0.,  1.,  0.],
                 [ 0.,  0.,  0.,  1.]]]))

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.rand(1, 3, 32, 32, 32)
        >>> aug = RandomHorizontalFlip3D(p=1.)
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(self, same_on_batch: bool = False, p: float = 0.5, keepdim: bool = False) -> None:
        super().__init__(p=p, same_on_batch=same_on_batch, keepdim=keepdim)
        # Non-strict export on torch 2.5 wraps children in proxy subclasses. Check the
        # original type here so a user subclass with different geometry stays unsupported.
        self._supports_paired_mask = type(self) is RandomHorizontalFlip3D

    def compute_transformation(self, input: Tensor, params: Dict[str, Tensor], flags: Dict[str, Any]) -> Tensor:
        w: int = input.shape[-1]
        # Filled on the device in eager mode: a ``torch.tensor`` literal copies from the host and waits for queued
        # kernels. ``torch.jit.trace`` can pass the size as a 0-d tensor, which keeps the literal.
        flip_mat: Tensor = (
            _device_literal(
                [[-1, 0, 0, w - 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device=input.device, dtype=input.dtype
            )
            if isinstance(w, int)
            else torch.tensor(
                [[-1, 0, 0, w - 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device=input.device, dtype=input.dtype
            )
        )
        return flip_mat.expand(input.shape[0], 4, 4)

    def apply_transform(
        self, input: Tensor, params: Dict[str, Tensor], flags: Dict[str, Any], transform: Optional[Tensor] = None
    ) -> Tensor:
        return torch.flip(input, [-1])

    def _transform_pair(
        self, volume: Tensor, mask: Tensor, params: Dict[str, Tensor], input_args: Dict[str, Any]
    ) -> tuple[Tensor, Tensor]:
        if volume.ndim != 5 or mask.shape != (volume.shape[0], 1, *volume.shape[-3:]) or mask.device != volume.device:
            raise ValueError("A volume mask must have shape (B, 1, D, H, W) matching the volume on the same device.")
        # Export skips the module cache. Capture the selection on this call after hooks and
        # input overrides have run, keeping the child module's usual tensor return value.
        gates: list[Tensor] = []
        image = self(volume, params=params, data_keys=[DataKey.INPUT], _paired_gates=gates, **input_args)
        if not gates:
            raise RuntimeError("The horizontal flip did not provide a selection for its paired mask.")
        return image, self._apply_paired_mask(mask, gates[0])

    def _process_kwargs_to_params_and_flags(
        self, params: Optional[Dict[str, Tensor]] = None, flags: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> tuple[Dict[str, Tensor], Dict[str, Any]]:
        gates = kwargs.pop("_paired_gates", None)
        params, flags = super()._process_kwargs_to_params_and_flags(params, flags, **kwargs)
        if gates is not None:
            gates.append(self._gate(params))
        return params, flags

    def _apply_paired_mask(self, mask: Tensor, gate: Tensor) -> Tensor:
        """Flip a paired categorical mask horizontally using the volume's effective per-sample gate."""
        # PyTorch 2.5.1 CPU kernels for ``flip`` and ``where`` reject uint16/uint32/uint64;
        # view as same-width signed integers for the exact bit-preserving reorder/select.
        signed_dtype = _UNSIGNED_AS_SIGNED.get(mask.dtype)
        work = mask.contiguous().view(signed_dtype) if signed_dtype is not None else mask
        flipped = torch.flip(work, [-1])
        if self.p == 1.0 and self.p_batch == 1.0:
            return flipped.view(mask.dtype) if signed_dtype is not None else flipped
        out = self._blend_by_prob(flipped, work, gate)
        return out.view(mask.dtype) if signed_dtype is not None else out

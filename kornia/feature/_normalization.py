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

from collections import OrderedDict
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from kornia.feature._layout import _mark_patch_convolutions, _patch_conv_layout


def _mark_float32_statistics(module: nn.Module) -> None:
    """Mark a ``BatchNorm2d`` layer so its running statistics stay in float32 under ``float16``."""
    module._descriptor_float32_statistics = True
    for name in ("running_mean", "running_var"):
        tensor = getattr(module, name, None)
        if tensor is not None and tensor.dtype == torch.float16:
            setattr(module, name, tensor.float())


def _refresh_float16_param_cast(module: nn.Module, _incompatible_keys: object) -> None:
    """Keep cached ``_float16_param_cast`` aligned after ``load_state_dict(..., assign=True)``."""
    module._float16_param_cast = any(p.dtype == torch.float16 for p in module.parameters())


class _Float32StatisticsSequential(nn.Sequential):
    """Sequential container keeping marked ``BatchNorm2d`` running statistics in float32 for half inputs.

    Marked layers keep their parameters (``weight`` and ``bias``, when present) in the model's dtype so
    parameters stay single-dtype, while ``running_mean`` and ``running_var`` stay in float32 under ``float16``
    conversion and recover from the original float32 buffer during ``.half()`` / ``.to(torch.float16)``.
    """

    def __init__(self, *args: nn.Module | OrderedDict[str, nn.Module]) -> None:
        super().__init__(*args)
        for module in self:
            if getattr(module, "_descriptor_float32_statistics", False):
                _mark_float32_statistics(module)
                module._float16_param_cast = any(p.dtype == torch.float16 for p in module.parameters())
                if not getattr(module, "_float32_statistics_load_hook", False):
                    module.register_load_state_dict_post_hook(_refresh_float16_param_cast)
                    module._float32_statistics_load_hook = True

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "_Float32StatisticsSequential":
        statistics = tuple(
            tensor
            for module in self
            if getattr(module, "_descriptor_float32_statistics", False)
            for tensor in (module.running_mean, module.running_var)
        )
        converted_param_dtypes: list[torch.dtype] = []

        def convert(tensor: torch.Tensor) -> torch.Tensor:
            converted = fn(tensor)
            if isinstance(tensor, nn.Parameter) and converted.is_floating_point():
                converted_param_dtypes.append(converted.dtype)
            if converted.dtype == torch.float16 and any(tensor is statistic for statistic in statistics):
                # Recover from the original buffer: promoting an already-overflowed value cannot restore it.
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted

        result = super()._apply(convert, recurse=recurse)
        if converted_param_dtypes:
            is_half = any(dtype == torch.float16 for dtype in converted_param_dtypes)
            for module in result:
                if getattr(module, "_descriptor_float32_statistics", False):
                    module._float16_param_cast = is_half
        return result

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        for module in self:
            if getattr(module, "_descriptor_float32_statistics", False) and isinstance(module, nn.BatchNorm2d):
                if isinstance(input, torch.Tensor):
                    has_float16_param = (module.weight is not None and module.weight.dtype == torch.float16) or (
                        module.bias is not None and module.bias.dtype == torch.float16
                    )
                    use_float32 = input.dtype == torch.float16 and (
                        has_float16_param or (module.weight is None and module.bias is None)
                    )
                    out_dtype = input.dtype
                else:
                    # Symbolic tracing passes a Proxy whose dtype cannot drive control flow; rely on the flag.
                    use_float32 = bool(getattr(module, "_float16_param_cast", False))
                    out_dtype = torch.float16
                if use_float32:
                    if module.weight is None and module.bias is None:
                        input = module(input.float()).to(out_dtype)
                    else:
                        exponential_average_factor = 0.0 if module.momentum is None else module.momentum
                        if module.training and module.track_running_stats and module.num_batches_tracked is not None:
                            module.num_batches_tracked.add_(1)
                            if module.momentum is None:
                                exponential_average_factor = 1.0 / float(module.num_batches_tracked)
                        bn_training = (
                            True
                            if module.training
                            else ((module.running_mean is None) and (module.running_var is None))
                        )
                        running_mean = (
                            module.running_mean if not module.training or module.track_running_stats else None
                        )
                        running_var = module.running_var if not module.training or module.track_running_stats else None
                        weight = module.weight.float() if module.weight is not None else None
                        bias = module.bias.float() if module.bias is not None else None
                        # MPS also requires the input and running statistics to have the same dtype.
                        input = F.batch_norm(
                            input.float(),
                            running_mean,
                            running_var,
                            weight,
                            bias,
                            bn_training,
                            exponential_average_factor,
                            module.eps,
                        ).to(out_dtype)
                    continue
            input = module(input)
        return input


class _DescriptorSequential(_Float32StatisticsSequential):
    """Keep a descriptor's final BatchNorm statistics and computation in float32 for half inputs.

    Each convolution also receives its input in the layout ``_patch_conv_layout`` picks for the device.
    """

    def __init__(self, *args: nn.Module | OrderedDict[str, nn.Module]) -> None:
        # Sequential slices share modules. Only the original descriptor's final norm is protected;
        # a slice ending at an earlier BatchNorm must not change that shared layer's dtype.
        if args and isinstance(args[-1], nn.BatchNorm2d) and not (len(args) == 1 and isinstance(args[0], OrderedDict)):
            _mark_float32_statistics(args[-1])
        super().__init__(*args)

    def __prepare_scriptable__(self) -> "_DescriptorSequential":
        _mark_patch_convolutions(self)
        return self

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        for module in self:
            # SOSNet's leading InstanceNorm2d returns the default layout, so the layout is set per convolution; a
            # convolution's output already has it, which makes the later calls free. A scripted loop also needs the
            # mark (see _mark_patch_convolutions). Ruff's SIM114 would merge the two tests with ``or``, which
            # TorchScript rejects.
            if isinstance(module, nn.Conv2d):  # noqa: SIM114
                input = _patch_conv_layout(input)
            elif getattr(module, "_patch_conv_input", False):
                input = _patch_conv_layout(input)
            if getattr(module, "_descriptor_float32_statistics", False) and input.dtype == torch.float16:
                # MPS also requires the input and running statistics to have the same dtype.
                input = module(input.float()).to(input.dtype)
            else:
                input = module(input)
        return input

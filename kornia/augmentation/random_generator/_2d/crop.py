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

from typing import Dict, Optional, Tuple, Union

import torch
from torch.distributions import Uniform

from kornia.augmentation.random_generator.base import RandomGeneratorBase
from kornia.augmentation.utils import (
    _adapted_rsampling,
    _check_positive_int_or_traced,
    _common_param_check,
    _joint_range_check,
    _truncate_to_start,
)
from kornia.augmentation.utils.helpers import _constant_tensor
from kornia.augmentation.utils.random import _with_generator
from kornia.core.utils import _extract_device_dtype, _to_device_nonblocking
from kornia.geometry.bbox import bbox_generator

__all__ = ["CropGenerator", "ResizedCropGenerator", "center_crop_generator"]


class CropGenerator(RandomGeneratorBase):
    r"""Get parameters for ```crop``` transformation for crop transform.

    Args:
        size (tuple): Desired size of the crop operation, like (h, w).
            If torch.Tensor, it must be (B, 2).
        resize_to (tuple): Desired output size of the crop, like (h, w). If None, no resize will be performed.

    Returns:
        params Dict[str, torch.Tensor]: parameters to be passed for transformation.
            - src (torch.Tensor): cropping bounding boxes with a shape of (B, 4, 2).
            - dst (torch.Tensor): output bounding boxes with a shape (B, 4, 2).

    Note:
        The generated random numbers are not reproducible across different devices and dtypes. By default,
        the parameters will be generated on CPU in float32. This can be changed by calling
        ``self.set_rng_device_and_dtype(device="cuda", dtype=torch.float64)``.

    """

    def __init__(self, size: Union[Tuple[int, int], torch.Tensor], resize_to: Optional[Tuple[int, int]] = None) -> None:
        super().__init__()
        self.size = size
        self.resize_to = resize_to

    def __repr__(self) -> str:
        repr = f"crop_size={self.size}"
        if self.resize_to is not None:
            repr += f", resize_to={self.resize_to}"
        return repr

    def make_samplers(self, device: torch.device, dtype: torch.dtype) -> None:
        # The draw is truncated to a start position, so keep it in float32: half-precision
        # torch.rand on MPS can return exactly 1.0, which lands one past the last valid start (#4553).
        sampler_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.rand_sampler = Uniform(
            torch.tensor(0.0, device=device, dtype=sampler_dtype),
            torch.tensor(1.0, device=device, dtype=sampler_dtype),
        )

    @_with_generator
    def forward(
        self, batch_shape: Tuple[int, ...], same_on_batch: bool = False, *, generator: torch.Generator | None = None
    ) -> Dict[str, torch.Tensor]:
        return self._crop_parameters(batch_shape, same_on_batch, self.size)

    def _crop_parameters(
        self, batch_shape: Tuple[int, ...], same_on_batch: bool, crop_size: Union[Tuple[int, int], torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        batch_size = batch_shape[0]
        _common_param_check(batch_size, same_on_batch)
        _device, _dtype = _extract_device_dtype([crop_size if isinstance(crop_size, torch.Tensor) else None])
        # Checked before the empty-batch return so an empty batch rejects a negative size too.
        if isinstance(crop_size, (tuple, list)) and any(s < 0 for s in crop_size):
            raise ValueError(f"`size` must be non-negative. Got {crop_size!r}.")

        if batch_size == 0:
            return {
                "src": torch.zeros([0, 4, 2], device=_device, dtype=_dtype),
                "dst": torch.zeros([0, 4, 2], device=_device, dtype=_dtype),
            }

        input_size = (batch_shape[-2], batch_shape[-1])
        # The corners are computed in at least float32 and cast to a half ``_dtype`` at the end, so each is rounded
        # once: bfloat16 holds whole numbers exactly only up to 256, and a start drawn from a rounded size and
        # rounded again in the sum lands off the float32 corner. float32 and float64 keep their own dtype.
        _cdtype = torch.promote_types(_dtype, torch.float32)
        if not isinstance(crop_size, torch.Tensor):
            size = _constant_tensor(crop_size, device=_device, dtype=_cdtype).repeat(batch_size, 1)
            if size.shape != torch.Size([batch_size, 2]):
                raise AssertionError(
                    f"`size` must be a (height, width) pair of integers or a (B, 2) tensor. Got {crop_size!r}."
                )
        else:
            size = crop_size.to(device=_device, dtype=_cdtype)
        if size.shape != torch.Size([batch_size, 2]):
            raise AssertionError(
                "If `size` is a torch.Tensor, it must be shaped as (B, 2). "
                f"Got {size.shape} while expecting {torch.Size([batch_size, 2])}."
            )
        # Only check the (Python int) input size here; ``size`` comes from a validated positive
        # config value, and a per-forward ``(size > 0).all()`` sync would break torch.compile
        # fullgraph.
        if not (input_size[0] > 0 and input_size[1] > 0):
            raise AssertionError(f"Got non-positive input size. {input_size}.")
        size = size.floor()

        x_diff = input_size[1] - size[:, 1] + 1
        y_diff = input_size[0] - size[:, 0] + 1

        # Start point will be 0 if diff < 0
        x_diff = x_diff.clamp(0)
        y_diff = y_diff.clamp(0)

        # The draw is scaled and floored in the draw's dtype when that is the wider one: cast to a half ``size``
        # dtype first, a draw close to 1 rounds up to 1.0 and the start lands one past the last valid position.
        if same_on_batch:
            # If same_on_batch, select the first then repeat.
            x_start = _truncate_to_start(
                _adapted_rsampling((batch_size,), self.rand_sampler, same_on_batch, generator=self._generator),
                x_diff[0],
            )
            y_start = _truncate_to_start(
                _adapted_rsampling((batch_size,), self.rand_sampler, same_on_batch, generator=self._generator),
                y_diff[0],
            )
        else:
            x_start = _truncate_to_start(
                _adapted_rsampling((batch_size,), self.rand_sampler, same_on_batch, generator=self._generator), x_diff
            )
            y_start = _truncate_to_start(
                _adapted_rsampling((batch_size,), self.rand_sampler, same_on_batch, generator=self._generator), y_diff
            )
        crop_src = bbox_generator(
            x_start.view(-1).to(device=_device, dtype=_cdtype),
            y_start.view(-1).to(device=_device, dtype=_cdtype),
            torch.where(size[:, 1] == 0, torch.full((), input_size[1], device=_device, dtype=_cdtype), size[:, 1]),
            torch.where(size[:, 0] == 0, torch.full((), input_size[0], device=_device, dtype=_cdtype), size[:, 0]),
        ).to(_dtype)

        if self.resize_to is None:
            crop_dst = bbox_generator(
                torch.zeros(batch_size, device=_device, dtype=_cdtype),
                torch.zeros(batch_size, device=_device, dtype=_cdtype),
                size[:, 1],
                size[:, 0],
            ).to(_dtype)
            _output_size = size.to(dtype=torch.long)
        else:
            if not (
                len(self.resize_to) == 2
                and isinstance(self.resize_to[0], (int,))
                and isinstance(self.resize_to[1], (int,))
                and self.resize_to[0] > 0
                and self.resize_to[1] > 0
            ):
                raise AssertionError(f"`resize_to` must be a tuple of 2 positive integers. Got {self.resize_to}.")
            crop_dst = _constant_tensor(
                [
                    [
                        [0, 0],
                        [self.resize_to[1] - 1, 0],
                        [self.resize_to[1] - 1, self.resize_to[0] - 1],
                        [0, self.resize_to[0] - 1],
                    ]
                ],
                device=_device,
                dtype=_dtype,
            ).repeat(batch_size, 1, 1)
            _output_size = _constant_tensor(self.resize_to, device=_device, dtype=torch.long).expand(batch_size, -1)

        _input_size = _constant_tensor(input_size, device=_device, dtype=torch.long).expand(batch_size, -1)

        return {"src": crop_src, "dst": crop_dst, "input_size": _input_size, "output_size": _output_size}


class ResizedCropGenerator(CropGenerator):
    r"""Get cropping heights and widths for ```crop``` transformation for resized crop transform.

    Args:
        output_size (Tuple[int, int]): expected output size of each edge.
        scale (torch.Tensor): range of size of the origin size cropped with (2,) shape.
        ratio (torch.Tensor): range of aspect ratio of the origin aspect ratio cropped with (2,) shape.

    Returns:
        params Dict[str, torch.Tensor]: parameters to be passed for transformation.
            - src (torch.Tensor): cropping bounding boxes with a shape of (B, 4, 2).
            - dst (torch.Tensor): output bounding boxes with a shape of (B, 4, 2).
            - input_size (torch.Tensor): the input's (height, width), repeated to a shape of (B, 2).
            - output_size (torch.Tensor): ``output_size``, repeated to a shape of (B, 2).
            An empty batch gives ``src`` and ``dst`` of shape (0, 4, 2) and a ``size`` of shape (0, 2) instead.

    Note:
        The generated random numbers are not reproducible across different devices and dtypes.

    Examples:
        >>> _ = torch.manual_seed(42)
        >>> rcg = ResizedCropGenerator((30, 30), scale=torch.tensor([.7, 1.3]), ratio=torch.tensor([.9, 1.]))
        >>> out = rcg(torch.Size([1, 3, 3]))
        >>> out["src"]
        tensor([[[0., 0.],
                 [2., 0.],
                 [2., 2.],
                 [0., 2.]]])
        >>> out["dst"]
        tensor([[[ 0.,  0.],
                 [29.,  0.],
                 [29., 29.],
                 [ 0., 29.]]])
        >>> out["input_size"]
        tensor([[3, 3]])
        >>> out["output_size"]
        tensor([[30, 30]])

    """

    # Its ``make_samplers`` reads the values of a range, and its draws carry no gradient back to the range.
    _follows_ranges_in_forward = False

    def __init__(
        self,
        output_size: Tuple[int, int],
        scale: Union[torch.Tensor, Tuple[float, float]],
        ratio: Union[torch.Tensor, Tuple[float, float]],
    ) -> None:
        if not isinstance(output_size, (tuple, list)):
            raise TypeError(
                "`output_size` (`size` on RandomResizedCrop) must be a (height, width) tuple of 2 positive "
                f"integers. Got {output_size!r} of type {type(output_size).__name__}."
            )
        if not (
            len(output_size) == 2
            and isinstance(output_size[0], (int,))
            and isinstance(output_size[1], (int,))
            and output_size[0] > 0
            and output_size[1] > 0
        ):
            raise AssertionError(f"`output_size` must be a tuple of 2 positive integers. Got {output_size}.")
        super().__init__(size=output_size, resize_to=output_size)  # fake an intermedia crop size
        self.scale = scale
        self.ratio = ratio
        self.output_size = output_size

    def __repr__(self) -> str:
        return f"scale={self.scale}, resize_to={self.ratio}, output_size={self.output_size}"

    def make_samplers(self, device: torch.device, dtype: torch.dtype) -> None:
        scale = torch.as_tensor(self.scale, device=device, dtype=dtype)
        ratio = torch.as_tensor(self.ratio, device=device, dtype=dtype)
        _joint_range_check(scale, "scale")
        _joint_range_check(ratio, "ratio")
        # The draw is truncated to a start position, so keep it in float32: half-precision
        # torch.rand on MPS can return exactly 1.0, which lands one past the last valid start (#4553).
        sampler_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.rand_sampler = Uniform(
            torch.tensor(0.0, device=device, dtype=sampler_dtype),
            torch.tensor(1.0, device=device, dtype=sampler_dtype),
        )
        self.log_ratio_sampler = Uniform(torch.log(ratio[0]), torch.log(ratio[1]), validate_args=False)

    @_with_generator
    def forward(
        self, batch_shape: Tuple[int, ...], same_on_batch: bool = False, *, generator: torch.Generator | None = None
    ) -> Dict[str, torch.Tensor]:
        batch_size = batch_shape[0]
        size = (batch_shape[-2], batch_shape[-1])
        _device, _dtype = _extract_device_dtype([self.scale, self.ratio])

        if batch_size == 0:
            return {
                "src": torch.zeros([0, 4, 2], device=_device, dtype=_dtype),
                "dst": torch.zeros([0, 4, 2], device=_device, dtype=_dtype),
                "size": torch.zeros([0, 2], device=_device, dtype=_dtype),
            }

        # The candidate sizes are computed in at least float32 and cast to a half ``_dtype`` once they are whole
        # numbers. A float16 candidate area of a 256 x 256 crop or more overflows to inf and is rejected, so a large
        # float16 input fell back to the whole image, and a bfloat16 area that size rounds to 256-pixel steps.
        # float32 and float64 keep their own dtype.
        _cdtype = torch.promote_types(_dtype, torch.float32)
        rand_tensor = _to_device_nonblocking(
            _adapted_rsampling((batch_size, 10), self.rand_sampler, same_on_batch, generator=self._generator),
            _device,
            _cdtype,
        )
        scale_tensor = (
            self.scale.to(device=_device, dtype=_cdtype)
            if isinstance(self.scale, torch.Tensor)
            else _constant_tensor(self.scale, device=_device, dtype=_cdtype)
        )
        area = (rand_tensor * (scale_tensor[1] - scale_tensor[0]) + scale_tensor[0]) * size[0] * size[1]
        log_ratio = _to_device_nonblocking(
            _adapted_rsampling((batch_size, 10), self.log_ratio_sampler, same_on_batch, generator=self._generator),
            _device,
            _cdtype,
        )
        aspect_ratio = torch.exp(log_ratio)

        w = torch.sqrt(area * aspect_ratio).round().floor()
        h = torch.sqrt(area / aspect_ratio).round().floor()
        # Element-wise w, h condition. A candidate may equal the input size, as in torchvision's get_params.
        cond = ((0 < w) * (w <= size[1]) * (0 < h) * (h <= size[0])).int()

        # torch.argmax is not reproducible across devices: https://github.com/pytorch/pytorch/issues/17738
        # Here, we will select the first occurrence of the duplicated elements.
        # ``max`` over an integer (not bool) tensor: ONNX ``ReduceMax`` has no bool overload.
        cond_bool, argmax_dim1 = ((cond.cumsum(1) == 1) & cond.bool()).int().max(1)
        cond_bool = cond_bool.bool()
        h_out = h[torch.arange(0, batch_size, device=_device, dtype=torch.long), argmax_dim1]
        w_out = w[torch.arange(0, batch_size, device=_device, dtype=torch.long), argmax_dim1]

        # Fallback crop size for samples where no candidate crop fit (``cond_bool`` False). The
        # fallback size is a compile-time constant (from ``size`` and ``self.ratio``), so compute it
        # unconditionally and select branchlessly with ``torch.where`` — dropping the
        # ``if not cond_bool.all()`` device sync keeps the generator torch.compile fullgraph. When
        # every candidate fit, ``where`` returns ``h_out``/``w_out`` unchanged (byte-identical).
        # As in torchvision's get_params: ``ratio`` is width / height, so an input narrower than min(ratio) keeps
        # its full width, one wider than max(ratio) keeps its full height, and one in range is kept whole.
        in_ratio = float(size[1]) / float(size[0])
        _min = float(self.ratio.detach().min()) if isinstance(self.ratio, torch.Tensor) else min(self.ratio)
        _max = float(self.ratio.detach().max()) if isinstance(self.ratio, torch.Tensor) else max(self.ratio)
        if in_ratio < _min:
            w_ct = torch.full((), size[1], device=_device, dtype=_cdtype)
            h_ct = torch.round(w_ct / _min)
        elif in_ratio > _max:
            h_ct = torch.full((), size[0], device=_device, dtype=_cdtype)
            w_ct = torch.round(h_ct * _max)
        else:  # whole image
            h_ct = torch.full((), size[0], device=_device, dtype=_cdtype)
            w_ct = torch.full((), size[1], device=_device, dtype=_cdtype)
        h_ct = h_ct.floor()
        w_ct = w_ct.floor()

        h_out = torch.where(cond_bool, h_out, h_ct)
        w_out = torch.where(cond_bool, w_out, w_ct)

        # Clamp crop size to input size to prevent out-of-bounds crops
        h_out = torch.clamp(h_out, min=1, max=size[0])
        w_out = torch.clamp(w_out, min=1, max=size[1])

        # The drawn crop sizes are this call's, so they are passed on rather than stored on the generator, whose
        # ``size`` stays the output size it was built with. They stay in ``_cdtype`` until the corners are built.
        params = self._crop_parameters(batch_shape, same_on_batch, torch.stack([h_out, w_out], dim=1))
        params["src"] = params["src"].to(_dtype)
        params["dst"] = params["dst"].to(_dtype)
        return params


def center_crop_generator(
    batch_size: int,
    height: int,
    width: int,
    size: Tuple[int, int],
    device: Union[str, torch.device, None] = None,
) -> Dict[str, torch.Tensor]:
    r"""Get parameters for ```center_crop``` transformation for center crop transform.

    Args:
        batch_size (int): the torch.Tensor batch size.
        height (int) : height of the image.
        width (int): width of the image.
        size (tuple): Desired output size of the crop, like (h, w).
        device (Union[str, torch.device, None]): the device on which the random numbers will be generated. Default: cpu.

    Returns:
        params Dict[str, torch.Tensor]: parameters to be passed for transformation.
            - src (torch.Tensor): cropping bounding boxes with a shape of (B, 4, 2).
            - dst (torch.Tensor): output bounding boxes with a shape (B, 4, 2).

    Note:
        No random number will be generated.

    """
    if device is None:
        device = torch.device("cpu")
    _common_param_check(batch_size)
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"Input size must be a tuple/list of length 2. Got {size}")
    if size[0] < 0 or size[1] < 0:
        raise ValueError(f"Crop size must be non-negative. Got {size}.")
    _check_positive_int_or_traced(height, "height")
    _check_positive_int_or_traced(width, "width")
    if isinstance(height, int) and isinstance(width, int) and not (height >= size[0] and width >= size[1]):
        raise AssertionError(f"Crop size must be smaller than input size. Got ({height}, {width}) and {size}.")

    # unpack input sizes
    dst_h, dst_w = size
    src_h, src_w = height, width

    # compute start/end offsets
    dst_h_half = dst_h / 2
    dst_w_half = dst_w / 2
    src_h_half = src_h / 2
    src_w_half = src_w / 2

    start_x = int(src_w_half - dst_w_half)
    start_y = int(src_h_half - dst_h_half)

    end_x = start_x + dst_w - 1
    end_y = start_y + dst_h - 1

    # [y, x] origin
    # top-left, top-right, bottom-right, bottom-left
    points_src: torch.Tensor = _constant_tensor(
        [[[start_x, start_y], [end_x, start_y], [end_x, end_y], [start_x, end_y]]], device=device, dtype=torch.long
    ).expand(batch_size, -1, -1)

    # [y, x] destination
    # top-left, top-right, bottom-right, bottom-left
    points_dst: torch.Tensor = _constant_tensor(
        [[[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]]], device=device, dtype=torch.long
    ).expand(batch_size, -1, -1)

    _input_size = _constant_tensor((height, width), device=device, dtype=torch.long).expand(batch_size, -1)
    _output_size = _constant_tensor(size, device=device, dtype=torch.long).expand(batch_size, -1)

    return {"src": points_src, "dst": points_dst, "input_size": _input_size, "output_size": _output_size}

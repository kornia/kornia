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

"""Soft-argmax over whole heatmaps and sliding windows, and quadratic refinement of 3D scale-space maxima."""

from __future__ import annotations

import math
import warnings
from functools import cache
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from kornia.core.utils import is_compiling, is_exporting
from kornia.geometry.conversions import normalize_pixel_coordinates, normalize_pixel_coordinates3d
from kornia.geometry.grid import create_meshgrid, create_meshgrid3d

from .dsnt import _check_positive_temperature, spatial_expectation2d, spatial_softmax2d
from .nms import nms3d

# Flat offsets for gathering the full 3x3x3 neighbourhood of a voxel.
# Layout: patch[k] = inp[bc, d+dd, h+dh, w+dw]  where
#   k = (dd+1)*9 + (dh+1)*3 + (dw+1),  center k=13.
_PATCH_DD_VALUES = (-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1)
_PATCH_DH_VALUES = (-1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1)
_PATCH_DW_VALUES = (-1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1)
# Row-major H followed by H with successive columns replaced by the RHS (for packed Cramer solve).
_CRAMER_INDEX_VALUES = (
    0,
    3,
    4,
    3,
    1,
    5,
    4,
    5,
    2,
    6,
    3,
    4,
    7,
    1,
    5,
    8,
    5,
    2,
    0,
    6,
    4,
    3,
    7,
    5,
    4,
    8,
    2,
    0,
    3,
    6,
    3,
    1,
    7,
    4,
    5,
    8,
)
# Patch tap indices for packed 3D finite differences on CUDA.
_DERIV_INDEX_VALUES = (14, 16, 22, 12, 10, 4, 17, 23, 25, 15, 21, 19, 11, 5, 7, 9, 3, 1)


# Entries are never evicted, so no block is freed under a pending cross-stream read (5 small tensors per device).
@cache
def _cached_long_tensor(values: tuple[int, ...], device: torch.device) -> torch.Tensor:
    # Build outside inference mode: an inference tensor in the cache would make later autograd calls fail when
    # index_select saves indices for backward. Synchronize once on CUDA so later calls on any stream can read it.
    with torch.inference_mode(False):
        tensor = torch.tensor(values, device=device, dtype=torch.long)
    if tensor.is_cuda:
        torch.cuda.current_stream(tensor.device).synchronize()
    return tensor


def _long_tensor_on(values: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Return a cached constant int64 index tensor on ``device`` outside graph capture."""
    if (
        torch.jit.is_scripting()
        or torch.jit.is_tracing()
        or is_compiling()
        or is_exporting()
        or torch._C._are_functorch_transforms_active()
    ):
        return torch.tensor(values, device=device, dtype=torch.long)
    return _cached_long_tensor(values, device)


def _patch_offsets_3d(hw: int, w: int, device: torch.device) -> torch.Tensor:
    """Compute flat 3x3x3 neighbourhood offsets on ``device`` without host-to-device copies."""
    return (
        _long_tensor_on(_PATCH_DD_VALUES, device) * hw
        + _long_tensor_on(_PATCH_DH_VALUES, device) * w
        + _long_tensor_on(_PATCH_DW_VALUES, device)
    )


def _warn_strict_maxima_bonus() -> None:
    # stacklevel 3 names the caller of the public function or module constructor that received the argument.
    warnings.warn(
        "`strict_maxima_bonus` is deprecated since kornia 0.9.0 and is ignored: no bonus is added to the returned "
        "values. The argument will be removed in a future release. To keep only strict maxima, select them with a "
        "`kornia.geometry.subpix.nms3d` mask.",
        DeprecationWarning,
        stacklevel=3,
    )


def _get_window_grid_kernel2d(h: int, w: int, device: Optional[torch.device] = None) -> torch.Tensor:
    r"""Generate a kernel to with window coordinates, residual to window center.

    Args:
         h: kernel height.
         w: kernel width.
         device: device, on which generate.

    Returns:
        conv_kernel [2x1xhxw]

    """
    if device is None:
        device = torch.device("cpu")
    # pixel offsets from the window center, (k - 1) / 2 per axis, as _get_center_kernel2d averages to
    window_grid2d = create_meshgrid(h, w, False, device=device)
    window_grid2d = window_grid2d - torch.tensor([(w - 1) / 2, (h - 1) / 2], device=device, dtype=window_grid2d.dtype)
    return window_grid2d.permute(3, 0, 1, 2)


def _get_center_kernel2d(h: int, w: int, device: Optional[torch.device] = None) -> torch.Tensor:
    r"""Generate a kernel to return center coordinates, when applied with F.conv2d to 2d coordinates grid.

    Args:
        h: kernel height.
        w: kernel width.
        device: device, on which generate.

    Returns:
        conv_kernel [2x2xhxw].

    """
    if device is None:
        device = torch.device("cpu")
    center_kernel = torch.zeros(2, 2, h, w, device=device)

    #  If the size is odd, we have one pixel for center, if even - 2
    if h % 2 != 0:
        h_i1 = h // 2
        h_i2 = (h // 2) + 1
    else:
        h_i1 = (h // 2) - 1
        h_i2 = (h // 2) + 1
    if w % 2 != 0:
        w_i1 = w // 2
        w_i2 = (w // 2) + 1
    else:
        w_i1 = (w // 2) - 1
        w_i2 = (w // 2) + 1
    center_kernel[(0, 1), (0, 1), h_i1:h_i2, w_i1:w_i2] = 1.0 / float((h_i2 - h_i1) * (w_i2 - w_i1))
    return center_kernel


def _get_center_kernel3d(d: int, h: int, w: int, device: Optional[torch.device] = None) -> torch.Tensor:
    r"""Generate a kernel to return center coordinates, when applied with F.conv2d to 3d coordinates grid.

    Args:
        d: kernel depth.
        h: kernel height.
        w: kernel width.
        device: device, on which generate.

    Returns:
        conv_kernel [3x3xdxhxw].

    """
    if device is None:
        torch.device("cpu")
    center_kernel = torch.zeros(3, 3, d, h, w, device=device)
    #  If the size is odd, we have one pixel for center, if even - 2
    if h % 2 != 0:
        h_i1 = h // 2
        h_i2 = (h // 2) + 1
    else:
        h_i1 = (h // 2) - 1
        h_i2 = (h // 2) + 1
    if w % 2 != 0:
        w_i1 = w // 2
        w_i2 = (w // 2) + 1
    else:
        w_i1 = (w // 2) - 1
        w_i2 = (w // 2) + 1
    if d % 2 != 0:
        d_i1 = d // 2
        d_i2 = (d // 2) + 1
    else:
        d_i1 = (d // 2) - 1
        d_i2 = (d // 2) + 1
    center_num = float((h_i2 - h_i1) * (w_i2 - w_i1) * (d_i2 - d_i1))
    center_kernel[(0, 1, 2), (0, 1, 2), d_i1:d_i2, h_i1:h_i2, w_i1:w_i2] = 1.0 / center_num
    return center_kernel


def _get_window_grid_kernel3d(d: int, h: int, w: int, device: Optional[torch.device] = None) -> torch.Tensor:
    r"""Generate a kernel to return coordinates, residual to window center.

    Args:
        d: kernel depth.
        h: kernel height.
        w: kernel width.
        device: device, on which generate.

    Returns:
        conv_kernel [3x1xdxhxw]

    """
    if device is None:
        device = torch.device("cpu")
    # voxel offsets from the window center, (k - 1) / 2 per axis, as _get_center_kernel3d averages to
    grid2d = create_meshgrid(h, w, False, device=device)
    grid2d = grid2d - torch.tensor([(w - 1) / 2, (h - 1) / 2], device=device, dtype=grid2d.dtype)
    z = (torch.arange(d, device=device, dtype=grid2d.dtype) - (d - 1) / 2).view(d, 1, 1, 1)
    grid3d = torch.cat([z.repeat(1, h, w, 1).contiguous(), grid2d.repeat(d, 1, 1, 1)], 3)
    return grid3d.permute(3, 0, 1, 2).unsqueeze(1)


class ConvSoftArgmax2d(nn.Module):
    r"""Compute a soft-argmax (x, y) per window; the module form of conv_soft_argmax2d.

    ``op = ConvSoftArgmax2d(kernel_size, stride, padding)`` stores the arguments of :func:`conv_soft_argmax2d`, and
    ``coords = op(heatmap)`` returns what that function returns for them: the ``(B, C, 2, H_out, W_out)`` window
    coordinates in ``(x, y)`` order, normalized by default, and with ``output_value=True`` the pair
    ``(coords, values)``.

    Convention:
        - See the convention block of :func:`~kornia.geometry.subpix.conv_soft_argmax2d`.

    See Also:
        - :func:`conv_soft_argmax2d`: the function form.
        - :class:`ConvSoftArgmax3d`: the module for ``(B, C, D, H, W)`` volumes, in voxels and with values by
          default.
        - :class:`SpatialSoftArgmax2d`: one soft-argmax per channel over the whole map.

    """

    def __init__(
        self,
        kernel_size: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (1, 1),
        temperature: torch.Tensor | float = 1.0,
        normalized_coordinates: bool = True,
        eps: float = 1e-8,
        output_value: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.temperature = temperature
        self.normalized_coordinates = normalized_coordinates
        self.eps = eps
        self.output_value = output_value

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(kernel_size={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"temperature={self.temperature}, "
            f"normalized_coordinates={self.normalized_coordinates}, "
            f"eps={self.eps}, "
            f"output_value={self.output_value})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Estimate local 2D coordinates from heatmap windows.

        The operation applies soft-argmax inside sliding windows. Instead of
        choosing the hard maximum location, it computes an expectation over
        window coordinates, which gives differentiable subpixel coordinates.

        Args:
            x: Heatmap tensor with shape ``(B, C, H, W)``, where
                :math:`B` is batch size, :math:`C` is the number of heatmap
                channels, :math:`H` is height, and :math:`W` is width.

        Returns:
            Coordinates from :func:`conv_soft_argmax2d`. If
            ``self.output_value`` is ``True``, returns ``(coords, values)``,
            where ``values`` are the corresponding window responses.
        """
        return conv_soft_argmax2d(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.temperature,
            self.normalized_coordinates,
            self.eps,
            self.output_value,
        )


class ConvSoftArgmax3d(nn.Module):
    r"""Compute a soft-argmax (d, x, y) per window; the module form of conv_soft_argmax3d.

    ``op = ConvSoftArgmax3d(kernel_size, stride, padding)`` stores the arguments of :func:`conv_soft_argmax3d`, and
    ``coords, values = op(volume)`` returns what that function returns for them: the ``(B, C, 3, D_out, H_out, W_out)``
    window coordinates in ``(d, x, y)`` order, in voxels by default, and the ``(B, C, D_out, H_out, W_out)``
    softmax-pooled values; with ``output_value=False``, the coordinates alone. Passing ``strict_maxima_bonus`` emits a
    :class:`DeprecationWarning` and has no effect.

    Convention:
        - See the convention block of :func:`~kornia.geometry.subpix.conv_soft_argmax3d`.

    See Also:
        - :func:`conv_soft_argmax3d`: the function form.
        - :class:`ConvSoftArgmax2d`: the module for ``(B, C, H, W)`` maps, normalized and without values by default.

    """

    def __init__(
        self,
        kernel_size: tuple[int, int, int] = (3, 3, 3),
        stride: int | tuple[int, int, int] = (1, 1, 1),
        padding: tuple[int, int, int] = (1, 1, 1),
        temperature: torch.Tensor | float = 1.0,
        normalized_coordinates: bool = False,
        eps: float = 1e-8,
        output_value: bool = True,
        strict_maxima_bonus: Optional[float] = None,
    ) -> None:
        super().__init__()
        if strict_maxima_bonus is not None:
            _warn_strict_maxima_bonus()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.temperature = temperature
        self.normalized_coordinates = normalized_coordinates
        self.eps = eps
        self.output_value = output_value

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(kernel_size={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"temperature={self.temperature}, "
            f"normalized_coordinates={self.normalized_coordinates}, "
            f"eps={self.eps}, "
            f"output_value={self.output_value})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Estimate local 3D coordinates from response-volume windows.

        Args:
            x: Response tensor with shape ``(B, C, D, H, W)``, where
                :math:`B` is batch size, :math:`C` is channel count,
                :math:`D` is depth or scale level, :math:`H` is height, and
                :math:`W` is width.

        Returns:
            Coordinates from :func:`conv_soft_argmax3d`. If
            ``self.output_value`` is ``True``, returns ``(coords, values)``;
            otherwise returns only coordinates.
        """
        return conv_soft_argmax3d(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.temperature,
            self.normalized_coordinates,
            self.eps,
            self.output_value,
        )


def _unfold3d(padded: torch.Tensor, kernel_size: tuple[int, int, int], stride: tuple[int, int, int]) -> torch.Tensor:
    """Unfold an already padded ``(N, 1, D, H, W)`` volume into ``(N, D_out, kz * ky * kx, H_out * W_out)`` windows.

    Each depth slice is unfolded like an image, then the slices are unfolded along depth, so the window values are in
    (depth, row, column) order.
    """
    n, _, d_p, h_p, w_p = padded.shape
    kz, ky, kx = kernel_size
    sz, sy, sx = stride
    columns = F.unfold(padded.reshape(n * d_p, 1, h_p, w_p), (ky, kx), stride=(sy, sx))
    num_windows = columns.shape[-1]
    columns = columns.view(n, d_p, ky * kx, num_windows)
    if torch.onnx.is_in_onnx_export():
        # The legacy TorchScript ONNX exporter cannot lower Tensor.unfold here. Strided depth slices give the same
        # windows, but they copy more than the view below, so only the export takes this path.
        last = sz * ((d_p - kz) // sz)
        columns = torch.stack([columns[:, i : i + last + 1 : sz] for i in range(kz)], dim=2)  # (N, D_out, kz, ky*kx, L)
        return columns.reshape(n, columns.shape[1], kz * ky * kx, num_windows)
    columns = columns.unfold(1, kz, sz)  # (N, D_out, ky * kx, L, kz)
    return columns.permute(0, 1, 4, 2, 3).reshape(n, columns.shape[1], kz * ky * kx, num_windows)


def conv_soft_argmax2d(
    input: torch.Tensor,
    kernel_size: tuple[int, int] = (3, 3),
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (1, 1),
    temperature: torch.Tensor | float = 1.0,
    normalized_coordinates: bool = True,
    eps: float = 1e-8,
    output_value: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    r"""Compute a soft-argmax (x, y) in every sliding window of a (B, C, H, W) heatmap.

    ``coords = conv_soft_argmax2d(heatmap)`` takes a ``(B, C, H, W)`` heatmap and returns, for every ``kernel_size``
    window at every ``stride``, the mean position of its pixels under the softmax of the window's values divided by
    ``temperature``: ``(B, C, 2, H_out, W_out)`` with ``(x, y)`` along dimension 2, normalized to :math:`[-1, 1]` by
    default or in pixels with ``normalized_coordinates=False``. With ``output_value=True`` it also returns the
    softmax-weighted mean value of each window, ``(B, C, H_out, W_out)``. The default ``(3, 3)`` window with stride 1
    and padding 1 gives ``H_out, W_out = H, W``. Each window locates its own peak; for one location per channel over
    the whole map, use :func:`spatial_soft_argmax2d`, and for ``(B, C, D, H, W)`` volumes, :func:`conv_soft_argmax3d`.

    .. math::
        xy(X) = \frac{\sum_{p \in X} (x_p, y_p) \exp(v_p / T)}{\sum_{p \in X} \exp(v_p / T)}

    .. math::
        val(X) = \frac{\sum_{p \in X} v_p \exp(v_p / T)}{\sum_{p \in X} \exp(v_p / T)}

    where :math:`X` is a window, :math:`(x_p, y_p)` the column and row of its pixel :math:`p`, :math:`v_p` the
    heatmap value there and :math:`T` the temperature.

    Convention:
        - Coordinates follow :ref:`Coordinates and sizes <coordinate-conventions>`. This function defaults to
          normalized, corner-aligned coordinates.
          :func:`conv_soft_argmax3d` defaults to pixel coordinates and ``output_value=True`` instead.
        - ``padding`` adds positions of zero weight, as if the input were padded with ``-inf``: a window that
          overhangs the border averages over its in-image pixels only.
        - Each window is the softmax of its own values: the exponent is shifted by the window's maximum, so a
          window's coordinates and value do not depend on the rest of the map, in float16 either. ``eps`` is
          accepted and has no effect (`#5020 <https://github.com/kornia/kornia/issues/5020>`_).

    Args:
        input: the given heatmap with shape ``(B, C, H, W)``.
        kernel_size: the size ``(ky, kx)`` of the window.
        stride: the stride of the window.
        padding: the padding added to each side of the input, at most half of ``kernel_size`` on every axis.
        temperature: softmax temperature: the input is divided by it; smaller is sharper. Must be positive.
          A tensor temperature is not checked under ``torch.compile`` or export.
        normalized_coordinates: whether to return the coordinates normalized in the range of :math:`[-1, 1]`.
            Otherwise, it will return the coordinates in the range of the input shape.
        eps: accepted for backward compatibility and ignored; every window's softmax denominator is at least 1.
        output_value: whether to also return the softmax-pooled value of each window.

    Returns:
        the coordinates of each window, ``(B, C, 2, H_out, W_out)`` with ``(x, y)`` along dimension 2, and with
        ``output_value=True`` also the softmax-pooled heatmap values, ``(B, C, H_out, W_out)``,

        where

         .. math::
             H_{out} = \left\lfloor\frac{H  + 2 \times \text{padding}[0] -
               (\text{kernel\_size}[0] - 1) - 1}{\text{stride}[0]} + 1\right\rfloor

         .. math::
             W_{out} = \left\lfloor\frac{W  + 2 \times \text{padding}[1] -
               (\text{kernel\_size}[1] - 1) - 1}{\text{stride}[1]} + 1\right\rfloor

    Raises:
        TypeError: if ``input`` is not a tensor.
        ValueError: if ``input`` is not 4D, if ``padding`` is negative or more than half of ``kernel_size`` on an
          axis, or if ``temperature`` is not positive.

    See Also:
        - :func:`conv_soft_argmax3d`: the same per-window soft-argmax over a ``(B, C, D, H, W)`` volume, returning
          ``(d, x, y)``, in voxels and with values by default.
        - :func:`spatial_soft_argmax2d`: one soft-argmax per channel, over the whole map.
        - :class:`ConvSoftArgmax2d`: the module form.
        - :func:`nms2d`: the strict local maxima of a window, at integer positions and without a softmax.

    Examples:
        >>> input = torch.randn(20, 16, 50, 32)
        >>> nms_coords, nms_val = conv_soft_argmax2d(input, (3,3), (2,2), (1,1), output_value=True)

    """
    if not torch.is_tensor(input):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")

    if not len(input.shape) == 4:
        raise ValueError(f"Invalid input shape, we expect BxCxHxW. Got: {input.shape}")

    _check_positive_temperature(temperature)

    b, c, h, w = input.shape
    ky, kx = kernel_size
    sy, sx = (stride, stride) if isinstance(stride, int) else stride
    py, px = (padding, padding) if isinstance(padding, int) else padding
    device: torch.device = input.device
    dtype: torch.dtype = input.dtype
    input = input.reshape(b * c, 1, h, w)

    center_kernel: torch.Tensor = _get_center_kernel2d(ky, kx, device).to(dtype)
    window_kernel: torch.Tensor = _get_window_grid_kernel2d(ky, kx, device).to(dtype)

    if not (0 <= 2 * py <= ky and 0 <= 2 * px <= kx):
        raise ValueError(
            f"padding must be non-negative and at most half of kernel_size. Got {padding} for kernel_size {kernel_size}"
        )

    # Softmax over each window on its own: `softmax` shifts every window by its own maximum, so the denominator is
    # at least 1 whatever the rest of the map holds and no `eps` is needed. A single `exp` map shifted by the
    # map-wide maximum underflowed for windows far below it and `eps` then pulled them to their centre (#5020).
    # The unfolded windows hold `kernel_size` values per output position. The map is divided by the temperature
    # before it is unfolded, so a tensor temperature broadcasts against the map as before, and padded with `-inf`
    # logits, which carry no weight.
    n = b * c
    h_out = (h + 2 * py - ky) // sy + 1
    w_out = (w + 2 * px - kx) // sx + 1
    logits = F.unfold(F.pad(input / temperature, [px, px, py, py], value=float("-inf")), kernel_size, stride=stride)
    weights = torch.softmax(logits, dim=1)

    # We need to output also coordinates
    # Pooled window center coordinates. The grid covers the padded input and carries the coordinates on into the
    # padding: with an even kernel_size and padding = k / 2, a border window's centre straddles a padded pixel,
    # and a zero-padded grid would average 0 into it instead of -1 or W. The offset is applied before the cast, so a
    # float16 or bfloat16 coordinate is rounded once, as on an unpadded grid.
    grid_global: torch.Tensor = create_meshgrid(h + 2 * py, w + 2 * px, False, device)
    grid_global = grid_global - torch.tensor([px, py], device=device, dtype=grid_global.dtype)
    grid_global = grid_global.to(dtype).permute(0, 3, 1, 2)

    grid_global_pooled = F.conv2d(grid_global, center_kernel, stride=stride)

    # Coordinates of maxima residual to window center: the softmax-weighted pixel offsets of each window
    offsets = window_kernel.reshape(2, ky * kx)
    coords_max = (offsets @ weights).view(n, 2, h_out, w_out) + grid_global_pooled.expand(n, 2, h_out, w_out)
    # [:,:, 0, ...] is x
    # [:,:, 1, ...] is y

    if normalized_coordinates:
        coords_max = normalize_pixel_coordinates(coords_max.permute(0, 2, 3, 1), h, w)
        coords_max = coords_max.permute(0, 3, 1, 2)

    # Back B*C -> (b, c)
    coords_max = coords_max.view(b, c, 2, coords_max.size(2), coords_max.size(3))

    if not output_value:
        return coords_max

    # Padded positions have value 0 here and weight 0, so they do not enter the pooled value.
    windows = F.unfold(F.pad(input, [px, px, py, py]), kernel_size, stride=stride)
    x_softmaxpool = (weights * windows).sum(1).view(b, c, h_out, w_out)
    return coords_max, x_softmaxpool


def conv_soft_argmax3d(
    input: torch.Tensor,
    kernel_size: tuple[int, int, int] = (3, 3, 3),
    stride: int | tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int] = (1, 1, 1),
    temperature: torch.Tensor | float = 1.0,
    normalized_coordinates: bool = False,
    eps: float = 1e-8,
    output_value: bool = True,
    strict_maxima_bonus: Optional[float] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    r"""Compute a soft-argmax (d, x, y) in every sliding window of a (B, C, D, H, W) volume.

    ``coords, values = conv_soft_argmax3d(volume)`` takes a ``(B, C, D, H, W)`` volume and returns, for every
    ``kernel_size`` window at every ``stride``, the mean position of its voxels under the softmax of the window's
    values divided by ``temperature``, ``(B, C, 3, D_out, H_out, W_out)`` with ``(d, x, y)`` along dimension 2, and
    the softmax-weighted mean value of each window, ``(B, C, D_out, H_out, W_out)``. Unlike
    :func:`conv_soft_argmax2d`, it defaults to voxel coordinates and to returning the values; pass
    ``normalized_coordinates=True`` for :math:`[-1, 1]` coordinates and ``output_value=False`` for the coordinates
    alone. To refine only the strict maxima of a scale-space volume by a quadratic fit, use
    :func:`conv_quad_interp3d` instead.

    .. math::
        dxy(X) = \frac{\sum_{p \in X} (d_p, x_p, y_p) \exp(v_p / T)}{\sum_{p \in X} \exp(v_p / T)}

    .. math::
        val(X) = \frac{\sum_{p \in X} v_p \exp(v_p / T)}{\sum_{p \in X} \exp(v_p / T)}

    where :math:`X` is a window, :math:`(d_p, x_p, y_p)` the depth, column and row of its voxel :math:`p`,
    :math:`v_p` the heatmap value there and :math:`T` the temperature.

    Convention:
        - See the convention block of :func:`conv_soft_argmax2d`. Coordinates follow
          :ref:`Coordinates and sizes <coordinate-conventions>`; this function defaults to pixel coordinates.

    Args:
        input: the given heatmap with shape ``(B, C, D, H, W)``.
        kernel_size: the size ``(kd, ky, kx)`` of the window.
        stride: stride of the window, an ``int`` for every axis or a tuple ``(sd, sy, sx)``.
        padding: the padding added to each side of the input, at most half of ``kernel_size`` on every axis.
        temperature: softmax temperature: the input is divided by it; smaller is sharper. Must be positive.
          A tensor temperature is not checked under ``torch.compile`` or export.
        normalized_coordinates: whether to return the coordinates normalized in the range of :math:`[-1, 1]`.
            Otherwise, it will return the coordinates in the range of the input shape.
        eps: accepted for backward compatibility and ignored; every window's softmax denominator is at least 1.
        output_value: whether to also return the softmax-pooled value of each window.
        strict_maxima_bonus: deprecated since kornia 0.9.0 and ignored; passing it emits a
          :class:`DeprecationWarning`. Select strict maxima with :func:`~kornia.geometry.subpix.nms3d` instead.

    Returns:
        the coordinates of each window, ``(B, C, 3, D_out, H_out, W_out)`` with ``(d, x, y)`` along dimension 2, and
        with ``output_value=True`` (the default) also the softmax-pooled values, ``(B, C, D_out, H_out, W_out)``,

        where

         .. math::
             D_{out} = \left\lfloor\frac{D  + 2 \times \text{padding}[0] -
             (\text{kernel\_size}[0] - 1) - 1}{\text{stride}[0]} + 1\right\rfloor

         .. math::
             H_{out} = \left\lfloor\frac{H  + 2 \times \text{padding}[1] -
             (\text{kernel\_size}[1] - 1) - 1}{\text{stride}[1]} + 1\right\rfloor

         .. math::
             W_{out} = \left\lfloor\frac{W  + 2 \times \text{padding}[2] -
             (\text{kernel\_size}[2] - 1) - 1}{\text{stride}[2]} + 1\right\rfloor

    Raises:
        TypeError: if ``input`` is not a tensor.
        ValueError: if ``input`` is not 5D, if ``padding`` is negative or more than half of ``kernel_size`` on an
          axis, or if ``temperature`` is not positive.

    See Also:
        - :func:`conv_soft_argmax2d`: the same per-window soft-argmax over a ``(B, C, H, W)`` map, returning
          ``(x, y)``, normalized and without values by default.
        - :func:`conv_quad_interp3d`: refines only the strict maxima of a volume, by a quadratic fit.
        - :class:`ConvSoftArgmax3d`: the module form.

    Examples:
        >>> input = torch.randn(20, 16, 3, 50, 32)
        >>> nms_coords, nms_val = conv_soft_argmax3d(input, (3, 3, 3), (1, 2, 2), (0, 1, 1))

    """
    if strict_maxima_bonus is not None:
        _warn_strict_maxima_bonus()

    if not torch.is_tensor(input):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")

    if not len(input.shape) == 5:
        raise ValueError(f"Invalid input shape, we expect BxCxDxHxW. Got: {input.shape}")

    _check_positive_temperature(temperature)

    b, c, d, h, w = input.shape
    kz, ky, kx = kernel_size
    sz, sy, sx = (stride, stride, stride) if isinstance(stride, int) else stride
    pz, py, px = (padding, padding, padding) if isinstance(padding, int) else padding
    device: torch.device = input.device
    dtype: torch.dtype = input.dtype
    input = input.reshape(b * c, 1, d, h, w)

    center_kernel: torch.Tensor = _get_center_kernel3d(kz, ky, kx, device).to(dtype)
    window_kernel: torch.Tensor = _get_window_grid_kernel3d(kz, ky, kx, device).to(dtype)

    if not (0 <= 2 * pz <= kz and 0 <= 2 * py <= ky and 0 <= 2 * px <= kx):
        raise ValueError(
            f"padding must be non-negative and at most half of kernel_size. Got {padding} for kernel_size {kernel_size}"
        )

    # Softmax over each window on its own, as in conv_soft_argmax2d (#5020): the windows are unfolded slice by
    # slice and then along depth, holding `kernel_size` values per output position, in (depth, row, column) order
    # like the window kernel.
    n = b * c
    d_out = (d + 2 * pz - kz) // sz + 1
    h_out = (h + 2 * py - ky) // sy + 1
    w_out = (w + 2 * px - kx) // sx + 1
    pad = [px, px, py, py, pz, pz]
    logits = _unfold3d(F.pad(input / temperature, pad, value=float("-inf")), kernel_size, (sz, sy, sx))
    weights = torch.softmax(logits, dim=2)

    # We need to output also coordinates
    # Pooled window center coordinates, over the padded input as in conv_soft_argmax2d
    grid_global: torch.Tensor = create_meshgrid3d(d + 2 * pz, h + 2 * py, w + 2 * px, False, device=device)
    # channels are (depth, x, y)
    grid_global = grid_global - torch.tensor([pz, px, py], device=device, dtype=grid_global.dtype)
    grid_global = grid_global.to(dtype).permute(0, 4, 1, 2, 3)

    grid_global_pooled = F.conv3d(grid_global, center_kernel, stride=(sz, sy, sx))

    # Coordinates of maxima residual to window center: the softmax-weighted voxel offsets of each window
    offsets = window_kernel.reshape(3, kz * ky * kx)
    coords_max = (offsets @ weights).view(n, d_out, 3, h_out, w_out).transpose(1, 2)
    coords_max = coords_max + grid_global_pooled.expand(n, 3, d_out, h_out, w_out)
    # [:,:, 0, ...] is depth (scale)
    # [:,:, 1, ...] is x
    # [:,:, 2, ...] is y

    if normalized_coordinates:
        coords_max = normalize_pixel_coordinates3d(coords_max.permute(0, 2, 3, 4, 1), d, h, w)
        coords_max = coords_max.permute(0, 4, 1, 2, 3)

    # Back B*C -> (b, c)
    coords_max = coords_max.view(b, c, 3, coords_max.size(2), coords_max.size(3), coords_max.size(4))

    if not output_value:
        return coords_max

    windows = _unfold3d(F.pad(input, pad), kernel_size, (sz, sy, sx))
    x_softmaxpool = (weights * windows).sum(2).view(b, c, d_out, h_out, w_out)
    return coords_max, x_softmaxpool


def spatial_soft_argmax2d(
    input: torch.Tensor, temperature: Optional[torch.Tensor | float] = None, normalized_coordinates: bool = True
) -> torch.Tensor:
    r"""Compute one soft-argmax (x, y) per heatmap channel over the whole map.

    ``coords = spatial_soft_argmax2d(heatmap, temperature)`` takes a ``(B, N, H, W)`` heatmap and returns one ``(x, y)``
    per channel, ``(B, N, 2)``: the mean pixel position under the softmax of ``heatmap / temperature`` over all
    ``H x W`` pixels, normalized to :math:`[-1, 1]` by default or in pixels with ``normalized_coordinates=False``. It
    is a differentiable mean, not a maximum: it lands on the peak only when the peak dominates the map at the given
    temperature, and the rest of the map pulls it away otherwise. For one location per sliding window, use
    :func:`conv_soft_argmax2d`.

    Convention:
        - Coordinates follow :ref:`Coordinates and sizes <coordinate-conventions>`; this function defaults to
          normalized, corner-aligned coordinates.
        - It is ``spatial_expectation2d(spatial_softmax2d(input, temperature))``: the expected coordinate under the
          softmax of each whole :math:`H \times W` map, so two equal peaks that dominate the map give their midpoint,
          not either peak.

    Args:
        input: the given heatmap with shape ``(B, N, H, W)``.
        temperature: softmax temperature: the input is divided by it; smaller is sharper. Must be positive.
          ``None`` means ``1.0``. A tensor temperature is not checked under ``torch.compile`` or export.
        normalized_coordinates: whether to return the coordinates normalized in the range of :math:`[-1, 1]`.
            Otherwise, it will return the coordinates in the range of the input shape.

    Returns:
        the expected coordinates of each map with shape ``(B, N, 2)``.

    See Also:
        - :func:`spatial_softmax2d`: the softmax step alone, to inspect or reuse the probability maps.
        - :func:`spatial_expectation2d`: the expectation step alone, for maps that already sum to one.
        - :func:`conv_soft_argmax2d`: one soft-argmax per sliding window, for maps with several peaks.
        - :class:`SpatialSoftArgmax2d`: the module form.
        - :func:`render_gaussian2d`: the other direction, a Gaussian probability map around a given ``(x, y)``.

    Examples:
        >>> input = torch.tensor([[[
        ... [0., 0., 0.],
        ... [0., 10., 0.],
        ... [0., 0., 0.]]]])
        >>> spatial_soft_argmax2d(input, normalized_coordinates=False)
        tensor([[[1.0000, 1.0000]]])

    """
    input_soft: torch.Tensor = spatial_softmax2d(input, temperature)
    output: torch.Tensor = spatial_expectation2d(input_soft, normalized_coordinates)
    return output


class SpatialSoftArgmax2d(nn.Module):
    r"""Compute a soft-argmax (x, y) per channel; the module form of spatial_soft_argmax2d.

    ``op = SpatialSoftArgmax2d(temperature)`` stores the temperature, ``torch.tensor(1.0)`` for ``None``, and
    ``normalized_coordinates``, and ``coords = op(heatmap)`` returns
    ``spatial_soft_argmax2d(heatmap, temperature, normalized_coordinates)``: one ``(x, y)`` per channel of a
    ``(B, N, H, W)`` heatmap, ``(B, N, 2)``, normalized by default.

    Convention:
        - See the convention block of :func:`~kornia.geometry.subpix.spatial_soft_argmax2d`.

    See Also:
        - :func:`spatial_soft_argmax2d`: the function form.
        - :class:`ConvSoftArgmax2d`: one soft-argmax per sliding window instead of per channel.

    """

    def __init__(self, temperature: Optional[torch.Tensor | float] = None, normalized_coordinates: bool = True) -> None:
        super().__init__()
        if temperature is None:
            temperature = torch.tensor(1.0)
        self.temperature: torch.Tensor | float = temperature
        self.normalized_coordinates: bool = normalized_coordinates

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(temperature={self.temperature}, "
            f"normalized_coordinates={self.normalized_coordinates})"
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute one differentiable 2D coordinate per channel map.

        The full spatial map is converted into a probability distribution and
        the coordinate expectation is returned. This is a smooth alternative to
        taking the hard argmax of each heatmap.

        Args:
            input: Heatmap tensor with shape ``(B, C, H, W)``, where
                :math:`B` is batch size, :math:`C` is channel count,
                :math:`H` is height, and :math:`W` is width.

        Returns:
            Coordinate tensor from :func:`spatial_soft_argmax2d`. Coordinate
            values are normalized or pixel-based according to
            ``self.normalized_coordinates``.
        """
        return spatial_soft_argmax2d(input, self.temperature, self.normalized_coordinates)


def _scale_to_unit_hessian(
    dxx: torch.Tensor,
    dyy: torch.Tensor,
    dss: torch.Tensor,
    dxy: torch.Tensor,
    dxs: torch.Tensor,
    dys: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Scale a Cramer system by the power of two that brings its largest Hessian magnitude to about 1.

    On a flat float32 image the Hessian entries are rounding noise of about 1e-15. Their determinants reach float32's
    smallest subnormal, and the relative floor ``eps * m**3`` underflows to 0, so tiny determinants count as solved,
    their shifts are inaccurate, and the backward of ``num / det``, ``(num / det) / det``, is inf: NaN behind the
    callers' masks, which then spreads to every pixel. Scaled, the largest Hessian magnitude is about 1. Cramer's shifts
    do not change when H and the right-hand side are scaled together, and a power of two scales every product exactly,
    so wherever the unscaled solve neither underflows nor overflows, the shifts and the ``solved`` mask stay the same,
    bit for bit. A factor above 1 is capped so that it takes the right-hand side no higher than ``2**64``: a tiny
    Hessian next to a large finite right-hand side would otherwise scale it to inf. The cap never scales a system
    down, so a large right-hand side alone leaves the system as it is.
    """

    def _exponent(*entries: torch.Tensor) -> torch.Tensor:
        magnitude = torch.stack([t.abs() for t in entries]).amax(0).detach()
        usable = torch.isfinite(magnitude) & (magnitude > 0)
        exponent = torch.floor(torch.log2(torch.where(usable, magnitude, torch.ones_like(magnitude))))
        # An unusable magnitude imposes no cap on the right-hand side.
        return torch.where(usable, exponent, torch.full_like(exponent, -math.inf))

    # The largest exponent whose power of two and its reciprocal are both normal numbers: 126 in float32.
    limit = -math.log2(torch.finfo(dxx.dtype).tiny)
    hessian = _exponent(dxx, dyy, dss, dxy, dxs, dys)
    hessian = torch.where(torch.isfinite(hessian), hessian, torch.zeros_like(hessian))
    # 2**-exponent scales max |H| to [1, 2). An upward factor stops at 2**(63 - exponent_r), which keeps max |r| below
    # 2**64; the cap is at most 0, so it never scales down a system the Hessian alone would leave as it is.
    exponent = torch.maximum(hessian, (_exponent(r0, r1, r2) - 63).clamp(max=0)).clamp(-limit, limit)
    # 2**-exponent. In eager mode, exp2 of a negative integer is one ulp below its power of two on MPS, and exp2 of a
    # non-negative integer and its reciprocal are exact: build the factor from those. (MPS inductor's exp2 is inexact
    # from 2**13; the refiners do not compile on MPS today.)
    power = torch.exp2(exponent.abs())
    factor = torch.where(exponent > 0, power.reciprocal(), power)
    return tuple(t * factor for t in (dxx, dyy, dss, dxy, dxs, dys, r0, r1, r2))


def _solve_cramer_sym3x3_cuda(
    dxx: torch.Tensor,
    dyy: torch.Tensor,
    dss: torch.Tensor,
    dxy: torch.Tensor,
    dxs: torch.Tensor,
    dys: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate four Cramer determinants together, preserving scalar operation order.

    Used only for CUDA float32/float64. Packing trades extra temporary storage for
    fewer launches; the scalar implementation is faster on CPU and retains the
    float16 solve's promotion behavior.

    All inputs must be 1-D tensors of the same length: the packed layout indexes
    a single batch dimension and silently reshapes anything wider.
    """
    system = torch.stack(_scale_to_unit_hessian(dxx, dyy, dss, dxy, dxs, dys, r0, r1, r2), 1)
    # Row-major H followed by H with successive columns replaced by the RHS.
    indices = _long_tensor_on(_CRAMER_INDEX_VALUES, dxx.device)
    a, b, c, d, e, f, g, h, i = system.index_select(1, indices).reshape(-1, 4, 9).unbind(2)
    determinants = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    det = determinants[:, 0:1]
    scale = system[:, :6].abs().amax(1, keepdim=True)
    solved = det.abs() > eps * scale * scale * scale
    shifts = determinants[:, 1:] / torch.where(solved, det, torch.ones_like(det))
    # An unsolved shift is 0, as in the scalar solve.
    shifts = torch.where(solved, shifts, torch.zeros_like(shifts))
    sx, sy, ss = shifts.unbind(1)
    return sx, sy, ss, solved[:, 0]


def _quadratic_derivatives3d(patch: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Pack x/y/scale finite differences from an N x 27 neighbourhood on CUDA."""
    indices = _long_tensor_on(_DERIV_INDEX_VALUES, patch.device)
    plus, minus, cross_a, cross_b, cross_c, cross_d = patch.index_select(1, indices).reshape(-1, 6, 3).unbind(1)
    gradient = 0.5 * (plus - minus)
    diagonal = plus - 2.0 * patch[:, 13:14] + minus
    mixed = 0.25 * (cross_a - cross_b - cross_c + cross_d)
    return (*gradient.unbind(1), *diagonal.unbind(1), *mixed.unbind(1))


def _solve_cramer_sym3x3(
    dxx: torch.Tensor,
    dyy: torch.Tensor,
    dss: torch.Tensor,
    dxy: torch.Tensor,
    dxs: torch.Tensor,
    dys: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve H * [sx, sy, ss]^T = [r0, r1, r2]^T via Cramer's rule.

    H is symmetric: H = [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]].
    All inputs are batched 1-D tensors of length N.

    Args:
        dxx: diagonal Hessian element (d²/dx²).
        dyy: diagonal Hessian element (d²/dy²).
        dss: diagonal Hessian element (d²/ds²).
        dxy: off-diagonal Hessian element (d²/dxdy).
        dxs: off-diagonal Hessian element (d²/dxds).
        dys: off-diagonal Hessian element (d²/dyds).
        r0: right-hand side component along x.
        r1: right-hand side component along y.
        r2: right-hand side component along s.
        eps: relative determinant floor. The system is treated as singular when
            ``|det| <= eps * m**3``, where ``m`` is the largest magnitude among the
            Hessian entries, so the test does not depend on the response amplitude.
            Near-singular systems can produce numerically unstable (huge) shifts.

    Returns:
        (sx, sy, ss, solved) where ``solved`` is a bool mask for well-conditioned
        systems (``|det| > eps * m**3``). The shifts of an unsolved system are 0.
    """
    # The packed solve indexes one batch dimension, while the scalar code below
    # is rank-agnostic. Dispatch only where the two agree, so a wider caller
    # keeps its shape instead of being silently flattened on CUDA alone.
    if dxx.is_cuda and dxx.ndim == 1 and dxx.dtype in (torch.float32, torch.float64):
        return _solve_cramer_sym3x3_cuda(dxx, dyy, dss, dxy, dxs, dys, r0, r1, r2, eps)

    # float16 is solved in float32 and the shifts are rounded once: the relative
    # floor of the scaled system, about 1e-7, is below float16's smallest normal
    # number (finfo.tiny is 6.1e-5). bfloat16 keeps float32's exponent range and
    # is solved in its own dtype, as before.
    in_dtype = dxx.dtype
    if in_dtype == torch.float16:
        dxx, dyy, dss = dxx.float(), dyy.float(), dss.float()
        dxy, dxs, dys = dxy.float(), dxs.float(), dys.float()
        r0, r1, r2 = r0.float(), r1.float(), r2.float()
    dxx, dyy, dss, dxy, dxs, dys, r0, r1, r2 = _scale_to_unit_hessian(dxx, dyy, dss, dxy, dxs, dys, r0, r1, r2)

    cf00 = dyy * dss - dys * dys  # cofactor M00
    cf01 = dxy * dss - dys * dxs  # cofactor M01
    cf02 = dxy * dys - dyy * dxs  # cofactor M02
    det = dxx * cf00 - dxy * cf01 + dxs * cf02
    # The determinant is cubic in the response amplitude, so the floor is relative to the largest Hessian entry:
    # an absolute floor rejected every well-conditioned fit of a low-amplitude response.
    scale = torch.stack((dxx.abs(), dyy.abs(), dss.abs(), dxy.abs(), dxs.abs(), dys.abs())).amax(0)
    solved = det.abs() > eps * scale * scale * scale
    # Avoid division by zero for singular/near-singular cases; outputs are discarded via solved.
    safe_det = torch.where(solved, det, torch.ones_like(det))
    sx = (r0 * cf00 - dxy * (r1 * dss - dys * r2) + dxs * (r1 * dys - dyy * r2)) / safe_det
    sy = (dxx * (r1 * dss - dys * r2) - r0 * cf01 + dxs * (dxy * r2 - r1 * dxs)) / safe_det
    ss = (dxx * (dyy * r2 - r1 * dys) - dxy * (dxy * r2 - r1 * dxs) + r0 * cf02) / safe_det
    # An unsolved shift is 0, not the numerator: on the scaled system that can exceed float16's range, and the callers
    # multiply it by the gradient before masking, where an inf would make the backward NaN.
    sx, sy, ss = (torch.where(solved, t, torch.zeros_like(t)) for t in (sx, sy, ss))

    if in_dtype == torch.float16:
        sx, sy, ss = sx.to(in_dtype), sy.to(in_dtype), ss.to(in_dtype)
    return sx, sy, ss, solved


def conv_quad_interp3d(
    input: torch.Tensor,
    n_iters: int = 5,
    strict_maxima_bonus: Optional[float] = None,
    max_subpixel_shift: float = 0.6,
    precomputed_nms_mask: Optional[torch.Tensor] = None,
    dilation_radius: int = 1,
    allow_scale_steps: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Refine 3D scale-space maxima by quadratic fit, precomputing the solve near each maximum.

    ``coords, values = conv_quad_interp3d(response)`` takes a ``(B, C, D, H, W)`` scale-space response, with the scale
    levels along ``D``, finds its strict ``3 x 3 x 3`` maxima with :func:`nms3d` (or reads ``precomputed_nms_mask``),
    and returns for every voxel its ``(d, x, y)`` coordinates, ``(B, C, 3, D, H, W)``, and its value,
    ``(B, C, D, H, W)``; only the refined maxima move off their grid index and change value. It solves the fit once
    for every voxel within ``dilation_radius`` of a maximum and then follows the moves by table lookup, which suits
    CUDA; :func:`iterative_quad_interp3d` solves again at each maximum on every iteration with no radius limit, which
    suits the CPU, and :class:`AdaptiveQuadInterp3d` picks between the two by device.

    For each NMS maximum the function fits a 3-D quadratic to the local
    :math:`3 \times 3 \times 3` neighbourhood and solves for the sub-voxel
    shift that maximises the fit.  When the shift along any axis exceeds
    ``max_subpixel_shift`` the integer centre is moved one step in that direction
    and the solve is repeated — up to ``n_iters`` times.

    Unlike a naive iterative approach, all Hessian solves are precomputed once at
    the start for every voxel of the **dilated NMS neighbourhood**, an
    L\ :math:`\infty` ball of radius ``dilation_radius`` around each maximum.  The
    iteration loop that follows contains **no data-dependent Python control flow**
    and no GPU→CPU synchronisation. Finding the maxima and their neighbourhoods,
    with ``torch.where`` on the mask and boolean indexing, does depend on the data:
    on CUDA it synchronises with the host, and a default ``torch.compile`` breaks
    the graph there; with ``torch._dynamo.config.capture_dynamic_output_shape_ops``
    enabled, as :class:`~kornia.feature.ScaleSpaceDetector` does when it compiles
    its subpix module, it is captured in one graph.

    The ``dilation_radius`` controls the precompute footprint and should be set
    to the maximum number of integer-centre moves expected per keypoint.  With the
    default ``max_subpixel_shift=0.6`` almost all keypoints converge within 1 move,
    so the default ``dilation_radius=1`` (i.e. :math:`3^3 = 27` positions per
    maximum) covers almost all of them.  Use ``dilation_radius=2`` (:math:`5^3 = 125`) for
    extra safety.  Setting it to ``n_iters`` gives the result of
    :func:`iterative_quad_interp3d`, but is much slower on large images.

    Convention:
        - ``coords_max`` follows :ref:`Coordinates and sizes <coordinate-conventions>` and holds absolute voxel
          indices of the input: only refined maxima move off their own grid index. At a refined maximum ``y_max`` is
          the quadratic fit's value at the refined point; non-maxima keep their input value.
        - A maximum is not refined, and keeps its grid coordinates, when the determinant of its fit's Hessian is at
          most ``1e-7 * m**3`` in magnitude, where ``m`` is the largest magnitude among the Hessian entries (so the
          test does not depend on the response amplitude), when a move would reach the border voxels, when its centre
          leaves the voxels precomputed for ``dilation_radius``, when the final shift exceeds ``1.5`` voxels on any
          axis, or when it still requires an integer-centre move on the last iteration. A volume with a side shorter
          than 3 is returned unrefined.

    Args:
        input: response pyramid with shape ``(B, C, D, H, W)``.
        n_iters: maximum number of localization iterations per keypoint. A keypoint that still moves on the
            last iteration has not converged and is rejected: it keeps its grid coordinates and input value.
        strict_maxima_bonus: deprecated since kornia 0.9.0 and ignored; passing it emits a
            :class:`DeprecationWarning`. Select strict maxima with ``precomputed_nms_mask`` or
            :func:`~kornia.geometry.subpix.nms3d` instead.
        max_subpixel_shift: threshold above which the integer centre is
            moved one step and another iteration is run.
        precomputed_nms_mask: optional bool tensor of shape
            ``(B, C, D, H, W)`` — pass the result of
            :func:`~kornia.geometry.subpix.nms3d` to skip the internal NMS call.
        dilation_radius: L\ :math:`\infty` radius (in voxels) of the neighbourhood
            around each NMS maximum where the Hessian solve is precomputed.
            Keypoints that move farther are rejected, keeping their grid coordinates
            and input value, unless the voxels they reach were precomputed for
            another maximum.
        allow_scale_steps: if ``True`` (default), the integer centre may also move
            along the scale (depth) axis; set to ``False`` to keep the integer centre
            on its original scale level. The sub-voxel scale shift is applied either way.

    Returns:
        Tuple ``(coords_max, y_max)``:

        * ``coords_max`` — shape ``(B, C, 3, D, H, W)``, refined
          ``[scale, x(width), y(height)]`` coordinates for each NMS maximum;
          non-maximum positions keep their grid coordinates.
        * ``y_max`` — shape ``(B, C, D, H, W)``, quadratically corrected
          response at each NMS maximum; other positions keep the input value.

    Raises:
        TypeError: if ``input`` is not a tensor.
        ValueError: if ``input`` is not 5D.

    See Also:
        - :func:`iterative_quad_interp3d`: solves again at each maximum on every iteration, with no radius limit and
          an optional ``max_candidates`` cap; faster on the CPU.
        - :class:`AdaptiveQuadInterp3d`: by default runs this function on CUDA and :func:`iterative_quad_interp3d`
          elsewhere.
        - :class:`ConvQuadInterp3d`: the module form.
        - :func:`nms3d`: the strict maxima this function refines; pass its mask as ``precomputed_nms_mask``.
        - :func:`conv_soft_argmax3d`: a softmax-weighted position in every window instead of a quadratic fit at the
          maxima.

    Example:
        >>> input = torch.randn(2, 3, 5, 64, 64)
        >>> coords, vals = conv_quad_interp3d(input, n_iters=5)
        >>> coords.shape
        torch.Size([2, 3, 3, 5, 64, 64])
        >>> vals.shape
        torch.Size([2, 3, 5, 64, 64])

    """
    if strict_maxima_bonus is not None:
        _warn_strict_maxima_bonus()
    if not torch.is_tensor(input):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")
    if input.ndim != 5:
        raise ValueError(f"Invalid input shape, expected BxCxDxHxW. Got: {input.shape}")

    B, C, D, H, W = input.shape
    device = input.device
    dtype = input.dtype
    BC = B * C
    DHW = D * H * W
    HW = H * W

    coords_max = torch.empty(B, C, 3, D, H, W, device=device, dtype=dtype)
    coords_max[:, :, 0] = torch.arange(D, device=device, dtype=dtype).view(D, 1, 1)
    coords_max[:, :, 1] = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)
    coords_max[:, :, 2] = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)
    y_max = input.clone()

    if D < 3 or H < 3 or W < 3:
        return coords_max, y_max

    # ── Step 1: NMS maxima ────────────────────────────────────────────────────
    nms_mask = precomputed_nms_mask if precomputed_nms_mask is not None else nms3d(input, (3, 3, 3), True)
    bc_idx, d_idx, h_idx, w_idx = torch.where(nms_mask.reshape(BC, D, H, W))
    N = bc_idx.shape[0]
    # Note: no early-return for N==0 — empty tensors flow through all ops as no-ops.

    # ── Step 2: dilate NMS positions — L∞ ball of radius dilation_radius ────────
    # Generates all voxels a keypoint could visit across n_iters shift steps.
    # With max_subpixel_shift=0.6, almost all keypoints converge in ≤1 integer move,
    # so dilation_radius=1 (27 positions per max) is sufficient in practice.
    r = dilation_radius
    offs = torch.arange(-r, r + 1, device=device, dtype=torch.long)  # (2r+1,)
    od, oh, ow = torch.meshgrid(offs, offs, offs, indexing="ij")  # each: (2r+1)³
    od = od.reshape(-1)  # (K,)  K = (2r+1)³
    oh = oh.reshape(-1)
    ow = ow.reshape(-1)
    K = od.shape[0]

    # Broadcast expand: (N,1) + (1,K) → (N*K,)
    d_dil = (d_idx.unsqueeze(1) + od.unsqueeze(0)).reshape(-1)
    h_dil = (h_idx.unsqueeze(1) + oh.unsqueeze(0)).reshape(-1)
    w_dil = (w_idx.unsqueeze(1) + ow.unsqueeze(0)).reshape(-1)
    bc_dil = bc_idx.unsqueeze(1).expand(-1, K).reshape(-1)

    # Keep only interior positions (Hessian needs ±1 neighbours in all dims).
    # Mask the flat voxel index once rather than masking bc/d/h/w separately:
    # each boolean-mask gather forces an aten::nonzero host sync on CUDA.
    keep = (d_dil >= 1) & (d_dil <= D - 2) & (h_dil >= 1) & (h_dil <= H - 2) & (w_dil >= 1) & (w_dil <= W - 2)
    center_flat = (bc_dil * DHW + d_dil * HW + h_dil * W + w_dil)[keep]
    # Note: center_flat may contain duplicate positions (multiple NMS maxima sharing
    # a dilated neighbour).  We intentionally skip torch.unique here because:
    # (a) torch.unique output size depends on VALUES not shapes → causes torch.compile
    #     to recompile whenever the unique-element count changes across images, producing
    #     multi-second spikes (e.g. 4-7 s) for images with different NMS density.
    # (b) The keep-filter boolean-index above already forces a graph break at this point,
    #     so the code below runs in eager mode regardless — deduplication buys nothing.
    # (c) Duplicate positions receive the same solve result (same 3x3x3 patch, deterministic
    #     quadratic system), so last-write-wins in the LUT is correct.

    # ── Step 3: gather 3x3x3 neighbourhood for all kept dilated positions ────
    inp_flat = input.reshape(-1)
    patch_offsets = od * HW + oh * W + ow if r == 1 else _patch_offsets_3d(HW, W, device)  # (27,)
    patch = inp_flat[center_flat.unsqueeze(1) + patch_offsets.unsqueeze(0)]  # (NU, 27)

    # Named patch elements.  Flat index: k = (dd+1)*9 + (dh+1)*3 + (dw+1), center k=13.
    if input.is_cuda and dtype in (torch.float32, torch.float64):
        gx, gy, gs, dxx, dyy, dss, dxy, dxs, dys = _quadratic_derivatives3d(patch)
    else:
        c000 = patch[:, 13]
        p_xm = patch[:, 12]
        p_xp = patch[:, 14]
        p_ym = patch[:, 10]
        p_yp = patch[:, 16]
        p_sm = patch[:, 4]
        p_sp = patch[:, 22]
        p_xm_ym = patch[:, 9]
        p_xp_ym = patch[:, 11]
        p_xm_yp = patch[:, 15]
        p_xp_yp = patch[:, 17]
        p_xm_sm = patch[:, 3]
        p_xp_sm = patch[:, 5]
        p_xm_sp = patch[:, 21]
        p_xp_sp = patch[:, 23]
        p_ym_sm = patch[:, 1]
        p_yp_sm = patch[:, 7]
        p_ym_sp = patch[:, 19]
        p_yp_sp = patch[:, 25]

        # ── Step 4: compute gradients + Hessian + solve (all unique positions) ───
        gx = 0.5 * (p_xp - p_xm)
        gy = 0.5 * (p_yp - p_ym)
        gs = 0.5 * (p_sp - p_sm)
        dxx = p_xp - 2.0 * c000 + p_xm
        dyy = p_yp - 2.0 * c000 + p_ym
        dss = p_sp - 2.0 * c000 + p_sm
        dxy = 0.25 * (p_xp_yp - p_xm_yp - p_xp_ym + p_xm_ym)
        dxs = 0.25 * (p_xp_sp - p_xm_sp - p_xp_sm + p_xm_sm)
        dys = 0.25 * (p_yp_sp - p_ym_sp - p_yp_sm + p_ym_sm)

    sx_u, sy_u, ss_u, sol_u = _solve_cramer_sym3x3(dxx, dyy, dss, dxy, dxs, dys, -gx, -gy, -gs)
    # Precompute gradient·shift for the response correction (avoids storing gx/gy/gs tables).
    gds_u = gx * sx_u + gy * sy_u + gs * ss_u

    # ── Step 5: build a compact int32 lookup table ───────────────────────────
    # Maps flat(bc, d, h, w) → index into the NK-sized solution arrays
    # (sx_u, sy_u, ss_u, gds_u, sol_u).  -1 means "not precomputed here" —
    # the keypoint has moved out of the dilated neighbourhood and is invalid.
    # Duplicate positions use last-write-wins, which is correct since the same
    # position always yields the same quadratic solution.
    #
    # Memory: 1 x BC*D*H*W x int32  (4 bytes/elem)
    #     vs  5 x BC*D*H*W x float32 + 1 x bool  (21 bytes/elem previously)
    #     → ~5x reduction.  For a 640x800x6 octave: 12 MB vs 62 MB.
    NK = center_flat.shape[0]
    lut = torch.full((BC * DHW,), -1, dtype=torch.int32, device=device)
    lut[center_flat] = torch.arange(NK, dtype=torch.int32, device=device)

    # ── Step 6: iterative lookup — no .any().item() sync ─────────────────────
    d_cur = d_idx.clone()
    h_cur = h_idx.clone()
    w_cur = w_idx.clone()
    valid = torch.ones(N, dtype=torch.bool, device=device)
    shift_x = torch.zeros(N, device=device, dtype=dtype)
    shift_y = torch.zeros(N, device=device, dtype=dtype)
    shift_s = torch.zeros(N, device=device, dtype=dtype)
    grad_dot_shift = torch.zeros(N, device=device, dtype=dtype)
    moved = torch.zeros(N, dtype=torch.bool, device=device)

    for _ in range(n_iters):
        di = d_cur.clamp(1, D - 2)
        hi = h_cur.clamp(1, H - 2)
        wi = w_cur.clamp(1, W - 2)

        flat_q = bc_idx * DHW + di * HW + hi * W + wi  # (N,)
        lut_idx = lut[flat_q].long()  # (N,) int64; -1 = not in precomputed range
        in_lut = lut_idx >= 0
        idx_safe = lut_idx.clamp(min=0)  # safe index (clamp -1 → 0 before gather)

        sx = sx_u[idx_safe]
        sy = sy_u[idx_safe]
        ss = ss_u[idx_safe]
        gds = gds_u[idx_safe]
        sol = sol_u[idx_safe] & in_lut

        valid = valid & sol
        vf = valid.to(dtype)
        sx = sx * vf
        sy = sy * vf
        ss = ss * vf

        shift_x = torch.where(valid, sx, shift_x)
        shift_y = torch.where(valid, sy, shift_y)
        shift_s = torch.where(valid, ss, shift_s)
        grad_dot_shift = torch.where(valid, gds, grad_dot_shift)

        move_px = valid & (sx > max_subpixel_shift)
        move_nx = valid & (sx < -max_subpixel_shift)
        moved = move_px | move_nx
        new_w = w_cur + move_px.long() - move_nx.long()
        valid = valid & (new_w >= 1) & (new_w <= W - 2)
        w_cur = new_w.clamp(0, W - 1)

        move_py = valid & (sy > max_subpixel_shift)
        move_ny = valid & (sy < -max_subpixel_shift)
        moved = moved | move_py | move_ny
        new_h = h_cur + move_py.long() - move_ny.long()
        valid = valid & (new_h >= 1) & (new_h <= H - 2)
        h_cur = new_h.clamp(0, H - 1)

        if allow_scale_steps:
            move_ps = valid & (ss > max_subpixel_shift)
            move_ns = valid & (ss < -max_subpixel_shift)
            moved = moved | move_ps | move_ns
            new_d = d_cur + move_ps.long() - move_ns.long()
            valid = valid & (new_d >= 1) & (new_d <= D - 2)
            d_cur = new_d.clamp(0, D - 1)

    # A point the last iteration moved has not converged: its shift was solved at the previous centre, so
    # reject it rather than report it one voxel beyond that fit.
    valid = valid & ~moved & (shift_x.abs() <= 1.5) & (shift_y.abs() <= 1.5) & (shift_s.abs() <= 1.5)

    # ── Write refined coordinates and corrected response ──────────────────────
    b_idx = bc_idx // C
    c_idx = bc_idx % C

    coords_max[b_idx, c_idx, 0, d_idx, h_idx, w_idx] = torch.where(valid, d_cur.to(dtype) + shift_s, d_idx.to(dtype))
    coords_max[b_idx, c_idx, 1, d_idx, h_idx, w_idx] = torch.where(valid, w_cur.to(dtype) + shift_x, w_idx.to(dtype))
    coords_max[b_idx, c_idx, 2, d_idx, h_idx, w_idx] = torch.where(valid, h_cur.to(dtype) + shift_y, h_idx.to(dtype))

    val_correction = 0.5 * torch.where(valid, grad_dot_shift, torch.zeros_like(grad_dot_shift))
    # Read the value where the point is reported: the recentered voxel, or the NMS voxel of a rejected point
    d_cur = torch.where(valid, d_cur, d_idx)
    h_cur = torch.where(valid, h_cur, h_idx)
    w_cur = torch.where(valid, w_cur, w_idx)
    val_center = inp_flat.view(BC, D, H, W)[bc_idx, d_cur, h_cur, w_cur]
    y_max[b_idx, c_idx, d_idx, h_idx, w_idx] = val_center + val_correction

    return coords_max, y_max


class ConvQuadInterp3d(nn.Module):
    r"""Refine scale-space maxima by quadratic fit; the module form of conv_quad_interp3d.

    ``op = ConvQuadInterp3d(n_iters, max_subpixel_shift=0.6, dilation_radius=1)`` stores the arguments, and
    ``coords, values = op(response, precomputed_nms_mask)`` returns what :func:`conv_quad_interp3d` returns for them:
    the ``(B, C, 3, D, H, W)`` refined ``(d, x, y)`` coordinates and the ``(B, C, D, H, W)`` values of a
    ``(B, C, D, H, W)`` response.

    Wraps :func:`~kornia.geometry.subpix.conv_quad_interp3d`.  The Hessian system
    is solved once for each voxel in the dilated NMS neighbourhood (no dense
    precomputation over the whole volume), then the shift chain is followed by
    table lookup with no GPU→CPU synchronisation; finding the maxima still
    synchronises, as :func:`~kornia.geometry.subpix.conv_quad_interp3d` describes.

    Convention:
        - See the convention block of :func:`~kornia.geometry.subpix.conv_quad_interp3d`.

    Args:
        n_iters: maximum localization iterations per keypoint.
        strict_maxima_bonus: deprecated since kornia 0.9.0 and ignored; passing it emits a
            :class:`DeprecationWarning`.
        max_subpixel_shift: shift threshold that triggers integer centre move.
        dilation_radius: radius of the precomputed neighbourhood, as in
            :func:`~kornia.geometry.subpix.conv_quad_interp3d`.
        allow_scale_steps: whether the integer centre may move along the scale axis, as in
            :func:`~kornia.geometry.subpix.conv_quad_interp3d`.

    See Also:
        - :func:`conv_quad_interp3d`: the function form.
        - :class:`IterativeQuadInterp3d`: the module that solves again at each maximum on every iteration.
        - :class:`AdaptiveQuadInterp3d`: the module that picks this backend or the iterative one by device.

    """

    def __init__(
        self,
        n_iters: int = 5,
        strict_maxima_bonus: Optional[float] = None,
        max_subpixel_shift: float = 0.6,
        dilation_radius: int = 1,
        allow_scale_steps: bool = True,
    ) -> None:
        super().__init__()
        if strict_maxima_bonus is not None:
            _warn_strict_maxima_bonus()
        self.n_iters = n_iters
        self.max_subpixel_shift = max_subpixel_shift
        self.dilation_radius = dilation_radius
        self.allow_scale_steps = allow_scale_steps

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"n_iters={self.n_iters}, "
            f"max_subpixel_shift={self.max_subpixel_shift}, "
            f"dilation_radius={self.dilation_radius}, "
            f"allow_scale_steps={self.allow_scale_steps})"
        )

    def forward(
        self, x: torch.Tensor, precomputed_nms_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine 3D extrema by quadratic interpolation, with the solve precomputed near each maximum.

        The method starts from local maxima in a scale-space response volume
        and fits a local quadratic model around each candidate. The fitted
        offset gives a subpixel position in scale, x, and y coordinates.

        Args:
            x: Response tensor with shape ``(B, C, D, H, W)``, where
                :math:`D` is the scale/depth dimension.
            precomputed_nms_mask: Optional boolean NMS mask with the same shape
                as ``x``. Passing it avoids recomputing local maxima.

        Returns:
            Tuple ``(coords, values)``. ``coords`` stores refined coordinates
            for scale, x, and y; ``values`` stores the corrected response
            scores.
        """
        return conv_quad_interp3d(
            x,
            self.n_iters,
            max_subpixel_shift=self.max_subpixel_shift,
            precomputed_nms_mask=precomputed_nms_mask,
            dilation_radius=self.dilation_radius,
            allow_scale_steps=self.allow_scale_steps,
        )


def iterative_quad_interp3d(
    input: torch.Tensor,
    n_iters: int = 5,
    strict_maxima_bonus: Optional[float] = None,
    max_subpixel_shift: float = 0.6,
    allow_scale_steps: bool = True,
    precomputed_nms_mask: Optional[torch.Tensor] = None,
    max_candidates: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Refine 3D scale-space maxima by quadratic fit, re-solving at each maximum per iteration.

    ``coords, values = iterative_quad_interp3d(response)`` takes a ``(B, C, D, H, W)`` scale-space response and returns
    what :func:`conv_quad_interp3d` returns: for every voxel its ``(d, x, y)`` coordinates, ``(B, C, 3, D, H, W)``, and
    its value, ``(B, C, D, H, W)``, moved and corrected only at the refined strict ``3 x 3 x 3`` maxima. It works on
    the maxima alone, with no precomputed neighbourhood, so a maximum is not limited to a radius around its start, and
    ``max_candidates`` caps the work per ``(b, c)`` map; it is the faster choice on the CPU, and
    :func:`conv_quad_interp3d` on CUDA.

    Unlike :func:`conv_quad_interp3d`, which pre-computes the Hessian solve for the
    voxels near NMS maxima and then follows shifts by table lookup, this
    function explicitly re-extracts the :math:`3 \times 3 \times 3` patch at each
    NMS maximum and iterates up to ``n_iters`` times. When the estimated subpixel
    shift along any spatial or scale axis exceeds ``max_subpixel_shift`` the integer
    center is moved one step in that direction and the solve is repeated.

    Convention:
        - See the convention block of :func:`conv_quad_interp3d`; here a maximum is not limited to a
          ``dilation_radius`` neighbourhood.

    Args:
        input: response pyramid with shape ``(B, C, D, H, W)``.
        n_iters: maximum number of localization iterations per keypoint. A keypoint that still moves on the
            last iteration has not converged and is rejected: it keeps its grid coordinates and input value.
        strict_maxima_bonus: deprecated since kornia 0.9.0 and ignored; passing it emits a
            :class:`DeprecationWarning`. Select strict maxima with ``precomputed_nms_mask`` or
            :func:`~kornia.geometry.subpix.nms3d` instead.
        max_subpixel_shift: if the estimated shift along any axis is larger than this
            threshold the integer center is displaced and another iteration is run.
        allow_scale_steps: if ``True`` (default), the integer centre may also move
            along the scale (depth) axis; set to ``False`` to keep the integer centre
            on its original scale level. The sub-voxel scale shift is applied either way.
        precomputed_nms_mask: optional bool tensor of shape
            ``(B, C, D, H, W)`` — pass the result of
            :func:`~kornia.geometry.subpix.nms3d` to skip the internal NMS call.
        max_candidates: if given, only the top-``max_candidates`` NMS maxima of each ``(b, c)`` map (ranked by
            pre-refinement response) are processed.  The rest keep their grid-coordinate
            values.  This is a **CPU speed-up knob**: for large images the number of 3-D
            NMS maxima can be 10x-100x larger than the desired number of keypoints,
            making the per-candidate gather+solve loop the dominant CPU cost.  Setting
            ``max_candidates = num_features * 5`` (say) dramatically reduces that work
            at the cost of occasionally missing a feature whose response rank would have
            improved after refinement.  Must be non-negative; ``0`` refines nothing.

    Returns:
        A tuple ``(coords_max, y_max)`` where

        * ``coords_max`` has shape ``(B, C, 3, D, H, W)`` and stores the refined
          coordinates ``[scale, x, y]`` for every position in the input.
          Non-NMS positions keep their original grid coordinates.
        * ``y_max`` has shape ``(B, C, D, H, W)`` and stores the quadratically
          corrected response values.

    Raises:
        TypeError: if ``input`` is not a tensor.
        ValueError: if ``input`` is not 5D or ``max_candidates`` is negative.

    See Also:
        - :func:`conv_quad_interp3d`: precomputes the solve within ``dilation_radius`` of each maximum and follows the
          moves by lookup; faster on CUDA.
        - :class:`AdaptiveQuadInterp3d`: by default runs this function except on CUDA.
        - :class:`IterativeQuadInterp3d`: the module form.
        - :func:`nms3d`: the strict maxima this function refines; pass its mask as ``precomputed_nms_mask``.

    Example:
        >>> input = torch.randn(2, 3, 3, 8, 8)
        >>> coords, vals = iterative_quad_interp3d(input, n_iters=5)
        >>> coords.shape
        torch.Size([2, 3, 3, 3, 8, 8])
        >>> vals.shape
        torch.Size([2, 3, 3, 8, 8])

    """
    if strict_maxima_bonus is not None:
        _warn_strict_maxima_bonus()
    if not torch.is_tensor(input):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")
    if input.ndim != 5:
        raise ValueError(f"Invalid input shape, expected BxCxDxHxW. Got: {input.shape}")
    if max_candidates is not None and max_candidates < 0:
        raise ValueError(f"max_candidates must be non-negative. Got: {max_candidates}")

    B, C, D, H, W = input.shape
    device = input.device
    dtype = input.dtype

    coords_max = torch.empty(B, C, 3, D, H, W, device=device, dtype=dtype)
    coords_max[:, :, 0] = torch.arange(D, device=device, dtype=dtype).view(D, 1, 1)
    coords_max[:, :, 1] = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)
    coords_max[:, :, 2] = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)
    y_max = input.clone()

    if D < 3 or H < 3 or W < 3:
        return coords_max, y_max

    inp = input.reshape(B * C, D, H, W)
    DHW = D * H * W
    HW = H * W

    nms_flat = (precomputed_nms_mask if precomputed_nms_mask is not None else nms3d(input, (3, 3, 3), True)).reshape(
        B * C, D, H, W
    )

    bc_idx, d_idx, h_idx, w_idx = torch.where(nms_flat)
    N = bc_idx.shape[0]
    # Note: no early-return for N==0 — empty tensors flow through all ops as no-ops,
    # avoiding a Python branch that would cause torch.compile to specialise and recompile
    # when blurry octaves first yield zero NMS maxima.

    # ── CPU speed-up: pre-filter to top-max_candidates by pre-refinement response ──
    # For large images the NMS can yield tens of thousands of candidates while only a
    # few hundred features are ultimately needed.  The per-candidate patch gather
    # (random memory access into a multi-MB volume) is cache-miss dominated on CPU;
    # reducing N here gives a proportional speedup of the iteration loop below.
    # The cap is per image, not over the flattened batch: a global topk would make
    # one image's refined keypoints depend on which other images share its batch,
    # so a quiet image next to a high-contrast one would get none. N <= the cap is
    # the fast path, because then no row can be over it either.
    if max_candidates is not None and N > max_candidates:
        cand_vals = inp[bc_idx, d_idx, h_idx, w_idx]  # (N,) pre-refinement responses
        # Sort by response, then stably by row: within each row the candidates
        # stay in descending-response order, so a positional rank inside the row
        # is the same ranking the global topk used, taken one image at a time.
        by_value = torch.argsort(cand_vals, descending=True, stable=True)
        grouped = by_value[torch.argsort(bc_idx[by_value], stable=True)]
        counts = torch.bincount(bc_idx, minlength=B * C)
        row_start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(N, device=device) - row_start[bc_idx[grouped]]
        keep = grouped[rank < max_candidates]
        bc_idx = bc_idx[keep]
        d_idx = d_idx[keep]
        h_idx = h_idx[keep]
        w_idx = w_idx[keep]
        N = int(keep.shape[0])

    patch_offsets = _patch_offsets_3d(HW, W, device)

    d_cur = d_idx.clone()
    h_cur = h_idx.clone()
    w_cur = w_idx.clone()

    valid = torch.ones(N, dtype=torch.bool, device=device)

    shift_x = torch.zeros(N, device=device, dtype=dtype)
    shift_y = torch.zeros(N, device=device, dtype=dtype)
    shift_s = torch.zeros(N, device=device, dtype=dtype)
    grad_dot_shift = torch.zeros(N, device=device, dtype=dtype)
    moved = torch.zeros(N, dtype=torch.bool, device=device)

    inp_flat = inp.reshape(-1)
    bc_base = bc_idx * DHW

    for _ in range(n_iters):
        d_s = d_cur.clamp(1, D - 2)
        h_s = h_cur.clamp(1, H - 2)
        w_s = w_cur.clamp(1, W - 2)

        patch = inp_flat[(bc_base + d_s * HW + h_s * W + w_s).unsqueeze(1) + patch_offsets.unsqueeze(0)]

        if input.is_cuda and dtype in (torch.float32, torch.float64):
            gx, gy, gs, dxx, dyy, dss, dxy, dxs, dys = _quadratic_derivatives3d(patch)
        else:
            c000 = patch[:, 13]
            p_xm = patch[:, 12]
            p_xp = patch[:, 14]
            p_ym = patch[:, 10]
            p_yp = patch[:, 16]
            p_sm = patch[:, 4]
            p_sp = patch[:, 22]
            p_xm_ym = patch[:, 9]
            p_xp_ym = patch[:, 11]
            p_xm_yp = patch[:, 15]
            p_xp_yp = patch[:, 17]
            p_xm_sm = patch[:, 3]
            p_xp_sm = patch[:, 5]
            p_xm_sp = patch[:, 21]
            p_xp_sp = patch[:, 23]
            p_ym_sm = patch[:, 1]
            p_yp_sm = patch[:, 7]
            p_ym_sp = patch[:, 19]
            p_yp_sp = patch[:, 25]

            gx = 0.5 * (p_xp - p_xm)
            gy = 0.5 * (p_yp - p_ym)
            gs = 0.5 * (p_sp - p_sm)

            dxx = p_xp - 2.0 * c000 + p_xm
            dyy = p_yp - 2.0 * c000 + p_ym
            dss = p_sp - 2.0 * c000 + p_sm
            dxy = 0.25 * (p_xp_yp - p_xm_yp - p_xp_ym + p_xm_ym)
            dxs = 0.25 * (p_xp_sp - p_xm_sp - p_xp_sm + p_xm_sm)
            dys = 0.25 * (p_yp_sp - p_ym_sp - p_yp_sm + p_ym_sm)

        sx, sy, ss, solved = _solve_cramer_sym3x3(dxx, dyy, dss, dxy, dxs, dys, -gx, -gy, -gs)
        valid = valid & solved

        valid_f = valid.to(dtype)
        sx = sx * valid_f
        sy = sy * valid_f
        ss = ss * valid_f

        shift_x = torch.where(valid, sx, shift_x)
        shift_y = torch.where(valid, sy, shift_y)
        shift_s = torch.where(valid, ss, shift_s)
        grad_dot_shift = torch.where(valid, gx * sx + gy * sy + gs * ss, grad_dot_shift)

        move_pos_x = valid & (sx > max_subpixel_shift)
        move_neg_x = valid & (sx < -max_subpixel_shift)
        moved = move_pos_x | move_neg_x
        new_w = w_cur + move_pos_x.long() - move_neg_x.long()
        valid = valid & (new_w >= 1) & (new_w <= W - 2)
        w_cur = new_w.clamp(0, W - 1)

        move_pos_y = valid & (sy > max_subpixel_shift)
        move_neg_y = valid & (sy < -max_subpixel_shift)
        moved = moved | move_pos_y | move_neg_y
        new_h = h_cur + move_pos_y.long() - move_neg_y.long()
        valid = valid & (new_h >= 1) & (new_h <= H - 2)
        h_cur = new_h.clamp(0, H - 1)

        if allow_scale_steps:
            move_pos_s = valid & (ss > max_subpixel_shift)
            move_neg_s = valid & (ss < -max_subpixel_shift)
            moved = moved | move_pos_s | move_neg_s
            new_d = d_cur + move_pos_s.long() - move_neg_s.long()
            valid = valid & (new_d >= 1) & (new_d <= D - 2)
            d_cur = new_d.clamp(0, D - 1)

    # A point the last iteration moved has not converged: its shift was solved at the previous centre, so
    # reject it rather than report it one voxel beyond that fit.
    valid = valid & ~moved & (shift_x.abs() <= 1.5) & (shift_y.abs() <= 1.5) & (shift_s.abs() <= 1.5)

    b_idx = bc_idx // C
    c_idx = bc_idx % C

    final_s = torch.where(valid, d_cur.to(dtype) + shift_s, d_idx.to(dtype))
    final_x = torch.where(valid, w_cur.to(dtype) + shift_x, w_idx.to(dtype))
    final_y = torch.where(valid, h_cur.to(dtype) + shift_y, h_idx.to(dtype))

    coords_max[b_idx, c_idx, 0, d_idx, h_idx, w_idx] = final_s
    coords_max[b_idx, c_idx, 1, d_idx, h_idx, w_idx] = final_x
    coords_max[b_idx, c_idx, 2, d_idx, h_idx, w_idx] = final_y

    val_correction = 0.5 * torch.where(valid, grad_dot_shift, torch.zeros_like(grad_dot_shift))
    # Read the value where the point is reported: the recentered voxel, or the NMS voxel of a rejected point
    d_cur = torch.where(valid, d_cur, d_idx)
    h_cur = torch.where(valid, h_cur, h_idx)
    w_cur = torch.where(valid, w_cur, w_idx)
    val_center = inp[bc_idx, d_cur, h_cur, w_cur]
    y_max[b_idx, c_idx, d_idx, h_idx, w_idx] = val_center + val_correction

    return coords_max, y_max


class IterativeQuadInterp3d(nn.Module):
    r"""Refine scale-space maxima by quadratic fit; the module form of iterative_quad_interp3d.

    ``op = IterativeQuadInterp3d(n_iters, max_subpixel_shift=0.6, max_candidates=None)`` stores the arguments, and
    ``coords, values = op(response, precomputed_nms_mask)`` returns what :func:`iterative_quad_interp3d` returns for
    them: the ``(B, C, 3, D, H, W)`` refined ``(d, x, y)`` coordinates and the ``(B, C, D, H, W)`` values of a
    ``(B, C, D, H, W)`` response. Passing ``strict_maxima_bonus`` emits a :class:`DeprecationWarning` and has no
    effect.

    Convention:
        - See the convention block of :func:`~kornia.geometry.subpix.iterative_quad_interp3d`.

    See Also:
        - :func:`iterative_quad_interp3d`: the function form.
        - :class:`ConvQuadInterp3d`: the module that precomputes the solve near each maximum.
        - :class:`AdaptiveQuadInterp3d`: the module that picks this backend or the precomputing one by device.

    """

    def __init__(
        self,
        n_iters: int = 5,
        strict_maxima_bonus: Optional[float] = None,
        max_subpixel_shift: float = 0.6,
        allow_scale_steps: bool = True,
        max_candidates: Optional[int] = None,
    ) -> None:
        super().__init__()
        if strict_maxima_bonus is not None:
            _warn_strict_maxima_bonus()
        self.n_iters = n_iters
        self.max_subpixel_shift = max_subpixel_shift
        self.allow_scale_steps = allow_scale_steps
        self.max_candidates = max_candidates

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"n_iters={self.n_iters}, "
            f"max_subpixel_shift={self.max_subpixel_shift}, "
            f"allow_scale_steps={self.allow_scale_steps}, "
            f"max_candidates={self.max_candidates})"
        )

    def forward(
        self,
        x: torch.Tensor,
        precomputed_nms_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine 3D extrema by iteratively fitting local quadratic patches.

        Args:
            x: Response tensor with shape ``(B, C, D, H, W)``.
            precomputed_nms_mask: Optional boolean local-maxima mask with the
                same shape as ``x``.

        Returns:
            Tuple ``(coords, values)`` from :func:`iterative_quad_interp3d`.
            ``coords`` contains refined scale, x, and y locations, while
            ``values`` contains their response scores.
        """
        return iterative_quad_interp3d(
            x,
            self.n_iters,
            max_subpixel_shift=self.max_subpixel_shift,
            allow_scale_steps=self.allow_scale_steps,
            precomputed_nms_mask=precomputed_nms_mask,
            max_candidates=self.max_candidates,
        )


class AdaptiveQuadInterp3d(nn.Module):
    r"""Refine 3D scale-space maxima by quadratic fit with the faster backend for the device.

    ``op = AdaptiveQuadInterp3d(mode="auto")`` stores the arguments of both backends, and
    ``coords, values = op(response, precomputed_nms_mask)`` calls :func:`conv_quad_interp3d` with ``mode="conv"``, or
    with ``mode="auto"`` for an input on CUDA, and :func:`iterative_quad_interp3d` otherwise (``mode="patch"``, or
    ``"auto"`` on any other device). Both return the ``(B, C, 3, D, H, W)`` refined ``(d, x, y)`` coordinates and the
    ``(B, C, D, H, W)`` values of a ``(B, C, D, H, W)`` response. With ``max_candidates`` unset they agree on every
    maximum whose centre stays within ``dilation_radius`` voxels of its start; beyond that the conv backend may
    reject a maximum the iterative one refines, so CPU and CUDA keypoints can differ, and ``dilation_radius=n_iters``
    makes the two backends agree. It is the default ``subpix_module`` of :class:`~kornia.feature.ScaleSpaceDetector`.

    Wraps :func:`~kornia.geometry.subpix.conv_quad_interp3d` and
    :func:`~kornia.geometry.subpix.iterative_quad_interp3d`, choosing the faster
    backend based on the input device and the requested ``mode``.

    Convention:
        - See the convention block of :func:`~kornia.geometry.subpix.conv_quad_interp3d`.

    Args:
        mode: backend selection strategy.

            * ``"patch"`` — always use :func:`iterative_quad_interp3d`.
            * ``"conv"``  — always use :func:`conv_quad_interp3d`.
            * ``"auto"``  — use ``"conv"`` when the input is on a CUDA device,
              ``"patch"`` otherwise.

        n_iters: maximum localization iterations per keypoint.
        strict_maxima_bonus: deprecated since kornia 0.9.0 and ignored; passing it emits a
            :class:`DeprecationWarning`.
        max_subpixel_shift: integer-centre move threshold.
        dilation_radius: L\ :math:`\infty` precompute radius for ``"conv"`` mode
            (ignored in ``"patch"`` mode).
        allow_scale_steps: whether the integer centre may move along the scale axis, in both modes.
        max_candidates: if set, only the top-``max_candidates`` NMS maxima by
            pre-refinement response are processed in ``"patch"`` mode.  Has no effect
            in ``"conv"`` mode.  Useful on CPU when the number of 3-D NMS maxima greatly
            exceeds the desired number of keypoints (see :func:`iterative_quad_interp3d`).

    Raises:
        ValueError: if ``mode`` is not ``"patch"``, ``"conv"`` or ``"auto"``.

    See Also:
        - :func:`conv_quad_interp3d`: the backend on CUDA, with a ``dilation_radius`` limit.
        - :func:`iterative_quad_interp3d`: the backend elsewhere, with an optional ``max_candidates`` cap.
        - :class:`ConvQuadInterp3d`: the conv backend alone, as a module.
        - :class:`IterativeQuadInterp3d`: the iterative backend alone, as a module.

    Example:
        >>> inp = torch.randn(1, 1, 3, 64, 64)
        >>> subpix = AdaptiveQuadInterp3d(mode="auto")
        >>> coords, vals = subpix(inp)
        >>> coords.shape
        torch.Size([1, 1, 3, 3, 64, 64])
        >>> vals.shape
        torch.Size([1, 1, 3, 64, 64])

    """

    MODES = ("patch", "conv", "auto")

    def __init__(
        self,
        mode: str = "auto",
        n_iters: int = 5,
        strict_maxima_bonus: Optional[float] = None,
        max_subpixel_shift: float = 0.6,
        dilation_radius: int = 1,
        allow_scale_steps: bool = True,
        max_candidates: Optional[int] = None,
    ) -> None:
        super().__init__()
        if strict_maxima_bonus is not None:
            _warn_strict_maxima_bonus()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got '{mode}'")
        self.mode = mode
        self.n_iters = n_iters
        self.max_subpixel_shift = max_subpixel_shift
        self.dilation_radius = dilation_radius
        self.allow_scale_steps = allow_scale_steps
        self.max_candidates = max_candidates

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"mode='{self.mode}', "
            f"n_iters={self.n_iters}, "
            f"max_subpixel_shift={self.max_subpixel_shift}, "
            f"dilation_radius={self.dilation_radius}, "
            f"allow_scale_steps={self.allow_scale_steps}, "
            f"max_candidates={self.max_candidates})"
        )

    def forward(
        self,
        x: torch.Tensor,
        precomputed_nms_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine 3D extrema with the selected interpolation backend.

        The backend is chosen according to ``self.mode`` (or device when
        ``mode='auto'``), then delegated to either
        :func:`conv_quad_interp3d` or :func:`iterative_quad_interp3d`.

        Args:
            x: Response tensor with shape ``(B, C, D, H, W)``.
            precomputed_nms_mask: Optional boolean local-maxima mask with the
                same shape as ``x``.

        Returns:
            Tuple ``(coords, values)`` containing refined scale-space
            coordinates and corresponding response scores.
        """
        use_conv = self.mode == "conv" or (self.mode == "auto" and x.is_cuda)
        if use_conv:
            return conv_quad_interp3d(
                x,
                self.n_iters,
                max_subpixel_shift=self.max_subpixel_shift,
                precomputed_nms_mask=precomputed_nms_mask,
                dilation_radius=self.dilation_radius,
                allow_scale_steps=self.allow_scale_steps,
            )
        return iterative_quad_interp3d(
            x,
            self.n_iters,
            max_subpixel_shift=self.max_subpixel_shift,
            allow_scale_steps=self.allow_scale_steps,
            precomputed_nms_mask=precomputed_nms_mask,
            max_candidates=self.max_candidates,
        )

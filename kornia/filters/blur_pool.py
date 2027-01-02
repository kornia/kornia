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

"""Blur feature maps with a binomial kernel and downsample them, or blur them at their size around edges.

Every function and module here takes a floating ``(B, C, H, W)`` feature map, or a ``(C, H, W)`` one, which it
processes as ``input[None]`` and returns without the batch dimension, and raises for an integer or bool one.
:func:`blur_pool2d` and :func:`max_blur_pool2d` blur with the normalized binomial (Pascal) kernel of
``kornia.filters.kernels.get_pascal_kernel_2d`` over a zero border, with no ``border_type``, and keep every
``stride``-th pixel :cite:`zhang2019shiftinvar`.

Which function to use:

- Blur, then keep every ``stride``-th pixel: :func:`blur_pool2d` and :class:`BlurPool2D`.
- Take a local maximum first, then blur and downsample: :func:`max_blur_pool2d` and :class:`MaxBlurPool2D`.
- Blur at the input size and keep the pixels on edges: :func:`edge_aware_blur_pool2d` and
  :class:`EdgeAwareBlurPool2D`.
"""

from __future__ import annotations

import operator
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SHAPE, are_checks_enabled
from kornia.core.exceptions import ShapeError, TypeCheckError

from .filter import _pad
from .kernels import _check_kernel_size, _unpack_pascal_kernel_size_2d, get_pascal_kernel_2d

__all__ = [
    "BlurPool2D",
    "EdgeAwareBlurPool2D",
    "MaxBlurPool2D",
    "blur_pool2d",
    "edge_aware_blur_pool2d",
    "max_blur_pool2d",
]


class BlurPool2D(nn.Module):
    r"""Blur a feature map and downsample it by a stored ``stride`` (module form).

    ``pool = BlurPool2D(kernel_size, stride)`` stores ``stride`` and the normalized binomial kernel as the buffer
    ``kernel``, which is not in the state dict. ``out = pool(input)`` is :func:`blur_pool2d` on a ``(B, C, H, W)`` map.

    Convention:
        See the Convention block on :func:`~kornia.filters.blur_pool2d`.

    Args:
        kernel_size: size of the square binomial blur kernel, ``k`` or ``(k, k)``.
        stride: step between the kept pixels.

    Shape:
        - Input: ``(B, C, H, W)`` or ``(C, H, W)``
        - Output: ``(B, C, H_out, W_out)``, or ``(C, H_out, W_out)`` for a ``(C, H, W)`` input, with ``H_out`` and
          ``W_out`` as in :func:`blur_pool2d`.

    See Also:
        - :func:`blur_pool2d`: the one-call form.
        - :class:`MaxBlurPool2D`: takes a local maximum before the blur.

    Example:
        >>> from kornia.filters.blur_pool import BlurPool2D
        >>> input = torch.eye(5)[None, None]
        >>> bp = BlurPool2D(kernel_size=3, stride=2)
        >>> bp(input)
        tensor([[[[0.3125, 0.0625, 0.0000],
                  [0.0625, 0.3750, 0.0625],
                  [0.0000, 0.0625, 0.3125]]]])

    """

    def __init__(self, kernel_size: tuple[int, int] | int, stride: int = 2) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.register_buffer("kernel", get_pascal_kernel_2d(kernel_size, norm=True), persistent=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Downsample a feature map after applying an anti-aliasing blur.

        Blur pooling first smooths the input with a normalized Pascal kernel
        and then samples it with the configured stride. The blur step reduces
        aliasing artifacts that can appear when high-frequency image or feature
        content is subsampled directly.

        Args:
            input: Feature map tensor with shape ``(B, C, H, W)`` or ``(C, H, W)``, where
                :math:`B` is the batch size, :math:`C` is the number of
                channels, :math:`H` is the input height, and :math:`W` is the
                input width.

        Returns:
            Downsampled tensor of shape :math:`(B, C, H_{out}, W_{out})`, with
            the sizes given in the Shape section of the class. They depend only
            on the input size and ``self.stride``.
        """
        unbatched = input.dim() == 3
        if unbatched:
            input = input[None]
        KORNIA_CHECK_SHAPE(input, ["B", "C", "H", "W"])
        _check_floating_feature_map(input, "BlurPool2D")
        kernel = self.kernel.to(device=input.device, dtype=input.dtype)
        # ONNX requires constant convolution groups and kernel shape, even with dynamic batch or spatial axes.
        channels = int(input.shape[1]) if torch.jit.is_tracing() else input.shape[1]
        out = _blur_pool_by_kernel2d(input, kernel.repeat((channels, 1, 1, 1)), self.stride)
        return out[0] if unbatched else out


class MaxBlurPool2D(nn.Module):
    r"""Max-pool a feature map, then blur and downsample it (module form).

    ``pool = MaxBlurPool2D(kernel_size, stride, max_pool_size)`` stores its arguments and the binomial kernel buffer
    ``kernel`` of :class:`BlurPool2D`. ``out = pool(input)`` is :func:`max_blur_pool2d` on a ``(B, C, H, W)`` map, and
    equals ``nn.Sequential(nn.MaxPool2d(max_pool_size, stride=1), BlurPool2D(kernel_size, stride))``.

    Convention:
        See the Convention block on :func:`~kornia.filters.max_blur_pool2d`.

    Args:
        kernel_size: size of the square binomial blur kernel, ``k`` or ``(k, k)``.
        stride: step between the kept pixels of the blur.
        max_pool_size: size of the max-pooling window.
        ceil_mode: deprecated, has no effect. The max pool runs at stride 1, where floor and ceil
            rounding give the same size, and the strided blur has no rounding mode. Passing it emits a
            :class:`DeprecationWarning`; it will be removed in a future release.

    Shape:
        - Input: ``(B, C, H, W)`` or ``(C, H, W)``
        - Output: ``(B, C, H_out, W_out)``, or ``(C, H_out, W_out)`` for a ``(C, H, W)`` input, with ``H_out`` and
          ``W_out`` as in :func:`max_blur_pool2d`.

    See Also:
        - :func:`max_blur_pool2d`: the one-call form.
        - :class:`BlurPool2D`: blurs without the max pool.

    Example:
        >>> import torch.nn as nn
        >>> from kornia.filters.blur_pool import BlurPool2D
        >>> input = torch.eye(5)[None, None]
        >>> mbp = MaxBlurPool2D(kernel_size=3, stride=2, max_pool_size=2)
        >>> mbp(input)
        tensor([[[[0.5625, 0.3125],
                  [0.3125, 0.8750]]]])
        >>> seq = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=1), BlurPool2D(kernel_size=3, stride=2))
        >>> seq(input)
        tensor([[[[0.5625, 0.3125],
                  [0.3125, 0.8750]]]])

    """

    def __init__(
        self,
        kernel_size: tuple[int, int] | int,
        stride: int = 2,
        max_pool_size: int = 2,
        ceil_mode: bool | None = None,
    ) -> None:
        super().__init__()
        _warn_ceil_mode_deprecated(ceil_mode)
        self.kernel_size = kernel_size
        self.stride = stride
        self.max_pool_size = max_pool_size
        self.ceil_mode = bool(ceil_mode)
        self.register_buffer("kernel", get_pascal_kernel_2d(kernel_size, norm=True), persistent=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply max pooling and then anti-aliased blur downsampling.

        This layer keeps the local peak response with max pooling before
        applying the blur-pool downsampling step. It is useful in convolutional
        networks where pooling should remain less sensitive to small spatial
        shifts while still reducing the feature resolution.

        Args:
            input: Feature map tensor with shape ``(B, C, H, W)`` or ``(C, H, W)``, where
                :math:`B` is the batch size, :math:`C` is the channel count,
                :math:`H` is the height, and :math:`W` is the width.

        Returns:
            Tensor of shape :math:`(B, C, H_{out}, W_{out})` after max pooling
            and blur pooling, with the sizes given in the Shape section of the
            class. They depend only on the input size, ``self.max_pool_size``
            and ``self.stride``.
        """
        unbatched = input.dim() == 3
        if unbatched:
            input = input[None]
        KORNIA_CHECK_SHAPE(input, ["B", "C", "H", "W"])
        _check_floating_feature_map(input, "MaxBlurPool2D")
        kernel = self.kernel.to(device=input.device, dtype=input.dtype)
        channels = int(input.shape[1]) if torch.jit.is_tracing() else input.shape[1]
        out = _max_blur_pool_by_kernel2d(input, kernel.repeat((channels, 1, 1, 1)), self.stride, self.max_pool_size)
        return out[0] if unbatched else out


class EdgeAwareBlurPool2D(nn.Module):
    r"""Blur a feature map at its size and keep the pixels on edges (module form).

    ``blur = EdgeAwareBlurPool2D(kernel_size)`` stores its arguments, and ``out = blur(input)`` is
    :func:`edge_aware_blur_pool2d` on a ``(B, C, H, W)`` map.

    Convention:
        See the Convention block on :func:`~kornia.filters.edge_aware_blur_pool2d`.

    Args:
        kernel_size: size of the square binomial blur kernel, ``k`` or ``(k, k)``.
        edge_threshold: intensity ratio between pixels 4 apart above which a pixel counts as an edge and keeps
            its value. It must be greater than 1.
        edge_dilation_kernel_size: kernel size for dilating the edge map. It must be an odd positive integer.

    Shape:
        - Input: ``(B, C, H, W)`` or ``(C, H, W)``
        - Output: the shape of the input

    See Also:
        - :func:`edge_aware_blur_pool2d`: the one-call form.
        - :class:`BlurPool2D`: blurs everywhere and downsamples.

    Example:
        >>> input = torch.rand(1, 2, 8, 8)
        >>> EdgeAwareBlurPool2D(3)(input).shape
        torch.Size([1, 2, 8, 8])

    """

    def __init__(
        self, kernel_size: tuple[int, int] | int, edge_threshold: float = 1.25, edge_dilation_kernel_size: int = 3
    ) -> None:
        super().__init__()
        edge_dilation_kernel_size = operator.index(edge_dilation_kernel_size)
        _check_kernel_size(edge_dilation_kernel_size)
        _unpack_pascal_kernel_size_2d(kernel_size)
        self.kernel_size = kernel_size
        self.edge_threshold = edge_threshold
        self.edge_dilation_kernel_size = edge_dilation_kernel_size

    def forward(self, input: torch.Tensor, epsilon: float | None = None) -> torch.Tensor:
        """Blur at the input size, keeping the pixels on edges.

        Args:
            input: Feature map tensor with shape ``(B, C, H, W)`` or ``(C, H, W)``, where
                :math:`B` is the batch size, :math:`C` is the number of
                channels, :math:`H` is the input height, and :math:`W` is the
                input width.
            epsilon: Small positive value added to the input before the
                logarithm of the edge test. ``None`` means ``1e-6``, which keeps the legacy ONNX exporter from
                turning the default into a graph input.

        Returns:
            Edge-aware blurred tensor with the shape of ``input``.
        """
        _check_floating_feature_map(input, "EdgeAwareBlurPool2D")
        if epsilon is None:
            epsilon = 1e-6
        return edge_aware_blur_pool2d(
            input, self.kernel_size, self.edge_threshold, self.edge_dilation_kernel_size, epsilon
        )


def blur_pool2d(input: torch.Tensor, kernel_size: tuple[int, int] | int, stride: int = 2) -> torch.Tensor:
    r"""Blur a feature map with a binomial kernel and downsample it by ``stride``.

    ``out = blur_pool2d(input, kernel_size)`` blurs each channel of a ``(B, C, H, W)`` map with the normalized
    binomial kernel and keeps every ``stride``-th pixel, so that strided pooling aliases less
    :cite:`zhang2019shiftinvar`.

    .. image:: _static/img/blur_pool2d.png

    Convention:
        - The blur is the normalised binomial (Pascal) kernel, which must be square. The blurred map is sampled
          every ``stride`` pixels from index 0.
        - The border is zero-padded, ``(k - 1) // 2`` pixels before and ``k // 2`` after, and there is no
          ``border_type``, so a constant map comes out darker where the kernel reaches past the border. An even
          ``kernel_size`` is thereby anchored at ``(k - 1) // 2``, as in :func:`~kornia.filters.filter2d`.
          :ref:`Filtering <filtering-conventions>` compares the padding with antialiased-cnns, and the sampling with
          :func:`~kornia.geometry.transform.pyrdown`.
        - The blur pools are network layers: an integer or bool input raises a
          :class:`~kornia.core.exceptions.TypeCheckError` instead of being promoted to float32 as the image filters
          promote it. A floating input keeps its dtype.

    Args:
        input: feature map with shape ``(B, C, H, W)`` or ``(C, H, W)``.
        kernel_size: size of the square binomial blur kernel, ``k`` or ``(k, k)``.
        stride: step between the kept pixels.

    Shape:
        - Input: ``(B, C, H, W)`` or ``(C, H, W)``
        - Output: ``(B, C, H_out, W_out)``, or ``(C, H_out, W_out)`` for a ``(C, H, W)`` input, where

          .. math::
              H_{out} = \left\lceil\frac{H}{\text{stride}}\right\rceil, \quad
              W_{out} = \left\lceil\frac{W}{\text{stride}}\right\rceil

    Returns:
        the blurred, downsampled map.

    .. note::
       See a working example `here <https://www.kornia.org/playground/ops/filters-blur_pool2d/>`__.

    See Also:
        - :class:`BlurPool2D`: the module form.
        - :func:`max_blur_pool2d`: takes a local maximum before the blur.
        - :func:`edge_aware_blur_pool2d`: blurs at the input size, keeping edges.
        - :func:`~kornia.geometry.transform.pyrdown`: blurs with the 5x5 pyramid kernel and resizes bilinearly.

    Example:
        >>> input = torch.eye(5)[None, None]
        >>> blur_pool2d(input, 3)
        tensor([[[[0.3125, 0.0625, 0.0000],
                  [0.0625, 0.3750, 0.0625],
                  [0.0000, 0.0625, 0.3125]]]])

    """
    unbatched = input.dim() == 3
    if unbatched:
        input = input[None]
    KORNIA_CHECK_SHAPE(input, ["B", "C", "H", "W"])
    _check_floating_feature_map(input, "blur_pool2d")
    channels = int(input.shape[1]) if torch.jit.is_tracing() else input.shape[1]
    kernel = get_pascal_kernel_2d(kernel_size, norm=True, device=input.device, dtype=input.dtype).repeat(
        (channels, 1, 1, 1)
    )
    out = _blur_pool_by_kernel2d(input, kernel, stride)
    return out[0] if unbatched else out


def max_blur_pool2d(
    input: torch.Tensor,
    kernel_size: tuple[int, int] | int,
    stride: int = 2,
    max_pool_size: int = 2,
    ceil_mode: bool | None = None,
) -> torch.Tensor:
    r"""Max-pool a feature map, then blur it with a binomial kernel and downsample it by ``stride``.

    ``out = max_blur_pool2d(input, kernel_size)`` takes the maximum over each ``max_pool_size`` window of a
    ``(B, C, H, W)`` map, then blurs and downsamples as :func:`blur_pool2d` does :cite:`zhang2019shiftinvar`.

    .. image:: _static/img/max_blur_pool2d.png

    Convention:
        - The result equals ``blur_pool2d(F.max_pool2d(input, max_pool_size, stride=1), kernel_size, stride)``: the
          max pool runs at stride 1 without padding and ``stride`` belongs to the blur. See the Convention block on
          :func:`~kornia.filters.blur_pool2d` for the kernel, the border and integer input, which raises.
        - With an integer ``max_pool_size``, each spatial axis must contain at least that many pixels (2 by default);
          otherwise a :class:`~kornia.core.exceptions.ShapeError` names the minimum size. Tuple windows retain
          PyTorch's validation.

    Args:
        input: feature map with shape ``(B, C, H, W)`` or ``(C, H, W)``.
        kernel_size: size of the square binomial blur kernel, ``k`` or ``(k, k)``.
        stride: step between the kept pixels of the blur.
        max_pool_size: size of the max-pooling window.
        ceil_mode: deprecated, has no effect. The max pool runs at stride 1, where floor and ceil
            rounding give the same size, and the strided blur has no rounding mode. Passing it emits a
            :class:`DeprecationWarning`; it will be removed in a future release.

    Shape:
        - Input: ``(B, C, H, W)`` or ``(C, H, W)``
        - Output: ``(B, C, H_out, W_out)``, or ``(C, H_out, W_out)`` for a ``(C, H, W)`` input, where

          .. math::
              H_{out} = \left\lceil\frac{H - \text{max\_pool\_size} + 1}{\text{stride}}\right\rceil, \quad
              W_{out} = \left\lceil\frac{W - \text{max\_pool\_size} + 1}{\text{stride}}\right\rceil

    Returns:
        the pooled, blurred, downsampled map.

    .. note::
       See a working example `here <https://www.kornia.org/playground/ops/filters-max_blur_pool2d/>`__.

    See Also:
        - :class:`MaxBlurPool2D`: the module form.
        - :func:`blur_pool2d`: blurs without the max pool.

    Example:
        >>> input = torch.eye(5)[None, None]
        >>> max_blur_pool2d(input, 3)
        tensor([[[[0.5625, 0.3125],
                  [0.3125, 0.8750]]]])

    """
    _warn_ceil_mode_deprecated(ceil_mode)
    unbatched = input.dim() == 3
    if unbatched:
        input = input[None]
    KORNIA_CHECK_SHAPE(input, ["B", "C", "H", "W"])
    _check_floating_feature_map(input, "max_blur_pool2d")

    channels = int(input.shape[1]) if torch.jit.is_tracing() else input.shape[1]
    kernel = get_pascal_kernel_2d(kernel_size, norm=True, device=input.device, dtype=input.dtype).repeat(
        (channels, 1, 1, 1)
    )
    out = _max_blur_pool_by_kernel2d(input, kernel, stride, max_pool_size)
    return out[0] if unbatched else out


def _check_floating_feature_map(input: torch.Tensor, op: str) -> None:
    """Reject non-floating inputs: the blur pools are network layers and expect a floating feature map.

    The binomial kernel is cast to the input's dtype, so an integer input truncated every tap to 0 and came back as
    zeros on CPU, and raised from cuDNN or the max pool on CUDA. Unlike the image filters (#5669), the blur pools do
    not promote integer input. The check reads only the dtype, so it stays ``torch.compile(fullgraph=True)``-safe, and
    ``disable_checks()`` skips it in Python. As in the core checks, scripted calls always validate and use a
    plain error message because TorchScript cannot compile the checks flag or exception metadata.
    """
    if input.is_floating_point():
        return
    if not torch.jit.is_scripting():  # noqa: SIM102 - TorchScript only skips a bare is_scripting() guard
        if not are_checks_enabled():
            return
    if torch.jit.is_scripting():
        raise TypeCheckError(
            op + " is a network layer and expects a floating-point feature map. Convert it first, e.g. input.float()."
        )
    raise TypeCheckError(
        f"{op} is a network layer and expects a floating-point feature map, got {input.dtype}. "
        "Convert it first, for example input.float().",
        actual_type=input.dtype,
    )


def _warn_ceil_mode_deprecated(ceil_mode: bool | None) -> None:
    """Warn that ``ceil_mode`` was passed: at the stride-1 max pool it cannot change the result."""
    if ceil_mode is not None:
        warnings.warn(
            "`ceil_mode` is deprecated and has no effect: the max pool runs at stride 1, where floor and ceil "
            "rounding agree. It will be removed in a future release; stop passing it.",
            DeprecationWarning,
            stacklevel=3,
        )


def _blur_pool_conv2d(input: torch.Tensor, kernel: torch.Tensor, stride: int) -> torch.Tensor:
    """Correlate every channel with its kernel at ``stride``, zero-padded so the output keeps ``ceil(H / stride)`` rows.

    The padding is ``(k - 1) // 2`` pixels before and ``k // 2`` after along each spatial axis, the amounts
    antialiased-cnns uses. For an odd ``k`` the two are equal and ``F.conv2d`` pads itself. An even ``k`` needs one
    pixel more after than before, which ``F.pad`` adds.
    """
    ky, kx = kernel.shape[-2], kernel.shape[-1]
    if ky % 2 == 1 and kx % 2 == 1:
        return F.conv2d(input, kernel, padding=((ky - 1) // 2, (kx - 1) // 2), stride=stride, groups=input.shape[1])
    input = F.pad(input, ((kx - 1) // 2, kx // 2, (ky - 1) // 2, ky // 2))
    return F.conv2d(input, kernel, stride=stride, groups=input.shape[1])


def _blur_pool_by_kernel2d(input: torch.Tensor, kernel: torch.Tensor, stride: int) -> torch.Tensor:
    """Compute blur_pool by a given :math:`CxC_{out}xNxN` kernel."""
    KORNIA_CHECK(
        len(kernel.shape) == 4 and kernel.shape[-2] == kernel.shape[-1],
        f"Invalid kernel shape. Expect CxC_(out, None)xNxN, Got {kernel.shape}",
    )

    return _blur_pool_conv2d(input, kernel, stride)


def _max_blur_pool_by_kernel2d(
    input: torch.Tensor, kernel: torch.Tensor, stride: int, max_pool_size: int
) -> torch.Tensor:
    """Compute max_blur_pool by a given :math:`CxC_(out, None)xNxN` kernel."""
    KORNIA_CHECK(
        len(kernel.shape) == 4 and kernel.shape[-2] == kernel.shape[-1],
        f"Invalid kernel shape. Expect CxC_outxNxN, Got {kernel.shape}",
    )
    if isinstance(max_pool_size, int) and (input.shape[-2] < max_pool_size or input.shape[-1] < max_pool_size):
        raise ShapeError(f"Max blur pooling requires at least {max_pool_size} pixels along both spatial axes.")
    # compute local maxima
    input = F.max_pool2d(input, kernel_size=max_pool_size, padding=0, stride=1)
    # blur and downsample
    return _blur_pool_conv2d(input, kernel, stride)


def edge_aware_blur_pool2d(
    input: torch.Tensor,
    kernel_size: tuple[int, int] | int,
    edge_threshold: float = 1.25,
    edge_dilation_kernel_size: int = 3,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    r"""Blur a feature map at its input size, keeping the pixels on edges.

    ``out = edge_aware_blur_pool2d(input, kernel_size)`` blurs a ``(B, C, H, W)`` map with the binomial kernel of
    :func:`blur_pool2d` at stride 1, except on the edges it finds, where it keeps the input pixels.

    Convention:
        - An integer or bool input raises, as in :func:`~kornia.filters.blur_pool2d`.
        - A pixel is on an edge when, along ``x`` or ``y``, the channel mean of ``log2(input + epsilon)`` differs
          by more than ``log2(edge_threshold)`` between the pixels two before and two after it, so scaling the image
          does not move the edges while the intensities stay well above ``epsilon``. Pixels on the edge map,
          dilated by ``edge_dilation_kernel_size``, keep their input value; every other pixel takes the value
          blurred with :func:`~kornia.filters.blur_pool2d`'s kernel at stride 1, with the border reflected as
          ``border_type='reflect'`` reflects it in :func:`~kornia.filters.filter2d`, so a constant image keeps its
          value to roundoff.
        - The input is taken to be positive. Where ``input + epsilon`` is negative its logarithm is NaN, which never
          exceeds the threshold, so a test that reads such a value never finds an edge, and those regions are blurred
          except where the dilation of an adjacent edge reaches them. Values in ``(-epsilon, 0]`` keep a finite
          logarithm and can form edges, and ``input = -epsilon`` gives ``-inf``, an edge against any value above it.

    Args:
        input: feature map with shape ``(B, C, H, W)`` or ``(C, H, W)``.
        kernel_size: size of the square binomial blur kernel, ``k`` or ``(k, k)``.
        edge_threshold: intensity ratio between pixels 4 apart above which a pixel counts as an edge and keeps its
            value. It must be greater than 1.
        edge_dilation_kernel_size: kernel size for dilating the edges. It must be an odd positive integer.
        epsilon: value added to the input before the logarithm of the edge test.

    Returns:
        the blurred map, with the shape of ``input``.

    See Also:
        - :class:`EdgeAwareBlurPool2D`: the module form.
        - :func:`blur_pool2d`: blurs everywhere and downsamples.
        - :func:`bilateral_blur`: another blur that keeps edges, weighting each neighbour by its colour distance.

    """
    unbatched = input.dim() == 3
    if unbatched:
        input = input[None]
    KORNIA_CHECK_SHAPE(input, ["B", "C", "H", "W"])
    _check_floating_feature_map(input, "edge_aware_blur_pool2d")
    edge_dilation_kernel_size = operator.index(edge_dilation_kernel_size)
    _check_kernel_size(edge_dilation_kernel_size)
    kernel_size = _unpack_pascal_kernel_size_2d(kernel_size)
    KORNIA_CHECK(edge_threshold > 1.0, f"edge_threshold must be greater than 1. Got {edge_threshold}")

    # Keep the edge comparison's fixed 2-pixel halo separate from the blur halo. The
    # blur_pool2d convolution zero-pads by its kernel radius, so reflect-padding by at
    # least that radius prevents zeros from reaching the retained image boundary.
    edge_input = _pad(input, [2, 2, 2, 2], "reflect")
    kernel_size_y, kernel_size_x = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    blur_pad_y, blur_pad_x = max(2, kernel_size_y // 2), max(2, kernel_size_x // 2)
    blur_input = _pad(input, [blur_pad_x, blur_pad_x, blur_pad_y, blur_pad_y], "reflect")
    # Half-precision inputs are blurred in float32 and cast back, so the binomial weights and the accumulation keep
    # float32 precision at every kernel size.
    blur_dtype = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype
    blurred_input = blur_pool2d(blur_input.to(dtype=blur_dtype), kernel_size=kernel_size, stride=1).to(input.dtype)

    # calculate the edges (add epsilon to avoid taking the log of 0)
    log_input, log_thresh = (edge_input + epsilon).log2(), (torch.tensor(edge_threshold)).log2()
    edges_x = log_input[..., :, 4:] - log_input[..., :, :-4]
    edges_y = log_input[..., 4:, :] - log_input[..., :-4, :]
    edges_x, edges_y = edges_x.mean(dim=-3, keepdim=True), edges_y.mean(dim=-3, keepdim=True)
    edges_x_mask, edges_y_mask = edges_x.abs() > log_thresh.to(edges_x), edges_y.abs() > log_thresh.to(edges_y)
    edges_xy_mask = (edges_x_mask[..., 2:-2, :] | edges_y_mask[..., :, 2:-2]).type_as(input)

    # dilate the content edges to have a soft mask of edges
    dilated_edges = F.max_pool2d(edges_xy_mask, edge_dilation_kernel_size, 1, edge_dilation_kernel_size // 2)

    # slice the padded regions
    blurred_input = blurred_input[..., blur_pad_y:-blur_pad_y, blur_pad_x:-blur_pad_x]

    # fuse the input image on edges and blurry input everywhere else
    out = dilated_edges * input + (1.0 - dilated_edges) * blurred_input
    return out[0] if unbatched else out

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
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SHAPE
from kornia.core.utils import _l2_normalize
from kornia.filters import get_gaussian_kernel2d


def _get_reshape_kernel(kd: int, ky: int, kx: int) -> torch.Tensor:
    """Return neigh2channels conv kernel.

    Deliberately not memoised: the result is registered as a buffer, so a shared cache has to clone
    on the way out to keep callers from writing into it, and the clone costs more than rebuilding
    the identity.
    """
    numel: int = kd * ky * kx
    return torch.eye(numel).view(numel, kd, ky, kx)


def _gradient_magnitude_orientation(
    gx: torch.Tensor, gy: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel gradient magnitude and orientation in ``[2pi, 4pi)``.

    ``eps`` keeps ``sqrt`` and ``atan2`` away from their singular point at a zero gradient, where
    both have an undefined backward. A float16 input is lifted to float32 for this step: the
    1e-10 guard is not representable in float16, and a squared float16 gradient underflows long
    before that, so a flat pair of pixels -- ordinary with a 10-bit mantissa -- would send NaN
    into the input gradient. The result is cast back. bfloat16 has float32's exponent range, so
    both the guard and the squares are representable there and it takes the same expression as
    float32 and float64.

    A pixel with an exactly zero gradient has no orientation and contributes nothing: its magnitude
    is zero rather than the guard's ``sqrt(eps)``, and its orientation is ``2pi`` (what the guarded
    ``atan2`` returns) with a zero derivative rather than ``atan2``'s ``1 / eps``. Both were guard
    artefacts: the ``sqrt(eps)`` magnitude made a flat patch's descriptor a unit vector built from
    ``eps`` in float32 and a subnormal one in float16, whose ``1 / norm`` gradient overflowed through
    the float16 cast into a NaN input gradient. A flat patch now has a zero descriptor and a zero
    gradient in every dtype; every other pixel is unchanged.
    """
    dtype = gx.dtype
    if dtype == torch.float16:
        gx = gx.float()
        gy = gy.float()
    sq = gx * gx + gy * gy
    nonzero = sq > 0
    mag = torch.where(nonzero, torch.sqrt(sq + eps), torch.zeros_like(sq))
    ori = torch.where(nonzero, torch.atan2(gy, gx + eps) + 2.0 * math.pi, torch.full_like(sq, 2.0 * math.pi))
    return mag.to(dtype), ori.to(dtype)


def _exact_first_order_gradient(input: torch.Tensor, mode: str) -> torch.Tensor:
    """Return ``spatial_gradient(input, mode)`` for ``"sobel"`` or ``"diff"``, exact on flat pixels.

    A guard such as ``sq > 0`` in :func:`_gradient_magnitude_orientation` reads exactness from this result: a nonzero
    pixel votes with its direction and gets a derivative of ``1 / |g|``. A convolution result cannot supply that, as it
    rounds: a pixel whose exact response is zero can come out nonzero, such as 9.31e-10 on half the Sobel entries of a
    constant 0.1 patch on x86 CPU and CUDA. This was found on macOS arm64 CPU, where the ``F.conv2d`` backend for a
    tracked float32 batch of 16 or more leaves about 1e-7 on low-contrast patches. All input therefore takes the
    differences directly, so that the result does not depend on ``requires_grad``.
    """
    # Half precision runs in float32: the convolution scales before it adds, so these differences would overflow first.
    padded = F.pad(input.to(torch.promote_types(input.dtype, torch.float32)), (1, 1, 1, 1), "replicate")
    dx = padded[..., 2:] - padded[..., :-2]
    dy = padded[..., 2:, :] - padded[..., :-2, :]
    if mode == "sobel":
        gx = (dx[..., :-2, :] + 2.0 * dx[..., 1:-1, :] + dx[..., 2:, :]) / 8.0
        gy = (dy[..., :-2] + 2.0 * dy[..., 1:-1] + dy[..., 2:]) / 8.0
    else:
        gx = dx[..., 1:-1, :] / 2.0
        gy = dy[..., 1:-1] / 2.0
    # Not `torch.stack`: on torch 2.15.0, on CUDA only, compiling a stack of differences of one padded tensor raises
    # InductorError (RecursionError), without any kornia code involved. Reassess when torch moves on.
    return torch.cat((gx.unsqueeze(2), gy.unsqueeze(2)), 2).to(input.dtype)


def _dense_sift_histograms_from_gradients(
    gx: torch.Tensor, gy: torch.Tensor, num_ang_bins: int, eps: float
) -> torch.Tensor:
    """Return unnormalised, per-pixel SIFT angular histogram maps.

    This is the gradient stage shared by :class:`DenseSIFTDescriptor` and sparse
    consumers which pool a scale pyramid themselves.  In particular it deliberately
    does *not* materialise the ``num_ang_bins * num_spatial_bins**2`` dense
    descriptor tensor.
    """
    mag, ori = _gradient_magnitude_orientation(gx, gy, eps)
    o_big = float(num_ang_bins) * ori / (2.0 * math.pi)
    bo0 = torch.floor(o_big)
    w1 = o_big - bo0
    bo0 = bo0 % num_ang_bins
    bo1 = (bo0 + 1) % num_ang_bins
    w0 = (1.0 - w1) * mag
    w1 = w1 * mag
    # Each gradient votes into only two bins. Scatter those votes directly,
    # avoiding a full-image equality mask and temporary for every angular bin.
    histograms = gx.new_zeros(gx.shape[0], num_ang_bins, gx.shape[-2], gx.shape[-1])
    histograms.scatter_add_(1, bo0.long() % num_ang_bins, w0)
    histograms.scatter_add_(1, bo1.long() % num_ang_bins, w1)
    return histograms


def _dense_sift_histograms(input: torch.Tensor, num_ang_bins: int, eps: float) -> torch.Tensor:
    grads = _exact_first_order_gradient(input, "diff")
    return _dense_sift_histograms_from_gradients(grads[:, :, 0], grads[:, :, 1], num_ang_bins, eps)


def get_sift_pooling_kernel(ksize: int = 25) -> torch.Tensor:
    r"""Return a weighted pooling kernel for SIFT descriptor.

    Args:
        ksize: kernel_size.

    Returns:
        the pooling kernel with shape ``(ksize, ksize)``.

    """
    ks_2: float = float(ksize) / 2.0
    xc2 = ks_2 - (torch.arange(ksize).float() + 0.5 - ks_2).abs()
    return torch.ger(xc2, xc2) / (ks_2**2)


def get_sift_bin_ksize_stride_pad(patch_size: int, num_spatial_bins: int) -> Tuple[int, int, int]:
    r"""Return the spatial pooling parameters of :class:`SIFTDescriptor`.

    The pooling is a convolution with :func:`get_sift_pooling_kernel` of size ``ksize``, stride ``stride`` and zero
    padding ``pad`` on every side. Its ``num_spatial_bins`` cells per side are ``stride`` pixels apart and the grid
    is centred on the patch centre :math:`(\text{patch\_size} - 1) / 2`, where the descriptor's Gaussian weighting
    window is centred: cell :math:`k` is centred at
    :math:`(\text{patch\_size} - 1) / 2 + (k - (\text{num\_spatial\_bins} - 1) / 2) \cdot \text{stride}`.

    ``ksize`` is :math:`2 \lfloor \text{patch\_size} / (\text{num\_spatial\_bins} + 1) \rfloor`, plus one when a
    centred grid needs a kernel centred on a pixel rather than between two, as at the default patch size 41.

    Args:
        patch_size: the given patch size.
        num_spatial_bins: the given number of spatial bins.

    Returns:
        ksize, stride, pad.

    """
    stride: int = patch_size // num_spatial_bins
    ksize: int = 2 * int(patch_size / (num_spatial_bins + 1))
    # The first cell is centred at -pad + (ksize - 1) / 2 and the grid at that plus (num_spatial_bins - 1) * stride / 2.
    # Setting the grid centre to (patch_size - 1) / 2 gives 2 * pad below, so ksize takes its parity.
    if (ksize - patch_size + (num_spatial_bins - 1) * stride) % 2 != 0:
        ksize += 1
    pad: int = (ksize - patch_size + (num_spatial_bins - 1) * stride) // 2
    out_size: int = (patch_size + 2 * pad - (ksize - 1) - 1) // stride + 1 if stride > 0 else 0
    if pad < 0 or out_size != num_spatial_bins:
        raise ValueError(
            f"Patch size {patch_size} is incompatible with the requested number of spatial bins "
            f"{num_spatial_bins} for SIFT descriptor. Usually it happens when patch size is too small "
            "for num_spatial_bins specified"
        )
    return ksize, stride, pad


class SIFTDescriptor(nn.Module):
    r"""Describe square grayscale patches with SIFT histograms of gradient orientation.

    ``sift = SIFTDescriptor(patch_size)``, then ``descs = sift(patches)`` takes grayscale patches
    ``(B, 1, patch_size, patch_size)``, 41 pixels square by default, and returns one descriptor per patch,
    ``(B, num_ang_bins * num_spatial_bins ** 2)``: ``(B, 128)`` with the default 8 angle bins and 4 x 4 spatial
    cells, RootSIFT by default, in kornia's angle-major layout. The patches must already be sampled, scaled and
    oriented; to describe LAFs on an image, wrap it in :class:`LAFDescriptor` with the same ``patch_size``. For a
    descriptor at every position of an image, use :class:`DenseSIFTDescriptor` instead, and to describe or orient
    LAFs without extracting patches, :class:`SIFTDescriptorFromPyramid`.

    Convention:
        - The input is a stack of grayscale patches, ``patch_size`` pixels square (41 by default; another size
          raises), with rows along :math:`+y` and columns along :math:`+x`, as
          :func:`~kornia.feature.extract_patches_from_pyramid` samples them from LAFs
          (see :ref:`Local features <local-features-conventions>`).
        - The output is in kornia's angle-major SIFT layout, which
          :func:`~kornia.feature.convert_sift_descriptor_layout` defines and reorders to OpenCV's. In the patch of a
          LAF oriented by :class:`~kornia.feature.LAFOrienter`, the dominant gradient direction it found points along
          :math:`+x`, the centre of angle bin 0.
        - The ``num_spatial_bins`` x ``num_spatial_bins`` grid of spatial cells and the Gaussian weighting window are
          both centred on the patch centre :math:`(\text{patch\_size} - 1) / 2`; ``get_sift_bin_ksize_stride_pad``
          gives the cell spacing and pooling kernel. A patch mirrored upside down therefore has a descriptor that is a
          permutation of the original's; so does a patch mirrored left to right when ``num_ang_bins`` is even, and a
          ``torch.rot90``-rotated one when ``num_ang_bins`` is a multiple of four, as the default 8 is.
        - The descriptor is L2-normalised, clipped at ``clipval`` and L2-normalised again, so an output entry can
          exceed ``clipval``. With ``rootsift=True``, the default, it is then L1-normalised and square-rooted
          (RootSIFT). Either way a row has unit L2 norm, except for a flat patch: it has no gradient and gives an
          all-zero descriptor, or ``1e-5`` in every entry with RootSIFT. OpenCV's ``cv2.SIFT`` returns the
          ``rootsift=False`` descriptor scaled to an L2 norm of about 512 and rounded to integers.
        - An intensity change :math:`a x + b` with :math:`a > 0` gives the same descriptor unless it leaves the patch
          nearly flat, so a patch in ``[0, 1]`` and the same patch in ``[0, 255]`` give one descriptor.

    Args:
        patch_size: Input patch size in pixels. Some sizes cannot hold a centred grid of ``num_spatial_bins`` cells,
            such as 7 with 4 bins, and raise ``ValueError`` when the module is built.
        num_ang_bins: Number of angular bins.
        num_spatial_bins: Number of spatial bins per side.
        clipval: clipping value to reduce single-bin dominance
        rootsift: if ``True``, RootSIFT (Arandjelović et. al, 2012) is computed.

    Returns:
        SIFT descriptor of the patches.

    Shape:
        - Input: ``(B, 1, patch_size, patch_size)``
        - Output: ``(B, num_ang_bins * num_spatial_bins ** 2)``

    See Also:
        - :class:`DenseSIFTDescriptor`: a descriptor at every position of an image, as a map, with no Gaussian
          weighting of the cells.
        - :class:`SIFTDescriptorFromPyramid`: describes, and can orient, LAFs on an image without extracting patches.
        - :func:`convert_sift_descriptor_layout`: reorders the descriptors into OpenCV's layout.
        - :class:`LAFDescriptor`: runs this module on a patch per LAF of an image.
        - :class:`SIFTFeature`: detects DoG keypoints and, with the default ``"patch"`` backend, describes them with
          this module.
        - :class:`MKDDescriptor`: another handcrafted patch descriptor, from kernel embeddings of the gradients.
        - :class:`HardNet`: a learned descriptor of 32 x 32 patches.

    Example:
        >>> input = torch.rand(23, 1, 32, 32)
        >>> SIFT = SIFTDescriptor(32, 8, 4)
        >>> descs = SIFT(input) # 23x128

    """

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"num_ang_bins={self.num_ang_bins}, "
            f"num_spatial_bins={self.num_spatial_bins}, "
            f"patch_size={self.patch_size}, "
            f"rootsift={self.rootsift}, "
            f"clipval={self.clipval})"
        )

    def __init__(
        self,
        patch_size: int = 41,
        num_ang_bins: int = 8,
        num_spatial_bins: int = 4,
        rootsift: bool = True,
        clipval: float = 0.2,
    ) -> None:
        super().__init__()
        self.eps = 1e-10
        self.num_ang_bins = num_ang_bins
        self.num_spatial_bins = num_spatial_bins
        self.clipval = clipval
        self.rootsift = rootsift
        self.patch_size = patch_size

        ks: int = self.patch_size
        sigma: float = float(ks) / math.sqrt(2.0)
        # non-persistent: fully determined by `patch_size`, so it must not enter `state_dict()`
        # (that would break existing checkpoints), but it must still follow `.to()`.
        self.register_buffer("gk", get_gaussian_kernel2d((ks, ks), (sigma, sigma), True), persistent=False)

        (self.bin_ksize, self.bin_stride, self.pad) = get_sift_bin_ksize_stride_pad(patch_size, num_spatial_bins)

        nw = get_sift_pooling_kernel(ksize=self.bin_ksize).float()
        self.pk = nn.Conv2d(
            1,
            1,
            kernel_size=(nw.size(0), nw.size(1)),
            stride=(self.bin_stride, self.bin_stride),
            padding=(self.pad, self.pad),
            bias=False,
        )
        self.pk.weight.data.copy_(nw.reshape(1, 1, nw.size(0), nw.size(1)))

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        # The pooling kernel used to be 2 * int(patch_size / (num_spatial_bins + 1)) wide at every patch size; the
        # centred grid widens it by one pixel at some, 41 among them. A state dict saved with the narrower kernel
        # holds an untrained kernel that `patch_size` fully determines, so it is replaced by the untrained kernel of
        # the current width instead of failing a strict load on its shape -- rebuilt here, not copied from `self.pk`,
        # which may have been trained since construction. A kernel with any other values still fails.
        key = prefix + "pk.weight"
        weight = state_dict.get(key)
        if isinstance(weight, torch.Tensor) and weight.shape != self.pk.weight.shape:
            former = get_sift_pooling_kernel(2 * int(self.patch_size / (self.num_spatial_bins + 1)))
            former = former.to(weight.dtype).reshape(1, 1, *former.shape)
            if weight.shape == former.shape and torch.equal(weight.cpu(), former):
                current = get_sift_pooling_kernel(self.bin_ksize).float()
                state_dict[key] = current.reshape(1, 1, *current.shape).to(weight.device, weight.dtype)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def get_pooling_kernel(self) -> torch.Tensor:
        """Return the spatial pooling kernel used for histogram accumulation.

        Returns:
            Detached copy of the convolution kernel tensor from the pooling layer.
        """
        return self.pk.weight.detach().clone()

    def get_weighting_kernel(self) -> torch.Tensor:
        """Return the Gaussian weighting kernel used before orientation pooling.

        A float64 input is weighted with the same window built in float64, not with this buffer, which holds it rounded
        to float32.

        Returns:
            Detached copy of the Gaussian kernel tensor.
        """
        return self.gk.detach().clone()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        r"""Compute SIFT descriptors for square grayscale patches.

        Args:
            input: Patch tensor shaped ``(B, 1, patch_size, patch_size)``.

        Returns:
            Descriptor tensor of size ``(B, num_ang_bins * num_spatial_bins ** 2)``.
        """
        KORNIA_CHECK_SHAPE(input, ["B", "1", f"{self.patch_size}", f"{self.patch_size}"])
        pk_weight = self.pk.weight.to(input.dtype).to(input.device)
        pk_bias = self.pk.bias
        if pk_bias is not None:
            pk_bias = pk_bias.to(input.dtype).to(input.device)

        grads = _exact_first_order_gradient(input, "diff")
        # unpack the edges
        gx = grads[:, :, 0]
        gy = grads[:, :, 1]

        mag, ori = _gradient_magnitude_orientation(gx, gy, self.eps)
        gk = self.gk
        if mag.dtype == torch.float64:
            # Built in float64 rather than cast from the buffer, which holds the window rounded to float32.
            sigma = float(self.patch_size) / math.sqrt(2.0)
            ks = self.patch_size
            gk = get_gaussian_kernel2d((ks, ks), (sigma, sigma), True, device=mag.device, dtype=torch.float64)
        mag = mag * gk.expand_as(mag).type_as(mag).to(mag.device)
        o_big = float(self.num_ang_bins) * ori / (2.0 * math.pi)

        bo0_big_ = torch.floor(o_big)
        wo1_big_ = o_big - bo0_big_
        bo0_big = bo0_big_ % self.num_ang_bins
        bo1_big = (bo0_big + 1) % self.num_ang_bins
        wo0_big = (1.0 - wo1_big_) * mag
        wo1_big = wo1_big_ * mag

        ang_bins = torch.cat(
            [
                F.conv2d(
                    (bo0_big == i).to(input.dtype) * wo0_big + (bo1_big == i).to(input.dtype) * wo1_big,
                    pk_weight,
                    pk_bias,
                    self.pk.stride,
                    self.pk.padding,
                    self.pk.dilation,
                    self.pk.groups,
                )
                for i in range(self.num_ang_bins)
            ],
            1,
        )
        ang_bins = ang_bins.flatten(1)
        # A constant patch has an all-zero gradient and therefore a zero-norm descriptor; the
        # default `eps` is not representable in float16, where it would come back NaN.
        ang_bins = _l2_normalize(ang_bins, dim=1)
        ang_bins = torch.clamp(ang_bins, 0.0, float(self.clipval))
        ang_bins = _l2_normalize(ang_bins, dim=1)
        if self.rootsift:
            ang_bins = _rootsift(ang_bins, self.eps)
        return ang_bins


def _rootsift(desc: torch.Tensor, eps: float) -> torch.Tensor:
    r"""L1-normalise and take the square root, the RootSIFT step, with a dtype-safe ``eps``.

    ``sqrt`` has an infinite backward at zero, and most bins of a SIFT histogram are zero, so ``eps`` keeps
    the gradient finite. A float16 input cannot carry the 1e-10 guard -- it underflows to zero -- and the
    smallest float16 normal, 6.1e-5, is not neutral: every empty bin would read ``sqrt(6.1e-5) = 0.0078``
    and push the descriptor norm to ~1.004. The step is therefore computed in float32 for a float16 input
    and cast back; float32 and float64 inputs take the same expression as before, unchanged.
    """
    if desc.dtype == torch.float16:
        return torch.sqrt(F.normalize(desc.float(), p=1, eps=1e-12) + eps).to(desc.dtype)
    return torch.sqrt(F.normalize(desc, p=1, eps=1e-12) + eps)


_SIFT_DESCRIPTOR_LAYOUTS = ("kornia", "opencv")


def _check_sift_descriptor_layout(layout: str) -> None:
    if layout not in _SIFT_DESCRIPTOR_LAYOUTS:
        raise ValueError(f"Unknown SIFT descriptor layout {layout!r}; expected one of {_SIFT_DESCRIPTOR_LAYOUTS}")


def _opencv_order(num_ang_bins: int, num_spatial_bins: int) -> list[int]:
    """For each OpenCV descriptor position, the kornia position holding the same histogram value."""
    cells = num_spatial_bins * num_spatial_bins
    # Negating the angle maps bin a to bin -a (mod num_ang_bins); the map is its own inverse.
    return [((-angle) % num_ang_bins) * cells + cell for cell in range(cells) for angle in range(num_ang_bins)]


def convert_sift_descriptor_layout(
    descriptors: torch.Tensor,
    source: str,
    target: str,
    num_ang_bins: int = 8,
    num_spatial_bins: int = 4,
) -> torch.Tensor:
    r"""Reorder SIFT descriptors between kornia's layout and OpenCV's.

    ``opencv_descs = convert_sift_descriptor_layout(descs, "kornia", "opencv")`` takes SIFT descriptors with the
    descriptor dimension last, ``(*, A * S ** 2)``, and returns the same values reordered into the ``target``
    layout, with the input's shape, dtype and device. For the ``(B, A * S ** 2, H_out, W_out)`` map of
    :class:`DenseSIFTDescriptor`, move the channels last first and back afterwards:
    ``convert_sift_descriptor_layout(dense.movedim(1, -1), "kornia", "opencv").movedim(-1, 1)``. A reordering does
    not make descriptors sampled by different methods equal.

    Both layouts hold the same histogram values, one per angle bin :math:`a` and spatial cell :math:`(y, x)`
    of the frame, with :math:`A` = ``num_ang_bins`` and :math:`S` = ``num_spatial_bins``:

    - ``"kornia"``, the layout of every kornia SIFT descriptor (:class:`~kornia.feature.SIFTDescriptor`,
      :class:`~kornia.feature.SIFTDescriptorFromPyramid`, the channels of :class:`~kornia.feature.DenseSIFTDescriptor`,
      and :class:`~kornia.feature.SIFTFeature` and :class:`~kornia.feature.SIFTFeatureScaleSpace` with either
      ``descriptor_backend``): angle-major, value
      :math:`(a, y, x)` at index :math:`a S^2 + y S + x`. Bin :math:`a` is centred on the direction
      :math:`2 \pi a / A`, measured from :math:`+x` towards :math:`+y`, with :math:`y` growing downwards as image
      rows do.
    - ``"opencv"``, the layout of OpenCV's ``cv2.SIFT``: spatial-major, index :math:`(y S + x) A + a'`, with angles
      measured from :math:`+x` towards :math:`-y`. A gradient in kornia's bin :math:`a` falls in OpenCV's bin
      :math:`a' = -a \bmod A`.

    LightGlue's ``"sift"`` weights expect the ``"opencv"`` layout: convert kornia descriptors before passing them to
    :class:`~kornia.feature.LightGlueMatcher` with ``"sift"``. The conversion only reorders values, so it applies
    equally to SIFT and RootSIFT descriptors and keeps their scale; converting back restores the input exactly.

    Args:
        descriptors: SIFT descriptors of shape ``(*, A * S ** 2)``.
        source: layout of ``descriptors``, ``"kornia"`` or ``"opencv"``.
        target: layout to return, ``"kornia"`` or ``"opencv"``.
        num_ang_bins: number of angle bins :math:`A`.
        num_spatial_bins: number of spatial bins :math:`S` per side.

    Returns:
        The descriptors in the ``target`` layout, with the input's shape, dtype and device.

    Raises:
        ValueError: for a layout other than ``"kornia"`` and ``"opencv"``, or a bin count below 1.
        BaseError: if the last dimension of ``descriptors`` is not ``A * S ** 2``.

    See Also:
        - :class:`SIFTDescriptor`: SIFT descriptors of patches, in the ``"kornia"`` layout.
        - :class:`DenseSIFTDescriptor`: a map of SIFT descriptors, with the ``"kornia"`` layout along its channels.
        - :class:`SIFTDescriptorFromPyramid`: SIFT descriptors of LAFs, in the ``"kornia"`` layout.
        - :class:`LightGlueMatcher`: its ``"sift"`` weights expect the ``"opencv"`` layout.

    Example:
        >>> descs = SIFTDescriptor(32)(torch.rand(4, 1, 32, 32))
        >>> opencv_descs = convert_sift_descriptor_layout(descs, "kornia", "opencv")
        >>> torch.equal(convert_sift_descriptor_layout(opencv_descs, "opencv", "kornia"), descs)
        True

    """
    _check_sift_descriptor_layout(source)
    _check_sift_descriptor_layout(target)
    if num_ang_bins < 1 or num_spatial_bins < 1:
        raise ValueError(
            f"SIFT bin counts must be positive. Got num_ang_bins={num_ang_bins}, num_spatial_bins={num_spatial_bins}"
        )
    size = num_ang_bins * num_spatial_bins * num_spatial_bins
    KORNIA_CHECK(
        descriptors.shape[-1] == size,
        lambda: (
            f"Expected descriptors of size num_ang_bins * num_spatial_bins**2 = {size}, got {descriptors.shape[-1]}"
        ),
    )
    if source == target:
        order = list(range(size))
    elif target == "opencv":
        order = _opencv_order(num_ang_bins, num_spatial_bins)
    else:
        # Invert the permutation: kornia position k takes the OpenCV value that `_opencv_order` sends to k.
        inverse = [0] * size
        for opencv_index, kornia_index in enumerate(_opencv_order(num_ang_bins, num_spatial_bins)):
            inverse[kornia_index] = opencv_index
        order = inverse
    return descriptors.index_select(-1, torch.tensor(order, device=descriptors.device, dtype=torch.long))


def sift_describe(
    input: torch.Tensor,
    patch_size: int = 41,
    num_ang_bins: int = 8,
    num_spatial_bins: int = 4,
    rootsift: bool = True,
    clipval: float = 0.2,
) -> torch.Tensor:
    r"""Compute the sift descriptor.

    See :class:`~kornia.feature.SIFTDescriptor` for details.
    """
    return SIFTDescriptor(patch_size, num_ang_bins, num_spatial_bins, rootsift, clipval)(input)


class DenseSIFTDescriptor(nn.Module):
    """Compute a SIFT descriptor at every position of a grayscale image, as a dense map.

    ``dsift = DenseSIFTDescriptor()``, then ``descs = dsift(image)`` takes grayscale images ``(B, 1, H, W)`` and
    returns a descriptor map ``(B, num_ang_bins * num_spatial_bins ** 2, H_out, W_out)``, ``(B, 128, H_out, W_out)``
    with the default bins: ``descs[b, :, i, j]`` is the SIFT descriptor of an upright square of
    ``num_spatial_bins * spatial_bin_size`` pixels (16 by default) placed as the Convention block gives, so every
    output describes one fixed scale and orientation, and ``stride`` sets the spacing of the output grid. To describe
    patches you have already sampled, use :class:`SIFTDescriptor` instead, and to describe LAFs at their own scale and
    orientation, :class:`SIFTDescriptorFromPyramid`.

    Convention:
        - Every output pixel is a SIFT descriptor of the image around the input position given below. Its
          ``num_spatial_bins`` x ``num_spatial_bins`` cells are ``spatial_bin_size`` pixels apart, each cell pooling a
          triangular window of ``spatial_bin_size`` pixels (see ``get_sift_pooling_kernel``), so the cells tile an
          extent of ``num_spatial_bins * spatial_bin_size`` pixels. The cell spacing is that of
          :class:`SIFTDescriptor` and of the VLFeat ``vl_dsift`` grid.
        - Output pixel ``(i, j)`` describes the neighbourhood centred on the input position
          ``x = j * stride - padding + (num_spatial_bins - 1) * spatial_bin_size / 2 - e / 2`` (``y`` likewise from
          ``i``), in pixel-centre coordinates where the first input pixel is at 0, with ``e`` 1 for an even
          ``spatial_bin_size`` and 0 for an odd one. The centre lies on a pixel when
          ``(num_spatial_bins - 1) * spatial_bin_size`` and ``e`` have the same parity, and half way between two
          pixels otherwise.
        - The channels are in kornia's angle-major SIFT layout, channel
          ``a * num_spatial_bins**2 + cy * num_spatial_bins + cx`` for angle bin ``a`` and cell ``(cy, cx)``, the entry
          order of :class:`SIFTDescriptor`; move them last before :func:`convert_sift_descriptor_layout`. Clipping,
          RootSIFT (the default) and the output for a flat neighbourhood are those of :class:`SIFTDescriptor` (see its
          Convention block), but the cells are not weighted by a Gaussian window.

    Args:
        num_ang_bins: Number of angular bins. (8 is default)
        num_spatial_bins: Number of spatial bins per descriptor (4 is default). With an odd
            ``num_spatial_bins`` and an odd ``spatial_bin_size``,
            ``padding = (num_spatial_bins - 1) * spatial_bin_size / 2`` keeps the feature map size at ``stride=1``.
        spatial_bin_size: Size of a spatial bin in pixels, and the distance between neighbouring bins (4 is default)
        clipval: clipping value to reduce single-bin dominance
        rootsift: (bool) if True, RootSIFT (Arandjelović et. al, 2012) is computed
        stride: step between neighbouring outputs in pixels (1 is default)
        padding: zero padding of the pooled bin maps in pixels, on every side (1 is default)

    Returns:
        torch.Tensor: DenseSIFT descriptor of the image

    Shape:
        - Input: ``(B, 1, H, W)``
        - Output: ``(B, num_ang_bins * num_spatial_bins ** 2, H_out, W_out)``, with
          ``H_out = (H + e + 2 * padding - (num_spatial_bins - 1) * spatial_bin_size - 1) // stride + 1`` and
          ``W_out`` likewise, where ``e`` is 1 for an even ``spatial_bin_size`` and 0 for an odd one. An image for
          which either would be below 1 raises ``RuntimeError``.

    See Also:
        - :class:`SIFTDescriptor`: one descriptor per given patch, with the cells weighted by a Gaussian window.
        - :class:`SIFTDescriptorFromPyramid`: descriptors of given LAFs, each at its own scale and orientation.
        - :func:`convert_sift_descriptor_layout`: reorders the channels into OpenCV's layout, once moved last.

    Example:
        >>> input =  torch.rand(2, 1, 200, 300)
        >>> SIFT = DenseSIFTDescriptor()
        >>> descs = SIFT(input) # 2x128x191x291

    """

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"num_ang_bins={self.num_ang_bins}, "
            f"num_spatial_bins={self.num_spatial_bins}, "
            f"spatial_bin_size={self.spatial_bin_size}, "
            f"rootsift={self.rootsift}, "
            f"stride={self.stride}, "
            f"clipval={self.clipval})"
        )

    def __init__(
        self,
        num_ang_bins: int = 8,
        num_spatial_bins: int = 4,
        spatial_bin_size: int = 4,
        rootsift: bool = True,
        clipval: float = 0.2,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.eps = 1e-10
        self.num_ang_bins = num_ang_bins
        self.num_spatial_bins = num_spatial_bins
        self.spatial_bin_size = spatial_bin_size
        self.clipval = clipval
        self.rootsift = rootsift
        self.stride = stride
        self.pad = padding

        # Only allocate pooling kernels once during construction
        nw = get_sift_pooling_kernel(ksize=self.spatial_bin_size).float()
        self.register_buffer("_bin_pooling_kernel_weight", nw.reshape(1, 1, nw.size(0), nw.size(1)))
        bin_pooling_kernel = nn.Conv2d(
            1,
            1,
            kernel_size=(nw.size(0), nw.size(1)),
            stride=(1, 1),
            bias=False,
            padding=(nw.size(0) // 2, nw.size(1) // 2),
        )
        bin_pooling_kernel.weight.data.copy_(self._bin_pooling_kernel_weight)
        self.bin_pooling_kernel = bin_pooling_kernel

        Pw = _get_reshape_kernel(num_ang_bins, num_spatial_bins, num_spatial_bins).float()
        self.register_buffer("_poolingconv_weight", Pw)
        PoolingConv = nn.Conv2d(
            num_ang_bins,
            num_ang_bins * num_spatial_bins**2,
            kernel_size=(num_spatial_bins, num_spatial_bins),
            stride=(self.stride, self.stride),
            bias=False,
            padding=(self.pad, self.pad),
            dilation=(self.spatial_bin_size, self.spatial_bin_size),
        )
        PoolingConv.weight.data.copy_(self._poolingconv_weight)
        self.PoolingConv = PoolingConv

    def get_pooling_kernel(self) -> torch.Tensor:
        """Return the pooling kernel for dense SIFT binning.

        Returns:
            Detached copy of the pooling weights.
        """
        return self.bin_pooling_kernel.weight.detach().clone()

    def get_gradient_histograms(self, input: torch.Tensor) -> torch.Tensor:
        """Return unnormalised angular histogram maps before spatial pooling.

        The result has shape ``(B, num_ang_bins, H, W)``.  It is useful when a
        caller shares an image pyramid between orientation assignment and sparse
        descriptor extraction.
        """
        KORNIA_CHECK_SHAPE(input, ["B", "1", "H", "W"])
        return _dense_sift_histograms(input, self.num_ang_bins, self.eps)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute dense SIFT descriptors over a full image grid.

        Args:
            input: Grayscale image tensor with shape ``(B, 1, H, W)``.

        Returns:
            Dense descriptor map tensor with channel dimension
            ``num_ang_bins * num_spatial_bins**2``.
        """
        KORNIA_CHECK_SHAPE(input, ["B", "1", "H", "W"])

        _B, _CH, _W, _H = input.size()
        bin_pooling_weight = self.bin_pooling_kernel.weight.to(input.dtype).to(input.device)
        bin_pooling_bias = self.bin_pooling_kernel.bias
        if bin_pooling_bias is not None:
            bin_pooling_bias = bin_pooling_bias.to(input.dtype).to(input.device)
        poolingconv_weight = self.PoolingConv.weight.to(input.dtype).to(input.device)
        poolingconv_bias = self.PoolingConv.bias
        if poolingconv_bias is not None:
            poolingconv_bias = poolingconv_bias.to(input.dtype).to(input.device)
        histograms = self.get_gradient_histograms(input)
        # Keep the original per-bin convolution batch: folding angular bins into
        # the batch can select different kernels and alter established numerics.
        ang_bins = torch.cat(
            [
                F.conv2d(
                    histograms[:, i : i + 1].contiguous(),
                    bin_pooling_weight,
                    bin_pooling_bias,
                    self.bin_pooling_kernel.stride,
                    self.bin_pooling_kernel.padding,
                    self.bin_pooling_kernel.dilation,
                    self.bin_pooling_kernel.groups,
                )
                for i in range(self.num_ang_bins)
            ],
            1,
        )

        out_no_norm = F.conv2d(
            ang_bins,
            poolingconv_weight,
            poolingconv_bias,
            self.PoolingConv.stride,
            self.PoolingConv.padding,
            self.PoolingConv.dilation,
            self.PoolingConv.groups,
        )
        # Both bounds are floats: torch.onnx's dynamo exporter finds no aten.clamp overload for an int lower and a
        # float upper bound (torch 2.15 and 2.17.0.dev20261204), so `clamp(0, clipval)` failed to export. Same values.
        out = _l2_normalize(out_no_norm, dim=1).clamp(0.0, float(self.clipval))
        out = _l2_normalize(out, dim=1)
        if self.rootsift:
            out = _rootsift(out, self.eps)
        return out

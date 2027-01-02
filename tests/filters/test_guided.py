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

import math
import re
from fractions import Fraction
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kornia.core._compat import torch_version_ge
from kornia.core.exceptions import AsyncCheckError, BaseError, TypeCheckError
from kornia.filters import GuidedBlur, box_blur, guided_blur
from kornia.filters.guided import _preprocess_fast_guided_blur, _subsample_indices, _window_statistics

from testing.base import BaseTester, raises_value_check, supports_reflect_padding, supports_replicate_padding

# The fast-filter grid checks retain their broad half-precision tolerances.
# Small-regularization regressions below separately check covariance accuracy.
_HALF_TOLERANCE = {torch.float16: 0.01, torch.bfloat16: 0.05}


def _value_eps(dtype):
    return 1.0 if dtype in _HALF_TOLERANCE else 0.1


def _subsampled_pixels(size, subsample):
    """The pixels the subsampled grid keeps, in exact rational arithmetic.

    ``max(size // s, 1)`` of them; pixel ``i`` is the one nearest (a tie rounding up) to the centre the bilinear
    upsample gives it, ``(i + 1/2) * size / rows - 1/2``, less the ``(s - 1) / 2`` offset of every ``s``-th pixel.
    """
    rows = max(size // subsample, 1)
    centres = (Fraction(2 * i + 1, 2) * size / rows - Fraction(1, 2) - Fraction(subsample - 1, 2) for i in range(rows))
    return [min(max(math.floor(c + Fraction(1, 2)), 0), size - 1) for c in centres]


def _fast_guided_filter_reference(guidance, input, kernel_size, eps, subsample, border_type="reflect"):
    """He and Sun, "Fast Guided Filter" (arXiv:1505.00996), Algorithm 1, per pixel in float64 on the CPU.

    The coefficient maps ``a`` (``C x C_in`` per pixel) and ``b`` are solved on the subsampled grid, window-averaged and
    resized back to the full ``(H, W)`` of the input, which is the contract for any ``H`` and ``W``.
    """
    guidance, input = guidance.cpu().double(), input.cpu().double()
    (_, C, H, W), C_in = guidance.shape, input.shape[1]
    rows, cols = _subsampled_pixels(H, subsample), _subsampled_pixels(W, subsample)
    g = guidance[..., rows, :][..., cols]
    p = input[..., rows, :][..., cols]
    kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    # 2 * r + 1 for a whole radius r on the subsampled grid, so the window is centred on its pixel
    window = tuple(2 * math.ceil(Fraction((k - 1) // subsample, 2)) + 1 for k in kernel_size)

    def mean(x):
        return box_blur(x, window, border_type)

    mean_g, mean_p = mean(g), mean(p)
    corr_gg = mean(torch.einsum("bihw,bjhw->bijhw", g, g).flatten(1, 2)).unflatten(1, (C, C))
    corr_gp = mean(torch.einsum("bihw,bjhw->bijhw", g, p).flatten(1, 2)).unflatten(1, (C, C_in))
    var_gg = corr_gg - torch.einsum("bihw,bjhw->bijhw", mean_g, mean_g)
    cov_gp = corr_gp - torch.einsum("bihw,bjhw->bijhw", mean_g, mean_p)
    a = torch.linalg.solve(
        var_gg.permute(0, 3, 4, 1, 2) + eps * torch.eye(C, dtype=g.dtype), cov_gp.permute(0, 3, 4, 1, 2)
    )
    b = mean_p.permute(0, 2, 3, 1) - torch.einsum("bhwc,bhwcq->bhwq", mean_g.permute(0, 2, 3, 1), a)
    mean_a = mean(a.permute(0, 3, 4, 1, 2).flatten(1, 2))
    mean_b = mean(b.permute(0, 3, 1, 2))
    mean_a = F.interpolate(mean_a, size=(H, W), mode="bilinear").unflatten(1, (C, C_in))
    mean_b = F.interpolate(mean_b, size=(H, W), mode="bilinear")
    return mean_b + torch.einsum("bchw,bcqhw->bqhw", guidance, mean_a)


def _scale_factor_interpolate(x, size=None, scale_factor=None, mode=None, **kwargs):
    """``interpolate`` as the filter called it before ``size=``: with ``scale_factor`` (``1 / s`` down, ``s`` up).

    Stands in for ``kornia.filters.guided.interpolate``. A call that already passes ``scale_factor`` goes through
    untouched; a ``size=`` call is turned into the call that was made before, for the same integer ratio, so the two can
    be compared bit for bit: nearest with ``1 / s`` when it shrinks, bilinear with ``s`` when it grows. The mode of the
    call under test is deliberately not taken over.
    """
    if size is None:
        return F.interpolate(x, scale_factor=scale_factor, mode=mode, **kwargs)
    assert not kwargs
    (h, w), (H, W) = x.shape[-2:], size
    ratio = max(h, H) // min(h, H)
    assert ratio > 1
    assert ratio * min(h, H) == max(h, H)
    assert ratio * min(w, W) == max(w, W)
    assert max(w, W) // min(w, W) == ratio
    if H < h:
        return F.interpolate(x, scale_factor=1 / ratio, mode="nearest")
    return F.interpolate(x, scale_factor=ratio, mode="bilinear")


class TestGuidedBlur(BaseTester):
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("eps", [1e-4, 1e-3])
    def test_flat_guidance_small_regularization(self, guide_dim, eps, device, dtype):
        """Constant guidance reduces to two input means even with small regularization."""
        guide = torch.full((1, guide_dim, 9, 13), 0.5, device=device, dtype=dtype)
        image = torch.linspace(0.1, 0.9, 117, device=device, dtype=dtype).reshape(1, 1, 9, 13)
        # A constant guidance has zero covariance: the result is the mean of
        # the local input means, independently of the regularization.
        expected = image.double() if dtype == torch.float64 else image.float()
        for _ in range(2):
            expected = F.avg_pool2d(F.pad(expected, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
        actual = guided_blur(guide, image, 5, eps)
        assert actual.dtype == dtype
        self.assert_close(actual, expected.to(dtype))

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="half-precision covariance regression")
    @pytest.mark.parametrize("guide_dim", [1, 3])
    def test_half_low_contrast_gradients(self, guide_dim, device, dtype):
        """Half-precision low-contrast outputs and gradients match float32 calculations."""
        guide = torch.linspace(0.45, 0.55, 63, device=device, dtype=dtype).reshape(1, 1, 7, 9)
        guide = guide.repeat(1, guide_dim, 1, 1).requires_grad_()
        expected_input = guide.detach().clone().requires_grad_()
        actual = guided_blur(guide, guide, 5, 1e-4)
        expected_guide = expected_input.float()
        expected = guided_blur(expected_guide, expected_guide, 5, 1e-4).to(dtype)
        actual_grad = torch.autograd.grad(actual.float().square().mean(), guide)[0]
        expected_grad = torch.autograd.grad(expected.float().square().mean(), expected_input)[0]
        assert torch.isfinite(actual_grad).all()
        self.assert_close(actual, expected)
        # The gradients are at most 0.02, below bfloat16's 4 * eps of 0.031: scale the absolute tolerance to them.
        tolerance = 4 * torch.finfo(dtype).eps
        self.assert_close(actual_grad, expected_grad, atol=tolerance * expected_grad.abs().max().item(), rtol=tolerance)

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="half-precision covariance regression")
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("separate_input", [False, True])
    def test_half_inputs_are_filtered_in_float32(self, guide_dim, separate_input, device, dtype):
        """A half-precision call returns the float32 result for the same values, rounded once to its dtype.

        A separate ``input`` enters the window statistics in float32 too: left in half precision, the rounding of
        ``E[p]`` alone costs ``E[g p] - E[g] E[p]`` several units in the last place of the result here.
        """
        guide = torch.linspace(0.45, 0.55, 63, device=device, dtype=dtype).reshape(1, 1, 7, 9)
        guide = guide.repeat(1, guide_dim, 1, 1)
        image = guide
        if separate_input:
            image = torch.linspace(0.8, 0.2, 63, device=device, dtype=dtype).reshape(1, 1, 7, 9)
        guide32 = guide.float()
        expected = guided_blur(guide32, image.float() if separate_input else guide32, 5, 1e-4).to(dtype)
        self.assert_close(guided_blur(guide, image, 5, 1e-4), expected, rtol=0, atol=0)

    @pytest.mark.applies_to(dtypes=("float32",), reason="float32 window-statistics cancellation (#7038)")
    @pytest.mark.parametrize("case", ["smooth", "bright_region", "rgb", "rgb_k31", "constant_border"])
    def test_float32_bright_smooth_guidance_7038(self, case, device, dtype):
        """float32 matches the float64 filter of the same values where ``E[g*g] - E[g]**2`` cancels (#7038).

        A smooth, bright 8-bit guidance (sky, wall, skin) with ``eps=1e-6``. With the window statistics taken as
        ``E[g*g] - E[g]**2`` in float32, the result here was off by up to 0.8 8-bit levels with grayscale guidance and
        5.8 with RGB guidance on CPU. The tolerance is a hundredth of an 8-bit level, and a fifth for the small bright
        region on a dark image, where subtracting the image mean helps least (0.06 levels on CPU, 0.12 on MPS). The
        float64 reference runs on the CPU, so the check also covers MPS, which has no float64.
        """
        yy, xx = torch.meshgrid(torch.arange(32), torch.arange(40), indexing="ij")
        smooth = ((0.85 + 0.08 * torch.sin(xx / 40.0) * torch.cos(yy / 30.0)) * 255).round() / 255
        guide = smooth[None, None]
        border_type, kernel_size = "reflect", 9
        if case == "bright_region":
            # The window mean is far from the image mean here, where subtracting the image mean helps least.
            guide = torch.full_like(guide, 0.05)
            guide[..., :8] = smooth[:, :8]
        elif case in ("rgb", "rgb_k31"):
            guide = guide.repeat(1, 3, 1, 1) * torch.tensor([1.0, 0.95, 0.9]).view(1, 3, 1, 1)
            if case == "rgb_k31":
                kernel_size = 31
        elif case == "constant_border":
            border_type = "constant"
        image = torch.rand(1, 1, 32, 40, generator=torch.Generator().manual_seed(0))

        actual = guided_blur(
            guide.to(device, dtype), image.to(device, dtype), kernel_size, 1e-6, border_type=border_type
        )
        expected = guided_blur(guide.double(), image.double(), kernel_size, 1e-6, border_type=border_type)
        assert actual.dtype == dtype
        levels = 0.2 if case == "bright_region" else 0.01
        self.assert_close(actual, expected.to(device, dtype), rtol=0, atol=levels / 255)

    @pytest.mark.applies_to(dtypes=("float32",), reason="the shifted window statistics are the float32 path (#7038)")
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("separate_input", [False, True])
    @pytest.mark.parametrize("kernel_size", [1, (3, 4), (5, 2), 7])
    @pytest.mark.parametrize("border_type", ["constant", "reflect", "replicate", "circular"])
    def test_window_statistics_7038(self, guide_dim, separate_input, kernel_size, border_type, device, dtype):
        """The float32 means and covariances match float64 ones taken from the padded windows directly."""
        generator = torch.Generator().manual_seed(0)
        g = 0.8 + 0.1 * torch.rand(2, guide_dim, 6, 7, generator=generator)
        p = torch.rand(2, 2, 6, 7, generator=generator) if separate_input else None
        ky, kx = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size

        actual = _window_statistics(
            g.to(device, dtype), None if p is None else p.to(device, dtype), (ky, kx), border_type, False
        )

        x = (g if p is None else torch.cat([g, p], 1)).double()
        pad = [(kx - 1) // 2, kx // 2, (ky - 1) // 2, ky // 2]
        x = F.pad(x, pad) if border_type == "constant" else F.pad(x, pad, mode=border_type)
        windows = x.unfold(-2, ky, 1).unfold(-2, kx, 1).flatten(-2)  # B, D, H, W, ky * kx
        mean = windows.mean(-1)
        centred = windows - mean.unsqueeze(-1)
        cov = torch.einsum("bihwn,bjhwn->bijhw", centred[:, :guide_dim], centred) / (ky * kx)
        expected = (mean[:, :guide_dim], mean[:, guide_dim:], cov[:, :, :guide_dim], cov[:, :, guide_dim:])
        if p is None:
            expected = (expected[0], expected[0], expected[2], expected[2])
        for a, e in zip(actual, expected):
            assert a.dtype == dtype
            self.assert_close(a, e.to(device, dtype), rtol=0, atol=1e-6)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    def test_meta_tensors(self, guide_dim):
        """A meta tensor has no autocast backend; the filter still infers its result shape and dtype."""
        guide = torch.empty(2, guide_dim, 9, 13, device="meta", dtype=torch.float16)
        image = torch.empty(2, 2, 9, 13, device="meta", dtype=torch.float16)
        for out, dtype in (
            (guided_blur(guide, image, 5, 0.01), torch.float16),
            (guided_blur(guide.float(), image, 5, 0.01), torch.float32),
        ):
            assert out.device.type == "meta"
            assert out.shape == image.shape
            assert out.dtype == dtype

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="CPU/CUDA autocast regression")
    @pytest.mark.parametrize("guide_dim", [1, 3])
    def test_autocast_preserves_covariance(self, guide_dim, device):
        """Autocast preserves the covariance accuracy of float32 inputs."""
        guide = torch.linspace(0.45, 0.55, 63, device=device).reshape(1, 1, 7, 9).repeat(1, guide_dim, 1, 1)
        expected = guided_blur(guide, guide, 5, 1e-4)
        autocast_dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            actual = guided_blur(guide, guide, 5, 1e-4)
        assert actual.dtype == expected.dtype
        self.assert_close(actual, expected)

    @pytest.mark.applies_to(
        when=lambda p: not (p["eps_dtype"] == torch.float64 and p["device_name"] == "mps"), reason="MPS has no float64"
    )
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("eps_dtype", [torch.float32, torch.float64])
    def test_tensor_regularization_output_dtype(self, guide_dim, eps_dtype, device, dtype):
        """Tensor regularization widens grayscale output while retaining multichannel output dtype."""
        guide = torch.full((1, guide_dim, 5, 7), 0.5, device=device, dtype=dtype)
        eps = torch.tensor([1e-3], device=device, dtype=eps_dtype)
        result = guided_blur(guide, guide, 3, eps)
        expected_dtype = torch.promote_types(dtype, eps_dtype) if guide_dim == 1 else dtype
        assert result.dtype == expected_dtype
        self.assert_close(result, torch.full_like(result, 0.5))

    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("input_dim", [1, 3])
    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    def test_smoke(self, batch_size, guide_dim, input_dim, kernel_size, device, dtype):
        H, W = 8, 16
        guide = torch.randn(batch_size, guide_dim, H, W, device=device, dtype=dtype)
        inp = torch.randn(batch_size, input_dim, H, W, device=device, dtype=dtype)

        # tensor eps -> with batch dim
        eps = 0.1 + torch.rand(batch_size, device=device, dtype=dtype)
        actual_A = guided_blur(guide, inp, kernel_size, eps)
        assert isinstance(actual_A, torch.Tensor)
        assert actual_A.shape == (batch_size, input_dim, H, W)

        # float and tuple sigmas -> same sigmas across batch
        eps_ = eps[0].item()
        actual_B = guided_blur(guide, inp, kernel_size, eps_)
        assert isinstance(actual_B, torch.Tensor)
        assert actual_B.shape == (batch_size, input_dim, H, W)

        self.assert_close(actual_A[0], actual_B[0])

        # fast guided filter
        actual_C = guided_blur(guide, inp, kernel_size, eps_, subsample=4)
        assert isinstance(actual_C, torch.Tensor)
        assert actual_C.shape == (batch_size, input_dim, H, W)

        # self-guidance
        actual_D = guided_blur(inp, inp, kernel_size, eps_)
        assert isinstance(actual_D, torch.Tensor)
        assert actual_D.shape == (batch_size, input_dim, H, W)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    @pytest.mark.parametrize("subsample", [1, 2])
    def test_separable_matches_nonseparable(
        self,
        guide_dim,
        kernel_size,
        subsample,
        device,
        dtype,
    ) -> None:
        height, width = 12, 16
        guide = torch.linspace(
            0.1,
            1.0,
            steps=guide_dim * height * width,
            device=device,
            dtype=dtype,
        ).reshape(1, guide_dim, height, width)
        inp = torch.linspace(
            1.0,
            0.1,
            steps=2 * height * width,
            device=device,
            dtype=dtype,
        ).reshape(1, 2, height, width)

        expected = guided_blur(
            guide,
            inp,
            kernel_size,
            eps=0.1,
            subsample=subsample,
            separable=False,
        )
        actual = guided_blur(
            guide,
            inp,
            kernel_size,
            eps=0.1,
            subsample=subsample,
            separable=True,
        )

        if dtype == torch.float16:
            # The two convolution decompositions accumulate rounding errors in different orders at
            # half precision. Only float16 needs this: measured worst case is 1.953e-03 against the
            # harness's 1e-03, while every bfloat16 case fits inside _DTYPE_PRECISIONS already.
            tolerance = 3 * torch.finfo(dtype).eps
            self.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        else:
            self.assert_close(actual, expected)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    def test_module_forwards_separable_to_all_box_blurs(
        self,
        guide_dim,
        device,
        dtype,
    ) -> None:
        guide = torch.ones(1, guide_dim, 8, 8, device=device, dtype=dtype)
        inp = torch.ones(1, 2, 8, 8, device=device, dtype=dtype)
        received_separable_values = []

        def tracked_box_blur(
            input_tensor: torch.Tensor,
            kernel_size: tuple[int, int] | int,
            border_type: str = "reflect",
            separable: bool = False,
        ) -> torch.Tensor:
            received_separable_values.append(separable)
            return box_blur(input_tensor, kernel_size, border_type, separable=separable)

        with patch(
            "kornia.filters.guided.box_blur",
            side_effect=tracked_box_blur,
        ):
            GuidedBlur(3, 0.1, separable=True)(guide, inp)

        assert received_separable_values
        assert all(received_separable_values), "Expected all box_blur calls to have separable=True"

    @pytest.mark.parametrize("input_dtype", [torch.uint8, torch.int16, torch.bool])
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("self_guided", [False, True])
    @pytest.mark.parametrize("subsample", [1, 2])
    @pytest.mark.parametrize("separable", [False, True])
    def test_integer_inputs_match_float32_5155(
        self,
        input_dtype: torch.dtype,
        guide_dim: int,
        self_guided: bool,
        subsample: int,
        separable: bool,
        device: torch.device,
    ) -> None:
        # Integer products must be promoted before computing the covariance, on the original image scale.
        generator = torch.Generator().manual_seed(0)
        low = -128 if input_dtype == torch.int16 else 0
        high = 2 if input_dtype == torch.bool else 256
        guide = torch.randint(low, high, (2, guide_dim, 9, 13), generator=generator).to(device, input_dtype)
        inp = (
            guide
            if self_guided
            else torch.randint(low, high, (2, 2, 9, 13), generator=generator).to(device, input_dtype)
        )
        float_guide = guide.float()
        float_input = float_guide if self_guided else inp.float()
        op = GuidedBlur(5, 100.0, subsample=subsample, separable=separable)

        expected = op(float_guide, float_input)
        actual = guided_blur(guide, inp, 5, 100.0, subsample=subsample, separable=separable)

        assert actual.shape == inp.shape
        assert actual.dtype == torch.float32
        assert actual.device == inp.device
        assert actual.isfinite().all()
        self.assert_close(actual, expected)
        self.assert_close(op(guide, inp), expected)

    @pytest.mark.parametrize("integer_guidance", [False, True])
    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("subsample", [1, 2])
    def test_mixed_integer_float32_inputs_5155(
        self, integer_guidance: bool, guide_dim: int, subsample: int, device: torch.device
    ) -> None:
        generator = torch.Generator().manual_seed(0)
        guide = torch.randint(256, (2, guide_dim, 9, 13), generator=generator).to(device, torch.uint8)
        inp = torch.randint(256, (2, 2, 9, 13), generator=generator).to(device, torch.uint8)
        expected = guided_blur(guide.float(), inp.float(), 5, 100.0, subsample=subsample)
        guide, inp = (guide, inp.float()) if integer_guidance else (guide.float(), inp)

        actual = guided_blur(guide, inp, 5, 100.0, subsample=subsample)

        assert actual.dtype == torch.float32
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("input_dim", [None, 2])
    @pytest.mark.parametrize("subsample", [1, 2])
    @pytest.mark.parametrize("separable", [False, True])
    def test_empty_batch(self, guide_dim, input_dim, subsample, separable, device, dtype):
        # #4429: multichannel guidance inferred the input channel count with ``-1``, which ``view``/``reshape``
        # cannot do for an empty batch. ``input_dim=None`` passes the guidance itself as the input.
        guide = torch.rand(0, guide_dim, 8, 10, device=device, dtype=dtype, requires_grad=True)
        inp = guide if input_dim is None else torch.rand(0, input_dim, 8, 10, device=device, dtype=dtype)
        actual = guided_blur(guide, inp, 3, 0.1, subsample=subsample, separable=separable)
        assert actual.shape == inp.shape
        assert actual.dtype == dtype
        actual.sum().backward()
        assert guide.grad is not None
        assert guide.grad.shape == guide.shape

    def test_exception(self):
        from kornia.core.exceptions import BaseError, TypeCheckError

        with pytest.raises(TypeCheckError) as errinfo:
            guided_blur(torch.rand(1, 1, 5, 5), 3, 3, 0.1)
        assert "Type mismatch: expected Tensor" in str(errinfo.value)

        with pytest.raises(BaseError) as errinfo:
            guided_blur(torch.rand(1, 1, 5, 5), torch.rand(2, 1, 5, 5), 3, 0.1)
        assert "same batch size and spatial dimensions" in str(errinfo.value)

    @pytest.mark.parametrize("eps", [-1.0, float("nan"), False, True])
    def test_invalid_scalar_eps_raises(self, eps):
        from kornia.core.exceptions import BaseError

        inp = torch.full((1, 1, 5, 5), 0.5)
        with pytest.raises(BaseError, match="eps must be non-negative"):
            guided_blur(inp, inp, 3, eps)

    @pytest.mark.cuda_device_assert
    @pytest.mark.parametrize(
        "eps_value",
        [-0.5, [0.1, -0.5], float("nan")],
        ids=["negative", "mixed", "nan"],
    )
    def test_invalid_tensor_eps_raises(self, eps_value, device, dtype, capfd):
        inp = torch.full((2, 1, 5, 5), 0.5, device=device, dtype=dtype)
        eps = torch.tensor(eps_value, device=device, dtype=dtype)
        mps_async = device.type == "mps" and torch_version_ge(2, 13)
        expected = RuntimeError if mps_async else AsyncCheckError
        with raises_value_check(device, "eps must be non-negative", capfd, expected_exception=expected):
            guided_blur(inp, inp, 3, eps)
            if mps_async:
                torch.mps.synchronize()

    @pytest.mark.parametrize("tensor_eps", [False, True], ids=["scalar", "tensor"])
    def test_zero_eps_positive_variance_7128(self, tensor_eps, device, dtype):
        # Self-guided grayscale linear fit is well defined at eps=0 when every window has positive variance.
        ramp = torch.linspace(0, 1, 64, device=device, dtype=dtype).reshape(1, 1, 8, 8)
        eps = torch.tensor([0.0], device=device, dtype=dtype) if tensor_eps else 0.0
        actual = guided_blur(ramp, ramp, 3, eps)
        self.assert_close(actual, ramp)

    def test_noncontiguous(self, device, dtype):
        batch_size = 3
        guide = torch.rand(3, 5, 5, device=device, dtype=dtype).expand(batch_size, -1, -1, -1)
        inp = torch.rand(3, 5, 5, device=device, dtype=dtype).expand(batch_size, -1, -1, -1)

        actual = guided_blur(guide, inp, 3, 0.1)
        assert actual.is_contiguous()

    @pytest.mark.parametrize("separable", [False, True])
    def test_gradcheck(self, separable, device) -> None:
        guide = torch.rand(1, 2, 5, 4, device=device, dtype=torch.float64)
        img = torch.rand(1, 2, 5, 4, device=device, dtype=torch.float64)
        operation = partial(guided_blur, separable=separable)
        self.gradcheck(operation, (guide, img, 3, 0.1), nondet_tol=1e-4)

        eps = 0.1 + torch.rand(1, device=device, dtype=torch.float64)
        self.gradcheck(operation, (guide, img, 3, eps), nondet_tol=1e-4)

    @pytest.mark.parametrize("shape", [(1, 1, 8, 16), (2, 3, 12, 8)])
    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    @pytest.mark.parametrize("subsample", [1, 2])
    @pytest.mark.parametrize("separable", [False, True])
    def test_module(self, shape, kernel_size, subsample, device, dtype, separable) -> None:
        eps = 0.1
        guide = torch.rand(shape, device=device, dtype=dtype)
        img = torch.rand(shape, device=device, dtype=dtype)

        op = guided_blur
        op_module = GuidedBlur(
            kernel_size,
            eps,
            subsample=subsample,
            separable=separable,
        )
        self.assert_close(
            op_module(guide, img),
            op(guide, img, kernel_size, eps, subsample=subsample, separable=separable),
        )

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="regression test for the half-precision solve path")
    @pytest.mark.parametrize("tensor_eps", [False, True], ids=["float_eps", "tensor_eps"])
    def test_multichannel_guidance_in_half_precision(self, tensor_eps, device, dtype) -> None:
        """Multi-channel guidance must run in float16/bfloat16 rather than dying in the solver.

        ``_guided_blur_multichannel_guidance`` solves a C x C system per pixel, and
        ``torch.linalg.solve`` has no half-precision LU kernel: before the fix this raised
        ``NotImplementedError: "lu_cpu" not implemented for 'Half'`` on CPU, and on MPS it aborted
        the process outright with ``Only MPSDataTypeFloat32 is supported``. Single-channel guidance
        never reached the solver, so only ``guide_dim > 1`` was affected.

        The ``tensor_eps`` case is the second half of the same bug: ``torch.tensor(0.1)`` is float32
        even next to a half guidance and takes part in dtype promotion, so the matrix handed to
        ``solve`` is wider than the right-hand side.
        """

        # ``constant`` keeps this test on the solver: the default ``reflect`` border needs a
        # half-precision ``reflection_pad2d``, which CPU PyTorch 2.5.1 does not have for float16.
        border_type = "constant"
        eps = torch.tensor(0.1, device=device) if tensor_eps else 0.1

        guide = torch.rand(1, 3, 12, 16, device=device, dtype=dtype)
        inp = torch.rand(1, 2, 12, 16, device=device, dtype=dtype)

        actual = guided_blur(guide, inp, 5, eps, border_type=border_type)

        assert actual.dtype == dtype
        assert torch.isfinite(actual).all()

        # The solve runs in float32, so the result must track the exact answer to within the
        # accumulated error of the surrounding half-precision arithmetic, not the solver's.
        expected = guided_blur(guide.float(), inp.float(), 5, eps, border_type=border_type)
        tolerance = 8 * torch.finfo(dtype).eps
        self.assert_close(actual.float(), expected, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize("kernel_size", [5, (5, 7)])
    @pytest.mark.parametrize("subsample", [1, 2])
    @pytest.mark.parametrize("separable", [False, True])
    def test_dynamo(self, kernel_size, subsample, separable, device, dtype, torch_optimizer) -> None:
        guide = torch.ones(2, 3, 8, 8, device=device, dtype=dtype)
        data = torch.ones(2, 3, 8, 8, device=device, dtype=dtype)
        op = GuidedBlur(kernel_size, 0.1, subsample=subsample, separable=separable)
        op_optimized = torch_optimizer(op)

        self.assert_close(op(guide, data), op_optimized(guide, data))

        op = GuidedBlur(
            kernel_size,
            torch.tensor(0.1, device=device, dtype=dtype),
            subsample=subsample,
            separable=separable,
        )
        op_optimized = torch_optimizer(op)

        self.assert_close(op(guide, data), op_optimized(guide, data))

    def test_opencv_grayscale(self, device, dtype):
        guide = [[100, 130, 58, 36], [215, 142, 173, 166], [114, 150, 190, 60], [23, 83, 84, 216]]
        guide = torch.tensor(guide, device=device, dtype=dtype).view(1, 1, 4, 4) / 255

        img = [[95, 130, 108, 228], [98, 142, 187, 166], [114, 166, 190, 141], [150, 83, 174, 216]]
        img = torch.tensor(img, device=device, dtype=dtype).view(1, 1, 4, 4) / 255

        kernel_size = 3
        eps = 0.01

        # Expected output generated with OpenCV:
        # import cv2
        # expected = cv2.ximgproc.guidedFilter(
        #   guide.squeeze().numpy(),
        #   img.squeeze().numpy(),
        #   (kernel_size - 1) // 2,
        #   eps,
        # )
        expected = [
            [0.4487294, 0.5163902, 0.5981981, 0.70094436],
            [0.4850059, 0.53724647, 0.62616897, 0.6686147],
            [0.5010369, 0.5631456, 0.6808387, 0.5960593],
            [0.5304646, 0.53203756, 0.57674146, 0.80308396],
        ]
        expected = torch.tensor(expected, device=device, dtype=dtype).view(1, 1, 4, 4)

        # OpenCV uses hard-coded BORDER_REFLECT mode, which also reflects the outermost pixels
        # https://github.com/opencv/opencv_contrib/blob/853144ef93c4ffa55661619b861539090943c5b6/modules/ximgproc/src/guided_filter.cpp#L162
        # PyTorch's `reflect` border type corresponds to OpenCV's BORDER_REFLECT_101
        # To match the border's behavior, we use kernel_size = 3 and border_type="replicate" for testing
        out = guided_blur(guide, img, kernel_size, eps, border_type="replicate")
        self.assert_close(out, expected)

    def test_opencv_rgb(self, device, dtype):
        guide = [
            [[170, 89, 182, 255], [199, 209, 216, 205], [196, 213, 218, 191], [207, 126, 224, 249]],
            [[61, 104, 274, 225], [65, 112, 14, 148], [78, 247, 176, 120], [124, 69, 155, 211]],
            [[73, 111, 94, 175], [77, 117, 123, 130], [83, 139, 163, 120], [132, 84, 137, 155]],
        ]
        guide = torch.tensor(guide, device=device, dtype=dtype).view(1, 3, 4, 4) / 255

        img = [
            [[170, 189, 182, 255], [169, 239, 206, 215], [196, 213, 28, 191], [207, 16, 234, 240]],
            [[61, 144, 74, 225], [20, 112, 176, 148], [34, 147, 116, 120], [124, 61, 155, 211]],
            [[73, 111, 90, 175], [177, 117, 163, 130], [89, 139, 163, 120], [132, 84, 137, 135]],
        ]
        img = torch.tensor(img, device=device, dtype=dtype).view(1, 3, 4, 4) / 255

        kernel_size = 3
        eps = 0.01

        # Expected output generated with OpenCV:
        # import cv2
        # expected = cv2.ximgproc.guidedFilter(
        #   guide.squeeze().permute(1, 2, 0).numpy(),
        #   img.squeeze().permute(1, 2, 0).numpy(),
        #   (kernel_size - 1) // 2,
        #   eps,
        # ).transpose(2, 0, 1)
        expected = [
            [
                [0.7039907, 0.7277061, 0.7474556, 0.904094],
                [0.7095674, 0.76176095, 0.77444744, 0.7774203],
                [0.67807436, 0.7721572, 0.70001286, 0.7042719],
                [0.73099065, 0.28477466, 0.7464762, 0.8454268],
            ],
            [
                [0.25627214, 0.4922768, 0.3593133, 0.76788116],
                [0.21797341, 0.42890117, 0.56577384, 0.58102953],
                [0.25184435, 0.5643642, 0.59704626, 0.5153022],
                [0.42154774, 0.24721909, 0.56817913, 0.7258603],
            ],
            [
                [0.431774, 0.40672457, 0.39094293, 0.63833976],
                [0.47457936, 0.51558167, 0.58189815, 0.5340911],
                [0.45442006, 0.5345709, 0.5615816, 0.5071402],
                [0.49547666, 0.37159446, 0.5301453, 0.55153173],
            ],
        ]
        expected = torch.tensor(expected, device=device, dtype=dtype).view(1, 3, 4, 4)

        out = guided_blur(guide, img, kernel_size, eps, border_type="replicate")
        if dtype == torch.bfloat16:
            # Multi-channel guidance chains three box blurs, a 3x3 solve and an einsum, so the error
            # is a few eps rather than one. Measured against this op's own float64 result the error
            # is 2.95 eps for bfloat16, 1.39 for float16 and 3.27 for float32 -- i.e. bfloat16 is not
            # an outlier, the harness's 1-eps budget is simply too tight here. bfloat16 also cannot
            # represent the inputs to better than 3.6e-3, over half that budget, before any
            # arithmetic runs. float16 and float32 still use the harness tolerances.
            self.assert_close(out, expected, rtol=4 * torch.finfo(dtype).eps, atol=4 * torch.finfo(dtype).eps)
        else:
            self.assert_close(out, expected)

    @staticmethod
    def _skip_without_padding(device, dtype, border_type):
        supported = {"reflect": supports_reflect_padding, "replicate": supports_replicate_padding}
        if border_type in supported and not supported[border_type](device, dtype):
            pytest.skip(f"this torch build has no {border_type} padding kernel for {dtype} on {device.type}")

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("subsample", [2, 3])
    @pytest.mark.parametrize("shape", [(7, 10), (9, 11), (8, 13), (13, 8)])
    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    def test_subsample_size_not_divisible(self, guide_dim, subsample, shape, kernel_size, device, dtype):
        """Any ``H`` and ``W`` work with ``subsample`` and the output has the input's size.

        Before the fix the upsampled coefficient maps came out ``floor(H / s) * s`` pixels tall and wide, and the final
        blend died with a raw broadcast error (1-channel guidance) or an ``einsum`` error (multi-channel guidance).
        The values are checked against the fast guided filter of the paper, resized to the full size.
        """
        self._skip_without_padding(device, dtype, "reflect")
        H, W = shape
        guide = torch.rand(2, guide_dim, H, W, device=device, dtype=dtype)
        inp = torch.rand(2, 2, H, W, device=device, dtype=dtype)

        eps = _value_eps(dtype)
        actual = guided_blur(guide, inp, kernel_size, eps, subsample=subsample)

        assert actual.shape == inp.shape
        assert actual.dtype == dtype
        expected = _fast_guided_filter_reference(guide, inp, kernel_size, eps, subsample).to(device=device, dtype=dtype)
        tolerance = _HALF_TOLERANCE.get(dtype)
        self.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        # the module forwards the same argument
        self.assert_close(GuidedBlur(kernel_size, eps, subsample=subsample)(guide, inp), actual)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("subsample", [2, 3])
    @pytest.mark.parametrize("shape", [(1, 10), (10, 1), (1, 1), (2, 9), (9, 2)])
    def test_subsample_larger_than_an_axis(self, guide_dim, subsample, shape, device, dtype):
        """Subsample an axis shorter than ``subsample`` to one pixel.

        ``replicate`` padding, because ``reflect`` cannot pad a one-pixel axis with any window larger than one pixel,
        with or without ``subsample``.
        """
        self._skip_without_padding(device, dtype, "replicate")
        H, W = shape
        guide = torch.rand(1, guide_dim, H, W, device=device, dtype=dtype)
        inp = torch.rand(1, 2, H, W, device=device, dtype=dtype)

        eps = _value_eps(dtype)
        actual = guided_blur(guide, inp, 5, eps, border_type="replicate", subsample=subsample)

        assert actual.shape == inp.shape
        assert torch.isfinite(actual).all()
        expected = _fast_guided_filter_reference(guide, inp, 5, eps, subsample, "replicate").to(
            device=device, dtype=dtype
        )
        tolerance = _HALF_TOLERANCE.get(dtype)
        self.assert_close(actual, expected, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("shape,subsample", [((8, 12), 2), ((12, 8), 2), ((9, 12), 3), ((16, 8), 4), ((6, 6), 6)])
    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    def test_subsample_divisible_size_is_unchanged(self, guide_dim, shape, subsample, kernel_size, device, dtype):
        """Sizes that worked before the resize fix give the same bits.

        The subsampled grid is every ``subsample``-th pixel, which is what ``scale_factor=1 / s`` nearest selected, and
        the upsample by ``size=`` agrees with the one by ``scale_factor=s``.
        """
        self._skip_without_padding(device, dtype, "reflect")
        H, W = shape
        guide = torch.rand(2, guide_dim, H, W, device=device, dtype=dtype)
        inp = torch.rand(2, 3, H, W, device=device, dtype=dtype)

        guide_sub, inp_sub, _ = _preprocess_fast_guided_blur(guide, inp, kernel_size, subsample)
        assert torch.equal(guide_sub, F.interpolate(guide, scale_factor=1 / subsample, mode="nearest"))
        assert torch.equal(guide_sub, guide[..., ::subsample, ::subsample])
        assert torch.equal(inp_sub, inp[..., ::subsample, ::subsample])

        actual = guided_blur(guide, inp, kernel_size, 0.01, subsample=subsample)
        with patch("kornia.filters.guided.interpolate", side_effect=_scale_factor_interpolate) as scale_factor_call:
            expected = guided_blur(guide, inp, kernel_size, 0.01, subsample=subsample)

        assert scale_factor_call.call_count == 2  # the two coefficient maps up
        assert torch.equal(actual, expected)

    @pytest.mark.parametrize("size,subsample", [(13, 2), (61, 2), (83, 4), (17, 3), (5, 3), (2, 3)])
    def test_subsampled_grid_stays_aligned_with_the_upsample(self, size, subsample):
        """On a size that is not a multiple of ``s`` the grid keeps the offset it has on a multiple.

        The upsample puts subsampled pixel ``i`` at ``(i + 1/2) * size / rows - 1/2``; on a multiple of ``s`` the kept
        pixel ``s * i`` is ``(s - 1) / 2`` before that. ``floor(i * size / rows)`` drifts from that offset by up to a
        pixel along the axis, which doubled the error against ``subsample=1`` at ``s = 2``; the kept pixel is within
        half a pixel of it, and is ``s * i`` on a multiple.
        """
        pixels = _subsample_indices(size, subsample, torch.device("cpu")).tolist()
        assert pixels == _subsampled_pixels(size, subsample)
        rows = max(size // subsample, 1)
        for i, pixel in enumerate(pixels):
            target = Fraction(2 * i + 1, 2) * size / rows - Fraction(subsample, 2)
            assert abs(pixel - target) <= Fraction(1, 2) or pixel in (0, size - 1)
        multiple = rows * subsample
        on_a_multiple = _subsample_indices(multiple, subsample, torch.device("cpu")).tolist()
        assert on_a_multiple == list(range(0, multiple, subsample))

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("kernel_size,subsample", [(3, 2), (7, 2), (15, 2), (5, 4), ((7, 9), 2), (9, 2)])
    def test_subsample_does_not_shift_the_image(self, guide_dim, kernel_size, subsample, device, dtype):
        """A flat guidance makes the filter a symmetric smoothing, which keeps the centre of a square where it is.

        All but the last ``kernel_size`` give an even ``(k - 1) // s + 1``. An even window is off centre, and the filter
        averages twice, so the centre moved by ``s`` pixels: (29.5, 29.5) instead of (31.5, 31.5) for ``(7, 2)``.
        """
        inp = torch.zeros(1, 1, 64, 64, device=device, dtype=dtype)
        inp[..., 28:36, 28:36] = 1.0
        guide = torch.full((1, guide_dim, 64, 64), 0.5, device=device, dtype=dtype)

        out = guided_blur(guide, inp, kernel_size, 0.01, subsample=subsample)[0, 0].cpu().double()

        pixels = torch.arange(64, dtype=torch.float64)
        centre = torch.stack([(out.sum(1) * pixels).sum(), (out.sum(0) * pixels).sum()]) / out.sum()
        self.assert_close(centre, torch.full_like(centre, 31.5), rtol=0.0, atol=1e-2)

    def test_subsample_is_closer_to_the_full_filter_on_a_size_not_divisible(self):
        """A smooth image of 61 x 83 at ``s = 2`` is about as close to ``subsample=1`` as one of 60 x 84.

        Mean absolute difference 0.0079 against 0.0077; a grid that drifts along the axis (``floor(i * H / rows)``)
        gives 0.0151.
        """
        errors = {}
        for H, W in [(60, 84), (61, 83)]:
            yy, xx = torch.meshgrid(
                torch.linspace(0, 3, H, dtype=torch.float64),
                torch.linspace(0, 4, W, dtype=torch.float64),
                indexing="ij",
            )
            image = (torch.sin(yy * 2) * torch.cos(xx * 1.5) * 0.5 + 0.5)[None, None]
            full = guided_blur(image, image, 9, 0.01)
            errors[H, W] = (guided_blur(image, image, 9, 0.01, subsample=2) - full).abs().mean().item()
        assert errors[61, 83] < 1.25 * errors[60, 84]

    @pytest.mark.parametrize("guide_dim", [1, 3])
    def test_subsample_divisible_size_keeps_the_values_from_before_size_resize(self, guide_dim, device, dtype):
        self._skip_without_padding(device, dtype, "replicate")
        guide = torch.tensor(
            [[11, 0, 7, 1, 13, 14], [7, 14, 14, 12, 2, 0], [10, 4, 11, 8, 3, 1], [14, 6, 3, 2, 6, 4]],
            device=device,
            dtype=dtype,
        ).view(1, 1, 4, 6)
        inp = torch.tensor(
            [[15, 12, 8, 7, 14, 10], [0, 7, 6, 2, 5, 14], [10, 5, 12, 1, 6, 15], [13, 1, 8, 13, 4, 9]],
            device=device,
            dtype=dtype,
        ).view(1, 1, 4, 6)
        if guide_dim == 3:
            guide = torch.cat([guide, guide.flip(-1), guide.flip(-2)], dim=1)
        expected = {
            # Generated with ``guided_blur(guide / 16, inp / 16, 5, 0.01, border_type="replicate", subsample=2)`` in
            # float64 on kornia b6b19910d (guide: 11, 0, 7, ... as above). A kernel of 5 has an odd subsampled window.
            1: [
                [0.7758476, 0.2877479, 0.5892747, 0.316049, 0.8422758, 0.8837733],
                [0.599239, 0.8977061, 0.8930931, 0.8008048, 0.3536396, 0.2605259],
                [0.7207458, 0.4707382, 0.7555411, 0.6231379, 0.3991172, 0.3062259],
                [0.8764394, 0.55362, 0.4216769, 0.3684681, 0.5294038, 0.4379791],
            ],
            3: [
                [0.9024687, 0.5764335, 0.5438478, 0.3773599, 0.7921621, 0.7729675],
                [0.5856584, 0.7000946, 0.8745371, 0.7771727, 0.3522106, 0.2515365],
                [0.6252393, 0.6043236, 0.7955676, 0.6903664, 0.401647, 0.2644625],
                [0.7704857, 0.5591308, 0.4940321, 0.3921926, 0.6092058, 0.4989899],
            ],
        }[guide_dim]
        expected = torch.tensor(expected, device=device, dtype=dtype).view(1, 1, 4, 6)

        actual = guided_blur(guide / 16, inp / 16, 5, 0.01, border_type="replicate", subsample=2)

        # measured against float64 on this fixture: 5e-4 for float16, 1.1e-2 for bfloat16
        tolerance = {torch.float16: 0.01, torch.bfloat16: 0.05}.get(dtype)
        self.assert_close(actual, expected, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize(
        "subsample,error",
        [
            (0, BaseError),
            (-1, BaseError),
            (True, BaseError),
            (False, BaseError),
            (1.0, TypeCheckError),
            (1.5, TypeCheckError),
            (2.0, TypeCheckError),
            (np.float64(2.0), TypeCheckError),
            (np.True_, TypeCheckError),
            ("2", TypeCheckError),
            (None, TypeCheckError),
        ],
    )
    def test_exception_subsample_not_a_positive_int(self, subsample, error):
        """``subsample`` is a positive ``int``: a value outside the range raises ``BaseError``, a non-integer
        ``TypeCheckError``, and the message shows the value.

        Before the check, with 1-channel guidance ``0``, ``-1``, ``False``, ``True``, ``1.0`` and ``0.5`` ran as no
        subsampling, and on images of 8 x 8 and up a float above 1 ran as that factor where the round trip lands on
        ``H`` and ``W`` (``2.0`` on 8 x 12, ``1.5`` on 12 x 12) and failed at the final blend with a broadcast
        ``RuntimeError`` otherwise. With multi-channel guidance ``0``, ``-1`` and ``False`` failed in ``view`` with a
        ``RuntimeError``, ``True`` ran as 1, and on images of 8 x 8 and up every float failed in ``view`` with a
        ``TypeError``. On a tiny image a float failed earlier, in ``interpolate`` (``1.5`` on 1 x 10) or in the reflect
        ``pad`` (``2.0`` on 2 x 12). ``"2"`` and ``None`` failed in the comparison ``subsample > 1`` with a
        ``TypeError``, with either guidance.
        """
        guide = torch.rand(1, 1, 8, 12)
        inp = torch.rand(1, 2, 8, 12)
        message = rf"`subsample` must be a positive integer\. Got: {re.escape(repr(subsample))}"

        # ``TypeCheckError`` is a ``BaseError``: the exact type tells the type check from the range check
        with pytest.raises(error, match=message) as excinfo:
            guided_blur(guide, inp, 5, 0.1, subsample=subsample)
        assert type(excinfo.value) is error
        # the module rejects it when it is built, not on the first call
        with pytest.raises(error, match=message) as excinfo:
            GuidedBlur(5, 0.1, subsample=subsample)
        assert type(excinfo.value) is error

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("shape", [(8, 12), (7, 10)])
    def test_subsample_one_is_no_subsampling(self, guide_dim, shape, device, dtype):
        self._skip_without_padding(device, dtype, "reflect")
        guide = torch.rand(1, guide_dim, *shape, device=device, dtype=dtype)
        inp = torch.rand(1, 2, *shape, device=device, dtype=dtype)

        actual = guided_blur(guide, inp, 5, 0.01, subsample=1)

        assert torch.equal(actual, guided_blur(guide, inp, 5, 0.01))
        assert torch.equal(GuidedBlur(5, 0.01, subsample=1)(guide, inp), actual)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize(
        "subsample,kernel_size",
        [(np.int64(2), 5), (np.int32(3), 5), (np.uint8(2), 5), (np.uint8(2), 301)],
        ids=["int64", "int32", "uint8", "uint8-wide-window"],
    )
    def test_subsample_accepts_an_integer_that_is_not_a_python_int(
        self, guide_dim, subsample, kernel_size, device, dtype
    ):
        """``numpy`` integers are accepted and give the result of the equal Python ``int``.

        ``guided_blur`` continues with ``int(subsample)``: ``(301 - 1) // numpy.uint8(2)`` is 300, which does not fit
        the ``uint8`` the window arithmetic would otherwise stay in (``OverflowError``). The size, 12, is a multiple of
        every ``subsample`` here, so these cases pin the integer types, not the handling of other sizes; it is small
        because a 151-tap window over a larger image is seconds of float64 convolution on the CPU.
        """
        guide = torch.rand(1, guide_dim, 12, 12, device=device, dtype=dtype)
        inp = torch.rand(1, 2, 12, 12, device=device, dtype=dtype)

        actual = guided_blur(guide, inp, kernel_size, 0.01, border_type="constant", subsample=subsample)

        assert torch.equal(
            actual, guided_blur(guide, inp, kernel_size, 0.01, border_type="constant", subsample=int(subsample))
        )

    @pytest.mark.parametrize("guide_dim", [1, 3])
    def test_gradcheck_subsample_size_not_divisible(self, guide_dim, device) -> None:
        guide = torch.rand(1, guide_dim, 7, 9, device=device, dtype=torch.float64)
        img = torch.rand(1, 2, 7, 9, device=device, dtype=torch.float64)
        self.gradcheck(partial(guided_blur, subsample=2), (guide, img, 5, 0.1), nondet_tol=1e-4)

    @pytest.mark.parametrize("guide_dim", [1, 3])
    @pytest.mark.parametrize("shape", [(9, 11), (7, 10)])
    def test_dynamo_subsample_size_not_divisible(self, guide_dim, shape, device, dtype, torch_optimizer) -> None:
        self._skip_without_padding(device, dtype, "reflect")
        guide = torch.rand(2, guide_dim, *shape, device=device, dtype=dtype)
        data = torch.rand(2, 3, *shape, device=device, dtype=dtype)
        op = GuidedBlur(5, 0.1, subsample=2)
        op_optimized = torch_optimizer(op)

        self.assert_close(op(guide, data), op_optimized(guide, data))


class TestConventionsGuidedBlur(BaseTester):
    """Pins for the argument order, the window and the ``eps`` units of :func:`guided_blur`."""

    @staticmethod
    def _skip_without_reflect_padding(device, dtype):
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"this torch build has no reflect padding kernel for {dtype} on {device.type}")

    @pytest.mark.parametrize("guidance_channels", [1, 3])
    def test_convention_guided_blur_eps_is_in_squared_guidance_units(self, guidance_channels, device, dtype):
        # eps regularises the local variance of the guidance, so it is in squared guidance units: scaling guidance and
        # input by s needs eps * s**2 for the same (scaled) result. OpenCV's ximgproc.guidedFilter eps is the same
        # quantity. A power of two keeps the rescaling exact in every dtype.
        self._skip_without_reflect_padding(device, dtype)
        torch.manual_seed(0)
        guidance = torch.rand(2, guidance_channels, 9, 13).to(device=device, dtype=dtype)
        image = torch.rand(2, 2, 9, 13).to(device=device, dtype=dtype)
        reference = guided_blur(guidance, image, 5, 0.01)
        self.assert_close(guided_blur(16 * guidance, 16 * image, 5, 0.01 * 16**2), 16 * reference)
        # control: eps scaled like the intensities, not like their square, is a different filter
        assert (guided_blur(16 * guidance, 16 * image, 5, 0.01 * 16) - 16 * reference).abs().max() > 0.1

    def test_convention_guided_blur_guidance_first_and_kernel_size_is_the_full_window(self, device, dtype):
        # guided_blur(guidance, input, kernel_size, eps) takes the guidance first, unlike joint_bilateral_blur(input,
        # guidance, ...), and kernel_size = (kH, kW) is the whole box window, 2r + 1 for the radius r of He et al. and
        # of OpenCV's ximgproc.guidedFilter. With a flat guidance the local linear model has slope 0 and the filter is
        # the mean of the local means: box_blur of box_blur of the input, which keeps its own channel count.
        self._skip_without_reflect_padding(device, dtype)
        torch.manual_seed(0)
        image = torch.rand(2, 2, 9, 13).to(device=device, dtype=dtype)
        flat = torch.full((2, 1, 9, 13), 0.5, device=device, dtype=dtype)
        out = guided_blur(flat, image, (3, 5), 0.01)
        assert out.shape == image.shape
        self.assert_close(out, box_blur(box_blur(image, (3, 5)), (3, 5)))
        self.assert_close(GuidedBlur((3, 5), 0.01)(flat, image), out)
        # controls: the window read as (kW, kH), or kernel_size read as radii (7 x 11 windows), is another filter
        assert (out - box_blur(box_blur(image, (5, 3)), (5, 3))).abs().max() > 0.05
        assert (out - box_blur(box_blur(image, (7, 11)), (7, 11))).abs().max() > 0.05

    @pytest.mark.applies_to(
        when=lambda p: not (p["expected"] == torch.float64 and p["device_name"] == "mps"), reason="MPS has no float64"
    )
    @pytest.mark.parametrize(
        ("input_dtype", "guidance_dtype", "expected"),
        [
            (torch.float16, torch.uint8, torch.float32),
            (torch.uint8, torch.float16, torch.float32),
            (torch.float64, torch.uint8, torch.float64),
            (torch.uint8, torch.uint8, torch.float32),
        ],
    )
    def test_convention_guided_blur_mixed_dtypes_promote_5155(self, input_dtype, guidance_dtype, expected, device):
        """An integer guidance or input counts as float32, and the result has the promoted dtype of the two."""
        generator = torch.Generator().manual_seed(0)
        guidance = torch.randint(256, (2, 1, 9, 13), generator=generator).to(guidance_dtype)
        image = torch.randint(256, (2, 2, 9, 13), generator=generator).to(input_dtype)
        # torch 2.5.1 has no CPU float16 reflection-padding kernel.
        out = guided_blur(guidance.to(device), image.to(device), 5, 100.0, border_type="constant")
        assert out.dtype == expected
        reference = guided_blur(
            guidance.double(), image.double(), 5, 100.0, border_type="constant"
        )  # CPU: MPS has no float64
        self.assert_close(out.cpu().double(), reference, rtol=1e-2, atol=1e-1)

    @pytest.mark.applies_to(
        when=lambda p: not (p["expected"] == torch.float64 and p["device_name"] == "mps"), reason="MPS has no float64"
    )
    @pytest.mark.parametrize(
        ("guidance_dtype", "input_dtype", "expected"),
        [
            (torch.float32, torch.float64, torch.float64),
            (torch.float16, torch.float64, torch.float64),
            (torch.bfloat16, torch.float64, torch.float64),
            (torch.uint8, torch.float64, torch.float64),
            (torch.float64, torch.float32, torch.float64),
            (torch.float16, torch.float32, torch.float32),
            (torch.bfloat16, torch.float32, torch.float32),
            (torch.uint8, torch.float32, torch.float32),
        ],
    )
    def test_convention_guided_blur_multichannel_guidance_promotes_6046(
        self, guidance_dtype, input_dtype, expected, device
    ):
        """A guidance narrower than the input keeps the pair's promoted dtype, on the multichannel path (#6046).

        Feeding a float16, float32 or uint8 guidance next to a float64 input used to raise in
        ``_guided_blur_multichannel_guidance``: the coefficients ``a`` were solved in ``cov_Ip``'s float64
        and cast back to it while ``mean_I`` stayed in the guidance dtype, so ``mean_I @ a`` failed with
        ``RuntimeError: expected scalar type Float but found Double``. Grayscale guidance never
        reached the mismatch, and a float64 guidance with a float32 input already worked.
        """
        generator = torch.Generator().manual_seed(0)
        guidance = torch.randint(256, (2, 3, 9, 13), generator=generator).to(device=device, dtype=guidance_dtype)
        image = torch.randint(256, (2, 2, 9, 13), generator=generator).to(device=device, dtype=input_dtype)
        # ``constant`` keeps this test off the half-precision reflection-padding kernels, as above.
        out = guided_blur(guidance, image, 5, 100.0, border_type="constant")
        assert out.dtype == expected
        assert torch.isfinite(out).all()
        reference = guided_blur(
            guidance.cpu().double(), image.cpu().double(), 5, 100.0, border_type="constant"
        )  # CPU: MPS has no float64
        tolerance = _HALF_TOLERANCE.get(expected, 1e-2)
        self.assert_close(out.cpu().double(), reference, rtol=tolerance, atol=tolerance)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_convention_guided_blur_multichannel_guidance_promotion_fixes_6046(self, device):
        """Promoting the guidance is the whole fix: pre-promoting it in the caller gives the same numbers (#6046)."""
        generator = torch.Generator().manual_seed(0)
        guidance = torch.randint(256, (2, 3, 9, 13), generator=generator).float()
        image = torch.randint(256, (2, 2, 9, 13), generator=generator).double().to(device)
        out = guided_blur(guidance.to(device), image, 5, 100.0, border_type="constant")
        assert torch.equal(out, guided_blur(guidance.double().to(device), image, 5, 100.0, border_type="constant"))

    def test_convention_guided_blur_multichannel_guidance_keeps_aliased_input_6046(self, device, dtype):
        """``input is guidance`` still takes the multichannel path: the promotion is a no-op there (#6046)."""
        self._skip_without_reflect_padding(device, dtype)
        torch.manual_seed(0)
        image = torch.rand(2, 3, 9, 13).to(device=device, dtype=dtype)
        self.assert_close(guided_blur(image, image, 5, 0.01), guided_blur(image.clone(), image, 5, 0.01))

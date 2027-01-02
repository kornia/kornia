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

import importlib

import pytest
import torch

import kornia
from kornia.core._compat import torch_version_lt
from kornia.core.exceptions import ShapeError

from testing.base import BaseTester, requires_torchscript


class TestImageHistogram2d(BaseTester):
    fcn = kornia.enhance.image_histogram2d

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    def test_shape(self, device, dtype, kernel):
        sample = torch.ones(16, 16, device=device, dtype=dtype)
        hist, pdf = TestImageHistogram2d.fcn(sample, 0.0, 1.0, 32, kernel=kernel)
        assert hist.shape == (32,)
        assert pdf.shape == (32,)

    @pytest.mark.parametrize("return_pdf", [False, True])
    def test_rank2_single_bin_preserves_bin_axis(self, device, dtype, return_pdf):
        sample = torch.tensor([[0.25, 0.75]], device=device, dtype=dtype)
        hist, pdf = TestImageHistogram2d.fcn(sample, 0.0, 1.0, 1, return_pdf=return_pdf)

        assert hist.shape == (1,)
        assert pdf.shape == (1,)

        hist_explicit, pdf_explicit = TestImageHistogram2d.fcn(
            sample, 0.0, 1.0, centers=torch.tensor([0.5], device=device, dtype=dtype), return_pdf=return_pdf
        )
        assert hist_explicit.shape == (1,)
        assert pdf_explicit.shape == (1,)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    def test_shape_channels(self, device, dtype, kernel):
        sample = torch.ones(3, 16, 16, device=device, dtype=dtype)
        hist, pdf = TestImageHistogram2d.fcn(sample, 0.0, 1.0, 32, kernel=kernel)
        assert hist.shape == (3, 32)
        assert pdf.shape == (3, 32)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    def test_shape_batch(self, device, dtype, kernel):
        sample = torch.ones(4, 3, 16, 16, device=device, dtype=dtype)
        hist, pdf = TestImageHistogram2d.fcn(sample, 0.0, 1.0, 32, kernel=kernel)
        assert hist.shape == (4, 3, 32)
        assert pdf.shape == (4, 3, 32)

    @pytest.mark.parametrize("shape", [(), (4,), (1, 1, 1, 2, 3)])
    def test_rejects_unsupported_rank(self, device, dtype, shape):
        # Rank 0 and 1 used to return spurious (1, 1, n_bins) batch and channel axes; rank 5 failed inside permute.
        image = torch.zeros(shape, device=device, dtype=dtype)
        with pytest.raises(ShapeError, match=r"Input image must have shape \(H, W\), \(C, H, W\) or \(B, C, H, W\)"):
            TestImageHistogram2d.fcn(image, n_bins=2)

    def test_rejects_none_image(self):
        with pytest.raises(TypeError, match=r"Input image type is not a torch.Tensor"):
            TestImageHistogram2d.fcn(None)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    def test_gradcheck(self, device, kernel):
        sample = torch.ones(8, 8, device=device, dtype=torch.float64)
        centers = torch.linspace(0, 255, 8, device=device, dtype=torch.float64)
        self.gradcheck(TestImageHistogram2d.fcn, (sample, 0.0, 255.0, 8, None, centers, True, kernel))

    @requires_torchscript
    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    def test_jit(self, device, dtype, kernel):
        sample = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        sample_x, _ = torch.meshgrid(sample, sample, indexing="ij")
        samples = (sample_x, 0.0, 255.0, 10, None, None, False, kernel)

        op = TestImageHistogram2d.fcn
        op_script = torch.jit.script(op)

        out, out_script = op(*samples), op_script(*samples)
        self.assert_close(out[0], out_script[0])
        self.assert_close(out[1], out_script[1])

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    @pytest.mark.parametrize("size", [(1, 1), (3, 1, 1), (4, 3, 1, 1)])
    def test_uniform_hist(self, device, dtype, kernel, size):
        sample = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        sample_x, _ = torch.meshgrid(sample, sample, indexing="ij")
        sample_x = sample_x.repeat(*size)
        # The samples sit on the centers, so the kernel's support must stay inside the smallest gap between them: the
        # uniform kernel's support is closed (u <= 1), and half precision rounds these centers up to 0.4 % off even.
        # 255 / 10 is the bandwidth these calls had before the default followed the centers' spacing (255 / 9).
        bandwidth = 2 * 0.4**2 if kernel == "gaussian" else 25.5
        hist, _ = TestImageHistogram2d.fcn(sample_x, 0.0, 255.0, 10, bandwidth=bandwidth, centers=sample, kernel=kernel)
        ans = 10 * torch.ones_like(hist)
        self.assert_close(ans, hist)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    @pytest.mark.parametrize("size", [(1, 1), (3, 1, 1), (4, 3, 1, 1)])
    def test_uniform_dist(self, device, dtype, kernel, size):
        sample = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        sample_x, _ = torch.meshgrid(sample, sample, indexing="ij")
        sample_x = sample_x.repeat(*size)
        # See test_uniform_hist: keep the pre-#6662 bandwidth so each sample lands in one bin.
        bandwidth = 2 * 0.4**2 if kernel == "gaussian" else 25.5
        hist, pdf = TestImageHistogram2d.fcn(
            sample_x, 0.0, 255.0, 10, bandwidth=bandwidth, centers=sample, kernel=kernel, return_pdf=True
        )
        ans = 0.1 * torch.ones_like(hist)
        self.assert_close(ans, pdf)

    def test_large_n_bins_float16_centers_not_collapsed(self, device):
        """image_histogram2d built its bin-center arange at image.dtype -- float16 can only
        exactly represent integers up to 2048 (torch.arange(4096, dtype=torch.float16) has only
        3073 distinct values, not 4096), so with enough bins, DIFFERENT bin indices silently
        collapsed onto the SAME center value, giving those bins numerically IDENTICAL kernel-
        density output regardless of the real underlying data spread.

        Compares the function's own auto-constructed centers against EXPLICITLY-supplied
        float32 centers on the *same* float16 image tensor (the `centers=` argument bypasses
        internal construction entirely) -- this isolates the bug mechanism cleanly, with no
        confound from float16 also quantizing the image's own pixel VALUES (a separate, benign,
        expected precision limit unrelated to how centers are built). float32 is an exact
        reference here: n_bins=4096 is far below float32's 2**24 integer limit (MPS has no
        float64). The tolerance is far below the error the collapse causes."""
        torch.manual_seed(0)
        n_bins = 4096
        image = torch.rand(1, 64, 64, device=device, dtype=torch.float16)

        hist_auto, _ = TestImageHistogram2d.fcn(image, 0.0, 1.0, n_bins, kernel="gaussian")

        explicit_centers = 0.0 + (1.0 / n_bins) * (torch.arange(n_bins, device=device, dtype=torch.float32) + 0.5)
        hist_explicit, _ = TestImageHistogram2d.fcn(
            image, 0.0, 1.0, n_bins, centers=explicit_centers, kernel="gaussian"
        )

        self.assert_close(hist_auto.float(), hist_explicit.float(), atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("return_pdf", [False, True])
    def test_auto_centers_use_float32_for_low_precision_counts(self, device, dtype, return_pdf):
        """Half-precision counts can exceed the dtype's finite range, so keep those counts in float32."""
        if device.type == "mps" and dtype == torch.bfloat16 and torch_version_lt(2, 14, 0):
            pytest.skip("bfloat16 on MPS is only exercised on torch >= 2.14 (the version of the blocking MPS job)")
        torch.manual_seed(0)
        image = torch.rand(1, 16, 16, device=device, dtype=dtype)

        hist, pdf = TestImageHistogram2d.fcn(image, 0.0, 1.0, 64, kernel="gaussian", return_pdf=return_pdf)

        assert hist.dtype == torch.float32
        assert pdf.dtype == torch.float32

    @pytest.mark.parametrize("explicit_centers", [False, True])
    def test_float16_large_image_counts_and_pdf_are_finite(self, device, explicit_centers):
        torch.manual_seed(0)
        image = torch.rand(1, 1, 512, 512, device=device, dtype=torch.float16) * 255.0
        image[..., :256, :] = 0.0
        centers = torch.arange(256, device=device, dtype=torch.float16) if explicit_centers else None

        hist, pdf = TestImageHistogram2d.fcn(image, 0.0, 255.0, 256, centers=centers, return_pdf=True)

        assert hist.dtype == torch.float32
        assert pdf.dtype == torch.float32
        assert torch.isfinite(hist).all()
        assert torch.isfinite(pdf).all()
        assert hist[..., 0].max() > 65504

    @pytest.mark.parametrize("dtype", [torch.uint8, torch.int32])
    def test_integer_image_is_not_cast_into_an_integer_histogram(self, device, dtype):
        """An integer image has always given a float32 histogram (the bin centers are float and promote the result).
        Casting the KDE result back to the image dtype would truncate it and, for uint8, wrap it modulo 256."""
        torch.manual_seed(3)
        image = (torch.rand(1, 64, 64, device=device) * 255).to(dtype)

        hist, _ = TestImageHistogram2d.fcn(image, 0.0, 255.0, 16)
        reference, _ = TestImageHistogram2d.fcn(image.to(torch.float32), 0.0, 255.0, 16)

        assert hist.dtype == torch.float32
        assert hist.max() > 255, "the bin counts must exceed what uint8 can hold for this input to discriminate"
        self.assert_close(hist, reference, atol=0.0, rtol=0.0)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_float64_image_keeps_float64_bin_centers(self, device):
        """A hard-coded float32 arange would give a float64 image float32-precision centers. With a bandwidth that is
        not a power of two (1 / 1000) the centers differ from the float64 ones by about 1e-8 and the histogram moves
        by ~1e-4, so this discriminates; a power-of-two n_bins would not."""
        torch.manual_seed(0)
        n_bins = 1000
        image = torch.rand(1, 32, 32, device=device, dtype=torch.float64)

        hist_auto, _ = TestImageHistogram2d.fcn(image, 0.0, 1.0, n_bins, kernel="triangular")
        centers = 0.0 + (1.0 / n_bins) * (torch.arange(n_bins, device=device, dtype=torch.float64) + 0.5)
        hist_explicit, _ = TestImageHistogram2d.fcn(image, 0.0, 1.0, n_bins, centers=centers, kernel="triangular")

        assert hist_auto.dtype == torch.float64
        self.assert_close(hist_auto, hist_explicit, atol=1e-12, rtol=0.0)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_explicit_centers_keep_the_promoted_dtype(self, device):
        """Only the auto-built-centers path is cast back to the image dtype. With explicit float64 centers a float32
        image has always given float64 outputs, and the caller who supplied them to get that precision must keep it."""
        torch.manual_seed(2)
        image = torch.rand(1, 8, 8, device=device, dtype=torch.float32)
        centers = torch.linspace(0, 1, 16, device=device, dtype=torch.float64)

        hist, pdf = TestImageHistogram2d.fcn(image, 0.0, 1.0, 16, centers=centers, return_pdf=True)

        assert hist.dtype == torch.float64
        assert pdf.dtype == torch.float64

    @pytest.mark.parametrize("bandwidth", [0.0, -2.0, float("nan"), float("inf"), float("-inf")])
    def test_rejects_invalid_bandwidth(self, bandwidth):
        image = torch.ones(4, 4)
        with pytest.raises(ValueError, match="Bandwidth must be finite and greater than zero"):
            TestImageHistogram2d.fcn(image, bandwidth=bandwidth)

    @pytest.mark.parametrize(
        "bounds", [(0.0, 0.0), (1.0, 0.0), (float("nan"), 1.0), (float("-inf"), 0.0), (0.0, float("inf"))]
    )
    @pytest.mark.parametrize("empty_centers", [False, True])
    def test_rejects_invalid_automatically_generated_range(self, bounds, empty_centers):
        centers = torch.empty(0) if empty_centers else None
        with pytest.raises(ValueError, match="automatically generated histogram range"):
            TestImageHistogram2d.fcn(torch.ones(4, 4), min=bounds[0], max=bounds[1], centers=centers)

    def test_automatic_centers_need_a_range_with_explicit_bandwidth(self):
        # Automatic centers are spread over [min, max], so an explicit bandwidth does not waive the range check.
        with pytest.raises(ValueError, match="automatically generated histogram range"):
            TestImageHistogram2d.fcn(torch.ones(4, 4), min=0.0, max=0.0, bandwidth=0.5)

    def test_negative_one_bandwidth_with_explicit_centers_needs_a_range(self):
        # The sentinel falls back to (max - min) / n_bins for centers without a spacing, so it still needs the range.
        centers = torch.tensor([0.25, 0.75])
        with pytest.raises(ValueError, match="automatically generated histogram range"):
            TestImageHistogram2d.fcn(torch.ones(4, 4), min=0.0, max=0.0, bandwidth=-1.0, centers=centers)

    def test_negative_one_bandwidth_uses_the_spacing_of_explicit_centers(self, device, dtype):
        image = torch.tensor([[0.25, 0.5, 0.625]], device=device, dtype=dtype)
        centers = torch.tensor([0.25, 0.75], device=device, dtype=dtype)
        # The range default 255 / 256 is not the 0.5 spacing of the centers, so only the spacing gives these counts.
        hist, _ = TestImageHistogram2d.fcn(image, 0.0, 255.0, 256, bandwidth=-1.0, centers=centers)
        # The spacing is 0.5: u to 0.25 is 0, 0.5, 0.75 and u to 0.75 is 1, 0.5, 0.25, so the weights are 1 - u.
        expected = torch.tensor([1.75, 1.25], device=device, dtype=hist.dtype)
        self.assert_close(hist, expected)

    @pytest.mark.parametrize("centers", [[0.5], [0.5, 0.5], [0.5, 0.5, 0.5]])
    def test_centers_without_spacing_keep_the_range_default(self, device, dtype, centers):
        # One center, or centers that are all equal, have no spacing, so the bandwidth is (max - min) / n_bins = 0.5.
        # With the triangular kernel the weights 1 - |x - 0.5| / 0.5 of the image below are 0, 0.5, 1 and 0.5.
        image = torch.tensor([[0.0, 0.25, 0.5, 0.75]], device=device, dtype=dtype)
        centers = torch.tensor(centers, device=device, dtype=dtype)
        hist, _ = TestImageHistogram2d.fcn(image, 0.0, 1.0, 2, centers=centers)
        self.assert_close(hist, torch.full_like(hist, 2.0))

    def test_non_finite_spacing_keeps_the_range_default(self, device):
        # An infinite center gives no spacing, so the range default applies instead of an error. The gaussian weight of
        # the finite center, with u = |x - 0.5| / 0.5 = 1, 0.5, 0 and 0.5, is exp(-0.5) + 2 * exp(-0.125) + 1.
        image = torch.tensor([[0.0, 0.25, 0.5, 0.75]], device=device, dtype=torch.float32)
        centers = torch.tensor([0.5, float("inf")], device=device, dtype=torch.float32)
        hist, _ = TestImageHistogram2d.fcn(image, 0.0, 1.0, 2, centers=centers, kernel="gaussian")
        expected = torch.tensor([0.606531 + 2 * 0.882497 + 1.0, 0.0], device=device, dtype=hist.dtype)
        self.assert_close(hist, expected)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    @pytest.mark.parametrize("range_and_bins", [(0.0, 255.0, 256), (0.0, 1.0, 2), (0.0, 1.0, 8), (-3.0, 7.0, 3)])
    def test_explicit_centers_default_bandwidth_is_their_spacing_6662(self, device, dtype, kernel, range_and_bins):
        # Regression test for #6662: the default bandwidth came from min, max and n_bins, which explicit centers ignore.
        # The centers are 0.5 apart, so the expected weights use u = |x - c| / 0.5 for the image below.
        min_value, max_value, n_bins = range_and_bins
        image = torch.tensor([[0.0, 0.25, 0.5, 0.625, 1.0]], device=device, dtype=dtype)
        centers = torch.tensor([0.25, 0.75], device=device, dtype=dtype)
        hist, pdf = TestImageHistogram2d.fcn(
            image, min_value, max_value, n_bins, centers=centers, kernel=kernel, return_pdf=True
        )
        # u to 0.25 is 0.5, 0, 0.5, 0.75, 1.5; u to 0.75 is 1.5, 1, 0.5, 0.25, 0.5.
        expected = {
            "triangular": [0.5 + 1.0 + 0.5 + 0.25, 0.5 + 0.75 + 0.5],
            "uniform": [4.0, 4.0],
            "epanechnikov": [0.75 + 1.0 + 0.75 + 0.4375, 0.75 + 0.9375 + 0.75],
            # exp(-u**2 / 2) = 0.882497, 1, 0.882497, 0.754840, 0.324652 and
            # 0.324652, 0.606531, 0.882497, 0.969233, 0.882497.
            "gaussian": [3.844486, 3.665410],
        }[kernel]
        expected_hist = torch.tensor(expected, device=device, dtype=hist.dtype)
        self.assert_close(hist, expected_hist)
        self.assert_close(pdf, expected_hist / expected_hist.sum())

    def test_default_bandwidth_of_float16_centers_does_not_overflow(self, device):
        # The center range, 80000, exceeds the float16 maximum of 65504, so subtracting in the centers' own dtype would
        # give an infinite spacing and the range default instead of the spacing of these finite, distinct centers.
        centers = torch.tensor([-40000.0, 0.0, 40000.0], device=device, dtype=torch.float16)
        image = torch.tensor([[-40000.0, -20000.0, 0.0, 40000.0]], device=device, dtype=torch.float32)
        hist, _ = TestImageHistogram2d.fcn(image, centers=centers, return_pdf=True)
        # The spacing is 40000 and the kernel is triangular: the weights are 1 - |x - c| / 40000, so center -40000 gets
        # 1.0 + 0.5, center 0 gets 0.5 + 1.0 and center 40000 gets 1.0.
        expected = torch.tensor([1.5, 1.5, 1.0], device=device, dtype=hist.dtype)
        assert torch.isfinite(hist).all()
        self.assert_close(hist, expected)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_default_bandwidth_of_integer_centers_keeps_float64_precision(self, device):
        # Rounding these int64 centers to float32 makes them equal, which would give a zero spacing and the range
        # default, although a float64 image can represent them and their spacing of 1.
        centers = torch.tensor([16777216, 16777217], device=device, dtype=torch.int64)
        image = torch.tensor([[16777216.0, 16777216.5, 16777217.0]], device=device, dtype=torch.float64)
        hist, _ = TestImageHistogram2d.fcn(image, centers=centers, return_pdf=True)
        expected, _ = TestImageHistogram2d.fcn(image, bandwidth=1.0, centers=centers.double(), return_pdf=True)
        assert torch.isfinite(hist).all()
        self.assert_close(hist, expected)

    def test_rejects_zero_bins_for_automatic_values(self):
        with pytest.raises(ValueError, match="n_bins must be greater than zero"):
            TestImageHistogram2d.fcn(torch.ones(4, 4), 0.0, 1.0, 0)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    def test_negative_one_bandwidth_selects_automatic_value(self, kernel):
        image = torch.rand(8, 8)
        hist_auto, pdf_auto = TestImageHistogram2d.fcn(image, 0.0, 1.0, 4, kernel=kernel, return_pdf=True)
        hist_sentinel, pdf_sentinel = TestImageHistogram2d.fcn(
            image, 0.0, 1.0, 4, bandwidth=-1.0, kernel=kernel, return_pdf=True
        )
        torch.testing.assert_close(hist_sentinel, hist_auto)
        torch.testing.assert_close(pdf_sentinel, pdf_auto)

    def test_explicit_centers_and_bandwidth_do_not_require_an_automatic_range(self):
        centers = torch.tensor([0.25, 0.75])
        hist, pdf = TestImageHistogram2d.fcn(
            torch.ones(4, 4), min=0.0, max=0.0, bandwidth=0.5, centers=centers, return_pdf=True
        )
        assert torch.isfinite(hist).all()
        assert torch.isfinite(pdf).all()

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    @pytest.mark.parametrize("bandwidth", [0.1, 0.5, 2.0])
    def test_explicit_bandwidth_keeps_automatic_centers_on_the_range_6664(self, device, dtype, kernel, bandwidth):
        # The automatic centers are the equal-width bin centers over [min, max], so they must match explicitly passed
        # equal-width centers for any bandwidth. The bandwidth only sets the kernel width.
        torch.manual_seed(0)
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        centers = torch.tensor([0.125, 0.375, 0.625, 0.875], device=device, dtype=dtype)

        hist_auto, pdf_auto = TestImageHistogram2d.fcn(
            image, 0.0, 1.0, 4, bandwidth=bandwidth, kernel=kernel, return_pdf=True
        )
        hist_explicit, pdf_explicit = TestImageHistogram2d.fcn(
            image, 0.0, 1.0, 4, bandwidth=bandwidth, centers=centers, kernel=kernel, return_pdf=True
        )

        self.assert_close(hist_auto, hist_explicit)
        self.assert_close(pdf_auto, pdf_explicit)

    def test_explicit_bandwidth_does_not_change_which_range_the_bins_cover_6664(self, device, dtype):
        # With the bandwidth fixed, moving max stretches the bins over [min, max]: [0, 2] gives centers 0.25, 0.75, 1.25
        # and 1.75, so 0.25 and 1.75 each fall exactly on an outer center. The uniform kernel with bandwidth 0.25
        # counts a pixel in a bin when it lies within 0.25 of the center, so each pixel lands in exactly one bin.
        image = torch.tensor([[0.25, 1.75]], device=device, dtype=dtype)
        hist, _ = TestImageHistogram2d.fcn(image, 0.0, 2.0, 4, bandwidth=0.25, kernel="uniform")
        output_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(hist, torch.tensor([1.0, 0.0, 0.0, 1.0], device=device, dtype=output_dtype))

    def test_empty_centers_select_automatic_centers(self):
        image = torch.rand(4, 4)
        hist_none, pdf_none = TestImageHistogram2d.fcn(image, 0.0, 1.0, 4, return_pdf=True)
        hist_empty, pdf_empty = TestImageHistogram2d.fcn(image, 0.0, 1.0, 4, centers=torch.empty(0), return_pdf=True)
        torch.testing.assert_close(hist_empty, hist_none)
        torch.testing.assert_close(pdf_empty, pdf_none)

    def test_dynamo_fullgraph_traces_changing_range_and_bandwidth(self):
        # A changed float argument recompiles with a symbolic float, and the range and bandwidth checks must stay
        # traceable for it (math.isfinite on a symbolic float breaks the graph on torch 2.14).
        torch._dynamo.reset()
        compiled = torch.compile(TestImageHistogram2d.fcn, fullgraph=True, backend="eager")
        image = torch.linspace(0.0, 1.0, 6).reshape(2, 3)
        for max_value, bandwidth in [(1.0, None), (2.0, None), (1.0, 0.5), (1.0, 0.25)]:
            expected = TestImageHistogram2d.fcn(image, 0.0, max_value, 2, bandwidth)[0]
            self.assert_close(compiled(image, 0.0, max_value, 2, bandwidth)[0], expected)

    @pytest.mark.parametrize("kernel", ["triangular", "gaussian", "uniform", "epanechnikov"])
    @pytest.mark.parametrize("explicit_centers", [False, True])
    def test_chunked_bins_match_a_single_step(self, device, dtype, kernel, explicit_centers, monkeypatch):
        image = torch.linspace(0.0, 1.0, 2 * 3 * 5 * 7, device=device, dtype=dtype).reshape(2, 3, 5, 7)
        centers = torch.linspace(0.1, 0.8, 11, device=device, dtype=dtype) if explicit_centers else None
        weight = torch.arange(1.0, 12.0, device=device)
        module = importlib.import_module("kornia.enhance.histogram")
        kernel_sums = module._kernel_sums
        steps = []

        def record(image, centers, *args):
            steps.append(centers.shape[0])
            return kernel_sums(image, centers, *args)

        monkeypatch.setattr(module, "_kernel_sums", record)
        results = []
        # All 11 bins at once, then 4, 4 and 3, then one bin per step for a budget below one image.
        for limit, expected_steps in (
            (image.numel() * 11, [11]),
            (image.numel() * 4, [4, 4, 3]),
            (image.numel() - 1, [1] * 11),
        ):
            monkeypatch.setattr(module, "_MAX_KERNEL_VALUES", limit)
            steps.clear()
            x = image.clone().requires_grad_()
            hist, pdf = TestImageHistogram2d.fcn(x, 0.0, 1.0, 11, None, centers, True, kernel)
            assert steps == expected_steps
            grad = torch.zeros_like(x)
            if kernel != "uniform":
                (grad,) = torch.autograd.grad((hist * weight).sum(), x)
            results.append((hist, pdf, grad))

        for chunked in results[1:]:
            for actual, single in zip(chunked, results[0]):
                self.assert_close(actual, single)

    @pytest.mark.applies_to(devices=("cpu",), reason="measures CPU allocations with the profiler")
    def test_cpu_allocations_do_not_grow_with_the_bins(self, device, dtype):
        image = torch.linspace(0.0, 1.0, 512 * 512, device=device, dtype=dtype).reshape(512, 512)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
            hist, _ = TestImageHistogram2d.fcn(image, 0.0, 1.0, 64)
        assert hist.shape == (64,)
        # All 64 bins at once take 2**24 kernel values. Sixteen bins, 2**22 values, fit in one step.
        largest = max(event.cpu_memory_usage for event in profile.events())
        assert largest <= 2**22 * hist.element_size()


class TestHistogram2d(BaseTester):
    fcn = kornia.enhance.histogram2d

    @pytest.mark.applies_to(devices=("cpu", "cuda"), dtypes=("float16", "float32"), reason="float16 autocast")
    def test_autocast_preserves_joint_probability_mass(self, device, dtype):
        # Each pair votes only for (0, 0). Its count of 65536 overflows float16, but its probability is exactly 1.
        samples = torch.zeros(1, 256 * 256, device=device, dtype=dtype)
        bins = samples.new_tensor([0.0, 1.0])
        with torch.autocast(device.type, dtype=torch.float16):
            hist = TestHistogram2d.fcn(samples, samples, bins, samples.new_tensor(0.01))
        assert hist.dtype == dtype
        self.assert_close(hist, samples.new_tensor([[[1.0, 0.0], [0.0, 0.0]]]))

    @pytest.mark.applies_to(devices=("cpu", "cuda"), dtypes=("float32",), reason="mixed kernels under float16 autocast")
    def test_autocast_mixed_kernel_dtypes(self, device, dtype):
        x1 = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device, dtype=dtype)
        x2 = x1.new_tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float16)
        bins = x2.new_tensor([0.0, 1.0])
        # Off-center kernel weights underflow to zero. The four pairs give bin counts [[1, 2], [0, 1]].
        with torch.autocast(device.type, dtype=torch.float16):
            hist = TestHistogram2d.fcn(x1, x2, bins, x1.new_tensor(0.01))
        assert hist.dtype == dtype
        self.assert_close(hist, x1.new_tensor([[[0.25, 0.5], [0.0, 0.25]]]))

    def test_convention_first_bin_axis_belongs_to_x1(self, device, dtype):
        x1 = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], device=device, dtype=dtype)
        x2 = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        bins = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
        bandwidth = torch.tensor(0.5, device=device, dtype=dtype)

        # Independently sum paired Gaussian weights: a = math.exp(-2), n = 3 * (1 + a)**2 + 1e-10.
        # Raw matrices are [[3*a, 2+a*a], [1+2*a*a, 3*a]] and [[2*a+a*a, a+2*a*a], [2+a, 1+2*a]].
        expected = torch.tensor(
            [
                [[0.10499358540079136, 0.5219387739089568], [0.26807405526360023, 0.10499358540079136]],
                [[0.07473216913994209, 0.044470752879092836], [0.552200190169806, 0.3285968877852987]],
            ],
            device=device,
            dtype=dtype,
        )
        actual = TestHistogram2d.fcn(x1, x2, bins, bandwidth)

        self.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "epsilon,expected_value",
        [(0.0, 0.25), (1e-10, 0.24998611622339154), (1e-6, 0.16073222839317233)],
    )
    def test_epsilon(self, device, dtype, epsilon, expected_value):
        samples = torch.full((2, 4), 0.5, device=device, dtype=dtype)
        bins = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
        bandwidth = torch.tensor(0.125, device=device, dtype=dtype)

        actual = TestHistogram2d.fcn(samples, samples, bins, bandwidth, epsilon=epsilon)
        # Each joint bin is 4 * exp(-16): raw / (4 * raw + epsilon), using Python's math.exp.
        expected = torch.full((2, 2, 2), expected_value, device=device, dtype=dtype)
        assert actual.dtype == dtype
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("num_samples,num_bins", [(1024, 64), (65536, 2)])
    def test_large_histogram_normalization(self, device, dtype, num_samples, num_bins):
        # The first case overflows the normalization sum in float16; the second overflows each matrix entry.
        samples = torch.linspace(0, 1, num_samples, device=device, dtype=torch.float32).to(dtype).unsqueeze(0)
        if num_samples == 65536:
            samples = torch.zeros_like(samples)
        samples = samples.requires_grad_()
        bins = torch.linspace(0, 1, num_bins, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.2, device=device, dtype=dtype)
        reference_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        reference_samples = samples.detach().to(reference_dtype).requires_grad_()
        expected = TestHistogram2d.fcn(
            reference_samples, reference_samples, bins.to(reference_dtype), bandwidth.to(reference_dtype)
        )

        actual = TestHistogram2d.fcn(samples, samples, bins, bandwidth)
        assert actual.dtype == dtype
        assert torch.isfinite(actual).all()
        self.assert_close(actual.sum((-2, -1)), torch.ones(1, device=device, dtype=dtype))
        self.assert_close(actual, expected.to(dtype))

        weights = bins.view(1, -1, 1)
        (actual * weights).sum().backward()
        (expected * weights.to(reference_dtype)).sum().backward()
        assert torch.isfinite(samples.grad).all()
        self.assert_close(samples.grad, reference_samples.grad.to(dtype))

    def test_gradient_of_a_256x256_image_matches_float64(self, device, dtype):
        # The gradient reaches the samples through per-bin terms below the float16 normal range, so a float16 kernel
        # evaluation loses it even when the joint counts accumulate in float32.
        index = torch.arange(256 * 256, dtype=torch.float64)
        x1 = (index * 0.6180339887498949) % 1
        x2 = 0.7 * x1 + 0.3 * ((index * 0.4142135623730951) % 1)
        inputs = [t.to(device=device, dtype=dtype) for t in (x1[None], x2[None], torch.linspace(0, 1, 64))]
        bandwidth = torch.tensor(0.01, device=device, dtype=dtype)
        weights = torch.linspace(-1, 1, 64 * 64).to(dtype).double().view(1, 64, 64)

        def grads(x1, x2, bins, bandwidth):
            x1, x2 = x1.detach().requires_grad_(), x2.detach().requires_grad_()
            hist = TestHistogram2d.fcn(x1, x2, bins, bandwidth)
            (hist * weights.to(hist)).sum().backward()
            return torch.cat([x1.grad, x2.grad]).cpu().double()

        # float64 reference on the CPU, from the same dtype-rounded inputs.
        expected = grads(*(t.cpu().double() for t in (*inputs, bandwidth)))
        actual = grads(*inputs, bandwidth)
        tolerance = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        assert ((actual - expected).norm() / expected.norm()).item() < tolerance

    def test_dynamo(self, device, dtype, torch_optimizer):
        samples = torch.linspace(0, 1, 1024, device=device, dtype=dtype).unsqueeze(0)
        bins = torch.linspace(0, 1, 64, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.2, device=device, dtype=dtype)
        op = torch_optimizer(TestHistogram2d.fcn)
        actual = op(samples, samples, bins, bandwidth)
        self.assert_close(actual, TestHistogram2d.fcn(samples, samples, bins, bandwidth))
        self.assert_close(actual.sum((-2, -1)), torch.ones(1, device=device, dtype=dtype))

    def test_shape(self, device, dtype):
        inp1 = torch.ones(1, 16, device=device, dtype=dtype)
        inp2 = torch.ones(1, 16, device=device, dtype=dtype)
        bins = torch.linspace(0, 255, 32, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.9, device=device, dtype=dtype)
        pdf = TestHistogram2d.fcn(inp1, inp2, bins, bandwidth)
        assert pdf.shape == (1, 32, 32)

    def test_shape_batch(self, device, dtype):
        inp1 = torch.ones(4, 16, device=device, dtype=dtype)
        inp2 = torch.ones(4, 16, device=device, dtype=dtype)
        bins = torch.linspace(0, 255, 32, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.9, device=device, dtype=dtype)
        pdf = TestHistogram2d.fcn(inp1, inp2, bins, bandwidth)
        assert pdf.shape == (4, 32, 32)

    def test_gradcheck(self, device):
        inp1 = torch.ones(1, 8, device=device, dtype=torch.float64)
        inp2 = torch.ones(1, 8, device=device, dtype=torch.float64)
        bins = torch.linspace(0, 255, 8, device=device, dtype=torch.float64)
        bandwidth = torch.tensor(0.9, device=device, dtype=torch.float64)
        self.gradcheck(TestHistogram2d.fcn, (inp1, inp2, bins, bandwidth))

    @requires_torchscript
    def test_jit(self, device, dtype):
        sample1 = torch.linspace(0, 255, 10, device=device, dtype=dtype).unsqueeze(0)
        sample2 = torch.linspace(0, 255, 10, device=device, dtype=dtype).unsqueeze(0)
        bins = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        bandwidth = torch.tensor(2 * 0.4**2, device=device, dtype=dtype)
        samples = (sample1, sample2, bins, bandwidth)

        op = TestHistogram2d.fcn
        op_script = torch.jit.script(op)

        self.assert_close(op(*samples), op_script(*samples))

    def test_uniform_dist(self, device, dtype):
        sample1 = torch.linspace(0, 255, 10, device=device, dtype=dtype).unsqueeze(0)
        sample2 = torch.linspace(0, 255, 10, device=device, dtype=dtype).unsqueeze(0)
        bins = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        bandwidth = torch.tensor(2 * 0.4**2, device=device, dtype=dtype)

        pdf = TestHistogram2d.fcn(sample1, sample2, bins, bandwidth)
        ans = 0.1 * kornia.core.ops.eye_like(10, pdf)
        self.assert_close(ans, pdf)


class TestHistogram(BaseTester):
    fcn = kornia.enhance.histogram

    def test_epsilon_applies_to_each_row_after_averaging(self, device, dtype):
        # Each exact match weighs 1 and exp(-512) is negligible. The two rows have mean
        # weights [1, 0] and [0.5, 0.5]. Adding 1 to each row's divisor halves these weights.
        samples = torch.tensor([[0.0, 0.0], [0.0, 1.0]], device=device, dtype=dtype)
        bins = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
        bandwidth = torch.tensor(1.0 / 32, device=device, dtype=dtype)
        expected = torch.tensor([[0.5, 0.0], [0.25, 0.25]], device=device, dtype=dtype)

        actual = TestHistogram.fcn(samples, bins, bandwidth, epsilon=1.0)
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("bandwidth_dtype", ["input", "float32"])
    def test_gradient_of_65536_samples_matches_float64(self, device, dtype, bandwidth_dtype):
        # The gradient reaches the samples through per-bin kernel terms that scale like 1 / N and fall below the
        # float16 normal range. A float32 bandwidth tensor, as in the docstring example, must not skip the fix.
        index = torch.arange(65536, dtype=torch.float64)
        x = ((index * 0.6180339887498949) % 1)[None].to(device=device, dtype=dtype)
        bins = torch.linspace(0, 1, 64, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.01, device=device, dtype=dtype if bandwidth_dtype == "input" else torch.float32)
        weights = torch.linspace(-1, 1, 64, dtype=torch.float64).to(dtype)

        def grad(x, bins, bandwidth):
            x = x.detach().requires_grad_()
            hist = TestHistogram.fcn(x, bins, bandwidth)
            assert hist.dtype == x.dtype
            (hist * weights.to(hist)).sum().backward()
            return x.grad.cpu().double()

        # float64 reference on the CPU, from the same dtype-rounded inputs.
        expected = grad(x.cpu().double(), bins.cpu().double(), bandwidth.cpu().double())
        actual = grad(x, bins, bandwidth)
        tolerance = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        assert ((actual - expected).norm() / expected.norm()).item() < tolerance

    def test_shape(self, device, dtype):
        inp = torch.ones(1, 16, device=device, dtype=dtype)
        bins = torch.linspace(0, 255, 32, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.9, device=device, dtype=dtype)
        pdf = TestHistogram.fcn(inp, bins, bandwidth)
        assert pdf.shape == (1, 32)

    def test_shape_batch(self, device, dtype):
        inp = torch.ones(4, 16, device=device, dtype=dtype)
        bins = torch.linspace(0, 255, 32, device=device, dtype=dtype)
        bandwidth = torch.tensor(0.9, device=device, dtype=dtype)
        pdf = TestHistogram.fcn(inp, bins, bandwidth)
        assert pdf.shape == (4, 32)

    def test_gradcheck(self, device):
        inp = torch.ones(1, 8, device=device, dtype=torch.float64)
        bins = torch.linspace(0, 255, 8, device=device, dtype=torch.float64)
        bandwidth = torch.tensor(0.9, device=device, dtype=torch.float64)
        self.gradcheck(TestHistogram.fcn, (inp, bins, bandwidth))

    @requires_torchscript
    def test_jit(self, device, dtype):
        input1 = torch.linspace(0, 255, 10, device=device, dtype=dtype).unsqueeze(0)
        bins = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        bandwidth = torch.tensor(2 * 0.4**2, device=device, dtype=dtype)
        inputs = (input1, bins, bandwidth)

        op = TestHistogram.fcn
        op_script = torch.jit.script(op)

        self.assert_close(op(*inputs), op_script(*inputs))

    def test_uniform_dist(self, device, dtype):
        input1 = torch.linspace(0, 255, 10, device=device, dtype=dtype).unsqueeze(0)
        input2 = torch.linspace(0, 255, 10, device=device, dtype=dtype)
        bandwidth = torch.tensor(2 * 0.4**2, device=device, dtype=dtype)

        pdf = TestHistogram.fcn(input1, input2, bandwidth)
        ans = 0.1 * torch.ones(1, 10, device=device, dtype=dtype)
        self.assert_close(ans, pdf)

    @pytest.mark.parametrize("bandwidth", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_rejects_invalid_bandwidth(self, bandwidth):
        value = torch.tensor(bandwidth)
        bins = torch.tensor([0.0, 1.0])
        samples = torch.tensor([[0.0, 1.0]])
        # CPU tensors: the asynchronous value assert raises synchronously there.
        with pytest.raises(RuntimeError, match="Bandwidth must be finite and greater than zero"):
            kornia.enhance.histogram(samples, bins, value)
        with pytest.raises(RuntimeError, match="Bandwidth must be finite and greater than zero"):
            kornia.enhance.histogram2d(samples, samples, bins, value)

    def test_dynamo_fullgraph_rejects_invalid_bandwidth(self):
        # The compiled graph carries the same bandwidth check as eager instead of skipping it.
        torch._dynamo.reset()
        compiled = torch.compile(kornia.enhance.histogram, fullgraph=True, backend="eager")
        bins = torch.tensor([0.0, 1.0])
        samples = torch.tensor([[0.0, 1.0]])
        bandwidth = torch.tensor(0.5)
        self.assert_close(compiled(samples, bins, bandwidth), kornia.enhance.histogram(samples, bins, bandwidth))
        with pytest.raises(RuntimeError, match="Bandwidth must be finite and greater than zero"):
            compiled(samples, bins, torch.tensor(0.0))

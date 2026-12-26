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

from kornia.core.exceptions import BaseError
from kornia.filters import BoxBlur, box_blur, filter2d, filter2d_separable, gaussian_blur2d, median_blur
from kornia.filters.kernels import get_box_kernel1d, get_box_kernel2d

from testing.base import BaseTester, supports_reflect_padding

blur_module = importlib.import_module("kornia.filters.blur")


class TestBoxBlur(BaseTester):
    @pytest.mark.parametrize("kernel_size", [0, -3, (0, 3), (3, -1)])
    @pytest.mark.parametrize("separable", [False, True])
    def test_non_positive_kernel_size(self, kernel_size, separable, device, dtype):
        data = torch.ones(1, 1, 4, 4, device=device, dtype=dtype)

        with pytest.raises(BaseError, match="Kernel dimensions must be positive"):
            box_blur(data, kernel_size, separable=separable)

    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_separable(self, batch_size, kernel_size, device, dtype):
        data = torch.randn(batch_size, 3, 10, 10, device=device, dtype=dtype)
        out1 = box_blur(data, kernel_size, separable=False)
        out2 = box_blur(data, kernel_size, separable=True)
        self.assert_close(out1, out2)

    @pytest.mark.parametrize("border_type", ["constant", "reflect", "replicate", "circular"])
    @pytest.mark.parametrize("kernel_size", [(2, 4), (4, 3), (3, 5), (1, 5), (5, 1), (1, 1)])
    @pytest.mark.parametrize("separable", [False, True])
    def test_pooling_matches_convolution(self, border_type, kernel_size, separable, monkeypatch, device, dtype):
        # with oneDNN, small CPU inputs skip pooling for convolution; without the patch this compares filter2d to itself
        monkeypatch.setattr(blur_module, "_HAS_MKLDNN", False)
        data = torch.randn(2, 3, 8, 9, device=device, dtype=dtype).transpose(-1, -2)

        actual = box_blur(data, kernel_size, border_type, separable=separable)
        if separable:
            ky, kx = kernel_size
            kernel_x = get_box_kernel1d(kx, device=device, dtype=dtype)
            kernel_y = get_box_kernel1d(ky, device=device, dtype=dtype)
            expected = filter2d_separable(data, kernel_x, kernel_y, border_type)
        else:
            kernel = get_box_kernel2d(kernel_size, device=device, dtype=dtype)
            expected = filter2d(data, kernel, border_type)

        self.assert_close(actual, expected)

    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize("border_type", ["reflect", "constant"])
    def test_pooling_nonfinite(self, separable, border_type, monkeypatch, device):
        # with oneDNN, small CPU inputs skip pooling for convolution; without the patch this compares filter2d to itself
        monkeypatch.setattr(blur_module, "_HAS_MKLDNN", False)
        data = torch.zeros(1, 1, 7, 8, device=device)
        data[0, 0, 1, 1] = float("inf")
        data[0, 0, 3, 4] = float("nan")
        data[0, 0, 5, 6] = -float("inf")

        actual = box_blur(data, (3, 5), border_type, separable=separable)
        expected = filter2d(data, get_box_kernel2d((3, 5), device=device), border_type)

        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        assert torch.equal(torch.isposinf(actual), torch.isposinf(expected))
        assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))

    @pytest.mark.applies_to(devices=("cpu",), reason="The data-dependent fallback is specific to eager CPU execution")
    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize("value", ["large", "inf", "nan"])
    def test_extreme_cpu_values_match_convolution(self, separable, value, monkeypatch, device, dtype):
        # with oneDNN, small CPU inputs skip pooling for convolution; without the patch this compares filter2d to itself
        monkeypatch.setattr(blur_module, "_HAS_MKLDNN", False)
        fill = torch.finfo(dtype).max / 2 if value == "large" else float(value)
        data = torch.full((1, 1, 7, 9), fill, device=device, dtype=dtype)
        if separable:
            expected = filter2d_separable(
                data,
                get_box_kernel1d(5, device=device, dtype=dtype),
                get_box_kernel1d(3, device=device, dtype=dtype),
                "replicate",
            )
        else:
            expected = filter2d(data, get_box_kernel2d((3, 5), device=device, dtype=dtype), "replicate")
        actual = box_blur(data, (3, 5), "replicate", separable=separable)
        self.assert_close(actual.isnan(), expected.isnan())
        self.assert_close(actual.isposinf(), expected.isposinf())
        self.assert_close(actual.isneginf(), expected.isneginf())
        self.assert_close(actual.nan_to_num(), expected.nan_to_num())
        if value == "large":
            assert actual.isfinite().all()

    def test_vmap(self, device, dtype):
        data = torch.rand(2, 1, 3, 7, 9, device=device, dtype=dtype)
        expected = torch.stack([box_blur(image, 3) for image in data])
        actual = torch.vmap(lambda image: box_blur(image, 3))(data)
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("separable", [False, True])
    def test_pooling_cpu_autocast(self, separable):
        data = torch.rand(1, 3, 8, 9)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = box_blur(data, (3, 5), separable=separable)
            module_actual = BoxBlur((3, 5), separable=separable)(data)
            if separable:
                expected = filter2d_separable(data, get_box_kernel1d(5), get_box_kernel1d(3))
            else:
                expected = filter2d(data, get_box_kernel2d((3, 5)))

        assert actual.dtype == torch.bfloat16
        self.assert_close(actual, expected, rtol=0, atol=0)
        self.assert_close(module_actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("separable", [False, True])
    def test_complex_convolution_fallback(self, separable):
        data = torch.rand(1, 3, 8, 9, dtype=torch.complex64)

        actual = box_blur(data, (3, 5), separable=separable)
        kernel = get_box_kernel2d((3, 5), dtype=data.dtype)
        expected = filter2d(data, kernel)

        self.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assert_close(BoxBlur((3, 5), separable=separable)(data), expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize(
        "has_mkldnn,kernel_size,shape",
        [
            *(
                (has_mkldnn, kernel_size, (1, 2, 12, 13))
                for has_mkldnn in (False, True)
                for kernel_size in (5, (3, 7), 9)
            ),
            # The 1 << 22 element threshold only matters with oneDNN. On the large input, 5 and (3, 9) fall on either
            # side of the window limit of a 2D pass (5), and (3, 9) stays inside the separable limit (15), so a
            # separable 9-tap window must still pool.
            (True, 5, (1, 4, 1024, 1024)),
            (True, (3, 9), (1, 4, 1024, 1024)),
        ],
    )
    def test_pooling_dispatch(self, monkeypatch, has_mkldnn, kernel_size, separable, shape, device, dtype):
        # Eager oneDNN convolution beats CPU pooling except on large inputs with moderate windows.
        monkeypatch.setattr(blur_module, "_HAS_MKLDNN", has_mkldnn)
        pool = blur_module._box_blur_pool
        calls = 0

        def counted_pool(*args, **kwargs):
            nonlocal calls
            calls += 1
            return pool(*args, **kwargs)

        monkeypatch.setattr(blur_module, "_box_blur_pool", counted_pool)
        data = torch.rand(shape, device=device, dtype=dtype)
        actual = box_blur(data, kernel_size, separable=separable)
        expected = filter2d(data, get_box_kernel2d(kernel_size, device=device, dtype=dtype))
        self.assert_close(actual, expected)
        size = max(kernel_size) if isinstance(kernel_size, tuple) else kernel_size
        onednn_pools = data.numel() >= 1 << 22 and size <= (15 if separable else 5)
        assert calls == int(not (device.type == "cpu" and has_mkldnn) or onednn_pools)

    @pytest.mark.parametrize("has_mkldnn", [False, True])
    @pytest.mark.parametrize("kernel_size,separable", [(3, False), (5, False), (5, True), (7, True)])
    @pytest.mark.parametrize("shape", [(1, 2, 12, 13), (1, 4, 1024, 1024)])
    def test_dynamo_pooling_dispatch(
        self, monkeypatch, has_mkldnn, kernel_size, separable, shape, device, dtype, torch_optimizer
    ):
        monkeypatch.setattr(blur_module, "_HAS_MKLDNN", has_mkldnn)
        pool = blur_module._box_blur_pool
        calls = 0

        def counted_pool(*args, **kwargs):
            nonlocal calls
            calls += 1
            return pool(*args, **kwargs)

        monkeypatch.setattr(blur_module, "_box_blur_pool", counted_pool)
        data = torch.rand(shape, device=device, dtype=dtype)
        compiled = torch_optimizer(lambda x: box_blur(x, kernel_size, separable=separable), fullgraph=True)
        actual = compiled(data)
        expected = filter2d(data, get_box_kernel2d(kernel_size, device=device, dtype=dtype))
        self.assert_close(actual, expected)
        onednn_pools = kernel_size <= (5 if separable else 3)
        assert calls == int(not (device.type == "cpu" and has_mkldnn) or onednn_pools)

    def test_separable_empty_batch(self, device, dtype):
        data = torch.empty(0, 3, 8, 9, device=device, dtype=dtype)

        actual = box_blur(data, (3, 5), separable=True)

        assert actual.shape == data.shape

    @pytest.mark.parametrize("kernel_size", [5, (3, 5)])
    def test_separable_module(self, kernel_size, device, dtype):
        data = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
        blur_sep = BoxBlur(kernel_size, "reflect", separable=True)
        blur_ref = BoxBlur(kernel_size, "reflect", separable=False)
        self.assert_close(blur_sep(data), blur_ref(data))

    def test_default_is_separable(self, device, dtype):
        data = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)

        actual = box_blur(data, 5)
        expected = box_blur(data, 5, separable=True)

        assert torch.equal(actual, expected)

    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize("legacy_separable", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_legacy_state_dict(self, separable, legacy_separable, nested, device, dtype):
        module = BoxBlur(3, separable=separable)
        module = torch.nn.Sequential(module) if nested else module
        prefix = "0." if nested else ""
        # These are no longer parameters of the operation. Even modified
        # legacy weights are accepted and ignored, as documented in the migration.
        keys = ("kernel_x", "kernel_y") if legacy_separable else ("kernel",)
        state = {prefix + name: torch.zeros(1, 3, 3) for name in keys}
        module.load_state_dict(state, strict=True)
        data = torch.ones(1, 1, 5, 5, device=device, dtype=dtype)
        self.assert_close(module(data), data)
        assert module.state_dict() == {}
        with pytest.raises(RuntimeError, match="Unexpected key"):
            module.load_state_dict({prefix + "unrelated": torch.zeros(1)}, strict=True)

    def test_exception(self):
        data = torch.rand(1, 1, 3, 3)

        with pytest.raises(Exception) as errinfo:
            box_blur(data, (1,))
        assert "2D Kernel size should have a length of 2." in str(errinfo)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_kernel_3x3(self, batch_size, device, dtype):
        inp = torch.tensor(
            [
                [
                    [
                        [1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0],
                        [2.0, 2.0, 2.0, 2.0, 2.0],
                        [2.0, 2.0, 2.0, 2.0, 2.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1, 1, 1)

        kernel_size = (3, 3)
        actual = box_blur(inp, kernel_size)
        expected = torch.tensor(35.0 * batch_size, device=device, dtype=dtype)

        self.assert_close(actual.sum(), expected)

    @pytest.mark.parametrize("batch_size", [None, 1, 3])
    def test_kernel_5x5(self, batch_size, device, dtype):
        inp = torch.tensor(
            [
                [
                    [
                        [1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0],
                        [2.0, 2.0, 2.0, 2.0, 2.0],
                        [2.0, 2.0, 2.0, 2.0, 2.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        if batch_size:
            inp = inp.repeat(batch_size, 1, 1, 1)

        kernel_size = (5, 5)

        actual = box_blur(inp, kernel_size)
        expected = inp.sum((1, 2, 3)) / torch.mul(*kernel_size)

        self.assert_close(actual[:, 0, 2, 2], expected)

    def test_kernel_3x1(self, device, dtype):
        inp = torch.arange(16, device=device, dtype=dtype).view(1, 1, 4, 4)

        ky, kx = 3, 1
        actual = box_blur(inp, (ky, kx))

        self.assert_close(actual[0, 0, 0, 0], torch.tensor((4 + 0 + 4) / 3, device=device, dtype=dtype))
        self.assert_close(actual[0, 0, 1, 0], torch.tensor((0 + 4 + 8) / 3, device=device, dtype=dtype))

    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_noncontiguous(self, batch_size, separable, device, dtype):
        inp = torch.rand(3, 5, 5, device=device, dtype=dtype).expand(batch_size, -1, -1, -1)

        actual = box_blur(inp, 3, separable=separable)

        assert actual.is_contiguous()

    @pytest.mark.parametrize("kernel_size", [(3, 3), 5, (5, 7)])
    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize("border_type", ["reflect", "constant"])
    def test_gradcheck(self, kernel_size, separable, border_type, device):
        batch_size, channels, height, width = 1, 2, 5, 4
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        fast_mode = "cpu" in str(device)  # Disable fast mode for GPU
        self.gradcheck(
            lambda x: box_blur(x, kernel_size, border_type, separable=separable), (img,), fast_mode=fast_mode
        )

    @pytest.mark.parametrize("kernel_size", [(3, 3), 5, (5, 7)])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_module(self, kernel_size, batch_size, device, dtype):
        op = box_blur
        op_module = BoxBlur

        img = torch.rand(batch_size, 3, 4, 5, device=device, dtype=dtype)
        actual = op_module(kernel_size)(img)
        expected = op(img, kernel_size)

        self.assert_close(actual, expected)

    @pytest.mark.parametrize("separable", [False, True])
    @pytest.mark.parametrize("kernel_size", [5, (5, 7), (1, 5), (5, 1)])
    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize("border_type", ["reflect", "constant"])
    def test_dynamo(self, batch_size, kernel_size, separable, border_type, device, dtype, torch_optimizer):
        data = torch.rand(batch_size, 3, 10, 10, device=device, dtype=dtype)
        op = BoxBlur(kernel_size, border_type, separable=separable)
        op_optimized = torch_optimizer(op)

        self.assert_close(op(data), op_optimized(data))
        functional_optimized = torch_optimizer(box_blur)
        self.assert_close(
            box_blur(data, kernel_size, border_type, separable=separable),
            functional_optimized(data, kernel_size, border_type, separable=separable),
        )


class TestConventionsBoxBlur(BaseTester):
    """Pins for the window of :func:`box_blur` and the ``kernel_size`` order the blurs share."""

    @pytest.mark.parametrize(
        "blur",
        [
            pytest.param(box_blur, id="box_blur"),
            pytest.param(lambda image, size: gaussian_blur2d(image, size, (1.5, 1.5)), id="gaussian_blur2d"),
            pytest.param(median_blur, id="median_blur"),
        ],
    )
    def test_convention_blur_kernel_size_is_height_then_width(self, blur, device, dtype):
        # kernel_size = (kH, kW): a (1, 5) window slides along a row and leaves a full-width horizontal bar as it is,
        # while a (5, 1) window spans five rows and spreads the bar (the median erases it). cv2.blur and
        # cv2.GaussianBlur take ksize = (width, height) instead.
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"this torch build has no reflect padding kernel for {dtype} on {device.type}")
        bar = torch.zeros(1, 1, 7, 10, device=device, dtype=dtype)
        bar[0, 0, 2, :] = 1.0
        self.assert_close(blur(bar, (1, 5)), bar)
        assert (blur(bar, (5, 1)) - bar).abs().max() > 0.5

        # Relabelling check: transpose the image, and the two sizes swap roles.
        column = bar.transpose(-1, -2).contiguous()
        self.assert_close(blur(column, (5, 1)), column)
        assert (blur(column, (1, 5)) - column).abs().max() > 0.5

    @pytest.mark.parametrize("separable", [True, False])
    def test_convention_box_blur_even_kernel_is_centred_at_k_minus_1_over_2(self, separable, device, dtype):
        # An even extent k averages [i - (k - 1) // 2, i + k // 2] with weight 1 / (kH * kW) and keeps the image size:
        # the window's centre is (k - 1) // 2, as in filter2d and torch's F.conv2d(padding="same"). cv2.blur's default
        # anchor and scipy's uniform_filter(origin=0) centre an even window at k // 2 instead.
        # Snippet used to generate expected:
        #   x = torch.zeros(1, 1, 9, 13); x[0, 0, 3, 8] = 1
        #   nz = box_blur(x, (2, 4))[0, 0].nonzero(); print(nz[:, 0].unique(), nz[:, 1].unique())
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"this torch build has no reflect padding kernel for {dtype} on {device.type}")
        image = torch.zeros(1, 1, 9, 13, device=device, dtype=dtype)
        image[0, 0, 3, 8] = 1.0
        # the (2, 4) / (4, 2) pair is the relabelling check
        for kernel_size, rows, cols in (((2, 4), [2, 3], [6, 7, 8, 9]), ((4, 2), [1, 2, 3, 4], [7, 8])):
            out = box_blur(image, kernel_size, separable=separable)
            assert out.shape == image.shape
            lit = out[0, 0].nonzero()
            assert lit[:, 0].unique().tolist() == rows
            assert lit[:, 1].unique().tolist() == cols
            self.assert_close(out[out != 0], torch.full((8,), 1 / 8, device=device, dtype=dtype))

    def test_convention_box_blur_integer_image_is_blurred_in_float32_5155(self, device):
        """An integer image is blurred in float32 and returns float32: a constant uint8 image stays constant (#5155)."""
        image = torch.full((1, 1, 5, 7), 100, device=device, dtype=torch.uint8)
        for separable in (True, False):
            out = box_blur(image, (3, 3), separable=separable)
            assert out.dtype == torch.float32
            self.assert_close(out, box_blur(image.float(), (3, 3), separable=separable))
            self.assert_close(out, image.float())

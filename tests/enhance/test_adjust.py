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

from math import exp, log, prod

import pytest
import torch
from torch import Tensor

import kornia
from kornia import enhance
from kornia.constants import pi
from kornia.core._compat import torch_version_ge
from kornia.core.check import are_checks_enabled, disable_checks, enable_checks
from kornia.core.exceptions import AsyncCheckError, BaseError
from kornia.enhance.adjust import _clip_unit_fresh

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamo_is_available,
    raises_value_check,
    requires_torchscript,
)


def _sync(device) -> None:
    # MPS dispatches asynchronously, so a kernel error raised by the forward under test would
    # otherwise surface inside an unrelated later test.
    if device.type == "mps":
        torch.mps.synchronize()


class TestFloatScalarPrecision(BaseTester):
    @pytest.mark.parametrize(
        "operation,kwargs",
        [
            (kornia.enhance.adjust_hue_raw, {"factor": 0.1}),
            (kornia.enhance.adjust_gamma, {"gamma": 0.1}),
            (kornia.enhance.adjust_gamma, {"gamma": 1.0, "gain": 0.1}),
            (kornia.enhance.solarize, {"thresholds": 0.1}),
            (kornia.enhance.solarize, {"thresholds": 0.5, "additions": 0.1}),
        ],
    )
    def test_float_matches_image_dtype_tensor(self, device, dtype, operation, kwargs):
        image = torch.tensor([0.05, 0.1], device=device, dtype=dtype).repeat(1, 3, 1, 1)
        tensors = {key: image.new_tensor(value) for key, value in kwargs.items()}
        self.assert_close(operation(image, **kwargs), operation(image, **tensors), rtol=0, atol=0)


class TestInvert(BaseTester):
    def test_smoke(self, device, dtype):
        img = torch.rand(1, 3, 4, 4, device=device, dtype=dtype)
        assert kornia.enhance.invert(img) is not None

    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 4, 3, 3), (1, 3, 2, 1, 1)])
    def test_cardinality(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.invert(img, torch.tensor(1.0))
        assert out.shape == shape

    def test_default_max_val_keeps_0d_shape_6663(self, device, dtype):
        # The default max_val used to be (1,), which turned a 0-d input into shape (1,).
        img = torch.tensor(0.3, device=device, dtype=dtype)
        out = kornia.enhance.invert(img)
        assert out.shape == torch.Size([])
        self.assert_close(out, 1.0 - img)
        assert kornia.enhance.Invert()(img).shape == torch.Size([])

    def test_max_val_1(self, device, dtype):
        img = torch.ones(1, 3, 4, 4, device=device, dtype=dtype)
        out = kornia.enhance.invert(img, torch.tensor(1.0))
        self.assert_close(out, torch.zeros_like(out))

    def test_max_val_255(self, device, dtype):
        img = 255.0 * torch.ones(1, 3, 4, 4, device=device, dtype=dtype)
        out = kornia.enhance.invert(img, torch.tensor(255.0))
        self.assert_close(out, torch.zeros_like(out))

    def test_gradcheck(self, device):
        B, C, H, W = 1, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=torch.float64, requires_grad=True)
        max_val = torch.tensor(1.0, device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(kornia.enhance.invert, (img, max_val))

    @requires_torchscript
    def test_jit(self, device, dtype):
        B, C, H, W = 2, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=dtype)
        op = kornia.enhance.invert
        op_jit = torch.jit.script(op)
        self.assert_close(op(img), op_jit(img))

    def test_module(self, device, dtype):
        B, C, H, W = 2, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=dtype)
        op = kornia.enhance.invert
        op_mod = kornia.enhance.Invert()
        self.assert_close(op(img), op_mod(img))

    def test_exception_names_the_argument_type(self):
        with pytest.raises(AssertionError, match="Got: <class 'list'>"):
            kornia.enhance.invert([1])


class TestAdjustSaturation(BaseTester):
    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_saturation(img, 1.0)
        assert out.shape == shape

    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality_with_gray_subtraction(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_saturation_with_gray_subtraction(img, 1.0)
        assert out.shape == shape

    def test_saturation_one(self, device, dtype):
        data = torch.tensor(
            [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = data.clone()

        f = kornia.enhance.AdjustSaturation(1.0)
        self.assert_close(f(data), expected)

    def test_saturation_with_gray_subtraction_one(self, device, dtype):
        data = torch.tensor(
            [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = data.clone()

        f = kornia.enhance.AdjustSaturationWithGraySubtraction(1.0)
        self.assert_close(f(data), expected)

    def test_saturation_one_batch(self, device, dtype):
        data = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = data
        f = kornia.enhance.AdjustSaturation(torch.ones(2))
        self.assert_close(f(data), expected)

    def test_saturation_matches_hsv_reference_per_batch_factor(self, device, dtype):
        # Keep adjust_saturation's HSV semantics while allowing its implementation to avoid
        # materializing an HSV image. The values avoid hue-sector boundaries, where equivalent
        # formulas can legitimately differ by a small floating-point rounding error.
        image = torch.tensor(
            [
                [[[0.2, 0.4]], [[0.8, 0.7]], [[0.5, 0.1]]],
                [[[0.9, 0.3]], [[0.2, 0.8]], [[0.6, 0.5]]],
            ],
            device=device,
            dtype=dtype,
        )
        factor = torch.tensor([0.0, 1.5], device=device, dtype=dtype)

        hsv = kornia.color.rgb_to_hsv(image)
        expected_hsv = hsv.clone()
        expected_hsv[:, 1:2] = (hsv[:, 1:2] * factor[:, None, None, None]).clamp(0, 1)
        expected = kornia.color.hsv_to_rgb(expected_hsv)

        self.assert_close(kornia.enhance.adjust_saturation(image, factor), expected, low_tolerance=True)

    def test_zero_delta_gradient_is_finite(self, device, dtype):
        image = torch.tensor([0.0, 0.5], device=device, dtype=dtype).view(2, 1, 1, 1).expand(2, 3, 2, 2).clone()
        image.requires_grad_()
        result = kornia.enhance.adjust_saturation(image, 1.5)
        (gradient,) = torch.autograd.grad(result.sum(), image)
        assert torch.isfinite(result).all()
        assert torch.isfinite(gradient).all()

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("dtype", [torch.uint8, torch.int32])
    def test_integer_input_matches_hsv_reference(self, dtype):
        image = torch.tensor([1, 0, 0], dtype=dtype).view(1, 3, 1, 1)
        expected = kornia.color.hsv_to_rgb(kornia.enhance.adjust_saturation_raw(kornia.color.rgb_to_hsv(image), 0.5))
        self.assert_close(kornia.enhance.adjust_saturation(image, 0.5), expected)

    def test_per_channel_factor_raises(self, device, dtype):
        image = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        with pytest.raises(ValueError):
            kornia.enhance.adjust_saturation(image, torch.ones(2, 3, device=device, dtype=dtype))

    @pytest.mark.device_agnostic
    def test_tied_extrema_use_symmetric_subgradient(self):
        image = torch.tensor([0.8, 0.8, 0.2], dtype=torch.float64).view(1, 3, 1, 1).requires_grad_()
        result = kornia.enhance.adjust_saturation(image, 0.5)
        (gradient,) = torch.autograd.grad(result.sum(), image)
        self.assert_close(gradient.flatten(), torch.tensor([1.25, 1.25, 0.5], dtype=torch.float64))

    def test_saturation_with_gray_subtraction_one_batch(self, device, dtype):
        data = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = data
        f = kornia.enhance.AdjustSaturationWithGraySubtraction(torch.ones(2))
        self.assert_close(f(data), expected)

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_saturation, (img, 2.0))

    def test_gradcheck_factor(self, device):
        img = torch.rand(2, 3, 2, 3, device=device, dtype=torch.float64)
        factor = torch.tensor([0.8, 1.2], device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_saturation, (img, factor))

    def test_gradcheck_with_gray_subtraction(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_saturation_with_gray_subtraction, (img, 2.0))

    @pytest.mark.applies_to(
        dtypes=("float16", "bfloat16"), reason="only float16 and bfloat16 images are adjusted in float32"
    )
    @pytest.mark.parametrize("factor", [0.0, 1.0, 1.7])
    def test_half_is_the_rounded_float32_result(self, device, dtype, factor):
        # float16 and bfloat16 images are adjusted in float32 and rounded once. The half-precision arithmetic it
        # replaces was up to 7 eps off the float32 result (1.4 eps for the direct formula run in half precision).
        img = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dtype)
        out = kornia.enhance.adjust_saturation(img, factor)
        assert out.dtype == dtype
        assert torch.equal(out, kornia.enhance.adjust_saturation(img.float(), factor).to(dtype))


class TestAdjustHue(BaseTester):
    def test_black_pixels(self, device, dtype):
        data = torch.tensor([0.75, 0.5, 0.25], device=device, dtype=dtype).view(1, 3, 1, 1).repeat(1, 1, 2, 2)
        data[..., 0, 0] = 0.0
        data.requires_grad_()

        result = kornia.enhance.adjust_hue(data, 0.1)
        assert torch.isfinite(result).all()
        self.assert_close(result[..., 0, 0], torch.zeros_like(result[..., 0, 0]))
        (gradient,) = torch.autograd.grad(result.sum(), data)
        assert torch.isfinite(gradient).all()

    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_hue(img, 3.141516)
        assert out.shape == shape

    def test_hue_one(self, device, dtype):
        data = torch.tensor(
            [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = data.clone()

        f = kornia.enhance.AdjustHue(0.0)
        self.assert_close(f(data), expected)

    def test_hue_one_batch(self, device, dtype):
        data = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = data
        f = kornia.enhance.AdjustHue(torch.tensor([0, 0]))
        self.assert_close(f(data), expected)

    def test_hue_flip_batch(self, device, dtype):
        data = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        pi_t = torch.tensor([-pi, pi], device=device, dtype=dtype)
        f = kornia.enhance.AdjustHue(pi_t)

        result = f(data)
        self.assert_close(result, result.flip(0))

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_hue, (img, 2.0))

    def test_hue_raw_wraps_negative_sum_5326(self, device, dtype):
        data = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]], [[[0.0, 0.0]]]], device=device, dtype=dtype).view(
            1, 3, 1, 2
        )

        hsv = kornia.color.rgb_to_hsv(data)
        out = kornia.enhance.adjust_hue_raw(hsv, -0.5)

        self.assert_close(out[:, 0], torch.remainder(hsv[:, 0] - 0.5, 2 * pi))
        assert (out[:, 0] >= 0).all()

    def test_hue_raw_wrap_never_returns_the_period_5326(self, device, dtype):
        # 0 - eps / 16 is below 0, but 2π - eps / 16 rounds to 2π in this dtype; the wrapped hue must be 0, not 2π.
        hsv = torch.tensor([0.0, 0.5, 0.5], device=device, dtype=dtype).view(1, 3, 1, 1)
        factor = torch.tensor(-torch.finfo(dtype).eps / 16, device=device, dtype=dtype)
        hue = kornia.enhance.adjust_hue_raw(hsv, factor)[0, 0, 0, 0]
        assert hue.item() == 0.0

    @pytest.mark.parametrize(
        "op",
        [kornia.enhance.adjust_hue, kornia.enhance.adjust_hue_raw, lambda x, f: kornia.enhance.AdjustHue(f)(x)],
        ids=["adjust_hue", "adjust_hue_raw", "AdjustHue"],
    )
    @pytest.mark.parametrize("factor", [-3, 0, 1, 5])
    def test_int_factor_matches_float_6663(self, device, dtype, op, factor):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        out = op(img, factor)
        assert out.dtype == dtype
        assert out.device.type == img.device.type
        self.assert_close(out, op(img, float(factor)))

    @pytest.mark.parametrize("op", [kornia.enhance.adjust_hue, kornia.enhance.adjust_hue_raw])
    @pytest.mark.parametrize("factor", [True, "1"])
    def test_exception_factor_type_6663(self, device, dtype, op, factor):
        img = torch.rand(1, 3, 4, 4, device=device, dtype=dtype)
        with pytest.raises(BaseError, match=r"an int, a float or a torch\.Tensor") as errinfo:
            op(img, factor)
        assert "PI" not in str(errinfo.value)

    @pytest.mark.applies_to(
        dtypes=("float16", "bfloat16"), reason="only float16 and bfloat16 images are shifted in float32"
    )
    @pytest.mark.parametrize("factor", [0.0, 0.3, -2.5])
    def test_half_is_the_rounded_float32_result(self, device, dtype, factor):
        # float16 and bfloat16 images are shifted in float32 and rounded once. The half-precision HSV round trip it
        # replaces was up to 7.5 eps off the float32 result, even for a zero shift.
        img = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dtype)
        out = kornia.enhance.adjust_hue(img, factor)
        assert out.dtype == dtype
        assert torch.equal(out, kornia.enhance.adjust_hue(img.float(), factor).to(dtype))


class TestAdjustGamma(BaseTester):
    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_gamma(img, 1.0)
        assert out.shape == shape

    @pytest.mark.parametrize("gamma,gain", [(0.1, 0.1234567), (0.5, 0.9), (2.0, 1.0), (1e-50, 1e-50)])
    def test_scalar_and_tensor_parameters(self, device, dtype, gamma, gain):
        image = torch.linspace(0, 1, 33, device=device, dtype=dtype).reshape(1, 3, 11)
        expected = kornia.enhance.adjust_gamma(image, image.new_tensor([gamma]), image.new_tensor([gain]))
        self.assert_close(kornia.enhance.adjust_gamma(image, gamma, gain), expected)

    def test_float64_cpu_parameters(self, device, dtype):
        # Gamma and gain are cast before they cross to the image's device: a float64 CPU tensor moved first does not
        # fit on MPS, which has no float64.
        image = torch.linspace(0, 1, 33, device=device, dtype=dtype).reshape(1, 3, 11).expand(2, 3, 11)
        gamma = torch.tensor([2.0, 0.5], dtype=torch.float64)
        gain = torch.tensor([1.0, 0.8], dtype=torch.float64)
        expected = kornia.enhance.adjust_gamma(image, gamma.to(dtype).to(device), gain.to(dtype).to(device))
        self.assert_close(kornia.enhance.adjust_gamma(image, gamma, gain), expected, rtol=0, atol=0)

    @pytest.mark.applies_to(
        when=lambda p: p["dtype_name"] != "float64", reason="The negative value is representable in float64"
    )
    @pytest.mark.parametrize("parameter", ["gamma", "gain"])
    def test_negative_scalar_rounds_to_zero(self, device, dtype, parameter):
        image = torch.full((1, 2, 2), 0.5, device=device, dtype=dtype)
        kwargs = {"gamma": 1.0, "gain": 1.0, parameter: -1e-50}
        expected = kornia.enhance.adjust_gamma(image, **{**kwargs, parameter: 0.0})
        self.assert_close(kornia.enhance.adjust_gamma(image, **kwargs), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("gamma", [1e-50, 0.99999999, 1.00000001, 1.99999999])
    def test_rounded_scalar_exponent_at_zero(self, device, gamma):
        image = torch.tensor([0.0, 0.5, 1.0], device=device, dtype=torch.float32, requires_grad=True)
        expected = kornia.enhance.adjust_gamma(image, image.new_tensor([gamma]))
        actual = kornia.enhance.adjust_gamma(image, gamma)
        # MPS scalar/tensor power kernels can round nonzero pixels differently.
        self.assert_close(actual, expected)
        self.assert_close(actual[0], expected[0], rtol=0, atol=0)
        actual_grad = torch.autograd.grad(actual.sum(), image)[0]
        expected_grad = torch.autograd.grad(expected.sum(), image)[0]
        self.assert_close(actual_grad, expected_grad)
        self.assert_close(actual_grad[0], expected_grad[0], rtol=0, atol=0)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("value", [-0.1, float("nan")])
    @pytest.mark.parametrize("parameter", ["gamma", "gain"])
    def test_invalid_scalar_parameters(self, parameter, value):
        image = torch.ones(1, 1, 2, 2)
        with pytest.raises(RuntimeError, match="must be non-negative"):
            kornia.enhance.adjust_gamma(image, **{"gamma": 1.0, "gain": 1.0, parameter: value})

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64 gradcheck")
    def test_tensor_parameter_gradients(self, device):
        image = torch.full((2, 1, 2, 2), 0.4, device=device, dtype=torch.float64, requires_grad=True)
        gamma = torch.tensor([0.8, 1.2], device=device, dtype=torch.float64, requires_grad=True)
        gain = torch.tensor([0.7, 0.9], device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(kornia.enhance.adjust_gamma, (image, gamma, gain))

    @pytest.mark.parametrize("gamma", [0.0, 0.25, 0.5, 0.9, 2.0])
    @pytest.mark.parametrize("scalar", [True, False])
    def test_black_pixel_gradient(self, device, dtype, gamma, scalar):
        # For 0 < gamma < 1, x ** gamma has an infinite derivative at x = 0; the gradient there is 0, as for the other
        # exponents. x = 1 lands on the output clamp's bound and keeps the derivative of the power.
        image = torch.tensor([0.0, 0.25, 0.5, 1.0], device=device, dtype=dtype).reshape(1, 1, 4).requires_grad_()
        param = gamma if scalar else torch.tensor([gamma], device=device, dtype=dtype)
        out = kornia.enhance.adjust_gamma(image, param)
        (grad,) = torch.autograd.grad(out.sum(), image)
        # in the image dtype, as adjust_gamma rounds the exponent
        exponent = torch.tensor(gamma, device=device, dtype=dtype)
        expected = image.detach().pow(exponent)
        expected_grad = exponent * image.detach().pow(exponent - 1)
        expected_grad[..., 0] = 0.0
        self.assert_close(out, expected)
        assert torch.isfinite(grad).all()
        self.assert_close(grad, expected_grad)

    @pytest.mark.parametrize("scalar", [True, False])
    @pytest.mark.parametrize("forward_mode", ["jvp", "dual"])
    @pytest.mark.parametrize("grad_enabled", [False, True])
    def test_black_pixel_tangent(self, device, dtype, scalar, forward_mode, grad_enabled):
        # Forward mode meets the same infinite derivative; the output clamp no longer hides it on any torch version.
        image = torch.tensor([0.0, 0.25, 0.5, 1.0], device=device, dtype=dtype).reshape(1, 1, 4)
        tangent = torch.ones_like(image)
        param = 0.5 if scalar else torch.tensor([0.5], device=device, dtype=dtype)
        with torch.set_grad_enabled(grad_enabled):
            if forward_mode == "jvp":
                _, actual = torch.func.jvp(lambda x: kornia.enhance.adjust_gamma(x, param), (image,), (tangent,))
            else:
                with torch.autograd.forward_ad.dual_level():
                    dual = torch.autograd.forward_ad.make_dual(image, tangent)
                    actual = torch.autograd.forward_ad.unpack_dual(kornia.enhance.adjust_gamma(dual, param)).tangent
        expected = image.new_tensor([0.0, 1.0, 0.5**0.5, 0.5]).reshape(1, 1, 4)
        self.assert_close(actual, expected)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_scalar_export(self, device, dtype):
        image = torch.full((1, 2, 2), 0.4, device=device, dtype=dtype)
        module = kornia.enhance.AdjustGamma(0.7, 0.9)
        exported = torch.export.export(module, (image,), strict=True).module()
        self.assert_close(exported(image), module(image))

    @requires_torchscript
    def test_scalar_jit(self, device, dtype):
        image = torch.full((1, 2, 2), 0.4, device=device, dtype=dtype)
        module = kornia.enhance.AdjustGamma(0.7, 0.9)
        scripted = torch.jit.script(module)
        self.assert_close(scripted(image), module(image))

    def test_gamma_zero(self, device, dtype):
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.ones_like(data)

        f = kornia.enhance.AdjustGamma(0.0)
        self.assert_close(f(data), expected)

    def test_gamma_one(self, device, dtype):
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = data.clone()

        f = kornia.enhance.AdjustGamma(1.0)
        self.assert_close(f(data), expected)

    def test_gamma_one_gain_two(self, device, dtype):
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]]], device=device, dtype=dtype
        )  # 3x2x2

        f = kornia.enhance.AdjustGamma(1.0, 2.0)
        self.assert_close(f(data), expected)

    def test_gamma_two(self, device, dtype):
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.25, 0.25], [0.25, 0.25]], [[0.0625, 0.0625], [0.0625, 0.0625]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        f = kornia.enhance.AdjustGamma(2.0)
        self.assert_close(f(data), expected)

    def test_gamma_two_batch(self, device, dtype):
        data = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.25, 0.25], [0.25, 0.25]], [[0.0625, 0.0625], [0.0625, 0.0625]]],
                [[[1.0, 1.0], [1.0, 1.0]], [[0.25, 0.25], [0.25, 0.25]], [[0.0625, 0.0625], [0.0625, 0.0625]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        p1 = torch.tensor([2.0, 2.0], device=device, dtype=dtype)
        p2 = torch.ones(2, device=device, dtype=dtype)

        f = kornia.enhance.AdjustGamma(p1, gain=p2)
        self.assert_close(f(data), expected)

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.ones(batch_size, channels, height, width, device=device, dtype=torch.float)
        self.gradcheck(kornia.enhance.adjust_gamma, (img, 1.0, 2.0))

    def test_dynamo(self, device, dtype, torch_optimizer):
        B, C, H, W = 2, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=dtype)
        op = kornia.enhance.adjust_gamma
        op_optimized = torch_optimizer(op)
        self.assert_close(op(img, 1.5), op_optimized(img, 1.5))


class TestAdjustContrast(BaseTester):
    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_contrast(img, 0.5)
        assert out.shape == shape

    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality_with_mean_subtraction(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_contrast_with_mean_subtraction(img, 0.5)
        assert out.shape == shape

    @pytest.mark.parametrize("factor", [0.5, (1,)])
    def test_two_dimensional_image_with_mean_subtraction_6645(self, device, dtype, factor):
        image = torch.tensor([[0.0, 1.0], [0.5, 0.5]], device=device, dtype=dtype)
        if factor == (1,):
            factor = torch.tensor([0.5], device=device, dtype=dtype)
        # One gray plane with mean 0.5: image * 0.5 + 0.5 * (1 - 0.5).
        expected = torch.tensor([[0.25, 0.75], [0.5, 0.5]], device=device, dtype=dtype)

        actual = kornia.enhance.adjust_contrast_with_mean_subtraction(image, factor)

        self.assert_close(actual, expected)
        self.assert_close(actual, kornia.enhance.adjust_contrast_with_mean_subtraction(image[None], factor)[0])

    @pytest.mark.parametrize("shape", [(4, 2, 3), (2, 1, 2, 3), (2, 3, 4, 2, 3)])
    def test_non_rgb_mean_with_leading_dimensions(self, device, dtype, shape):
        numel = torch.Size(shape).numel()
        image = torch.arange(numel, device=device, dtype=dtype).reshape(shape) / numel
        factor = torch.linspace(0.25, 0.75, image[..., 0, 0, 0].numel(), device=device, dtype=dtype).reshape(
            image.shape[:-3]
        )
        factor_broadcast = factor.reshape(*factor.shape, 1, 1, 1)
        expected = image * factor_broadcast + image.mean((-3, -2, -1), keepdim=True) * (1 - factor_broadcast)

        actual = kornia.enhance.adjust_contrast_with_mean_subtraction(image, factor)

        assert actual.shape == shape
        self.assert_close(actual, expected)

    def test_factor_zero(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.zeros_like(data)

        f = kornia.enhance.AdjustContrast(0.0)
        self.assert_close(f(data), expected)

    def test_factor_zero_with_mean_subtraction(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.tensor(
            [
                [[0.6210, 0.6210], [0.6210, 0.6210]],
                [[0.6210, 0.6210], [0.6210, 0.6210]],
                [[0.6210, 0.6210], [0.6210, 0.6210]],
            ],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        f = kornia.enhance.AdjustContrastWithMeanSubtraction(0.0)
        self.assert_close(f(data), expected)

    def test_factor_one_acumulative(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = data.clone()

        f = kornia.enhance.AdjustContrast(1.0)
        self.assert_close(f(data), expected)

    @pytest.mark.applies_to(
        devices=("cpu",), reason="the value check raises during the call only on CPU; see test_mps_checks_the_factor"
    )
    def test_negative_factor_errors(self, device, dtype):
        img = torch.rand(1, 3, 4, 4, device=device, dtype=dtype)
        factor = torch.tensor([-0.5], device=device, dtype=dtype)
        with pytest.raises(RuntimeError, match="non-negative"):
            kornia.enhance.adjust_contrast(img, factor)

    @pytest.mark.applies_to(devices=("mps",), reason="pins the MPS behavior")
    def test_mps_checks_the_factor(self, device, dtype):
        # The factor is checked on MPS as well: from torch 2.13 by the asynchronous assert, which raises at the next
        # synchronization, and before, without that kernel, on the host during the call.
        img = torch.rand(1, 3, 4, 4, device=device, dtype=dtype)
        factor = torch.tensor([-0.5], device=device, dtype=dtype)
        if torch_version_ge(2, 13):
            kornia.enhance.adjust_contrast(img, factor)
            with pytest.raises(RuntimeError, match="non-negative"):
                torch.mps.synchronize()
        else:
            with pytest.raises(AsyncCheckError, match="non-negative"):
                kornia.enhance.adjust_contrast(img, factor)

    def test_factor_check_is_skipped_when_checks_are_disabled(self, device, dtype):
        img = torch.rand(1, 3, 4, 4, device=device, dtype=dtype)
        factor = torch.tensor([-0.5], device=device, dtype=dtype)
        were_checks_enabled = are_checks_enabled()
        disable_checks()
        try:
            out = kornia.enhance.adjust_contrast(img, factor, clip_output=False)
        finally:
            if were_checks_enabled:
                enable_checks()
        self.assert_close(out, img * -0.5)

    def test_vmap_over_the_factor(self, device, dtype):
        # vmap has no batching rule for the value assert, which is skipped under functorch transforms.
        img = torch.rand(3, 4, 4, device=device, dtype=dtype)
        factors = torch.tensor([0.5, 1.0, 1.5], device=device, dtype=dtype)
        out = torch.vmap(lambda factor: kornia.enhance.adjust_contrast(img, factor))(factors)
        expected = torch.stack([kornia.enhance.adjust_contrast(img, factor) for factor in factors])
        self.assert_close(out, expected)

    def test_factor_one_with_mean_subtraction(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = data.clone()

        f = kornia.enhance.AdjustContrastWithMeanSubtraction(1.0)
        self.assert_close(f(data), expected)

    def test_factor_two(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]]], device=device, dtype=dtype
        )  # 3x2x2

        f = kornia.enhance.AdjustContrast(2.0)
        self.assert_close(f(data), expected)

    def test_factor_two_with_mean_subtraction(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        expected = torch.tensor(
            [
                [[1.0000, 1.0000], [1.0000, 1.0000]],
                [[0.3790, 0.3790], [0.3790, 0.3790]],
                [[0.0000, 0.0000], [0.0000, 0.0000]],
            ],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        f = kornia.enhance.AdjustContrastWithMeanSubtraction(2.0)
        self.assert_close(f(data), expected)

    def test_factor_tensor(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],
                [[0.5, 0.5], [0.5, 0.5]],
                [[0.25, 0.25], [0.25, 0.25]],
                [[0.5, 0.5], [0.5, 0.5]],
            ],
            device=device,
            dtype=dtype,
        )  # 4x2x2

        expected = torch.tensor(
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.5, 0.5], [0.5, 0.5]],
                [[0.375, 0.375], [0.375, 0.375]],
                [[1.0, 1.0], [1.0, 1.0]],
            ],
            device=device,
            dtype=dtype,
        )  # 4x2x2

        factor = torch.tensor([0, 1, 1.5, 2], device=device, dtype=dtype)

        f = kornia.enhance.AdjustContrast(factor)
        self.assert_close(f(data), expected)

    def test_factor_tensor_color(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.3, 0.3], [0.3, 0.3]], [[0.6, 0.6], [0.6, 0.6]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.6, 0.6], [0.6, 0.6]], [[1.0, 1.0], [1.0, 1.0]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        factor = torch.tensor([1, 2], device=device, dtype=dtype)

        f = kornia.enhance.AdjustContrast(factor)
        self.assert_close(f(data), expected)

    def test_factor_tensor_color_with_mean_subtraction(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.3, 0.3], [0.3, 0.3]], [[0.6, 0.6], [0.6, 0.6]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.3555, 0.3555], [0.3555, 0.3555]], [[0.9555, 0.9555], [0.9555, 0.9555]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        factor = torch.tensor([1, 2], device=device, dtype=dtype)

        f = kornia.enhance.AdjustContrastWithMeanSubtraction(factor)
        self.assert_close(f(data), expected)

    def test_factor_tensor_shape(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [
                [
                    [[1.0, 1.0, 0.5], [1.0, 1.0, 0.5]],
                    [[0.5, 0.5, 0.25], [0.5, 0.5, 0.25]],
                    [[0.25, 0.25, 0.25], [0.6, 0.6, 0.3]],
                ],
                [
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.25]],
                    [[0.3, 0.3, 0.4], [0.3, 0.3, 0.4]],
                    [[0.6, 0.6, 0.0], [0.3, 0.2, 0.1]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x3

        expected = torch.tensor(
            [
                [
                    [[1.0, 1.0, 0.75], [1.0, 1.0, 0.75]],
                    [[0.75, 0.75, 0.375], [0.75, 0.75, 0.375]],
                    [[0.375, 0.375, 0.375], [0.9, 0.9, 0.45]],
                ],
                [
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.5]],
                    [[0.6, 0.6, 0.8], [0.6, 0.6, 0.8]],
                    [[1.0, 1.0, 0.0], [0.6, 0.4, 0.2]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x3

        factor = torch.tensor([1.5, 2.0], device=device, dtype=dtype)

        f = kornia.enhance.AdjustContrast(factor)
        self.assert_close(f(data), expected)

    def test_factor_tensor_shape_with_mean_subtraction(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [
                [
                    [[1.0, 1.0, 0.5], [1.0, 1.0, 0.5]],
                    [[0.5, 0.5, 0.25], [0.5, 0.5, 0.25]],
                    [[0.25, 0.25, 0.25], [0.6, 0.6, 0.3]],
                ],
                [
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.25]],
                    [[0.3, 0.3, 0.4], [0.3, 0.3, 0.4]],
                    [[0.6, 0.6, 0.0], [0.3, 0.2, 0.1]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x3

        expected = torch.tensor(
            [
                [
                    [[1.0000, 1.0000, 0.4818], [1.0000, 1.0000, 0.4818]],
                    [[0.4818, 0.4818, 0.1068], [0.4818, 0.4818, 0.1068]],
                    [[0.1068, 0.1068, 0.1068], [0.6318, 0.6318, 0.1818]],
                ],
                [
                    [[0.0000, 0.0000, 1.0000], [0.0000, 0.0000, 0.2079]],
                    [[0.3079, 0.3079, 0.5079], [0.3079, 0.3079, 0.5079]],
                    [[0.9079, 0.9079, 0.0000], [0.3079, 0.1079, 0.0000]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x3

        factor = torch.tensor([1.5, 2.0], device=device, dtype=dtype)

        f = kornia.enhance.AdjustContrastWithMeanSubtraction(factor)

        self.assert_close(f(data), expected, low_tolerance=True)

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_contrast, (img, 2.0))

    def test_gradcheck_with_mean_subtraction(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_contrast_with_mean_subtraction, (img, 2.0))

    # Regression for #4806: every channel count must use each image's own mean.
    @pytest.mark.parametrize("channels", [1, 3, 4])
    def test_mean_subtraction_is_batch_independent_4806(self, device, dtype, channels):
        bright = torch.full((1, channels, 2, 2), 0.8, device=device, dtype=dtype)
        dark = torch.full((1, channels, 2, 2), 0.2, device=device, dtype=dtype)
        factor = torch.tensor([0.5, 0.5], device=device, dtype=dtype)
        alone = kornia.enhance.adjust_contrast_with_mean_subtraction(dark, factor[:1])
        batched = kornia.enhance.adjust_contrast_with_mean_subtraction(torch.cat([bright, dark]), factor)[1:]
        self.assert_close(alone, dark)
        self.assert_close(batched, alone)

    def test_dynamo(self, device, dtype, torch_optimizer):
        B, C, H, W = 2, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=dtype)
        op = kornia.enhance.adjust_contrast
        op_optimized = torch_optimizer(op)
        self.assert_close(op(img, 1.5), op_optimized(img, 1.5))


class TestAdjustBrightness(BaseTester):
    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 3, 3), (4, 3, 3, 1, 1)])
    def test_cardinality(self, device, dtype, shape):
        img = torch.rand(shape, device=device, dtype=dtype)
        out = kornia.enhance.adjust_brightness(img, 1.0)
        assert out.shape == shape

    def test_factor_zero(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
            device=device,
            dtype=dtype,
        )  # 3x2x2

        f = kornia.enhance.AdjustBrightness(0.0)
        self.assert_close(f(data), data)

    def test_factor_saturat(self, device, dtype):
        # prepare input data
        data = 0.5 * torch.ones(1, 4, 3, 2, device=device, dtype=dtype)
        ones = torch.ones_like(data)

        f = kornia.enhance.AdjustBrightness(0.6)
        self.assert_close(f(data), ones)

    @pytest.mark.parametrize("channels", [1, 4, 5])
    def test_factor_tensor(self, device, dtype, channels):
        # prepare input data
        data = torch.ones(channels, 2, 3, device=device, dtype=dtype)  # Cx2x3
        factor = torch.arange(0, 1, channels, device=device, dtype=dtype)
        out = kornia.enhance.adjust_brightness(data, factor)
        assert out.shape == (channels, 2, 3)

    def test_factor_tensor_color_accumulative(self, device, dtype):
        # prepare input data
        data = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.3, 0.3], [0.3, 0.3]], [[0.6, 0.6], [0.6, 0.6]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = torch.tensor(
            [
                [
                    [[0.2500, 0.2500], [0.2500, 0.2500]],
                    [[0.1250, 0.1250], [0.1250, 0.1250]],
                    [[0.0625, 0.0625], [0.0625, 0.0625]],
                ],
                [
                    [[0.0000, 0.0000], [0.0000, 0.0000]],
                    [[0.0300, 0.0300], [0.0300, 0.0300]],
                    [[0.0600, 0.0600], [0.0600, 0.0600]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        factor = torch.tensor([0.25, 0.1], device=device, dtype=dtype)

        f = kornia.enhance.AdjustBrightnessAccumulative(factor)
        self.assert_close(f(data), expected)

    def test_gradcheck_additive(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_brightness, (img, 1.0))

    def test_gradcheck_accumulative(self, device):
        batch_size, channels, height, width = 2, 3, 4, 5
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_brightness_accumulative, (img, 2.0))

    def test_accumulative_identity_factor_clamps_by_default(self, device, dtype):
        # The multiplicative identity 1 still clamps into [0, 1] unless clip_output=False, and the module
        # form always clamps.
        values = torch.tensor([-0.5, 0.5, 2.0], device=device, dtype=dtype).reshape(1, 3, 1, 1)
        expected = values.clamp(0.0, 1.0)
        self.assert_close(kornia.enhance.adjust_brightness_accumulative(values, 1.0), expected)
        self.assert_close(kornia.enhance.AdjustBrightnessAccumulative(1.0)(values), expected)
        self.assert_close(kornia.enhance.adjust_brightness_accumulative(values, 1.0, clip_output=False), values)
        self.assert_close(kornia.enhance.adjust_brightness_accumulative(values, 0.0), torch.zeros_like(values))


class TestAdjustSigmoid(BaseTester):
    @pytest.mark.parametrize("half_dtype", [torch.float16])
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("scripted", [False, pytest.param(True, marks=requires_torchscript)])
    def test_half_default_mean_loss_derivatives(self, device, half_dtype, inv, scripted):
        image = torch.zeros(1, 1, 256, 256, device=device, dtype=half_dtype, requires_grad=True)
        op = kornia.enhance.AdjustSigmoid(gain=10.0, inv=inv)
        if scripted:
            op = torch.jit.script(op)
        # The mean supplies a small backward seed: half reciprocal backward underflows even though exp(5) is finite.
        for _ in range(2 if scripted else 1):
            loss = op(image).float().mean()
            (gradient,) = torch.autograd.grad(loss, image, create_graph=True)
            (second,) = torch.autograd.grad(gradient, image, torch.ones_like(gradient))

        tail = exp(-5.0)
        scale = (-1.0 if inv else 1.0) / image.numel()
        expected_gradient = scale * 10.0 * tail / (1 + tail) ** 2
        expected_second = scale * 100.0 * tail * (1 - tail) / (1 + tail) ** 3
        self.assert_close(gradient, torch.full_like(image, expected_gradient), rtol=0, atol=0)
        self.assert_close(second, torch.full_like(image, expected_second), rtol=0, atol=0)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    @pytest.mark.parametrize(
        "gain,cutoff", [(34.0, 0.5), (40.0, 0.5), (40.0, 0.3), (60.0, 0.5), (100.0, 0.5), (200.0, 0.5)]
    )
    @pytest.mark.parametrize("gain_sign", [1.0, -1.0])
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("scripted", [False, pytest.param(True, marks=requires_torchscript)])
    def test_half_high_gain_grid_derivatives(self, device, half_dtype, gain, cutoff, gain_sign, inv, scripted):
        # Use the actual half-rounded inputs in the independent Python-double reference.
        values = torch.linspace(0, 1, 1001, dtype=half_dtype).tolist()
        image = torch.tensor(values, device=device, dtype=half_dtype).view(1, 1, 1, -1).requires_grad_()
        gain *= gain_sign
        op = kornia.enhance.AdjustSigmoid(cutoff=cutoff, gain=gain, inv=inv)
        if scripted:
            op = torch.jit.script(op)
        # Also exercise TorchScript's optimized backward after its profiling run.
        for _ in range(2 if scripted else 1):
            actual = op(image)
            (gradient,) = torch.autograd.grad(actual, image, torch.ones_like(actual), create_graph=True)
            (second,) = torch.autograd.grad(gradient, image, torch.ones_like(gradient))

        logits = [gain * (x - cutoff) for x in values]
        tails = [exp(-abs(z)) for z in logits]
        sign = -1.0 if inv else 1.0
        expected_gradient = image.new_tensor([sign * gain * t / (1 + t) ** 2 for t in tails]).view_as(image)
        expected_second = image.new_tensor(
            [sign * (-1.0 if z > 0 else 1.0) * gain**2 * t * (1 - t) / (1 + t) ** 3 for z, t in zip(logits, tails)]
        ).view_as(image)
        assert actual.dtype == image.dtype
        assert actual.device == image.device
        assert actual.shape == image.shape
        assert torch.isfinite(actual).all()
        # Allow half rounding, including one subnormal step, but do not lose representable derivatives.
        for result, expected in [(gradient, expected_gradient), (second, expected_second)]:
            assert torch.isfinite(result).all()
            assert (result[expected != 0] != 0).all()
            self.assert_close(result, expected, rtol=2e-3, atol=2**-24)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    @pytest.mark.parametrize("gain", [200.0, -200.0])
    @pytest.mark.parametrize("inv", [False, True])
    def test_half_outside_range_derivatives(self, device, half_dtype, gain, inv):
        # These saturated pixels should have zero derivatives, not exp overflow followed by 0 * inf.
        image = torch.tensor([-65504.0, -20.0, 21.0, 65504.0], device=device, dtype=half_dtype).requires_grad_()
        actual = kornia.enhance.adjust_sigmoid(image, gain=gain, inv=inv)
        (gradient,) = torch.autograd.grad(actual, image, torch.ones_like(actual), create_graph=True)
        (second,) = torch.autograd.grad(gradient, image, torch.ones_like(gradient))
        assert torch.isfinite(actual).all()
        self.assert_close(gradient, torch.zeros_like(image), rtol=0, atol=0)
        self.assert_close(second, torch.zeros_like(image), rtol=0, atol=0)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("gain", [23.0, -23.0, 30.0, -30.0, 32.0, -32.0])
    def test_half_high_gain_second_derivative(self, device, half_dtype, gain, inv):
        values = [0.0, 0.25, 0.5, 0.75, 1.0]
        image = torch.tensor(values, device=device, dtype=half_dtype).view(1, 1, 1, 5).requires_grad_()
        actual = kornia.enhance.AdjustSigmoid(gain=gain, inv=inv)(image)
        (gradient,) = torch.autograd.grad(actual, image, torch.ones_like(actual), create_graph=True)
        (second,) = torch.autograd.grad(gradient, image, torch.ones_like(gradient))

        # Evaluate the analytic derivatives through the small tail, avoiding cancellation in 1 - sigmoid.
        logits = [gain * (x - 0.5) for x in values]
        tails = [exp(-abs(z)) for z in logits]
        sign = -1.0 if inv else 1.0
        expected_gradient = [sign * gain * t / (1 + t) ** 2 for t in tails]
        expected_second = [
            sign * (-1.0 if z > 0 else 1.0) * gain**2 * t * (1 - t) / (1 + t) ** 3 for z, t in zip(logits, tails)
        ]
        self.assert_close(gradient, image.new_tensor(expected_gradient).view_as(image), rtol=0, atol=0)
        self.assert_close(second, image.new_tensor(expected_second).view_as(image), rtol=0, atol=0)

    @pytest.mark.parametrize("half_dtype", [torch.bfloat16])
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("value,cutoff,gain", [(-7.90625, 0.75, 10.0), (-3.53125, 0.7578125, 20.0)])
    def test_bfloat16_outside_range_second_derivative(self, device, half_dtype, value, cutoff, gain, inv):
        # Promoting bfloat16 here can overflow double-backward intermediates that were finite before.
        image = torch.tensor([value], device=device, dtype=half_dtype).view(1, 1, 1, 1).requires_grad_()
        actual = kornia.enhance.adjust_sigmoid(image, cutoff=cutoff, gain=gain, inv=inv)
        (gradient,) = torch.autograd.grad(actual, image, torch.ones_like(actual), create_graph=True)
        (second,) = torch.autograd.grad(gradient, image, torch.ones_like(gradient))
        assert torch.isfinite(actual).all()
        assert torch.isfinite(gradient).all()
        assert torch.isfinite(second).all()

    @pytest.mark.parametrize("test_dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("gain", [180.0, -180.0, 200.0, -200.0])
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("scripted", [False, pytest.param(True, marks=requires_torchscript)])
    def test_float32_bfloat16_high_gain_derivatives(self, device, test_dtype, gain, inv, scripted):
        # At large gain, 1 / (1 + exp(...)) overflows exp in float32/bfloat16 and yields NaN gradients (inf / inf).
        # Include samples near the cutoff and moderate tails so nonzero first and second derivatives are exercised,
        # alongside endpoints (0.0, 1.0) and out-of-range pixels (-20.0, 21.0) that guard against overflow.
        step = 1.0 / abs(gain)
        raw = [
            -20.0,
            0.0,
            0.5 - 20.0 * step,
            0.5 - 10.0 * step,
            0.5 - step,
            0.5,
            0.5 + step,
            0.5 + 10.0 * step,
            0.5 + 20.0 * step,
            1.0,
            21.0,
        ]
        image = torch.tensor(raw, device=device, dtype=test_dtype).view(1, 1, 1, -1).requires_grad_()
        # Use the actual rounded input values in the independent Python-double reference.
        values = image.detach().squeeze().tolist()
        op = kornia.enhance.AdjustSigmoid(cutoff=0.5, gain=gain, inv=inv)
        if scripted:
            op = torch.jit.script(op)
        for _ in range(2 if scripted else 1):
            actual = op(image)
            (gradient,) = torch.autograd.grad(actual, image, torch.ones_like(actual), create_graph=True)
            (second,) = torch.autograd.grad(gradient, image, torch.ones_like(gradient))

        sign = -1.0 if inv else 1.0
        logits = [gain * (x - 0.5) for x in values]
        tails = [exp(-abs(z)) for z in logits]
        expected_gradient = image.new_tensor([sign * gain * t / (1 + t) ** 2 for t in tails]).view_as(image)
        expected_second = image.new_tensor(
            [sign * (-1.0 if z > 0 else 1.0) * gain**2 * t * (1 - t) / (1 + t) ** 3 for z, t in zip(logits, tails)]
        ).view_as(image)
        assert actual.dtype == test_dtype
        assert actual.device == image.device
        assert actual.shape == image.shape
        assert torch.isfinite(actual).all()
        rtol = 0.08 if test_dtype == torch.bfloat16 else 1e-5
        for result, expected in [(gradient, expected_gradient), (second, expected_second)]:
            assert torch.isfinite(result).all()
            # Near-cutoff and moderate-tail samples: require nonzero representable derivatives with no atol masking.
            active_result = result[..., 2:-2]
            active_expected = expected[..., 2:-2]
            assert (active_result[active_expected != 0] != 0).all()
            self.assert_close(active_result, active_expected, rtol=rtol, atol=0)
            # Saturated endpoints (0.0, 1.0): sigmoid(-90) flushes to 0 on CPU or stays subnormal on other backends.
            self.assert_close(result[..., [1, -2]], expected[..., [1, -2]], rtol=rtol, atol=1e-34)
            # Far out-of-range pixels (-20.0, 21.0): exact zeros, not NaN from exp overflow.
            self.assert_close(result[..., [0, -1]], torch.zeros_like(result[..., [0, -1]]), rtol=0, atol=0)

    @pytest.mark.parametrize("inv", [False, True])
    def test_broadcast_tensor_parameters_keep_gradients_and_dtype(self, device, dtype, inv):
        image = torch.tensor([0.25, 0.5, 0.75], device=device, dtype=dtype).view(1, 1, 1, 3).requires_grad_()
        cutoff = torch.tensor([0.5, 0.5, 0.5], device=device, dtype=torch.float32, requires_grad=True)
        gain = torch.tensor([30.0, -30.0, 10.0], device=device, dtype=torch.float32, requires_grad=True)
        actual = kornia.enhance.adjust_sigmoid(image, cutoff=cutoff, gain=gain, inv=inv)
        image_grad, cutoff_grad, gain_grad = torch.autograd.grad(actual, (image, cutoff, gain), torch.ones_like(actual))
        assert actual.dtype == torch.promote_types(dtype, torch.float32)
        assert actual.shape == image.shape
        assert actual.device == image.device
        # All values are exactly representable, so the reference does not inherit image rounding error.
        tails = [exp(-7.5), 1.0, exp(-2.5)]
        sign = -1.0 if inv else 1.0
        slopes = [sign * t / (1 + t) ** 2 for t in tails]
        expected_image = [g * s for g, s in zip([30.0, -30.0, 10.0], slopes)]
        self.assert_close(image_grad, image.new_tensor(expected_image).view_as(image), rtol=1e-6, atol=0)
        self.assert_close(cutoff_grad, cutoff.new_tensor([-v for v in expected_image]), rtol=1e-6, atol=0)
        self.assert_close(
            gain_grad, gain.new_tensor([d * s for d, s in zip([-0.25, 0.0, 0.25], slopes)]), rtol=1e-6, atol=0
        )

    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("gain", [0.0, 10.0, 30.0, -30.0])
    def test_bounded_values_and_gradients(self, device, dtype, gain, inv):
        # Dark pixels overflow exp(gain * (cutoff - x)) in float16 at gain=30, although both the
        # sigmoid and its derivative are bounded. Check both tails and the derivative at the cutoff.
        image = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device, dtype=dtype).view(1, 1, 1, 5)
        image.requires_grad_()
        actual = kornia.enhance.AdjustSigmoid(gain=gain, inv=inv)(image)
        (gradient,) = torch.autograd.grad(actual.sum(), image)

        # Independent analytic reference, evaluated in Python double precision, without an optional dependency.
        values = [1.0 / (1.0 + exp(gain * (0.5 - x))) for x in [0.0, 0.25, 0.5, 0.75, 1.0]]
        derivatives = [gain * y * (1.0 - y) * (-1.0 if inv else 1.0) for y in values]
        expected = image.new_tensor([1.0 - y if inv else y for y in values]).view_as(image)
        expected_gradient = image.new_tensor(derivatives).view_as(image)
        assert actual.dtype == image.dtype
        assert actual.device == image.device
        self.assert_close(actual, expected)
        # In particular, both tiny tail derivatives must survive; replacing the expression with a
        # low-precision sigmoid alone rounds the bright tail to 1 and gives it a zero derivative.
        self.assert_close(gradient, expected_gradient, rtol=0.02, atol=1e-7)

    @pytest.mark.parametrize("inv", [False, True])
    def test_gradcheck_high_gain(self, device, inv):
        image = torch.tensor([0.25, 0.5, 0.75], device=device, dtype=torch.float64).view(1, 1, 1, 3)
        self.gradcheck(kornia.enhance.AdjustSigmoid(gain=30.0, inv=inv), (image,))

    @pytest.mark.parametrize("inv", [False, True])
    def test_dynamo_high_gain_backward(self, device, dtype, inv, torch_optimizer):
        image = torch.tensor([0.0, 0.5, 1.0], device=device, dtype=dtype).view(1, 1, 1, 3).requires_grad_()
        op = kornia.enhance.AdjustSigmoid(gain=30.0, inv=inv)
        expected = op(image)
        expected_gradient = torch.autograd.grad(expected.sum(), image)[0]
        actual = torch_optimizer(op, fullgraph=True)(image)
        gradient = torch.autograd.grad(actual.sum(), image)[0]
        self.assert_close(actual, expected)
        self.assert_close(gradient, expected_gradient, rtol=0.02, atol=1e-7)

    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 4, 4)])
    def test_shape_sigmoid(self, shape, device):
        inputs = torch.ones(*shape, device=device)
        f = kornia.enhance.adjust_sigmoid
        assert f(inputs).shape == torch.Size(shape)

    def test_sigmoid(self, device, dtype):
        data = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.3, 0.3], [0.3, 0.3]], [[0.6, 0.6], [0.6, 0.6]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = torch.tensor(
            [
                [
                    [[0.99330715, 0.99330715], [0.99330715, 0.99330715]],
                    [[0.5, 0.5], [0.5, 0.5]],
                    [[0.07585818, 0.07585818], [0.07585818, 0.07585818]],
                ],
                [
                    [[0.00669285, 0.00669285], [0.00669285, 0.00669285]],
                    [[0.11920292, 0.11920292], [0.11920292, 0.11920292]],
                    [[0.73105858, 0.73105858], [0.73105858, 0.73105858]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        f = kornia.enhance.AdjustSigmoid()
        self.assert_close(f(data), expected)

    def test_dynamo(self, device, dtype, torch_optimizer):
        B, C, H, W = 2, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=dtype)
        op = kornia.enhance.adjust_sigmoid
        op_optimized = torch_optimizer(op)
        self.assert_close(op(img), op_optimized(img))

    def test_gradcheck(self, device):
        bs, channels, height, width = 1, 2, 3, 3
        inputs = torch.ones(bs, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_sigmoid, inputs)


class TestAdjustLog(BaseTester):
    @pytest.mark.parametrize("module", [False, True])
    @pytest.mark.parametrize("clip_output", [False, True])
    def test_inverse_dark_pixels_7175(self, device, dtype, module, clip_output):
        # Generated independently with [math.expm1(x * math.log(2)) for x in pixels].
        pixels = [0.0, 2**-16, 2**-12, 2**-8, 0.125, 0.25, 0.5, 1.0]
        expected = [
            0.0,
            1.0576642549720235e-05,
            0.00016923970530223107,
            0.0027112750502024854,
            0.09050773266525766,
            0.18920711500272105,
            0.41421356237309503,
            1.0,
        ]
        image = torch.tensor(pixels, device=device, dtype=dtype).reshape(2, 4).transpose(0, 1)
        op = enhance.AdjustLog(inv=True, clip_output=clip_output)
        result = op(image) if module else enhance.adjust_log(image, inv=True, clip_output=clip_output)
        reference = image.new_tensor(expected).reshape(2, 4).transpose(0, 1)
        assert result.dtype == dtype
        assert result.device == image.device
        self.assert_close(result, reference, atol=0, rtol=4 * torch.finfo(dtype).eps)

    @pytest.mark.parametrize(
        "dtype,level,expected",
        [(torch.bfloat16, 1 / 255, 0.0027313232421875), (torch.float16, 1 / 4095, 0.00016927719116210938)],
    )
    @pytest.mark.parametrize("module", [False, True])
    def test_inverse_first_quantization_level_7175(self, device, dtype, level, expected, module):
        # math.expm1(stored_level * math.log(2)), rounded to the input dtype on CPU.
        image = torch.tensor([[level]], device=device, dtype=dtype)
        result = enhance.AdjustLog(inv=True)(image) if module else enhance.adjust_log(image, inv=True)
        self.assert_close(result, image.new_tensor([[expected]]), atol=0, rtol=0)

    @pytest.mark.applies_to(dtypes=("float16",), reason="the reported forward/inverse round-trip failure")
    def test_log_roundtrip_keeps_first_12bit_level_7175(self, device, dtype):
        image = torch.tensor([[1 / 4095]], device=device, dtype=dtype)
        result = enhance.adjust_log(enhance.adjust_log(image), inv=True)
        self.assert_close(result, image, atol=0, rtol=4 * torch.finfo(dtype).eps)

    def test_inverse_gradcheck_7175(self, device):
        image = torch.tensor([[2**-12, 0.1], [0.5, 0.9]], device=device, dtype=torch.float64)
        self.gradcheck(lambda x: enhance.adjust_log(x, inv=True, clip_output=False), (image,))
        self.gradcheck(torch.func.grad(lambda x: enhance.adjust_log(x, inv=True, clip_output=False).sum()), (image,))

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize(
        "dynamo,scripted",
        [
            (False, False),
            pytest.param(False, True, marks=requires_torchscript),
            pytest.param(
                True, False, marks=pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
            ),
        ],
    )
    def test_inverse_onnx_runtime_dark_pixels_7175(self, tmp_path, dtype, dynamo, scripted):
        ort = pytest.importorskip("onnxruntime")
        image = torch.tensor([[[[0.0, 2**-12, 2**-8, 0.5, 1.0]]]], dtype=dtype)
        op = enhance.AdjustLog(gain=1.0, inv=True, clip_output=False).eval()
        model = torch.jit.script(op) if scripted else op
        path = tmp_path / "inverse-log.onnx"
        torch.onnx.export(model, (image,), path, dynamo=dynamo, opset_version=18, input_names=["image"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        actual = torch.from_numpy(session.run(None, {"image": image.numpy()})[0])
        # math.expm1(x * math.log(2)) at the exactly represented pixels above.
        expected = image.new_tensor(
            [[[[0.0, 0.00016923970530223107, 0.0027112750502024854, 0.41421356237309503, 1.0]]]]
        )
        self.assert_close(actual, expected, atol=0, rtol=4 * torch.finfo(image.dtype).eps)

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="expected values of the float32/float64 inputs")
    def test_first_quantization_levels(self, device, dtype):
        # Non-dyadic quantization levels exercise rounding in 1 + image even at full precision.
        # Expected values use log1p(x) / log(2) at the stored value in each input dtype.
        levels = [1 / 255, 1 / 4095, 1 / 65535]
        if dtype == torch.float32:
            expected = [0.00564656347442143, 0.0003522634926127464, 2.2013947258830017e-05]
        else:
            expected = [0.005646563141142062, 0.00035226347162902144, 2.2013947263955502e-05]
        # Round on CPU before moving to the selected device (MPS has no float64).
        image = torch.tensor(levels, dtype=torch.float64).to(dtype).to(device)
        result = enhance.adjust_log(image)
        self.assert_close(
            result, torch.tensor(expected, device=device, dtype=dtype), atol=0, rtol=4 * torch.finfo(dtype).eps
        )

    @pytest.mark.parametrize("module", [False, True])
    def test_dark_pixels(self, device, dtype, module):
        # All pixels are exactly representable in every floating dtype. The expected values were generated with:
        # [math.log1p(x) / math.log(2) for x in pixels]
        pixels = [0.0, 2**-16, 2**-12, 2**-8, 1 / 16, 0.25, 0.5, 1.0]
        expected = [
            0.0,
            2.2013611360340496e-05,
            0.00035217748030102726,
            0.005624549193878107,
            0.0874628412503394,
            0.32192809488736235,
            0.5849625007211562,
            1.0,
        ]
        image = torch.tensor(pixels, device=device, dtype=dtype).reshape(1, 1, 2, 4).transpose(-1, -2)
        result = enhance.AdjustLog()(image) if module else enhance.adjust_log(image)
        reference = torch.tensor(expected, device=device, dtype=dtype).reshape(1, 1, 2, 4).transpose(-1, -2)
        assert result.dtype == dtype
        assert result.device == image.device
        self.assert_close(result, reference, atol=0, rtol=4 * torch.finfo(dtype).eps)
        self.assert_close(result[..., 0, 0], image[..., 0, 0], atol=0, rtol=0)
        self.assert_close(result[..., -1, -1], image[..., -1, -1], atol=0, rtol=0)

    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("gain,clip_output", [(0.0, True), (0.5, True), (2.0, True), (2.0, False), (-1.0, False)])
    def test_gain_and_clipping(self, device, dtype, inv, gain, clip_output):
        image = torch.tensor([[0.0, 0.25], [0.5, 1.0]], device=device, dtype=dtype)
        # math.expm1(x * math.log(2)) and math.log1p(x) / math.log(2), respectively.
        values = (
            [0.0, 0.18920711500272105, 0.41421356237309503, 1.0]
            if inv
            else [0.0, 0.32192809488736235, 0.5849625007211562, 1.0]
        )
        expected = [max(0.0, min(1.0, value * gain)) if clip_output else value * gain for value in values]
        result = enhance.adjust_log(image, gain=gain, inv=inv, clip_output=clip_output)
        self.assert_close(result, image.new_tensor(expected).reshape_as(image), atol=0, rtol=4 * torch.finfo(dtype).eps)
        self.assert_close(enhance.AdjustLog(gain, inv, clip_output)(image), result, atol=0, rtol=0)

    @pytest.mark.applies_to(
        when=lambda p: not (p["gain_dtype"] == torch.float64 and p["device_name"] == "mps"),
        reason="MPS has no float64",
    )
    @pytest.mark.parametrize("gain_dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("broadcast", [False, True])
    @pytest.mark.parametrize("inv", [False, True])
    def test_tensor_gain_promotion(self, device, dtype, gain_dtype, broadcast, inv):
        image = torch.tensor([[2**-12, 2**-8]], device=device, dtype=dtype, requires_grad=True)
        gain = torch.tensor([[0.5, 2.0]] if broadcast else 0.5, device=device, dtype=gain_dtype, requires_grad=True)
        result = enhance.adjust_log(image, gain=gain, inv=inv, clip_output=False)
        expected_dtype = torch.promote_types(dtype, gain_dtype) if broadcast else dtype
        assert result.dtype == expected_dtype
        assert result.device == image.device
        values = (
            [0.00016923970530223107, 0.0027112750502024854] if inv else [0.00035217748030102726, 0.005624549193878107]
        )
        factors = [0.5, 2.0] if broadcast else [0.5, 0.5]
        expected = torch.tensor([[x * scale for x, scale in zip(values, factors)]], device=device, dtype=expected_dtype)
        self.assert_close(result, expected, atol=0, rtol=4 * torch.finfo(dtype).eps)
        image_grad, gain_grad = torch.autograd.grad(result.sum(), (image, gain))
        slopes = [log(2.0) * 2**x if inv else 1 / ((1 + x) * log(2.0)) for x in (2**-12, 2**-8)]
        expected_image_grad = image.new_tensor([[slope * scale for slope, scale in zip(slopes, factors)]])
        expected_gain_grad = gain.new_tensor([values] if broadcast else sum(values))
        self.assert_close(image_grad, expected_image_grad, atol=0, rtol=4 * torch.finfo(dtype).eps)
        self.assert_close(gain_grad, expected_gain_grad, atol=0, rtol=4 * torch.finfo(dtype).eps)

    @pytest.mark.parametrize("inv", [False, True])
    def test_dark_pixel_gradients(self, device, dtype, inv):
        pixels = [0.0, 2**-16, 2**-12, 2**-8, 0.5, 1.0]
        image = torch.tensor(pixels, device=device, dtype=dtype, requires_grad=True).reshape(2, 3)
        result = enhance.adjust_log(image, inv=inv)
        (gradient,) = torch.autograd.grad(result.sum(), image)
        expected = [log(2.0) * 2**x if inv else 1 / ((1 + x) * log(2.0)) for x in pixels]
        self.assert_close(
            gradient, image.new_tensor(expected).reshape_as(image), atol=0, rtol=4 * torch.finfo(dtype).eps
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("inv", [False, True])
    def test_dynamo_dark_pixels(self, device, dtype, torch_optimizer, inv):
        image = torch.tensor([[0.0, 2**-12], [2**-8, 1.0]], device=device, dtype=dtype)
        op = enhance.AdjustLog(inv=inv)
        self.assert_close(
            torch_optimizer(op, fullgraph=True)(image), op(image), atol=0, rtol=4 * torch.finfo(dtype).eps
        )

    @requires_torchscript
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("method", ["script", "trace"])
    def test_jit_dark_pixels(self, device, dtype, inv, method):
        image = torch.tensor([[0.0, 2**-12], [2**-8, 1.0]], device=device, dtype=dtype)
        op = enhance.AdjustLog(gain=1.0, inv=inv)
        captured = torch.jit.script(op) if method == "script" else torch.jit.trace(op, image)
        self.assert_close(captured(image), op(image), atol=0, rtol=4 * torch.finfo(dtype).eps)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("inv", [False, True])
    @pytest.mark.parametrize("scripted", [False, pytest.param(True, marks=requires_torchscript)])
    def test_onnx_exports(self, tmp_path, inv, scripted):
        onnx = pytest.importorskip("onnx")
        image = torch.tensor([[[[0.0, 1 / 255, 1 / 4095, 1 / 65535, 1.0]]]], dtype=torch.float32)
        # clip_output=False is the existing supported scripted-to-legacy-ONNX path.
        op = enhance.AdjustLog(gain=1.0, inv=inv, clip_output=False)
        model = torch.jit.script(op) if scripted else op
        path = tmp_path / "adjust-log.onnx"
        torch.onnx.export(model, (image,), path, dynamo=False, opset_version=17, input_names=["image"])
        onnx.checker.check_model(str(path))

    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 4, 4)])
    def test_shape_sigmoid(self, shape, device):
        inputs = torch.ones(*shape, device=device)
        f = kornia.enhance.adjust_log

        assert f(inputs).shape == torch.Size(shape)

    def test_log(self, device, dtype):
        data = torch.tensor(
            [
                [[[1.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]], [[0.25, 0.25], [0.25, 0.25]]],
                [[[0.0, 0.0], [0.0, 0.0]], [[0.3, 0.3], [0.3, 0.3]], [[0.6, 0.6], [0.6, 0.6]]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        expected = torch.tensor(
            [
                [
                    [[1, 1], [1, 1]],
                    [[0.5849625, 0.5849625], [0.5849625, 0.5849625]],
                    [[0.32192809, 0.32192809], [0.32192809, 0.32192809]],
                ],
                [
                    [[0, 0], [0, 0]],
                    [[0.37851162, 0.37851162], [0.37851162, 0.37851162]],
                    [[0.67807191, 0.67807191], [0.67807191, 0.67807191]],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2x3x2x2

        f = kornia.enhance.AdjustLog()
        self.assert_close(f(data), expected)

    @pytest.mark.slow
    def test_dynamo(self, device, dtype, torch_optimizer):
        B, C, H, W = 2, 3, 4, 4
        img = torch.ones(B, C, H, W, device=device, dtype=dtype)
        op = kornia.enhance.adjust_log
        op_optimized = torch_optimizer(op)
        self.assert_close(op(img), op_optimized(img))

    def test_gradcheck(self, device):
        bs, channels, height, width = 1, 2, 3, 3
        inputs = torch.ones(bs, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.adjust_log, (inputs, 0.1))


class TestEqualize(BaseTester):
    @pytest.mark.parametrize("shape", [(3, 4, 4), (2, 3, 4, 4), (3, 2, 3, 3, 4, 4)])
    def test_shape_equalize(self, shape, device, dtype):
        inputs = torch.ones(*shape, device=device, dtype=dtype)
        f = kornia.enhance.equalize

        assert f(inputs).shape == torch.Size(shape)

    def test_shape_equalize_batch(self, device, dtype):
        bs, channels, height, width = 2, 3, 4, 5

        inputs = torch.ones(bs, channels, height, width, device=device, dtype=dtype)
        f = kornia.enhance.equalize

        assert f(inputs).shape == torch.Size([bs, channels, height, width])

    def test_equalize(self, device, dtype):
        bs, channels, height, width = 1, 3, 20, 20

        inputs = self.build_input(bs, channels, height, width, device=device, dtype=dtype)

        row_expected = torch.tensor(
            [
                0.0000,
                0.07843,
                0.15686,
                0.2353,
                0.3137,
                0.3922,
                0.4706,
                0.5490,
                0.6275,
                0.7059,
                0.7843,
                0.8627,
                0.9412,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
            ],
            device=device,
            dtype=dtype,
        )

        expected = self.build_input(bs, channels, height, width, device=device, dtype=dtype, row=row_expected)

        f = kornia.enhance.equalize

        self.assert_close(f(inputs), expected, low_tolerance=True)

    def test_equalize_batch(self, device, dtype):
        bs, channels, height, width = 2, 3, 20, 20

        inputs = self.build_input(bs, channels, height, width, device=device, dtype=dtype)

        row_expected = torch.tensor(
            [
                0.0000,
                0.07843,
                0.15686,
                0.2353,
                0.3137,
                0.3922,
                0.4706,
                0.5490,
                0.6275,
                0.7059,
                0.7843,
                0.8627,
                0.9412,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
            ],
            device=device,
            dtype=dtype,
        )

        expected = self.build_input(bs, channels, height, width, device=device, dtype=dtype, row=row_expected)

        f = kornia.enhance.equalize

        self.assert_close(f(inputs), expected, low_tolerance=True)

    def test_counts_beyond_half_precision_range(self, device, dtype):
        # 90000 pixels: the histogram total overflows float16 (inf above 65504) and bfloat16 rounds the counts.
        inputs = torch.full((1, 1, 300, 300), 0.8, device=device, dtype=dtype)
        inputs[..., :100, :] = 0.5
        expected = torch.ones_like(inputs)
        expected[..., :100, :] = 0.0
        self.assert_close(kornia.enhance.equalize(inputs), expected, rtol=0.0, atol=0.0)

    def test_gradcheck(self, device):
        bs, channels, height, width = 1, 2, 3, 3
        inputs = torch.ones(bs, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.equalize, (inputs,), fast_mode=False)

    @pytest.mark.cuda_device_assert
    @pytest.mark.parametrize("scale, shift", [(2.0, 0.0), (1.0, -1.0)])
    def test_out_of_range_input_names_the_range(self, scale, shift, device, dtype, capfd):
        # kornia#4431: an input the 256-bin lookup cannot index used to fail with a raw
        # "index 259 is out of bounds" from the gather. MPS range-checks it too (kornia#4600): from
        # torch 2.13 the assert is asynchronous there, so the message arrives at the sync.
        x = torch.linspace(0, 1, 64, device=device, dtype=dtype).reshape(1, 1, 8, 8) * scale + shift
        with raises_value_check(device, r"expects input values in \[0, 1\]", capfd):
            _sync(kornia.enhance.equalize(x).device)

    @pytest.mark.cuda_device_assert
    def test_out_of_range_input_names_the_range_with_checks_disabled(self, device, dtype, capfd):
        # The range check keeps the lookup in bounds, so it runs with checks disabled too (``python -O``,
        # ``KORNIA_CHECKS=0``): a compiled CPU scatter with an index out of range terminates the process.
        x = torch.linspace(0, 1, 64, device=device, dtype=dtype).reshape(1, 1, 8, 8) * 2.0
        were_checks_enabled = are_checks_enabled()
        disable_checks()
        try:
            with raises_value_check(device, r"expects input values in \[0, 1\]", capfd):
                _sync(kornia.enhance.equalize(x).device)
        finally:
            if were_checks_enabled:
                enable_checks()

    def test_input_the_lookup_can_index_is_still_accepted(self, device, dtype):
        # The check covers exactly the values that crashed, so a hair above 1 keeps working.
        x = torch.linspace(0, 1, 64, device=device, dtype=dtype).reshape(1, 1, 8, 8) * 1.0001
        assert kornia.enhance.equalize(x).shape == x.shape

    def test_dynamo_fullgraph(self, device, dtype):
        # The range check must not reintroduce a graph break (#3842 removed an ``.item()`` check).
        x = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        torch._dynamo.reset()
        compiled = torch.compile(kornia.enhance.equalize, fullgraph=True, backend="eager")
        self.assert_close(compiled(x), kornia.enhance.equalize(x))

    @pytest.mark.cuda_device_assert
    def test_dynamo_fullgraph_out_of_range_input_names_the_range(self, device, dtype, capfd):
        # The compiled graph has to carry the same check: on MPS kornia#4600 is only fixed while
        # compiling if the asynchronous assert is traced, because a host read cannot be.
        if device.type == "mps" and not torch_version_ge(2, 13):
            pytest.skip("no MPS kernel for _assert_async before torch 2.13, so the check is skipped here")
        x = torch.linspace(0, 1, 64, device=device, dtype=dtype).reshape(1, 1, 8, 8) * 2.0
        torch._dynamo.reset()
        compiled = torch.compile(kornia.enhance.equalize, fullgraph=True, backend="eager")
        with raises_value_check(device, r"expects input values in \[0, 1\]", capfd):
            _sync(compiled(x).device)

    @pytest.mark.cuda_device_assert
    def test_dynamo_grad_out_of_range_input_names_the_range(self, device, dtype, capfd):
        # The range check keeps the lookup in bounds, so a compiled torch.func.grad keeps it, although a compiled
        # functorch transform skips the value checks that guard no index.
        if device.type == "mps" and not torch_version_ge(2, 13):
            pytest.skip("no MPS kernel for _assert_async before torch 2.13, so the check is skipped here")
        if not torch_version_ge(2, 14):
            pytest.skip("torch 2.9.1 and older end an error raised in a compiled torch.func.grad in an internal assert")
        x = torch.linspace(0, 1, 64, device=device, dtype=dtype).reshape(1, 1, 8, 8) * 2.0
        torch._dynamo.reset()
        gradient = torch.func.grad(lambda image: kornia.enhance.equalize(image).sum())
        compiled = torch.compile(gradient, fullgraph=True, backend="eager")
        # An exception inside compiled torch.func.grad can leave saved-tensor hooks disabled. Keep the expected
        # failure in an outer context that restores the caller's hook state, including on that error path.
        with (
            torch.autograd.graph.disable_saved_tensors_hooks("compiled torch.func.grad value-check test"),
            raises_value_check(device, r"expects input values in \[0, 1\]", capfd),
        ):
            _sync(compiled(x).device)
        # A later checkpoint or saved-tensor-hook test must still be able to install its hooks.
        with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, lambda tensor: tensor):
            pass

    @requires_torchscript
    def test_jit(self, device, dtype):
        batch_size, channels, height, width = 1, 2, 3, 3
        inp = torch.ones(batch_size, channels, height, width, device=device, dtype=dtype)

        op = kornia.enhance.equalize
        op_script = torch.jit.script(op)

        self.assert_close(op(inp), op_script(inp))

    @staticmethod
    def build_input(batch_size, channels, height, width, device, dtype, row=None):
        if row is None:
            row = torch.arange(width) / float(width)

        channel = torch.stack([row] * height).to(device, dtype)
        image = torch.stack([channel] * channels).to(device, dtype)
        return torch.stack([image] * batch_size).to(device, dtype)


class TestEqualize3D(BaseTester):
    @pytest.mark.cuda_device_assert
    @pytest.mark.parametrize("scale, shift", [(1.5, 0.0), (1.0, -0.5)])
    def test_out_of_range_input_names_the_range(self, scale, shift, device, dtype, capfd):
        # kornia#4432: the 3D path shares the lookup, so it shares the MPS fix too (kornia#4600).
        torch.manual_seed(0)
        x = torch.rand(1, 1, 5, 7, 9, device=device, dtype=dtype) * scale + shift
        with raises_value_check(device, r"expects input values in \[0, 1\]", capfd):
            _sync(kornia.enhance.equalize3d(x).device)

    def test_at_most_255_voxels_per_channel_is_unchanged(self, device, dtype):
        # As the docstring states: the lookup step is an integer division by 255. Such a volume comes back as it is,
        # not as (x * 255) / 255, which can be a unit in the last place off.
        torch.manual_seed(0)
        x = torch.rand(2, 3, 3, 5, 17, device=device, dtype=dtype) * 0.5
        assert torch.equal(kornia.enhance.equalize3d(x), x)

    @pytest.mark.parametrize("shape", [(3, 6, 10, 10), (2, 3, 6, 10, 10), (3, 2, 3, 6, 10, 10)])
    def test_shape_equalize3d(self, shape, device, dtype):
        inputs3d = torch.ones(*shape, device=device, dtype=dtype)
        f = kornia.enhance.equalize3d

        assert f(inputs3d).shape == torch.Size(shape)

    def test_shape_equalize3d_batch(self, device, dtype):
        bs, channels, depth, height, width = 2, 3, 6, 10, 10

        inputs3d = torch.ones(bs, channels, depth, height, width, device=device, dtype=dtype)
        f = kornia.enhance.equalize3d

        assert f(inputs3d).shape == torch.Size([bs, channels, depth, height, width])

    def test_equalize3d(self, device, dtype):
        bs, channels, depth, height, width = 1, 3, 6, 10, 10

        inputs3d = self.build_input(bs, channels, depth, height, width, device, dtype)

        row_expected = torch.tensor(
            [0.0000, 0.11764, 0.2353, 0.3529, 0.4706, 0.5882, 0.7059, 0.8235, 0.9412, 1.0000],
            device=device,
            dtype=dtype,
        )

        expected = self.build_input(bs, channels, depth, height, width, device, dtype, row=row_expected)

        f = kornia.enhance.equalize3d

        self.assert_close(f(inputs3d), expected, low_tolerance=True)

    def test_equalize3d_batch(self, device, dtype):
        bs, channels, depth, height, width = 2, 3, 6, 10, 10

        inputs3d = self.build_input(bs, channels, depth, height, width, device, dtype)

        row_expected = torch.tensor(
            [0.0000, 0.11764, 0.2353, 0.3529, 0.4706, 0.5882, 0.7059, 0.8235, 0.9412, 1.0000],
            device=device,
            dtype=dtype,
        )

        expected = self.build_input(bs, channels, depth, height, width, device, dtype, row=row_expected)

        f = kornia.enhance.equalize3d

        self.assert_close(f(inputs3d), expected, low_tolerance=True)

    def test_counts_beyond_half_precision_range(self, device, dtype):
        # 90000 voxels per channel: the histogram total overflows float16 and bfloat16 rounds the counts.
        inputs3d = torch.full((1, 1, 4, 150, 150), 0.8, device=device, dtype=dtype)
        inputs3d[..., :1, :, :] = 0.5
        expected = torch.ones_like(inputs3d)
        expected[..., :1, :, :] = 0.0
        self.assert_close(kornia.enhance.equalize3d(inputs3d), expected, rtol=0.0, atol=0.0)

    def test_gradcheck(self, device):
        bs, channels, depth, height, width = 1, 2, 3, 4, 5
        inputs3d = torch.ones(bs, channels, depth, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.enhance.equalize3d, (inputs3d,), fast_mode=False)

    @requires_torchscript
    def test_jit(self, device, dtype):
        batch_size, channels, depth, height, width = 1, 2, 1, 3, 3
        inp = torch.ones(batch_size, channels, depth, height, width, device=device, dtype=dtype)

        op = kornia.enhance.equalize3d
        op_script = torch.jit.script(op)

        self.assert_close(op(inp), op_script(inp))

    @staticmethod
    def build_input(batch_size, channels, depth, height, width, device, dtype, row=None):
        if row is None:
            row = torch.arange(width) / float(width)

        channel = torch.stack([row] * height).to(device, dtype)
        image = torch.stack([channel] * channels).to(device, dtype)
        image3d = torch.stack([image] * depth).transpose(0, 1).to(device, dtype)
        return torch.stack([image3d] * batch_size).to(device, dtype)


class TestSharpness(BaseTester):
    f = kornia.enhance.sharpness

    def test_smoke(self, device, dtype):
        B, C, H, W = 2, 3, 4, 5
        img = torch.rand(B, C, H, W, device=device, dtype=dtype)
        assert isinstance(TestSharpness.f(img, 0.8), Tensor)

    @pytest.mark.parametrize("shape", [(1, 1, 4, 5), (2, 3, 4, 5), (2, 5, 4, 5), (4, 5), (5, 4, 5), (2, 3, 2, 3, 4, 5)])
    @pytest.mark.parametrize("factor", [0.7, 0.8])
    def test_cardinality(self, shape, factor, device, dtype):
        inputs = torch.ones(*shape, device=device, dtype=dtype)
        assert TestSharpness.f(inputs, factor).shape == torch.Size(shape)

    def test_exception(self, device, dtype):
        img = torch.ones(2, 3, 4, 5, device=device, dtype=dtype)
        with pytest.raises(AssertionError):
            assert TestSharpness.f(img, [0.8, 0.9, 0.6])
        with pytest.raises(AssertionError):
            assert TestSharpness.f(img, torch.tensor([0.8, 0.9, 0.6]))

    def test_one_element_factor_broadcasts_6663(self, device, dtype):
        # A (1,) factor on a batch of more than one image used to raise.
        img = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)
        factor = torch.tensor([0.5], device=device, dtype=dtype)
        self.assert_close(TestSharpness.f(img, factor), TestSharpness.f(img, 0.5), rtol=0, atol=0)

    def test_value(self, device, dtype):
        torch.manual_seed(0)

        inputs = torch.rand(1, 1, 3, 3).to(device=device, dtype=dtype)

        # Output generated is similar (1e-2 due to the uint8 conversions) to the below output:
        # img = PIL.Image.fromarray(arr)
        # en = ImageEnhance.Sharpness(img).enhance(0.8)
        # np.array(en) / 255.
        expected = torch.tensor(
            [[[[0.4963, 0.7682, 0.0885], [0.1320, 0.3305, 0.6341], [0.4901, 0.8964, 0.4556]]]],
            device=device,
            dtype=dtype,
        )

        # If factor == 1, shall return original
        # TODO(jian): add test for this case
        # assert_close(TestSharpness.f(inputs, 0.), inputs, rtol=1e-4, atol=1e-4)
        self.assert_close(TestSharpness.f(inputs, 1.0), inputs, low_tolerance=True)
        self.assert_close(TestSharpness.f(inputs, 0.8), expected, low_tolerance=True)

    def test_filters_the_interior_and_keeps_the_border(self, device, dtype):
        # Every image and channel has its own values, v / 101 with whole numbers v. The filter weights a pixel by 5/13
        # and each of its eight neighbours by 1/13, so with factor 0.25 an interior pixel becomes
        # 0.75 * s / 1313 + 0.25 * v / 101 = (3 * s + 13 * v) / 5252, where s = 4 * v + (sum of the 3x3 window).
        # The literals are 3 * s + 13 * v, computed with Python integers.
        img = ((torch.arange(120, device=device) * 37 % 101) / 101).view(2, 3, 4, 5).to(dtype)
        before = img.clone()
        interior = torch.tensor(
            [
                [
                    [[1646, 2661, 3676], [1368, 2383, 3398]],
                    [[2756, 3468, 1958], [2478, 3190, 1680]],
                    [[3260, 1750, 2765], [2982, 1472, 2487]],
                ],
                [
                    [[1845, 2557, 3572], [1264, 2279, 3294]],
                    [[2652, 3364, 1854], [2374, 3086, 1576]],
                    [[3156, 1646, 2661], [2878, 1368, 2383]],
                ],
            ],
            device=device,
        )

        actual = TestSharpness.f(img, 0.25)
        self.assert_close(actual[..., 1:-1, 1:-1], (interior / 5252).to(dtype))
        # A border pixel is blended with itself, which leaves it as it was.
        border = torch.ones(4, 5, dtype=torch.bool, device=device)
        border[1:-1, 1:-1] = False
        self.assert_close(actual[..., border], img[..., border], rtol=0, atol=0)
        self.assert_close(img, before, rtol=0, atol=0)

    def test_nan_reaches_a_filtered_neighbour(self, device, dtype):
        img = torch.full((1, 1, 5, 5), 0.5, device=device, dtype=dtype)
        img[..., 0, 0] = float("nan")
        actual = TestSharpness.f(img, 0.25)
        # (1, 1) is filtered, so its window sees the NaN. (0, 1) is on the border and keeps its value.
        assert actual[0, 0, 1, 1].isnan()
        assert actual[0, 0, 0, 1] == 0.5

    def test_value_batch(self, device, dtype):
        torch.manual_seed(0)

        inputs = torch.rand(2, 1, 3, 3).to(device=device, dtype=dtype)

        # Output generated is similar (1e-2 due to the uint8 conversions) to the below output:
        # img = PIL.Image.fromarray(arr)
        # en = ImageEnhance.Sharpness(img).enhance(0.8)
        # np.array(en) / 255.
        expected_08 = torch.tensor(
            [
                [[[0.4963, 0.7682, 0.0885], [0.1320, 0.3305, 0.6341], [0.4901, 0.8964, 0.4556]]],
                [[[0.6323, 0.3489, 0.4017], [0.0223, 0.2052, 0.2939], [0.5185, 0.6977, 0.8000]]],
            ],
            device=device,
            dtype=dtype,
        )

        expected_08_13 = torch.tensor(
            [
                [[[0.4963, 0.7682, 0.0885], [0.1320, 0.3305, 0.6341], [0.4901, 0.8964, 0.4556]]],
                [[[0.6323, 0.3489, 0.4017], [0.0223, 0.1143, 0.2939], [0.5185, 0.6977, 0.8000]]],
            ],
            device=device,
            dtype=dtype,
        )

        # If factor == 1, shall return original
        # tol_val: float = utils._get_precision(device, dtype)
        self.assert_close(TestSharpness.f(inputs, 1), inputs, low_tolerance=True)
        self.assert_close(TestSharpness.f(inputs, torch.tensor([1.0, 1.0])), inputs, low_tolerance=True)
        self.assert_close(TestSharpness.f(inputs, 0.8), expected_08, low_tolerance=True)
        self.assert_close(TestSharpness.f(inputs, torch.tensor([0.8, 1.3])), expected_08_13, low_tolerance=True)

    def test_gradcheck(self, device):
        bs, channels, height, width = 2, 3, 4, 5
        inputs = torch.rand(bs, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(TestSharpness.f, (inputs, 0.8))

    def test_dynamo(self, device, dtype, torch_optimizer):
        img = torch.rand(3, 3, 5, 5, device=device, dtype=dtype)
        op = kornia.enhance.sharpness
        op_optimized = torch_optimizer(op)
        # scalar factor (whole batch) and per-sample factor
        self.assert_close(op(img, 0.5), op_optimized(img, 0.5))
        factor = torch.tensor([0.3, 0.7, 1.5], device=device, dtype=dtype)
        self.assert_close(op(img, factor), op_optimized(img, factor))


@pytest.mark.skipif(kornia.core.utils.xla_is_available(), reason="issues with xla device")
class TestSolarize(BaseTester):
    f = kornia.enhance.solarize

    def test_float64_cpu_parameters(self, device, dtype):
        # Thresholds and additions are cast before they cross to the image's device: a float64 CPU tensor moved first
        # does not fit on MPS, which has no float64.
        img = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        thresholds = torch.tensor([0.8, 0.3], dtype=torch.float64)
        additions = torch.tensor([0.1, -0.1], dtype=torch.float64)
        expected = TestSolarize.f(img, thresholds.to(dtype).to(device), additions.to(dtype).to(device))
        self.assert_close(TestSolarize.f(img, thresholds, additions), expected, rtol=0, atol=0)
        # One threshold and one addition, as (1,) tensors, take the single-value path.
        expected = TestSolarize.f(img, thresholds[:1].to(dtype).to(device), additions[:1].to(dtype).to(device))
        self.assert_close(TestSolarize.f(img, thresholds[:1], additions[:1]), expected, rtol=0, atol=0)

    def test_smoke(self, device, dtype):
        B, C, H, W = 2, 3, 4, 5
        img = torch.rand(B, C, H, W, device=device, dtype=dtype)
        assert isinstance(TestSolarize.f(img, 0.8), Tensor)

    @pytest.mark.parametrize(
        "shape, thresholds, additions",
        [
            ((1, 1, 4, 5), 0.8, 0.4),
            ((4, 5), 0.8, 0.4),
            ((2, 4, 5), 0.8, None),
            ((2, 3, 2, 3, 4, 5), torch.tensor(0.8), None),
            ((2, 5, 4, 5), torch.tensor([0.8, 0.7]), None),
            ((2, 3, 4, 5), torch.tensor([0.8, 0.7]), torch.tensor([0.0, 0.4])),
        ],
    )
    def test_cardinality(self, shape, thresholds, additions, device, dtype):
        inputs = torch.ones(*shape, device=device, dtype=dtype)
        assert TestSolarize.f(inputs, thresholds, additions).shape == torch.Size(shape)

    # TODO(jian): add better assertions
    def test_exception(self, device, dtype):
        img = torch.ones(2, 3, 4, 5, device=device, dtype=dtype)

        with pytest.raises(TypeError):
            assert TestSolarize.f([1.0], 0.0)

        with pytest.raises(TypeError):
            assert TestSolarize.f(img, 1)

        with pytest.raises(TypeError):
            assert TestSolarize.f(img, 0.8, 1)

    @pytest.mark.applies_to(
        when=lambda p: not (p["param_dtype"] == torch.float64 and p["device_name"] == "mps"),
        reason="MPS has no float64",
    )
    @pytest.mark.parametrize("shape", [(2, 3, 4, 5), (3, 4, 5), (2, 2, 3, 4, 5)])
    @pytest.mark.parametrize("element_shape", [(1,), (1, 1)])
    @pytest.mark.parametrize("param_dtype", [None, torch.float64])
    def test_one_element_tensor_serves_the_batch_6547(self, device, dtype, shape, element_shape, param_dtype):
        # A one-element thresholds or additions tensor solarizes the whole batch, as a 0-d one does; it was read as
        # per-sample and rejected unless the batch (or, unbatched, the channel count) was 1. It is cast to the image
        # dtype first, as the per-sample path does.
        img = torch.rand(shape, device=device, dtype=dtype)
        thresholds = torch.full(element_shape, 0.3, device=device, dtype=param_dtype or dtype)
        additions = torch.full(element_shape, 0.1, device=device, dtype=param_dtype or dtype)
        threshold = thresholds.to(dtype).reshape(())
        expected = TestSolarize.f(img, threshold, additions.to(dtype).reshape(()))
        self.assert_close(TestSolarize.f(img, thresholds, additions), expected, atol=0, rtol=0)
        self.assert_close(TestSolarize.f(img, thresholds), TestSolarize.f(img, threshold), atol=0, rtol=0)

    @pytest.mark.parametrize("addition", [0.5, -0.5])
    def test_additions_closed_range_4605(self, device, dtype, addition):
        # RandomSolarize admits the closed [-0.5, 0.5], and its sampler can draw an endpoint exactly.
        img = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        shifted = (img + addition).clamp(0.0, 1.0)
        expected = torch.where(shifted >= 0.5, 1.0 - shifted, shifted)
        self.assert_close(TestSolarize.f(img, 0.5, addition), expected)
        # Both entries are asserted: checking only sample 0 leaves a 1-D `additions` broadcast from the
        # first entry indistinguishable from a real per-sample dispatch.
        per_sample = torch.tensor([addition, 0.0], device=device, dtype=dtype)
        out = TestSolarize.f(img, 0.5, per_sample)
        self.assert_close(out[0], expected[0])
        unshifted = img[1].clamp(0.0, 1.0)
        self.assert_close(out[1], torch.where(unshifted >= 0.5, 1.0 - unshifted, unshifted))

    # `0.5 + 2 ** -24` is the next float32 above the bound, so the pin constrains it to one ulp
    # rather than to the ~1700 an 0.5001 leaves.
    @pytest.mark.parametrize("addition", [0.5 + 2**-24, -(0.5 + 2**-24), 0.5001, -0.5001])
    def test_additions_outside_closed_range_raise_4605(self, device, addition):
        # A float addition is checked on the host on every device, so it raises during the call.
        img = torch.rand(2, 3, 4, 5, device=device)
        with pytest.raises(RuntimeError, match=r"closed range \[-0\.5, 0\.5\]"):
            TestSolarize.f(img, 0.5, addition)

    def test_float_additions_checked_on_the_host_under_any_default_device(self, device, dtype):
        # The float is checked on the CPU whatever the default device: under a meta default the check used to have
        # nothing to read, so an invalid float passed, and under a CUDA default it was a device-side assert.
        img = torch.ones(2, 3, 4, 5, device=device, dtype=dtype)
        with torch.device("meta"), pytest.raises(AsyncCheckError, match=r"closed range \[-0\.5, 0\.5\]"):
            TestSolarize.f(img, 0.5, 0.7)

    @pytest.mark.parametrize("addition", [0.5001, -0.5001])
    def test_float_additions_checked_before_rounding(self, device, dtype, addition):
        # A float is checked as given, on the host, for every device: float16/bfloat16 round 0.5001 to 0.5,
        # and a check on an MPS tensor is skipped.
        img = torch.ones(2, 3, 4, 5, device=device, dtype=dtype)
        with pytest.raises(RuntimeError, match=r"closed range \[-0\.5, 0\.5\]"):
            TestSolarize.f(img, 0.5, addition)

    # TODO: add better cases
    def test_value(self, device, dtype):
        torch.manual_seed(0)

        inputs = torch.rand(1, 1, 3, 3).to(device=device, dtype=dtype)

        # Output generated is similar (1e-2 due to the uint8 conversions) to the below output:
        # img = PIL.Image.fromarray((255*inputs[0,0]).byte().numpy())
        # en = ImageOps.Solarize(img, 128)
        # np.array(en) / 255.
        expected = torch.tensor(
            [
                [
                    [
                        [0.49411765, 0.23529412, 0.08627451],
                        [0.12941176, 0.30588235, 0.36862745],
                        [0.48627451, 0.10588235, 0.45490196],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        # TODO(jian): precision is very bad compared to PIL
        self.assert_close(TestSolarize.f(inputs, 0.5), expected, rtol=1e-2, atol=1e-2)

    def test_gradcheck(self, device):
        bs, channels, height, width = 2, 3, 4, 5
        inputs = torch.rand(bs, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(TestSolarize.f, (inputs, 0.8))

    def test_dynamo(self, device, dtype, torch_optimizer):
        img = torch.rand(3, 3, 5, 5, device=device, dtype=dtype)
        op = kornia.enhance.solarize
        op_optimized = torch_optimizer(op)
        # scalar threshold/addition (whole batch)
        self.assert_close(op(img, 0.5, 0.1), op_optimized(img, 0.5, 0.1))
        # per-sample 1-d threshold/addition — the batch-wise path that must stay fullgraph-safe
        thresholds = torch.tensor([0.3, 0.6, 0.8], device=device, dtype=dtype)
        additions = torch.tensor([-0.2, 0.0, 0.2], device=device, dtype=dtype)
        self.assert_close(op(img, thresholds, additions), op_optimized(img, thresholds, additions))

    def test_dynamo_fullgraph(self, device, dtype):
        img = torch.rand(3, 3, 5, 5, device=device, dtype=dtype)
        thresholds = torch.tensor([0.3, 0.6, 0.8], device=device, dtype=dtype)
        additions = torch.tensor([-0.2, 0.0, 0.2], device=device, dtype=dtype)
        expected = kornia.enhance.solarize(img, thresholds, additions)
        torch._dynamo.reset()
        compiled = torch.compile(kornia.enhance.solarize, fullgraph=True)
        self.assert_close(compiled(img, thresholds, additions), expected)


class TestPosterize(BaseTester):
    f = kornia.enhance.posterize

    def test_smoke(self, device, dtype):
        B, C, H, W = 2, 3, 4, 5
        img = torch.rand(B, C, H, W, device=device, dtype=dtype)
        assert isinstance(TestPosterize.f(img, 8), Tensor)

    @pytest.mark.parametrize(
        "shape, bits",
        [
            ((1, 4, 5), 8),
            ((2, 3, 4, 5), 1),
            ((2, 3, 4, 5, 4, 5), 0),
            ((1, 4, 5), torch.tensor(8)),
            ((3, 4, 5), torch.tensor(8)),
            ((2, 5, 4, 5), torch.tensor([0, 8])),
            ((3, 3, 4, 5), torch.tensor([0, 1, 8])),
        ],
    )
    def test_cardinality(self, shape, bits, device, dtype):
        inputs = torch.ones(*shape, device=device, dtype=dtype)
        assert TestPosterize.f(inputs, bits).shape == torch.Size(shape)

    # TODO(jian): add better assertions
    def test_exception(self, device, dtype):
        img = torch.ones(2, 3, 4, 5, device=device, dtype=dtype)

        # invalid input type
        with pytest.raises(TypeError):
            TestPosterize.f([1.0], 0)

        # bits must be int or tensor
        with pytest.raises(TypeError):
            TestPosterize.f(img, 1.0)

        # batch size mismatch between bits tensor and input
        with pytest.raises(AssertionError):
            TestPosterize.f(img, torch.tensor([1, 2, 3], device=device))

    @pytest.mark.parametrize("bits", [9, -1])
    def test_bits_outside_closed_range_raise_6663(self, device, dtype, bits):
        # Used to return a black image. Python and CPU tensor bits are checked on the host, whatever the device.
        img = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        for value in (bits, torch.tensor(bits), torch.tensor([4, bits])):
            with pytest.raises(AsyncCheckError, match=r"closed range \[0, 8\]"):
                TestPosterize.f(img, value)

    # TODO(jian): add better cases
    @pytest.mark.skipif(kornia.core.utils.xla_is_available(), reason="issues with xla device")
    def test_value(self, device, dtype):
        torch.manual_seed(0)

        inputs = torch.rand(1, 1, 3, 3).to(device=device, dtype=dtype)

        # Output generated is similar (1e-2 due to the uint8 conversions) to the below output:
        # img = PIL.Image.fromarray((255*inputs[0,0]).byte().numpy())
        # en = ImageOps.posterize(img, 1)
        # np.array(en) / 255.
        expected = torch.tensor(
            [[[[0.0, 0.50196078, 0.0], [0.0, 0.0, 0.50196078], [0.0, 0.50196078, 0.0]]]], device=device, dtype=dtype
        )

        self.assert_close(TestPosterize.f(inputs, 1), expected)
        self.assert_close(TestPosterize.f(inputs, 0), torch.zeros_like(inputs))
        self.assert_close(TestPosterize.f(inputs, 8), inputs)

    @pytest.mark.parametrize("as_float_tensor", [False, True])
    @pytest.mark.parametrize("bits", range(9))
    def test_every_level(self, bits, as_float_tensor, device, dtype):
        # Zero the lowest 8 - bits bits of each of the 256 levels.
        level = torch.arange(256, device=device).view(1, 1, 16, 16)
        img = (level.to(torch.float32) / 255.0).to(dtype)
        step = 2 ** (8 - bits)
        value = torch.tensor([float(bits)], device=device, dtype=torch.float32) if as_float_tensor else bits
        # Compare whole levels: two neighbours are closer than the default tolerance of bfloat16.
        out = TestPosterize.f(img, value)
        assert out.dtype == dtype
        assert torch.equal((out.float() * 255).round().long(), level // step * step)

    @pytest.mark.parametrize("bits_dtype", [torch.int8, torch.uint8, torch.int32, torch.int64, torch.float32])
    def test_bits_per_image_and_channel(self, bits_dtype, device, dtype):
        img = torch.full((2, 3, 2, 2), 215 / 255, device=device, dtype=dtype)  # 215 is 0b11010111
        bits = torch.tensor([[0, 1, 3], [4, 7, 8]], device=device, dtype=bits_dtype)
        expected = torch.tensor([[0, 128, 192], [208, 214, 215]], device=device)
        level = (TestPosterize.f(img, bits).float() * 255).round().long()
        assert torch.equal(level, expected[..., None, None].expand_as(img))
        level = (TestPosterize.f(img, bits[:, 1]).float() * 255).round().long()
        assert torch.equal(level, expected[:, 1].view(2, 1, 1, 1).expand_as(img))

    def test_dynamo(self, device, dtype, torch_optimizer):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        op = kornia.enhance.posterize
        op_optimized = torch_optimizer(op)
        self.assert_close(op(img, 3), op_optimized(img, 3))


_FACTOR_OPS = [
    kornia.enhance.adjust_saturation,
    kornia.enhance.adjust_saturation_raw,
    kornia.enhance.adjust_saturation_with_gray_subtraction,
    kornia.enhance.adjust_hue,
    kornia.enhance.adjust_hue_raw,
    kornia.enhance.adjust_contrast,
    kornia.enhance.adjust_contrast_with_mean_subtraction,
    kornia.enhance.adjust_brightness,
    kornia.enhance.adjust_brightness_accumulative,
    kornia.enhance.adjust_gamma,
]


class TestFactorBroadcast(BaseTester):
    """A factor carrying more dimensions than the image must raise.

    The other factor ops used to spin forever while broadcasting it; ``adjust_gamma`` returned a larger tensor.
    """

    @pytest.mark.parametrize("op", _FACTOR_OPS)
    @pytest.mark.parametrize("img_shape", [(3, 4, 4), (2, 3, 4, 4)])
    def test_factor_with_more_dims_raises(self, device, dtype, op, img_shape):
        img = torch.rand(img_shape, device=device, dtype=dtype)
        factor = torch.ones(2, *([1] * len(img_shape)), device=device, dtype=dtype)
        with pytest.raises(ValueError):
            op(img, factor)

    @pytest.mark.parametrize("op", _FACTOR_OPS)
    def test_per_image_factor_with_equal_rank(self, device, dtype, op):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        values = [0.3, 0.7]
        factor = torch.tensor(values, device=device, dtype=dtype).view(2, 1, 1, 1)
        out = op(img, factor)
        for i, v in enumerate(values):
            self.assert_close(out[i : i + 1], op(img[i : i + 1], v))

    @pytest.mark.parametrize("op", [kornia.enhance.adjust_brightness, kornia.enhance.adjust_contrast])
    def test_per_channel_factor_with_equal_rank(self, device, dtype, op):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        values = [0.2, 0.5, 0.8]
        factor = torch.tensor(values, device=device, dtype=dtype).view(1, 3, 1, 1)
        out = op(img, factor)
        for c, v in enumerate(values):
            self.assert_close(out[:, c : c + 1], op(img[:, c : c + 1], v))

    def test_factor_with_fewer_dims_still_broadcasts(self, device, dtype):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        factor = torch.tensor([0.25, 0.75], device=device, dtype=dtype)
        out = kornia.enhance.adjust_brightness(img, factor)
        assert out.shape == img.shape

    def test_overranked_gain_raises(self, device, dtype):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        gain = torch.ones(2, 1, 1, 1, 1, device=device, dtype=dtype)
        with pytest.raises(ValueError):
            kornia.enhance.adjust_gamma(img, 1.0, gain)


_FUNCTIONS = ["equalize", "equalize3d", "posterize", "sharpness"]


def _arguments(name):
    if name == "posterize":
        return (4,)
    if name == "sharpness":
        return (0.5,)
    return ()


def _spatial_shape(name):
    return (3, 5, 7) if name == "equalize3d" else (5, 7)


def _input(shape, device, dtype):
    return (torch.arange(prod(shape)).remainder(128).to(device=device, dtype=dtype) / 128).reshape(shape)


def _weights(input):
    return (torch.arange(input.numel()).remainder(17).to(input) + 1).reshape(input.shape)


def _equalize_reference(input):
    # Independent per-plane histogram: bincount instead of the batched scatter_add implementation, counting each
    # pixel in the 8-bit level its lookup reads, as PIL does.
    count_dtype = torch.float64 if input.dtype == torch.float64 else torch.float32
    planes = input.reshape(input.shape[0] * input.shape[1], -1)
    outputs = []
    for plane in planes:
        scaled = plane * 255.0
        indices = scaled.long().clamp(0, 255)
        hist = torch.bincount(indices, minlength=256).to(count_dtype)
        last_count = hist[hist.nonzero()[-1, 0]]
        step = torch.div(hist.sum() - last_count, 255, rounding_mode="trunc")
        lut = torch.div(
            hist.cumsum(0) + torch.div(step, 2, rounding_mode="trunc"), step.clamp(min=1), rounding_mode="trunc"
        )
        lut = torch.cat([torch.zeros_like(lut[:1]), lut[:-1]]).clamp(0, 255).to(input.dtype)
        # A plane whose step is 0 comes back as it is.
        outputs.append(torch.where(step == 0, plane, lut[scaled.long()] / 255.0))
    return torch.stack(outputs).reshape(input.shape)


class TestEmptyIntensity(BaseTester):
    @pytest.mark.parametrize("name", _FUNCTIONS)
    @pytest.mark.parametrize("leading", [(0,), (2, 0), (0, 2), (2, 1, 0)])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_empty_shape_and_backward_4429(self, name, leading, transpose, device, dtype):
        image = torch.empty((*leading, 3, *_spatial_shape(name)), device=device, dtype=dtype)
        if transpose:
            image = image.transpose(-1, -2)
        image.requires_grad_()
        output = getattr(enhance, name)(image, *_arguments(name))
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == image.dtype
        assert output.numel() == 0
        output.sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape

    @pytest.mark.parametrize("name", _FUNCTIONS)
    @pytest.mark.parametrize("leading", [None, (), (1,), (2,), (2, 1, 2)])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_nonempty_rank_interpretation_4429(self, name, leading, transpose, device, dtype):
        spatial = _spatial_shape(name)
        shape = spatial if leading is None else (*leading, 3, *spatial)
        image = _input(shape, device, dtype)
        if transpose:
            image = image.transpose(-1, -2)
        channels = 1 if leading is None else 3
        canonical = image.reshape(-1, channels, *image.shape[-len(spatial) :])
        fn = getattr(enhance, name)
        expected = fn(canonical, *_arguments(name)).reshape(image.shape)
        output = fn(image, *_arguments(name))
        assert output.shape == image.shape
        self.assert_close(output, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("name", _FUNCTIONS)
    def test_invalid_planes_4429(self, name, device, dtype):
        shape = (0, 3, *_spatial_shape(name))
        for axis in range(1, len(shape)):
            invalid = list(shape)
            invalid[axis] = 0
            with pytest.raises(ValueError):
                getattr(enhance, name)(torch.empty(invalid, device=device, dtype=dtype), *_arguments(name))
        # In a minimum-rank tensor, the first dimension is spatial, not an empty batch.
        invalid = (0, *_spatial_shape(name)[1:])
        with pytest.raises(ValueError):
            getattr(enhance, name)(torch.empty(invalid, device=device, dtype=dtype), *_arguments(name))

    @pytest.mark.parametrize("name", _FUNCTIONS)
    def test_invalid_rank_and_type_4429(self, name, device, dtype):
        for shape in [(), (3,)]:
            with pytest.raises(ValueError):
                getattr(enhance, name)(torch.ones(shape, device=device, dtype=dtype), *_arguments(name))
        with pytest.raises(TypeError):
            getattr(enhance, name)([1.0], *_arguments(name))

    @pytest.mark.parametrize("batch", [0, 2])
    @pytest.mark.parametrize("form", ["scalar", "one", "sample", "channel"])
    def test_posterize_parameter_forms_4429(self, batch, form, device, dtype):
        image = _input((2, batch, 3, 5, 7), device, dtype).requires_grad_()
        count = 2 * batch
        if form == "scalar":
            bits = 4
            mask = torch.zeros((count, 3, 1, 1), device=device, dtype=dtype)
        elif form == "one":
            bits = torch.tensor([8])
            mask = torch.ones((count, 3, 1, 1), device=device, dtype=dtype)
        elif form == "sample":
            bits = torch.arange(count).remainder(3) * 4
            mask = (bits == 8).to(image).reshape(count, 1, 1, 1).expand(count, 3, 1, 1)
        else:
            bits = (torch.arange(count * 3).remainder(3) * 4).reshape(count, 3)
            mask = (bits == 8).to(image).reshape(count, 3, 1, 1)
        output = enhance.posterize(image, bits)
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == dtype
        weights = _weights(image)
        (output * weights).sum().backward()
        assert image.grad is not None
        expected_grad = (mask.expand(count, 3, 5, 7) * weights.reshape(count, 3, 5, 7)).reshape(image.shape)
        self.assert_close(image.grad, expected_grad, rtol=0, atol=0)
        if batch:
            canonical = image.detach().reshape(count, 3, 5, 7)
            expected = []
            for index in range(count):
                per_image_bits = bits if form in ("scalar", "one") else bits[index : index + 1]
                expected.append(enhance.posterize(canonical[index : index + 1], per_image_bits))
            self.assert_close(output, torch.cat(expected).reshape(image.shape), rtol=0, atol=0)

    @pytest.mark.parametrize("batch", [0, 2])
    @pytest.mark.parametrize("form", ["scalar", "sample"])
    def test_sharpness_parameter_forms_4429(self, batch, form, device, dtype):
        image = _input((2, batch, 3, 5, 7), device, dtype).requires_grad_()
        count = 2 * batch
        factor = 0.5 if form == "scalar" else torch.linspace(0.2, 1.5, count)
        output = enhance.sharpness(image, factor)
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == dtype
        (output * _weights(image)).sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape
        if batch:
            canonical = image.detach().reshape(count, 3, 5, 7)
            expected = [
                enhance.sharpness(canonical[index : index + 1], factor if form == "scalar" else factor[index])
                for index in range(count)
            ]
            self.assert_close(output, torch.cat(expected).reshape(image.shape))

    def test_empty_parameters_are_validated_4429(self, device, dtype):
        image = torch.empty(0, 3, 6, 8, device=device, dtype=dtype)
        with pytest.raises(TypeError, match="bits type"):
            enhance.posterize(image, 4.0)
        for bits in [torch.tensor([4, 8]), torch.empty(0, 2, dtype=torch.long)]:
            with pytest.raises(AssertionError, match="equal between bits and input"):
                enhance.posterize(image, bits)
        with pytest.raises(AssertionError, match="batch size shall match"):
            enhance.sharpness(image, torch.empty(0, 1))
        # A (1,) factor applies to every image, none here (#6663).
        assert enhance.sharpness(image, torch.tensor([0.5])).shape == image.shape

    @pytest.mark.parametrize("spatial", [(2, 8), (6, 2)])
    def test_small_empty_sharpness_is_rejected_4429(self, spatial, device, dtype):
        with pytest.raises(RuntimeError, match="Kernel size"):
            enhance.sharpness(torch.empty(0, 3, *spatial, device=device, dtype=dtype), 0.5)

    @pytest.mark.parametrize("volume", [False, True])
    @pytest.mark.parametrize("plane_size", [255, 256, 429])
    def test_equalize_independent_planes_4429(self, volume, plane_size, device, dtype):
        spatial = {255: (3, 5, 17), 256: (2, 8, 16), 429: (3, 11, 13)}[plane_size]
        if not volume:
            spatial = {255: (5, 51), 256: (16, 16), 429: (13, 33)}[plane_size]
        indices = torch.arange(plane_size)
        levels = torch.tensor([0.0, 0.125, 0.375, 0.875])
        channel0 = levels[indices.remainder(4)]
        channel1 = levels[(indices * indices + 3 * indices + 1).remainder(4)]
        image = torch.stack([channel0, channel1]).reshape(1, 2, *spatial).to(device=device, dtype=dtype)
        image.requires_grad_()
        reference_input = image.detach().clone().requires_grad_()
        fn = enhance.equalize3d if volume else enhance.equalize
        output = fn(image)
        expected = _equalize_reference(reference_input)
        self.assert_close(output, expected, rtol=0, atol=0)
        weights = _weights(image)
        (output * weights).sum().backward()
        (expected * weights).sum().backward()
        self.assert_close(image.grad, reference_input.grad, rtol=0, atol=0)
        if plane_size == 429:
            assert not torch.equal(output, image)
            if volume:
                per_slice = torch.stack([enhance.equalize(image[:, :, depth]) for depth in range(spatial[0])], 2)
                assert not torch.equal(output, per_slice)

    @pytest.mark.parametrize("name", _FUNCTIONS)
    @pytest.mark.parametrize("batch", [0, 2])
    def test_dynamo_shape_and_values_4429(self, name, batch, device, dtype, torch_optimizer):
        image = _input((2, batch, 3, *_spatial_shape(name)), device, dtype)
        fn = getattr(enhance, name)
        expected = fn(image, *_arguments(name))
        optimized = torch_optimizer(fn)
        output = optimized(image, *_arguments(name))
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == dtype
        self.assert_close(output, expected)


class TestClipUnitFreshBuffer(BaseTester):
    # adjust_brightness and adjust_contrast clamp their own fresh result in place when no gradient is recorded, so a
    # batch-32 call allocates one image-sized temporary fewer. The caller's tensor is never modified, and the values
    # equal the out-of-place clamp, as do the gradients away from a bound (TestUnitRangeClampGradient has those on it).
    _REFERENCE = {
        "adjust_brightness": lambda image, factor: torch.clamp(image + factor.view(-1, 1, 1, 1), 0.0, 1.0),
        "adjust_contrast": lambda image, factor: torch.clamp(image * factor.view(-1, 1, 1, 1), 0.0, 1.0),
    }

    @pytest.mark.parametrize("op", sorted(_REFERENCE))
    def test_input_unmodified_and_values_match_with_and_without_a_gradient(self, device, dtype, op):
        fn = getattr(enhance, op)
        reference = self._REFERENCE[op]
        image = torch.linspace(-0.5, 1.5, 2 * 3 * 4 * 4, device=device, dtype=dtype).reshape(2, 3, 4, 4)
        original = image.clone()
        factor = torch.tensor([0.3, 1.4], device=device, dtype=dtype)
        with torch.no_grad():
            out_no_grad = fn(image, factor)
        out_plain = fn(image, factor)
        leaf = image.clone().requires_grad_()
        out_grad = fn(leaf, factor)
        assert torch.equal(image, original)
        assert torch.equal(out_no_grad, out_plain)
        assert torch.equal(out_no_grad, out_grad.detach())
        self.assert_close(out_no_grad, reference(image, factor))

        ref_leaf = image.clone().requires_grad_()
        reference(ref_leaf, factor).sum().backward()
        out_grad.sum().backward()
        assert leaf.grad is not None
        self.assert_close(leaf.grad, ref_leaf.grad)

    def test_reuses_the_buffer_only_when_no_derivative_can_be_asked_for(self, device, dtype):
        fresh = torch.linspace(-0.5, 1.5, 8, device=device, dtype=dtype)
        expected = fresh.clamp(0.0, 1.0)
        unrecorded = fresh.clone()
        out = _clip_unit_fresh(unrecorded)
        assert out is unrecorded
        assert torch.equal(out, expected)
        recorded = fresh.clone().requires_grad_()
        out = _clip_unit_fresh(recorded)
        assert out is not recorded
        assert torch.equal(out, expected)
        with torch.no_grad():
            detached = recorded.clone()
            assert _clip_unit_fresh(detached) is detached
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(fresh.clone(), torch.ones_like(fresh))
                assert _clip_unit_fresh(dual) is not dual
                assert torch.equal(dual, fresh)

    @pytest.mark.parametrize("op", sorted(_REFERENCE))
    @pytest.mark.parametrize("batch", [0, 3])
    def test_vmap_keeps_the_batching_rule(self, device, dtype, op, batch):
        # vmap has a batching rule for clamp but not for clamp_, whose fallback loops over the batch and rejects an
        # empty one, so a transformed call keeps the out-of-place clamp. With the fallback disabled, reaching it raises.
        fn = getattr(enhance, op)
        image = torch.rand(batch, 3, 4, 4, device=device, dtype=dtype)
        functorch = torch._C._functorch
        fallback_enabled = functorch._is_vmap_fallback_enabled()
        functorch._set_vmap_fallback_enabled(False)
        try:
            out = torch.vmap(lambda frame: fn(frame, 0.2))(image)
        finally:
            functorch._set_vmap_fallback_enabled(fallback_enabled)
        self.assert_close(out, fn(image, 0.2))

    @requires_torchscript
    @pytest.mark.parametrize("op", sorted(_REFERENCE))
    def test_jit(self, device, dtype, op):
        # TorchScript cannot compile the functorch query, so the scripted functions and modules skip the in-place clamp.
        fn = getattr(enhance, op)
        module = {"adjust_brightness": enhance.AdjustBrightness, "adjust_contrast": enhance.AdjustContrast}[op]
        image = torch.linspace(-0.5, 1.5, 2 * 3 * 4 * 4, device=device, dtype=dtype).reshape(2, 3, 4, 4)
        original = image.clone()
        factor = torch.tensor([0.3, 1.4], device=device, dtype=dtype)
        expected = self._REFERENCE[op](image, factor)
        self.assert_close(torch.jit.script(fn)(image, factor), expected)
        self.assert_close(torch.jit.script(module(factor))(image), expected)
        assert torch.equal(image, original)

    @pytest.mark.parametrize("op", sorted(_REFERENCE))
    def test_integer_image_with_checks_disabled_keeps_the_promoting_clamp(self, device, op):
        # With checks disabled an integer image reaches the clamp. Its float bounds promote the result to float32,
        # which an in-place clamp cannot do, so that image keeps the out-of-place clamp and its float32 output.
        fn = getattr(enhance, op)
        image = torch.randint(0, 256, (2, 3, 4, 4), device=device, dtype=torch.uint8)
        original = image.clone()
        factor = torch.tensor([0.3, 1.4], device=device)
        was_enabled = are_checks_enabled()
        disable_checks()
        try:
            out = fn(image, factor)
        finally:
            if was_enabled:
                enable_checks()
        assert torch.equal(image, original)
        assert out.dtype == torch.float32
        self.assert_close(out, self._REFERENCE[op](image, factor.to(torch.uint8)))

    # adjust_gamma clamps its fresh result in place too, on the Python-scalar path and on the tensor path. Its input
    # stays positive (a negative pixel has no real power, and a black one has its own gradient pins elsewhere) and
    # reaches above 1, so a clamp of the caller's tensor would show.
    @pytest.mark.parametrize("gamma", [0.5, 2.2, "per-image"])
    def test_adjust_gamma_input_unmodified_and_values_match_with_and_without_a_gradient(self, device, dtype, gamma):
        image = torch.linspace(0.05, 1.5, 2 * 3 * 4 * 4, device=device, dtype=dtype).reshape(2, 3, 4, 4)
        original = image.clone()
        if gamma == "per-image":
            gamma = torch.tensor([0.5, 2.2], device=device, dtype=dtype)
            exponent = gamma.view(-1, 1, 1, 1)
        else:
            exponent = gamma

        def reference(x):
            return torch.clamp(1.5 * x**exponent, 0.0, 1.0)

        with torch.no_grad():
            out_no_grad = enhance.adjust_gamma(image, gamma, 1.5)
        out_plain = enhance.adjust_gamma(image, gamma, 1.5)
        leaf = image.clone().requires_grad_()
        out_grad = enhance.adjust_gamma(leaf, gamma, 1.5)
        assert torch.equal(image, original)
        assert torch.equal(out_no_grad, out_plain)
        assert torch.equal(out_no_grad, out_grad.detach())
        self.assert_close(out_no_grad, reference(image))

        ref_leaf = image.clone().requires_grad_()
        reference(ref_leaf).sum().backward()
        out_grad.sum().backward()
        assert leaf.grad is not None
        # A product that rounds onto the bound keeps its gradient here but not in torch.clamp; the gradient at the
        # bounds is pinned in TestUnitRangeClampGradient.
        away = out_no_grad != 1.0
        self.assert_close(leaf.grad[away], ref_leaf.grad[away])

    # A Python-scalar gamma takes the scalar path in float32 and float64; a per-sample gamma takes the tensor path.
    @pytest.mark.parametrize("gamma", ["scalar", "per-sample"])
    @pytest.mark.parametrize("batch", [0, 3])
    def test_adjust_gamma_vmap_keeps_the_batching_rule(self, device, dtype, batch, gamma):
        image = torch.rand(batch, 3, 4, 4, device=device, dtype=dtype)
        if gamma == "scalar":
            gammas = torch.full((batch,), 2.2, device=device, dtype=dtype)
        else:
            gammas = torch.rand(batch, device=device, dtype=dtype) + 0.5

        def per_frame(frame, frame_gamma):
            return enhance.adjust_gamma(frame, 2.2 if gamma == "scalar" else frame_gamma, 1.5)

        functorch = torch._C._functorch
        fallback_enabled = functorch._is_vmap_fallback_enabled()
        functorch._set_vmap_fallback_enabled(False)
        try:
            out = torch.vmap(per_frame)(image, gammas)
        finally:
            functorch._set_vmap_fallback_enabled(fallback_enabled)
        self.assert_close(out, enhance.adjust_gamma(image, gammas, 1.5))


def _black_grey_white(device, dtype) -> Tensor:
    row = torch.tensor([0.0, 0.25, 0.5, 1.0], device=device, dtype=dtype)
    return row.view(1, 1, 1, 4).expand(1, 3, 4, 4).contiguous()


def _no_shift(image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return (image.new_zeros(image.shape[0]),) * 3


class TestUnitRangeClampGradient(BaseTester):
    # Valid images hold exact 0 and 1 pixels, and torch.clamp's derivative at a bound is 1 on torch 2.5.1 and 2.9.1 and
    # 0 on 2.14 (#6296). These ops clamp with _clamp_unit_range, so a result on the closed range [0, 1] keeps the
    # derivative of the arithmetic on every torch version, and a result outside it gets the bound and a zero gradient.
    # These pins fail with a plain clamp only on a recent torch; the 2.5.1 leg shows that the two sides agree.
    _AT_IDENTITY = {
        "adjust_brightness": lambda x: enhance.adjust_brightness(x, 0.0),
        "adjust_contrast": lambda x: enhance.adjust_contrast(x, 1.0),
        "adjust_brightness_accumulative": lambda x: enhance.adjust_brightness_accumulative(x, 1.0),
        "adjust_contrast_with_mean_subtraction": lambda x: enhance.adjust_contrast_with_mean_subtraction(x, 1.0),
        "adjust_saturation_with_gray_subtraction": lambda x: enhance.adjust_saturation_with_gray_subtraction(x, 1.0),
        "adjust_gamma_scalar": lambda x: enhance.adjust_gamma(x, 1.0),
        "adjust_gamma_tensor": lambda x: enhance.adjust_gamma(x, x.new_tensor([1.0])),
        "sharpness": lambda x: enhance.sharpness(x, 1.0),
        "shift_rgb": lambda x: enhance.shift_rgb(x, *_no_shift(x)),
        "solarize": lambda x: enhance.solarize(x, 2.0, 0.0),
    }

    # The gradient at the pixels 0, 0.25, 0.5, 1.
    _AWAY_FROM_IDENTITY = {
        "adjust_brightness_lands_on_1": (lambda x: enhance.adjust_brightness(x, 0.5), [1.0, 1.0, 1.0, 0.0]),
        "adjust_brightness_lands_on_0": (lambda x: enhance.adjust_brightness(x, -0.25), [0.0, 1.0, 1.0, 1.0]),
        "adjust_contrast": (lambda x: enhance.adjust_contrast(x, 1.5), [1.5, 1.5, 1.5, 0.0]),
        "adjust_brightness_accumulative": (
            lambda x: enhance.adjust_brightness_accumulative(x, 1.5),
            [1.5, 1.5, 1.5, 0.0],
        ),
        "adjust_gamma_root": (lambda x: enhance.adjust_gamma(x, 0.5), [0.0, 1.0, 0.5**0.5, 0.5]),
        "adjust_gamma_root_tensor": (lambda x: enhance.adjust_gamma(x, x.new_tensor([0.5])), [0.0, 1.0, 0.5**0.5, 0.5]),
        "adjust_gamma_square": (lambda x: enhance.adjust_gamma(x, 2.0), [0.0, 0.5, 1.0, 2.0]),
        "adjust_log": (enhance.adjust_log, [1 / (v * log(2.0)) for v in (1.0, 1.25, 1.5, 2.0)]),
        "adjust_log_inv": (lambda x: enhance.adjust_log(x, inv=True), [log(2.0) * 2**v for v in (0.0, 0.25, 0.5, 1.0)]),
        "solarize_additions_0": (lambda x: enhance.solarize(x, 0.6, 0.0), [1.0, 1.0, 1.0, -1.0]),
        "solarize_lands_on_0": (lambda x: enhance.solarize(x, 0.6, -0.25), [0.0, 1.0, 1.0, -1.0]),
        "shift_rgb": (lambda x: enhance.shift_rgb(x, *(s + 0.5 for s in _no_shift(x))), [1.0, 1.0, 1.0, 0.0]),
    }

    # A pixel with a zero channel has a saturation of exactly 1 in float32, and a grey or black pixel one of exactly 0.
    # No two smallest channels tie: the half-precision path goes through HSV, where the hue of such a pixel moves the
    # gradient between them on every torch version.
    _COLOURED = (
        (1.0, 0.5, 0.0),
        (0.5, 0.25, 0.0),
        (0.5, 0.25, 0.125),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.5, 0.25),
    )

    @pytest.mark.parametrize("op", sorted(_AT_IDENTITY))
    def test_convention_identity_factor_keeps_the_identity_gradient(self, device, dtype, op):
        image = _black_grey_white(device, dtype).requires_grad_()
        out = self._AT_IDENTITY[op](image)
        (grad,) = torch.autograd.grad(out.sum(), image)
        self.assert_close(out, image)
        self.assert_close(grad, torch.ones_like(image))

    @pytest.mark.parametrize("op", sorted(_AWAY_FROM_IDENTITY))
    def test_convention_result_on_a_bound_keeps_the_derivative_of_the_arithmetic(self, device, dtype, op):
        call, expected = self._AWAY_FROM_IDENTITY[op]
        image = _black_grey_white(device, dtype).requires_grad_()
        (grad,) = torch.autograd.grad(call(image).sum(), image)
        expected = image.new_tensor(expected).view(1, 1, 1, 4).expand_as(image)
        self.assert_close(grad, expected)

    @pytest.mark.parametrize("factor", [0.0, 0.5])
    def test_sharpness_keeps_the_smoothed_gradient_on_a_black_image(self, device, dtype, factor):
        # Both clamps sit on their bound. The smoothed copy reads the 3 x 3 around each pixel of the inner 3 x 3 and the
        # border keeps the input, so the expected gradient is the kernel summed over the pixels that read each position.
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=dtype, requires_grad=True)
        (grad,) = torch.autograd.grad(enhance.sharpness(image, factor).sum(), image)
        kernel = image.new_tensor([[1.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 1.0]]).view(1, 1, 3, 3) / 13
        reads = torch.nn.functional.conv2d(torch.ones(1, 1, 3, 3, device=device, dtype=dtype), kernel, padding=2)
        blended = torch.full_like(image, 1.0)
        blended[..., 1:4, 1:4] = factor
        self.assert_close(grad, blended + (1.0 - factor) * reads)

    def test_saturation_keeps_the_identity_gradient_of_a_coloured_image(self, device, dtype):
        image = torch.tensor(self._COLOURED, device=device, dtype=dtype).T.view(1, 3, 1, 6).requires_grad_()
        out = enhance.adjust_saturation(image, 1.0)
        (grad,) = torch.autograd.grad(out.sum(), image)
        self.assert_close(out, image)
        self.assert_close(grad, torch.ones_like(image))

    def test_saturation_raw_keeps_the_gradient_of_the_saturation_channel(self, device, dtype):
        # Saturation 0, 0.5 and 1 at factor 1 pass through; hue and value are not clamped.
        image = torch.tensor(
            [[[[3.0, 3.0, 3.0]], [[0.0, 0.5, 1.0]], [[1.0, 1.0, 1.0]]]], device=device, dtype=dtype
        ).requires_grad_()
        (grad,) = torch.autograd.grad(enhance.adjust_saturation_raw(image, 1.0).sum(), image)
        self.assert_close(grad, torch.ones_like(image))

    @pytest.mark.parametrize("op", ["adjust_brightness", "adjust_contrast"])
    def test_factor_gradient_follows_the_image_gradient_at_a_bound(self, device, dtype, op):
        # The clamp is one selection for the whole result, so a factor on a pixel that lands on a bound keeps its
        # derivative too: 1 for the additive brightness, the pixel for the multiplicative contrast.
        image = _black_grey_white(device, dtype)
        neutral = 0.0 if op == "adjust_brightness" else 1.0
        factor = torch.tensor([neutral], device=device, dtype=dtype, requires_grad=True)
        (grad,) = torch.autograd.grad(getattr(enhance, op)(image, factor).sum(), factor)
        expected = image.numel() if op == "adjust_brightness" else image.sum().item()
        self.assert_close(grad, torch.tensor([expected], device=device, dtype=dtype))

    @pytest.mark.parametrize("op", ["adjust_brightness", "adjust_contrast", "adjust_brightness_accumulative"])
    def test_no_clamp_means_no_selection(self, device, dtype, op):
        # clip_output=False has no bound, so a value outside [0, 1] keeps its gradient.
        image = torch.tensor([-0.5, 0.0, 1.0, 1.5], device=device, dtype=dtype).view(1, 1, 1, 4).requires_grad_()
        factor = 0.0 if op == "adjust_brightness" else 1.0
        out = getattr(enhance, op)(image, factor, clip_output=False)
        (grad,) = torch.autograd.grad(out.sum(), image)
        self.assert_close(out, image)
        self.assert_close(grad, torch.ones_like(image))

    @pytest.mark.parametrize("op", sorted(_AT_IDENTITY))
    def test_values_outside_the_range_get_the_bound_and_a_zero_gradient(self, device, dtype, op):
        # The first row is on the border, which sharpness leaves to the input; only the other rows mix neighbours.
        row = torch.tensor([-0.5, -2.0, 1.5, 3.0], device=device, dtype=dtype)
        image = row.view(1, 1, 1, 4).expand(1, 3, 3, 4).contiguous()
        leaf = image.clone().requires_grad_()
        out = self._AT_IDENTITY[op](leaf)
        with torch.no_grad():
            no_grad = self._AT_IDENTITY[op](image)
        assert torch.equal(out[..., 0, :], no_grad[..., 0, :])
        assert torch.equal(out[..., 0, :], image[..., 0, :].clamp(0.0, 1.0))
        (grad,) = torch.autograd.grad(out[..., 0, :].sum(), leaf)
        assert torch.equal(grad[..., 0, :], torch.zeros_like(grad[..., 0, :]))

    @pytest.mark.parametrize("forward_mode", ["jvp", "dual"])
    @pytest.mark.parametrize("grad_enabled", [False, True])
    @pytest.mark.parametrize("op", sorted(_AT_IDENTITY))
    def test_forward_mode_keeps_the_tangent_at_the_bounds(self, device, dtype, op, forward_mode, grad_enabled):
        image = _black_grey_white(device, dtype)
        tangent = torch.full_like(image, 3.0)
        call = self._AT_IDENTITY[op]
        with torch.set_grad_enabled(grad_enabled):
            if forward_mode == "jvp":
                values, actual = torch.func.jvp(call, (image,), (tangent,))
            else:
                with torch.autograd.forward_ad.dual_level():
                    dual = torch.autograd.forward_ad.make_dual(image, tangent)
                    values, actual = torch.autograd.forward_ad.unpack_dual(call(dual))
        self.assert_close(values, image)
        self.assert_close(actual, tangent)

    @requires_torchscript
    @pytest.mark.parametrize(
        "name", ["adjust_brightness", "adjust_contrast", "adjust_gamma", "adjust_log", "shift_rgb"]
    )
    def test_scripted_call_keeps_the_gradient_at_the_bounds(self, device, dtype, name):
        scripted = torch.jit.script(getattr(enhance, name))
        image = _black_grey_white(device, dtype).requires_grad_()
        if name == "shift_rgb":
            out = scripted(image, *_no_shift(image))
        elif name == "adjust_log":
            out = scripted(image)
        else:
            out = scripted(image, 0.0 if name == "adjust_brightness" else 1.0)
        (grad,) = torch.autograd.grad(out.sum(), image)
        expected = 1 / ((1 + image.detach()) * log(2.0)) if name == "adjust_log" else torch.ones_like(image)
        self.assert_close(grad, expected)

    # adjust_brightness and adjust_contrast raised on the base as well: they reach _clip_unit_fresh, which took the
    # in-place clamp only in the check under no_grad. The other nine traced on the base. adjust_gamma raised from #6255
    # until #6772: its black-pixel mask followed the grad mode as well.
    _CAPTURED = {
        "adjust_gamma": lambda x: enhance.adjust_gamma(x, 0.5, 1.5),
        "adjust_brightness": lambda x: enhance.adjust_brightness(x, 0.1),
        "adjust_contrast": lambda x: enhance.adjust_contrast(x, 1.2),
        "adjust_brightness_accumulative": lambda x: enhance.adjust_brightness_accumulative(x, 1.2),
        "adjust_contrast_with_mean_subtraction": lambda x: enhance.adjust_contrast_with_mean_subtraction(x, 1.2),
        "adjust_saturation_with_gray_subtraction": lambda x: enhance.adjust_saturation_with_gray_subtraction(x, 1.2),
        "adjust_saturation": lambda x: enhance.adjust_saturation(x, 1.2),
        "adjust_saturation_raw": lambda x: enhance.adjust_saturation_raw(x, 1.2),
        "adjust_log": enhance.adjust_log,
        "sharpness": lambda x: enhance.sharpness(x, 1.0),
        "shift_rgb": lambda x: enhance.shift_rgb(x, *_no_shift(x)),
        "solarize": lambda x: enhance.solarize(x, 0.5, 0.1),
    }

    @requires_torchscript
    @pytest.mark.parametrize("op", sorted(_CAPTURED))
    def test_trace_of_a_module_with_parameters_passes_its_check(self, device, dtype, op):
        # A parameter gives the op an input that requires grad, and torch.jit.trace checks its graph again under
        # no_grad: a clamp that follows the grad mode records two different graphs, and the trace raises
        # TracingCheckError.
        call = self._CAPTURED[op]

        class ConvThenOp(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 1, bias=False)
                torch.nn.init.dirac_(self.conv.weight)

            def forward(self, x: Tensor) -> Tensor:
                return call(self.conv(x))

        module = ConvThenOp().to(device, dtype)
        image = _black_grey_white(device, dtype)
        traced = torch.jit.trace(module, (image,))
        self.assert_close(traced(image), call(image))

    @pytest.mark.parametrize("op", sorted(_AT_IDENTITY))
    def test_vmap_of_grad_keeps_the_identity_gradient(self, device, dtype, op):
        image = _black_grey_white(device, dtype)[0]
        grads = torch.vmap(torch.func.grad(lambda x: self._AT_IDENTITY[op](x[None]).sum()))(image[None])
        self.assert_close(grads, torch.ones_like(grads))

    def test_integer_image_with_checks_disabled_keeps_the_integer_bounds(self, device):
        # shift_rgb and adjust_saturation_raw clamp an integer result with integer bounds, which keep its dtype.
        image = torch.randint(0, 256, (2, 3, 4, 4), device=device, dtype=torch.uint8)
        shift = torch.ones(2, device=device)
        was_enabled = are_checks_enabled()
        disable_checks()
        try:
            shifted = enhance.shift_rgb(image, shift, shift, shift)
        finally:
            if was_enabled:
                enable_checks()
        saturated = enhance.adjust_saturation_raw(image, 2.0)
        assert shifted.dtype == torch.uint8
        assert torch.equal(shifted, (image + 1).clamp(0, 1))
        assert saturated.dtype == torch.uint8
        assert torch.equal(saturated[:, 1], (image[:, 1] * 2).clamp(0, 1))

    @pytest.mark.parametrize("op", sorted(_AT_IDENTITY))
    def test_dynamo_gradient_at_the_bounds(self, device, dtype, op, torch_optimizer):
        image = _black_grey_white(device, dtype).requires_grad_()
        out = torch_optimizer(self._AT_IDENTITY[op], fullgraph=True)(image)
        (grad,) = torch.autograd.grad(out.sum(), image)
        self.assert_close(out, image)
        self.assert_close(grad, torch.ones_like(image))

    @pytest.mark.parametrize("factor_shape", [(2, 3), (2, 3, 1, 1)])
    @pytest.mark.parametrize("fn", [kornia.enhance.adjust_saturation_raw, kornia.enhance.adjust_hue_raw])
    def test_factor_per_channel_raises(self, fn, factor_shape, device, dtype):
        img = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        factor = torch.ones(factor_shape, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="one value per image"):
            fn(img, factor)

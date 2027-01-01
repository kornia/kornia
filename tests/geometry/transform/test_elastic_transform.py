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

import pytest
import torch
import torch.nn.functional as F

from kornia.geometry.transform import elastic_transform2d
from kornia.geometry.transform.elastic_transform import _elastic_displacement, _elastic_transform_points2d

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamo_is_available,
    skip_unsupported_autocast,
    supports_2d_border_padding,
)


def _row_spread_std(out: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    # weighted standard deviation (over interior rows) of the displaced energy,
    # i.e. how far the affected region spreads vertically.
    energy = (out[0, 0, 1:-1] - reference[0, 0, 1:-1]).abs().sum(dim=1)
    rows = torch.arange(energy.shape[0], dtype=energy.dtype, device=energy.device)
    weights = energy / energy.sum()
    mean = (weights * rows).sum()
    return (weights * (rows - mean) ** 2).sum().sqrt()


class TestElasticTransformAutocast(BaseTester):
    """A caller's autocast region does not reach the displacement field and the identity grid (#6601)."""

    # Exact where in and out of the region run the same arithmetic on one device.

    @staticmethod
    def _inputs(device):
        generator = torch.Generator().manual_seed(0)
        image = torch.rand(1, 1, 256, 256, generator=generator).to(device)
        return image, (torch.rand(1, 2, 256, 256, generator=generator) * 2 - 1).to(device)

    @pytest.mark.parametrize("input_dtype", ["float32", "half"])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_warp_6601(self, input_dtype, autocast_dtype, device):
        # 0.018 off on a [0, 1] image in bfloat16, and still float32: nearly all of it from the convolutions of
        # filter2d_separable, the rest from F.affine_grid. A half image and field of the region's dtype run in float32
        # since #6608, in the region too.
        skip_unsupported_autocast(device, autocast_dtype)
        half = getattr(torch, autocast_dtype)
        image, noise = (x.to(half if input_dtype == "half" else torch.float32) for x in self._inputs(device))
        expected = elastic_transform2d(image, noise)
        with torch.autocast(device.type, dtype=half):
            actual = elastic_transform2d(image, noise)
        assert actual.dtype == image.dtype
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    @pytest.mark.parametrize("half_image", [True, False], ids=["half-image", "half-noise"])
    def test_mixed_dtypes_stay_in_the_image_dtype_in_a_region_6601(self, half_image, autocast_dtype, device):
        # A mix raises outside the region and runs in it; the result stays in the image dtype, as autocast left it.
        skip_unsupported_autocast(device, autocast_dtype)
        half = getattr(torch, autocast_dtype)
        image, noise = self._inputs(device)
        image, noise = (image.to(half), noise) if half_image else (image, noise.to(half))
        with torch.autocast(device.type, dtype=half):
            actual = elastic_transform2d(image, noise)
        assert actual.dtype == image.dtype

    def test_region_of_the_other_half_dtype_still_runs_6601(self, device):
        # The field leaves autocast, so its float16 convolution output reaches torch.cat in a bfloat16 region: the cat
        # stays under the guard, where it would otherwise raise "Unexpected floating ScalarType".
        skip_unsupported_autocast(device, "bfloat16")
        image, noise = self._inputs(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = elastic_transform2d(image, noise.to(torch.float16))
        assert actual.dtype == torch.float32

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_dynamo_in_a_region_6601(self, autocast_dtype, device, torch_optimizer, optimizer_backend):
        # Compiled on MPS, the field's convolution under the nested guard raised, so the guard is skipped there and the
        # call must run (_convolution_outside_autocast).
        if optimizer_backend == "jit":
            pytest.skip("elastic_transform2d does not script")
        skip_unsupported_autocast(device, autocast_dtype)
        image, noise = self._inputs(device)
        op = torch_optimizer(elastic_transform2d)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = op(image, noise)
        assert actual.dtype == torch.float32
        if device.type == "mps":
            return
        # Compiled and eager differ by up to 2.4e-05 here; a region reaching the field gives 1.7e-03 or more.
        expected = elastic_transform2d(image, noise)
        self.assert_close(actual, expected, rtol=0, atol=1e-4)
        self.assert_close(op(image, noise), expected, rtol=0, atol=1e-4)


class TestElasticTransform(BaseTester):
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("direction", [-1, 1])
    def test_displacement_outside_image(self, device, dtype, padding_mode, align_corners, mode, axis, direction):
        if padding_mode == "border" and not supports_2d_border_padding(device):
            pytest.skip("MPS 2D grid_sample lacks 'border' padding")
        image = torch.arange(1, 6, device=device, dtype=dtype).view(1, 1, 1, 5).expand(2, 2, 5, 5).clone()
        rows = {
            "zeros": [3.0, 4.0, 5.0, 0.0, 0.0],
            "border": [3.0, 4.0, 5.0, 5.0, 5.0],
            "reflection": [3.0, 4.0, 5.0, 4.0, 3.0] if align_corners else [3.0, 4.0, 5.0, 5.0, 4.0],
        }
        expected = torch.tensor(rows[padding_mode], device=device, dtype=dtype).view(1, 1, 1, 5).expand_as(image)
        if direction == -1:
            image, expected = image.flip(-1), expected.flip(-1)
        if axis == 1:
            image, expected = image.transpose(-2, -1), expected.transpose(-2, -1)
        noise = torch.zeros(2, 2, 5, 5, device=device, dtype=dtype)
        noise[:, axis] = direction
        # A constant displacement of two pixels; the 1-tap Gaussian leaves the field unchanged.
        scale = 1.0 if align_corners else 0.8
        output = elastic_transform2d(
            image,
            noise,
            kernel_size=(1, 1),
            sigma=(1.0, 1.0),
            alpha=(scale, scale),
            align_corners=align_corners,
            mode=mode,
            padding_mode=padding_mode,
        )
        # A rounded float16 grid can land just inside the zero-padding boundary (5 * 2**-9 here).
        tolerance = {"rtol": 1e-3, "atol": 1e-2} if dtype == torch.float16 else {}
        self.assert_close(output, expected, **tolerance)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_zero_padding_fractional_boundary(self, device, align_corners):
        image = torch.ones(1, 1, 5, 5, device=device)
        noise = torch.zeros(1, 2, 5, 5, device=device)
        noise[:, 0] = 1.0
        # Three quarters of a pixel beyond the final centre leaves one quarter of its bilinear weight.
        scale = 0.375 if align_corners else 0.3
        output = elastic_transform2d(
            image,
            noise,
            kernel_size=(1, 1),
            sigma=(1.0, 1.0),
            alpha=(scale, 0.0),
            align_corners=align_corners,
            padding_mode="zeros",
        )
        expected = torch.ones_like(image)
        expected[..., -1] = 0.25
        self.assert_close(output, expected)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_reflected_displacement_gradient(self, device, align_corners):
        image = torch.arange(1, 6, device=device, dtype=torch.float32).view(1, 1, 1, 5).expand(1, 1, 5, 5)
        noise = torch.zeros(1, 2, 5, 5, device=device)
        noise[:, 0] = 1.0
        noise.requires_grad_()
        # The last column samples strictly inside the reflected image, beyond normalized coordinate 1.
        scale = 1.15 if align_corners else 0.92
        output = elastic_transform2d(
            image,
            noise,
            kernel_size=(1, 1),
            sigma=(1.0, 1.0),
            alpha=(scale, 0.0),
            align_corners=align_corners,
            padding_mode="reflection",
        )
        gradient = torch.autograd.grad(output[..., -1].sum(), noise)[0]
        expected = torch.zeros_like(noise)
        expected[:, 0, :, -1] = -2.3
        self.assert_close(gradient, expected)

    def test_smoke(self, device, dtype):
        image = torch.rand(1, 4, 5, 5, device=device, dtype=dtype)
        noise = torch.rand(1, 2, 5, 5, device=device, dtype=dtype)
        assert elastic_transform2d(image, noise) is not None

    @pytest.mark.parametrize("batch, channels, height, width", [(1, 3, 3, 4), (2, 2, 2, 4), (1, 5, 4, 1)])
    def test_cardinality(self, device, dtype, batch, channels, height, width):
        shape = batch, channels, height, width
        img = torch.ones(shape, device=device, dtype=dtype)
        noise = torch.ones((batch, 2, height, width), device=device, dtype=dtype)
        assert elastic_transform2d(img, noise).shape == shape

    def test_exception(self, device, dtype):
        from kornia.core.exceptions import ShapeError, TypeCheckError

        ex = torch.ones(1, device=device, dtype=dtype)
        with pytest.raises(TypeCheckError) as errinfo:
            elastic_transform2d([0.0], ex)
        assert "Type mismatch: expected Tensor" in str(errinfo.value)

        with pytest.raises(TypeCheckError) as errinfo:
            elastic_transform2d(ex, 1)
        assert "Type mismatch: expected Tensor" in str(errinfo.value)

        img = torch.ones(1, 1, 1, device=device, dtype=dtype)
        noise = torch.ones(1, 2, 1, 1, device=device, dtype=dtype)
        with pytest.raises(ShapeError) as errinfo:
            elastic_transform2d(img, noise)
        assert "Shape dimension mismatch" in str(errinfo.value)

        img = torch.ones(1, 1, 1, 1, device=device, dtype=dtype)
        noise = torch.ones(2, 1, 1, device=device, dtype=dtype)
        with pytest.raises(ShapeError) as errinfo:
            elastic_transform2d(img, noise)
        assert "Shape dimension mismatch" in str(errinfo.value)

        img = torch.ones(1, 1, 1, 1, device=device, dtype=dtype)
        noise = torch.ones(1, 3, 1, 1, device=device, dtype=dtype)
        with pytest.raises(RuntimeError) as errinfo:
            elastic_transform2d(img, noise)
        assert "The size of tensor a (2) must match the size of tensor b (3)" in str(errinfo.value)

    @pytest.mark.parametrize(
        "kernel_size, sigma, alpha",
        [
            ((3, 3), (4.0, 4.0), (32.0, 32.0)),
            ((5, 3), (4.0, 8.0), (16.0, 32.0)),
            ((5, 5), torch.tensor([2.0, 8.0]), torch.tensor([16.0, 64.0])),
        ],
    )
    def test_valid_parameters(self, device, dtype, kernel_size, sigma, alpha):
        image = torch.rand(1, 4, 5, 5, device=device, dtype=dtype)
        noise = torch.rand(1, 2, 5, 5, device=device, dtype=dtype)
        if isinstance(sigma, torch.Tensor):
            sigma = sigma.to(device, dtype)
        if isinstance(alpha, torch.Tensor):
            alpha = alpha.to(device, dtype)
        assert elastic_transform2d(image, noise, kernel_size, sigma, alpha) is not None

    def test_values(self, device, dtype):
        image = torch.tensor(
            [[[[0.0018, 0.7521, 0.7550], [0.2053, 0.4249, 0.1369], [0.1027, 0.3992, 0.8773]]]],
            device=device,
            dtype=dtype,
        )

        noise = torch.ones(1, 2, 3, 3, device=device, dtype=dtype)

        expected = torch.tensor(
            [[[[0.0062, 0.7506, 0.7487], [0.2058, 0.4235, 0.1397], [0.1036, 0.3996, 0.8693]]]],
            device=device,
            dtype=dtype,
        )

        actual = elastic_transform2d(image, noise)
        # bfloat16's 7-bit mantissa makes the reference values intentionally rounded more
        # coarsely than float16/float32; retain a tolerance that covers that representation.
        tolerance = 1e-2 if dtype is torch.bfloat16 else 1e-3
        self.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_zero_displacement_is_identity(self, device, dtype, align_corners):
        """Zero displacement should preserve the input for either grid convention."""
        image = torch.arange(16.0, device=device, dtype=dtype).reshape(1, 1, 4, 4)
        noise = torch.zeros(1, 2, 4, 4, device=device, dtype=dtype)

        output = elastic_transform2d(
            image,
            noise,
            kernel_size=(3, 3),
            sigma=(1.0, 1.0),
            alpha=(1.0, 1.0),
            align_corners=align_corners,
        )

        self.assert_close(output, image)

    @pytest.mark.parametrize("requires_grad", [True, False])
    def test_gradcheck(self, device, requires_grad):
        image = torch.rand(1, 1, 3, 3, device=device, dtype=torch.float64, requires_grad=requires_grad)
        noise = torch.rand(1, 2, 3, 3, device=device, dtype=torch.float64, requires_grad=not requires_grad)
        assert self.gradcheck(
            elastic_transform2d, (image, noise), raise_exception=True, fast_mode=True, nondet_tol=1e-4
        )

    def test_convention_noise_channel0_is_x_positive_shifts_left(self, device, dtype):
        # noise channel 0 is the x-sampling-offset channel; a positive constant value there
        # shifts image content LEFT (not right, and not channel 1/y). test_values uses a
        # symmetric (both-channels-equal) noise tensor and so cannot discriminate this.
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=dtype)
        image[0, 0, 2, 2] = 1.0
        noise = torch.zeros(1, 2, 5, 5, device=device, dtype=dtype)
        noise[0, 0] = 0.5

        # Snippet used to generate expected:
        # img = torch.zeros(1, 1, 5, 5); img[0, 0, 2, 2] = 1.0
        # noise = torch.zeros(1, 2, 5, 5); noise[0, 0] = 0.5
        # out = elastic_transform2d(img, noise, kernel_size=(3, 3), sigma=(1., 1.), alpha=(1., 1.))
        # (out[0, 0] > 0.1).nonzero() -> [[2, 1]]
        out = elastic_transform2d(image, noise, kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=(1.0, 1.0))
        assert (out[0, 0] > 0.1).nonzero().tolist() == [[2, 1]]

    def test_convention_alpha_xy_order(self, device, dtype):
        # alpha is (x, y): alpha[0] scales the x-displacement, unlike kernel_size and sigma, which
        # are (y, x) (test_convention_sigma_yx_order).
        image = torch.zeros(1, 1, 9, 9, device=device, dtype=dtype)
        image[0, 0, 4, 4] = 1.0
        noise = torch.zeros(1, 2, 9, 9, device=device, dtype=dtype)
        noise[0, 0] = 0.2

        out_a = elastic_transform2d(image, noise, kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=(2.0, 0.5))
        out_b = elastic_transform2d(image, noise, kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=(0.5, 2.0))

        # Snippet used to generate expected (requires only this module):
        # image = torch.zeros(1, 1, 9, 9); image[0, 0, 4, 4] = 1.0
        # noise = torch.zeros(1, 2, 9, 9); noise[0, 0] = 0.2
        # out_a = elastic_transform2d(image, noise, kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=(2.0, 0.5))
        # out_b = elastic_transform2d(image, noise, kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=(0.5, 2.0))
        # (out_a[0, 0] > 0.05).nonzero().tolist() / (out_b[0, 0] > 0.05).nonzero().tolist()
        # alpha=(2.0, 0.5): larger alpha[0] -> larger x-displacement -> marker moves further left.
        assert (out_a[0, 0] > 0.05).nonzero().tolist() == [[4, 2], [4, 3]]
        # alpha=(0.5, 2.0): smaller alpha[0] -> smaller x-displacement -> marker moves less.
        assert (out_b[0, 0] > 0.05).nonzero().tolist() == [[4, 3], [4, 4]]

    def test_convention_sigma_yx_order(self, device, dtype):
        # sigma is genuinely (sigma_y, sigma_x): an impulse in the x-displacement noise channel,
        # blurred with a strongly anisotropic sigma, spreads along ROWS when sigma[0] is large and
        # is confined to a single row when sigma[1] is large instead -- pinning sigma[0] to the y
        # (row) direction (matching the docstring; see test_convention_alpha_xy_order for the
        # contrasting alpha order).
        #
        # Pinned as an ORDERING PROPERTY (row-wise spread of the affected region), not as exact
        # threshold-crossing pixel lists: compute the per-row total displaced energy, then the
        # weighted standard deviation of that energy across rows (how far the effect spreads
        # vertically). sigma=(3.0, 0.3) must spread markedly wider across rows than sigma=(0.3, 3.0).
        #
        # Snippet used to generate expected (requires only this module):
        # N, c = 21, 10
        # image = torch.zeros(1, 1, N, N); image[0, 0, :, c] = 1.0
        # noise = torch.zeros(1, 2, N, N); noise[0, 0, c, c] = 1.0
        # kwargs = dict(kernel_size=(9, 9), alpha=(3.0, 0.0))
        # out_y = elastic_transform2d(image, noise, sigma=(3.0, 0.3), **kwargs)
        # out_x = elastic_transform2d(image, noise, sigma=(0.3, 3.0), **kwargs)
        # def row_std(out):
        #     energy = (out[0, 0, 1:-1] - image[0, 0, 1:-1]).abs().sum(dim=1)
        #     rows = torch.arange(energy.shape[0], dtype=energy.dtype)
        #     w = energy / energy.sum()
        #     mean = (w * rows).sum()
        #     return (w * (rows - mean) ** 2).sum().sqrt().item()
        # row_std(out_y), row_std(out_x)  # -> 2.582, 0.144 (ratio ~18x)
        n_sigma, center = 21, 10
        sigma_image = torch.zeros(1, 1, n_sigma, n_sigma, device=device, dtype=dtype)
        sigma_image[0, 0, :, center] = 1.0
        sigma_noise = torch.zeros(1, 2, n_sigma, n_sigma, device=device, dtype=dtype)
        sigma_noise[0, 0, center, center] = 1.0
        sigma_kwargs = {"kernel_size": (9, 9), "alpha": (3.0, 0.0)}

        out_sigma_y_wide = elastic_transform2d(sigma_image, sigma_noise, sigma=(3.0, 0.3), **sigma_kwargs)
        out_sigma_x_wide = elastic_transform2d(sigma_image, sigma_noise, sigma=(0.3, 3.0), **sigma_kwargs)

        spread_y_wide = _row_spread_std(out_sigma_y_wide, sigma_image)
        spread_x_wide = _row_spread_std(out_sigma_x_wide, sigma_image)
        # sigma=(3.0, 0.3) (large sigma_y) spreads markedly wider across rows than
        # sigma=(0.3, 3.0) (large sigma_x) -- a robust ordering property, not an exact pixel list.
        assert spread_y_wide > 5 * spread_x_wide

    def test_convention_padding_mode_border_differs_from_zeros(self, device, dtype):
        # Displacements beyond the image use zeros by default, or the edge pixel with 'border'.
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=dtype)
        image[0, 0, 2, 4] = 5.0
        noise = torch.zeros(1, 2, 5, 5, device=device, dtype=dtype)
        noise[0, 0] = 1.0
        kwargs = {"kernel_size": (3, 3), "sigma": (1.0, 1.0), "alpha": (4.0, 0.0)}

        # Snippet used to generate expected (requires only this module):
        # image = torch.zeros(1, 1, 5, 5); image[0, 0, 2, 4] = 5.0
        # noise = torch.zeros(1, 2, 5, 5); noise[0, 0] = 1.0
        # kwargs = dict(kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=(4.0, 0.0))
        # elastic_transform2d(image, noise, **kwargs)[0, 0, 2]                        # default row
        # elastic_transform2d(image, noise, padding_mode="border", **kwargs)[0, 0, 2]  # 'border' row
        out_default = elastic_transform2d(image, noise, **kwargs)
        expected_zeros_row = torch.zeros(5, device=device, dtype=dtype)
        self.assert_close(out_default[0, 0, 2], expected_zeros_row, rtol=1e-2, atol=1e-2)

        if not supports_2d_border_padding(device):
            pytest.skip("MPS 2D grid_sample lacks 'border' padding")
        out_border = elastic_transform2d(image, noise, padding_mode="border", **kwargs)
        expected_border_row = torch.tensor([5.0, 5.0, 5.0, 5.0, 5.0], device=device, dtype=dtype)
        self.assert_close(out_border[0, 0, 2], expected_border_row, rtol=1e-2, atol=1e-2)


def _skip_half(dtype):
    if dtype in (torch.float16, torch.bfloat16):
        pytest.skip("pins a value tighter than the resolution of a half dtype")


def _pixel_field(noise, kernel_size, sigma, alpha, align_corners=False):
    """Return the ``(B, 2, H, W)`` displacement of ``elastic_transform2d`` in pixels."""
    disp = _elastic_displacement(noise, kernel_size, sigma, alpha, noise.device, noise.dtype)
    _, _, height, width = noise.shape
    scale = (width - 1, height - 1) if align_corners else (width, height)
    return torch.stack([disp[..., 0] * scale[0] / 2, disp[..., 1] * scale[1] / 2], dim=1)


class TestElasticTransformPoints(BaseTester):
    @staticmethod
    def _noise(batch, height, width, seed, device, dtype):
        generator = torch.Generator().manual_seed(seed)
        return (torch.rand(batch, 2, height, width, generator=generator) * 2 - 1).to(device=device, dtype=dtype)

    @staticmethod
    def _grid(count_x, count_y, step_x, step_y, device, dtype):
        xs = torch.arange(count_x, device=device, dtype=dtype) * step_x + 0.3
        ys = torch.arange(count_y, device=device, dtype=dtype) * step_y + 0.7
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([grid_x, grid_y], dim=-1).reshape(1, -1, 2)

    @staticmethod
    def _residuals(moved, original, field, align_corners=False):
        # The sampling map P(q) = q + D(q) must send each moved point back to its input point.
        _, _, height, width = field.shape
        shift = 0.0 if align_corners else 0.5
        scale_x, scale_y = ((width - 1) / 2, (height - 1) / 2) if align_corners else (width / 2, height / 2)
        grid = torch.stack([(moved[..., 0] + shift) / scale_x - 1, (moved[..., 1] + shift) / scale_y - 1], dim=-1)[
            :, :, None
        ]
        sampled = F.grid_sample(field, grid, padding_mode="border", align_corners=align_corners)[..., 0]
        return (moved + sampled.transpose(1, 2) - original).norm(dim=-1)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_constant_field_translates_points_4420(self, align_corners, device, dtype):
        # A constant x-noise of 0.25 samples the input 0.25 * W / 2 pixels to the right: content moves left.
        height, width = 6, 8
        noise = torch.zeros(1, 2, height, width, device=device, dtype=dtype)
        noise[:, 0] = 0.25
        points = torch.tensor([[[1.3, 2.7], [5.0, 4.0]]], device=device, dtype=dtype)
        shift = 0.25 * ((width - 1) / 2 if align_corners else width / 2)
        expected = points - torch.tensor([shift, 0.0], device=device, dtype=dtype)
        actual = _elastic_transform_points2d(points, noise, (1, 1), (1.0, 1.0), (1.0, 1.0), align_corners)
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("slope", [0.5, -0.25])
    def test_linear_field_has_the_closed_form_preimage_4420(self, slope, device, dtype):
        # D_x(q) = slope * q_x gives P(q) = (1 + slope) * q_x, so the point p comes from q_x = p_x / (1 + slope).
        _skip_half(dtype)
        size = 16
        columns = torch.arange(size, device=device, dtype=dtype)
        noise = torch.zeros(1, 2, size, size, device=device, dtype=dtype)
        noise[:, 0] = (slope * columns / (size / 2))[None, None, :]
        xs = torch.tensor([1.0, 2.5, 4.0, 7.25, 10.0], device=device, dtype=dtype)
        points = torch.stack([xs, torch.full_like(xs, 6.5)], dim=-1)[None]
        expected = torch.stack([xs / (1 + slope), torch.full_like(xs, 6.5)], dim=-1)[None]
        actual = _elastic_transform_points2d(points, noise, (1, 1), (1.0, 1.0), (1.0, 1.0), False)
        self.assert_close(actual, expected, rtol=0, atol=1e-4)

    def test_fold_returns_a_preimage_that_keeps_orientation_4420(self, device, dtype):
        # D = [0, 0, 0, 2, -2, 0, 0, 0] px makes the sampling map [0, 1, 2, 5, 2, 5, 6, 7], folded on [3, 4].
        _skip_half(dtype)
        noise = torch.zeros(1, 2, 4, 8, device=device, dtype=dtype)
        noise[:, 0, :, 3] = 0.5
        noise[:, 0, :, 4] = -0.5
        points = torch.tensor([[[3.0, 1.0], [4.0, 1.0], [3.5, 1.0]]], device=device, dtype=dtype)
        actual = _elastic_transform_points2d(points, noise, (1, 1), (1.0, 1.0), (1.0, 1.0), False)
        # p = 3 has the preimages 7/3 (keeps orientation), 11/3 (folded over) and 13/3.
        # p = 4 has 8/3, 10/3 (folded over) and 14/3.
        self.assert_close(
            actual[0, :2, 0], torch.tensor([7 / 3, 14 / 3], device=device, dtype=dtype), rtol=0, atol=1e-4
        )
        assert (actual[0, 0, 0] - 11 / 3).abs() > 1
        assert (actual[0, 1, 0] - 10 / 3).abs() > 1
        # The documented exception: p = 3.5 already solves q + D(q) = p at q = p, on the folded-over sheet.
        self.assert_close(actual[0, 2, 0], torch.tensor(3.5, device=device, dtype=dtype), rtol=0, atol=1e-6)
        self.assert_close(actual[..., 1], points[..., 1])

    def test_steps_stay_within_the_largest_displacement_4420(self, device, dtype):
        _skip_half(dtype)
        size = 32
        noise = self._noise(1, size, size, 0, device, dtype)
        args = ((63, 63), (2.0, 2.0), (2.0, 2.0))
        field = _pixel_field(noise, *args)
        points = self._grid(31, 31, 1.0, 1.0, device, dtype)
        moved = _elastic_transform_points2d(points, noise, *args, False)
        assert moved.isfinite().all()
        reach = field.abs().amax(dim=(0, 2, 3))
        assert ((moved - points).abs().amax(dim=(0, 1)) <= reach + 1e-5).all()
        assert (moved - points).abs().amax() > 0.5
        assert self._residuals(moved, points, field).median() < 1e-3

    def test_residual_on_a_field_without_folds_4420(self, device, dtype):
        _skip_half(dtype)
        for size, kwargs in ((256, {}), (64, {"sigma": (8.0, 8.0), "alpha": (2.0, 2.0)})):
            noise = self._noise(1, size, size, 0, device, dtype)
            args = ((63, 63), kwargs.get("sigma", (32.0, 32.0)), kwargs.get("alpha", (1.0, 1.0)))
            field = _pixel_field(noise, *args)
            points = self._grid(16, 16, size / 16, size / 16, device, dtype)
            moved = _elastic_transform_points2d(points, noise, *args, False)
            assert self._residuals(moved, points, field).max() < 1e-3
            assert (moved - points).abs().max() > 1

    def test_rows_use_their_own_noise_4420(self, device, dtype):
        size = 24
        noise = self._noise(2, size, size, 1, device, dtype)
        args = ((9, 9), (3.0, 3.0), (3.0, 3.0))
        points = self._grid(5, 5, 4.0, 4.0, device, dtype).expand(2, -1, -1).clone()
        points[1] += 1.0
        batched = _elastic_transform_points2d(points, noise, *args, False)
        for row in range(2):
            single = _elastic_transform_points2d(points[row : row + 1], noise[row : row + 1], *args, False)
            self.assert_close(batched[row : row + 1], single)
        assert (batched[0] - batched[1]).abs().max() > 0.5

    @pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
    def test_half_points_follow_the_float32_solve_4420(self, half, device):
        size = 32
        noise = self._noise(1, size, size, 2, device, half)
        args = ((15, 15), (4.0, 4.0), (3.0, 3.0))
        points = self._grid(6, 6, 5.0, 5.0, device, half)
        actual = _elastic_transform_points2d(points, noise, *args, False)
        expected = _elastic_transform_points2d(points.float(), noise.float(), *args, False)
        assert actual.dtype == half
        self.assert_close(actual.float(), expected.to(half).float(), rtol=0, atol=2 * torch.finfo(half).eps * size)

    def test_empty_points_4420(self, device, dtype):
        noise = torch.rand(2, 2, 6, 8, device=device, dtype=dtype)
        for shape in ((2, 0, 2), (0, 3, 2)):
            points = torch.zeros(shape, device=device, dtype=dtype)
            batch_noise = noise[: shape[0]]
            actual = _elastic_transform_points2d(points, batch_noise, (3, 3), (1.0, 1.0), (1.0, 1.0), False)
            assert actual.shape == points.shape
            assert actual.dtype == dtype

    def test_point_gradients_are_finite_4420(self, device, dtype):
        _skip_half(dtype)
        noise = self._noise(1, 16, 16, 3, device, dtype)
        points = self._grid(4, 4, 3.0, 3.0, device, dtype).requires_grad_(True)
        moved = _elastic_transform_points2d(points, noise, (5, 5), (2.0, 2.0), (2.0, 2.0), False)
        moved.sum().backward()
        assert points.grad is not None
        assert points.grad.isfinite().all()

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_dynamo_4420(self, align_corners, device, dtype, torch_optimizer, optimizer_backend):
        if optimizer_backend == "jit":
            pytest.skip("the point solver does not script")
        size = 24
        noise = self._noise(2, size, size, 4, device, dtype)
        points = self._grid(5, 5, 4.0, 4.0, device, dtype).expand(2, -1, -1).clone()

        def solve(points, noise):
            return _elastic_transform_points2d(points, noise, (9, 9), (3.0, 3.0), (3.0, 3.0), align_corners)

        actual = torch_optimizer(solve, fullgraph=True)(points, noise)
        self.assert_close(actual, solve(points, noise))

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

import pytest
import torch
from torch import nn

import kornia
import kornia.geometry.linalg as kgl

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamo_is_available,
    requires_torchscript,
    skip_unsupported_autocast,
)
from testing.geometry.create import create_random_homography
from testing.geometry.linalg import euler_angles_to_rotation_matrix, identity_matrix


def _rigid_transforms(batch_size, device, dtype):
    """Distinct, non-identity rigid transforms, so a swapped or dropped operand changes the result."""
    angles = torch.linspace(0.1, 0.9, batch_size, device=device, dtype=dtype)
    # the helper returns homogeneous (4, 4) rotations
    trans = euler_angles_to_rotation_matrix(angles, 2 * angles, -angles).reshape(batch_size, 4, 4).clone()
    trans[:, :3, 3] = torch.stack([angles, 1 - angles, 2 * angles], dim=-1)
    return trans


class TestTransformPoints(BaseTester):
    @pytest.mark.parametrize("num_dims", [2, 3])
    @pytest.mark.parametrize("batch_size", [None, 5])
    def test_unbatched_transform(self, num_dims, batch_size, device, dtype):
        transform = torch.eye(num_dims + 1, device=device, dtype=dtype)
        translation = torch.arange(1, num_dims + 1, device=device, dtype=dtype)
        transform[:-1, -1] = translation
        shape = (5, num_dims) if batch_size is None else (batch_size, 5, num_dims)
        points = torch.arange(math.prod(shape), device=device, dtype=dtype).reshape(shape)

        result = kgl.transform_points(transform, points)

        assert result.shape == points.shape
        self.assert_close(result, points + translation)

    def test_dimension_mismatch_message_names_the_shapes(self, device, dtype):
        transform = torch.eye(4, device=device, dtype=dtype)
        points = torch.zeros(5, 2, device=device, dtype=dtype)
        with pytest.raises(ValueError, match=r"differ by one unit\. Got torch\.Size\(.*\) and torch\.Size\(\[5, 2\]\)"):
            kgl.transform_points(transform, points)

    @pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32, torch.uint8, torch.bool])
    def test_integer_points_take_the_transform_dtype(self, index_dtype, device, dtype):
        # Integer pixel indices (``torch.nonzero``, ``argmax``) move to fractional coordinates: the result takes the
        # transform's floating dtype instead of being truncated back to the indices' dtype, also when it is empty.
        shift = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 1.5], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        pixels = torch.tensor([[[0, 0], [1, 1], [0, 1]]], device=device).to(index_dtype)
        expected = torch.tensor([[[0.5, 1.5], [1.5, 2.5], [0.5, 2.5]]], device=device, dtype=dtype)

        result = kgl.transform_points(shift, pixels)

        assert result.dtype == dtype
        self.assert_close(result, expected)
        assert kgl.transform_points(shift, pixels[:, :0]).dtype == dtype

    def test_integer_transform_does_not_truncate_the_points(self, device, dtype):
        # Python integer literals build an int64 matrix; it is applied in the points' dtype.
        translate = torch.tensor([[1, 0, 2], [0, 1, 1], [0, 0, 1]], device=device)
        points = torch.tensor([[[0.5, 1.5], [2.25, 2.75]]], device=device, dtype=dtype)
        expected = torch.tensor([[[2.5, 2.5], [4.25, 3.75]]], device=device, dtype=dtype)

        result = kgl.transform_points(translate, points)

        assert result.dtype == dtype
        self.assert_close(result, expected)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["default_dtype"] == torch.float64),
        reason="MPS has no float64",
    )
    @pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
    def test_integer_operands_take_the_default_dtype(self, default_dtype, device):
        # w = 2 halves the coordinates, which an integer result would truncate.
        halve = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 2]], device=device)
        pixels = torch.tensor([[[3, 4], [1, 7]]], device=device)
        old_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(default_dtype)
            result = kgl.transform_points(halve, pixels)
        finally:
            torch.set_default_dtype(old_default)

        assert result.dtype == default_dtype
        self.assert_close(result, pixels.to(default_dtype) / 2)

    @pytest.mark.parametrize("num_points", [2, 3])
    def test_unbatched_points_with_transform_batch_raise(self, num_points, device, dtype):
        # (N, D) points have no batch axis, so N == B must hit the batch check like N != B does
        # instead of reaching bmm with an empty transform batch (kornia#4969).
        transform = torch.eye(4, device=device, dtype=dtype).expand(2, -1, -1)
        points = torch.zeros(num_points, 3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Input batch size must be the same"):
            kgl.transform_points(transform, points)

    @pytest.mark.parametrize(
        "trans_batch, points_batch, expected",
        [
            ((2, 1), (2, 3), [[0, 0, 0], [1, 1, 1]]),  # trailing size-1 axis, as in (B, 1, D+1, D+1) callers
            ((1, 2), (2, 3), [[0, 0, 0], [1, 1, 1]]),  # leading size-1 axis: matrix b for points[b]
            ((1, 2), (2, 2), [[0, 0], [1, 1]]),  # the same with C == B
            ((2, 3), (2, 3), [[0, 1, 2], [3, 4, 5]]),  # matrix batch equal to the points' batch
            ((2, 1, 3), (2, 3), [[0, 1, 2], [3, 4, 5]]),  # a size-1 axis in the middle
            ((1, 2), (1, 2), [[0, 1]]),  # equal, size-1 axis included
        ],
    )
    def test_multi_axis_matrix_batch_pairs_with_leading_point_axes_6473(
        self, trans_batch, points_batch, expected, device, dtype
    ):
        # Matrix k translates x by k, so the x of each transformed point is the flat index of its matrix.
        trans = torch.eye(4, device=device, dtype=dtype).repeat(*trans_batch, 1, 1)
        trans.view(-1, 4, 4)[:, 0, 3] = torch.arange(trans.view(-1, 4, 4).shape[0], device=device, dtype=dtype)
        points = torch.zeros(*points_batch, 5, 3, device=device, dtype=dtype)
        out = kgl.transform_points(trans, points)
        assert out.shape == points.shape
        expected_x = torch.tensor(expected, device=device, dtype=dtype)[..., None].expand(*points_batch, 5)
        self.assert_close(out[..., 0], expected_x, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "trans_batch, points_batch",
        [((2, 2), (2, 4)), ((1, 2), (3, 2)), ((2, 2), (2, 3)), ((2, 2), (2, 1, 2)), ((1, 3), (2, 3))],
    )
    def test_multi_axis_matrix_batch_that_does_not_line_up_raises_6473(self, trans_batch, points_batch, device, dtype):
        # These used to pair matrices with point sets by count and return wrong points, or fail inside bmm.
        trans = torch.eye(4, device=device, dtype=dtype).repeat(*trans_batch, 1, 1)
        points = torch.zeros(*points_batch, 1, 3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="leading batch axes of the points"):
            kgl.transform_points(trans, points)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    @pytest.mark.parametrize("num_points", [2, 3, 5])
    @pytest.mark.parametrize("num_dims", [2, 3])
    def test_transform_points(self, batch_size, num_points, num_dims, device, dtype):
        points_src = (
            torch.arange(batch_size * num_points * num_dims, device=device)
            .remainder(5)
            .to(dtype)
            .reshape(batch_size, num_points, num_dims)
            - 2
        ) / 2
        scale = torch.arange(2, num_dims + 2, device=device).to(dtype)
        translation = torch.arange(-1, num_dims - 1, device=device).to(dtype)
        dst_homo_src = torch.eye(num_dims + 1, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        dst_homo_src[:, :num_dims, :num_dims] = torch.diag(scale)
        dst_homo_src[:, :num_dims, -1] = translation
        perspective = torch.arange(1, batch_size + 1, device=device).to(dtype) * 0.1
        dst_homo_src[:, -1, 0] = perspective
        denominator = 1 + points_src[..., 0] * perspective[:, None]
        expected = (points_src * scale + translation) / denominator.unsqueeze(-1)

        actual = kgl.transform_points(dst_homo_src, points_src)

        self.assert_close(actual, expected)

    @pytest.mark.applies_to(
        dtypes=("bfloat16", "float32", "float64"), reason="a 1e-10 matrix scale underflows to zero in float16"
    )
    @pytest.mark.parametrize("matrix_scale", [1.0, 1e-10, -1e-10])
    def test_projective_matrix_scale_does_not_change_finite_points_6813(self, matrix_scale, device, dtype):
        # H and s*H represent the same projective map. For (2, 3), H gives the homogeneous point (4, 4, 1.8),
        # hence (20/9, 20/9). The default absolute eps of convert_points_from_homogeneous used to leave s*H's
        # numerator undivided when |s*1.8| <= 1e-8, returning (4e-10, 4e-10) for s=1e-10 instead.
        transform = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.1, 0.2, 1.0]]], device=device, dtype=dtype)
        points = torch.tensor([[[2.0, 3.0]]], device=device, dtype=dtype)
        expected = torch.tensor([[[20.0 / 9.0, 20.0 / 9.0]]], device=device, dtype=dtype)

        actual = kgl.transform_points(matrix_scale * transform, points)

        self.assert_close(actual, expected)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="the projective gradient regression covers standard precision"
    )
    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("matrix_scale", [1.0, 1e-10, -1e-10])
    def test_projective_matrix_scale_does_not_change_points_gradient_6813(self, matrix_scale, device, dtype):
        # For f(x, y) = ((x + 2) + (y + 1)) / (0.1x + 0.2y + 1), evaluated at (2, 3),
        # df/dx = (1.8 - 0.1 * 8) / 1.8**2 = 25/81 and df/dy = (1.8 - 0.2 * 8) / 1.8**2 = 5/81.
        transform = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.1, 0.2, 1.0]]], device=device, dtype=dtype)
        points = torch.tensor([[[2.0, 3.0]]], device=device, dtype=dtype, requires_grad=True)
        expected = torch.tensor([[[25.0 / 81.0, 5.0 / 81.0]]], device=device, dtype=dtype)

        actual = torch.autograd.grad(kgl.transform_points(matrix_scale * transform, points).sum(), points)[0]

        self.assert_close(actual, expected)

    @pytest.mark.applies_to(
        devices=("cpu",),
        dtypes=("float32",),
        reason="this pins CPU float32 subnormal arithmetic; accelerators may flush subnormals to zero",
    )
    def test_subnormal_projective_scale_does_not_overflow_the_reciprocal_6813(self, device, dtype):
        # At s=1e-40 the homogeneous output is approximately (4e-40, 4e-40, 1.8e-40). Direct division is finite,
        # but forming 1/w first overflows float32 before it is multiplied by the equally small numerator.
        transform = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.1, 0.2, 1.0]]], device=device, dtype=dtype)
        points = torch.tensor([[[2.0, 3.0]]], device=device, dtype=dtype)
        expected = torch.tensor([[[20.0 / 9.0, 20.0 / 9.0]]], device=device, dtype=dtype)

        actual = kgl.transform_points(1e-40 * transform, points)

        assert torch.isfinite(actual).all()
        self.assert_close(actual, expected)

    def test_exact_zero_projective_weight_stays_undivided(self, device, dtype):
        # The scale-invariance fix divides every nonzero w, but preserves the established fallback at infinity:
        # (2, 3, 1) maps to (4, 4, 0), whose numerator is returned unchanged.
        transform = torch.tensor(
            [[[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [1.0, 0.0, -2.0]]], device=device, dtype=dtype, requires_grad=True
        )
        points = torch.tensor([[[2.0, 3.0]]], device=device, dtype=dtype, requires_grad=True)

        actual = kgl.transform_points(transform, points)

        self.assert_close(actual, torch.tensor([[[4.0, 4.0]]], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        actual.sum().backward()
        assert torch.isfinite(transform.grad).all()
        assert torch.isfinite(points.grad).all()

    @pytest.mark.parametrize("num_dims", [2, 3])
    def test_transform_points_empty(self, num_dims, device, dtype):
        # No points to transform (e.g. an image chip with no annotations) must return an empty
        # tensor of the same shape rather than crashing on the internal reshape.
        points = torch.zeros(2, 0, num_dims, device=device, dtype=dtype)
        trans = torch.eye(num_dims + 1, device=device, dtype=dtype).expand(2, -1, -1)
        out = kgl.transform_points(trans, points)
        assert out.shape == points.shape
        self.assert_close(out, points)

    @pytest.mark.parametrize("num_dims", [2, 3])
    @pytest.mark.parametrize("points_shape", [(0, 1), (0, 5)])
    def test_transform_points_empty_batch_with_points(self, num_dims, points_shape, device, dtype):
        # An empty transform batch with a non-empty point axis divided 0 // 0 while expanding the
        # transforms (kornia#4466); it must return the same empty shape as a B=1 transform does.
        points = torch.zeros(*points_shape, num_dims, device=device, dtype=dtype)
        empty_trans = torch.eye(num_dims + 1, device=device, dtype=dtype).expand(0, -1, -1)
        single_trans = torch.eye(num_dims + 1, device=device, dtype=dtype)[None]

        out = kgl.transform_points(empty_trans, points)

        assert out.shape == points.shape
        assert out.dtype == dtype
        assert out.shape == kgl.transform_points(single_trans, points).shape

    @pytest.mark.parametrize("num_dims", [2, 3])
    @pytest.mark.parametrize("num_points", [0, 1, 5])
    def test_transform_points_incompatible_multi_axis_batch(self, num_dims, num_points, device, dtype):
        # An incompatible multi-axis matrix batch must raise for an empty point set just as it
        # does for a non-empty one; the early return for empty points used to skip the batch
        # validation (kornia#6971).
        trans = torch.eye(num_dims + 1, device=device, dtype=dtype).expand(2, 3, -1, -1)
        points = torch.zeros(2, 4, num_points, num_dims, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="must match the leading batch axes"):
            kgl.transform_points(trans, points)

    @pytest.mark.parametrize("num_dims", [2, 3])
    def test_transform_points_empty_with_matching_multi_axis_batch(self, num_dims, device, dtype):
        # Moving the empty return after the batch validation must not reject an empty point set
        # whose multi-axis transform batch does match (kornia#6971).
        trans = torch.eye(num_dims + 1, device=device, dtype=dtype).expand(2, 4, -1, -1)
        points = torch.zeros(2, 4, 0, num_dims, device=device, dtype=dtype)

        out = kgl.transform_points(trans, points)

        assert out.shape == points.shape
        assert out.dtype == dtype

    @pytest.mark.parametrize("points_shape", [(2**16, 1, 2), (1, 2**16, 1, 2)])
    def test_flattened_batch_of_2_pow_16(self, points_shape, device, dtype):
        # The points are flattened to (2**16, 1, 2) and made homogeneous; on MPS (torch 2.5.1 and 2.14) a constant
        # F.pad with a non-zero value returns garbage once dim -3 reaches 2**16 (#5443).
        points = (torch.arange(2**17, device=device) % 7).reshape(points_shape).to(dtype)
        trans = torch.tensor([[2.0, 0.0, 1.0], [0.0, 3.0, 2.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)[None]
        expected = torch.stack([2 * points[..., 0] + 1, 3 * points[..., 1] + 2], dim=-1)
        self.assert_close(kgl.transform_points(trans, points), expected, atol=0.0, rtol=0.0)

    def test_gradcheck(self, device):
        # generate input data
        batch_size, num_points, num_dims = 2, 3, 2
        eye_size = num_dims + 1
        points_src = torch.rand(batch_size, num_points, num_dims, device=device, dtype=torch.float64)
        dst_homo_src = create_random_homography(points_src, eye_size)
        # evaluate function gradient
        self.gradcheck(kornia.geometry.transform_points, (dst_homo_src, points_src))

    def test_dynamo(self, device, dtype, torch_optimizer):
        points = torch.ones(1, 2, 2, device=device, dtype=dtype)
        transform = kornia.core.ops.eye_like(3, points)
        op = kornia.geometry.transform_points
        op_script = torch_optimizer(op)
        actual = op_script(transform, points)
        expected = op(transform, points)
        self.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and torch.float64 in (p["trans_dtype"], p["points_dtype"])),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("trans_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("points_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_mixed_dtypes(self, device, trans_dtype, points_dtype):
        # Regression test for https://github.com/kornia/kornia/issues/3705
        points_src = torch.rand(2, 3, 2, device=device, dtype=points_dtype)
        trans = kornia.core.ops.eye_like(3, points_src).to(trans_dtype)
        out = kgl.transform_points(trans, points_src)
        assert out.dtype == points_dtype
        self.assert_close(out.to(torch.float32), points_src.to(torch.float32), atol=1e-2, rtol=1e-2)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and torch.float64 in (p["trans_dtype"], p["points_dtype"])),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize(
        "trans_dtype,points_dtype,expected_xy",
        [
            # Computing in trans_01.dtype rounded half intermediates before the projective divide (up to 2 px off
            # in bfloat16) and narrowed float32/float64 points to half or float32 (up to 1.03 px off in bfloat16
            # and 1.4e-5 px in float32). Literals were generated in Python float64 from the dtype-rounded inputs:
            #   h = torch.tensor([[[0.9, -0.4, 50.0], [0.4, 0.9, 20.0], [1e-3, 2e-3, 1.0]]]).to(td).double()[0]
            #   x, y = torch.tensor([1376.735, 1100.011], dtype=pd).double().tolist()
            #   w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
            #   expected = ((h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w, (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w)
            (torch.float16, torch.float16, (185.5, 340.75)),
            (torch.bfloat16, torch.bfloat16, (184.0, 342.0)),
            (torch.float16, torch.bfloat16, (185.0, 342.0)),
            (torch.bfloat16, torch.float16, (185.125, 341.0)),
            (torch.float16, torch.float32, (185.45050048828125, 340.845947265625)),
            (torch.bfloat16, torch.float32, (185.03053283691406, 340.8948059082031)),
            (torch.float16, torch.float64, (185.4504971478746, 340.8459457636549)),
            (torch.bfloat16, torch.float64, (185.03053634993162, 340.8948083234528)),
            (torch.float32, torch.float64, (185.51499000339055, 341.0064864809644)),
            # Control: wider matrix already computed in float64 before #6615.
            (torch.float64, torch.float16, (185.5, 341.0)),
        ],
    )
    def test_promoted_compute_dtype_6615(self, device, trans_dtype, points_dtype, expected_xy):
        trans = torch.tensor(
            [[[0.9, -0.4, 50.0], [0.4, 0.9, 20.0], [1e-3, 2e-3, 1.0]]], device=device, dtype=torch.float32
        ).to(trans_dtype)
        points = torch.tensor([[[1376.735, 1100.011]]], device=device, dtype=points_dtype)
        expected = torch.tensor([[list(expected_xy)]], device=device, dtype=points_dtype)

        actual = kgl.transform_points(trans, points)

        assert actual.dtype == points_dtype
        if points_dtype == torch.float64:
            self.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        elif points_dtype == torch.float32:
            self.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        else:
            self.assert_close(actual, expected, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    def test_half_intermediate_overflow_stays_finite_6615(self, device, half_dtype):
        # Projecting a 3D point given in millimetres with a float16 matrix overflows the homogeneous numerator
        # (740_000, 410_000) past 65504 when multiplied in float16, even though the projected pixel (740, 410) fits;
        # the backward pass overflowed to non-finite gradients for the same reason.
        trans = torch.tensor(
            [[1000, 0, 640, 0], [0, 1000, 360, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            device=device,
            dtype=half_dtype,
            requires_grad=True,
        )
        points = torch.tensor([[[100, 50, 1000]]], device=device, dtype=half_dtype, requires_grad=True)
        expected = torch.tensor([[[740.0, 410.0, 1e-3]]], device=device, dtype=half_dtype)
        # Analytic gradient of (1000*x/z + 640) + (1000*y/z + 360) + 1/z at (100, 50, 1000): (1, 1, -0.150001).
        expected_points_grad = torch.tensor([[[1.0, 1.0, -0.150001]]], device=device, dtype=half_dtype)

        actual = kgl.transform_points(trans, points)

        assert actual.dtype == half_dtype
        assert torch.isfinite(actual).all()
        self.assert_close(actual, expected, rtol=0.0, atol=0.0)
        actual.sum().backward()
        assert torch.isfinite(trans.grad).all()
        assert torch.isfinite(points.grad).all()
        self.assert_close(points.grad, expected_points_grad, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    def test_half_matrix_integer_points_do_not_narrow_before_transform_6615(self, device, half_dtype):
        # In float16, 2049 rounds to 2048 before subtracting 2048; promoting before the product preserves 1.0.
        trans = torch.tensor([[1.0, 0.0, -2048.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=half_dtype)
        points = torch.tensor([[[2049, 100]]], device=device, dtype=torch.int64)
        expected = torch.tensor([[[1.0, 100.0]]], device=device, dtype=half_dtype)

        actual = kgl.transform_points(trans, points)

        assert actual.dtype == half_dtype
        self.assert_close(actual, expected, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    def test_integer_matrix_half_points_do_not_narrow_before_transform_6615(self, device, half_dtype):
        # Casting an int64 matrix to the float16 output dtype before promotion rounded -2049 to -2048.
        trans = torch.tensor([[1, 0, -2049], [0, 1, 0], [0, 0, 1]], device=device, dtype=torch.int64)
        points = torch.tensor([[[2048.0, 100.0]]], device=device, dtype=half_dtype)
        expected = torch.tensor([[[-1.0, 100.0]]], device=device, dtype=half_dtype)

        actual = kgl.transform_points(trans, points)

        assert actual.dtype == half_dtype
        self.assert_close(actual, expected, rtol=0.0, atol=0.0)


class TestTransformPointsAutocast(BaseTester):
    """A caller's autocast region does not reach the product of transform_points (#6601)."""

    # Exact where in and out of the region run the same arithmetic on one device.

    @staticmethod
    def _inputs(device, dtype=torch.float32):
        # A 25-degree homography with a translation, points in a 256 px image.
        theta = torch.tensor(0.4363)
        homography = torch.tensor(
            [[theta.cos(), -theta.sin(), 50.0], [theta.sin(), theta.cos(), 20.0], [1e-3, 2e-3, 1.0]]
        )[None]
        points = torch.rand(1, 50, 2, generator=torch.Generator().manual_seed(0)) * 256
        return homography.to(device=device, dtype=dtype), points.to(device=device, dtype=dtype)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["input_dtype"] == torch.float64),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("input_dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_points_6601(self, input_dtype, autocast_dtype, device):
        # float32 ran the bmm in the autocast dtype and came back in float32, up to 1.36 px off in bfloat16 and 0.18 in
        # float16. Autocast does not cast float64, so that result never changed.
        skip_unsupported_autocast(device, autocast_dtype)
        homography, points = self._inputs(device, input_dtype)
        expected = kgl.transform_points(homography, points)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = kgl.transform_points(homography, points)
        assert actual.dtype == input_dtype
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_matches_the_literal_6601(self, autocast_dtype, device):
        skip_unsupported_autocast(device, autocast_dtype)
        homography = torch.tensor(
            [[0.9063078, -0.4226183, 50.0], [0.4226183, 0.9063078, 20.0], [1e-3, 2e-3, 1.0]], device=device
        )[None]
        points = torch.tensor([[[250.0, 30.0], [10.0, 240.0]]], device=device)
        # Generated in float64 with plain Python:
        # for x, y in ((250.0, 30.0), (10.0, 240.0)):
        #     w = 1e-3 * x + 2e-3 * y + 1.0
        #     print((0.9063078 * x - 0.4226183 * y + 50.0) / w, (0.4226183 * x + 0.9063078 * y + 20.0) / w)
        expected = torch.tensor([[[201.4492, 116.6747], [-28.4331, 162.2416]]], device=device)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = kgl.transform_points(homography, points)
        self.assert_close(actual, expected, rtol=0, atol=1e-3)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and torch.float64 in (p["matrix_dtype"], p["points_dtype"])),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize(
        "matrix_dtype,points_dtype",
        [(torch.float32, "half"), ("half", torch.float32), ("half", torch.float64), (torch.float64, "half")],
    )
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_mixed_dtypes_match_the_call_outside_the_region_6601(
        self, matrix_dtype, points_dtype, autocast_dtype, device
    ):
        # The ``to`` before the product already gives both operands one promoted dtype (at least float32), so the
        # guard needs no reconciliation, unlike the warps of #6573: a mix that autocast ran still runs.
        skip_unsupported_autocast(device, autocast_dtype)
        half = getattr(torch, autocast_dtype)
        homography, points = self._inputs(device)
        homography = homography.to(half if matrix_dtype == "half" else matrix_dtype)
        points = points.to(half if points_dtype == "half" else points_dtype)
        expected = kgl.transform_points(homography, points)
        with torch.autocast(device.type, dtype=half):
            actual = kgl.transform_points(homography, points)
        assert actual.dtype == points.dtype
        # Both the product and the perspective divide now run in at least float32, so a half matrix agrees in and out
        # of an autocast region on every backend.
        self.assert_close(actual, expected, rtol=0, atol=0)

    def test_region_does_not_change_the_gradient_6601(self, device):
        skip_unsupported_autocast(device, "bfloat16")
        homography, points = self._inputs(device)

        def gradients(enabled):
            matrix, inputs = homography.clone().requires_grad_(), points.clone().requires_grad_()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled):
                loss = kgl.transform_points(matrix, inputs).sum()
            loss.backward()
            return matrix.grad, inputs.grad

        for actual, expected in zip(gradients(True), gradients(False)):
            self.assert_close(actual, expected, rtol=0, atol=0)

    @requires_torchscript
    def test_trace_in_a_region_with_a_parameter_6601(self, device):
        # A trace taken in the region recorded the half-precision casts, which stayed in the graph after the region.
        skip_unsupported_autocast(device, "bfloat16")
        homography, points = self._inputs(device)

        class Warp(nn.Module):
            def __init__(self):
                super().__init__()
                self.homography = nn.Parameter(homography.clone())

            def forward(self, inputs):
                return kgl.transform_points(self.homography, inputs)

        module = Warp().to(device)
        expected = module(points)
        with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
            traced = torch.jit.trace(module, (points,), check_trace=False)
        self.assert_close(traced(points), expected, rtol=1e-3, atol=1e-3)
        # A half-precision trace would not move with the parameter either, so check that it still does.
        with torch.no_grad():
            traced.homography[0, 0, 2] += 1.0
            module.homography[0, 0, 2] += 1.0
        self.assert_close(traced(points), module(points), rtol=1e-3, atol=1e-3)

    @requires_torchscript
    def test_still_scriptable_6601(self, device, dtype):
        # TorchScript has no context managers, so a scripted call skips the autocast guard; it must keep scripting.
        homography, points = self._inputs(device, dtype)
        scripted = torch.jit.script(kgl.transform_points)
        self.assert_close(scripted(homography, points), kgl.transform_points(homography, points))

    @pytest.mark.applies_to(
        when=lambda p: p["optimizer_backend"] != "jit",
        reason="a scripted call keeps the caller's precision; test_still_scriptable_6601 covers TorchScript",
    )
    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_dynamo_in_a_region_6601(self, autocast_dtype, device, torch_optimizer, optimizer_backend):
        skip_unsupported_autocast(device, autocast_dtype)
        if device.type == "mps":
            pytest.skip("under torch.compile on MPS, a nested autocast(enabled=False) has no effect (#6601)")
        homography, points = self._inputs(device)
        op = torch_optimizer(kgl.transform_points)
        expected = kgl.transform_points(homography, points)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = op(homography, points)
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        self.assert_close(op(homography, points), expected, rtol=1e-3, atol=1e-3)


class TestComposeTransforms(BaseTester):
    def test_smoke(self, device, dtype):
        batch_size = 2
        trans_01 = identity_matrix(batch_size=batch_size, device=device, dtype=dtype)
        trans_12 = identity_matrix(batch_size=batch_size, device=device, dtype=dtype)

        to_check_1 = kornia.geometry.compose_transformations(trans_01, trans_12)
        to_check_2 = kornia.geometry.compose_transformations(trans_01[0], trans_12[0])

        assert to_check_1.shape == (batch_size, 4, 4)
        assert to_check_2.shape == (4, 4)

    def test_exception(self, device, dtype):
        to_check_1 = torch.rand((7, 4, 4, 3), device=device, dtype=dtype)
        to_check_2 = torch.rand((5, 10, 10), device=device, dtype=dtype)
        to_check_4 = torch.rand((4, 4), device=device, dtype=dtype)
        to_check_5 = torch.rand((3, 3), device=device, dtype=dtype)

        # Testing if exception is thrown when both inputs have shape (3, 3)
        with pytest.raises(ValueError):
            _ = kornia.geometry.compose_transformations(to_check_5, to_check_5)

        # Testing if exception is thrown when both inputs have shape (5, 10, 10)
        with pytest.raises(ValueError):
            _ = kornia.geometry.compose_transformations(to_check_2, to_check_2)

        # Testing if exception is thrown when one input has shape (7, 4, 4, 3)
        # whereas the other input has shape (4, 4)
        with pytest.raises(ValueError):
            _ = kornia.geometry.compose_transformations(to_check_1, to_check_4)

    def test_translation_4x4(self, device, dtype):
        offset = 10
        trans_01 = identity_matrix(batch_size=1, device=device, dtype=dtype)[0]
        trans_12 = identity_matrix(batch_size=1, device=device, dtype=dtype)[0]
        trans_12[..., :3, -1] += offset  # add offset to translation vector

        trans_02 = kgl.compose_transformations(trans_01, trans_12)
        self.assert_close(trans_02, trans_12, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_translation_Bx4x4(self, batch_size, device, dtype):
        offset = 10
        trans_01 = identity_matrix(batch_size, device=device, dtype=dtype)
        trans_12 = identity_matrix(batch_size, device=device, dtype=dtype)
        trans_12[..., :3, -1] += offset  # add offset to translation vector

        trans_02 = kgl.compose_transformations(trans_01, trans_12)
        self.assert_close(trans_02, trans_12, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_gradcheck(self, batch_size, device):
        trans_01 = identity_matrix(batch_size, device=device, dtype=torch.float64)
        trans_12 = identity_matrix(batch_size, device=device, dtype=torch.float64)

        self.gradcheck(kgl.compose_transformations, (trans_01, trans_12))

    def test_broadcast(self, device, dtype):
        # Broadcasting batch size 1 against B in both directions (#4933)
        A = _rigid_transforms(1, device=device, dtype=dtype)
        B = _rigid_transforms(3, device=device, dtype=dtype)
        out_ab = kgl.compose_transformations(A, B)
        out_ba = kgl.compose_transformations(B, A)
        assert out_ab.shape == (3, 4, 4)
        assert out_ba.shape == (3, 4, 4)
        self.assert_close(out_ab, A @ B)
        self.assert_close(out_ba, B @ A)

    def test_broadcast_unbatched_against_batch(self, device, dtype):
        # The documented batch-of-one broadcast also applies when the singleton is the unbatched (4, 4) form.
        single = _rigid_transforms(1, device=device, dtype=dtype)[0]
        batch = _rigid_transforms(3, device=device, dtype=dtype)

        out_ab = kgl.compose_transformations(single, batch)
        out_ba = kgl.compose_transformations(batch, single)

        assert out_ab.shape == out_ba.shape == (3, 4, 4)
        self.assert_close(out_ab, single.unsqueeze(0) @ batch)
        self.assert_close(out_ba, batch @ single.unsqueeze(0))

    def test_mismatched_batch_exception(self, device, dtype):
        A = identity_matrix(batch_size=2, device=device, dtype=dtype)
        B = identity_matrix(batch_size=3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Incompatible batch shapes"):
            kgl.compose_transformations(A, B)


class TestInverseTransformation(BaseTester):
    def test_smoke(self, device, dtype):
        batch_size = 2
        trans_01 = identity_matrix(batch_size=batch_size, device=device, dtype=dtype)

        to_check_1 = kornia.geometry.inverse_transformation(trans_01)
        to_check_2 = kornia.geometry.inverse_transformation(trans_01[0])

        assert to_check_1.shape == (batch_size, 4, 4)
        assert to_check_2.shape == (4, 4)

    def test_exception(self, device, dtype):
        to_check_1 = torch.rand((7, 4, 4, 3), device=device, dtype=dtype)
        to_check_2 = torch.rand((5, 10, 10), device=device, dtype=dtype)
        to_check_3 = torch.rand((3, 3), device=device, dtype=dtype)

        # Testing if exception is thrown when the input has shape (7, 4, 4, 3)
        with pytest.raises(ValueError):
            _ = kornia.geometry.inverse_transformation(to_check_1)

        # Testing if exception is thrown when the input has shape (5, 10, 10)
        with pytest.raises(ValueError):
            _ = kornia.geometry.inverse_transformation(to_check_2)

        # Testing if exception is thrown when the input has shape (3, 3)
        with pytest.raises(ValueError):
            _ = kornia.geometry.inverse_transformation(to_check_3)

    def test_translation_4x4(self, device, dtype):
        offset = 10
        trans_01 = identity_matrix(batch_size=1, device=device, dtype=dtype)[0]
        trans_01[..., :3, -1] += offset  # add offset to translation vector

        trans_10 = kgl.inverse_transformation(trans_01)
        trans_01_hat = kgl.inverse_transformation(trans_10)
        self.assert_close(trans_01, trans_01_hat, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_translation_Bx4x4(self, batch_size, device, dtype):
        offset = 10
        trans_01 = identity_matrix(batch_size, device=device, dtype=dtype)
        trans_01[..., :3, -1] += offset  # add offset to translation vector

        trans_10 = kgl.inverse_transformation(trans_01)
        trans_01_hat = kgl.inverse_transformation(trans_10)
        self.assert_close(trans_01, trans_01_hat, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_rotation_translation_Bx4x4(self, batch_size, device, dtype):
        offset = 10
        x, y, z = 0, 0, kornia.pi
        ones = torch.ones(batch_size, device=device, dtype=dtype)
        rmat_01 = euler_angles_to_rotation_matrix(x * ones, y * ones, z * ones)

        trans_01 = identity_matrix(batch_size, device=device, dtype=dtype)
        trans_01[..., :3, -1] += offset  # add offset to translation vector
        trans_01[..., :3, :3] = rmat_01[..., :3, :3]

        trans_10 = kgl.inverse_transformation(trans_01)
        trans_01_hat = kgl.inverse_transformation(trans_10)
        self.assert_close(trans_01, trans_01_hat, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_gradcheck(self, batch_size, device):
        trans_01 = identity_matrix(batch_size, device=device, dtype=torch.float64)
        self.gradcheck(kgl.inverse_transformation, (trans_01,))


class TestRelativeTransformation(BaseTester):
    def test_smoke(self, device, dtype):
        batch_size = 2
        trans_01 = identity_matrix(batch_size=batch_size, device=device, dtype=dtype)
        trans_02 = identity_matrix(batch_size=batch_size, device=device, dtype=dtype)

        to_check_1 = kornia.geometry.relative_transformation(trans_01, trans_02)
        to_check_2 = kornia.geometry.relative_transformation(trans_01[0], trans_02[0])

        assert to_check_1.shape == (batch_size, 4, 4)
        assert to_check_2.shape == (4, 4)

    def test_exception(self, device, dtype):
        to_check_1 = torch.rand((7, 4, 4, 3), device=device, dtype=dtype)
        to_check_2 = torch.rand((5, 10, 10), device=device, dtype=dtype)
        to_check_4 = torch.rand((4, 4), device=device, dtype=dtype)
        to_check_5 = torch.rand((3, 3), device=device, dtype=dtype)

        # Make only one operand invalid at a time: both guards have the same diagnostic.
        # A second invalid operand must not hide removal of the first operand's guard.
        for first, second in ((to_check_5, to_check_4), (to_check_4, to_check_5)):
            with pytest.raises(ValueError, match="Input must be"):
                _ = kornia.geometry.relative_transformation(first, second)

        valid_batch = torch.rand((5, 4, 4), device=device, dtype=dtype)
        for first, second in ((to_check_2, valid_batch), (valid_batch, to_check_2)):
            with pytest.raises(ValueError, match="Input must be"):
                _ = kornia.geometry.relative_transformation(first, second)

        # Testing if exception is thrown when one input has shape (7, 4, 4, 3)
        # whereas the other input has shape (4, 4)
        with pytest.raises(ValueError):
            _ = kornia.geometry.relative_transformation(to_check_1, to_check_4)

    def test_translation_4x4(self, device, dtype):
        offset = 10.0
        trans_01 = identity_matrix(batch_size=1, device=device, dtype=dtype)[0]
        trans_02 = identity_matrix(batch_size=1, device=device, dtype=dtype)[0]
        trans_02[..., :3, -1] += offset  # add offset to translation vector

        trans_12 = kgl.relative_transformation(trans_01, trans_02)
        trans_02_hat = kgl.compose_transformations(trans_01, trans_12)
        self.assert_close(trans_02_hat, trans_02, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_rotation_translation_Bx4x4(self, batch_size, device, dtype):
        offset = 10.0
        x, y, z = 0.0, 0.0, kornia.pi
        ones = torch.ones(batch_size, device=device, dtype=dtype)
        rmat_02 = euler_angles_to_rotation_matrix(x * ones, y * ones, z * ones)

        trans_01 = identity_matrix(batch_size, device=device, dtype=dtype)
        trans_02 = identity_matrix(batch_size, device=device, dtype=dtype)
        trans_02[..., :3, -1] += offset  # add offset to translation vector
        trans_02[..., :3, :3] = rmat_02[..., :3, :3]

        trans_12 = kgl.relative_transformation(trans_01, trans_02)
        trans_02_hat = kgl.compose_transformations(trans_01, trans_12)
        self.assert_close(trans_02_hat, trans_02, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_gradcheck(self, batch_size, device):
        trans_01 = identity_matrix(batch_size, device=device, dtype=torch.float64)
        trans_02 = identity_matrix(batch_size, device=device, dtype=torch.float64)

        self.gradcheck(kgl.relative_transformation, (trans_01, trans_02))

    def test_broadcast(self, device, dtype):
        # Broadcasting batch size 1 against B in both directions (#4933)
        A = _rigid_transforms(1, device=device, dtype=dtype)
        B = _rigid_transforms(3, device=device, dtype=dtype)
        out_ab = kgl.relative_transformation(A, B)
        out_ba = kgl.relative_transformation(B, A)
        assert out_ab.shape == (3, 4, 4)
        assert out_ba.shape == (3, 4, 4)
        self.assert_close(out_ab, kgl.inverse_transformation(A) @ B)
        self.assert_close(out_ba, kgl.inverse_transformation(B) @ A)

    def test_broadcast_unbatched_against_batch(self, device, dtype):
        # The documented batch-of-one broadcast also applies when the singleton is the unbatched (4, 4) form.
        single = _rigid_transforms(1, device=device, dtype=dtype)[0]
        batch = _rigid_transforms(3, device=device, dtype=dtype)

        out_ab = kgl.relative_transformation(single, batch)
        out_ba = kgl.relative_transformation(batch, single)

        assert out_ab.shape == out_ba.shape == (3, 4, 4)
        self.assert_close(out_ab, kgl.inverse_transformation(single).unsqueeze(0) @ batch)
        self.assert_close(out_ba, kgl.inverse_transformation(batch) @ single.unsqueeze(0))

    def test_mismatched_batch_exception(self, device, dtype):
        A = identity_matrix(batch_size=2, device=device, dtype=dtype)
        B = identity_matrix(batch_size=3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Incompatible batch shapes"):
            kgl.relative_transformation(A, B)


class TestPointsLinesDistances(BaseTester):
    def test_smoke(self, device, dtype):
        pts = torch.rand(1, 1, 2, device=device, dtype=dtype)
        lines = torch.rand(1, 1, 3, device=device, dtype=dtype)
        distances = kgl.point_line_distance(pts, lines)
        assert distances.shape == (1, 1)

        # homogeneous
        pts = torch.rand(1, 1, 3, device=device, dtype=dtype)
        lines = torch.rand(1, 1, 3, device=device, dtype=dtype)
        distances = kgl.point_line_distance(pts, lines)
        assert distances.shape == (1, 1)

    @pytest.mark.parametrize(
        "batch_size, sample_size", [(1, 1), (2, 1), (4, 1), (7, 1), (1, 3), (2, 3), (4, 3), (7, 3)]
    )
    def test_shape(self, batch_size, sample_size, device, dtype):
        B, N = batch_size, sample_size
        pts = torch.rand(B, N, 2, device=device, dtype=dtype)
        lines = torch.rand(B, N, 3, device=device, dtype=dtype)
        distances = kgl.point_line_distance(pts, lines)
        assert distances.shape == (B, N)

    @pytest.mark.parametrize(
        "batch_size, extra_dim_size", [(1, 1), (2, 1), (4, 1), (7, 1), (1, 3), (2, 3), (4, 3), (7, 3)]
    )
    def test_shapes(self, batch_size, extra_dim_size, device, dtype):
        B, T, N = batch_size, extra_dim_size, 3
        pts = torch.rand(B, T, N, 2, device=device, dtype=dtype)
        lines = torch.rand(B, T, N, 3, device=device, dtype=dtype)
        distances = kgl.point_line_distance(pts, lines)
        assert distances.shape == (B, T, N)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
    def test_functional(self, device):
        pts = torch.tensor([1.0, 0], device=device, dtype=torch.float64).view(1, 1, 2).tile(1, 6, 1)
        lines = torch.tensor(
            [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
            device=device,
            dtype=torch.float64,
        ).view(1, 6, 3)
        distances = kgl.point_line_distance(pts, lines)
        distances_expected = torch.tensor(
            [
                0.0,
                1.0,
                1.0,
                2.0,
                torch.sqrt(torch.tensor(2, dtype=torch.float64)) / 2,
                torch.sqrt(torch.tensor(2, dtype=torch.float64)),
            ],
            device=device,
        ).view(1, 6)
        self.assert_close(distances, distances_expected, rtol=1e-6, atol=1e-6)

    def test_gradcheck(self, device):
        pts = torch.rand(2, 3, 2, device=device, requires_grad=True, dtype=torch.float64)
        lines = torch.rand(2, 3, 3, device=device, requires_grad=True, dtype=torch.float64)
        self.gradcheck(kgl.point_line_distance, (pts, lines))
        # homogeneous points with weights away from 0 and 1
        pts = (torch.rand(2, 3, 3, device=device, dtype=torch.float64) + 0.5).requires_grad_(True)
        self.gradcheck(kgl.point_line_distance, (pts, lines))

    def test_homogeneous_weight_4935(self, device, dtype):
        # #4935: the third coordinate of a (*, N, 3) point was ignored, so the point (1.5, -0.7) was 2.68 from
        # 3x + 4y + 10 = 0 when written as (3, -1.4, 2) and 1.66 as (-1.5, 0.7, -1), instead of 2.34. The homogeneous
        # distance is |ax + by + cw| / (|w| |(a, b)|), and a point at infinity (w = 0) is at distance inf.
        line = torch.tensor([[[3.0, 4.0, 10.0]]], device=device, dtype=dtype)
        point = torch.tensor([[[1.5, -0.7]]], device=device, dtype=dtype)
        expected = torch.tensor([[2.34]], device=device, dtype=dtype)
        self.assert_close(kgl.point_line_distance(point, line), expected)
        for w in (1.0, 2.0, -1.0, 0.25):
            homogeneous = torch.cat((w * point, torch.full_like(point[..., :1], w)), dim=-1)
            self.assert_close(kgl.point_line_distance(homogeneous, line), expected)
        at_infinity = torch.tensor([[[1.5, -0.7, 0.0]]], device=device, dtype=dtype, requires_grad=True)
        distance = kgl.point_line_distance(at_infinity, line)
        assert bool(distance.isposinf().all()), distance
        distance.sum().backward()
        assert bool(torch.isfinite(at_infinity.grad).all()), at_infinity.grad


class TestEuclideanDistance(BaseTester):
    def test_smoke(self, device, dtype):
        pt1 = torch.tensor([0, 0, 0], device=device, dtype=dtype)
        pt2 = torch.tensor([1, 0, 0], device=device, dtype=dtype)
        dst = kgl.euclidean_distance(pt1, pt2)
        self.assert_close(dst, torch.tensor(1.0, device=device, dtype=dtype))

    def test_coincident_points_are_zero(self, device, dtype):
        # Exactly 0 with a zero gradient, as torch.linalg.norm gives. Compared exactly: the former sqrt(eps)
        # floor of 1e-3 is inside the default float16 and bfloat16 tolerances.
        pt1 = torch.zeros(3, device=device, dtype=dtype, requires_grad=True)
        pt2 = torch.zeros(3, device=device, dtype=dtype)
        dst = kgl.euclidean_distance(pt1, pt2)
        assert dst.item() == 0.0
        (grad,) = torch.autograd.grad(dst.sum(), pt1)
        assert (grad == 0).all(), grad

    @pytest.mark.applies_to(
        when=lambda p: p["dist"] ** 2 >= torch.finfo(getattr(torch, p["dtype_name"])).tiny,
        reason="the squared distance is subnormal in the dtype",
    )
    @pytest.mark.parametrize("dist", [1e-4, 1e-3, 1e-2, 1.0])
    def test_distance_is_exact(self, device, dtype, dist):
        pt1 = torch.zeros(3, device=device, dtype=dtype)
        pt2 = torch.tensor([dist, 0.0, 0.0], device=device, dtype=dtype)
        # relative tolerance only: the default half tolerances would absorb the former bias of up to 1e-3
        rtol = 2 * torch.finfo(dtype).eps
        self.assert_close(kgl.euclidean_distance(pt1, pt2), pt2[0], rtol=rtol, atol=0.0)

    @pytest.mark.parametrize("shape", [(2,), (3,), (1, 2), (2, 3)])
    def test_cardinality(self, device, dtype, shape):
        pt1 = torch.rand(shape, device=device, dtype=dtype)
        pt2 = torch.rand(shape, device=device, dtype=dtype)
        dst = kgl.euclidean_distance(pt1, pt2)
        assert len(dst.shape) == len(shape) - 1

    def test_exception(self, device, dtype):
        pt1 = torch.tensor([0, 0, 0], device=device, dtype=dtype)
        pt2 = torch.rand(1, 2, device=device, dtype=dtype)
        with pytest.raises(RuntimeError):
            kgl.euclidean_distance(pt1, pt2)

    def test_gradcheck(self, device):
        pt1 = torch.rand(2, 3, device=device, dtype=torch.float64, requires_grad=True)
        pt2 = torch.rand(2, 3, device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(kgl.euclidean_distance, (pt1, pt2))

    def test_dynamo(self, device, dtype, torch_optimizer):
        pt1 = torch.rand(2, 3, device=device, dtype=dtype)
        pt2 = torch.rand(2, 3, device=device, dtype=dtype)
        op = kgl.euclidean_distance
        op_optimized = torch_optimizer(op)
        self.assert_close(op(pt1, pt2), op_optimized(pt1, pt2))


# Two rigid, non-commuting transforms (T01 T02 != T02 T01 by 0.854), neither the identity nor a pure translation.
# Generated in float64:
#   from kornia.geometry.liegroup import Se3
#   T01 = Se3.exp(torch.tensor([1.0, -2.0, 3.0, 0.4, 0.2, -0.3], dtype=torch.float64)).matrix()
#   T02 = Se3.exp(torch.tensor([0.3, 0.1, -0.2, -0.1, 0.3, 0.05], dtype=torch.float64)).matrix()
_T01 = [
    [0.9365557269934556, 0.32475143364814213, 0.13190859175670216, 0.8932266973410873],
    [-0.24666617456316434, 0.8779917826797222, -0.4102270442977377, -2.6663426561315666],
    [-0.24903648038416887, 0.35166309998400436, 0.9023934261437778, 2.4134071590337385],
    [0.0, 0.0, 0.0, 1.0],
]
_T02 = [
    [0.9541437047897824, -0.06402251222932676, 0.2924224829555252, 0.26284367361699246],
    [0.034277888309185565, 0.9938032033499706, 0.10573655651854763, 0.09532423813367488],
    [-0.2973799202755487, -0.09086424455847703, 0.9504256267997647, -0.24625808156806428],
    [0.0, 0.0, 0.0, 1.0],
]


class TestLinalgConventions(BaseTester):
    @staticmethod
    def _fixture(device, dtype):
        t01 = torch.tensor(_T01, device=device, dtype=dtype)
        t02 = torch.tensor(_T02, device=device, dtype=dtype)
        # precondition: the pair does not commute, so an operand swap changes every result below, and neither
        # transform is a pure translation
        assert (t01 @ t02 - t02 @ t01).abs().max() > 0.5
        eye = torch.eye(3, device=device, dtype=dtype)
        assert (t01[:3, :3] - eye).abs().max() > 0.1
        assert (t02[:3, :3] - eye).abs().max() > 0.1
        return t01, t02

    def test_convention_relative_transformation_is_inverse_first_times_second(self, device, dtype):
        t01, t02 = self._fixture(device, dtype)
        # trans_12 = trans_01^-1 @ trans_02, generated in float64 as torch.linalg.inv(T01) @ T02
        expected = torch.tensor(
            [
                [0.9592120041966407, -0.2824697732662307, 0.01109766624060022, -0.6092449687748074],
                [0.23537769566281422, 0.8198060415906909, 0.5220300705475368, 1.2846969255319278],
                [-0.15655564949731832, -0.49812536711386907, 0.8528548805325243, -3.6161278131582963],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        trans_12 = kgl.relative_transformation(t01, t02)
        self.assert_close(trans_12, expected)
        # and composing it back onto trans_01 recovers trans_02
        self.assert_close(kgl.compose_transformations(t01, trans_12), t02)

    def test_convention_compose_transformations_order(self, device, dtype):
        t01, t02 = self._fixture(device, dtype)
        # compose(a, b) = a @ b, generated in float64 as T01 @ T02
        expected = torch.tensor(
            [
                [0.8655135779661945, 0.25079259002638926, 0.4335773554326974, 1.1378675714180575],
                [-0.08326598765280734, 0.9256182047971615, -0.3691852031816589, -2.5464616769031294],
                [-0.4939160066816611, 0.28343255941393825, 0.8220176169691901, 2.1592498388088193],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(kgl.compose_transformations(t01, t02), expected)

    def test_convention_transform_points_maps_frame1_to_frame0(self, device, dtype):
        t01, _ = self._fixture(device, dtype)
        points_1 = torch.tensor([[[1.0, 2.0, 3.0]]], device=device, dtype=dtype)
        # points_0 = R01 p1 + t01, generated in float64 as (T01 @ [1, 2, 3, 1])[:3]; the inverse direction,
        # inv(T01) @ p1, is [-1.197, 4.338, -1.371]
        expected = torch.tensor(
            [[[2.8750110669009334, -2.3877063982284996, 5.5748771570489115]]], device=device, dtype=dtype
        )
        self.assert_close(kgl.transform_points(t01[None], points_1), expected)

    def test_convention_transform_points_projective_division(self, device, dtype):
        # A homography with a non-trivial last row: w = 0.1 * 2 + 2 = 2.2, and the result is (x, y) / w.
        trans = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.0, 2.0]]], device=device, dtype=dtype)
        points = torch.tensor([[[2.0, 3.0]]], device=device, dtype=dtype)
        expected = torch.tensor([[[2.0 / 2.2, 3.0 / 2.2]]], device=device, dtype=dtype)
        self.assert_close(kgl.transform_points(trans, points), expected)

    def test_convention_inverse_transformation_assumes_rigid(self, device, dtype):
        t01, t02 = self._fixture(device, dtype)
        # A non-rigid matrix: the rotation block of T01 scaled by 2.
        m = t01.clone()
        m[:3, :3] = 2.0 * m[:3, :3]
        eye3 = torch.eye(3, device=device, dtype=dtype)
        # precondition: m is not rigid (M^T M = 4 I)
        assert (m[:3, :3].T @ m[:3, :3] - eye3).abs().max() > 1.0
        inv = kgl.inverse_transformation(m)
        # The rigid formula [M^T, -M^T t; 0, 1] is applied without validation: the rotation block is the transpose
        # to the bit, and the result is not the inverse of m (inv @ m = [4 I, ...], residual 3).
        assert torch.equal(inv[:3, :3], m[:3, :3].T)
        # generated in float64 as -(2 R01)^T t01
        expected_t = torch.tensor(
            [-1.7864533946821743, 2.4044880965764657, -6.778945795191922], device=device, dtype=dtype
        )
        self.assert_close(inv[:3, 3], expected_t)
        assert (inv @ m - torch.eye(4, device=device, dtype=dtype)).abs().max() > 1.0
        # relative_transformation inverts its first argument the same way, without validation.
        self.assert_close(kgl.relative_transformation(m, t02), inv @ t02)

    def test_convention_transform_helpers_read_the_top_three_rows(self, device, dtype):
        t01, t02 = self._fixture(device, dtype)
        # compose, relative and inverse read only the top three rows of each input and write [0, 0, 0, 1] as the
        # last row of the result, so a projective last row is used as if it were [0, 0, 0, 1].
        row = torch.tensor([0.1, -0.2, 0.05, 1.3], device=device, dtype=dtype)
        p02, p01 = t02.clone(), t01.clone()
        p02[3], p01[3] = row, row
        # precondition: the projective row changes the full product
        assert (t01 @ p02 - t01 @ t02).abs().max() > 0.5
        self.assert_close(kgl.compose_transformations(t01, p02), t01 @ t02)
        self.assert_close(kgl.relative_transformation(t01, p02), kgl.inverse_transformation(t01) @ t02)
        self.assert_close(kgl.inverse_transformation(p01), kgl.inverse_transformation(t01))

    def test_convention_relative_transformation_vs_relative_camera_motion(self, device, dtype):
        # Read as world-to-camera extrinsics E1 = T01, E2 = T02, relative_camera_motion returns E2 E1^-1, which is
        # relative_transformation(E2^-1, E1^-1) and not relative_transformation(E1, E2).
        e1, e2 = self._fixture(device, dtype)
        # generated in float64 as (T02 @ torch.linalg.inv(T01))[:3]
        expected = torch.tensor(
            [
                [0.9113903863880556, -0.4115258281569324, 0.0037491811348190907, -1.6575517215108124],
                [0.36878972792479336, 0.8207198555059045, 0.4363634441099808, 0.9011091069599761],
                [-0.18265185511400522, -0.39631478844236734, 0.8997626844258959, -3.311313297965872],
            ],
            device=device,
            dtype=dtype,
        )
        rot, t = kornia.geometry.epipolar.relative_camera_motion(
            e1[None, :3, :3], e1[None, :3, 3:], e2[None, :3, :3], e2[None, :3, 3:]
        )
        self.assert_close(torch.cat([rot, t], -1)[0], expected)
        inv_e1, inv_e2 = kgl.inverse_transformation(e1), kgl.inverse_transformation(e2)
        self.assert_close(kgl.relative_transformation(inv_e2, inv_e1)[:3], expected)
        # control: the same-order call is off by more than 1 on this pair
        assert (kgl.relative_transformation(e1, e2)[:3] - expected).abs().max() > 0.5

    def test_point_line_distance_does_not_depend_on_the_scale_of_the_line_4881(self, device, dtype):
        # #4881: eps = 1e-9 was added to the line norm, |ax + by + c| / (||(a, b)|| + eps), so the point (1.5, -0.7)
        # was 1.95 from 1e-9 * (3x + 4y + 10 = 0) instead of 2.34 (11.7 / 5), and a line with a = b = 0 scored
        # |c| / eps. The distance is the same at every scale, and such a line is at distance inf.
        point = torch.tensor([[1.5, -0.7]], device=device, dtype=dtype)
        line = torch.tensor([[3.0, 4.0, 10.0]], device=device, dtype=dtype)
        exact = torch.tensor([2.34], device=device, dtype=dtype)
        # A 1e-9-scaled line flushes to zero in float16, and the squared norm of a 1e3-scaled one overflows it.
        scales = (1.0, 1e-3, 10.0) if dtype == torch.float16 else (1.0, 1e-9, 1e3)
        for scale in scales:
            self.assert_close(kgl.point_line_distance(point, scale * line), exact)
        singular = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], device=device, dtype=dtype, requires_grad=True)
        distance = kgl.point_line_distance(point, singular)
        assert distance.isposinf().all(), distance
        distance.sum().backward()
        assert torch.isfinite(singular.grad).all(), singular.grad

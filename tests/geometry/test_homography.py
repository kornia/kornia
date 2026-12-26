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

import re

import pytest
import torch

import kornia
from kornia.core.exceptions import BaseError, ShapeError
from kornia.geometry.conversions import convert_points_from_homogeneous
from kornia.geometry.epipolar import normalize_points
from kornia.geometry.homography import (
    _four_point_homography,
    _homography_design_rows,
    _homography_from_dlt_system,
    _oneway_transfer_error_shared_impl_,
    _rank8_null_vector,
    _transfer_basis,
    _transfer_errors,
    _transfer_from_basis,
    find_homography_dlt,
    find_homography_dlt_iterated,
    find_homography_lines_dlt,
    find_homography_lines_dlt_iterated,
    line_segment_transfer_error_one_way,
    oneway_transfer_error,
    sample_is_valid_for_homography,
    sampson_homography_distance,
    symmetric_transfer_error,
)
from kornia.geometry.linalg import transform_points

from testing.base import BaseTester
from testing.geometry.create import create_random_homography

# Why the pinned-accuracy tests below do not apply to half precision.
_HALF_DLT = (
    "the fixture's pixel coordinates, 90 to 450 px, round to 0.25 px in float16 and 2 px in bfloat16, and the "
    "transfer errors these pins bound are measured on them in the input dtype"
)
_HALF_POINTS = (
    "kornia evaluates the transfer errors in the input dtype, and the fixture's pixel coordinates carry up to 2 px "
    "of rounding in bfloat16 (0.25 px in float16), the size of the offsets these pins measure"
)
_HALF_LINES = (
    "the line DLT and these references build the unnormalised image-2 lines in the input dtype; their constant term "
    "is of order (pixel coordinate)**2, which overflows float16 and which bfloat16 cannot resolve"
)

# A mild warp of the unit square and spread-out points and segments in it. Their exact correspondences give DLT
# systems whose smallest non-zero singular value is 0.32 (points) and 0.27 (segments) of the largest, so a batched
# fit matches the unbatched one in every dtype and on every device.
_EXACT_H = torch.tensor([[1.05, 0.03, 0.1], [-0.02, 0.98, 0.05], [0.01, 0.02, 1.0]])
_SPREAD_POINTS = torch.tensor([[0.1, 0.1], [0.9, 0.15], [0.85, 0.9], [0.15, 0.8]])
_SPREAD_SEGMENTS = torch.tensor(
    [
        [[0.1, 0.1], [0.9, 0.2]],
        [[0.2, 0.8], [0.8, 0.9]],
        [[0.1, 0.9], [0.3, 0.1]],
        [[0.7, 0.1], [0.9, 0.9]],
        [[0.4, 0.3], [0.6, 0.7]],
    ]
)


class TestSampleValidation(BaseTester):
    def test_good(self, device, dtype):
        pts1 = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], device=device, dtype=dtype)[None]
        mask = sample_is_valid_for_homography(pts1, pts1)
        expected = torch.tensor([True], device=device, dtype=torch.bool)
        assert torch.equal(mask, expected)

    def test_bad(self, device, dtype):
        pts1 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=device, dtype=dtype)[None]

        pts2 = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], device=device, dtype=dtype)[None]
        mask = sample_is_valid_for_homography(pts1, pts2)
        expected = torch.tensor([False], device=device, dtype=torch.bool)
        assert torch.equal(mask, expected)

    def test_batch(self, device, dtype):
        batch_size = 5
        pts1 = torch.rand(batch_size, 4, 2, device=device, dtype=dtype)
        pts2 = torch.rand(batch_size, 4, 2, device=device, dtype=dtype)
        mask = sample_is_valid_for_homography(pts1, pts2)
        assert mask.shape == torch.Size([batch_size])

    def test_exception(self, device, dtype):
        pts1 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 5, 2, device=device, dtype=dtype)
        message = "points1 and points2 must have the same shape, got [1, 4, 2] and [1, 5, 2]."
        with pytest.raises(ShapeError, match=re.escape(message)):
            sample_is_valid_for_homography(pts1, pts2)


class TestOneWayError(BaseTester):
    def test_smoke(self, device, dtype):
        pts1 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        assert oneway_transfer_error(pts1, pts2, H).shape == (1, 6)

    def test_batch(self, device, dtype):
        batch_size = 5
        pts1 = torch.rand(batch_size, 3, 2, device=device, dtype=dtype)
        pts2 = torch.rand(batch_size, 3, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        assert oneway_transfer_error(pts1, pts2, H).shape == (batch_size, 3)

    def test_gradcheck(self, device):
        # generate input data
        batch_size, num_points, num_dims = 2, 3, 2
        points1 = torch.rand(batch_size, num_points, num_dims, device=device, dtype=torch.float64, requires_grad=True)
        points2 = torch.rand(batch_size, num_points, num_dims, device=device, dtype=torch.float64)
        H = create_random_homography(points1, 3)
        self.gradcheck(oneway_transfer_error, (points1, points2, H))

    def test_shift(self, device, dtype):
        pts1 = torch.zeros(3, 2, device=device, dtype=dtype)[None]
        pts2 = torch.tensor([[1.0, 0.0], [2.0, 0.0], [2.0, 2.0]], device=device, dtype=dtype)[None]
        H = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device)[None]
        expected = torch.tensor([0.0, 1.0, 5.0], device=device, dtype=dtype)[None]
        self.assert_close(oneway_transfer_error(pts1, pts2, H), expected, atol=1e-4, rtol=1e-4)


class TestLineSegmentOneWayError(BaseTester):
    def test_smoke(self, device, dtype):
        ls1 = torch.rand(1, 6, 2, 2, device=device, dtype=dtype)
        ls2 = torch.rand(1, 6, 2, 2, device=device, dtype=dtype)
        H = create_random_homography(ls1, 3)
        assert line_segment_transfer_error_one_way(ls1, ls2, H).shape == (1, 6)

    def test_batch(self, device, dtype):
        batch_size = 5
        ls1 = torch.rand(batch_size, 3, 2, 2, device=device, dtype=dtype)
        ls2 = torch.rand(batch_size, 3, 2, 2, device=device, dtype=dtype)
        H = create_random_homography(ls1, 3)
        assert line_segment_transfer_error_one_way(ls1, ls2, H).shape == (batch_size, 3)

    def test_gradcheck(self, device):
        # generate input data
        batch_size, num_points, num_dims = 2, 3, 2
        ls1 = torch.rand(batch_size, num_points, num_dims, 2, device=device, dtype=torch.float64, requires_grad=True)
        ls2 = torch.rand(batch_size, num_points, num_dims, 2, device=device, dtype=torch.float64)
        H = create_random_homography(ls1, 3)
        self.gradcheck(line_segment_transfer_error_one_way, (ls1, ls2, H))

    def test_shift(self, device, dtype):
        pts1 = torch.zeros(3, 2, device=device, dtype=dtype)[None]
        pts1_end = torch.ones(3, 2, device=device, dtype=dtype)[None]
        ls1 = torch.stack([pts1, pts1_end], dim=2)

        pts2 = torch.tensor([[1.0, 0.0], [2.0, 0.0], [2.0, 2.0]], device=device, dtype=dtype)[None]
        pts2_end = pts2 + torch.ones(3, 2, device=device, dtype=dtype)[None]
        ls2 = torch.stack([pts2, pts2_end], dim=2)
        H = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device)[None]
        # The perpendicular distance in pixels: the mapped endpoints miss the image-2 line by sqrt(2)/2, the
        # distance of (1, 1) from the line through (2, 0)-(3, 1) and (2, 2)-(3, 3). #4867 scaled it by the
        # image-2 segment length, sqrt(2), and reported 1.
        expected = torch.tensor([0.0, 0.70710678, 0.70710678], device=device, dtype=dtype)[None]
        self.assert_close(line_segment_transfer_error_one_way(ls1, ls2, H), expected, atol=1e-4, rtol=1e-4)

    def test_zero_length_segment(self, device, dtype):
        # A zero-length image-2 segment defines no line: its (a, b) is zero, so the line is left unscaled and the
        # error reads 0 instead of 0 / 0, with finite gradients. The next segment is 1 px from its line.
        ls1 = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]], device=device, dtype=dtype)
        ls2 = torch.tensor([[[[2.0, 3.0], [2.0, 3.0]], [[0.0, 1.0], [1.0, 1.0]]]], device=device, dtype=dtype)
        ls2.requires_grad_()
        H = torch.eye(3, device=device, dtype=dtype)[None]
        error = line_segment_transfer_error_one_way(ls1, ls2, H)
        self.assert_close(error, torch.tensor([[0.0, 1.0]], device=device, dtype=dtype))
        error.sum().backward()
        assert torch.isfinite(ls2.grad).all()

    def test_endpoint_mapped_to_infinity_6392(self, device, dtype):
        # H sends x = -1 to the line at infinity (w' = x + 1). The error of a segment with an endpoint there is inf,
        # as oneway_transfer_error's is (#4881). It used to read 1 there, because transform_points returns the
        # numerator unchanged for |w'| <= 1e-8, and RANSAC counted the segment as an inlier.
        H = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]], device=device, dtype=dtype)
        ls2 = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]] * 3], device=device, dtype=dtype)  # the line y = 0
        near = -1.0 + 2.0**-6  # exact in every dtype: w' = 1 / 64, so the point maps to y' = 64
        ls1 = torch.tensor(
            [[[[-1.0, 1.0], [-1.0, 1.0]], [[-1.0, 1.0], [0.0, 1.0]], [[near, 1.0], [near, 1.0]]]],
            device=device,
            dtype=dtype,
        )
        ls1.requires_grad_()
        for squared in (False, True):
            error = line_segment_transfer_error_one_way(ls1, ls2, H, squared=squared)
            assert torch.isinf(error[0, :2]).all()  # both endpoints, or one, at infinity
            self.assert_close(error[0, 2], torch.tensor(64.0**2 if squared else 64.0, device=device, dtype=dtype))
            # No gradient flows through the inf, not even to the finite endpoint of the second segment.
            (grad,) = torch.autograd.grad(error[0, :2].sum(), ls1)
            assert torch.equal(grad, torch.zeros_like(grad))

        # A zero-length image-2 segment defines no line and still reads 0; a NaN endpoint gives NaN.
        empty = torch.tensor([[[[2.0, 3.0], [2.0, 3.0]]]], device=device, dtype=dtype)
        self.assert_close(
            line_segment_transfer_error_one_way(ls1[:, :1].detach(), empty, H),
            torch.zeros(1, 1, device=device, dtype=dtype),
        )
        nan = ls1[:, :1].detach().clone()
        nan[..., 0, 0] = float("nan")
        assert line_segment_transfer_error_one_way(nan, ls2[:, :1], H).isnan().all()
        # A NaN distance at w' = 0 stays NaN rather than becoming inf.
        nan_h = H.clone()
        nan_h[0, 0, 0] = float("nan")
        assert line_segment_transfer_error_one_way(ls1[:, :1].detach(), ls2[:, :1], nan_h).isnan().all()

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="float64 is not supported on MPS")
    def test_endpoint_near_infinity_float64_6392(self, device):
        # The issue's case: at w' = 5e-9 the error is 2e8, where the OpenCV-style dehomogenization made it 1.
        H = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]], device=device, dtype=torch.float64)
        ls2 = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]], device=device, dtype=torch.float64)
        ls1 = torch.tensor([[[[-1.0 + 5e-9, 1.0], [-1.0 + 5e-9, 1.0]]]], device=device, dtype=torch.float64)
        error = line_segment_transfer_error_one_way(ls1, ls2, H)
        self.assert_close(error, torch.full_like(error, 2e8), rtol=1e-6, atol=0.0)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="float64 is not supported on MPS")
    def test_mixed_dtypes_and_extreme_homography(self, device, dtype):
        # Points are mapped in the dtype of H and the error is returned in theirs, as transform_points did.
        ls1 = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]], device=device, dtype=dtype)
        ls2 = torch.tensor([[[[0.0, 1.0], [1.0, 1.0]]]], device=device, dtype=dtype)  # the line y = 1
        H = torch.eye(3, device=device, dtype=torch.float64)[None]
        error = line_segment_transfer_error_one_way(ls1, ls2, H)
        assert error.dtype == dtype
        self.assert_close(error, torch.full_like(error, 0.5))
        # A float64 destination line keeps its precision with a float32 H and float32 points: the 1e-8 distance is
        # not rounded away by computing in float32.
        ls1 = torch.tensor([[[[0.0, 1.0], [1.0, 1.0]]]], device=device, dtype=torch.float32)
        ls2 = torch.tensor([[[[0.0, 1.0 + 1e-8], [1.0, 1.0 + 1e-8]]]], device=device, dtype=torch.float64)
        H = torch.eye(3, device=device, dtype=torch.float32)[None]
        error = line_segment_transfer_error_one_way(ls1, ls2, H)
        assert error.dtype == torch.float64
        self.assert_close(error, torch.full_like(error, 1e-8), rtol=1e-6, atol=0.0)
        # The distance is formed from the homogeneous coordinates, so a mapped x' past the float32 range does not
        # turn a zero distance into inf * 0 = NaN.
        H = torch.diag(torch.tensor([1e30, 1.0, 1e-10], device=device, dtype=torch.float32))[None]
        ls1 = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]], device=device, dtype=torch.float32)
        ls2 = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]], device=device, dtype=torch.float32)  # the line y = 0
        self.assert_close(line_segment_transfer_error_one_way(ls1, ls2, H), torch.zeros(1, 1, device=device))

    def test_scaling_homography_does_not_overflow_half(self, device, dtype):
        # The distance is computed in at least float32: a scaling H maps (70, 70) to x' = 70000, past the float16
        # maximum, and float16 arithmetic read the 1 px distance as NaN. The result keeps the input dtype.
        H = 1000 * torch.eye(3, device=device, dtype=dtype)[None]
        ls1 = torch.tensor([[[[70.0, 70.0], [71.0, 70.0]]]], device=device, dtype=dtype)
        ls2 = torch.tensor([[[[70.0, 71.0], [71.0, 71.0]]]], device=device, dtype=dtype)  # the line y = 71
        error = line_segment_transfer_error_one_way(ls1, ls2, H)
        assert error.dtype == dtype
        self.assert_close(error, torch.ones_like(error))

    def test_mean_of_large_endpoint_distances_is_kept(self, device, dtype):
        # The endpoint distances are averaged in the working dtype and only then cast: two distances of 32768, each
        # representable in float16, have a sum past its maximum, and averaging in float16 read inf.
        H = torch.diag(torch.tensor([1.0, 1.0, 2.0**-30], device=device, dtype=torch.float32))[None]
        ls1 = torch.tensor([[[[0.0, 2.0**-15], [1.0, 2.0**-15]]]], device=device, dtype=dtype)
        ls2 = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]], device=device, dtype=dtype)  # the line y = 0
        error = line_segment_transfer_error_one_way(ls1, ls2, H)
        assert error.dtype == dtype
        self.assert_close(error, torch.full_like(error, 32768.0))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason=_HALF_LINES)
    def test_matches_the_mapped_endpoint_distances(self, device, dtype):
        # Away from infinity the error is the mean distance of the dehomogenized mapped endpoints from the unit line.
        torch.manual_seed(0)
        ls1 = torch.rand(2, 7, 2, 2, device=device, dtype=dtype) * 10
        ls2 = torch.rand(2, 7, 2, 2, device=device, dtype=dtype) * 10
        H = create_random_homography(ls1, 3)
        a, b = ls2[:, :, 0], ls2[:, :, 1]
        normal = torch.stack([a[..., 1] - b[..., 1], b[..., 0] - a[..., 0]], -1)
        normal = normal / normal.norm(dim=-1, keepdim=True)

        def distance(p):
            q = torch.cat([p, torch.ones_like(p[..., :1])], -1) @ H.transpose(-2, -1)
            return ((q[..., :2] / q[..., 2:] - a) * normal).sum(-1).abs()

        expected = 0.5 * (distance(ls1[:, :, 0]) + distance(ls1[:, :, 1]))
        self.assert_close(line_segment_transfer_error_one_way(ls1, ls2, H), expected)

    def test_batch_one_ls2_broadcasts(self, device, dtype):
        # ls2 with a batch of 1 against a batch of ls1 and H broadcasts, as it did through transform_points.
        torch.manual_seed(0)
        ls1 = torch.rand(4, 5, 2, 2, device=device, dtype=dtype) * 10
        ls2 = torch.rand(1, 5, 2, 2, device=device, dtype=dtype) * 10
        H = create_random_homography(ls1, 3)
        expected = line_segment_transfer_error_one_way(ls1, ls2.expand(4, 5, 2, 2), H)
        self.assert_close(line_segment_transfer_error_one_way(ls1, ls2, H), expected, atol=0.0, rtol=0.0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="CPU and CUDA autocast")
    def test_autocast_does_not_reach_the_mapping(self, device):
        # A caller's bfloat16 autocast ran H @ p in bfloat16, which rounds w' = 2**-10 to 0 and read inf, not 1024.
        H = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]], device=device)  # w' = x + 1
        ls1 = torch.tensor([[[[-1.0 + 2.0**-10, 1.0], [-1.0 + 2.0**-10, 1.0]]]], device=device)
        ls2 = torch.tensor([[[[0.0, 0.0], [1.0, 0.0]]]], device=device)  # the line y = 0
        with torch.autocast(device.type, dtype=torch.bfloat16):
            error = line_segment_transfer_error_one_way(ls1, ls2, H)
        assert error.dtype == torch.float32
        self.assert_close(error, torch.full_like(error, 1024.0), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("batch_size, num_segments", [(256, 256), (1, 2**16)])
    def test_2_pow_16_segments(self, batch_size, num_segments, device, dtype):
        # RANSAC scores a (B, N) batch of segments; with B * N or N reaching 2**16, MPS (torch 2.5.1 and 2.14) made
        # the endpoints homogeneous through a constant F.pad that returns garbage there and picked a wrong model
        # (#5443). Image-1 segment (0, a)-(1, a) maps by the x-shift to (1, a)-(2, a), d px from the image-2 line
        # y = a + d.
        idx = torch.arange(batch_size * num_segments, device=device).reshape(batch_size, num_segments)
        a, d = (idx % 7).to(dtype), (idx % 3).to(dtype)
        zero, one = torch.zeros_like(a), torch.ones_like(a)
        ls1 = torch.stack([torch.stack([zero, a], -1), torch.stack([one, a], -1)], dim=2)
        ls2 = torch.stack([torch.stack([zero, a + d], -1), torch.stack([2 * one, a + d], -1)], dim=2)
        H = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        H = H.expand(batch_size, 3, 3)
        self.assert_close(line_segment_transfer_error_one_way(ls1, ls2, H), d, atol=0.0, rtol=0.0)


class TestSymmetricTransferError(BaseTester):
    def test_smoke(self, device, dtype):
        pts1 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        assert symmetric_transfer_error(pts1, pts2, H).shape == (1, 6)

    def test_batch(self, device, dtype):
        batch_size = 5
        pts1 = torch.rand(batch_size, 3, 2, device=device, dtype=dtype)
        pts2 = torch.rand(batch_size, 3, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        assert symmetric_transfer_error(pts1, pts2, H).shape == (batch_size, 3)

    def test_gradcheck(self, device):
        # generate input data
        batch_size, num_points, num_dims = 2, 3, 2
        points1 = torch.rand(batch_size, num_points, num_dims, device=device, dtype=torch.float64, requires_grad=True)
        points2 = torch.rand(batch_size, num_points, num_dims, device=device, dtype=torch.float64)
        H = create_random_homography(points1, 3)
        self.gradcheck(symmetric_transfer_error, (points1, points2, H))

    def test_shift(self, device, dtype):
        pts1 = torch.zeros(3, 2, device=device, dtype=dtype)[None]
        pts2 = torch.tensor([[1.0, 0.0], [2.0, 0.0], [2.0, 2.0]], device=device, dtype=dtype)[None]
        H = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device)[None]
        expected = torch.tensor([0.0, 2.0, 10.0], device=device, dtype=dtype)[None]
        self.assert_close(symmetric_transfer_error(pts1, pts2, H), expected, atol=1e-4, rtol=1e-4)

    def test_singular(self, device, dtype):
        max_num = torch.finfo(dtype).max
        pts1 = torch.rand(2, 5, 2, device=device, dtype=dtype, requires_grad=True)
        pts2 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        H = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(2, 1, 1)
        # Make second homography in the batch singular
        H[1] = 0.0
        H[1, 0, 0] = 1.0

        for squared in (True, False):
            err = symmetric_transfer_error(pts1, pts2, H, squared=squared)
            assert not torch.isnan(err).any()
            assert torch.isfinite(err[0]).all()
            expected_singular = torch.full_like(err[1], max_num)
            self.assert_close(err[1], expected_singular)

        # Check gradient finiteness across mixed batch
        err = symmetric_transfer_error(pts1, pts2, H)
        err[0].sum().backward()
        assert pts1.grad is not None
        assert not torch.isnan(pts1.grad).any()
        assert torch.isfinite(pts1.grad[0]).all()
        assert (pts1.grad[1] == 0.0).all()

    def test_singular_gradient_wrt_homography(self, device, dtype):
        pts1 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        pts2 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        H = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(2, 1, 1)
        H[1] = 0.0
        H[1, 0, 0] = 1.0
        H.requires_grad_(True)

        symmetric_transfer_error(pts1, pts2, H)[0].sum().backward()
        assert H.grad is not None
        assert torch.isfinite(H.grad).all()
        assert (H.grad[1] == 0.0).all()

    def test_singular_gradient_through_estimated_homography(self, device, dtype):
        # ``find_homography_dlt_iterated`` differentiates the error through an estimated ``H``, so a
        # singular intermediate must not poison the gradient of the correspondences that produced it.
        pts1 = torch.rand(2, 5, 2, device=device, dtype=dtype, requires_grad=True)
        pts2 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        eye = torch.eye(3, device=device, dtype=dtype)
        zeros = torch.zeros(3, 3, device=device, dtype=dtype)
        H = torch.stack([eye * pts1[0, 0, 0], zeros * pts1[1, 0, 0]])

        symmetric_transfer_error(pts1, pts2, H).sum().backward()
        assert pts1.grad is not None
        assert torch.isfinite(pts1.grad).all()


def _projective_homography():
    """A homography with non-zero h31 and h32, in float64 on the CPU (MPS has no float64)."""
    return torch.tensor([[1.1, 0.2, 5.0], [-0.1, 0.9, -3.0], [2e-3, -1e-3, 1.0]], dtype=torch.float64)


def _homography_residuals(point: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """The two algebraic rows of ``x2 x H x1`` for one correspondence ``(x, y, u, v)``, as a Jacobian oracle."""
    x1 = torch.stack([point[0], point[1], torch.ones((), dtype=point.dtype)])
    Hx = H @ x1
    return torch.stack([point[3] * Hx[2] - Hx[1], Hx[0] - point[2] * Hx[2]])


class TestSampsonHomographyDistance(BaseTester):
    # Expected values are formed in float64 on the CPU from the dtype-rounded inputs, then compared on the device.

    def test_smoke(self, device, dtype):
        pts1 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        assert sampson_homography_distance(pts1, pts2, H).shape == (1, 6)

    def test_points_broadcast_against_homographies(self, device, dtype):
        pts1 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        H = create_random_homography(torch.rand(4, 6, 2, device=device, dtype=dtype), 3)
        batched = sampson_homography_distance(pts1, pts2, H)
        assert batched.shape == (4, 6)
        for k in range(4):
            self.assert_close(batched[k : k + 1], sampson_homography_distance(pts1, pts2, H[k : k + 1]))

    def test_homogeneous_points(self, device, dtype):
        pts1 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        pts2 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        ones = torch.ones(2, 5, 1, device=device, dtype=dtype)
        self.assert_close(
            sampson_homography_distance(torch.cat([pts1, ones], -1), torch.cat([pts2, ones], -1), H),
            sampson_homography_distance(pts1, pts2, H),
        )

    def test_exact_correspondences_score_zero(self, device, dtype):
        H = _projective_homography()[None]
        pts1 = torch.rand(1, 10, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        pts2 = transform_points(H, pts1)
        actual = sampson_homography_distance(pts1.to(device, dtype), pts2.to(device, dtype), H.to(device, dtype))
        # The floor is the rounding of the inputs (coordinates up to ~6), not the formula.
        atol = {torch.float16: 1e-3, torch.bfloat16: 1e-2}.get(dtype, 1e-6)
        self.assert_close(actual, torch.zeros_like(actual), rtol=0.0, atol=atol)

    def test_invariant_to_homography_scale(self, device, dtype):
        H = _projective_homography()[None].to(device, dtype)
        pts1 = torch.rand(1, 10, 2, device=device, dtype=dtype) * 10
        pts2 = torch.rand(1, 10, 2, device=device, dtype=dtype) * 10
        self.assert_close(
            sampson_homography_distance(pts1, pts2, 4.0 * H),
            sampson_homography_distance(pts1, pts2, H),
            low_tolerance=True,
        )

    def test_affine_equals_exact_geometric_error(self, device, dtype):
        # For x2 = A x1 + c the constraint is linear, so the first-order correction is exact: r^T (I + A A^T)^-1 r.
        H = torch.eye(3, dtype=torch.float64)
        H[:2, :2] = torch.tensor([[1.3, 0.4], [-0.2, 0.8]], dtype=torch.float64)
        H[:2, 2] = torch.tensor([2.0, -1.0], dtype=torch.float64)
        H = H.to(dtype)
        generator = torch.Generator().manual_seed(1)
        pts1 = (torch.rand(1, 8, 2, generator=generator, dtype=torch.float64) * 4).to(dtype)
        pts2 = (torch.rand(1, 8, 2, generator=generator, dtype=torch.float64) * 4).to(dtype)
        A, c = H[:2, :2].double(), H[:2, 2].double()
        r = pts2[0].double() - pts1[0].double() @ A.T - c
        expected = (r * torch.linalg.solve(torch.eye(2, dtype=torch.float64) + A @ A.T, r.T).T).sum(-1)
        actual = sampson_homography_distance(pts1.to(device), pts2.to(device), H[None].to(device))[0]
        self.assert_close(actual, expected.to(device, dtype))

    def test_projective_matches_independent_jacobian(self, device, dtype):
        # h31 and h32 are non-zero, so a wrong projective term in the hand-written Jacobian changes the value; the
        # affine case, scale invariance and gradcheck cannot see one.
        H = _projective_homography()
        generator = torch.Generator().manual_seed(2)
        pts1 = torch.rand(12, 2, generator=generator, dtype=torch.float64) * 100
        noise = 0.7 * torch.randn(12, 2, generator=generator, dtype=torch.float64)
        pts2 = transform_points(H[None], pts1[None])[0] + noise
        pts1, pts2 = pts1.to(dtype).double(), pts2.to(dtype).double()
        expected = []
        for point in torch.cat([pts1, pts2], 1):
            e = _homography_residuals(point, H.to(dtype).double())
            J = torch.func.jacrev(_homography_residuals)(point, H.to(dtype).double())
            expected.append(e @ torch.linalg.solve(J @ J.T, e))
        expected = torch.stack(expected)
        actual = sampson_homography_distance(
            pts1[None].to(device, dtype), pts2[None].to(device, dtype), H[None].to(device, dtype)
        )
        self.assert_close(actual[0], expected.to(device, dtype), low_tolerance=True)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="the reference correction needs float64")
    def test_close_to_gold_standard_correction(self, device):
        # First order: within 1% of the exact two-image correction, found by Gauss-Newton, at 0.5 px noise.
        dtype = torch.float64
        H = _projective_homography().to(device)
        generator = torch.Generator().manual_seed(3)
        clean = (torch.rand(30, 2, generator=generator, dtype=dtype) * 100).to(device)
        pts1 = clean + 0.5 * torch.randn(30, 2, generator=generator, dtype=dtype).to(device)
        noise = 0.5 * torch.randn(30, 2, generator=generator, dtype=dtype).to(device)
        pts2 = transform_points(H[None], clean[None])[0] + noise
        estimate = pts1.clone()
        for _ in range(30):
            estimate = estimate.requires_grad_(True)
            residual = torch.cat([pts1 - estimate, pts2 - transform_points(H[None], estimate[None])[0]], 1)
            jacobian = torch.stack(
                [torch.autograd.grad(residual[:, k].sum(), estimate, retain_graph=True)[0] for k in range(4)], 1
            )
            estimate, residual = estimate.detach(), residual.detach()
            estimate = estimate - torch.linalg.solve(jacobian.mT @ jacobian, jacobian.mT @ residual[..., None])[..., 0]
        gold = (pts1 - estimate).square().sum(1) + (pts2 - transform_points(H[None], estimate[None])[0]).square().sum(1)
        self.assert_close(sampson_homography_distance(pts1[None], pts2[None], H[None])[0], gold, rtol=1e-2, atol=1e-6)

    def test_distance_is_root_of_squared(self, device, dtype):
        pts1 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 6, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        self.assert_close(
            sampson_homography_distance(pts1, pts2, H, squared=False),
            sampson_homography_distance(pts1, pts2, H).sqrt(),
        )

    def test_non_finite_inputs_give_nan(self, device, dtype):
        # As with oneway_transfer_error, a non-finite correspondence or homography scores NaN; inf is kept for a
        # singular J J^T, a well-defined input without a finite correction.
        pts = torch.rand(1, 3, 2, device=device, dtype=dtype)
        pts[0, 1] = float("nan")
        H = torch.eye(3, device=device, dtype=dtype)[None]
        for squared in (True, False):
            distances = sampson_homography_distance(pts, pts + 0.1, H, squared=squared)
            assert bool(torch.isnan(distances[0, 1]))
            assert bool(torch.isfinite(distances[0, [0, 2]]).all())
        nan_homography = torch.full((1, 3, 3), float("nan"), device=device, dtype=dtype)
        assert bool(torch.isnan(sampson_homography_distance(pts[:, :1], pts[:, :1], nan_homography)).all())

    @pytest.mark.parametrize("squared", [True, False])
    @pytest.mark.parametrize("invalid_input", [0, 1])
    def test_nonfinite_homogeneous_coordinates_give_nan(self, device, dtype, squared, invalid_input):
        points = torch.tensor([[[1.0, 2.0, 1.0]]], device=device, dtype=dtype).expand(1, 4, 3).clone()
        invalid = points.clone()
        invalid[0, 1:, 2] = invalid.new_tensor([float("nan"), float("inf"), -float("inf")])
        inputs = [points[..., :2], points[..., :2]]
        inputs[invalid_input] = invalid
        H = torch.eye(3, device=device, dtype=dtype)[None].expand(2, -1, -1)
        distances = sampson_homography_distance(*inputs, H, squared=squared)
        assert distances.shape == (2, 4)
        assert torch.isnan(distances[:, 1:]).all()
        self.assert_close(distances[:, 0], torch.zeros_like(distances[:, 0]))

    @pytest.mark.applies_to(
        dtypes=("bfloat16", "float32", "float64"),
        reason="scales that overflow the float32 working precision are not representable in float16",
    )
    def test_extreme_homography_scales(self, device, dtype):
        # The quadratic has terms of fourth order in H, which underflow or overflow the working precision for tiny or
        # huge finite scales; the distance does not depend on the scale.
        finfo = torch.finfo(torch.float64 if dtype == torch.float64 else torch.float32)
        pts1 = torch.zeros(1, 1, 2, device=device, dtype=dtype)
        pts2 = torch.tensor([[[1.0, 0.0]]], device=device, dtype=dtype)
        for scale in (finfo.tiny**0.3, finfo.max**0.3):
            H = scale * torch.eye(3, device=device, dtype=torch.float64 if device.type != "mps" else torch.float32)
            actual = sampson_homography_distance(pts1, pts2, H.to(dtype)[None])
            self.assert_close(actual, torch.full_like(actual, 0.5))

    def test_homogeneous_points_convert_in_working_precision(self, device, dtype):
        # x / w of a small w overflows float16 when it is formed in the input dtype; an exact correspondence is 0.
        pts = torch.tensor([[[1.0, 0.0, 1e-5]]], device=device, dtype=dtype)
        distance = sampson_homography_distance(pts, pts, torch.eye(3, device=device, dtype=dtype)[None])
        assert distance.tolist() == [[0.0]]

    def test_integer_inputs_give_a_floating_distance(self, device):
        # Pixel coordinates may be integers; the distance is computed in float32 and must not be cast back.
        pts1 = torch.tensor([[[0, 0]]], device=device)
        pts2 = torch.tensor([[[1, 0]]], device=device)
        distance = sampson_homography_distance(pts1, pts2, torch.eye(3, dtype=torch.long, device=device)[None])
        assert distance.dtype == torch.float32
        assert distance.tolist() == [[0.5]]

    def test_singular_jacobian_is_inf(self, device, dtype):
        # The zero matrix makes both residual rows and the Jacobian vanish: no finite correction exists.
        pts = torch.rand(1, 3, 2, device=device, dtype=dtype)
        H = torch.zeros(1, 3, 3, device=device, dtype=dtype)
        assert torch.isinf(sampson_homography_distance(pts, pts, H)).all()

    def test_exception(self, device, dtype):
        pts = torch.rand(1, 3, 2, device=device, dtype=dtype)
        with pytest.raises(ShapeError):
            sampson_homography_distance(pts, pts, torch.eye(3, device=device, dtype=dtype))
        with pytest.raises(BaseError):
            sampson_homography_distance(pts[..., :1], pts[..., :1], torch.eye(3, device=device, dtype=dtype)[None])

    def test_gradcheck(self, device):
        pts1 = torch.rand(2, 4, 2, device=device, dtype=torch.float64)
        pts2 = pts1 + 0.1 * torch.rand(2, 4, 2, device=device, dtype=torch.float64)
        H = create_random_homography(pts1, 3)
        self.gradcheck(sampson_homography_distance, (pts1, pts2, H))
        self.gradcheck(lambda a, b, h: sampson_homography_distance(a, b, h, squared=False), (pts1, pts2, H))

    @pytest.mark.parametrize("homogeneous", [False, True])
    def test_dynamo(self, device, dtype, torch_optimizer, homogeneous):
        pts1 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        pts2 = torch.rand(2, 5, 2, device=device, dtype=dtype)
        H = create_random_homography(pts1, 3)
        if homogeneous:
            pts1 = torch.cat([pts1, torch.ones_like(pts1[..., :1])], -1)
            pts2 = torch.cat([pts2, torch.ones_like(pts2[..., :1])], -1)
            pts1[0, 0, 2] = float("nan")
        op = sampson_homography_distance
        actual, expected = torch_optimizer(op)(pts1, pts2, H), op(pts1, pts2, H)
        assert torch.equal(actual.isnan(), expected.isnan())
        self.assert_close(actual.nan_to_num(), expected.nan_to_num())


class TestFindHomographyDLT(BaseTester):
    @pytest.mark.applies_to(
        dtypes=("float64",),
        when=lambda p: p["device_name"] != "mps",
        reason="This numerical regression requires float64 linear algebra",
    )
    @pytest.mark.parametrize("solver", ["lu", "svd"])
    def test_zero_weight_outlier_does_not_change_estimate(self, solver, device, dtype):

        points1 = torch.tensor(
            [
                [
                    [0.0, 0.0],
                    [100.0, 0.0],
                    [0.0, 100.0],
                    [100.0, 100.0],
                    [50.0, 15.0],
                    [15.0, 60.0],
                    [85.0, 65.0],
                    [40.0, 90.0],
                    [10.0, 20.0],
                    [70.0, 30.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        points2 = points1 * torch.tensor([1.1, 0.9], device=device, dtype=dtype) + 7.0
        points2 = points2 + torch.arange(20, device=device, dtype=dtype).reshape(1, 10, 2) * 0.03
        outlier1 = torch.tensor([[[5000.0, -3000.0]]], device=device, dtype=dtype)
        outlier2 = torch.tensor([[[-4000.0, 6000.0]]], device=device, dtype=dtype)
        weights = torch.tensor([[1.0] * 10 + [0.0]], device=device, dtype=dtype)

        reference = find_homography_dlt(points1, points2, solver=solver)
        with_outlier = find_homography_dlt(
            torch.cat([points1, outlier1], dim=1), torch.cat([points2, outlier2], dim=1), weights, solver
        )
        self.assert_close(
            kornia.geometry.transform_points(with_outlier, points1),
            kornia.geometry.transform_points(reference, points1),
            rtol=0.0,
            atol=1e-5,
        )

    def test_smoke(self, device, dtype):
        points1 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        H = find_homography_dlt(points1, points2, weights)
        assert H.shape == (1, 3, 3)

    # A NaN in a minimal sample used to make torch.linalg.qr spin forever on CUDA (#4770). The
    # thread method aborts the session instead of letting a stuck kernel stall the whole run.
    @pytest.mark.timeout(120, method="thread")
    def test_nocrash(self, device, dtype):
        points1 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        points1[0, 0, 0] = float("nan")
        H = find_homography_dlt(points1, points2, weights)
        assert H.shape == (1, 3, 3)
        # Reading the values synchronizes the device, so a hang surfaces in this test (#4770).
        assert H.isnan().all().item()

    @pytest.mark.timeout(120, method="thread")
    def test_nocrash_lu(self, device, dtype):
        points1 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        points1[0, 0, 0] = float("nan")
        H = find_homography_dlt(points1, points2, weights, "lu")
        assert H.shape == (1, 3, 3)
        assert H.isnan().all().item()

    def test_degenerate_points_lu_give_nan(self, device, dtype):
        # Coincident points make the normal equations singular: no homography, so NaN rather than the
        # identity system's solution that safe_solve_with_mask leaves for an invalid system (kornia#5194).
        points = torch.zeros(1, 6, 2, device=device, dtype=dtype)
        H = find_homography_dlt(points, points, solver="lu")
        assert H.isnan().all().item()

    @pytest.mark.parametrize(
        ("points", "linear", "shift"),
        [
            # identical point sets: the Hartley-normalized systems are bitwise equal
            ([[140, 30], [130, 40], [0, 120], [150, 110], [120, 180], [20, 40]], [[1, 0], [0, 1]], [0, 0]),
            ([[140, 30], [130, 40], [0, 120], [150, 110], [120, 180], [20, 40]], [[1, 0], [0, 1]], [3, -5]),
            ([[122, 119], [0, 180], [173, 155], [105, 57], [180, 19], [14, 118]], [[0, -1], [1, 0]], [0, 0]),
        ],
    )
    def test_exact_correspondences_lu(self, points, linear, shift, device, dtype):
        # On these exact correspondences the last LU pivot of the normal matrix is exactly zero with some BLAS
        # and LAPACK builds (float32 and float64 on Windows x86), not with others (macOS arm64), so they pin the
        # fix only where it shows; test_exact_rank8_system_lu_gives_the_homography_5644 pins it on every backend.
        # The homography is still unique (rank 8), so the LU solver has to return it, as the
        # SVD solver and cv2.findHomography(points1, points2, 0) do, rather than NaN. Six points in general
        # position determine it, so it is checked through the points it maps (MPS float32 gets the pixel-unit
        # translation of the 90-degree rotation to about 2e-4).
        points1 = torch.tensor([points], device=device, dtype=dtype)
        linear_part = torch.tensor(linear, device=device, dtype=dtype)
        points2 = points1 @ linear_part.T + torch.tensor(shift, device=device, dtype=dtype)
        weights = torch.ones(1, 6, device=device, dtype=dtype)
        for H in (
            find_homography_dlt(points1, points2, solver="lu"),
            find_homography_dlt_iterated(points1, points2, weights),
        ):
            assert H.isfinite().all().item()
            self.assert_close(kornia.geometry.transform_points(H, points1), points2, rtol=1e-4, atol=1e-3)

    @pytest.fixture
    def points_7041(self, device, dtype):
        return torch.tensor(
            [[[15, 27], [97, 32], [23, 148], [126, 230], [90, 51], [92, 269], [270, 27], [259, 183]]],
            device=device,
            dtype=dtype,
        )

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        reason="Pins pixel reprojection accuracy above the spacing of half-precision coordinates.",
    )
    @pytest.mark.parametrize("noise", [0.0, 0.02])
    def test_lu_similarity_with_zero_sum_7041(self, points_7041, noise, device, dtype):
        points1 = points_7041.expand(2, -1, -1)
        # Hartley normalization leaves the ±120° rotation, whose matrix entries sum to zero.
        # Generate the targets in Python for s in (sqrt(3)/2, -sqrt(3)/2):
        # [(1.7 * (-0.5*x - s*y) + 120, 1.7 * (s*x - 0.5*y) - 80) for x, y in points_7041]
        clean = torch.tensor(
            [
                [
                    [67.499433966294, -80.866352203497],
                    [-9.561781965873, 35.607589084054],
                    [-117.441991592165, -171.938406712028],
                    [-325.715932879715, -89.997358509373],
                    [-31.584402508111, 9.151886779019],
                    [-354.233417150624, -173.203626848114],
                    [-149.250566033706, 294.555660337057],
                    [-369.570503117339, 145.760985286288],
                ],
                [
                    [147.000566033706, -125.033647796503],
                    [84.661781965873, -250.007589084054],
                    [318.341991592165, -239.661593287972],
                    [351.515932879716, -461.002641490627],
                    [118.584402508111, -255.851886779019],
                    [437.833417150624, -444.096373151886],
                    [-69.749433966294, -500.455660337057],
                    [169.270503117339, -616.860985286288],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        perturbation = torch.tensor(
            [[-1, 1], [1, 0], [0, -1], [0, 1], [-1, 0], [1, -1], [0, 1], [-1, -1]], device=device, dtype=dtype
        )
        points2 = clean + noise * perturbation
        weights = torch.tensor([1, 0.1, 0.8, 0.5, 2, 1.4, 0.6, 1], device=device, dtype=dtype).expand(2, -1)
        atol = 3 * noise or (5e-4 if dtype == torch.float32 else 1e-8)
        for homography in (
            find_homography_dlt(points1, points2),
            find_homography_dlt(points1, points2, weights),
            find_homography_dlt_iterated(points1, points2, weights),
        ):
            self.assert_close(kornia.geometry.transform_points(homography, points1), clean, rtol=0.0, atol=atol)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        reason="Pins pixel reprojection accuracy above the spacing of half-precision coordinates.",
    )
    def test_lu_projective_with_zero_sum_7041(self, points_7041, device, dtype):
        # In NumPy, form H = [[1.4*c, -0.75*s, 120], [1.4*s, 0.75*c, -80], [0.0004, -0.0003, 1]]
        # with c = cos(theta), s = sin(theta). For p = points_7041, project q = [p, 1] @ H.T and
        # divide by its third coordinate. Bisect 90° to 150° on (T(q) @ H @ inv(T(p))).sum(),
        # where T(p) centers the points and scales their mean distance to sqrt(2). At
        # theta = 136.3187033330679° the sum is within 1e-15 of zero. The literal is q at that root.
        points2 = torch.tensor(
            [
                [
                    [91.018504469112, -80.309727468500],
                    [5.066971596683, -3.465648892681],
                    [20.783011787697, -143.071692920971],
                    [-129.109109611492, -84.492265608145],
                    [2.410604667062, -20.222078325802],
                    [-117.649949929990, -143.236964117692],
                    [-152.152382244814, 151.304371310715],
                    [-226.013983263964, 67.865152591453],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        homography = find_homography_dlt(points_7041, points2, solver="lu")
        atol = 5e-4 if dtype == torch.float32 else 1e-8
        self.assert_close(kornia.geometry.transform_points(homography, points_7041), points2, rtol=0.0, atol=atol)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        reason="Pins pixel reprojection accuracy above the spacing of half-precision coordinates.",
    )
    def test_lu_noisy_projective_matches_svd_7041(self, points_7041, device, dtype):
        # Project through the preceding matrix at 125°, then add half a pixel times the
        # perturbation in the similarity case. Generate the reference by applying NumPy's
        # last right singular vector of the Hartley-normalized DLT design matrix and denormalizing.
        points2 = torch.tensor(
            [
                [
                    [91.059340554941, -74.069325489568],
                    [22.311767276129, 16.979219920346],
                    [10.991875863825, -122.069536286132],
                    [-124.803964756649, -34.596305948622],
                    [15.564272877157, 1.248024777100],
                    [-124.110992508439, -94.854421848553],
                    [-103.100028945856, 198.722156473434],
                    [-191.600823781399, 131.378673948705],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        expected = torch.tensor(
            [
                [
                    [91.322158279311, -74.331435106693],
                    [21.745892942463, 17.047782704423],
                    [10.941334465395, -121.500240481474],
                    [-124.697176239910, -35.442897973599],
                    [16.004656323117, 1.286667698755],
                    [-124.422973106070, -94.701515885571],
                    [-103.281262420627, 198.602660084582],
                    [-191.303138821531, 131.777913085799],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        lu = find_homography_dlt(points_7041, points2, solver="lu")
        svd = find_homography_dlt(points_7041, points2, solver="svd")
        lu_points = kornia.geometry.transform_points(lu, points_7041)
        svd_points = kornia.geometry.transform_points(svd, points_7041)
        atol = 5e-4 if dtype == torch.float32 else 2e-6
        self.assert_close(svd_points, expected, rtol=0.0, atol=atol)
        self.assert_close(lu_points, svd_points, rtol=0.0, atol=atol)

    @pytest.mark.applies_to(dtypes=("float64",), reason="The seed cancels to float64 roundoff at this angle only.")
    def test_lu_noisy_similarity_at_cancelled_seed_7041(self, points_7041, device, dtype):
        # At this angle the fitted, not the true, homography has entries that sum to zero: two steps of inverse
        # iteration from an all-ones seed were 1300 px off, and the iterated fit was NaN.
        # a = radians(119.98196293975388)
        # c, s = 1.7 * cos(a), 1.7 * sin(a)
        # [(c*x - s*y + 120, s*x + c*y - 80) for x, y in points_7041]
        clean = torch.tensor(
            [
                [
                    [67.49916383482862, -80.84982466299448],
                    [-9.525381573561447, 35.64837019268069],
                    [-117.47092259631106, -171.86365397292252],
                    [-325.71905802312824, -89.85704392681714],
                    [-31.556329440574586, 9.199602053484682],
                    [-354.26273472041066, -173.0543306650337],
                    [-149.13264029147905, 294.6404034934531],
                    [-369.49940792683765, 145.91509387217891],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        perturbation = torch.tensor(
            [[-1, 1], [1, 0], [0, -1], [0, 1], [-1, 0], [1, -1], [0, 1], [-1, -1]], device=device, dtype=dtype
        )
        points2 = clean + 0.1 * perturbation
        weights = torch.ones(1, 8, device=device, dtype=dtype)
        for homography in (
            find_homography_dlt(points_7041, points2),
            find_homography_dlt_iterated(points_7041, points2, weights),
        ):
            self.assert_close(kornia.geometry.transform_points(homography, points_7041), clean, rtol=0.0, atol=0.15)

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="The perturbation needs subpixel precision.")
    def test_lu_noisy_points_across_horizon_7041(self, device, dtype):
        # The projective depths have both signs and mean zero. A fixed h33 seed misses the fitted direction.
        p = torch.tensor(
            [[[-2, -1], [-2, 1], [2, -1], [2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2]]], device=device, dtype=dtype
        )
        x, y = p.unbind(-1)
        q = torch.stack([1 / x + 0.001 * x, y / x + 0.001 * x * y], -1)
        # Independent NumPy reference. Both centroids are zero. Scale p, q to mean radius sqrt(2), giving
        # a, b and target scale t. With A = np.c_[a, np.ones(8)], solve the design matrix directly:
        # M = np.r_[np.c_[A, A*0, -b[:, :1]*A], np.c_[A*0, A, -b[:, 1:]*A]]
        # z = A @ np.linalg.svd(M)[2][-1].reshape(3,3).T
        # expected = z[:, :2] / z[:, 2:] / t
        expected = torch.tensor(
            [
                [
                    [-0.501250470729, 0.500800470307],
                    [-0.501250470729, -0.500800470307],
                    [0.501250470729, -0.500800470307],
                    [0.501250470729, 0.500800470307],
                    [-1.002500941459, 2.003201881227],
                    [-1.002500941459, -2.003201881227],
                    [1.002500941459, -2.003201881227],
                    [1.002500941459, 2.003201881227],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        for h in (find_homography_dlt(p, q), find_homography_dlt_iterated(p, q, torch.ones_like(x))):
            # Allow for two inverse iterations and the change of weights in the iterated fit.
            self.assert_close(kornia.geometry.transform_points(h, p), expected, atol=1e-5, rtol=0.0)

    def test_collinear_points_lu_give_nan(self, device, dtype):
        # Roundoff can leave the normal matrix of collinear points with tiny non-zero leading pivots and a
        # zero last one, which must not be taken for the unique homography of exact correspondences.
        points = torch.tensor(
            [[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]], device=device, dtype=dtype
        )
        assert find_homography_dlt(points, points, solver="lu").isnan().all().item()

    @pytest.mark.parametrize("weights", [None, [1.0, 3.0, 2.0, 0.5, 3.0, 1.0, 2.0, 3.5]])
    def test_exact_rank8_system_lu_gives_the_homography_5644(self, weights, device, dtype):
        # Whether the normal matrix of real correspondences gets an exactly zero last LU pivot depends on the
        # rounding of the BLAS and LAPACK in use. This design matrix has entries -1, 0 and 1 (the corners of the
        # normalized square, each twice, turned by 90 degrees), so its normal matrix is integer and its pivoted LU
        # is exact on every backend: pivots 8 (16 with these weights, which give every corner the same total)
        # and a last one of 0. The rank is 8, so the homography is unique, and the LU solver must return it.
        corners = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]] * 2, device=device, dtype=dtype)
        rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        A = _homography_design_rows(corners[None], (corners @ rotation[:2, :2].T)[None])
        w = None if weights is None else torch.tensor([weights], device=device, dtype=dtype)
        eye = torch.eye(3, device=device, dtype=dtype)[None]
        H = _homography_from_dlt_system(A, w, eye, eye, "lu", torch.device(device), dtype)
        assert torch.equal(H, rotation[None])

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        reason="pins the float32 and float64 pivot bound; a half-precision normal matrix is not exact here",
    )
    def test_rank8_fallback_needs_leading_pivots_above_sqrt_eps_5644(self, device, dtype):
        # Roundoff can give a degenerate normal matrix an exactly zero last pivot and tiny non-zero leading ones, so
        # the fallback takes a zero last pivot for rank 8 only when the other pivots are above ``sqrt(eps)`` of the
        # largest. ``L diag(1, ..., 1, tau, 0) L^T`` with ``L[8, :8] = 1/2`` has an exact LU with exactly those
        # pivots and the null vector ``(-1/2, ..., -1/2, 1)``: returned for ``tau`` just above the bound, NaN just
        # below it, where ``eps`` itself would still accept it.
        bound = 26 if dtype == torch.float64 else 11  # sqrt(eps) is 2 ** -26 (float64) or 2 ** -11.5 (float32)
        null = torch.tensor([-0.5] * 8 + [1.0], device=device, dtype=dtype)
        normals = []
        for tau in (2.0 ** -(bound - 2), 2.0 ** -(bound + 2)):
            L = torch.eye(9, device=device, dtype=dtype)
            L[8, :8] = 0.5
            d = torch.tensor([1.0] * 7 + [tau, 0.0], device=device, dtype=dtype)
            normals.append(L @ torch.diag(d) @ L.T)
        result = _rank8_null_vector(torch.stack(normals))
        assert torch.equal(result[0], null)
        assert result[1].isnan().all()

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="the half-precision norm accumulates in float32 and does not overflow"
    )
    @pytest.mark.parametrize("solver", ["svd", "lu"])
    def test_singular_normalization_gives_nan(self, device, dtype, solver):
        # A spread whose squared radius overflows gives points2 a zero Hartley scale and a singular
        # normalization: NaN rather than a homography built from the identity that safe_inverse_with_mask
        # substitutes for its inverse (kornia#5194).
        points1 = torch.tensor(
            [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.2], [0.3, 0.7]]], device=device, dtype=dtype
        )
        points2 = points1 * (torch.finfo(dtype).max / 4)
        assert find_homography_dlt(points1, points2, solver=solver).isnan().all().item()
        weights = torch.ones(1, 6, device=device, dtype=dtype)
        assert find_homography_dlt_iterated(points1, points2, weights, n_iter=1).isnan().all().item()
        # the segment endpoints share the normalization; four segments, the minimum (kornia#5991)
        segments1 = torch.cat([points1, points1[:, :2] * 0.5 + 0.25], 1).view(1, 4, 2, 2)
        segments2 = segments1 * (torch.finfo(dtype).max / 4)
        assert find_homography_lines_dlt(segments1, segments2).isnan().all().item()

    @pytest.mark.timeout(120, method="thread")
    @pytest.mark.parametrize("solver", ["lu", "svd"])
    def test_nonfinite_sample_leaves_batch_intact(self, device, dtype, solver):
        # With ``solver="svd"``, CPU's SVD raised for the whole batch, which then held uninitialized memory, and
        # CUDA's gave the NaN-weight sample a finite homography.
        points1 = _SPREAD_POINTS.to(device, dtype).repeat(4, 1, 1)
        points2 = transform_points(_EXACT_H.to(device, dtype)[None], points1)
        weights = torch.ones(4, 4, device=device, dtype=dtype)
        expected = find_homography_dlt(points1[:1], points2[:1], weights[:1], solver)
        points1[1, 0, 0] = float("nan")
        weights[2, 1] = float("inf")
        weights[3, 2] = float("nan")
        H = find_homography_dlt(points1, points2, weights, solver)
        assert H[1:].isnan().all().item()
        self.assert_close(H[:1], expected)

    def test_svd_failure_gives_nan(self, device, dtype, monkeypatch):
        # An SVD that fails on finite input leaves no homography: NaN and a warning, not uninitialized memory.
        def fail(*args, **kwargs):
            raise RuntimeError("linalg.svd: The algorithm failed to converge")

        monkeypatch.setattr("kornia.geometry.homography._torch_svd_in_work_dtype", fail)
        points1 = torch.rand(2, 6, 2, device=device, dtype=dtype)
        points2 = torch.rand(2, 6, 2, device=device, dtype=dtype)
        with pytest.warns(RuntimeWarning, match="SVD did not converge"):
            H = find_homography_dlt(points1, points2, solver="svd")
        assert H.shape == (2, 3, 3)
        assert H.isnan().all().item()

    def test_dynamo_nonfinite_sample(self, device, dtype, torch_optimizer):
        # A compiled program has no Python ``except``: CPU's SVD raised out of it for a non-finite sample.
        points1 = _SPREAD_SEGMENTS.to(device, dtype).reshape(1, 10, 2).repeat(3, 1, 1)
        points2 = transform_points(_EXACT_H.to(device, dtype)[None], points1)
        weights = torch.ones(3, 10, device=device, dtype=dtype)
        points1[1, 0, 0] = float("nan")
        weights[2, 1] = float("inf")

        def op(p1: torch.Tensor, p2: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return find_homography_dlt(p1, p2, w, solver="svd")

        actual, expected = torch_optimizer(op)(points1, points2, weights), op(points1, points2, weights)
        assert expected[1:].isnan().all().item()
        assert torch.equal(actual.isnan(), expected.isnan())
        self.assert_close(actual[:1], expected[:1])

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_shape(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1 = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2 = torch.rand(B, N, 2, device=device, dtype=dtype)
        weights = torch.ones(B, N, device=device, dtype=dtype)
        H = find_homography_dlt(points1, points2, weights)
        assert H.shape == (B, 3, 3)

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_shape_noweights(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1 = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2 = torch.rand(B, N, 2, device=device, dtype=dtype)
        H = find_homography_dlt(points1, points2, None)
        assert H.shape == (B, 3, 3)

    @pytest.mark.parametrize("solver", [find_homography_dlt, find_homography_dlt_iterated])
    def test_shape_errors_name_the_argument(self, solver, device, dtype):
        points = torch.rand(2, 5, 2, device=device, dtype=dtype)
        other = torch.rand(2, 6, 2, device=device, dtype=dtype)
        message = "points1 and points2 must have the same shape, got [2, 5, 2] and [2, 6, 2]."
        with pytest.raises(ShapeError, match=re.escape(message)):
            solver(points, other, None)
        # One input per claim of "(B, N, 2) with N >= 4": no batch axis, 0-d, 1-D and 4-D inputs and too few points get
        # this message; a last size of 3 is rejected by the KORNIA_CHECK_SHAPE that follows.
        for shape in [(5, 2), (), (8,), (1, 5, 2, 2), (2, 3, 2)]:
            bad = torch.rand(shape, device=device, dtype=dtype)
            message = f"points1 and points2 must have shape (B, N, 2) with N >= 4, got {list(shape)}."
            with pytest.raises(ShapeError, match=re.escape(message)):
                solver(bad, bad, None)
        bad = torch.rand(2, 5, 3, device=device, dtype=dtype)
        with pytest.raises(ShapeError):
            solver(bad, bad, None)
        for shape in [(2, 4), (5,)]:
            weights = torch.ones(shape, device=device, dtype=dtype)
            message = f"weights must have shape (B, N) = [2, 5], got {list(shape)}."
            with pytest.raises(ShapeError, match=re.escape(message)):
                solver(points, points, weights)

    def test_dlt_system_weights_shape_error(self, device, dtype):
        A = torch.rand(1, 10, 9, device=device, dtype=dtype)
        eye = torch.eye(3, device=device, dtype=dtype)[None]
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        with pytest.raises(ShapeError, match=re.escape("weights must have shape (B, N) = [1, 5], got [1, 4].")):
            _homography_from_dlt_system(A, weights, eye, eye, "lu", torch.device(device), dtype)

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_points_noweights(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1 = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2 = torch.rand(B, N, 2, device=device, dtype=dtype)
        weights = torch.ones(B, N, device=device, dtype=dtype)
        H_noweights = find_homography_dlt(points1, points2, None)
        H_withweights = find_homography_dlt(points1, points2, weights)
        assert H_noweights.shape == (B, 3, 3)
        assert H_withweights.shape == (B, 3, 3)
        self.assert_close(H_noweights, H_withweights, rtol=1e-3, atol=1e-4)

    def test_scaled_fixed_points(self, device, dtype):
        points1 = torch.tensor([[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]], device=device, dtype=dtype)
        points2 = points1 * 100
        for weights in (None, torch.ones(1, 4, device=device, dtype=dtype)):
            H = find_homography_dlt(points1, points2, weights, "lu")
            assert torch.isfinite(H).all()
            self.assert_close(kornia.geometry.transform_points(H, points1), points2, rtol=1e-4, atol=1e-4)

    def test_projective_fixed_points(self, device):
        # Guards the adaptive gauge itself rather than the Windows/torch-2.14 NaN: for this
        # configuration the normalized-frame null vector has last component ~-1.3e-16, so a
        # fixed h33=1 gauge is singular here. It passes against the pre-gauge implementation,
        # which reached a finite (if badly scaled) answer on every platform but Windows.
        dtype = torch.float32 if device.type == "mps" else torch.float64
        points1 = torch.tensor([[[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]], device=device, dtype=dtype)
        points2 = torch.tensor([[[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]]], device=device, dtype=dtype)

        H = find_homography_dlt(points1, points2, None, "lu")

        assert torch.isfinite(H).all()
        self.assert_close(kornia.geometry.transform_points(H, points1), points2, rtol=1e-4, atol=1e-4)

    def test_zero_weight_minimal_lu(self, device, dtype):
        # A zero weight zeroes two rows of the design matrix, leaving the retained 8x8 system
        # singular. The result must stay finite -- a NaN homography propagates silently through
        # RANSAC verification -- and a healthy batch entry must be unaffected by a degenerate one.
        points1 = torch.tensor([[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]], device=device, dtype=dtype)
        points2 = points1 * 2.0 + 0.1

        for weights in ([1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]):
            H = find_homography_dlt(points1, points2, torch.tensor([weights], device=device, dtype=dtype), "lu")
            assert torch.isfinite(H).all()

        healthy = find_homography_dlt(points1, points2, torch.ones(1, 4, device=device, dtype=dtype), "lu")
        mixed = find_homography_dlt(
            points1.repeat(2, 1, 1),
            points2.repeat(2, 1, 1),
            torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]], device=device, dtype=dtype),
            "lu",
        )
        assert torch.isfinite(mixed).all()
        self.assert_close(mixed[0], healthy[0])

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_clean_points_svd(self, batch_size, device, dtype):
        # generate input data
        points_src = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)
        H = kornia.core.ops.eye_like(3, points_src)
        H = H * 0.3 * torch.rand_like(H)
        H = H / H[:, 2:3, 2:3]

        points_dst = kornia.geometry.transform_points(H, points_src)
        weights = torch.ones(batch_size, 10, device=device, dtype=dtype)

        # compute transform from source to target
        dst_homo_src = find_homography_dlt(points_src, points_dst, weights, "svd")
        rtol = 1e-3
        atol = 1e-4
        if dtype not in (torch.float32, torch.float64):
            rtol = atol = _half_reprojection_tolerance(dtype)
        elif device.type == "cuda" and dtype == torch.float32:
            atol = 2e-3
        self.assert_close(kornia.geometry.transform_points(dst_homo_src, points_src), points_dst, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_clean_points_lu(self, batch_size, device, dtype):
        # generate input data
        points_src = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)
        H = kornia.core.ops.eye_like(3, points_src)
        H = H * 0.3 * torch.rand_like(H)
        H = H / H[:, 2:3, 2:3]

        points_dst = kornia.geometry.transform_points(H, points_src)
        weights = torch.ones(batch_size, 10, device=device, dtype=dtype)

        # compute transform from source to target
        dst_homo_src = find_homography_dlt(points_src, points_dst, weights, "lu")
        rtol = 1e-3
        atol = 1e-4
        if dtype not in (torch.float32, torch.float64):
            rtol = atol = _half_reprojection_tolerance(dtype)
        elif device.type == "cuda" and dtype == torch.float32:
            atol = 2e-3
        self.assert_close(kornia.geometry.transform_points(dst_homo_src, points_src), points_dst, rtol=rtol, atol=atol)

    def test_gradcheck(self, device):
        points_src = torch.rand(1, 10, 2, device=device, dtype=torch.float64, requires_grad=True)
        points_dst = torch.rand_like(points_src)
        weights = torch.ones_like(points_src)[..., 0]

        self.gradcheck(find_homography_dlt, (points_src, points_dst, weights), rtol=1e-6, atol=1e-6)

    def test_gradcheck_lu(self, device):
        points_src = torch.rand(1, 10, 2, device=device, dtype=torch.float64, requires_grad=True)

        points_dst = torch.rand_like(points_src)
        weights = torch.ones_like(points_src)[..., 0]
        self.gradcheck(find_homography_dlt, (points_src, points_dst, weights, "lu"), rtol=1e-6, atol=1e-6)

    def test_gradcheck_lu_minimal(self, device):
        points_src = torch.tensor(
            [[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]],
            device=device,
            dtype=torch.float64,
            requires_grad=True,
        )
        points_dst = torch.tensor(
            [[[0.1, 0.2], [0.2, 1.4], [1.3, 0.1], [1.1, 1.2]]], device=device, dtype=torch.float64
        )

        self.gradcheck(find_homography_dlt, (points_src, points_dst, None, "lu"), rtol=1e-6, atol=1e-6)


class TestFindHomographyFromLinesDLT(BaseTester):
    @pytest.mark.applies_to(
        dtypes=("float64",),
        when=lambda p: p["device_name"] != "mps",
        reason="This numerical regression requires float64 linear algebra",
    )
    def test_zero_weight_segment_does_not_change_estimate(self, device, dtype):

        starts = torch.tensor(
            [
                [0.0, 0.0],
                [20.0, 5.0],
                [10.0, 35.0],
                [55.0, 15.0],
                [70.0, 50.0],
                [25.0, 65.0],
                [90.0, 80.0],
                [45.0, 95.0],
            ],
            device=device,
            dtype=dtype,
        )
        directions = torch.tensor(
            [
                [12.0, 4.0],
                [7.0, 16.0],
                [18.0, -6.0],
                [-9.0, 14.0],
                [11.0, -8.0],
                [5.0, 20.0],
                [-15.0, 6.0],
                [8.0, -12.0],
            ],
            device=device,
            dtype=dtype,
        )
        segments1 = torch.stack([starts, starts + directions], dim=1)[None]
        segments2 = segments1 * torch.tensor([1.1, 0.9], device=device, dtype=dtype) + 7.0
        segments2 = segments2 + torch.arange(32, device=device, dtype=dtype).reshape(1, 8, 2, 2) * 0.03
        weights = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], device=device, dtype=dtype)
        outlier1, outlier2 = segments1.clone(), segments2.clone()
        outlier1[:, 0] += torch.tensor([5000.0, -3000.0], device=device, dtype=dtype)
        outlier2[:, 0] += torch.tensor([-4000.0, 6000.0], device=device, dtype=dtype)

        reference = find_homography_lines_dlt(segments1, segments2, weights)
        with_outlier = find_homography_lines_dlt(outlier1, outlier2, weights)
        self.assert_close(
            kornia.geometry.transform_points(with_outlier, starts[None]),
            kornia.geometry.transform_points(reference, starts[None]),
            rtol=0.0,
            atol=1e-5,
        )

    def test_smoke(self, device, dtype):
        points1st = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points1end = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2st = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2end = torch.rand(1, 4, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        ls1 = torch.stack([points1st, points1end], dim=2)
        ls2 = torch.stack([points2st, points2end], dim=2)
        H = find_homography_lines_dlt(ls1, ls2, weights)
        assert H.shape == (1, 3, 3)

    def test_smoke2(self, device, dtype):
        points1st = torch.rand(4, 2, device=device, dtype=dtype)
        points1end = torch.rand(4, 2, device=device, dtype=dtype)
        points2st = torch.rand(4, 2, device=device, dtype=dtype)
        points2end = torch.rand(4, 2, device=device, dtype=dtype)
        ls1 = torch.stack([points1st, points1end], dim=1)
        ls2 = torch.stack([points2st, points2end], dim=1)
        H = find_homography_lines_dlt(ls1, ls2, None)
        assert H.shape == (1, 3, 3)

    def test_nocrash(self, device, dtype):
        points1st = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points1end = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2st = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2end = torch.rand(1, 4, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        points1st[0, 0, 0] = float("nan")
        ls1 = torch.stack([points1st, points1end], dim=2)
        ls2 = torch.stack([points2st, points2end], dim=2)
        H = find_homography_lines_dlt(ls1, ls2, weights)
        assert H.shape == (1, 3, 3)
        # CPU's SVD raised on the NaN, and the result used to be uninitialized memory.
        assert H.isnan().all().item()

    @staticmethod
    def _segments_with_nonfinite_samples(device, dtype):
        # Sample 0 is exact and finite; 1 has a NaN endpoint, 2 an infinite weight and 3 a NaN weight.
        ls1 = _SPREAD_SEGMENTS.to(device, dtype).repeat(4, 1, 1, 1)
        ls2 = transform_points(_EXACT_H.to(device, dtype)[None], ls1.flatten(1, 2)).view_as(ls1)
        weights = torch.ones(4, 5, device=device, dtype=dtype)
        ls1[1, 0, 1, 0] = float("nan")
        weights[2, 1] = float("inf")
        weights[3, 2] = float("nan")
        return ls1, ls2, weights

    @pytest.mark.parametrize("solve", [find_homography_lines_dlt, find_homography_lines_dlt_iterated])
    def test_nonfinite_sample_leaves_batch_intact(self, solve, device, dtype):
        # CPU's SVD raised for the whole batch, which then held uninitialized memory, and CUDA's gave the
        # samples with a non-finite weight finite homographies.
        ls1, ls2, weights = self._segments_with_nonfinite_samples(device, dtype)
        expected = solve(ls1[:1], ls2[:1], weights[:1])
        H = solve(ls1, ls2, weights)
        assert H[1:].isnan().all().item()
        self.assert_close(H[:1], expected)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="float64 is not supported on MPS")
    def test_nonfinite_sample_keeps_the_gradient_of_the_others(self, device):
        # The uninitialized result had no autograd graph, so the finite sample had no gradient either.
        ls1, ls2, weights = self._segments_with_nonfinite_samples(device, torch.float64)
        ls1.requires_grad_(True)
        weights.requires_grad_(True)
        find_homography_lines_dlt(ls1, ls2, weights)[0].sum().backward()
        ls1_0, weights_0 = ls1[:1].detach().requires_grad_(True), weights[:1].detach().requires_grad_(True)
        find_homography_lines_dlt(ls1_0, ls2[:1], weights_0).sum().backward()
        self.assert_close(ls1.grad[:1], ls1_0.grad)
        self.assert_close(weights.grad[:1], weights_0.grad)

    def test_svd_failure_gives_nan(self, device, dtype, monkeypatch):
        # An SVD that fails on finite input leaves no homography: NaN and a warning, not uninitialized memory.
        def fail(*args, **kwargs):
            raise RuntimeError("linalg.svd: The algorithm failed to converge")

        monkeypatch.setattr("kornia.geometry.homography._torch_svd_in_work_dtype", fail)
        ls1 = torch.rand(2, 5, 2, 2, device=device, dtype=dtype)
        ls2 = torch.rand(2, 5, 2, 2, device=device, dtype=dtype)
        with pytest.warns(RuntimeWarning, match="SVD did not converge"):
            H = find_homography_lines_dlt(ls1, ls2)
        assert H.shape == (2, 3, 3)
        assert H.isnan().all().item()

    @pytest.mark.parametrize("solve", [find_homography_lines_dlt, find_homography_lines_dlt_iterated])
    def test_dynamo_nonfinite_sample(self, solve, device, dtype, torch_optimizer):
        # A compiled program has no Python ``except``: CPU's SVD raised out of it for a non-finite sample.
        ls1, ls2, weights = self._segments_with_nonfinite_samples(device, dtype)
        actual, expected = torch_optimizer(solve)(ls1, ls2, weights), solve(ls1, ls2, weights)
        assert expected[1:].isnan().all().item()
        assert torch.equal(actual.isnan(), expected.isnan())
        self.assert_close(actual[:1], expected[:1])

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_shape(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1st = torch.rand(B, N, 2, device=device, dtype=dtype)
        points1end = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2st = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2end = torch.rand(B, N, 2, device=device, dtype=dtype)
        weights = torch.ones(B, N, device=device, dtype=dtype)
        ls1 = torch.stack([points1st, points1end], dim=2)
        ls2 = torch.stack([points2st, points2end], dim=2)
        H = find_homography_lines_dlt(ls1, ls2, weights)
        assert H.shape == (B, 3, 3)

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_shape_noweights(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1st = torch.rand(B, N, 2, device=device, dtype=dtype)
        points1end = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2st = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2end = torch.rand(B, N, 2, device=device, dtype=dtype)
        ls1 = torch.stack([points1st, points1end], dim=2)
        ls2 = torch.stack([points2st, points2end], dim=2)
        H = find_homography_lines_dlt(ls1, ls2, None)
        assert H.shape == (B, 3, 3)

    @pytest.mark.parametrize("solver", [find_homography_lines_dlt, find_homography_lines_dlt_iterated])
    def test_weights_shape_error(self, solver, device, dtype):
        ls = torch.rand(2, 5, 2, 2, device=device, dtype=dtype)
        for shape in [(2, 4), (5,)]:
            weights = torch.ones(shape, device=device, dtype=dtype)
            message = f"weights must have shape (B, N) = [2, 5], got {list(shape)}."
            with pytest.raises(ShapeError, match=re.escape(message)):
                solver(ls, ls, weights)

    @pytest.mark.parametrize("num_segments", [0, 1, 2, 3])
    @pytest.mark.parametrize("batched", [True, False])
    @pytest.mark.parametrize("solver", [find_homography_lines_dlt, find_homography_lines_dlt_iterated])
    def test_fewer_than_four_segments_raise_5991(self, num_segments, batched, solver, device, dtype):
        # A homography has eight degrees of freedom and a segment gives two constraints: fewer than four
        # segments used to return an arbitrary null-space homography (NaN for none) instead of raising like
        # find_homography_dlt does for fewer than four points.
        shape = (2, num_segments, 2, 2) if batched else (num_segments, 2, 2)
        ls1 = torch.rand(shape, device=device, dtype=dtype)
        ls2 = torch.rand(shape, device=device, dtype=dtype)
        weights = torch.ones(2 if batched else 1, num_segments, device=device, dtype=dtype)

        with pytest.raises(ShapeError, match=f"needs at least 4 line segments, got {num_segments}"):
            solver(ls1, ls2, weights)
        with pytest.raises(ShapeError):
            find_homography_dlt(ls1.reshape(1, -1, 2)[:, :num_segments], ls2.reshape(1, -1, 2)[:, :num_segments])

    def test_four_segments_recover_the_homography_5991(self, device, dtype):
        # The minimum is exactly four: four exact correspondences determine H.
        H = torch.tensor([[[1.2, 0.1, 5.0], [-0.05, 0.9, -3.0], [1e-3, 2e-3, 1.0]]], device=device, dtype=dtype)
        starts = torch.tensor([[[10.0, 10.0], [20.0, 80.0], [15.0, 30.0], [70.0, 15.0]]], device=device, dtype=dtype)
        ends = torch.tensor([[[90.0, 20.0], [80.0, 90.0], [25.0, 85.0], [85.0, 70.0]]], device=device, dtype=dtype)
        ls1 = torch.stack([starts, ends], dim=2)
        ls2 = kornia.geometry.transform_points(H, ls1.reshape(1, -1, 2)).reshape(1, 4, 2, 2)

        H_est = find_homography_lines_dlt(ls1, ls2)

        probe = torch.tensor([[[0.0, 0.0], [50.0, 50.0], [100.0, 0.0], [30.0, 70.0]]], device=device, dtype=dtype)
        rtol, atol = (1e-4, 1e-3) if dtype in (torch.float32, torch.float64) else (5e-2, 2.0)
        expected = kornia.geometry.transform_points(H, probe)
        self.assert_close(kornia.geometry.transform_points(H_est, probe), expected, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("num_points", [4, 6])
    @pytest.mark.parametrize("use_weights", [False, True])
    @pytest.mark.parametrize("solver", [find_homography_lines_dlt, find_homography_lines_dlt_iterated])
    def test_empty_batch(self, num_points, use_weights, solver, device, dtype):
        # An empty batch gives an empty batch of homographies, as find_homography_dlt does.
        ls1 = torch.rand(0, num_points, 2, 2, device=device, dtype=dtype, requires_grad=True)
        ls2 = torch.rand(0, num_points, 2, 2, device=device, dtype=dtype)
        weights = torch.ones(0, num_points, device=device, dtype=dtype) if use_weights else None

        H = solver(ls1, ls2, weights)

        assert H.shape == (0, 3, 3)
        assert H.dtype == dtype
        assert H.device == ls1.device
        H.sum().backward()
        assert ls1.grad is not None
        assert ls1.grad.shape == ls1.shape

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_points_noweights(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1st = torch.rand(B, N, 2, device=device, dtype=dtype)
        points1end = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2st = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2end = torch.rand(B, N, 2, device=device, dtype=dtype)
        weights = torch.ones(B, N, device=device, dtype=dtype)
        ls1 = torch.stack([points1st, points1end], dim=2)
        ls2 = torch.stack([points2st, points2end], dim=2)
        H_noweights = find_homography_lines_dlt(ls1, ls2, None)
        H_withweights = find_homography_lines_dlt(ls1, ls2, weights)
        assert H_noweights.shape == (B, 3, 3)
        assert H_withweights.shape == (B, 3, 3)
        # On CUDA with float32, A^T A and A^T diag(1) A use different cuBLAS call sequences,
        # so TF32 rounding accumulates differently.  Use the same relaxed tolerance as
        # test_clean_points does for this device+dtype combination.
        rtol, atol = 1e-3, 1e-4
        if device.type == "cuda" and dtype == torch.float32:
            rtol, atol = 5e-3, 5e-3
        self.assert_close(H_noweights, H_withweights, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_clean_points(self, batch_size, device, dtype):
        # generate input data
        points_src_st = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)
        points_src_end = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)

        H = kornia.core.ops.eye_like(3, points_src_st)
        H = H * 0.3 * torch.rand_like(H)
        H = H / H[:, 2:3, 2:3]
        points_dst_st = kornia.geometry.transform_points(H, points_src_st)
        points_dst_end = kornia.geometry.transform_points(H, points_src_end)

        ls1 = torch.stack([points_src_st, points_src_end], axis=2)
        ls2 = torch.stack([points_dst_st, points_dst_end], axis=2)
        # compute transform from source to target
        dst_homo_src = find_homography_lines_dlt(ls1, ls2, None)
        rtol = 1e-3
        atol = 1e-4
        if dtype not in (torch.float32, torch.float64):
            rtol = atol = _half_reprojection_tolerance(dtype, lines=True)
        elif device.type == "cuda" and dtype == torch.float32:
            atol = 5e-3
        self.assert_close(
            kornia.geometry.transform_points(dst_homo_src, points_src_st), points_dst_st, rtol=rtol, atol=atol
        )

    @pytest.mark.parametrize("use_weights", [False, True])
    def test_iterated_accepts_unbatched_segments_5995(self, use_weights, device, dtype):
        # (N, 2, 2) is treated as B = 1, as in find_homography_lines_dlt. The re-weighting used to reject it with
        # a ShapeError from line_segment_transfer_error_one_way after the first solve.
        ls1 = torch.rand(6, 2, 2, device=device, dtype=dtype) * 100
        ls2 = ls1 + torch.rand(6, 2, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 6, device=device, dtype=dtype) if use_weights else None

        H = find_homography_lines_dlt_iterated(ls1, ls2, weights)

        assert H.shape == (1, 3, 3)
        self.assert_close(H, find_homography_lines_dlt_iterated(ls1[None], ls2[None], weights), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_clean_points_iter(self, batch_size, device, dtype):
        # generate input data
        points_src_st = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)
        points_src_end = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)

        H = kornia.core.ops.eye_like(3, points_src_st)
        H = H * 0.3 * torch.rand_like(H)
        H = H / H[:, 2:3, 2:3]
        points_dst_st = kornia.geometry.transform_points(H, points_src_st)
        points_dst_end = kornia.geometry.transform_points(H, points_src_end)

        ls1 = torch.stack([points_src_st, points_src_end], axis=2)
        ls2 = torch.stack([points_dst_st, points_dst_end], axis=2)
        # compute transform from source to target
        dst_homo_src = find_homography_lines_dlt_iterated(ls1, ls2, None, 5)
        rtol = 1e-3
        atol = 1e-4
        if dtype not in (torch.float32, torch.float64):
            rtol = atol = _half_reprojection_tolerance(dtype, lines=True)
        elif device.type == "cuda" and dtype == torch.float32:
            atol = 5e-3
        self.assert_close(
            kornia.geometry.transform_points(dst_homo_src, points_src_st), points_dst_st, rtol=rtol, atol=atol
        )

    def test_gradcheck(self, device):
        points_src_st = torch.rand(1, 10, 2, device=device, dtype=torch.float64, requires_grad=True)
        points_src_end = torch.rand(1, 10, 2, device=device, dtype=torch.float64, requires_grad=True)

        points_dst_st = torch.rand_like(points_src_st)
        points_dst_end = torch.rand_like(points_src_end)
        weights = torch.ones_like(points_src_st)[..., 0]
        ls1 = torch.stack([points_src_st, points_src_end], axis=2)
        ls2 = torch.stack([points_dst_st, points_dst_end], axis=2)

        self.gradcheck(find_homography_lines_dlt, (ls1, ls2, weights), rtol=1e-6, atol=1e-6)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="the weighted SVD backward is only defined in float32 and float64"
    )
    def test_weighted_lines_save_linear_storage(self, device, dtype):
        # The weighted branch used to build a (B, 2N, 2N) diagonal weight matrix, which the backward
        # pass saved whole. Scaling the design rows keeps every saved tensor proportional to the
        # number of segments instead of its square.

        ls1 = torch.rand(2, 64, 2, 2, device=device, dtype=dtype, requires_grad=True)
        ls2 = torch.rand(2, 64, 2, 2, device=device, dtype=dtype, requires_grad=True)
        weights = torch.rand(2, 64, device=device, dtype=dtype, requires_grad=True)
        saved_sizes = []

        def pack(tensor):
            saved_sizes.append(tensor.numel())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            find_homography_lines_dlt(ls1, ls2, weights).square().sum().backward()

        inputs = ls1.numel() + ls2.numel() + weights.numel()
        # The diagonal weight matrix alone holds 2 * (2N) * (2N) = 32768 entries against 1152 input entries.
        assert max(saved_sizes) <= 8 * inputs
        assert torch.isfinite(ls1.grad).all()
        assert torch.isfinite(weights.grad).all()

    def test_gradcheck_weighted_lines(self, device):
        # Gradcheck with a weight per segment exercises the weighted normal equations end to end.
        ls1 = torch.rand(1, 6, 2, 2, device=device, dtype=torch.float64, requires_grad=True)
        ls2 = torch.rand(1, 6, 2, 2, device=device, dtype=torch.float64, requires_grad=True)
        weights = torch.rand(1, 6, device=device, dtype=torch.float64, requires_grad=True)

        self.gradcheck(find_homography_lines_dlt, (ls1, ls2, weights), rtol=1e-6, atol=1e-6)

    @pytest.mark.applies_to(
        dtypes=("float64",), when=lambda p: p["device_name"] != "mps", reason="The pinned values are float64 results"
    )
    def test_weighted_lines_pin_explicit_normal_equations(self, device, dtype):
        # Value pin from the explicit weighted normal equations A^T diag(w) A, solved by the same SVD.
        # The perturbed correspondences are inconsistent, so the weights move the estimate and a
        # weight applied on the wrong design-matrix axis cannot land on these numbers.
        #
        #   import torch
        #   from kornia.geometry.homography import find_homography_lines_dlt, transform_points
        #   h_true = torch.tensor([[1.0, 0.12, 3.0], [0.05, 0.98, -2.0], [7e-4, 9e-4, 1.0]], dtype=torch.float64)
        #   seg1 = torch.tensor(SEG1, dtype=torch.float64)
        #   noise = (torch.arange(20, dtype=torch.float64).reshape(1, 10, 2) % 7) * 0.3 - 0.9
        #   seg2 = (transform_points(h_true[None], seg1.reshape(1, -1, 2)) + noise).reshape(1, 5, 2, 2)
        #   weights = torch.tensor([[0.5, 2.0, 1.0, 3.0, 0.25]], dtype=torch.float64)
        #   find_homography_lines_dlt(seg1[None], seg2, weights)
        seg1 = torch.tensor(
            [
                [[0.0, 0.0], [40.0, 6.0]],
                [[30.0, -12.0], [8.0, 44.0]],
                [[-18.0, 25.0], [55.0, 30.0]],
                [[62.0, 5.0], [22.0, -28.0]],
                [[12.0, 14.0], [44.0, 60.0]],
            ],
            device=device,
            dtype=dtype,
        )
        h_true = torch.tensor([[1.0, 0.12, 3.0], [0.05, 0.98, -2.0], [7e-4, 9e-4, 1.0]], device=device, dtype=dtype)
        noise = (torch.arange(20, device=device, dtype=dtype).reshape(1, 10, 2) % 7) * 0.3 - 0.9
        seg2 = (transform_points(h_true[None], seg1.reshape(1, -1, 2)) + noise).reshape(1, 5, 2, 2)
        weights = torch.tensor([[0.5, 2.0, 1.0, 3.0, 0.25]], device=device, dtype=dtype)
        expected = torch.tensor(
            [
                [0.9947263297391988, 0.11088599621453082, 3.665932747316061],
                [0.05927747696363576, 0.9754523942043515, -2.1305310188897137],
                [0.0008137869276654468, 0.0005046981728602953, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(find_homography_lines_dlt(seg1[None], seg2, weights)[0], expected, rtol=0.0, atol=1e-9)


class TestHomographyNormalization(BaseTester):
    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
    @pytest.mark.parametrize("solver", ["lu", "svd", "lines"])
    @pytest.mark.parametrize("last_entry", [1e-6, -1e-6, 0.0, 1e-10, -1e-10])
    def test_small_last_entry(self, device, solver, last_entry):
        # Float64 resolves the small homogeneous scale without solver rounding masking #4874.
        points = torch.tensor(
            [
                [
                    [1.0, 1.0],
                    [2.0, 1.0],
                    [2.0, 3.0],
                    [1.0, 3.0],
                    [3.0, 2.0],
                    [4.0, 1.0],
                    [4.0, 4.0],
                    [1.0, 4.0],
                    [2.0, 5.0],
                    [5.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 5.0],
                ]
            ],
            device=device,
            dtype=torch.float64,
        )
        H = torch.tensor(
            [[[1.0, 0.2, 0.3], [0.1, 1.0, 0.2], [0.1, 0.2, last_entry]]], device=device, dtype=points.dtype
        )
        projected = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1) @ H.transpose(-1, -2)
        target = (projected[..., :2] / projected[..., 2:]).detach().requires_grad_()
        if solver == "lines":
            out = find_homography_lines_dlt(points.reshape(1, 6, 2, 2), target.reshape(1, 6, 2, 2))
        else:
            out = find_homography_dlt(points[:, :4], target[:, :4], solver=solver)
        if abs(last_entry) > 1e-8:
            assert out[0, 2, 2] == 1
        else:
            # Keep the finite, unscaled estimate when its last entry is too small to normalize.
            assert out[..., 2, 2].abs().max() <= 1e-8
            assert out.abs().max() < 10
        self.assert_close(out / out[..., :1, :1], H, rtol=1e-6, atol=1e-8)
        out.sum().backward()
        assert torch.isfinite(target.grad).all()


class TestFindHomographyDLTIter(BaseTester):
    def test_initial_solve_uses_weighted_normalization(self, device, dtype):
        points1 = torch.tensor(
            [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0], [2.0, 2.0], [100.0, -100.0]]],
            device=device,
            dtype=dtype,
        )
        points2 = torch.tensor(
            [[[2.0, 3.0], [3.1, 3.0], [2.0, 4.0], [4.0, 4.1], [3.0, 5.0], [4.1, 5.1], [-100.0, 100.0]]],
            device=device,
            dtype=dtype,
        )
        weights = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]], device=device, dtype=dtype)

        # A zero-weight outlier must not change Hartley normalization in the first IRLS solve.
        self.assert_close(
            find_homography_dlt_iterated(points1, points2, weights, n_iter=1),
            find_homography_dlt(points1, points2, weights),
        )

    def test_smoke(self, device, dtype):
        points1 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points2 = torch.rand(1, 4, 2, device=device, dtype=dtype)
        weights = torch.ones(1, 4, device=device, dtype=dtype)
        H = find_homography_dlt_iterated(points1, points2, weights, 5)
        assert H.shape == (1, 3, 3)

    @pytest.mark.parametrize("batch_size, num_points", [(1, 4), (2, 5), (3, 6)])
    def test_shape(self, batch_size, num_points, device, dtype):
        B, N = batch_size, num_points
        points1 = torch.rand(B, N, 2, device=device, dtype=dtype)
        points2 = torch.rand(B, N, 2, device=device, dtype=dtype)
        weights = torch.ones(B, N, device=device, dtype=dtype)
        H = find_homography_dlt_iterated(points1, points2, weights, 5)
        assert H.shape == (B, 3, 3)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_clean_points(self, batch_size, device, dtype):
        # generate input data
        points_src = torch.rand(batch_size, 10, 2, device=device, dtype=dtype)
        H = kornia.core.ops.eye_like(3, points_src)
        H = H * 0.3 * torch.rand_like(H)
        H = H / H[:, 2:3, 2:3]

        points_dst = kornia.geometry.transform_points(H, points_src)
        weights = torch.ones(batch_size, 10, device=device, dtype=dtype)

        # compute transform from source to target
        dst_homo_src = find_homography_dlt_iterated(points_src, points_dst, weights, 10)

        rtol, atol = 1e-3, 2e-3 if (device.type == "cuda" and dtype == torch.float32) else 1e-4
        if dtype in (torch.float16, torch.bfloat16):
            rtol = atol = _half_reprojection_tolerance(dtype)
        self.assert_close(kornia.geometry.transform_points(dst_homo_src, points_src), points_dst, rtol=rtol, atol=atol)

    def test_gradcheck(self, device):
        torch.manual_seed(0)
        points_src = torch.rand(1, 10, 2, device=device, dtype=torch.float64, requires_grad=True)
        points_dst = torch.rand_like(points_src)
        weights = torch.ones_like(points_src)[..., 0]
        self.gradcheck(find_homography_dlt_iterated, (points_src, points_dst, weights), rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_dirty_points_and_gradcheck(self, batch_size, device, dtype):
        # A seeded scene, drawn in float32 on the CPU: a random diagonal homography and 20 points up to 100 px.
        generator = torch.Generator().manual_seed(0)
        H = torch.diag_embed(1 + torch.rand(batch_size, 3, generator=generator))
        H = H / H[:, 2:3, 2:3]
        points_src = 100.0 * torch.rand(batch_size, 20, 2, generator=generator)
        points_dst = kornia.geometry.transform_points(H, points_src)
        # making last point an outlier
        points_dst[:, -1, :] += 20
        points_src, points_dst = points_src.to(device, dtype), points_dst.to(device, dtype)

        weights = torch.ones(batch_size, 20, device=device, dtype=dtype)

        # The default kernel, 3 px. The outlier pulls the first, unweighted fit 4 to 11 px off; a 0.5 px kernel, which
        # this test used with unseeded points, cannot recover from that and failed in 4 to 12 % of draws in every dtype
        # but float64 (by thousands of pixels in float32). With the default, 200 random scenes all pass.
        dst_homo_src = find_homography_dlt_iterated(points_src, points_dst, weights)

        atol = 1e-3
        if dtype in (torch.float16, torch.bfloat16):
            # The homography and the reprojection round to the dtype at the scale of the scene, up to about 400 px,
            # so a point near the origin carries the rounding of the large ones: 4 eps of the largest coordinate.
            atol = 4 * torch.finfo(dtype).eps * points_dst.abs().max().item()
        self.assert_close(
            kornia.geometry.transform_points(dst_homo_src, points_src[:, :-1]), points_dst[:, :-1], rtol=1e-3, atol=atol
        )


# Planar fixture for the convention pins: twelve generic image-1 points, no two sharing a coordinate, and a fixed
# homography _H_TRUE (a mild projective warp) whose entries are all distinct and non-zero, so swapping the images,
# transposing or inverting H changes every quantity derived from it. The pins compute p2 = _H_TRUE(p1) themselves.
_PLANAR_P1 = [
    [318.8, 279.9], [194.8, 137.7], [316.9, 316.9], [362.2, 154.2], [153.2, 90.1], [325.8, 259.0],
    [204.8, 129.7], [447.6, 170.0], [294.1, 216.2], [158.5, 95.9], [258.3, 329.9], [242.0, 87.6],
]  # fmt: skip
_H_TRUE = [
    [1.034685, -0.04160598, -63.61482],
    [0.1039753, 1.135451, -62.87412],
    [2.851519e-04, 1.404178e-04, 1.0],
]


def _half_reprojection_tolerance(dtype: torch.dtype, lines: bool = False) -> float:
    """Tolerance of the half-precision clean-fit checks: the fit runs in float32 and its homography rounds to dtype.

    The reprojected points and the targets each round to the dtype, and the targets carry the rounding of the
    source points through the homography. Over 300 seeds of these fixtures the float64 fit of the same rounded
    correspondences, rounded to the dtype, needs ``2.7 eps`` (points) and ``25 eps`` (segments, whose line fit
    amplifies the rounding of the endpoints, worst for a homography of scale 130), and the float32 fit the same.
    """
    return (32 if lines else 4) * torch.finfo(dtype).eps


def _planar(device, dtype):
    """Twelve exact planar matches ``p2 = H(p1)``, generated in float64 on the CPU and cast, and ``H``."""
    p1 = torch.tensor([_PLANAR_P1], dtype=torch.float64)
    H = torch.tensor([_H_TRUE], dtype=torch.float64)
    p2 = kornia.geometry.transform_points(H, p1)
    return p1.to(device, dtype), p2.to(device, dtype), H.to(device, dtype)


def _hom(p: torch.Tensor) -> torch.Tensor:
    return torch.cat([p, torch.ones_like(p[..., :1])], -1)


def _inverse(H: torch.Tensor) -> torch.Tensor:
    """H^-1 scaled so that its [2, 2] entry is 1, computed in float64 on the CPU."""
    H_inv = torch.linalg.inv(H.cpu().double())
    return (H_inv / H_inv[..., 2:, 2:]).to(H.device, H.dtype)


def _transfer_max(H: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    return (kornia.geometry.transform_points(H, src) - dst).abs().max()


def _unit_normal(seg: torch.Tensor) -> torch.Tensor:
    """Unit normal of the segment ``seg = [start, end]``, shape ``(..., 2, 2)`` -> ``(..., 2)``."""
    d = seg[..., 1, :] - seg[..., 0, :]
    return torch.stack([-d[..., 1], d[..., 0]], -1) / d.norm(dim=-1, keepdim=True)


def _segments(points: torch.Tensor) -> torch.Tensor:
    return points.reshape(points.shape[0], -1, 2, 2)


class TestHomographyDLTAutocast(BaseTester):
    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="CPU and CUDA autocast")
    @pytest.mark.parametrize(
        "solve",
        [
            pytest.param(lambda p1, p2, w: find_homography_dlt(p1[:, :4], p2[:, :4]), id="dlt-4-points"),
            pytest.param(find_homography_dlt, id="dlt-lu"),
            pytest.param(lambda p1, p2, w: find_homography_dlt(p1, p2, w, solver="svd"), id="dlt-svd"),
            pytest.param(lambda p1, p2, w: find_homography_dlt_iterated(p1, p2, w, 5.0), id="dlt-iterated"),
            pytest.param(lambda p1, p2, w: find_homography_lines_dlt(_segments(p1), _segments(p2)), id="lines-dlt"),
            pytest.param(
                lambda p1, p2, w: find_homography_lines_dlt_iterated(_segments(p1), _segments(p2), w[:, ::2], 5.0),
                id="lines-dlt-iterated",
            ),
        ],
    )
    def test_autocast_does_not_reach_the_fit(self, device, solve):
        # A caller's bfloat16 autocast ran the DLT's matrix products in bfloat16: the fit moved by up to 70 % of its
        # largest entry, and float32 points gave a bfloat16 homography.
        generator = torch.Generator().manual_seed(0)
        H = torch.tensor([[1.05, 0.03, 4.0], [-0.02, 0.98, 6.0], [1e-4, 2e-5, 1.0]])
        points1 = torch.rand(1, 100, 2, generator=generator) * torch.tensor([600.0, 450.0])
        points2 = transform_points(H[None], points1) + torch.randn(1, 100, 2, generator=generator)
        weights = torch.rand(1, 100, generator=generator)
        points1, points2, weights = points1.to(device), points2.to(device), weights.to(device)
        expected = solve(points1, points2, weights)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = solve(points1, points2, weights)
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "solve",
        [
            pytest.param(find_homography_dlt, id="dlt-lu"),
            pytest.param(lambda p1, p2, w: find_homography_dlt(p1, p2, w, solver="svd"), id="dlt-svd"),
            pytest.param(lambda p1, p2, w: find_homography_dlt_iterated(p1, p2, w, 5.0), id="dlt-iterated"),
            pytest.param(
                lambda p1, p2, w: find_homography_lines_dlt(_segments(p1), _segments(p2), w[:, ::2]), id="lines-dlt"
            ),
            pytest.param(
                lambda p1, p2, w: find_homography_lines_dlt_iterated(_segments(p1), _segments(p2), w[:, ::2], 5.0),
                id="lines-dlt-iterated",
            ),
        ],
    )
    def test_weights_of_another_dtype_take_the_points_dtype(self, solve):
        # bfloat16 points with float32 weights fitted under a caller's autocast, which cast them together. The fit
        # now runs outside autocast and casts the weights itself, with the same result in and out of autocast.
        generator = torch.Generator().manual_seed(0)
        H = torch.tensor([[1.05, 0.03, 4.0], [-0.02, 0.98, 6.0], [1e-4, 2e-5, 1.0]])
        points1 = torch.rand(1, 100, 2, generator=generator) * torch.tensor([600.0, 450.0])
        points2 = transform_points(H[None], points1) + torch.randn(1, 100, 2, generator=generator)
        weights = torch.rand(1, 100, generator=generator)
        points1, points2 = points1.bfloat16(), points2.bfloat16()
        expected = solve(points1, points2, weights.bfloat16())
        outside = solve(points1, points2, weights)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            inside = solve(points1, points2, weights)
        for actual in (outside, inside):
            assert actual.dtype == torch.bfloat16
            self.assert_close(actual, expected, atol=0, rtol=0)

    def test_meta_device_infers_the_shape(self):
        # torch.autocast raises for the meta device type, so the solvers enter it only inside an autocast region.
        points = torch.empty(2, 8, 2, device="meta")
        weights = torch.empty(2, 8, device="meta")
        segments = points.reshape(2, 4, 2, 2)
        assert find_homography_dlt(points, points).shape == (2, 3, 3)
        assert find_homography_dlt_iterated(points, points, weights).shape == (2, 3, 3)
        assert find_homography_lines_dlt(segments, segments).shape == (2, 3, 3)
        assert find_homography_lines_dlt_iterated(segments, segments, weights[:, :4]).shape == (2, 3, 3)


class TestConventionHomography(BaseTester):
    def test_convention_find_homography_dlt_maps_p1_to_p2(self, device, dtype):
        p1, p2, H_true = _planar(device, dtype)
        H = find_homography_dlt(p1, p2)
        # points2 ~ H @ points1 (OpenCV's findHomography(src, dst) order). The control: applying H to points2 misses
        # points1 by about 195 px.
        assert _transfer_max(H, p1, p2) < 0.05 * _transfer_max(H, p2, p1)
        self.assert_close(H[..., 2, 2], torch.ones_like(H[..., 2, 2]))
        if dtype in (torch.float32, torch.float64):  # half precision resolves the direction but not the entries
            self.assert_close(H, H_true, rtol=1e-4, atol=1e-4)
            # Relabelling the images returns the inverse.
            self.assert_close(find_homography_dlt(p2, p1), _inverse(H_true), rtol=1e-4, atol=1e-4)
        # Four or more correspondences: three are rejected before any solve.
        with pytest.raises(ShapeError):
            find_homography_dlt(p1[:, :3], p2[:, :3])

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason=_HALF_DLT)
    def test_convention_find_homography_dlt_lu_equals_svd(self, device, dtype):
        p1, p2, _ = _planar(device, dtype)
        tol = 1e-8 if dtype == torch.float64 else 5e-2  # pixels
        # Twelve points take the normal equations; four take solver="lu"'s QR-gauge path.
        for n in (12, 4):
            H_lu = find_homography_dlt(p1[:, :n], p2[:, :n], solver="lu")
            H_svd = find_homography_dlt(p1[:, :n], p2[:, :n], solver="svd")
            assert _transfer_max(H_svd, p1, p2) < tol
            diff = (kornia.geometry.transform_points(H_lu, p1) - kornia.geometry.transform_points(H_svd, p1)).abs()
            assert diff.max() < tol

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason=_HALF_DLT)
    @pytest.mark.parametrize("solver", ["lu", "svd"])
    def test_convention_find_homography_dlt_zero_weight_drops_point(self, solver, device, dtype):
        p1, p2, _ = _planar(device, dtype)
        p2_out = p2.clone()
        p2_out[0, 5] += torch.tensor([40.0, -25.0], device=device, dtype=dtype)  # one correspondence off by 47 px
        clean = torch.arange(12, device=device) != 5
        tol = 1e-8 if dtype == torch.float64 else 1e-2

        def clean_error(H):
            return _transfer_max(H, p1[:, clean], p2[:, clean])

        # On exact data: unweighted, the outlier pulls H by about 12 px on the clean points, and a weight of 0 removes
        # its equations and excludes it from point normalisation, including on noisy data.
        assert clean_error(find_homography_dlt(p1, p2_out, None, solver)) > 5.0
        w_zero = torch.ones(1, 12, device=device, dtype=dtype)
        w_zero[0, 5] = 0.0
        assert clean_error(find_homography_dlt(p1, p2_out, w_zero, solver)) < tol
        # Only relative weights matter: w and 5 w give the same H, while changing one weight relative to the
        # others moves it by pixels.
        w = torch.tensor([[1.0, 0.5, 2.0, 1.5, 0.75, 0.3, 1.25, 1.0, 0.5, 2.0, 1.5, 1.0]], device=device, dtype=dtype)
        w_other = w.clone()
        w_other[0, 5] = 0.9
        mapped = kornia.geometry.transform_points(find_homography_dlt(p1, p2_out, w, solver), p1)
        assert _transfer_max(find_homography_dlt(p1, p2_out, 5.0 * w, solver), p1, mapped) < tol
        assert _transfer_max(find_homography_dlt(p1, p2_out, w_other, solver), p1, mapped) > 1.0

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason=_HALF_DLT)
    def test_convention_find_homography_lines_dlt_direction_and_layout(self, device, dtype):
        p1, p2, _ = _planar(device, dtype)
        # Six segments (B, N, 2, 2) = [start, end] x (x, y), whose endpoints are point correspondences.
        ls1, ls2 = p1.reshape(1, 6, 2, 2), p2.reshape(1, 6, 2, 2)
        tol = 1e-8 if dtype == torch.float64 else 1e-2
        H = find_homography_lines_dlt(ls1, ls2)
        # Same direction as find_homography_dlt: H maps image-1 points onto image 2.
        assert _transfer_max(H, p1, p2) < tol
        assert _transfer_max(H, p2, p1) > 100.0
        self.assert_close(H[..., 2, 2], torch.ones_like(H[..., 2, 2]))
        mapped = kornia.geometry.transform_points(H, p1)
        # Unbatched (N, 2, 2) input is B = 1.
        H_unbatched = find_homography_lines_dlt(ls1[0], ls2[0])
        assert H_unbatched.shape == (1, 3, 3)
        assert _transfer_max(H_unbatched, p1, mapped) < tol
        # The control for the layout: the same numbers read as (x, y) x [start, end] fit a different map.
        assert _transfer_max(find_homography_lines_dlt(ls1.transpose(-2, -1), ls2.transpose(-2, -1)), p1, p2) > 100.0
        # weights has one entry per segment.
        assert (
            _transfer_max(find_homography_lines_dlt(ls1, ls2, torch.ones(1, 6, device=device, dtype=dtype)), p1, mapped)
            < tol
        )

    @pytest.mark.applies_to(
        when=lambda p: p["error_fn"] == "line" or p["dtype_name"] in ("float32", "float64"), reason=_HALF_POINTS
    )
    @pytest.mark.applies_to(
        when=lambda p: p["error_fn"] != "line" or p["dtype_name"] in ("float32", "float64"), reason=_HALF_LINES
    )
    @pytest.mark.parametrize("error_fn", ["oneway", "symmetric", "line"])
    def test_convention_transfer_errors_argument_order_and_squared(self, error_fn, device, dtype):
        p1, p2, H = _planar(device, dtype)
        others = torch.arange(12, device=device) != 5
        if error_fn == "line":
            ls1, ls2 = p1.reshape(1, 6, 2, 2), p2.reshape(1, 6, 2, 2)
            # (ls1, ls2, H) with H mapping image 1 to image 2; the swapped call is far off.
            exact = line_segment_transfer_error_one_way(ls1, ls2, H)
            assert exact.max() < 1e-3 * line_segment_transfer_error_one_way(ls2, ls1, H).min()
            # squared=False is the default here, unlike the two point errors.
            ls2_off = ls2.clone()
            ls2_off[0, 2] += 3.0 * _unit_normal(ls2[0, 2])  # segment 2 moved 3 px off its line in image 2
            default = line_segment_transfer_error_one_way(ls1, ls2_off, H)
            unsquared = line_segment_transfer_error_one_way(ls1, ls2_off, H, squared=False)
            squared = line_segment_transfer_error_one_way(ls1, ls2_off, H, squared=True)
            self.assert_close(default, unsquared)
            self.assert_close(squared, unsquared**2)
            assert (squared - unsquared)[0, 2] > 1.0
            return
        p2_off = p2.clone()
        p2_off[0, 5] += torch.tensor([3.0, -4.0], device=device, dtype=dtype)  # match 5 moved 5 px in image 2
        if error_fn == "oneway":
            # (pts1, pts2, H) measures in image 2 between H(pts1) and pts2; squared=True is the default.
            default = oneway_transfer_error(p1, p2_off, H)
            self.assert_close(default[0, 5], torch.tensor(25.0, device=device, dtype=dtype))
            self.assert_close(oneway_transfer_error(p1, p2_off, H, squared=False)[0, 5], default.new_tensor(5.0))
            assert default[0, others].max() < 1e-6
            assert oneway_transfer_error(p2_off, p1, H).min() > 1e3
            return
        # The squared symmetric error is the image-2 error of H plus the image-1 error of H^-1, squared=True by
        # default, and squared=False is the square root of that sum (not the sum of the two distances).
        default = symmetric_transfer_error(p1, p2_off, H)
        there_and_back = oneway_transfer_error(p1, p2_off, H) + oneway_transfer_error(p2_off, p1, _inverse(H))
        self.assert_close(default, there_and_back)
        unsquared = symmetric_transfer_error(p1, p2_off, H, squared=False)
        self.assert_close(unsquared[0, 5], default[0, 5].sqrt())
        assert default[0, 5] > 50.0
        assert default[0, others].max() < 1e-6
        assert symmetric_transfer_error(p2_off, p1, H).min() > 1e3

    def test_convention_sample_is_valid_for_homography_rejects_reflection(self, device, dtype):
        def valid(pts1, pts2):
            t = torch.tensor([pts1], device=device, dtype=dtype), torch.tensor([pts2], device=device, dtype=dtype)
            return bool(sample_is_valid_for_homography(*t)[0])

        view1 = [[10.0, 20.0], [70.0, 30.0], [60.0, 90.0], [15.0, 75.0]]
        view2 = [[12.0, 18.0], [80.0, 35.0], [66.0, 99.0], [11.0, 70.0]]
        mirrored = [[100.0 - x, y] for x, y in view2]
        # The first four points must keep the orientation of all four triples across the views.
        assert valid(view1, view2)
        assert valid(view2, view1)
        assert not valid(view1, mirrored)
        # Collinearity is not checked: a triple collinear in both views passes (collinear in one view only fails),
        # and so does a sample that repeats a point.
        collinear1 = [[10.0, 20.0], [30.0, 50.0], [50.0, 80.0], [15.0, 75.0]]
        collinear2 = [[12.0, 18.0], [32.0, 28.0], [52.0, 38.0], [11.0, 70.0]]
        assert valid(collinear1, collinear2)
        assert not valid(collinear1, view2)
        assert valid([*view1[:3], view1[0]], [*view2[:3], view2[0]])
        # Points after the fourth are ignored.
        assert valid([*view1, [1000.0, -7.0]], [*view2, [-5.0, 400.0]])
        mask = sample_is_valid_for_homography(
            torch.tensor([view1] * 3, device=device, dtype=dtype), torch.tensor([view2] * 3, device=device, dtype=dtype)
        )
        assert mask.dtype == torch.bool
        assert mask.shape == (3,)

    @pytest.mark.parametrize("model", ["points", "lines"])
    def test_convention_find_homography_dlt_iterated_n_iter_counts_solves(self, model, device, dtype, monkeypatch):
        p1, p2, _ = _planar(device, dtype)
        if model == "points":
            # Count the point polisher's DLT solves across iterations.
            name, iterated, args = "_homography_from_dlt_system", find_homography_dlt_iterated, (p1, p2)
            plain = find_homography_dlt
        else:
            name = "find_homography_lines_dlt"
            iterated, args = find_homography_lines_dlt_iterated, (p1.reshape(1, 6, 2, 2), p2.reshape(1, 6, 2, 2))
            plain = getattr(kornia.geometry.homography, name)
        solve = getattr(kornia.geometry.homography, name)
        weights = torch.ones(1, args[0].shape[1], device=device, dtype=dtype)
        calls = []

        def spy(*a, **k):
            calls.append(1)
            return solve(*a, **k)

        monkeypatch.setattr(kornia.geometry.homography, name, spy)
        # n_iter counts the solves, the initial one included, so n_iter=1 is the plain solver.
        H1 = iterated(*args, weights, n_iter=1)
        assert len(calls) == 1
        assert torch.equal(H1, plain(*args, weights))
        calls.clear()
        H = iterated(*args, weights, n_iter=3)
        assert len(calls) == 3
        if dtype in (torch.float32, torch.float64):
            # Same direction as the plain solver; half precision does not hold it through the re-weighted solves on
            # this fixture.
            assert _transfer_max(H, p1, p2) < 1e-2
            assert _transfer_max(H, p2, p1) > 100.0

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason=_HALF_LINES)
    def test_convention_find_homography_lines_dlt_endpoint_pairing_4866(self, device, dtype):
        p1, p2, H_true = _planar(device, dtype)
        ls1, ls2 = p1.reshape(1, 6, 2, 2), p2.reshape(1, 6, 2, 2)
        tol = 1e-6 if dtype == torch.float64 else 5e-2
        # Slide every image-2 endpoint along its segment's true line: H_true still maps each image-1 segment onto its
        # image-2 line, but the endpoints are no longer point correspondences.
        d = ls2[:, :, 1] - ls2[:, :, 0]
        slid = torch.stack([ls2[:, :, 0] + 0.3 * d, ls2[:, :, 1] + 0.25 * d], dim=2)
        assert line_segment_transfer_error_one_way(ls1, slid, H_true).max() < 1e-2
        # The equations of segment i come from its own start and end (#4866 paired flattened points i and N + i and
        # missed by thousands of pixels here), so the lines alone recover H_true.
        assert _transfer_max(find_homography_lines_dlt(ls1, slid), p1, p2) < tol
        # A zero weight removes its segment: the outlier no longer moves the estimate.
        ls2_out = ls2.clone()
        ls2_out[0, 3] += torch.tensor([[35.0, -20.0], [-15.0, 30.0]], device=device, dtype=dtype)
        weights = torch.ones(1, 6, device=device, dtype=dtype)
        assert _transfer_max(find_homography_lines_dlt(ls1, ls2_out), p1, p2) > 1.0
        weights[0, 3] = 0.0
        assert _transfer_max(find_homography_lines_dlt(ls1, ls2_out, weights), p1, p2) < tol

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason=_HALF_LINES)
    def test_convention_line_segment_error_is_pixel_distance_4867(self, device, dtype):
        p1, _, H = _planar(device, dtype)
        short = p1[:, [1, 7]].reshape(1, 1, 2, 2)
        mid = short.mean(dim=2, keepdim=True)
        errors = []
        for seg1 in (short, mid + 2.0 * (short - mid)):  # the same line, the segment twice as long
            seg2 = kornia.geometry.transform_points(H, seg1.reshape(1, 2, 2)).reshape(1, 1, 2, 2)
            offset = seg2 + 3.0 * _unit_normal(seg2)[..., None, :]  # moved 3 px off its line in image 2
            errors.append(line_segment_transfer_error_one_way(seg1, offset, H))
        # #4867 fixed: the image-2 line is normalised, so both errors are the 3-px offset itself, whatever the
        # image-2 segment length (223 and 447 px here). Before the fix they were 3 px times the length.
        for error in errors:
            self.assert_close(error, torch.full_like(error, 3.0))
        self.assert_close(errors[1], errors[0])

    @pytest.mark.applies_to(
        when=lambda p: p["model"] != "lines" or p["dtype_name"] in ("float32", "float64"), reason=_HALF_LINES
    )
    @pytest.mark.parametrize("model", ["points", "lines"])
    def test_convention_find_homography_dlt_iterated_gaussian_weights_4870(self, model, device, dtype, monkeypatch):
        p1, p2, _ = _planar(device, dtype)
        if model == "points":
            p2_off = p2.clone()
            p2_off[0, 5] += torch.tensor([6.0, -4.0], device=device, dtype=dtype)
            name, iterated, args, k = "find_homography_dlt", find_homography_dlt_iterated, (p1, p2_off), 5

            def error(H):
                return symmetric_transfer_error(p1, p2_off, H, squared=False)

        else:
            ls1, ls2 = p1.reshape(1, 6, 2, 2), p2.reshape(1, 6, 2, 2).clone()
            ls2[0, 2] += 0.05 * _unit_normal(ls2[0, 2])
            name, iterated, args, k = "find_homography_lines_dlt", find_homography_lines_dlt_iterated, (ls1, ls2), 2

            def error(H):
                # The kernel's e is the perpendicular distance in pixels, which
                # line_segment_transfer_error_one_way returns directly since #4867.
                return line_segment_transfer_error_one_way(ls1, ls2, H, squared=False)

        plain = getattr(kornia.geometry.homography, name)
        weights = torch.ones(1, args[0].shape[1], device=device, dtype=dtype)
        # soft_inl_th is set to the moved correspondence's first-solve error e_k, so that its Gaussian weight is
        # exp(-1/2) whatever the error's scale.
        # A half-precision fit runs in float32, so sigma is the error of the float32 first solve.
        work = torch.promote_types(dtype, torch.float32)
        sigma = float(error(plain(*(a.to(work) for a in args), weights.to(work)))[0, k])
        calls = []

        if model == "points":
            # The point polisher's solver takes the weights as its second argument.
            name = "_homography_from_dlt_system"
            solve = kornia.geometry.homography._homography_from_dlt_system

            def spy(system, w, *rest):
                H = solve(system, w, *rest)
                calls.append((w, H))
                return H

        else:

            def spy(a, b, w=None, *rest):
                H = plain(a, b, w, *rest)
                calls.append((w, H))
                return H

        monkeypatch.setattr(kornia.geometry.homography, name, spy)
        iterated(*args, weights, soft_inl_th=sigma, n_iter=2)
        assert len(calls) == 2
        e = error(calls[0][1])
        # The second solve weights each correspondence by the Gaussian exp(-e^2 / (2 sigma^2)) of its error e, so
        # soft_inl_th is a standard deviation in the error's units (#4870 used exp(-e / (2 sigma^2))).
        self.assert_close(calls[1][0], torch.exp(-(e**2) / (2.0 * sigma**2)))
        self.assert_close(calls[1][0][0, k], torch.full((), 0.5, device=device, dtype=work).neg().exp())
        assert (calls[1][0] - torch.exp(-e / (2.0 * sigma**2)))[0, k].abs() > 0.1

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        reason="1e-8 H flushes to zero in float16; compared at float32 and float64 accuracy",
    )
    def test_transfer_error_does_not_depend_on_the_scale_of_H_4881(self, device, dtype):
        p1, p2, H = _planar(device, dtype)
        p2 = p2 + torch.tensor([1.5, -2.0], device=device, dtype=dtype)
        # #4881: eps was added to the projective denominator, so 1e-8 H scored tens of pixels on exact matches. The
        # per-homography and the shared-point (several homographies) paths, and the symmetric error.
        for fn in (
            oneway_transfer_error,
            lambda a, b, H, **kw: oneway_transfer_error(a, b, H.expand(2, 3, 3), **kw)[:1],
            symmetric_transfer_error,
        ):
            unit = fn(p1, p2, H, squared=False)
            for scale in (1e-8, 1e-3, 1e6):
                self.assert_close(fn(p1, p2, scale * H, squared=False), unit)

    def test_transfer_error_exact_match_is_zero_with_a_zero_gradient_4881(self, device, dtype):
        # #4881: eps was added inside the square root, so an exact match scored sqrt(1e-8) = 1e-4, not 0, with
        # squared=False, and eps=0 gave a NaN gradient. A translation of integer points is exact in every dtype.
        H = torch.tensor([[[1.0, 0.0, 3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        p1 = torch.tensor([[[0.0, 0.0], [4.0, 1.0], [-2.0, 5.0]]], device=device, dtype=dtype)
        p2 = (p1 + torch.tensor([3.0, -2.0], device=device, dtype=dtype)).requires_grad_(True)
        for fn in (
            oneway_transfer_error,
            lambda a, b, H, **kw: oneway_transfer_error(a, b, H.expand(2, 3, 3), **kw)[:1],
            symmetric_transfer_error,
        ):
            out = fn(p1, p2, H, squared=False)
            assert torch.equal(out, torch.zeros_like(out)), out
            (grad,) = torch.autograd.grad(out.sum(), p2)
            assert torch.equal(grad, torch.zeros_like(grad)), grad

    def test_transfer_error_of_a_point_mapped_to_infinity_is_inf_4881(self, device, dtype):
        # H maps x = -1 to w' = 0. The error there used to be x' / eps squared (#4881); it is inf, with a finite
        # gradient, and the other point is untouched.
        H = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]], device=device, dtype=dtype)
        p1 = torch.tensor([[[-1.0, 0.0], [0.0, 0.0]]], device=device, dtype=dtype, requires_grad=True)
        p2 = torch.tensor([[[5.0, 5.0], [0.0, 0.0]]], device=device, dtype=dtype)
        for fn in (
            oneway_transfer_error,
            lambda a, b, H, **kw: oneway_transfer_error(a, b, H.expand(2, 3, 3), **kw)[:1],
            symmetric_transfer_error,
        ):
            for squared in (True, False):
                out = fn(p1, p2, H, squared=squared)
                assert bool(out[0, 0].isposinf()), out
                assert out[0, 1] == 0, out
                (grad,) = torch.autograd.grad(out.sum(), p1)
                assert torch.isfinite(grad).all(), grad

    @pytest.mark.parametrize("model", ["points", "lines"])
    def test_convention_find_homography_dlt_h22_eps_divisor_4874(self, model, device, dtype):
        p1, p2, _ = _planar(device, dtype)
        # The same fixture with the true H[2, 2] set to 1e-6 (a mild warp whose origin maps far out), exact matches.
        H_small = torch.tensor([_H_TRUE], dtype=torch.float64)
        H_small[0, 2, 2] = 1e-6
        p2_small = kornia.geometry.transform_points(H_small, p1.cpu().double()).to(device, dtype)

        def fit(dst):
            if model == "points":
                return find_homography_dlt(p1, dst, solver="svd")
            return find_homography_lines_dlt(p1.reshape(1, 6, 2, 2), dst.reshape(1, 6, 2, 2))

        # With the true H[2, 2] = 1 the returned entry is 1.
        assert (fit(p2)[0, 2, 2] - 1.0).abs() < 1e-4
        # #4874: divide by H[2, 2] itself even when the unnormalised entry is only a few 1e-6.
        h22 = fit(p2_small)[0, 2, 2]
        self.assert_close(h22, torch.ones_like(h22), rtol=0.0, atol=1e-6)

    @pytest.mark.parametrize("solver", ["lu", "svd"])
    def test_find_homography_dlt_zero_weight_preserves_normalisation_4890(self, solver, device, dtype):
        p1, p2, _ = _planar(device, dtype)
        # 3-px noise on the twelve matches, generated by
        #   g = torch.Generator().manual_seed(0)
        #   torch.round(3 * torch.randn(1, 12, 2, generator=g, dtype=torch.float64), decimals=1)
        noise = [
            [-6.9, -1.1], [-3.2, 3.0], [-2.7, -3.8], [-1.9, -2.6], [0.7, 2.2], [-4.0, 3.9],
            [-4.5, -2.1], [1.6, -2.9], [2.0, 3.1], [0.5, -2.2], [-2.2, 0.3], [-5.2, 3.1],
        ]  # fmt: skip
        p2 = p2 + torch.tensor([noise], device=device, dtype=dtype)
        # A far correspondence with weight 0, appended to the twelve.
        far1 = torch.cat([p1, torch.tensor([[[2000.0, 1500.0]]], device=device, dtype=dtype)], 1)
        far2 = torch.cat([p2, torch.tensor([[[-800.0, 2400.0]]], device=device, dtype=dtype)], 1)
        weights = torch.ones(1, 13, device=device, dtype=dtype)
        weights[0, 12] = 0.0
        H_weighted = find_homography_dlt(far1, far2, weights, solver)
        H_dropped = find_homography_dlt(p1, p2, None, solver)
        # #4890: excluding the zero-weight match from Hartley statistics must match dropping it entirely.
        tol = 1e-8 if dtype == torch.float64 else 1e-2
        assert _transfer_max(H_weighted, p1, kornia.geometry.transform_points(H_dropped, p1)) < tol


class TestHomographySharedKernels(BaseTester):
    @pytest.mark.applies_to(devices=("mps",), dtypes=("float32",), reason="MPS float32 regression")
    @pytest.mark.parametrize("batch_size", [1, 32])
    def test_four_point_homography_mps_matches_cpu(self, device, dtype, batch_size):
        generator = torch.Generator().manual_seed(0)
        corners = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=dtype)
        src = corners + 0.1 * torch.randn(batch_size, 4, 2, generator=generator, dtype=dtype)
        H = torch.eye(3, dtype=dtype) + 0.1 * torch.randn(batch_size, 3, 3, generator=generator, dtype=dtype)
        dst = transform_points(H, src)
        n1, _ = normalize_points(src)
        n2, _ = normalize_points(dst)
        expected = _four_point_homography(_hom(n1), n2)
        actual = _four_point_homography(_hom(n1).to(device), n2.to(device))
        assert actual.device == device
        assert actual.dtype == dtype
        actual = actual.cpu()
        # Unit-norm homographies are defined up to sign.
        sign = (actual * expected).sum(dim=(-2, -1)).sign()
        self.assert_close(actual * sign[:, None, None], expected, atol=1e-5, rtol=1e-5)
        self.assert_close(transform_points(actual, n1), n2, atol=1e-5, rtol=1e-5)

    @pytest.mark.applies_to(
        dtypes=("bfloat16", "float32", "float64"),
        reason="the design rows multiply pixel coordinates in the input dtype, past float16's 65504",
    )
    def test_design_rows_vanish_on_exact_matches(self, device, dtype):
        src, dst, H = _planar(device, dtype)
        rows = _homography_design_rows(src, dst)
        assert rows.shape == (src.shape[0], 2 * src.shape[1], 9)
        residual = rows @ (H / H.norm()).reshape(-1, 9, 1)
        assert residual.abs().max() < 1e-3 * rows.abs().max()

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        reason="the normalised points round to the half dtype, which moves the model past the 1e-3 pin",
    )
    def test_four_point_homography_is_exact(self, device, dtype):
        src, dst, H = _planar(torch.device("cpu"), torch.float64)
        src, dst = src[:, :4], dst[:, :4]
        n1, t1 = normalize_points(src)
        n2, t2 = normalize_points(dst)
        model = _four_point_homography(_hom(n1).to(device, dtype), n2.to(device, dtype))[0].cpu().double()
        model = torch.linalg.inv(t2[0]) @ model @ t1[0]
        tolerance = 1e-6 if dtype == torch.float64 else 1e-3
        self.assert_close(model / model[2, 2], H[0] / H[0, 2, 2], atol=tolerance, rtol=tolerance)

    @pytest.mark.parametrize("squared", [True, False])
    def test_shared_points_match_per_model(self, device, dtype, squared):
        pts1 = torch.rand(1, 20, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 20, 2, device=device, dtype=dtype)
        H = create_random_homography(torch.zeros(5, 1, device=device, dtype=dtype), 3, std_val=0.1)
        out = oneway_transfer_error(pts1, pts2, H, squared=squared)
        work = torch.promote_types(dtype, torch.float32)
        expected = torch.cat(
            [
                oneway_transfer_error(pts1.to(work), pts2.to(work), H[i : i + 1].to(work), squared=squared)
                for i in range(5)
            ]
        )
        assert out.dtype == dtype
        self.assert_close(out, expected.to(dtype))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="compared at float32 and float64 accuracy")
    def test_public_dispatch(self, device, dtype):
        generator = torch.Generator().manual_seed(6)
        pts1 = torch.rand(1, 30, 2, generator=generator).to(device, dtype)
        pts2 = torch.rand(1, 30, 2, generator=generator).to(device, dtype)
        H = torch.eye(3) + 0.1 * (2 * torch.rand(3, 3, 3, generator=generator) - 1)
        H = H.to(device, dtype)
        out = oneway_transfer_error(pts1, pts2, H)
        assert torch.equal(out, _oneway_transfer_error_shared_impl_(pts1, pts2, H, True))
        per_model = torch.cat([oneway_transfer_error(pts1, pts2, H[i : i + 1]) for i in range(3)])
        self.assert_close(out, per_model)

    def test_shapes_and_homogeneous_points(self, device, dtype):
        H = create_random_homography(torch.zeros(4, 1, device=device, dtype=dtype), 3, std_val=0.1)
        pts1 = torch.rand(1, 7, 2, device=device, dtype=dtype)
        pts2 = torch.rand(1, 7, 2, device=device, dtype=dtype)
        # Homogeneous points are dehomogenized, whatever their w.
        out = _oneway_transfer_error_shared_impl_(2.0 * _hom(pts1), 3.0 * _hom(pts2), H, True)
        self.assert_close(out, _oneway_transfer_error_shared_impl_(pts1, pts2, H, True))
        self.assert_close(out, _oneway_transfer_error_shared_impl_(pts1, pts2, H.mT.contiguous().mT, True))
        empty = torch.zeros(1, 0, 2, device=device, dtype=dtype)
        assert _oneway_transfer_error_shared_impl_(empty, empty, H, True).shape == (4, 0)

    @pytest.mark.applies_to(dtypes=("float32",), reason="the float32 pixel-scale case")
    def test_pixel_scale_accuracy(self, device, dtype):
        generator = torch.Generator().manual_seed(3)
        f64 = torch.float64
        src = torch.rand(1, 2000, 2, generator=generator, dtype=f64) * torch.tensor([1920.0, 1080.0], dtype=f64)
        H = torch.tensor([[1.1, 0.05, 20.0], [0.02, 0.95, -10.0], [1e-4, 2e-4, 1.0]], dtype=f64)
        models = H[None] * (1 + 1e-3 * torch.randn(8, 3, 3, generator=generator, dtype=f64))
        dst = convert_points_from_homogeneous(_hom(src) @ H.T) + torch.randn(1, 2000, 2, generator=generator, dtype=f64)
        reference = torch.cat([oneway_transfer_error(src, dst, models[i : i + 1], eps=0.0) for i in range(8)])
        cast = lambda t: t.to(device, dtype)  # noqa: E731
        shared = oneway_transfer_error(cast(src), cast(dst), cast(models), eps=0.0).cpu().double()
        per_model = (
            torch.cat([oneway_transfer_error(cast(src), cast(dst), cast(models[i : i + 1]), eps=0.0) for i in range(8)])
            .cpu()
            .double()
        )
        small = reference < 100
        assert (shared - reference)[small].abs().max() <= 2 * (per_model - reference)[small].abs().max() + 1e-6

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="RANSAC scores in float32 or float64")
    def test_ransac_transfer_basis_matches(self, device, dtype):
        x1 = torch.cat(
            [torch.randn(50, 2, device=device, dtype=dtype), torch.ones(50, 1, device=device, dtype=dtype)], 1
        )
        x2 = torch.randn(50, 2, device=device, dtype=dtype)
        models = torch.randn(6, 3, 3, device=device, dtype=dtype)
        self.assert_close(
            _transfer_from_basis(models, _transfer_basis(x1, x2)),
            _transfer_errors(models, x1, x2),
            rtol=1e-3,
            atol=1e-5,
        )

    def test_gradcheck(self, device):
        pts1 = torch.rand(1, 5, 2, device=device, dtype=torch.float64)
        pts2 = torch.rand(1, 5, 2, device=device, dtype=torch.float64)
        H = create_random_homography(torch.zeros(3, 1, device=device, dtype=torch.float64), 3, std_val=0.1)
        self.gradcheck(lambda a, b, h: _oneway_transfer_error_shared_impl_(a, b, h, True), (pts1, pts2, H))


class TestFindHomographyDLTSvdGradient(BaseTester):
    """The ``"svd"`` solver's gradient is finite when other eigenvalues of the normal matrix are equal (#6213)."""

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    @pytest.mark.parametrize("n", [2, 3, 4, 5])
    @pytest.mark.parametrize("centred", [False, True])
    def test_identity_on_an_exact_grid_6213(self, device, n, centred):
        # H = I on an exact grid gives the normal matrix repeated eigenvalues; on CPU the 3 x 3 grid in [0, 1] made
        # every entry of the gradient NaN through torch's SVD backward.
        dtype = torch.float64
        ys, xs = torch.meshgrid(
            torch.linspace(0, 1, n, dtype=dtype), torch.linspace(0, 1, n, dtype=dtype), indexing="ij"
        )
        grid = torch.stack([xs.flatten(), ys.flatten()], -1)[None].to(device)
        if centred:
            grid = grid * 2 - 1
        self.gradcheck(lambda p1, p2: find_homography_dlt(p1, p2, solver="svd"), (grid, grid.clone()), fast_mode=False)

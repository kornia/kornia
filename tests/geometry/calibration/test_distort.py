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

from kornia.geometry.calibration.distort import distort_points, tilt_projection
from kornia.geometry.calibration.undistort import undistort_points
from kornia.geometry.camera.distortion_affine import distort_points_affine

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamo_is_available,
    requires_torchscript,
    skip_unsupported_autocast,
    torchscript_is_available,
)
from testing.geometry.linalg import euler_angles_to_rotation_matrix


def _pz_r(taux, tauy, device, dtype):
    """Build OpenCV's ``(R, Pz)`` pair for a tilt of ``(taux, tauy)`` radians.

    Uses the independent Euler-angle test helper for ``R = Ry(tauy) @ Rx(taux)``;
    ``Pz`` follows OpenCV's ``modules/calib3d/src/distortion_model.hpp``.
    OpenCV's tilt projection is ``Pz @ R``.
    """
    taux = torch.tensor([taux], device=device, dtype=dtype)
    tauy = torch.tensor([tauy], device=device, dtype=dtype)
    one, zero = torch.ones_like(taux), torch.zeros_like(taux)
    r = euler_angles_to_rotation_matrix(-taux, -tauy, zero)[:, :3, :3]
    p_z = torch.stack(
        [r[..., 2, 2], zero, -r[..., 0, 2], zero, r[..., 2, 2], -r[..., 1, 2], zero, zero, one], -1
    ).reshape(-1, 3, 3)
    return r, p_z


def _k_asymmetric(device, dtype):
    """``fx = fy = 100``, ``cx = 4``, ``cy = 3`` -- ``cx != cy`` so a transposed reading changes the literals."""
    return torch.tensor([[[100.0, 0.0, 4.0], [0.0, 100.0, 3.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)


class TestTiltProjection(BaseTester):
    @pytest.mark.parametrize("return_inverse", [False, True])
    def test_batch_shapes(self, return_inverse, device, dtype):
        multi_axis = torch.zeros(2, 3, 1, device=device, dtype=dtype)
        single_axis = torch.zeros(2, 1, device=device, dtype=dtype)
        scalar = torch.zeros((), device=device, dtype=dtype)

        assert tilt_projection(multi_axis, multi_axis, return_inverse).shape == (2, 3, 3, 3)
        assert tilt_projection(single_axis, single_axis, return_inverse).shape == (2, 3, 3)
        assert tilt_projection(scalar, scalar, return_inverse).shape == (3, 3)

    @pytest.mark.parametrize("return_inverse", [False, True])
    def test_multi_axis_matches_individual(self, return_inverse, device, dtype):
        taux = torch.linspace(-0.03, 0.03, 6, device=device, dtype=dtype).reshape(2, 3, 1)
        tauy = torch.linspace(0.02, -0.02, 6, device=device, dtype=dtype).reshape(2, 3, 1)

        actual = tilt_projection(taux, tauy, return_inverse)
        expected = torch.stack(
            [torch.stack([tilt_projection(taux[i, j], tauy[i, j], return_inverse) for j in range(3)]) for i in range(2)]
        )

        self.assert_close(actual, expected)


@pytest.mark.parametrize("op", [distort_points, undistort_points])
class TestZeroTiltGradients(BaseTester):
    @pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3)])
    def test_tilt_gradient(self, op, batch_shape, device, dtype):
        points = torch.tensor([[0.3, 0.2], [-0.2, 0.4]], device=device, dtype=dtype).expand(*batch_shape, 2, 2)
        K = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3)
        dist = torch.zeros(*batch_shape, 14, device=device, dtype=dtype, requires_grad=True)

        output = op(points, K, dist)
        self.assert_close(output, points)
        (gradient,) = torch.autograd.grad(output.sum(), dist)
        # At zero tilt, d(x, y)/d(taux) = (xy, y^2) and d(x, y)/d(tauy) = (-x^2, -xy).
        # The inverse map has the opposite derivatives; sum over the two points and coordinates.
        expected = torch.tensor([0.18, -0.11], device=device, dtype=dtype).expand(*batch_shape, 2)
        if op is undistort_points:
            expected = -expected
        self.assert_close(gradient[..., 12:], expected)

    def test_gradcheck(self, op, device):
        points = torch.tensor([[[0.3, 0.2], [-0.2, 0.4]]], device=device, dtype=torch.float64)
        K = torch.eye(3, device=device, dtype=torch.float64)[None]
        dist = torch.zeros(1, 14, device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(op, (points, K, dist), requires_grad=(False, False, True))

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("batch_shape", [(), (2, 3)])
    @pytest.mark.parametrize("num_coeffs", [4, 14])
    def test_export(self, op, batch_shape, num_coeffs, device, dtype):
        class Calibration(torch.nn.Module):
            def forward(self, points, K, dist):
                return op(points, K, dist)

        points = torch.tensor([[0.3, 0.2]], device=device, dtype=dtype).expand(*batch_shape, 1, 2)
        K = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3)
        dist = torch.zeros(*batch_shape, num_coeffs, device=device, dtype=dtype, requires_grad=True)
        exported = torch.export.export(Calibration(), (points, K, dist)).module()
        actual = exported(points, K, dist)
        expected = op(points, K, dist)
        self.assert_close(actual, expected)
        self.assert_close(torch.autograd.grad(actual.sum(), dist)[0], torch.autograd.grad(expected.sum(), dist)[0])

    def test_jit(self, op, device, dtype):
        points = torch.tensor([[[0.3, 0.2]]], device=device, dtype=dtype)
        K = torch.eye(3, device=device, dtype=dtype)[None]
        dist = torch.zeros(1, 14, device=device, dtype=dtype, requires_grad=True)
        eager_gradient = torch.autograd.grad(op(points, K, dist).sum(), dist)[0]
        expected = torch.tensor([[0.1, -0.15]], device=device, dtype=dtype)
        if op is undistort_points:
            expected = -expected
        self.assert_close(eager_gradient[..., 12:], expected)
        if torchscript_is_available():
            scripted = torch.jit.script(op)
            scripted_gradient = torch.autograd.grad(scripted(points, K, dist).sum(), dist)[0]
            self.assert_close(scripted_gradient, eager_gradient)

    def test_dynamo(self, op, device, dtype, torch_optimizer):
        points = torch.tensor([[[0.3, 0.2]]], device=device, dtype=dtype)
        K = torch.eye(3, device=device, dtype=dtype)[None]
        dist = torch.zeros(1, 14, device=device, dtype=dtype, requires_grad=True)
        compiled = torch_optimizer(op, fullgraph=True)
        # At zero coefficients one iteration has the same tilt derivatives as the default five;
        # keep the backward graph small for the oldest supported compiler.
        output = compiled(points, K, dist, num_iters=1) if op is undistort_points else compiled(points, K, dist)
        self.assert_close(output, points)
        compiled_gradient = torch.autograd.grad(output.sum(), dist)[0]
        expected = torch.tensor([[0.1, -0.15]], device=device, dtype=dtype)
        if op is undistort_points:
            expected = -expected
        self.assert_close(compiled_gradient[..., 12:], expected)


@pytest.mark.parametrize("op", [distort_points, undistort_points])
class TestTiltAutocast(BaseTester):
    @pytest.mark.parametrize("amp_dtype", ["float16", "bfloat16"])
    def test_tilt_keeps_float32_accuracy_in_a_caller_region(self, op, device, amp_dtype):
        skip_unsupported_autocast(device, amp_dtype)

        K = torch.tensor(
            [[650.0, 0.0, 320.0], [0.0, 625.0, 240.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32
        )
        ideal = torch.tensor([[32.0, 40.0], [599.0, 428.0], [180.0, 396.0]], device=device, dtype=torch.float32)
        dist = torch.tensor(
            [0.025, -0.015, 0.001, -0.002, 0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.04],
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        # OpenCV 4.12 projectPoints on the rays K^-1 @ [u, v, 1], with zero rotation and translation.
        measured = ideal.new_tensor([[33.358949, 41.662335], [603.883117, 431.421759], [174.264740, 403.544651]])
        points, expected = (ideal, measured) if op is distort_points else (measured, ideal)

        reference = op(points, K, dist)
        with torch.autocast(device.type, dtype=getattr(torch, amp_dtype)):
            actual = op(points, K, dist)

        self.assert_close(actual, expected, atol=2e-4, rtol=0)
        self.assert_close(actual, reference, atol=0, rtol=0)
        self.assert_close(torch.autograd.grad(actual.sum(), dist)[0], torch.autograd.grad(reference.sum(), dist)[0])


@pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
@pytest.mark.parametrize("op", [distort_points, undistort_points])
class TestMixedDtypeTilt(BaseTester):
    @pytest.mark.parametrize("double_input", ["points", "K", "dist", "new_K"])
    def test_zero_padding_preserves_the_map(self, op, double_input, device):
        inputs = {
            "points": torch.tensor([[240.125, 120.25], [500.5, 300.75]], device=device, dtype=torch.float32),
            "K": torch.tensor(
                [[600.0, 0.0, 320.0], [0.0, 625.0, 240.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32
            ),
            "dist": torch.zeros(14, device=device, dtype=torch.float32),
        }
        inputs["new_K"] = inputs["K"].clone()
        inputs[double_input] = inputs[double_input].double()
        points, K, dist = inputs["points"], inputs["K"], inputs["dist"]
        new_K = inputs["new_K"] if double_input == "new_K" else None

        # Appending zero radial, thin-prism and tilt coefficients describes the same camera.
        expected = op(points, K, dist[:4], new_K)
        for length in (5, 8, 12, 14):
            actual = op(points, K, dist[:length], new_K)
            assert actual.dtype == torch.float64
            self.assert_close(actual, expected, atol=1e-10, rtol=1e-12)

    @pytest.mark.parametrize("double_input", ["points", "dist"])
    def test_nonzero_tilt_matches_projection(self, op, double_input, device):
        points = torch.tensor([[32.125, 40.25], [599.5, 428.75]], device=device, dtype=torch.float32)
        K = torch.tensor(
            [[512.0, 0.0, 320.0], [0.0, 256.0, 240.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32
        )
        dist = torch.zeros(14, device=device, dtype=torch.float32)
        dist[-2:] = dist.new_tensor([0.125, -0.0625])
        if double_input == "points":
            points = points.double()
        else:
            dist = dist.double()

        # OpenCV's independent Pz @ R construction, using the _pz_r helper in float64. Generation:
        # r, p_z = _pz_r(0.125, -0.0625, torch.device("cpu"), torch.float64)
        # tilt = (p_z @ r)[0]  # torch.linalg.inv(tilt) for undistort_points
        # xy = ((points - K[:2, 2]) / K.diagonal()[:2]).double()
        # rays = torch.cat([xy, torch.ones_like(xy[:, :1])], -1) @ tilt.T
        # expected = rays[:, :2] / rays[:, 2:] * K.diagonal()[:2] + K[:2, 2]
        # The angles and normalized coordinates are exact in either input dtype; only the tilt step promotes them.
        expected_values = (
            [[65.53514594134143, 61.39297336461277], [640.8153324615782, 459.18705590727495]]
            if op is distort_points
            else [[-11.053159286828134, 12.927536484667826], [567.7933537353433, 405.3905879633264]]
        )
        expected = torch.tensor(expected_values, device=device, dtype=torch.float64)

        actual = op(points, K, dist)

        assert actual.dtype == torch.float64
        self.assert_close(actual, expected, atol=1e-9, rtol=1e-12)

    def test_zero_tilt_gradients(self, op, device):
        points = torch.tensor([[0.3, 0.2], [-0.2, 0.4]], device=device, dtype=torch.float64, requires_grad=True)
        K = torch.eye(3, device=device, dtype=torch.float64)
        dist = torch.zeros(14, device=device, dtype=torch.float32, requires_grad=True)

        actual = op(points, K, dist)
        point_grad, dist_grad = torch.autograd.grad(actual.sum(), (points, dist))

        self.assert_close(point_grad, torch.ones_like(points))
        # At zero tilt the summed angle derivatives are (sum(x*y + y*y), sum(-x*x - x*y)); inverse negates them.
        expected = dist.new_tensor([0.18, -0.11])
        self.assert_close(dist_grad[-2:], expected if op is distort_points else -expected)


class TestDistortPoints(BaseTester):
    def test_smoke(self, device, dtype):
        points = torch.rand(1, 2, device=device, dtype=dtype)
        K = torch.rand(3, 3, device=device, dtype=dtype)
        distCoeff = torch.rand(4, device=device, dtype=dtype)
        pointsu = distort_points(points, K, distCoeff)
        assert points.shape == pointsu.shape

        new_K = torch.rand(3, 3, device=device, dtype=dtype)
        pointsu = distort_points(points, K, distCoeff, new_K)
        assert points.shape == pointsu.shape

    def test_smoke_batch(self, device, dtype):
        points = torch.rand(1, 1, 2, device=device, dtype=dtype)
        K = torch.rand(1, 3, 3, device=device, dtype=dtype)
        distCoeff = torch.rand(1, 4, device=device, dtype=dtype)
        pointsu = distort_points(points, K, distCoeff)
        assert points.shape == pointsu.shape

        new_K = torch.rand(1, 3, 3, device=device, dtype=dtype)
        pointsu = distort_points(points, K, distCoeff, new_K)
        assert points.shape == pointsu.shape

    @pytest.mark.parametrize("batch_shape", [(2, 3), (2, 1)])
    def test_tilt_multi_axis_batch(self, batch_shape, device, dtype):
        num_points = 5
        points = torch.rand(*batch_shape, num_points, 2, device=device, dtype=dtype)
        K = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3).clone()
        dist = torch.zeros(*batch_shape, 14, device=device, dtype=dtype)
        dist[..., 12] = 0.01
        dist[..., 13] = -0.02

        actual = distort_points(points, K, dist)
        expected = torch.stack(
            [distort_points(p, k, d) for p, k, d in zip(points.flatten(0, -3), K.flatten(0, -3), dist.flatten(0, -2))]
        ).reshape(*batch_shape, num_points, 2)

        assert actual.shape == (*batch_shape, num_points, 2)
        self.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "batch_size, num_points, num_distcoeff", [(1, 3, 4), (2, 4, 5), (3, 5, 8), (4, 6, 12), (5, 7, 14)]
    )
    def test_shape(self, batch_size, num_points, num_distcoeff, device, dtype):
        B, N, Ndist = batch_size, num_points, num_distcoeff

        points = torch.rand(B, N, 2, device=device, dtype=dtype)
        K = torch.rand(B, 3, 3, device=device, dtype=dtype)
        new_K = torch.rand(B, 3, 3, device=device, dtype=dtype)
        distCoeff = torch.rand(B, Ndist, device=device, dtype=dtype)

        pointsu = distort_points(points, K, distCoeff, new_K)
        assert pointsu.shape == (B, N, 2)

    def test_gradcheck(self, device):
        # ── ORIGINAL (partial): only points had requires_grad ──────────────
        # This left distCoeff, K, and new_K untested — meaning nobody had
        # verified that gradients actually flow through distortion coefficients.
        # That matters: without coefficient gradients you cannot optimise camera
        # intrinsics end-to-end via gradient descent (NeRF, bundle adjustment).
        #
        # ── FIX: enable requires_grad on ALL differentiable inputs ──────────
        points = torch.rand(1, 8, 2, device=device, dtype=torch.float64, requires_grad=True)
        K = torch.rand(1, 3, 3, device=device, dtype=torch.float64, requires_grad=True)
        new_K = torch.rand(1, 3, 3, device=device, dtype=torch.float64, requires_grad=True)
        distCoeff = torch.rand(1, 4, device=device, dtype=torch.float64, requires_grad=True)

        assert self.gradcheck(distort_points, (points, K, distCoeff, new_K), raise_exception=True, fast_mode=True)

    def test_gradcheck_distcoeff_only(self, device):
        """Gradient flows through distortion coefficients independently.

        This is the critical use-case test: optimising distCoeff via gradient
        descent (e.g. camera calibration refinement during NeRF training) requires
        that d(output)/d(distCoeff) is non-zero and correctly computed.

        We fix points and K, and only differentiate through distCoeff — isolating
        the coefficient gradient path from the point gradient path.
        """
        points = torch.rand(1, 8, 2, device=device, dtype=torch.float64)
        K = torch.rand(1, 3, 3, device=device, dtype=torch.float64)
        new_K = torch.rand(1, 3, 3, device=device, dtype=torch.float64)
        distCoeff = torch.rand(1, 4, device=device, dtype=torch.float64, requires_grad=True)

        assert self.gradcheck(distort_points, (points, K, distCoeff, new_K), raise_exception=True, fast_mode=True)

    def test_gradcheck_K_only(self, device):
        """Gradient flows through the camera intrinsic matrix K independently.

        Verifies that d(output)/d(K) is correctly computed, which is required
        for joint optimisation of intrinsics and distortion parameters.
        """
        points = torch.rand(1, 8, 2, device=device, dtype=torch.float64)
        K = torch.rand(1, 3, 3, device=device, dtype=torch.float64, requires_grad=True)
        new_K = torch.rand(1, 3, 3, device=device, dtype=torch.float64)
        distCoeff = torch.rand(1, 4, device=device, dtype=torch.float64)

        assert self.gradcheck(distort_points, (points, K, distCoeff, new_K), raise_exception=True, fast_mode=True)

    def test_convention_accepts_4_5_8_12_14_coefficients_and_rejects_6(self, device, dtype):
        # OpenCV's (k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, taux, tauy]]]]): only the prefix lengths
        # 4, 5, 8, 12 and 14 are accepted, and a shorter vector is zero-padded to 14 internally.
        points = torch.tensor([[[54.0, 53.0], [-16.0, 23.0]]], device=device, dtype=dtype)
        K = _k_asymmetric(device, dtype)
        for n in (4, 5, 8, 12, 14):
            assert distort_points(points, K, torch.zeros(1, n, device=device, dtype=dtype)).shape == (1, 2, 2)
        for n in (3, 6):
            with pytest.raises(ValueError, match="Invalid number of distortion coefficients"):
                distort_points(points, K, torch.zeros(1, n, device=device, dtype=dtype))
        short = torch.tensor([[0.1, 0.01, 0.001, 0.001]], device=device, dtype=dtype)
        padded = torch.cat([short, torch.zeros(1, 10, device=device, dtype=dtype)], -1)
        assert not torch.allclose(distort_points(points, K, short).float(), points.float())
        assert torch.equal(distort_points(points, K, short), distort_points(points, K, padded))

    def test_exception_rejects_points_whose_trailing_size_is_not_2(
        self, device: torch.device, dtype: torch.dtype
    ) -> None:
        # The points must be (*, N, 2), as in undistort_points: a third column used to be dropped silently
        # and an unbatched (2,) point used to come back as (1, 2).
        from kornia.core.exceptions import ShapeError

        K = torch.eye(3, device=device, dtype=dtype)
        dist = torch.zeros(4, device=device, dtype=dtype)
        for shape in ((5, 3), (1, 5, 3), (5, 1), (2,)):
            points = torch.rand(shape, device=device, dtype=dtype)
            with pytest.raises(ShapeError):
                distort_points(points, K, dist)
        assert distort_points(torch.rand(5, 2, device=device, dtype=dtype), K, dist).shape == (5, 2)

    def test_convention_zero_coefficients_are_a_no_op_at_dtype_tolerance(self, device, dtype):
        # With every coefficient zero, distort_points normalizes with new_K (= K here) and denormalizes with K,
        # so it is a no-op to roundoff. The points sit half a focal length off the principal point.
        points = torch.tensor([[[54.3, 53.7], [-16.1, 23.9]]], device=device, dtype=dtype)
        K = _k_asymmetric(device, dtype)
        self.assert_close(distort_points(points, K, torch.zeros(1, 4, device=device, dtype=dtype)), points)

    def test_convention_new_K_normalizes_and_K_denormalizes(self, device, dtype):
        # new_K maps the incoming pixel to the normalized z = 1 plane and K maps it back to pixels. Every
        # intrinsic is distinct, so swapping the arguments or fx with fy changes the literal: (10, 10) normalizes
        # to ((10-2)/5, (10-4)/7) = (1.6, 6/7) and denormalizes to (2*1.6+1, 3*6/7+1) = (4.2, 3.571428...).
        K = torch.tensor([[[2.0, 0.0, 1.0], [0.0, 3.0, 1.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        new_K = torch.tensor([[[5.0, 0.0, 2.0], [0.0, 7.0, 4.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        zero_dist = torch.zeros(1, 4, device=device, dtype=dtype)
        points = torch.tensor([[[10.0, 10.0]]], device=device, dtype=dtype)
        self.assert_close(
            distort_points(points, K, zero_dist, new_K),
            torch.tensor([[[4.2, 3.5714285714285716]]], device=device, dtype=dtype),
        )
        self.assert_close(
            distort_points(
                torch.tensor([[[1.0, 2.0]]], device=device, dtype=dtype),
                torch.eye(3, device=device, dtype=dtype)[None],
                zero_dist,
                torch.tensor([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype),
            ),
            torch.tensor([[[0.5, 1.0]]], device=device, dtype=dtype),
        )

    def test_convention_agrees_with_distort_points_affine_on_the_same_camera(self, device, dtype):
        # Same camera, different input domains: distort_points_affine takes a normalized z = 1 point and a flat
        # [fx, fy, cx, cy]; distort_points takes a pixel, a (3, 3) K and a coefficient vector, so with
        # new_K = eye(3) it maps the normalized point to the same pixel.
        K = _k_asymmetric(device, dtype)
        zero_dist = torch.zeros(1, 4, device=device, dtype=dtype)
        expected = torch.tensor([[[54.0, 28.0]]], device=device, dtype=dtype)
        affine = distort_points_affine(
            torch.tensor([0.5, 0.25], device=device, dtype=dtype),
            torch.tensor([100.0, 100.0, 4.0, 3.0], device=device, dtype=dtype),
        )
        self.assert_close(affine.reshape(1, 1, 2), expected)
        self.assert_close(
            distort_points(
                torch.tensor([[[0.5, 0.25]]], device=device, dtype=dtype),
                K,
                zero_dist,
                torch.eye(3, device=device, dtype=dtype)[None],
            ),
            expected,
        )
        self.assert_close(distort_points(expected, K, zero_dist), expected)

    def test_convention_tilt_projection_forward_is_pz_times_r_4276(self, device, dtype):
        # OpenCV's tilt projection is Pz @ R (distortion_model.hpp); zero angles give the identity.
        zero = torch.zeros(1, 1, device=device, dtype=dtype)
        self.assert_close(tilt_projection(zero, zero), torch.eye(3, device=device, dtype=dtype)[None])
        r, p_z = _pz_r(0.1, 0.2, device, dtype)
        taux = torch.tensor([[0.1]], device=device, dtype=dtype)
        tauy = torch.tensor([[0.2]], device=device, dtype=dtype)
        self.assert_close(tilt_projection(taux, tauy), p_z @ r)

    def test_convention_tilt_projection_inverse_branch_inverts_pz_times_r_4276(self, device, dtype):
        # Checked against the independent Pz @ R, not only against the forward branch, so a simultaneous
        # change to both branches cannot hide a convention error.
        zero = torch.zeros(1, 1, device=device, dtype=dtype)
        identity = torch.eye(3, device=device, dtype=dtype)[None]
        self.assert_close(tilt_projection(zero, zero, True), identity)
        r, p_z = _pz_r(0.1, 0.2, device, dtype)
        taux = torch.tensor([[0.1]], device=device, dtype=dtype)
        tauy = torch.tensor([[0.2]], device=device, dtype=dtype)
        inverse = tilt_projection(taux, tauy, True)
        self.assert_close((p_z @ r) @ inverse, identity)
        self.assert_close(tilt_projection(taux, tauy) @ inverse, identity)
        wrong = (p_z @ r.transpose(-1, -2)) @ inverse
        assert (wrong - identity).abs().max().item() > 0.1

    @requires_torchscript
    def test_jit(self, device, dtype):
        # A random K has fx, fy < 1, and with random coefficients the distortion polynomial
        # overflows float16 on some draws, so eager and scripted both return nan and cannot be
        # compared (#4400). A real camera and small coefficients keep every draw finite. The
        # points span 100 px so the normalized radius reaches about 1, and k1 and k2 move the
        # output past the tolerance on most draws, and on essentially every float32/float64
        # draw; points in [0, 1) px would leave only p1 and p2 visible. new_K normalizes and K
        # denormalizes, so new_K is a distinct matrix: with K == new_K a scripted path that
        # swapped the two would return the same answer.
        points = 100 * torch.rand(1, 1, 2, device=device, dtype=dtype)
        K = _k_asymmetric(device, dtype)
        new_K = 0.9 * _k_asymmetric(device, dtype)
        distCoeff = 0.1 * torch.rand(1, 4, device=device, dtype=dtype)
        inputs = (points, K, distCoeff, new_K)

        op = distort_points
        op_jit = torch.jit.script(op)
        self.assert_close(op(*inputs), op_jit(*inputs))

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="a half-precision accuracy check")
    def test_half_precision_rounds_once(self, device, dtype):
        # f = 1000 px and 64 x 100 points over a 1280 x 720 image. Distorted in float32 and rounded once, every
        # coordinate is within half a unit in the last place (ulp) of the float64 result of the same rounded inputs,
        # plus about 2e-4 px of float32 arithmetic (1e-3 px allowed). Distorting in half precision leaves the result off
        # by up to 1.5 px in float16 and 10.5 px in bfloat16, where half an ulp is at most 0.5 px and 4 px.
        generator = torch.Generator().manual_seed(0)
        image = torch.tensor([1280.0, 720.0], dtype=torch.float64)
        points = (torch.rand(64, 100, 2, generator=generator, dtype=torch.float64) * image).to(dtype)
        K = torch.tensor([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=dtype).expand(64, 3, 3)
        dist = torch.tensor([-0.2, 0.05, 1e-3, -1e-3, 0.01], dtype=dtype).expand(64, 5)
        expected = distort_points(points.double(), K.double(), dist.double())
        actual = distort_points(points.to(device), K.to(device), dist.to(device))
        assert actual.dtype == dtype
        _, exponent = torch.frexp(expected)
        half_ulp = 0.5 * torch.finfo(dtype).eps * torch.exp2(exponent.double() - 1)
        assert ((actual.cpu().double() - expected).abs() <= half_ulp + 1e-3).all()

    def test_integer_input_returns_float32(self, device):
        # torch promotes integer pixels and intrinsics to float32 in the division, and the result is not cast back.
        points = torch.tensor([[1, 3]], device=device)
        K = torch.eye(3, dtype=torch.int64, device=device)
        new_K = torch.tensor([[2, 0, 0], [0, 2, 0], [0, 0, 1]], device=device)
        dist = torch.zeros(4, dtype=torch.int64, device=device)
        distorted = distort_points(points, K, dist, new_K)
        assert distorted.dtype == torch.float32
        # Normalized by new_K to (0.5, 1.5), undistorted by zero coefficients, and K is the identity.
        self.assert_close(distorted, torch.tensor([[0.5, 1.5]], device=device))

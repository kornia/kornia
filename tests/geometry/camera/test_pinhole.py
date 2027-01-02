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
import re
import warnings

import pytest
import torch

import kornia
from kornia.core.exceptions import TypeCheckError
from kornia.geometry.camera.pinhole import PinholeCamerasList
from kornia.geometry.camera.utils import (
    create_extrinsics_with_rotation,
    create_four_cameras,
    create_intrinsics,
    create_pinhole_camera,
)

from testing.base import BaseTester, requires_torchscript, skip_unsupported_autocast


class TestCameraFactories(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_intrinsics_principal_point_gradients(self, batch_size, device, dtype):
        cx = torch.full((batch_size,), 319.5, device=device, dtype=dtype, requires_grad=True)
        cy = torch.full((batch_size,), 239.5, device=device, dtype=dtype, requires_grad=True)
        intrinsics = create_intrinsics([500.0] * batch_size, [600.0] * batch_size, cx, cy, device, dtype)
        assert intrinsics.requires_grad
        self.assert_close(intrinsics[:, 0, 2], cx)
        self.assert_close(intrinsics[:, 1, 2], cy)
        camera = kornia.geometry.camera.PinholeCamera(
            intrinsics,
            torch.eye(4, device=device, dtype=dtype).expand(batch_size, -1, -1),
            torch.full((batch_size,), 480.0, device=device, dtype=dtype),
            torch.full((batch_size,), 640.0, device=device, dtype=dtype),
        )
        points = torch.tensor([[[1.0, 2.0, 4.0], [2.0, 1.0, 2.0]]], device=device, dtype=dtype)
        gradients = torch.autograd.grad(camera.project(points.expand(batch_size, -1, -1)).sum(), (cx, cy))
        for gradient in gradients:
            self.assert_close(gradient, torch.full_like(cx, 2.0))

    def test_intrinsics_gradcheck(self, device):
        cx = torch.tensor([319.5, 315.25], device=device, dtype=torch.float64, requires_grad=True)
        cy = torch.tensor([239.5, 241.5], device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(
            lambda cx, cy: create_intrinsics([500.0, 600.0], [550.0, 650.0], cx, cy, device, cx.dtype), (cx, cy)
        )

    def test_float_angles(self, device: torch.device, dtype: torch.dtype) -> None:
        actual = create_extrinsics_with_rotation(
            [0.0, math.pi / 2], [0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0], device, dtype
        )
        expected = torch.tensor(
            [
                [[1, 0, 0, 1], [0, 1, 0, 3], [0, 0, 1, 5], [0, 0, 0, 1]],
                [[1, 0, 0, 2], [0, 0, 1, 4], [0, -1, 0, 6], [0, 0, 0, 1]],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(actual, expected)
        assert actual.device == device
        assert actual.dtype == dtype

    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_factory(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        camera = (
            create_pinhole_camera(480, 640, device, dtype) if batch_size == 1 else create_four_cameras(device, dtype)
        )
        assert camera.batch_size == batch_size
        assert camera.intrinsics.device == device
        assert camera.intrinsics.dtype == dtype
        self.assert_close(
            camera.rotation_matrix @ camera.rotation_matrix.transpose(-1, -2),
            torch.eye(3, device=device, dtype=dtype).expand(batch_size, -1, -1),
        )

    def test_gradcheck(self, device: torch.device) -> None:
        angles = torch.tensor([0.2, -0.3, 0.4], device=device, dtype=torch.float64, requires_grad=True)

        def extrinsics(angles: torch.Tensor) -> torch.Tensor:
            return create_extrinsics_with_rotation(
                [angles[0]], [angles[1]], [angles[2]], [1.0], [2.0], [3.0], device, angles.dtype
            )

        self.gradcheck(extrinsics, (angles,))


def _k44(device, dtype, fx=100.0, fy=100.0, cx=4.0, cy=3.0):
    """Build a (1, 4, 4) intrinsics matrix in ``PinholeCamera``'s layout.

    ``cx != cy`` on purpose so a transposed reading of the matrix changes every literal below. Built from a
    nested list rather than by item assignment into ``torch.eye`` so the signs survive on ``mps``.
    """
    return torch.tensor(
        [[[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
        device=device,
        dtype=dtype,
    )


def _e44(device, dtype, tx=0.0, ty=0.0, tz=0.0):
    """Build a (1, 4, 4) extrinsics matrix with rotation ``I`` and translation ``(tx, ty, tz)``.

    An identity pose is frame-invariant, so every frame/direction pin below passes a non-zero translation.
    """
    return torch.tensor(
        [[[1.0, 0.0, 0.0, tx], [0.0, 1.0, 0.0, ty], [0.0, 0.0, 1.0, tz], [0.0, 0.0, 0.0, 1.0]]],
        device=device,
        dtype=dtype,
    )


class TestCam2Pixel(BaseTester):
    def _create_intrinsics(self, batch_size, fx, fy, cx, cy, device, dtype):
        temp = torch.eye(4, device=device, dtype=dtype)
        temp[0, 0], temp[0, 2] = fx, cx
        temp[1, 1], temp[1, 2] = fy, cy
        return temp.expand(batch_size, -1, -1)

    def _create_intrinsics_inv(self, batch_size, fx, fy, cx, cy, device, dtype):
        temp = torch.eye(4, device=device, dtype=dtype)
        temp[0, 0], temp[0, 2] = 1 / fx, -cx / fx
        temp[1, 1], temp[1, 2] = 1 / fy, -cy / fy
        return temp.expand(batch_size, -1, -1)

    def _get_samples(self, shape, low, high, device, dtype):
        """Return a tensor having the given shape and whose values are in the range [low, high)"""
        return ((high - low) * torch.rand(shape, device=device, dtype=dtype)) + low

    @pytest.mark.parametrize("batch_size", [1])
    def test_smoke(self, batch_size, device, dtype):
        H, W = 250, 500
        fx, fy = W, H
        cx, cy = W / 2, H / 2
        eps = 1e-12
        seed = 77
        low, high = -500, 500

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)

        # Setting the projection matrix to the intrinsic matrix for
        # simplicity (i.e. assuming that the RT matrix is an identity matrix)
        proj_mat = intrinsics

        torch.manual_seed(seed)
        cam_coords_src = self._get_samples((batch_size, H, W, 3), low, high, device, dtype)

        pixel_coords_dst = kornia.geometry.camera.cam2pixel(
            cam_coords_src=cam_coords_src, dst_proj_src=proj_mat, eps=eps
        )
        assert pixel_coords_dst.shape == (batch_size, H, W, 2)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_consistency(self, batch_size, device, dtype):
        H, W = 250, 500
        fx, fy = W, H
        cx, cy = W / 2, H / 2
        eps = 1e-12
        seed = 77
        # Use normalized image-plane coords so that projected pixel values stay in [0,W) x [0,H).
        # cam_x/z in [-0.5, 0.5] gives pixel_x in [cx - fx/2, cx + fx/2] = [0, W).
        low_norm, high_norm = -0.45, 0.45
        low_z, high_z = 1.0, 500.0

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        intrinsics_inv = self._create_intrinsics_inv(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)

        # Setting the projection matrix to the intrinsic matrix for
        # simplicity (i.e. assuming that the RT matrix is an identity matrix)
        proj_mat = intrinsics

        torch.manual_seed(seed)
        # Generate z first, then x,y as z * normalized_coord so pixel coords stay in image bounds
        cam_coords_z = self._get_samples((batch_size, H, W, 1), low_z, high_z, device, dtype)
        cam_coords_xy = self._get_samples((batch_size, H, W, 2), low_norm, high_norm, device, dtype) * cam_coords_z
        cam_coords_input = torch.cat([cam_coords_xy, cam_coords_z], dim=-1)

        pixel_coords_output = kornia.geometry.camera.cam2pixel(
            cam_coords_src=cam_coords_input, dst_proj_src=proj_mat, eps=eps
        )

        last_ch = torch.ones((batch_size, H, W, 1), device=device, dtype=dtype)
        pixel_coords_concat = torch.cat([pixel_coords_output, last_ch], axis=-1)

        depth = cam_coords_input[..., 2:3].permute(0, 3, 1, 2).contiguous()
        cam_coords_output = kornia.geometry.camera.pixel2cam(
            depth=depth, intrinsics_inv=intrinsics_inv, pixel_coords=pixel_coords_concat
        )

        if dtype in (torch.float16, torch.bfloat16):
            # Rounding a pixel (|u| < W = fx) to half precision moves its unprojection by up to eps / 2 * z, and the
            # unprojection rounds once more; the error therefore scales with each point's depth (up to 500).
            relative_error = (cam_coords_output - cam_coords_input) / cam_coords_input[..., 2:]
            self.assert_close(
                relative_error, torch.zeros_like(relative_error), rtol=0.0, atol=2 * torch.finfo(dtype).eps
            )
        else:
            self.assert_close(cam_coords_output, cam_coords_input, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1])
    def test_gradcheck(self, batch_size, device):
        dtype = torch.float64
        H, W = 10, 20
        fx, fy = W, H
        cx, cy = W / 2, H / 2
        eps = 1e-12
        seed = 77
        low, high = -500, 500
        atol, rtol = 1e-5, 1e-3

        # Different tolerances for the below case.
        if (device.type == "cuda") and (dtype == torch.float64):
            atol, rtol = 1e-4, 1e-2

        # If contiguous() is not called, gradcheck fails
        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype).contiguous()

        # Setting the projection matrix to the intrinsic matrix for
        # simplicity (i.e. assuming that the RT matrix is an identity matrix)
        proj_mat = intrinsics

        torch.manual_seed(seed)
        cam_coords_src = self._get_samples((batch_size, H, W, 3), low, high, device, dtype)

        self.gradcheck(kornia.geometry.camera.cam2pixel, (cam_coords_src, proj_mat, eps), atol=atol, rtol=rtol)

    def test_convention_cam2pixel_skips_the_divide_with_no_epsilon_in_it_4267(self, device, dtype):
        # #4267: cam2pixel divides by the projected z and skips the divide where abs(z) <= 1e-8, with no epsilon in
        # the denominator. dst_proj_src already contains K, so the skipped result is the undivided K X: (100, 200)
        # here, without the principal point that project_points adds after its skipped divide.
        cam_coords = torch.tensor(
            [[[[1.0, 2.0, 0.0], [1.0, 2.0, 1.0e-12], [1.0, 2.0, 4.0]]]], device=device, dtype=dtype
        )
        uv = kornia.geometry.camera.cam2pixel(cam_coords, _k44(device, dtype))
        expected = torch.tensor([[[[100.0, 200.0], [100.0, 200.0], [29.0, 53.0]]]], device=device, dtype=dtype)
        self.assert_close(uv, expected)
        nan_depth = torch.tensor([[[[1.0, 2.0, float("nan")]]]], device=device, dtype=dtype)
        assert torch.isnan(kornia.geometry.camera.cam2pixel(nan_depth, _k44(device, dtype))).all()

    def test_convention_cam2pixel_divides_without_bias_above_the_threshold_4267(self, device, dtype):
        # Just above the threshold the divide is exact: z = 1e-7 gives 1e9 + 4, where the former x / (z + 1e-12)
        # gave about 0.99999e9.
        if dtype not in (torch.float32, torch.float64):
            pytest.skip("the 1e-5 relative bias this pins is below half-precision resolution")
        cam_coords = torch.tensor([[[[1.0, 2.0, 1.0e-7]]]], device=device, dtype=dtype)
        uv = kornia.geometry.camera.cam2pixel(cam_coords, _k44(device, dtype))
        expected = torch.tensor([[[[100.0 / 1e-7 + 4.0, 200.0 / 1e-7 + 3.0]]]], device=device, dtype=dtype)
        # an explicit rtol: the default float32 tolerance (1e-4) would accept the 1e-5 bias this pins
        self.assert_close(uv, expected, rtol=1e-6, atol=0.0)

    def test_non_default_eps_warns_and_is_ignored(self, device, dtype):
        # #4267: eps used to be added to the depth; the threshold is now the 1e-8 of project_points, and eps is
        # deprecated: a non-default value warns and changes nothing.
        cam_coords = torch.tensor([[[[1.0, 2.0, 0.0], [1.0, 2.0, 4.0]]]], device=device, dtype=dtype)
        expected = kornia.geometry.camera.cam2pixel(cam_coords, _k44(device, dtype))
        message = (
            "`eps` is deprecated since kornia 0.10.1 and ignored by `cam2pixel`: the divide is skipped where "
            "abs(z) <= 1e-8, as in `project_points`. It will be removed in a future release."
        )
        with pytest.warns(DeprecationWarning, match=re.escape(message)) as record:
            actual = kornia.geometry.camera.cam2pixel(cam_coords, _k44(device, dtype), eps=1e-6)
        # the warning names the caller's line, not kornia's
        assert [w.filename for w in record if "cam2pixel" in str(w.message)] == [__file__]
        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("eps", [None, 1e-12])
    def test_default_eps_does_not_warn(self, eps, device, dtype):
        cam_coords = torch.tensor([[[[1.0, 2.0, 0.0], [1.0, 2.0, 4.0]]]], device=device, dtype=dtype)
        kwargs = {} if eps is None else {"eps": eps}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kornia.geometry.camera.cam2pixel(cam_coords, _k44(device, dtype), **kwargs)
        assert not [w for w in caught if "cam2pixel" in str(w.message)]

    @requires_torchscript
    def test_non_default_eps_does_not_warn_when_traced(self, device, dtype):
        cam_coords = torch.tensor([[[[1.0, 2.0, 0.0], [1.0, 2.0, 4.0]]]], device=device, dtype=dtype)
        projection = _k44(device, dtype)
        # check_trace=False: the trace check reruns the function eagerly, where the warning is expected
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            traced = torch.jit.trace(
                lambda c: kornia.geometry.camera.cam2pixel(c, projection, eps=1e-6), (cam_coords,), check_trace=False
            )
        assert not [w for w in caught if "cam2pixel" in str(w.message)]
        self.assert_close(traced(cam_coords), kornia.geometry.camera.cam2pixel(cam_coords, projection))

    def test_integer_points_return_a_floating_result(self, device):
        # Only float16 and bfloat16 points are rounded back to their dtype; integer points keep the floating
        # result of the projection rather than being truncated to [0, 0].
        cam_coords = torch.tensor([[[[1, 2, 4]]]], device=device)
        uv = kornia.geometry.camera.cam2pixel(cam_coords, torch.eye(4, device=device)[None])
        assert uv.dtype == torch.float32
        self.assert_close(uv, torch.tensor([[[[0.25, 0.5]]]], device=device))

    @pytest.mark.parametrize("shape", [(), (4, 4), (3, 3), (1, 3, 3), (1, 3, 4), (1, 5, 4), (1, 1, 4, 4)])
    def test_invalid_projection_shape_4266(self, shape, device, dtype):
        cam_coords = torch.tensor([[[[1.0, 2.0, 4.0]]]], device=device, dtype=dtype)
        projection = torch.ones(shape, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Input dst_proj_src has to be in the shape of Bx4x4"):
            kornia.geometry.camera.cam2pixel(cam_coords, projection)

    @pytest.mark.parametrize("shape", [(), (3,), (1, 3), (1, 2, 3), (1, 2, 3, 2), (1, 2, 3, 4), (1, 2, 3, 1, 3)])
    def test_invalid_coordinate_shape_4266(self, shape, device, dtype):
        cam_coords = torch.ones(shape, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Input cam_coords_src has to be in the shape of BxHxWx3"):
            kornia.geometry.camera.cam2pixel(cam_coords, _k44(device, dtype))


class TestPixel2Cam(BaseTester):
    @pytest.mark.parametrize("shape", [(), (3,), (1, 3), (1, 2, 3), (1, 2, 3, 2), (1, 2, 3, 4), (1, 2, 3, 1, 3)])
    def test_invalid_coordinate_shape_4266(self, shape, device, dtype):
        depth = torch.ones(1, 1, 2, 3, device=device, dtype=dtype)
        pixel_coords = torch.ones(shape, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Input pixel_coords has to be in the shape of BxHxWx3") as exc_info:
            kornia.geometry.camera.pixel2cam(depth, _k44(device, dtype), pixel_coords)
        assert str(pixel_coords.shape) in str(exc_info.value)

    @pytest.mark.parametrize("depth_shape", [(), (2,), (2, 1, 3), (2, 2, 3, 4), (2, 3, 3, 4), (2, 1, 3, 4, 1)])
    def test_invalid_depth_shape(self, depth_shape, device, dtype):
        depth = torch.ones(depth_shape, device=device, dtype=dtype)
        intrinsics_inv = torch.eye(4, device=device, dtype=dtype).repeat(2, 1, 1)
        pixel_coords = torch.ones(2, 3, 4, 3, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="Input depth has to be in the shape of Bx1xHxW"):
            kornia.geometry.camera.pixel2cam(depth, intrinsics_inv, pixel_coords)

    def _create_intrinsics(self, batch_size, fx, fy, cx, cy, device, dtype):
        temp = torch.eye(4, device=device, dtype=dtype)
        temp[0, 0], temp[0, 2] = fx, cx
        temp[1, 1], temp[1, 2] = fy, cy
        return temp.expand(batch_size, -1, -1)

    def _create_intrinsics_inv(self, batch_size, fx, fy, cx, cy, device, dtype):
        temp = torch.eye(4, device=device, dtype=dtype)
        temp[0, 0], temp[0, 2] = 1 / fx, -cx / fx
        temp[1, 1], temp[1, 2] = 1 / fy, -cy / fy
        return temp.expand(batch_size, -1, -1)

    def _get_samples(self, shape, low, high, device, dtype):
        """Return a tensor having the given shape and whose values are in the range [low, high)"""
        return ((high - low) * torch.rand(shape, device=device, dtype=dtype)) + low

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_smoke(self, batch_size, device, dtype):
        H, W = 250, 500
        fx, fy = W, H
        cx, cy = W / 2, H / 2
        seed = 77
        low_1, high_1 = -500, 500
        low_2, high_2 = -(max(W, H) * 3), (max(W, H) * 3)

        torch.manual_seed(seed)
        depth = self._get_samples((batch_size, 1, H, W), low_1, high_1, device, dtype)
        pixel_coords = self._get_samples((batch_size, H, W, 2), low_2, high_2, device, dtype)

        last_ch = torch.ones((batch_size, H, W, 1), device=device, dtype=dtype)
        pixel_coords_input = torch.cat([pixel_coords, last_ch], axis=-1)

        intrinsics_inv = self._create_intrinsics_inv(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)

        output = kornia.geometry.camera.pixel2cam(
            depth=depth, intrinsics_inv=intrinsics_inv, pixel_coords=pixel_coords_input
        )

        assert output.shape == (batch_size, H, W, 3)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_consistency(self, batch_size, device, dtype):
        H, W = 250, 500
        fx, fy = W, H
        cx, cy = W / 2, H / 2
        eps = 1e-12
        seed = 77
        # Depth must be positive and bounded away from zero to avoid 1/z blow-up.
        # Pixel coords restricted to image bounds [0,W) x [0,H) to avoid TF32 precision issues
        # from large coordinate values in matrix multiplication.
        low_1, high_1 = 1.0, 500.0
        low_2x, high_2x = 0.0, float(W)
        low_2y, high_2y = 0.0, float(H)

        torch.manual_seed(seed)
        depth = self._get_samples((batch_size, 1, H, W), low_1, high_1, device, dtype)
        pixel_coords_x = self._get_samples((batch_size, H, W, 1), low_2x, high_2x, device, dtype)
        pixel_coords_y = self._get_samples((batch_size, H, W, 1), low_2y, high_2y, device, dtype)
        pixel_coords = torch.cat([pixel_coords_x, pixel_coords_y], dim=-1)

        last_ch = torch.ones((batch_size, H, W, 1), device=device, dtype=dtype)
        pixel_coords_input = torch.cat([pixel_coords, last_ch], axis=-1)

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        intrinsics_inv = self._create_intrinsics_inv(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)

        cam_coords = kornia.geometry.camera.pixel2cam(
            depth=depth, intrinsics_inv=intrinsics_inv, pixel_coords=pixel_coords_input
        )

        # Setting the projection matrix to the intrinsic matrix for
        # simplicity (i.e. assuming that the RT matrix is an identity matrix)
        proj_mat = intrinsics
        pixel_coords_output = kornia.geometry.camera.cam2pixel(
            cam_coords_src=cam_coords, dst_proj_src=proj_mat, eps=eps
        )
        pixel_coords_concat = torch.cat([pixel_coords_output, last_ch], axis=-1)

        if dtype in (torch.float16, torch.bfloat16):
            # The camera point rounds by eps / 2 relative, which moves the pixel by up to eps / 2 * |u - cx|
            # <= eps / 2 * W / 2, and the pixel itself rounds by up to eps / 2 * W.
            self.assert_close(pixel_coords_concat, pixel_coords_input, atol=torch.finfo(dtype).eps * W, rtol=0.0)
        else:
            self.assert_close(pixel_coords_concat, pixel_coords_input, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1])
    @pytest.mark.slow
    def test_gradcheck(self, batch_size, device):
        dtype = torch.float64
        H, W = 10, 20
        fx, fy = W, H
        cx, cy = W / 2, H / 2
        seed = 77
        low_1, high_1 = -500, 500
        low_2, high_2 = -(max(W, H) * 3), (max(W, H) * 3)

        torch.manual_seed(seed)
        depth = self._get_samples((batch_size, 1, H, W), low_1, high_1, device, dtype)
        pixel_coords = self._get_samples((batch_size, H, W, 2), low_2, high_2, device, dtype)

        last_ch = torch.ones((batch_size, H, W, 1), device=device, dtype=dtype)
        pixel_coords_input = torch.cat([pixel_coords, last_ch], axis=-1)

        # If contiguous() is not called, gradcheck fails
        intrinsics_inv = self._create_intrinsics_inv(
            batch_size, fx, fy, cx, cy, device=device, dtype=dtype
        ).contiguous()

        self.gradcheck(kornia.geometry.camera.pixel2cam, (depth, intrinsics_inv, pixel_coords_input), fast_mode=False)

    @pytest.mark.parametrize(
        "intrinsics_shape",
        [(), (4,), (4, 4), (1, 4, 4, 1), (1, 3, 3), (1, 2, 2), (1, 5, 5), (1, 3, 4), (1, 4, 3), (1, 5, 4)],
    )
    def test_invalid_intrinsics_shape_4266(self, intrinsics_shape, device, dtype):
        # A rank-only guard lets non-square matrices return the wrong number of coordinate components.
        depth = torch.ones(1, 1, 2, 3, device=device, dtype=dtype)
        pixel_coords = torch.ones(1, 2, 3, 3, device=device, dtype=dtype)
        intrinsics_inv = torch.ones(intrinsics_shape, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="Input intrinsics_inv has to be in the shape of Bx4x4") as exc_info:
            kornia.geometry.camera.pixel2cam(depth, intrinsics_inv, pixel_coords)

        assert str(intrinsics_inv.shape) in str(exc_info.value)

    @pytest.mark.parametrize("intrinsics_batch, points_batch", [(1, 1), (2, 2), (1, 2)])
    def test_intrinsics_batch_broadcast(self, intrinsics_batch, points_batch, device, dtype):
        # fx=2, fy=4, cx=4, cy=3: pixel (6, 11) at depth 2 maps to camera point (2, 4, 2).
        intrinsics_inv = torch.tensor(
            [[[0.5, 0.0, -2.0, 0.0], [0.0, 0.25, -0.75, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        ).expand(intrinsics_batch, -1, -1)
        depth = torch.full((points_batch, 1, 1, 1), 2.0, device=device, dtype=dtype)
        pixel_coords = torch.tensor([[[[6.0, 11.0, 1.0]]]], device=device, dtype=dtype).expand(points_batch, -1, -1, -1)

        actual = kornia.geometry.camera.pixel2cam(depth, intrinsics_inv, pixel_coords)

        expected = torch.tensor([[[[2.0, 4.0, 2.0]]]], device=device, dtype=dtype).expand(points_batch, -1, -1, -1)
        self.assert_close(actual, expected)

    def test_convention_pixel2cam_rejects_multi_channel_depth_4266(self, device, dtype):
        # Regression pin for kornia#4266: multi-channel depth must be rejected instead of scaling
        # each camera coordinate by a different channel. Single-channel depth scales the whole ray.
        # An exact inverse of fx = fy = 1, cx = 4, cy = 3, so every literal below is exact in every dtype.
        intrinsics_inv = torch.tensor(
            [[[1.0, 0.0, -4.0, 0.0], [0.0, 1.0, -3.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        # (1, H = 3, W = 4, 3) grid of (u, v, 1): u = 5 + col, v = 5 + row, so the camera point is
        # (1 + col, 2 + row, 1).
        pixel_coords = torch.tensor(
            [
                [
                    [[5.0, 5.0, 1.0], [6.0, 5.0, 1.0], [7.0, 5.0, 1.0], [8.0, 5.0, 1.0]],
                    [[5.0, 6.0, 1.0], [6.0, 6.0, 1.0], [7.0, 6.0, 1.0], [8.0, 6.0, 1.0]],
                    [[5.0, 7.0, 1.0], [6.0, 7.0, 1.0], [7.0, 7.0, 1.0], [8.0, 7.0, 1.0]],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        depth_3ch = torch.tensor([2.0, 3.0, 5.0], device=device, dtype=dtype).reshape(1, 3, 1, 1).expand(1, 3, 3, 4)
        with pytest.raises(ValueError, match="Input depth has to be in the shape of Bx1xHxW"):
            kornia.geometry.camera.pixel2cam(depth_3ch.contiguous(), intrinsics_inv, pixel_coords)
        depth_1ch = torch.full((1, 1, 3, 4), 2.0, device=device, dtype=dtype)
        out_1ch = kornia.geometry.camera.pixel2cam(depth_1ch, intrinsics_inv, pixel_coords)
        self.assert_close(
            out_1ch[0, 2, 3], torch.tensor([8.0, 8.0, 2.0], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )
        depth_2ch = torch.tensor([2.0, 3.0], device=device, dtype=dtype).reshape(1, 2, 1, 1).expand(1, 2, 3, 4)
        with pytest.raises(ValueError, match="Input depth has to be in the shape of Bx1xHxW"):
            kornia.geometry.camera.pixel2cam(depth_2ch.contiguous(), intrinsics_inv, pixel_coords)


class TestPinholeCamera(BaseTester):
    def _create_intrinsics(self, batch_size, fx, fy, cx, cy, device, dtype):
        intrinsics = torch.eye(4, device=device, dtype=dtype)
        intrinsics[..., 0, 0] = fx
        intrinsics[..., 1, 1] = fy
        intrinsics[..., 0, 2] = cx
        intrinsics[..., 1, 2] = cy
        return intrinsics.expand(batch_size, -1, -1)

    def _create_extrinsics(self, batch_size, tx, ty, tz, device, dtype):
        extrinsics = torch.eye(4, device=device, dtype=dtype)
        extrinsics[..., 0, -1] = tx
        extrinsics[..., 1, -1] = ty
        extrinsics[..., 2, -1] = tz
        return extrinsics.expand(batch_size, -1, -1)

    def _create_extrinsics_with_rotation(self, batch_size, alpha, beta, gamma, tx, ty, tz, device, dtype):
        Rx = torch.eye(3, device=device, dtype=dtype)
        Rx[1, 1] = math.cos(alpha)
        Rx[1, 2] = math.sin(alpha)
        Rx[2, 1] = -Rx[1, 2]
        Rx[2, 2] = Rx[1, 1]

        Ry = torch.eye(3, device=device, dtype=dtype)
        Ry[0, 0] = math.cos(beta)
        Ry[0, 2] = -math.sin(beta)
        Ry[2, 0] = -Ry[0, 2]
        Ry[2, 2] = Ry[0, 0]

        Rz = torch.eye(3, device=device, dtype=dtype)
        Rz[0, 0] = math.cos(gamma)
        Rz[0, 1] = math.sin(gamma)
        Rz[1, 0] = -Rz[0, 1]
        Rz[1, 1] = Rz[0, 0]

        Ryz = torch.matmul(Ry, Rz)
        R = torch.matmul(Rx, Ryz)

        extrinsics = torch.eye(4, device=device, dtype=dtype)
        extrinsics[..., 0, -1] = tx
        extrinsics[..., 1, -1] = ty
        extrinsics[..., 2, -1] = tz
        extrinsics[:3, :3] = R

        return extrinsics.expand(batch_size, -1, -1)

    def test_smoke(self, device, dtype):
        intrinsics = torch.eye(4, device=device, dtype=dtype)[None]
        extrinsics = torch.eye(4, device=device, dtype=dtype)[None]
        height = torch.ones(1, device=device, dtype=dtype)
        width = torch.ones(1, device=device, dtype=dtype)
        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)
        assert isinstance(pinhole, kornia.geometry.camera.PinholeCamera)

    def test_pinhole_camera_attributes(self, device, dtype):
        batch_size = 1
        height, width = 4, 6
        fx, fy, cx, cy = 1, 2, width / 2, height / 2
        tx, ty, tz = 1, 2, 3

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics(batch_size, tx, ty, tz, device=device, dtype=dtype)
        height = torch.ones(batch_size, device=device, dtype=dtype) * height
        width = torch.ones(batch_size, device=device, dtype=dtype) * width

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)

        assert pinhole.batch_size == batch_size
        assert pinhole.fx.item() == fx
        assert pinhole.fy.item() == fy
        assert pinhole.cx.item() == cx
        assert pinhole.cy.item() == cy
        assert pinhole.tx.item() == tx
        assert pinhole.ty.item() == ty
        assert pinhole.tz.item() == tz
        assert pinhole.height.item() == height
        assert pinhole.width.item() == width
        assert pinhole.rt_matrix.shape == (batch_size, 3, 4)
        assert pinhole.camera_matrix.shape == (batch_size, 3, 3)
        assert pinhole.rotation_matrix.shape == (batch_size, 3, 3)
        assert pinhole.translation_vector.shape == (batch_size, 3, 1)

    def test_pinhole_camera_translation_setters(self, device, dtype):
        batch_size = 1
        height, width = 4, 6
        fx, fy, cx, cy = 1, 2, width / 2, height / 2
        tx, ty, tz = 1, 2, 3

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics(batch_size, tx, ty, tz, device=device, dtype=dtype)
        height = torch.ones(batch_size, device=device, dtype=dtype) * height
        width = torch.ones(batch_size, device=device, dtype=dtype) * width

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)

        assert pinhole.tx.item() == tx
        assert pinhole.ty.item() == ty
        assert pinhole.tz.item() == tz

        # add offset
        pinhole.tx += 3.0
        pinhole.ty += 2.0
        pinhole.tz += 1.0

        assert pinhole.tx.item() == tx + 3.0
        assert pinhole.ty.item() == ty + 2.0
        assert pinhole.tz.item() == tz + 1.0

        # set to zero
        pinhole.tx = 0.0
        pinhole.ty = 0.0
        pinhole.tz = 0.0

        assert pinhole.tx.item() == 0.0
        assert pinhole.ty.item() == 0.0
        assert pinhole.tz.item() == 0.0

    def test_pinhole_camera_attributes_batch2(self, device, dtype):
        batch_size = 2
        height, width = 4, 6
        fx, fy, cx, cy = 1, 2, width / 2, height / 2
        tx, ty, tz = 1, 2, 3

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics(batch_size, tx, ty, tz, device=device, dtype=dtype)
        height = torch.ones(batch_size, device=device, dtype=dtype) * height
        width = torch.ones(batch_size, device=device, dtype=dtype) * width

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)

        assert pinhole.batch_size == batch_size
        assert pinhole.fx.shape[0] == batch_size
        assert pinhole.fy.shape[0] == batch_size
        assert pinhole.cx.shape[0] == batch_size
        assert pinhole.cy.shape[0] == batch_size
        assert pinhole.tx.shape[0] == batch_size
        assert pinhole.ty.shape[0] == batch_size
        assert pinhole.tz.shape[0] == batch_size
        assert pinhole.height.shape[0] == batch_size
        assert pinhole.width.shape[0] == batch_size
        assert pinhole.rt_matrix.shape == (batch_size, 3, 4)
        assert pinhole.camera_matrix.shape == (batch_size, 3, 3)
        assert pinhole.rotation_matrix.shape == (batch_size, 3, 3)
        assert pinhole.translation_vector.shape == (batch_size, 3, 1)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_from_parameters(self, batch_size, device, dtype):
        height, width = 6, 8
        fx = torch.arange(1, batch_size + 1, device=device, dtype=dtype) * 100.0
        fy = fx / 2.0
        cx = torch.full((batch_size,), width / 2, device=device, dtype=dtype)
        cy = torch.full((batch_size,), height / 2, device=device, dtype=dtype)
        tx = torch.arange(batch_size, device=device, dtype=dtype)
        ty, tz = tx + 1.0, tx + 2.0

        pinhole = kornia.geometry.camera.PinholeCamera.from_parameters(
            fx, fy, cx, cy, height, width, tx, ty, tz, batch_size, device=device, dtype=dtype
        )

        assert pinhole.batch_size == batch_size
        # ``height`` and ``width`` are broadcast over the whole batch, like every other parameter
        self.assert_close(pinhole.height, torch.full((batch_size,), float(height), device=device, dtype=dtype))
        self.assert_close(pinhole.width, torch.full((batch_size,), float(width), device=device, dtype=dtype))
        self.assert_close(pinhole.fx, fx)
        self.assert_close(pinhole.fy, fy)
        self.assert_close(pinhole.cx, cx)
        self.assert_close(pinhole.cy, cy)
        self.assert_close(pinhole.tx, tx)
        self.assert_close(pinhole.ty, ty)
        self.assert_close(pinhole.tz, tz)

    def test_pinhole_camera_scale(self, device, dtype):
        batch_size = 2
        height, width = 4, 6
        fx, fy, cx, cy = 1, 2, width / 2, height / 2
        tx, ty, tz = 1, 2, 3
        scale_val = 2.0

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics(batch_size, tx, ty, tz, device=device, dtype=dtype)
        height = torch.ones(batch_size, device=device, dtype=dtype) * height
        width = torch.ones(batch_size, device=device, dtype=dtype) * width
        scale_factor = torch.ones(batch_size, device=device, dtype=dtype) * scale_val

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)
        pinhole_scale = pinhole.scale(scale_factor)

        self.assert_close(
            pinhole_scale.intrinsics[..., 0, 0], pinhole.intrinsics[..., 0, 0] * scale_val, atol=1e-4, rtol=1e-4
        )  # fx
        self.assert_close(
            pinhole_scale.intrinsics[..., 1, 1], pinhole.intrinsics[..., 1, 1] * scale_val, atol=1e-4, rtol=1e-4
        )  # fy
        self.assert_close(
            pinhole_scale.intrinsics[..., 0, 2], pinhole.intrinsics[..., 0, 2] * scale_val, atol=1e-4, rtol=1e-4
        )  # cx
        self.assert_close(
            pinhole_scale.intrinsics[..., 1, 2], pinhole.intrinsics[..., 1, 2] * scale_val, atol=1e-4, rtol=1e-4
        )  # cy
        self.assert_close(pinhole_scale.height, pinhole.height * scale_val, atol=1e-4, rtol=1e-4)
        self.assert_close(pinhole_scale.width, pinhole.width * scale_val, atol=1e-4, rtol=1e-4)

    def test_pinhole_camera_scale_does_not_alias_the_source(self, device, dtype):
        """scale() returns a new camera, so writing to it must not reach the source.

        Regression for the former extrinsics alias between the returned camera and the source.
        """
        batch_size = 2
        height, width = 4, 6
        intrinsics = self._create_intrinsics(batch_size, 1, 2, width / 2, height / 2, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics(batch_size, 1, 2, 3, device=device, dtype=dtype)
        height_t = torch.ones(batch_size, device=device, dtype=dtype) * height
        width_t = torch.ones(batch_size, device=device, dtype=dtype) * width
        scale_factor = torch.ones(batch_size, device=device, dtype=dtype) * 2.0

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics.clone(), extrinsics.clone(), height_t, width_t)
        tx_before = pinhole.tx.clone()

        pinhole_scale = pinhole.scale(scale_factor)
        assert pinhole_scale.extrinsics is not pinhole.extrinsics
        assert pinhole_scale.extrinsics.data_ptr() != pinhole.extrinsics.data_ptr()

        pinhole_scale.tx = 7.0
        self.assert_close(pinhole.tx, tx_before)

    def test_pinhole_camera_scale_inplace(self, device, dtype):
        batch_size = 2
        height, width = 4, 6
        fx, fy, cx, cy = 1, 2, width / 2, height / 2
        tx, ty, tz = 1, 2, 3
        scale_val = 2.0

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics(batch_size, tx, ty, tz, device=device, dtype=dtype)
        height = torch.ones(batch_size, device=device, dtype=dtype) * height
        width = torch.ones(batch_size, device=device, dtype=dtype) * width
        scale_factor = torch.ones(batch_size, device=device, dtype=dtype) * scale_val

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)
        pinhole_scale = pinhole.clone()
        pinhole_scale.scale_(scale_factor)

        self.assert_close(
            pinhole_scale.intrinsics[..., 0, 0], pinhole.intrinsics[..., 0, 0] * scale_val, atol=1e-4, rtol=1e-4
        )  # fx
        self.assert_close(
            pinhole_scale.intrinsics[..., 1, 1], pinhole.intrinsics[..., 1, 1] * scale_val, atol=1e-4, rtol=1e-4
        )  # fy
        self.assert_close(
            pinhole_scale.intrinsics[..., 0, 2], pinhole.intrinsics[..., 0, 2] * scale_val, atol=1e-4, rtol=1e-4
        )  # cx
        self.assert_close(
            pinhole_scale.intrinsics[..., 1, 2], pinhole.intrinsics[..., 1, 2] * scale_val, atol=1e-4, rtol=1e-4
        )  # cy
        self.assert_close(pinhole_scale.height, pinhole.height * scale_val, atol=1e-4, rtol=1e-4)
        self.assert_close(pinhole_scale.width, pinhole.width * scale_val, atol=1e-4, rtol=1e-4)

    def test_pinhole_camera_project_and_unproject(self, device, dtype):
        batch_size = 5
        n = 2  # Point per batch
        height, width = 4, 6
        fx, fy, cx, cy = 1, 2, width / 2, height / 2
        alpha, beta, gamma = 0.0, 0.0, 0.4
        tx, ty, tz = 0, 0, 3

        intrinsics = self._create_intrinsics(batch_size, fx, fy, cx, cy, device=device, dtype=dtype)
        extrinsics = self._create_extrinsics_with_rotation(
            batch_size, alpha, beta, gamma, tx, ty, tz, device=device, dtype=dtype
        )

        height = torch.ones(batch_size, device=device, dtype=dtype) * height
        width = torch.ones(batch_size, device=device, dtype=dtype) * width

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)

        point_3d = torch.rand((batch_size, n, 3), device=device, dtype=dtype)

        depth = point_3d[..., -1:] + tz

        point_2d = pinhole.project(point_3d)
        point_3d_hat = pinhole.unproject(point_2d, depth)
        if dtype in (torch.float16, torch.bfloat16):
            # The pixels (|u| <= 4) round by up to eps / 2 * 4, and unprojecting scales that by depth / fx <= 4 / 1:
            # 8 eps, plus the roundings of the camera matrices and the depth.
            self.assert_close(point_3d, point_3d_hat, atol=16 * torch.finfo(dtype).eps, rtol=0.0)
        else:
            self.assert_close(point_3d, point_3d_hat, atol=1e-4, rtol=1e-4)

    def test_pinhole_camera_device(self, device, dtype):
        batch_size = 5
        intrinsics = torch.rand((batch_size, 4, 4), device=device, dtype=dtype)
        extrinsics = torch.rand((batch_size, 4, 4), device=device, dtype=dtype)
        height = torch.randint(low=5, high=9, size=(batch_size,), device=device)
        width = torch.randint(low=5, high=9, size=(batch_size,), device=device)

        pinhole = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)
        assert pinhole.device() == intrinsics.device

    def test_convention_extrinsics_are_world_to_camera(self, device, dtype):
        # project() computes K (R X + t): the extrinsics map world points into the camera frame (OpenCV / COLMAP).
        # With R = I, t = (1, 0, 0), the world point (1, 2, 4) is (2, 2, 4) in the camera and projects to
        # (100*2/4 + 4, 100*2/4 + 3) = (54, 53); a camera-to-world reading gives (4, 53).
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype, tx=1.0),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        uv = cam.project(torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype))
        self.assert_close(uv, torch.tensor([[54.0, 53.0]], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_convention_unproject_returns_the_world_point(self, device, dtype):
        # unproject(uv, depth) returns the world point (inverse of K @ E), with depth the camera-frame z. With the
        # tx = 1 extrinsics above, a camera-frame result (2, 2, 4) fails.
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype, tx=1.0),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        X = torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype)
        back = cam.unproject(cam.project(X), torch.tensor([[4.0]], device=device, dtype=dtype))
        self.assert_close(back, X)

    def test_convention_clone_is_a_deep_copy(self, device, dtype):
        # clone() returns a camera with independent storage; mutating the clone leaves the source untouched.
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype, tx=2.0),
            torch.tensor([6.0], device=device, dtype=dtype),
            torch.tensor([8.0], device=device, dtype=dtype),
        )
        cloned = cam.clone()
        assert cloned is not cam
        assert cloned.intrinsics is not cam.intrinsics
        assert cloned.extrinsics is not cam.extrinsics
        assert cloned.intrinsics.data_ptr() != cam.intrinsics.data_ptr()
        assert cloned.extrinsics.data_ptr() != cam.extrinsics.data_ptr()
        cloned.tx = torch.tensor([9.0], device=device, dtype=dtype)
        self.assert_close(cam.tx, torch.tensor([2.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(cloned.tx, torch.tensor([9.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_convention_intrinsics_inverse_inverts_intrinsics(self, device, dtype):
        # For homogeneous intrinsics, intrinsics_inverse() also inverts the full 4x4 matrix,
        # checked on an asymmetric fx = 100, fy = 50, cx = 4, cy = 3.
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype, fy=50.0),
            _e44(device, dtype, tx=1.0),
            torch.tensor([6.0], device=device, dtype=dtype),
            torch.tensor([8.0], device=device, dtype=dtype),
        )
        product = cam.intrinsics_inverse() @ cam.intrinsics
        self.assert_close(product, torch.eye(4, device=device, dtype=dtype)[None])

    @pytest.mark.parametrize("padding", ["zero", "homogeneous", "arbitrary"])
    def test_intrinsics_inverse_reads_3x3_block_5480(self, device, dtype, padding):
        k3 = torch.tensor(
            [[[2.0, 0.5, 2.0], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]], [[4.0, -0.5, 1.0], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        intrinsics = torch.zeros(2, 4, 4, device=device, dtype=dtype)
        intrinsics[:, :3, :3] = k3
        if padding == "homogeneous":
            intrinsics[:, 3, 3] = 1.0
        elif padding == "arbitrary":
            intrinsics[:, :3, 3] = 5.0
            intrinsics[:, 3, :] = 2.0
        cam = kornia.geometry.camera.PinholeCamera(
            intrinsics,
            _e44(device, dtype).repeat(2, 1, 1),
            torch.tensor([4, 4], device=device),
            torch.tensor([5, 5], device=device),
        )
        actual = cam.intrinsics_inverse()
        expected = torch.eye(4, device=device, dtype=dtype)[None].repeat(2, 1, 1)
        # linalg.inv requires full precision on CPU; retain native float64 for the double control.
        inverse_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        expected[:, :3, :3] = torch.linalg.inv(k3.to(inverse_dtype)).to(dtype)
        assert actual.shape == (2, 4, 4)
        assert actual.dtype == dtype
        assert actual.device == intrinsics.device
        self.assert_close(actual, expected, atol=0.0, rtol=8 * torch.finfo(dtype).eps)
        self.assert_close(actual[:, 3, :], expected[:, 3, :], atol=0.0, rtol=0.0)
        self.assert_close(actual[:, :3, 3], expected[:, :3, 3], atol=0.0, rtol=0.0)
        self.assert_close(cam.intrinsics, intrinsics, atol=0.0, rtol=0.0)

    def test_intrinsics_inverse_block_gradcheck(self, device):
        intrinsics = _k44(device, torch.float64, fx=2.0, fy=4.0)
        intrinsics[:, 3, 3] = 0.0
        intrinsics.requires_grad_()

        def inverse(k):
            return kornia.geometry.camera.PinholeCamera(
                k, _e44(device, k.dtype), torch.tensor([6], device=device), torch.tensor([8], device=device)
            ).intrinsics_inverse()

        self.gradcheck(inverse, (intrinsics,))

    def test_wart_scale_rescales_the_principal_point_by_the_half_pixel_rule_4263(self, device, dtype):
        # Wart pin for #4263: scale(s) gives cx' = s * cx (2.0 for cx = 4, s = 0.5), the half-pixel rule, while
        # kornia's integer pixel centres give cx' = s * cx + (s - 1) / 2 = 1.75. Delete when #4263 is repaired.
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype, tx=1.0),
            torch.tensor([6.0], device=device, dtype=dtype),
            torch.tensor([8.0], device=device, dtype=dtype),
        )
        scaled = cam.scale(torch.tensor([0.5], device=device, dtype=dtype))
        self.assert_close(scaled.cx, torch.tensor([2.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(scaled.cy, torch.tensor([1.5], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(scaled.fx, torch.tensor([50.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_constructor_owns_input_storage_4264(self, device, dtype):
        # Regression for kornia#4264: mutating a camera must not write through to constructor inputs.
        K = _k44(device, dtype)
        E = _e44(device, dtype, tx=1.0)
        height = torch.tensor([6.0], device=device, dtype=dtype)
        width = torch.tensor([8.0], device=device, dtype=dtype)
        K_before, E_before = K.clone(), E.clone()
        height_before, width_before = height.clone(), width.clone()
        source = kornia.geometry.camera.PinholeCamera(K, E, height, width)

        for owned, caller in (
            (source.intrinsics, K),
            (source.extrinsics, E),
            (source.height, height),
            (source.width, width),
        ):
            assert owned is not caller
            assert owned.data_ptr() != caller.data_ptr()
            assert owned.dtype == caller.dtype
            assert owned.device == caller.device
            self.assert_close(owned, caller, atol=0.0, rtol=0.0)

        source.tx = 5.0
        source.ty = 6.0
        source.tz = 7.0
        source.scale_(torch.tensor([0.5], device=device, dtype=dtype))

        self.assert_close(source.tx, torch.tensor([5.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(source.ty, torch.tensor([6.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(source.tz, torch.tensor([7.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(source.fx, torch.tensor([50.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(source.cx, torch.tensor([2.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(source.height, torch.tensor([3.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(source.width, torch.tensor([4.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

        self.assert_close(K, K_before, atol=0.0, rtol=0.0)
        self.assert_close(E, E_before, atol=0.0, rtol=0.0)
        self.assert_close(height, height_before, atol=0.0, rtol=0.0)
        self.assert_close(width, width_before, atol=0.0, rtol=0.0)

    def test_scale_inplace_promotes_integer_image_size_4265(self, device, dtype):
        # Regression for kornia#4265: the constructor accepts int64 height/width --
        # that is what the class docstring's own example builds. A floating factor now
        # promotes int64 to float in both scale() and scale_() after this repair (#4371).
        # Integer factor preserves int64. Pins the repaired contract after #4371.
        K = _k44(device, dtype)
        cam = kornia.geometry.camera.PinholeCamera(
            K,
            _e44(device, dtype, tx=1.0),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        for factor in (2, torch.tensor([2], device=device)):
            scaled = cam.scale(factor)
            assert scaled.height.dtype == scaled.width.dtype == torch.int64
            self.assert_close(scaled.height, torch.tensor([12], device=device))
            self.assert_close(scaled.width, torch.tensor([16], device=device))
            inplace = cam.clone()
            assert inplace.scale_(factor) is inplace
            self.assert_close(inplace.height, scaled.height)
            self.assert_close(inplace.width, scaled.width)
            self.assert_close(inplace.intrinsics, scaled.intrinsics)
        assert cam.scale(torch.tensor([0.5], device=device, dtype=dtype)).height.is_floating_point()
        # scale_(0.5) now promotes int64 height/width to float instead of raising (#4371).
        # Both the plain Python float (the issue's own call shape) and a tensor factor promote.
        inplace = cam.scale_(0.5)
        assert inplace is cam
        assert cam.height.is_floating_point()
        # int64 height/width * Python float 0.5 promotes to the default floating dtype
        # (e.g. float32), not necessarily the camera's intrinsics dtype. Construct the
        # expected values from the promoted tensors rather than the fixture dtype.
        self.assert_close(cam.height, cam.height.new_tensor([3.0]), atol=0.0, rtol=0.0)
        self.assert_close(cam.width, cam.width.new_tensor([4.0]), atol=0.0, rtol=0.0)
        expected_K = _k44(device, dtype)
        expected_K[:, :2, :3] *= 0.5
        self.assert_close(K, _k44(device, dtype), atol=0.0, rtol=0.0)
        self.assert_close(cam.intrinsics, expected_K, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("shape", [(4, 4), (1, 3, 3), (1, 3, 4), (1, 5, 5), (1, 2, 3, 3), (1, 1, 1, 4, 4)])
    @pytest.mark.parametrize("parameter", ["intrinsics", "extrinsics"])
    def test_invalid_parameter_shape_4266(self, shape, parameter, device, dtype):
        batch_size = shape[0]
        params = {
            "intrinsics": _k44(device, dtype).expand(batch_size, -1, -1),
            "extrinsics": _e44(device, dtype).expand(batch_size, -1, -1),
            "height": torch.full((batch_size,), 6, device=device, dtype=dtype),
            "width": torch.full((batch_size,), 8, device=device, dtype=dtype),
        }
        params[parameter] = torch.ones(shape, device=device, dtype=dtype)
        with pytest.raises(ValueError, match=f"Argument {parameter} shape must be"):
            kornia.geometry.camera.PinholeCamera(**params)

    def test_pinhole_camera_preserves_rank_four_constructor_support(self, device, dtype):
        intrinsics = _k44(device, dtype).unsqueeze(1).expand(1, 2, 4, 4).clone()
        extrinsics = _e44(device, dtype, tx=1.0).unsqueeze(1).expand(1, 2, 4, 4).clone()
        with pytest.warns(DeprecationWarning, match="deprecated since kornia 0.9.1"):
            camera = kornia.geometry.camera.PinholeCamera(
                intrinsics, extrinsics, torch.tensor([6], device=device), torch.tensor([8], device=device)
            )

        assert camera.intrinsics.shape == (1, 2, 4, 4)
        assert camera.extrinsics.shape == (1, 2, 4, 4)
        self.assert_close(camera.fx, torch.tensor([[100.0, 100.0]], device=device, dtype=dtype))
        self.assert_close(camera.fy, torch.tensor([[100.0, 100.0]], device=device, dtype=dtype))
        self.assert_close(camera.cx, torch.tensor([[4.0, 4.0]], device=device, dtype=dtype))
        self.assert_close(camera.cy, torch.tensor([[3.0, 3.0]], device=device, dtype=dtype))
        self.assert_close(camera.tx, torch.tensor([[1.0, 1.0]], device=device, dtype=dtype))
        assert camera.fx.shape == (1, 2)
        assert camera.rt_matrix.shape == (1, 2, 3, 4)
        assert camera.camera_matrix.shape == (1, 2, 3, 3)
        assert camera.rotation_matrix.shape == (1, 2, 3, 3)
        assert camera.translation_vector.shape == (1, 2, 3, 1)
        assert camera.intrinsics_inverse().shape == (1, 2, 4, 4)
        with pytest.warns(DeprecationWarning, match="deprecated since kornia 0.9.1"):
            cloned = camera.clone()
        self.assert_close(cloned.intrinsics, intrinsics)
        self.assert_close(cloned.extrinsics, extrinsics)

    def test_camera_list_preserves_rank_four_parameters(self, device, dtype):
        first = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        second = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype, fx=2.0, fy=3.0, cx=5.0, cy=6.0),
            _e44(device, dtype, tx=1.0),
            torch.tensor([7], device=device),
            torch.tensor([9], device=device),
        )
        cameras = PinholeCamerasList([first, second])
        assert cameras.intrinsics.shape == (1, 2, 4, 4)
        assert cameras.extrinsics.shape == (1, 2, 4, 4)
        assert cameras.num_cameras == 2
        original_extrinsics = cameras.extrinsics.clone()
        cloned = cameras.clone()
        assert cloned.intrinsics.shape == (1, 2, 4, 4)
        self.assert_close(cloned.intrinsics, cameras.intrinsics)
        self.assert_close(cloned.extrinsics, cameras.extrinsics)
        self.assert_close(cloned.height, cameras.height)
        self.assert_close(cloned.width, cameras.width)

        points = torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype)
        expected_projections = [
            torch.tensor([[29.0, 53.0]], device=device, dtype=dtype),
            torch.tensor([[6.0, 7.5]], device=device, dtype=dtype),
        ]
        for index, expected in enumerate(expected_projections):
            self.assert_close(cameras.get_pinhole(index).project(points), expected)
            self.assert_close(cloned.get_pinhole(index).project(points), expected)

        cloned.extrinsics[0, 0, 0, 3] = 9.0
        self.assert_close(cameras.extrinsics, original_extrinsics)

        scaled = cameras.scale(torch.tensor([2.0], device=device, dtype=dtype))
        assert scaled.intrinsics.shape == (1, 2, 4, 4)
        expected_intrinsics = torch.stack(
            [
                _k44(device, dtype, fx=200.0, fy=200.0, cx=8.0, cy=6.0),
                _k44(device, dtype, fx=4.0, fy=6.0, cx=10.0, cy=12.0),
            ],
            dim=1,
        )
        expected_extrinsics = torch.stack([_e44(device, dtype), _e44(device, dtype, tx=1.0)], dim=1)
        self.assert_close(scaled.intrinsics, expected_intrinsics)
        self.assert_close(scaled.extrinsics, expected_extrinsics)
        self.assert_close(scaled.height, torch.tensor([[12.0, 14.0]], device=device, dtype=dtype))
        self.assert_close(scaled.width, torch.tensor([[16.0, 18.0]], device=device, dtype=dtype))
        expected_scaled_projections = [
            torch.tensor([[58.0, 106.0]], device=device, dtype=dtype),
            torch.tensor([[12.0, 15.0]], device=device, dtype=dtype),
        ]
        for index, expected in enumerate(expected_scaled_projections):
            self.assert_close(scaled.get_pinhole(index).project(points), expected)

    def test_camera_list_scale_per_batch_factor_with_two_batches_and_cameras(self, device, dtype):
        first_intrinsics = _k44(device, dtype).expand(2, -1, -1).clone()
        second_intrinsics = _k44(device, dtype, fx=200.0, fy=200.0).expand(2, -1, -1).clone()
        first = kornia.geometry.camera.PinholeCamera(
            first_intrinsics,
            _e44(device, dtype).expand(2, -1, -1).clone(),
            torch.tensor([10, 20], device=device),
            torch.tensor([30, 40], device=device),
        )
        second = kornia.geometry.camera.PinholeCamera(
            second_intrinsics,
            _e44(device, dtype, tx=1.0).expand(2, -1, -1).clone(),
            torch.tensor([50, 60], device=device),
            torch.tensor([70, 80], device=device),
        )
        cameras = PinholeCamerasList([first, second])
        factor = torch.tensor([2.0, 3.0], device=device, dtype=dtype)

        scaled = cameras.scale(factor)
        expected_fx = torch.tensor([[200.0, 400.0], [300.0, 600.0]], device=device, dtype=dtype)
        expected_cx = torch.tensor([[8.0, 8.0], [12.0, 12.0]], device=device, dtype=dtype)
        expected_cy = torch.tensor([[6.0, 6.0], [9.0, 9.0]], device=device, dtype=dtype)
        expected_heights = torch.tensor([[20.0, 100.0], [60.0, 180.0]], device=device, dtype=dtype)
        expected_widths = torch.tensor([[60.0, 140.0], [120.0, 240.0]], device=device, dtype=dtype)
        self.assert_close(scaled.fx, expected_fx)
        self.assert_close(scaled.fy, expected_fx)
        self.assert_close(scaled.cx, expected_cx)
        self.assert_close(scaled.cy, expected_cy)
        self.assert_close(scaled.height, expected_heights)
        self.assert_close(scaled.width, expected_widths)
        # a (B, 1) factor broadcasts over the cameras as in scale_
        self.assert_close(cameras.scale(factor[:, None]).fx, expected_fx)

        inplace = cameras.clone()
        assert inplace.scale_(factor) is inplace
        self.assert_close(inplace.fx, expected_fx)
        self.assert_close(inplace.fy, expected_fx)
        self.assert_close(inplace.cx, expected_cx)
        self.assert_close(inplace.cy, expected_cy)
        self.assert_close(inplace.height, expected_heights)
        self.assert_close(inplace.width, expected_widths)
        self.assert_close(inplace.extrinsics, cameras.extrinsics)

    @staticmethod
    def _rank4_cameras(device, dtype, intrinsics_rank=4, extrinsics_rank=4):
        k = _k44(device, dtype)
        e = _e44(device, dtype)
        k = k[:, None].expand(1, 2, 4, 4) if intrinsics_rank == 4 else k
        e = e[:, None].expand(1, 2, 4, 4) if extrinsics_rank == 4 else e
        return k, e, torch.tensor([6], device=device), torch.tensor([8], device=device)

    @pytest.mark.parametrize("intrinsics_rank,extrinsics_rank", [(4, 3), (3, 4), (4, 4)])
    def test_rank4_parameters_are_deprecated_4266(self, intrinsics_rank, extrinsics_rank, device, dtype):
        args = self._rank4_cameras(device, dtype, intrinsics_rank, extrinsics_rank)
        with pytest.warns(DeprecationWarning, match="deprecated since kornia 0.9.1") as record:
            kornia.geometry.camera.PinholeCamera(*args)
        assert len(record) == 1
        assert record[0].filename == __file__

    def test_rank3_parameters_do_not_warn_4266(self, device, dtype):
        cam_args = (
            _k44(device, dtype),
            _e44(device, dtype),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cam = kornia.geometry.camera.PinholeCamera(*cam_args)
            cam.clone()
            cam.scale(0.5)

    def test_cameras_list_does_not_warn_4266(self, device, dtype):
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype), _e44(device, dtype), torch.tensor([6], device=device), torch.tensor([8], device=device)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PinholeCamerasList([cam, cam])

    def test_rank4_values_are_unchanged_4266(self, device, dtype):
        k, e, h, w = self._rank4_cameras(device, dtype)
        with pytest.warns(DeprecationWarning, match="deprecated since kornia 0.9.1"):
            cam = kornia.geometry.camera.PinholeCamera(k, e, h, w)
        assert cam.fx.shape == (1, 2)
        self.assert_close(cam.fx, torch.full((1, 2), 100.0, device=device, dtype=dtype))
        # A (1, 2) camera batch does not line up with a (1, 5, 3) point set (#6473).
        with pytest.raises(ValueError, match="leading batch axes of the points"):
            cam.project(torch.ones(1, 5, 3, device=device, dtype=dtype))

    @requires_torchscript
    def test_rank4_construction_does_not_warn_under_trace_4266(self, device, dtype):
        k, e, h, w = self._rank4_cameras(device, dtype)

        def build(k, e):
            return kornia.geometry.camera.PinholeCamera(k, e, h, w).intrinsics

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            torch.jit.trace(build, (k, e), check_trace=False)
        assert not [w for w in record if "deprecated since kornia" in str(w.message)]

    def test_project_and_unproject_reject_rank_one_points_4266(self, device, dtype):
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype, tx=1.0),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        point = torch.tensor([1.0, 2.0, 4.0], device=device, dtype=dtype)
        with pytest.raises(ValueError) as cam_error:
            cam.project(point)
        with pytest.raises(ValueError) as function_error:
            kornia.geometry.camera.project_points(point, _k44(device, dtype)[:, :3, :3].contiguous())
        assert (
            str(cam_error.value)
            == str(function_error.value)
            == "Input must be at least a 2D tensor. Got torch.Size([3])"
        )

        point_2d = torch.tensor([1.0, 2.0], device=device, dtype=dtype)
        with pytest.raises(ValueError, match=r"Input must be at least a 2D tensor\. Got torch\.Size\(\[2\]\)"):
            cam.unproject(point_2d, torch.tensor([4.0], device=device, dtype=dtype))

    def test_constructor_accepts_an_empty_batch_4281(self, device, dtype):
        # Regression for kornia#4281: a consistent empty camera batch is valid.
        intrinsics = torch.zeros(0, 4, 4, device=device, dtype=dtype)
        extrinsics = torch.zeros(0, 4, 4, device=device, dtype=dtype)
        height = torch.zeros(0, device=device, dtype=dtype)
        width = torch.zeros(0, device=device, dtype=dtype)

        camera = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)

        assert camera.batch_size == 0
        assert camera.intrinsics.shape == (0, 4, 4)
        assert camera.extrinsics.shape == (0, 4, 4)
        assert camera.height.shape == (0,)
        assert camera.width.shape == (0,)
        for tensor in (camera.intrinsics, camera.extrinsics, camera.height, camera.width):
            assert tensor.dtype == dtype
            assert tensor.device == device

        # Free functions on the same surface follow the same empty-in/empty-out convention.
        empty = kornia.geometry.camera.project_points(
            torch.zeros(0, 1, 3, device=device, dtype=dtype), _k44(device, dtype)[:, :3, :3].contiguous()
        )
        assert empty.shape == (0, 1, 2)

    def test_project_an_empty_batch_with_a_point_axis_4466(self, device, dtype):
        # Regression for kornia#4466: an empty camera batch projected (0, 3) points but raised
        # ZeroDivisionError on (0, N, 3), inside transform_points.
        trans = torch.eye(4, device=device, dtype=dtype).expand(0, 4, 4)
        empty = torch.zeros(0, device=device, dtype=dtype)
        camera = kornia.geometry.camera.PinholeCamera(trans, trans, empty, empty)

        assert camera.project(torch.zeros(0, 3, device=device, dtype=dtype)).shape == (0, 2)
        assert camera.project(torch.zeros(0, 1, 3, device=device, dtype=dtype)).shape == (0, 1, 2)

    def test_project_rejects_unbatched_points_on_a_camera_batch_4969(self, device, dtype):
        # kornia#4969: (B, 3) points on a batch-B camera have no batch axis, so they get transform_points'
        # batch-size ValueError, as (N, 3) with N != B does; before the fix N == B failed inside bmm.
        trans = torch.eye(4, device=device, dtype=dtype).expand(2, 4, 4)
        ones = torch.ones(2, device=device, dtype=dtype)
        camera = kornia.geometry.camera.PinholeCamera(trans, trans, ones, ones)
        points = torch.zeros(2, 1, 3, device=device, dtype=dtype)
        points[..., 2] = 1.0

        assert camera.project(points).shape == (2, 1, 2)
        with pytest.raises(ValueError, match="Input batch size must be the same"):
            camera.project(points[:, 0])

    @pytest.mark.parametrize("batch_sizes", [(1, 2, 1, 1), (0, 1, 0, 0)])
    def test_constructor_rejects_mismatched_batch_sizes_4281(self, batch_sizes, device, dtype):
        with pytest.raises(ValueError, match="Arguments shapes must match"):
            kornia.geometry.camera.PinholeCamera(
                torch.zeros(batch_sizes[0], 4, 4, device=device, dtype=dtype),
                torch.zeros(batch_sizes[1], 4, 4, device=device, dtype=dtype),
                torch.zeros(batch_sizes[2], device=device, dtype=dtype),
                torch.zeros(batch_sizes[3], device=device, dtype=dtype),
            )

    @pytest.mark.parametrize("z", [0.0, 5e-9, -5e-9, 1e-8, 4.0, -4.0])
    def test_convention_project_and_project_points_agree_at_small_depth_4267(self, device, dtype, z):
        # #4267: PinholeCamera.project and project_points apply K on the same side of the masked divide (after
        # it), so they agree at every depth, z = 0 included: (104, 203) there. The world point sits 4 units ahead
        # of the camera-frame point, so the mask is applied in the camera frame, after the extrinsics. A small nonzero
        # z would round away in z + 4, so those depths use the identity pose. The stored z decides: 1e-8 rounds to
        # just past the threshold in bfloat16, and to 0 in float16.
        offset = 0.0 if 0.0 < abs(torch.tensor(z, dtype=dtype).item()) <= 1e-8 else 4.0
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype),
            _e44(device, dtype, tz=-offset),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        K3 = _k44(device, dtype)[:, :3, :3].contiguous()
        world = torch.tensor([[1.0, 2.0, z + offset]], device=device, dtype=dtype)
        camera_frame = torch.tensor([[1.0, 2.0, z]], device=device, dtype=dtype)
        expected = kornia.geometry.camera.project_points(camera_frame, K3)
        self.assert_close(cam.project(world), expected)
        if abs(z) <= 1e-8:
            self.assert_close(expected, torch.tensor([[104.0, 203.0]], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_convention_project_nan_depth_stays_nan_4267(self, device, dtype):
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype), _e44(device, dtype), torch.tensor([6], device=device), torch.tensor([8], device=device)
        )
        assert torch.isnan(cam.project(torch.tensor([[1.0, 2.0, float("nan")]], device=device, dtype=dtype))).all()

    @pytest.mark.parametrize("entry", [None, (0, 1, 5.0), (0, 3, 7.0), (2, 2, 2.0)])
    def test_project_keeps_the_full_intrinsics_at_regular_depth_4267(self, device, dtype, entry):
        # The masked divide must not narrow project to fx, fy, cx, cy: skew and K[2, 2] still take part, exactly as
        # in the projective map (P X)[:2] / (P X)[2], P being the intrinsics' top-left 3x3 block, embedded in 4x4,
        # times the extrinsics. The stored fourth row and column take no part (#5415), so a K[0, 3] entry changes
        # nothing.
        intrinsics = _k44(device, dtype)
        if entry is not None:
            row, col, value = entry
            intrinsics[0, row, col] = value
        extrinsics = _e44(device, dtype, tx=0.1, ty=-0.2, tz=0.3)
        cam = kornia.geometry.camera.PinholeCamera(
            intrinsics, extrinsics, torch.tensor([6], device=device), torch.tensor([8], device=device)
        )
        point = torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype)
        block = torch.eye(4, device=device, dtype=dtype)[None].clone()
        block[..., :3, :3] = intrinsics[..., :3, :3]
        projective = (block @ extrinsics)[0] @ torch.tensor([1.0, 2.0, 4.0, 1.0], device=device, dtype=dtype)
        self.assert_close(cam.project(point), (projective[:2] / projective[2])[None])

    def test_project_keeps_the_fused_product_at_regular_depth_4267(self, device, dtype):
        # Only the abs(z) <= 1e-8 points change: elsewhere project is still the plain divide of (K E) X, bit for bit.
        # K (E X) rounds differently, by up to 0.5 px in float16 and 8 px in bfloat16.
        angle = torch.tensor(0.3, device=device, dtype=torch.float32)
        extrinsics = _e44(device, dtype, tx=0.1, ty=-0.2, tz=0.3)
        extrinsics[0, 0, 0] = extrinsics[0, 2, 2] = torch.cos(angle).to(dtype)
        extrinsics[0, 0, 2] = torch.sin(angle).to(dtype)
        extrinsics[0, 2, 0] = -torch.sin(angle).to(dtype)
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, dtype, fx=517.3, fy=516.5, cx=318.6, cy=255.3),
            extrinsics,
            torch.tensor([480], device=device),
            torch.tensor([640], device=device),
        )
        points = torch.linspace(-1.0, 1.0, 150, device=device, dtype=dtype).reshape(1, 50, 3)
        points = points + torch.tensor([0.0, 0.0, 3.0], device=device, dtype=dtype)
        # half precision is computed in float32 and rounded once
        work_points = points.float() if dtype in (torch.float16, torch.bfloat16) else points
        fused = kornia.geometry.linalg.transform_points(cam._projection_matrix(), work_points)
        expected = kornia.geometry.conversions.convert_points_from_homogeneous(fused).to(dtype)
        self.assert_close(cam.project(points), expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
    def test_skipped_divide_keeps_the_working_precision_in_half_4267(self, half, device):
        # The skipped divide and its principal-point term stay in float32 as well: fx * x = 2049 rounds to 2048 in
        # float16, so rounding before cx = 1 is added gives 2048 instead of 2050.
        intrinsics = _k44(device, half, fx=683.0, fy=500.0, cx=1.0, cy=240.0)
        height, width = torch.tensor([480], device=device), torch.tensor([640], device=device)
        points = torch.tensor(
            [[3.0, 2.0, 0.0], [0.3, -0.7, 0.0], [3.0, 2.0, 200.0], [40.0, -30.0, 180.0]], device=device, dtype=half
        )
        extrinsics = _e44(device, half)
        cam = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)
        wide = kornia.geometry.camera.PinholeCamera(intrinsics.float(), extrinsics.float(), height, width)
        expected = wide.project(points.float())
        assert torch.isfinite(expected).all()
        actual = cam.project(points)
        assert actual.dtype == half
        self.assert_close(actual, expected.to(half), atol=0.0, rtol=0.0)
        if half == torch.float16:
            assert actual[0].tolist() == [2050.0, 1240.0]

    @pytest.mark.parametrize("camera_batch", [(1, 2), (2, 1)])
    @pytest.mark.parametrize("points_batch", [(2, 5), (2, 2), (2, 3, 5), (2, 2, 2)])
    def test_skipped_divide_pairs_cameras_with_size_1_axes_4267(self, camera_batch, points_batch, device, dtype):
        # Each camera's principal point goes to that camera's own points, as transform_points pairs them: size-1
        # axes of the camera batch aside. With as many points as cameras a wrong pairing would not raise.
        intrinsics = torch.cat([_k44(device, dtype), _k44(device, dtype, fx=80.0, fy=60.0, cx=50.0, cy=20.0)])
        extrinsics = torch.cat([_e44(device, dtype), _e44(device, dtype)])
        height, width = torch.tensor([6, 6], device=device), torch.tensor([8, 8], device=device)
        points = torch.linspace(0.5, 3.0, 2 * 3 * 5 * 3, device=device, dtype=dtype)
        points = points[: 3 * math.prod(points_batch)].reshape(*points_batch, 3).clone()
        points[..., 0, 2] = 0.0
        expected = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width).project(points)
        cameras = camera_batch[0]
        with pytest.warns(DeprecationWarning, match="deprecated since kornia 0.9.1"):
            cam = kornia.geometry.camera.PinholeCamera(
                intrinsics.reshape(*camera_batch, 4, 4),
                extrinsics.reshape(*camera_batch, 4, 4),
                height[:cameras],
                width[:cameras],
            )
        self.assert_close(cam.project(points), expected, atol=0.0, rtol=0.0)

    def test_project_matches_a_per_camera_loop_for_rank_4_points_4267(self, device, dtype):
        # Batched cameras pair with their own points along the camera axis for (B, H, W, 3) input, a z = 0 row
        # included.
        intrinsics = torch.cat([_k44(device, dtype), _k44(device, dtype, fx=80.0, fy=60.0, cx=5.0, cy=2.0)])
        intrinsics[1, 0, 1] = 3.0
        extrinsics = torch.cat([_e44(device, dtype, 0.1, -0.2, 0.3), _e44(device, dtype, -0.3, 0.1, -1.0)])
        height, width = torch.tensor([6, 6], device=device), torch.tensor([8, 8], device=device)
        cam = kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, height, width)
        points = torch.linspace(0.5, 3.0, 2 * 3 * 5 * 3, device=device, dtype=dtype).reshape(2, 3, 5, 3)
        points[1, 0, 0] = torch.tensor([0.4, -0.7, 1.0], device=device, dtype=dtype)  # camera-frame z = 0
        out = cam.project(points)
        assert out.shape == (2, 3, 5, 2)
        for b in range(2):
            single = kornia.geometry.camera.PinholeCamera(
                intrinsics[b : b + 1], extrinsics[b : b + 1], height[b : b + 1], width[b : b + 1]
            )
            self.assert_close(out[b : b + 1], single.project(points[b : b + 1]))

    def test_project_keeps_the_point_dtype_4267(self, device):
        if device.type == "mps":
            pytest.skip("float64 is not supported on MPS")
        cam = kornia.geometry.camera.PinholeCamera(
            _k44(device, torch.float64),
            _e44(device, torch.float64),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        out = cam.project(torch.tensor([[1.0, 2.0, 4.0], [1.0, 2.0, 0.0]], device=device, dtype=torch.float32))
        assert out.dtype == torch.float32

    def test_gradcheck_project_on_both_branches_4267(self, device):
        # Finite, version-independent gradients on both sides of the masked divide (a safe-argument torch.where);
        # finite differences of 1e-10 keep each camera-frame z inside its branch.
        intrinsics = _k44(device, torch.float64)
        intrinsics[0, 0, 1] = 5.0
        intrinsics[0, 0, 3] = 7.0
        cam = kornia.geometry.camera.PinholeCamera(
            intrinsics,
            _e44(device, torch.float64, tz=-4.0),
            torch.tensor([6], device=device),
            torch.tensor([8], device=device),
        )
        points = torch.tensor(
            [[1.0, 2.0, 4.0], [1.0, 2.0, 4.0 + 5e-9], [1.0, 2.0, 4.0 - 5e-9], [1.0, 2.0, 4.0 + 3e-8], [1.0, 2.0, 4.5]],
            device=device,
            dtype=torch.float64,
        )
        self.gradcheck(cam.project, (points,), eps=1e-10)

    def test_convention_project_and_unproject_read_the_3x3_block_4771(self, device, dtype):
        # Convention pin for #4771: project and unproject both build the projection from the intrinsics'
        # top-left 3x3 block, so a 3x3 K zero-padded to 4x4 ([3, 3] = 0) round-trips exactly like its
        # homogeneous embedding. The control sets [3, 3] = 1 and changes nothing else.
        height, width = torch.tensor([6], device=device), torch.tensor([8], device=device)
        point = torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype)
        depth = torch.tensor([[4.0]], device=device, dtype=dtype)
        K = torch.zeros(1, 4, 4, device=device, dtype=dtype)
        K[:, :3, :3] = _k44(device, dtype)[:, :3, :3]
        cam = kornia.geometry.camera.PinholeCamera(K, _e44(device, dtype), height, width)
        uv = cam.project(point)
        self.assert_close(uv, torch.tensor([[29.0, 53.0]], device=device, dtype=dtype))
        control = K.clone()
        control[:, 3, 3] = 1.0
        self.assert_close(
            kornia.geometry.camera.PinholeCamera(control, _e44(device, dtype), height, width).unproject(uv, depth),
            point,
        )
        self.assert_close(cam.unproject(uv, depth), point)

        # The rest of the 4x4 is ignored too. Before #4771 was fixed, intrinsics[0, 3] = 10 shifted u by
        # 10 / z (29 -> 31.5) and intrinsics[3, 3] = 2 doubled every unprojected point.
        shifted = control.clone()
        shifted[:, 0, 3] = 10.0
        shifted[:, 3, 3] = 2.0
        shifted_cam = kornia.geometry.camera.PinholeCamera(shifted, _e44(device, dtype), height, width)
        self.assert_close(shifted_cam.project(point), uv)
        self.assert_close(shifted_cam.unproject(uv, depth), point)

    def test_convention_from_parameters_fills_every_batch_element_4279(self, device, dtype):
        # Regression pin for #4279: image size must be filled for every camera in the batch.
        cam = self._from_parameters_batch2(device, dtype)
        self.assert_close(cam.height, torch.tensor([6.0, 6.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(cam.width, torch.tensor([8.0, 8.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(cam.fx, torch.tensor([100.0, 200.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(cam.tx, torch.tensor([1.0, 2.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def _from_parameters_batch2(self, device, dtype):
        # Asymmetric per-element parameters (fx 100/200, fy 100/50, cx 4/6, cy 3/2, tx 1/2) so a pin that reads the
        # wrong batch element, or transposes fx and fy, changes the literal.
        return kornia.geometry.camera.PinholeCamera.from_parameters(
            fx=torch.tensor([100.0, 200.0], device=device, dtype=dtype),
            fy=torch.tensor([100.0, 50.0], device=device, dtype=dtype),
            cx=torch.tensor([4.0, 6.0], device=device, dtype=dtype),
            cy=torch.tensor([3.0, 2.0], device=device, dtype=dtype),
            height=6,
            width=8,
            tx=torch.tensor([1.0, 2.0], device=device, dtype=dtype),
            ty=torch.tensor([0.0, 0.0], device=device, dtype=dtype),
            tz=torch.tensor([0.0, 0.0], device=device, dtype=dtype),
            batch_size=2,
            device=device,
            dtype=dtype,
        )


class TestPinholeCameraAutocast(BaseTester):
    """A caller's autocast region does not reach the products of ``project`` and ``unproject`` (#6601)."""

    # Exact where in and out of the region run the same arithmetic on one device.

    @staticmethod
    def _camera(device, intrinsics_dtype=torch.float32, extrinsics_dtype=torch.float32):
        theta = torch.tensor(0.4363)
        intrinsics = torch.eye(4)[None]
        intrinsics[:, :3, :3] = torch.tensor([[300.0, 0.0, 128.3], [0.0, 310.0, 127.7], [0.0, 0.0, 1.0]])
        extrinsics = torch.eye(4)[None]
        extrinsics[:, :2, :2] = torch.tensor([[theta.cos(), -theta.sin()], [theta.sin(), theta.cos()]])
        extrinsics[:, :3, 3] = torch.tensor([0.3, -0.2, 1.1])
        size = torch.tensor([256.0], device=device)
        return kornia.geometry.camera.PinholeCamera(
            intrinsics.to(device=device, dtype=intrinsics_dtype),
            extrinsics.to(device=device, dtype=extrinsics_dtype),
            size,
            size,
        )

    @staticmethod
    def _points(device):
        points = torch.rand(1, 50, 3, generator=torch.Generator().manual_seed(0))
        return (points * torch.tensor([2.0, 2.0, 3.0]) + torch.tensor([-1.0, -1.0, 2.0])).to(device)

    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_project_6601(self, autocast_dtype, device):
        # Up to 1.26 px off in bfloat16 at 256 px, and still float32: transform_points' product and P = K @ E.
        skip_unsupported_autocast(device, autocast_dtype)
        camera, points = self._camera(device), self._points(device)
        expected = camera.project(points)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = camera.project(points)
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_projection_matrix_6601(self, autocast_dtype, device):
        # The guard of transform_points alone leaves this: 0.02 px in bfloat16.
        skip_unsupported_autocast(device, autocast_dtype)
        camera = self._camera(device)
        expected = camera._projection_matrix()
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = camera._projection_matrix()
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_unproject_6601(self, autocast_dtype, device):
        skip_unsupported_autocast(device, autocast_dtype)
        camera = self._camera(device)
        pixels = torch.rand(1, 50, 2, generator=torch.Generator().manual_seed(0)).to(device) * 256
        depth = torch.full((1, 50, 1), 2.5, device=device)
        expected = camera.unproject(pixels, depth)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = camera.unproject(pixels, depth)
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "intrinsics_half,extrinsics_half", [(True, False), (False, True)], ids=["half-intrinsics", "half-extrinsics"]
    )
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_mixed_dtypes_run_in_float32_in_a_region_6601(
        self, intrinsics_half, extrinsics_half, autocast_dtype, device
    ):
        # Autocast reconciled a half matrix with a float32 one, so leaving the region must too; the mix raises outside.
        skip_unsupported_autocast(device, autocast_dtype)
        half = getattr(torch, autocast_dtype)
        camera = self._camera(
            device, half if intrinsics_half else torch.float32, half if extrinsics_half else torch.float32
        )
        size = torch.tensor([256.0], device=device)
        reference = kornia.geometry.camera.PinholeCamera(
            camera.intrinsics.float(), camera.extrinsics.float(), size, size
        )
        points = self._points(device)
        with torch.autocast(device.type, dtype=half):
            actual = camera.project(points)
        self.assert_close(actual, reference.project(points), rtol=0, atol=0)


class TestPinholeCameraHalfPrecision(BaseTester):
    """Points and cameras in half precision are computed in float32 and rounded once."""

    # A 1600 x 900 camera at t = (0, 0, 40), so cx * tz = 32000. The point (24, -9, 20) is at depth 60 and projects
    # to (1000 * 24 / 60 + 800, 1000 * -9 / 60 + 450) = (1200, 300). The numerator 1000 * 24 + 800 * 60 = 72000 and
    # the product u * depth = 72000 are past the float16 range, while every input and every result is inside it.

    @staticmethod
    def _camera(device, dtype):
        intrinsics = torch.eye(4, device=device, dtype=dtype)[None]
        intrinsics[0, 0, 0] = intrinsics[0, 1, 1] = 1000.0
        intrinsics[0, 0, 2], intrinsics[0, 1, 2] = 800.0, 450.0
        extrinsics = torch.eye(4, device=device, dtype=dtype)[None]
        extrinsics[0, 2, 3] = 40.0
        size = torch.ones(1, device=device)
        return kornia.geometry.camera.PinholeCamera(intrinsics, extrinsics, 900 * size, 1600 * size)

    @pytest.mark.parametrize("camera_dtype", [torch.float32, None], ids=["float32-camera", "same-dtype-camera"])
    def test_project_numerator_beyond_float16(self, camera_dtype, device, dtype):
        camera = self._camera(device, camera_dtype or dtype)
        uv = camera.project(torch.tensor([[[24.0, -9.0, 20.0]]], device=device, dtype=dtype))
        assert uv.dtype == dtype
        self.assert_close(uv, torch.tensor([[[1200.0, 300.0]]], device=device, dtype=dtype))

    @pytest.mark.parametrize("camera_dtype", [torch.float32, None], ids=["float32-camera", "same-dtype-camera"])
    def test_unproject_product_beyond_float16(self, camera_dtype, device, dtype):
        camera = self._camera(device, camera_dtype or dtype)
        pixels = torch.tensor([[[1200.0, 300.0]]], device=device, dtype=dtype)
        points = camera.unproject(pixels, torch.tensor([[[60.0]]], device=device, dtype=dtype))
        assert points.dtype == dtype
        expected = torch.tensor([[[24.0, -9.0, 20.0]]], device=device, dtype=dtype)
        self.assert_close(points, expected, rtol=0.0, atol=max(60 * torch.finfo(dtype).eps, 1e-4))

    def test_half_camera_with_float32_points(self, device, dtype):
        uv = self._camera(device, dtype).project(torch.tensor([[[24.0, -9.0, 20.0]]], device=device))
        assert uv.dtype == torch.float32
        self.assert_close(uv, torch.tensor([[[1200.0, 300.0]]], device=device))

    def test_integer_points_take_the_camera_dtype(self, device, dtype):
        camera = self._camera(device, dtype)
        uv = camera.project(torch.tensor([[[24, -9, 20]]], device=device))
        points = camera.unproject(torch.tensor([[[1200, 300]]], device=device), torch.tensor([[[60]]], device=device))
        assert uv.dtype == points.dtype == dtype

    def test_scalar_depth_keeps_the_pixel_dtype(self, device, dtype):
        camera = self._camera(device, torch.float32)
        pixels = torch.tensor([[[1200.0, 300.0]]], device=device, dtype=dtype)
        points = camera.unproject(pixels, torch.tensor(60.0, device=device))
        assert points.dtype == dtype
        expected = torch.tensor([[[24.0, -9.0, 20.0]]], device=device, dtype=dtype)
        self.assert_close(points, expected, rtol=0.0, atol=max(60 * torch.finfo(dtype).eps, 1e-4))

    def test_integer_points_take_the_reconciled_camera_dtype_under_autocast(self, device):
        half = self._camera(device, torch.float16)
        camera = kornia.geometry.camera.PinholeCamera(half.intrinsics, half.extrinsics.float(), half.height, half.width)
        pixels, depth = torch.tensor([[[1200, 300]]], device=device), torch.tensor([[[60]]], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16 if device.type == "cpu" else torch.float16):
            uv = camera.project(torch.tensor([[[24, -9, 20]]], device=device))
            points = camera.unproject(pixels, depth)
        self.assert_close(uv, torch.tensor([[[1200.0, 300.0]]], device=device))
        self.assert_close(points, torch.tensor([[[24.0, -9.0, 20.0]]], device=device), rtol=0.0, atol=1e-4)

    def test_integer_camera_returns_fractional_pixels(self, device):
        eye = torch.eye(4, device=device).long()[None]
        size = torch.ones(1, device=device)
        camera = kornia.geometry.camera.PinholeCamera(eye, eye, 4 * size, 4 * size)
        uv = camera.project(torch.tensor([[[1, 2, 4]]], device=device))
        self.assert_close(uv, torch.tensor([[[0.25, 0.5]]], device=device))


class TestIntegerCalibration(BaseTester):
    @pytest.mark.parametrize("integer_dtype", [torch.int32, torch.int64])
    def test_convention_integer_calibration(self, device, integer_dtype):
        k = torch.tensor(
            [[[500, 0, 320, 0], [0, 500, 240, 0], [0, 0, 1, 0], [0, 0, 0, 1]]], device=device, dtype=integer_dtype
        )
        e = torch.eye(4, device=device).to(integer_dtype)[None]
        size = torch.tensor([640], device=device)
        camera = kornia.geometry.camera.PinholeCamera(k, e, size, size)
        assert camera.intrinsics.dtype == camera.extrinsics.dtype == torch.get_default_dtype()
        assert camera.width.dtype == camera.height.dtype == size.dtype
        pixels = torch.tensor([[[400.0, 300.0]]], device=device)
        # (u - cx) * z / fx = 80 * 2 / 500, (v - cy) * z / fy = 60 * 2 / 500.
        world = torch.tensor([[[0.32, 0.24, 2.0]]], device=device)
        self.assert_close(camera.unproject(pixels, world[..., 2:]), world)
        self.assert_close(camera.project(world), pixels)
        # The first row of K^-1 is (1/fx, 0, -cx/fx, 0).
        self.assert_close(camera.intrinsics_inverse()[0, 0], torch.tensor([0.002, 0, -0.64, 0], device=device))
        camera.scale_(0.5)
        self.assert_close(camera.cx, torch.tensor([160.0], device=device))
        assert k[0, 0, 2].item() == 320

    @pytest.mark.parametrize("integer_intrinsics", [False, True])
    def test_mixed_camera_owns_both_matrices(self, device, dtype, integer_intrinsics):
        eye = torch.eye(4, device=device, dtype=dtype)[None]
        k, e = (eye.long(), eye) if integer_intrinsics else (eye, eye.long())
        # 2051 would round to 2052 in float16 or 2048 in bfloat16.
        if integer_intrinsics:
            k[:, 0, 2] = 2051
        size = torch.tensor([4096], device=device)
        camera = kornia.geometry.camera.PinholeCamera(k, e, size, size)
        assert camera.intrinsics.dtype == camera.extrinsics.dtype == torch.promote_types(dtype, torch.float32)
        assert camera.cx.item() == (2051 if integer_intrinsics else 0)
        camera.tx = 0.25
        camera.scale_(0.5)
        assert e[0, 0, 3].item() == 0
        assert k[0, 0, 0].item() == 1

    @pytest.mark.parametrize("default_dtype", [torch.float16, torch.float64])
    @pytest.mark.applies_to(devices=("cpu",), reason="Check the process default without backend dtype restrictions.")
    def test_integer_calibration_default_dtype(self, device, default_dtype):
        eye = torch.eye(4, device=device).long()[None]
        size = torch.tensor([4], device=device)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(default_dtype)
            camera = kornia.geometry.camera.PinholeCamera(eye, eye, size, size)
            expected = torch.float32 if default_dtype == torch.float16 else torch.float64
            assert camera.intrinsics.dtype == camera.extrinsics.dtype == expected
        finally:
            torch.set_default_dtype(previous)

    def test_mixed_camera_gradcheck(self, device):
        k = torch.eye(4, device=device).long()[None]
        e = torch.eye(4, device=device, dtype=torch.float64)[None].requires_grad_()
        size = torch.tensor([4], device=device)
        pixel = torch.ones(1, 1, 2, device=device, dtype=e.dtype)

        def unproject(extrinsics):
            camera = kornia.geometry.camera.PinholeCamera(k, extrinsics, size, size)
            return camera.unproject(pixel, pixel[..., :1])

        self.gradcheck(unproject, (e,))

    @pytest.mark.parametrize("unsupported", [torch.bool, torch.uint8, torch.int8, torch.int16])
    @pytest.mark.parametrize("name", ["intrinsics", "extrinsics"])
    def test_unsupported_camera_dtype(self, device, unsupported, name):
        eye = torch.eye(4, device=device)[None]
        size = torch.tensor([4], device=device)
        k, e = (eye.to(unsupported), eye) if name == "intrinsics" else (eye, eye.to(unsupported))
        with pytest.raises(TypeCheckError, match=f"{name}.*{unsupported}") as exc:
            kornia.geometry.camera.PinholeCamera(k, e, size, size)
        assert exc.value.actual_type == unsupported

    def test_complex_intrinsics_report_invalid_extrinsics(self, device):
        eye = torch.eye(4, device=device)[None]
        size = torch.tensor([4], device=device)
        with pytest.raises(TypeCheckError, match=r"extrinsics.*torch\.bool") as exc:
            kornia.geometry.camera.PinholeCamera(eye.cfloat(), eye.bool(), size, size)
        assert exc.value.actual_type == torch.bool

    @pytest.mark.parametrize("k_dtype, e_dtype", [(torch.complex64, torch.int64), (torch.int32, torch.complex64)])
    def test_integer_complex_pair_rejected(self, device, k_dtype, e_dtype):
        eye = torch.eye(4, device=device)[None]
        size = torch.tensor([4], device=device)
        with pytest.raises(TypeCheckError, match="integer and complex"):
            kornia.geometry.camera.PinholeCamera(eye.to(k_dtype), eye.to(e_dtype), size, size)

    def test_dynamo_integer_calibration(self, device, torch_optimizer, optimizer_backend):
        if not optimizer_backend or optimizer_backend == "jit":
            pytest.skip("Full graph capture requires torch.compile")
        eye = torch.eye(4, device=device).long()[None]
        size = torch.tensor([4], device=device)

        def unproject(k, e, pixel, depth):
            return kornia.geometry.camera.PinholeCamera(k, e, size, size).unproject(pixel, depth)

        k = eye.clone()
        k[:, 0, 0] = 2
        inputs = (k, eye, torch.ones(1, 1, 2, device=device), torch.ones(1, 1, 1, device=device))
        self.assert_close(torch_optimizer(unproject, fullgraph=True)(*inputs), unproject(*inputs))


class TestLegacyPinholeVectorApiRemoved:
    """The legacy 12-vector pinhole helpers are removed; ``PinholeCamera`` replaces them (#4268, #4283)."""

    @pytest.mark.parametrize(
        "name",
        ["pinhole_matrix", "inverse_pinhole_matrix", "scale_pinhole", "get_optical_pose_base", "homography_i_H_ref"],
    )
    def test_legacy_name_is_gone(self, name):
        assert not hasattr(kornia.geometry.camera.pinhole, name)

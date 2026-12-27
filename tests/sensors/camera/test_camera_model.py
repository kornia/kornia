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

import copy
import pickle

import pytest
import torch

from kornia.geometry.camera import project_points, unproject_points
from kornia.geometry.camera.distortion_kannala_brandt import distort_points_kannala_brandt
from kornia.geometry.camera.projection_z1 import project_points_z1
from kornia.geometry.vector import Vector2, Vector3
from kornia.image import ImageSize
from kornia.sensors.camera import CameraModel, CameraModelBase, CameraModelType
from kornia.sensors.camera.camera_model import Orthographic
from kornia.sensors.camera.distortion_model import (
    AffineTransform,
    BrownConradyTransform,
    KannalaBrandtK3Transform,
)
from kornia.sensors.camera.projection_model import Z1Projection

from testing.base import _DTYPE_PRECISIONS, BaseTester

# Asymmetric fixture shared by the convention/wart pins below: fx = 100 != fy = 50 and cx = 4 != cy = 3 on a
# non-square 6 x 8 image, so a transposed or swapped reading of the parameter vector changes the literals.
_PARAMS = (100.0, 50.0, 4.0, 3.0)


def _pinhole(device, dtype, params=_PARAMS):
    """Build the asymmetric PINHOLE ``CameraModel`` the pins below share."""
    return CameraModel(ImageSize(6, 8), CameraModelType.PINHOLE, torch.tensor(params, device=device, dtype=dtype))


def _k3(device, dtype, params=_PARAMS):
    """Build the (1, 3, 3) ``kornia.geometry.camera`` intrinsics matrix for the same parameters."""
    fx, fy, cx, cy = params
    return torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)


class TestPinholeCamera(BaseTester):
    def _make_rand_data(self, batch_size, device, dtype):
        params = torch.rand(batch_size, 4).to(dtype).to(device)
        image_sizes = torch.randint(1, 100, (batch_size, 2)).to(dtype).to(device)
        return params, ImageSize(image_sizes[:, 0], image_sizes[:, 1])

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_project_unproject(self, device, dtype, batch_size):
        params, image_size = self._make_rand_data(batch_size, device, dtype)
        # unproject divides by fx / fy and scales by z, so a focal length or a depth drawn near
        # zero makes the half-precision round trip miss by far more than the dtype tolerance.
        # Keep both in [1, 2) (#4399).
        params[:, :2] += 1.0
        cam = CameraModel(image_size, CameraModelType.PINHOLE, params)
        points = torch.rand((batch_size, 3), device=device, dtype=dtype)
        points[..., 2] += 1.0
        projected = cam.project(Vector3(points))
        unprojected = cam.unproject(projected, points[..., 2])
        # Even there the round trip is not exact: u = fx * x / z + cx lands in [1, 4), where it is
        # rounded to one ULP, and unproject scales that rounding by z / fx < 2. The miss is bounded
        # by ULP(u) * z / fx, which reaches 2 * eps, while the half-precision default atol is about
        # 1 eps. Floor atol at 4 * eps so the verdict does not depend on the draw.
        rtol, atol = _DTYPE_PRECISIONS[dtype]
        self.assert_close(points, unprojected.data, rtol=rtol, atol=max(atol, 4 * torch.finfo(dtype).eps))

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_matrix(self, device, dtype, batch_size):
        params, image_size = self._make_rand_data(batch_size, device, dtype)
        cam = CameraModel(image_size, CameraModelType.PINHOLE, params)
        z = torch.zeros(batch_size, dtype=dtype, device=device)
        o = torch.ones(batch_size, dtype=dtype, device=device)
        K = torch.stack([params[:, 0], z, params[:, 2], z, params[:, 1], params[:, 3], z, z, o], dim=1).reshape(
            batch_size, 3, 3
        )
        self.assert_close(cam.matrix(), K)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_properties(self, device, dtype, batch_size):
        params, image_size = self._make_rand_data(batch_size, device, dtype)
        cam = CameraModel(image_size, CameraModelType.PINHOLE, params)
        self.assert_close(cam.fx, params[:, 0])
        self.assert_close(cam.fy, params[:, 1])
        self.assert_close(cam.cx, params[:, 2])
        self.assert_close(cam.cy, params[:, 3])
        self.assert_close(cam.width, image_size.width)
        self.assert_close(cam.height, image_size.height)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_scale(self, device, dtype, batch_size):
        params, image_size = self._make_rand_data(batch_size, device, dtype)
        cam = CameraModel(image_size, CameraModelType.PINHOLE, params)
        scale = torch.rand(batch_size, device=device, dtype=dtype)
        scaled_cam = cam.scale(scale)
        self.assert_close(cam.fx * scale, scaled_cam.fx)
        self.assert_close(cam.fy * scale, scaled_cam.fy)
        self.assert_close(cam.cx * scale, scaled_cam.cx)
        self.assert_close(cam.cy * scale, scaled_cam.cy)
        self.assert_close(cam.width * scale, scaled_cam.width)
        self.assert_close(cam.height * scale, scaled_cam.height)

    def test_convention_projection_matches_geometry_camera_project_points(self, device, dtype):
        # The two camera type systems (#4274) share the pinhole mapping through different types: PinholeModel
        # .project takes a Vector3 and agrees with project_points on the same K. fx != fy and cx != cy, and the
        # second arm changes fy alone so only v moves. A raw Tensor is rejected.
        cam = _pinhole(device, dtype)
        points = torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype)
        projected = cam.project(Vector3(points))
        assert isinstance(projected, Vector2)
        self.assert_close(projected.data, torch.tensor([[29.0, 28.0]], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(projected.data, project_points(points, _k3(device, dtype)))
        symmetric = (100.0, 100.0, 4.0, 3.0)
        square = _pinhole(device, dtype, symmetric).project(Vector3(points))
        self.assert_close(square.data, torch.tensor([[29.0, 53.0]], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(square.data, project_points(points, _k3(device, dtype, symmetric)))
        with pytest.raises(AttributeError):
            cam.project(points)

        # A non-dyadic depth: agreement is to roundoff, not bit for bit.
        points = torch.tensor([[5.0, 2.0, 3.0]], device=device, dtype=dtype)
        projected = cam.project(Vector3(points)).data
        expected = torch.tensor([[512.0 / 3.0, 109.0 / 3.0]], device=device, dtype=dtype)
        self.assert_close(projected, expected)
        self.assert_close(projected, project_points(points, _k3(device, dtype)))

    @pytest.mark.parametrize("z", [0.0, 1e-9, -1e-9, 1e-8, -1e-8])
    def test_convention_projection_matches_geometry_at_small_depth_4267(self, device, dtype, z):
        # #4267: both type systems skip the divide where abs(z) <= 1e-8 and apply K after it, so the sensors
        # pinhole agrees with project_points there: (fx * 1 + cx, fy * 2 + cy) = (104, 103).
        cam = _pinhole(device, dtype)
        points = torch.tensor([[1.0, 2.0, z]], device=device, dtype=dtype)
        projected = cam.project(Vector3(points)).data
        expected = torch.tensor([[104.0, 103.0]], device=device, dtype=dtype)
        self.assert_close(projected, expected, atol=0.0, rtol=0.0)
        self.assert_close(project_points(points, _k3(device, dtype)), expected, atol=0.0, rtol=0.0)

    def test_convention_unproject_takes_the_camera_frame_z_as_depth(self, device, dtype):
        # depth is the camera-frame z (the result's third component), as in unproject_points without
        # normalize; the sensors API takes depth as (B,) where geometry takes (B, 1). The projected pixel differs
        # from the input's (x, y), so the round trip is not vacuous.
        cam = _pinhole(device, dtype)
        pixels = torch.tensor([[29.0, 28.0]], device=device, dtype=dtype)
        depth = torch.tensor([2.0], device=device, dtype=dtype)
        unprojected = cam.unproject(Vector2(pixels), depth)
        assert isinstance(unprojected, Vector3)
        expected = torch.tensor([[0.5, 1.0, 2.0]], device=device, dtype=dtype)
        self.assert_close(unprojected.data, expected, atol=0.0, rtol=0.0)
        self.assert_close(unprojected.data, unproject_points(pixels, depth[:, None], _k3(device, dtype)))
        points = torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype)
        projected = cam.project(Vector3(points))
        assert not torch.equal(projected.data, points[..., :2])
        self.assert_close(cam.unproject(projected, points[..., 2]).data, points)

    @pytest.mark.parametrize("shared_intrinsics", [True, False])
    def test_convention_shared_or_paired_intrinsics_match_geometry(self, device, dtype, shared_intrinsics):
        # Shared intrinsics support a point cloud; batched intrinsics agree for one point per camera.
        # These asymmetric values keep both projection and unprojection exactly representable in all dtypes.
        params = torch.tensor([[8.0, 4.0, 1.0, 2.0], [4.0, 8.0, 3.0, 4.0]], device=device, dtype=dtype)
        point_shape = (2, 3) if shared_intrinsics else (2,)
        cam = CameraModel(ImageSize(6, 8), CameraModelType.PINHOLE, params[0] if shared_intrinsics else params)
        points = torch.tensor([1.0, 2.0, 4.0], device=device, dtype=dtype).expand(*point_shape, 3)
        pixels = torch.tensor([9.0, 10.0], device=device, dtype=dtype).expand(*point_shape, 2)
        depth = torch.ones(point_shape, device=device, dtype=dtype)
        expected_projected = torch.tensor([[3.0, 4.0], [4.0, 8.0]], device=device, dtype=dtype)
        expected_unprojected = torch.tensor([[1.0, 2.0, 1.0], [1.5, 0.75, 1.0]], device=device, dtype=dtype)
        if shared_intrinsics:
            expected_projected = expected_projected[0].expand(*point_shape, 2)
            expected_unprojected = expected_unprojected[0].expand(*point_shape, 3)
        projected = cam.project(Vector3(points)).data
        unprojected = cam.unproject(Vector2(pixels), depth).data
        self.assert_close(projected, expected_projected, atol=0.0, rtol=0.0)
        self.assert_close(unprojected, expected_unprojected, atol=0.0, rtol=0.0)
        self.assert_close(projected, project_points(points, cam.matrix()), atol=0.0, rtol=0.0)
        self.assert_close(unprojected, unproject_points(pixels, depth[..., None], cam.matrix()), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("num_points", [1, 2, 3])
    def test_batched_intrinsics_apply_per_camera_4274(self, device, dtype, num_points):
        # Camera b maps points[b] for (B, N, 3) points, as project_points and unproject_points do. Before #4274 was
        # repaired, the (B,) intrinsics aligned with the trailing point axis: B == N silently swapped the cameras,
        # N == 1 broadcast to (B, B, 2) and other N raised.
        # Hand-computed: camera 0 projects [1, 2, 4] to [3, 4], camera 1 to [4, 8]; at unit depth [9, 10]
        # unprojects to [1, 2, 1] / [1.5, .75, 1].
        params = torch.tensor([[8.0, 4.0, 1.0, 2.0], [4.0, 8.0, 3.0, 4.0]], device=device, dtype=dtype)
        cam = CameraModel(ImageSize(6, 8), CameraModelType.PINHOLE, params)
        points = torch.tensor([1.0, 2.0, 4.0], device=device, dtype=dtype).expand(2, num_points, 3)
        pixels = torch.tensor([9.0, 10.0], device=device, dtype=dtype).expand(2, num_points, 2)
        depth = torch.ones(2, num_points, device=device, dtype=dtype)
        per_camera_projected = torch.tensor([[3.0, 4.0], [4.0, 8.0]], device=device, dtype=dtype)
        per_camera_unprojected = torch.tensor([[1.0, 2.0, 1.0], [1.5, 0.75, 1.0]], device=device, dtype=dtype)
        projected = cam.project(Vector3(points)).data
        unprojected = cam.unproject(Vector2(pixels), depth).data
        self.assert_close(projected, per_camera_projected[:, None].expand(2, num_points, 2), atol=0.0, rtol=0.0)
        self.assert_close(unprojected, per_camera_unprojected[:, None].expand(2, num_points, 3), atol=0.0, rtol=0.0)
        self.assert_close(projected, project_points(points, cam.matrix()), atol=0.0, rtol=0.0)
        self.assert_close(unprojected, unproject_points(pixels, depth[..., None], cam.matrix()), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("num_points", [1, 2, 3])
    @pytest.mark.parametrize(
        ("model_type", "distortion"),
        [
            (CameraModelType.KANNALA_BRANDT_K3, [0.01, -0.02, 0.005, -0.001]),
            (CameraModelType.ORTHOGRAPHIC, []),
            (CameraModelType.BROWN_CONRADY, [0.02, -0.01, 0.001, -0.002, 0.003, 0.0, 0.0, 0.0]),
        ],
    )
    def test_batched_params_apply_per_camera_for_every_model_4274(
        self, device, dtype, num_points, model_type, distortion
    ):
        # Every model maps points[b] with camera b, the same as projecting each camera's points on their own.
        params = torch.tensor(
            [[300.0, 310.0, 160.0, 120.0, *distortion], [200.0, 220.0, 150.0, 100.0, *distortion]],
            device=device,
            dtype=dtype,
        )
        cam = CameraModel(ImageSize(240, 320), model_type, params)
        points = torch.tensor([[0.1, -0.2, 2.0], [0.3, 0.1, 1.5], [-0.2, 0.25, 3.0]], device=device, dtype=dtype)[
            :num_points
        ].expand(2, num_points, 3)
        projected = cam.project(Vector3(points)).data
        unprojected = cam.unproject(Vector2(projected), points[..., 2]).data
        for b in range(2):
            single = CameraModel(ImageSize(240, 320), model_type, params[b])
            self.assert_close(projected[b], single.project(Vector3(points[b])).data)
            self.assert_close(unprojected[b], single.unproject(Vector2(projected[b]), points[b, :, 2]).data)

    def test_convention_matrix_is_the_three_by_three_intrinsics(self, device, dtype):
        # matrix() (alias K()) is the 3x3 K that kornia.geometry.camera takes, not PinholeCamera's 4x4; the
        # params batch axis is carried through. fx != fy and cx != cy, so the transpose is distinguishable.
        cam = _pinhole(device, dtype)
        expected = _k3(device, dtype)
        assert cam.matrix().shape == (3, 3)
        assert torch.equal(cam.matrix(), expected[0])
        assert torch.equal(cam.K(), cam.matrix())
        assert not torch.equal(cam.matrix(), expected[0].transpose(-2, -1))
        batched = CameraModel(
            ImageSize(6, 8), CameraModelType.PINHOLE, torch.tensor([_PARAMS], device=device, dtype=dtype)
        )
        assert batched.matrix().shape == (1, 3, 3)
        assert torch.equal(batched.matrix(), expected)

    def test_wart_scale_rescales_the_principal_point_by_the_half_pixel_rule_4263(self, device, dtype):
        # Wart pin for #4263: scale(s) gives cx' = s * cx (2.0 for cx = 4, s = 0.5), the half-pixel rule, while
        # kornia's integer pixel centres give s * cx + (s - 1) / 2 (1.75, and 1.25 for cy). PinholeCamera.scale
        # has the same wart (tests/geometry/camera/test_pinhole.py). Delete when #4263 is repaired.
        cam = _pinhole(device, dtype)
        scaled = cam.scale(torch.tensor(0.5, device=device, dtype=dtype))
        expected = torch.tensor([50.0, 25.0, 2.0, 1.5], device=device, dtype=dtype)
        self.assert_close(scaled.params, expected, atol=0.0, rtol=0.0)
        integer_centre = torch.tensor([50.0, 25.0, 1.75, 1.25], device=device, dtype=dtype)
        assert not torch.equal(scaled.params, integer_centre)

    def test_wart_scale_turns_the_image_size_fields_into_tensors_4263(self, device, dtype):
        # Wart pin for #4263 (raised in its comment thread): scale with a tensor factor turns the int ImageSize
        # fields into 0-dim floating tensors. Delete when #4263 is repaired.
        cam = _pinhole(device, dtype)
        assert isinstance(cam.image_size.height, int)
        assert isinstance(cam.image_size.width, int)
        scaled = cam.scale(torch.tensor(0.5, device=device, dtype=dtype))
        assert isinstance(scaled.image_size.height, torch.Tensor)
        assert isinstance(scaled.image_size.width, torch.Tensor)
        assert scaled.image_size.height.shape == ()
        assert scaled.image_size.height.is_floating_point()
        assert scaled.image_size.height.device == cam.params.device
        self.assert_close(scaled.image_size.height, torch.tensor(3.0, device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(scaled.image_size.width, torch.tensor(4.0, device=device, dtype=dtype), atol=0.0, rtol=0.0)
        # The field type follows the scale factor's type: python numbers keep python numbers.
        from_int = cam.scale(2)
        assert isinstance(from_int.image_size.height, int)
        assert isinstance(from_int.image_size.width, int)
        assert (from_int.image_size.height, from_int.image_size.width) == (12, 16)
        from_float = cam.scale(2.0)
        assert isinstance(from_float.image_size.height, float)
        assert isinstance(from_float.image_size.width, float)
        assert (from_float.image_size.height, from_float.image_size.width) == (12.0, 16.0)
        from_tensor = cam.scale(torch.tensor(2.0, device=device, dtype=dtype))
        assert isinstance(from_tensor.image_size.height, torch.Tensor)
        assert isinstance(from_tensor.image_size.width, torch.Tensor)


class TestCameraModelTypes(BaseTester):
    # The four CameraModelType members and the parameter-vector length each one enforces.
    _LENGTHS = (
        (CameraModelType.PINHOLE, 4),
        (CameraModelType.BROWN_CONRADY, 12),
        (CameraModelType.KANNALA_BRANDT_K3, 8),
        (CameraModelType.ORTHOGRAPHIC, 4),
    )

    @pytest.mark.parametrize("model_type,length", _LENGTHS)
    @pytest.mark.parametrize("operation", ["copy", "deepcopy", "pickle"])
    def test_copy_and_pickle(self, device, dtype, model_type, length, operation):
        params = torch.tensor([100.0, 50.0, 4.0, 3.0] + [0.0] * (length - 4), device=device, dtype=dtype)
        camera = CameraModel(ImageSize(6, 8), model_type, params)
        points = Vector3(torch.tensor([[0.5, 0.25, 2.0]], device=device, dtype=dtype))
        expected = camera.project(points).data
        original_params = params.clone()

        if operation == "pickle":  # noqa: SIM108 - keep the trusted-pickle annotation on its call
            restored = pickle.loads(pickle.dumps(camera))  # noqa: S301 - round-trip our own object
        else:
            restored = getattr(copy, operation)(camera)

        assert type(restored) is CameraModel
        assert restored is not camera
        assert restored.params.device == params.device
        assert restored.params.dtype == dtype
        self.assert_close(restored.params, params)
        self.assert_close(restored.project(points).data, expected)
        assert (restored.height, restored.width) == (6, 8)
        if operation == "copy":
            assert restored.params is camera.params
        else:
            restored.params.add_(1.0)
            self.assert_close(camera.params, original_params)

    def test_missing_attribute(self, device, dtype):
        camera = _pinhole(device, dtype)
        with pytest.raises(AttributeError):
            _ = camera.missing_attribute

    def test_convention_params_length_is_fixed_per_camera_model_type(self, device, dtype):
        # params is (N,) or (B, N) with N fixed by the model type (4 PINHOLE, 12 BROWN_CONRADY,
        # 8 KANNALA_BRANDT_K3, 4 ORTHOGRAPHIC); N - 1 and (B, 1, N) raise ValueError. There is no (B, N, 4) form.
        assert [(m.name, m.value) for m in CameraModelType] == [
            ("PINHOLE", 0),
            ("BROWN_CONRADY", 1),
            ("KANNALA_BRANDT_K3", 2),
            ("ORTHOGRAPHIC", 3),
        ]
        for model_type, length in self._LENGTHS:
            unbatched = CameraModel(ImageSize(6, 8), model_type, torch.ones(length, device=device, dtype=dtype))
            assert unbatched.params.shape == (length,)
            batched = CameraModel(ImageSize(6, 8), model_type, torch.ones(2, length, device=device, dtype=dtype))
            assert batched.params.shape == (2, length)
            with pytest.raises(ValueError, match="params must be of shape"):
                CameraModel(ImageSize(6, 8), model_type, torch.ones(length - 1, device=device, dtype=dtype))
            with pytest.raises(ValueError, match="params must be of shape"):
                CameraModel(ImageSize(6, 8), model_type, torch.ones(1, 1, length, device=device, dtype=dtype))
        # The message names the model type.
        with pytest.raises(ValueError, match=r"params must be of shape .* for PINHOLE Camera"):
            CameraModel(ImageSize(6, 8), CameraModelType.PINHOLE, torch.ones(1, 1, 4, device=device, dtype=dtype))
        with pytest.raises(ValueError, match=r"params must be of shape .* for KANNALA_BRANDT_K3 Camera"):
            CameraModel(ImageSize(6, 8), CameraModelType.KANNALA_BRANDT_K3, torch.ones(7, device=device, dtype=dtype))


class TestCameraModelBaseParamsValidation:
    """`CameraModelBase` is public and documents a `params` shape it did not check.

    The typed subclasses each apply the same two comparisons, so only the direct
    construction path was unguarded -- and that is the path the class docstring's
    own example uses.
    """

    image_size = ImageSize(6, 8)

    def test_a_short_params_vector_is_rejected_at_construction(self, device, dtype):
        # Was: constructed fine, then raised IndexError from inside
        # AffineTransform.distort, naming neither params nor the camera model.
        params = torch.ones(3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match=r"shape \(B, 4\) or \(4,\) for AffineTransform"):
            CameraModelBase(AffineTransform(), Z1Projection(), self.image_size, params)

    def test_a_rank_three_params_tensor_is_rejected_at_construction(self, device, dtype):
        # Was: constructed, projected without complaint, and silently returned a
        # (1, 1, 2) result. There is no (B, N, 4) multi-camera form, which is why
        # the typed constructors reject exactly this shape.
        params = torch.ones(1, 1, 4, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="rank 1 or 2"):
            CameraModelBase(AffineTransform(), Z1Projection(), self.image_size, params)

    @pytest.mark.parametrize(
        ("distortion", "length"),
        [
            (AffineTransform, 4),
            (BrownConradyTransform, 12),
            (KannalaBrandtK3Transform, 8),
        ],
    )
    def test_the_required_length_follows_the_distortion_model(self, distortion, length, device, dtype):
        """The same lengths the four typed constructors each spell out."""
        ok = torch.ones(length, device=device, dtype=dtype)
        CameraModelBase(distortion(), Z1Projection(), self.image_size, ok)

        wrong = torch.ones(length + 1, device=device, dtype=dtype)
        with pytest.raises(ValueError, match=rf"shape \(B, {length}\)"):
            CameraModelBase(distortion(), Z1Projection(), self.image_size, wrong)

    @pytest.mark.parametrize("shape", [(4,), (1, 4), (5, 4)])
    def test_the_documented_shapes_still_construct_and_project(self, shape, device, dtype):
        """Unbatched and batched both stay valid; this is not a tightening of them."""
        params = torch.ones(*shape, device=device, dtype=dtype)
        cam = CameraModelBase(AffineTransform(), Z1Projection(), self.image_size, params)
        assert tuple(cam.params.shape) == shape
        point = Vector3(torch.tensor([[1.0, 2.0, 4.0]], device=device, dtype=dtype))
        assert cam.project(point).data.shape[-1] == 2

    def test_orthographic_still_reports_its_own_message(self, device, dtype):
        """Orthographic validated after super().__init__, so the base now runs first.

        Moving its guard above the super() call keeps its specific message, and
        stops it half-building the object before rejecting the arguments.
        """
        params = torch.ones(5, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="ORTHOGRAPHIC"):
            Orthographic(self.image_size, params)


class TestNonPinholeCameraMatrix(BaseTester):
    @pytest.mark.parametrize(
        ("model_type", "num_params"),
        [
            (CameraModelType.BROWN_CONRADY, 12),
            (CameraModelType.KANNALA_BRANDT_K3, 8),
            (CameraModelType.ORTHOGRAPHIC, 4),
        ],
    )
    def test_matrix_unbatched(self, device, dtype, model_type, num_params):
        params = torch.zeros(num_params, device=device, dtype=dtype)
        params[:4] = torch.tensor(
            [300.0, 320.0, 160.0, 120.0],
            device=device,
            dtype=dtype,
        )

        cam = CameraModel(ImageSize(240, 320), model_type, params)

        expected = torch.tensor(
            [
                [300.0, 0.0, 160.0],
                [0.0, 320.0, 120.0],
                [0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )

        self.assert_close(cam.matrix(), expected)

    @pytest.mark.parametrize(
        ("model_type", "num_params"),
        [
            (CameraModelType.BROWN_CONRADY, 12),
            (CameraModelType.KANNALA_BRANDT_K3, 8),
            (CameraModelType.ORTHOGRAPHIC, 4),
        ],
    )
    def test_matrix_batched(self, device, dtype, model_type, num_params):
        params = torch.zeros(2, num_params, device=device, dtype=dtype)
        params[:, :4] = torch.tensor(
            [
                [300.0, 320.0, 160.0, 120.0],
                [280.0, 300.0, 150.0, 110.0],
            ],
            device=device,
            dtype=dtype,
        )

        cam = CameraModel(ImageSize(240, 320), model_type, params)

        expected = torch.tensor(
            [
                [
                    [300.0, 0.0, 160.0],
                    [0.0, 320.0, 120.0],
                    [0.0, 0.0, 1.0],
                ],
                [
                    [280.0, 0.0, 150.0],
                    [0.0, 300.0, 110.0],
                    [0.0, 0.0, 1.0],
                ],
            ],
            device=device,
            dtype=dtype,
        )

        self.assert_close(cam.matrix(), expected)


class TestNonPinholeCameraProjectUnproject(BaseTester):
    # Two cameras with non-zero distortion coefficients, so project runs the distortion and the round trip goes
    # through Brown-Conrady's fixed-point and Kannala-Brandt's Newton undistortion instead of the pinhole map.
    _INTRINSICS = ((300.0, 320.0, 160.0, 120.0), (280.0, 300.0, 150.0, 110.0))
    _DISTORTION = {
        CameraModelType.BROWN_CONRADY: (0.1, -0.05, 0.01, -0.02, 0.003, 0.02, -0.01, 0.005),
        CameraModelType.KANNALA_BRANDT_K3: (0.05, -0.01, 0.002, -0.0005),
        CameraModelType.ORTHOGRAPHIC: (),
    }
    _POINTS = ((0.3, -0.2, 2.0), (-0.4, 0.25, 3.0))
    # Pixels of _POINTS[i] through camera i, from the plain-tensor functions in float64:
    #   BROWN_CONRADY      distort_points(xy / z, K_i, dist, new_K=torch.eye(3))
    #   KANNALA_BRANDT_K3  distort_points_kannala_brandt(xy / z, torch.cat([intrinsics_i, dist]))
    #   ORTHOGRAPHIC       distort_points_affine(xy, intrinsics_i)
    # The distortion moves them by up to 0.5 px from the pinhole pixels (205, 88) and (112.67, 135).
    _PROJECTED = {
        CameraModelType.BROWN_CONRADY: ((204.5600220913, 88.2782065129), (112.1940012868, 135.2979753288)),
        CameraModelType.KANNALA_BRANDT_K3: ((204.5921616765, 88.2900183634), (112.9250215202, 134.8269945177)),
        CameraModelType.ORTHOGRAPHIC: ((250.0, 56.0), (38.0, 185.0)),
    }

    @pytest.mark.parametrize(
        "model_type", [CameraModelType.BROWN_CONRADY, CameraModelType.KANNALA_BRANDT_K3, CameraModelType.ORTHOGRAPHIC]
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_project_unproject(self, device, dtype, model_type, batched):
        params = torch.tensor(
            [intrinsics + self._DISTORTION[model_type] for intrinsics in self._INTRINSICS], device=device, dtype=dtype
        )
        points = torch.tensor(self._POINTS, device=device, dtype=dtype)
        expected = torch.tensor(self._PROJECTED[model_type], device=device, dtype=dtype)
        if not batched:
            params, points, expected = params[0], points[0], expected[0]

        cam = CameraModel(ImageSize(240, 320), model_type, params)
        projected = cam.project(Vector3(points))
        unprojected = cam.unproject(projected, points[..., 2])

        self.assert_close(projected.data, expected)
        self.assert_close(unprojected.data, points)


# The #4267 Kannala-Brandt fixture: fx = fy = 300, c = (320, 240), k = (0.1, 0.01, 0, 0), ray direction (0.6, 0.8).
# Expected pixels are the analytic model on theta = atan2(||(x, y)||, z), generated in float64 with
#   d = theta * (1 + 0.1 * theta**2 + 0.01 * theta**4); u, v = 300 * d * (0.6, 0.8) + (320, 240)
_KB_PARAMS = (300.0, 300.0, 320.0, 240.0, 0.1, 0.01, 0.0, 0.0)


class TestKannalaBrandtK3Projection(BaseTester):
    def _camera(self, device, dtype):
        return CameraModel(
            ImageSize(480, 640), CameraModelType.KANNALA_BRANDT_K3, torch.tensor(_KB_PARAMS, device=device, dtype=dtype)
        )

    @pytest.mark.parametrize("z", [0.0, 1e-9, 1e-8, 2e-8])
    def test_convention_camera_plane_ray_is_at_ninety_degrees_4267(self, device, dtype, z):
        # #4267: the angle comes from the ray, not from its z = 1 projection, so a ray on (or within 1e-8 of)
        # the camera plane is at theta = pi / 2; it is not sent through the skipped divide to the 45-degree pixel
        # (470.63, 440.84), and z = 0 is no longer nan.
        projected = self._camera(device, dtype).project(
            Vector3(torch.tensor([0.6, 0.8, z], device=device, dtype=dtype))
        )
        self.assert_close(projected.data, torch.tensor([689.721069, 732.961425], device=device, dtype=dtype))

    def test_convention_ray_beyond_ninety_degrees_keeps_its_side_4267(self, device, dtype):
        # Crossing the camera plane is continuous: z = -1e-3 lands next to z = 1e-3 instead of being mirrored
        # through the z = 1 plane to the opposite side of the image.
        rays = torch.tensor([[0.6, 0.8, 1e-3], [0.6, 0.8, -1e-3], [0.6, 0.8, -1.0]], device=device, dtype=dtype)
        projected = self._camera(device, dtype).project(Vector3(rays))
        expected = torch.tensor(
            [[689.353191, 732.470921], [690.089255, 733.452341], [1110.284752, 1293.713003]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(projected.data, expected)

    def test_convention_ray_near_the_axis_behind_the_camera_4267(self, device, dtype):
        # Near the optical axis behind the camera theta is close to 180 degrees: the pinhole shortcut of the front
        # axis does not apply, and r_distorted / radius alone overflows float16 (fx * (r_d / r) * x was inf there).
        rays = torch.tensor([[1e-2, 0.0, -1.0], [1e-6, 0.0, -1.0]], device=device, dtype=dtype)
        expected = torch.tensor([[3084.352986, 240.0], [3110.722501, 240.0]], device=device, dtype=dtype)
        half = dtype in (torch.float16, torch.bfloat16)
        self.assert_close(self._camera(device, dtype).project(Vector3(rays)).data, expected, low_tolerance=half)

    @pytest.mark.parametrize(
        "ray, expected",
        [
            ((0.25, 0.125, 1.0), (417.511481, 288.755740)),
            ((0.5, 0.25, 0.0), (881.985178, 520.992589)),
            ((0.5, 0.0, 0.5), (634.159265, 240.0)),
            ((0.25, 0.5, -0.5), (731.530241, 1063.060482)),
        ],
        ids=["front", "camera-plane", "45-degrees", "behind"],
    )
    def test_pixel_does_not_depend_on_the_unit_of_length_4267(self, ray, expected, device, dtype):
        # A ray in metres and the same ray in millimetres are one direction, so they give one pixel. The squares of
        # the millimetre coordinates are past the float16 range, and so is fx * x: the pixel was inf there.
        # Without distortion the pixel is analytic: theta = atan2(||(x, y)||, z); 400 * theta * (x, y) / ||(x, y)|| + c.
        # Every coordinate is exact in both units in float16 and bfloat16, so the two rays really are one direction.
        params = torch.tensor([400.0, 400.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        camera = CameraModel(ImageSize(480, 640), CameraModelType.KANNALA_BRANDT_K3, params)
        metres = torch.tensor(ray, device=device, dtype=dtype)
        millimetres = torch.tensor([1000.0 * c for c in ray], device=device, dtype=dtype)
        gradients = []
        for points in (metres, millimetres):
            points.requires_grad_()
            pixel = camera.project(Vector3(points)).data
            assert pixel.dtype == dtype
            self.assert_close(pixel, torch.tensor(expected, device=device, dtype=dtype), low_tolerance=True)
            gradients.append(torch.autograd.grad(pixel.sum(), points)[0].float())
        # d pixel / d ray scales with the inverse of the length
        assert torch.isfinite(gradients[1]).all()
        self.assert_close(1000.0 * gradients[1], gradients[0], rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
    def test_half_precision_is_computed_in_float32_and_rounded_once_4267(self, half, device):
        rays = torch.tensor(
            [[0.3, 0.1, 1.0], [300.0, 100.0, 1000.0], [300.0, 400.0, 0.0], [1e-2, 0.0, -1.0], [2.0, 1.0, 60000.0]],
            device=device,
            dtype=half,
        )
        params = torch.tensor(_KB_PARAMS, device=device, dtype=half)

        def project(points, params):
            return (
                CameraModel(ImageSize(480, 640), CameraModelType.KANNALA_BRANDT_K3, params)
                .project(Vector3(points))
                .data
            )

        expected = project(rays.float(), params.float())
        self.assert_close(project(rays, params), expected.to(half), rtol=0.0, atol=0.0)
        # the promoted dtype of the points and the parameters, as distort_points_kannala_brandt returns
        self.assert_close(project(rays, params.float()), expected, rtol=0.0, atol=0.0)
        self.assert_close(project(rays.float(), params), expected, rtol=0.0, atol=0.0)

    def test_front_rays_match_the_z1_plane_path(self, device, dtype):
        # In front of the camera the angle from the ray equals atan of the z = 1 radius, so the result is the
        # one the z = 1 plane path gave, on-axis rays included.
        rays = torch.tensor(
            [[0.6, 0.8, 1.0], [-0.3, 0.2, 2.0], [1e-6, 0.0, 1.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype
        )
        params = torch.tensor(_KB_PARAMS, device=device, dtype=dtype)
        through_z1 = distort_points_kannala_brandt(project_points_z1(rays), params)
        self.assert_close(self._camera(device, dtype).project(Vector3(rays)).data, through_z1)

    def test_nan_depth_gives_nan_4267(self, device, dtype):
        rays = torch.tensor([[0.6, 0.8, float("nan")], [0.0, 0.0, float("nan")]], device=device, dtype=dtype)
        assert torch.isnan(self._camera(device, dtype).project(Vector3(rays)).data).all()

    def test_raw_tensor_is_rejected(self, device, dtype):
        with pytest.raises(AttributeError):
            self._camera(device, dtype).project(torch.tensor([0.6, 0.8, 1.0], device=device, dtype=dtype))

    def test_gradcheck_4267(self, device):
        # Safe arguments keep both arms of the on-axis torch.where finite, so no inf or nan reaches the
        # gradient, at z = 0, behind the camera and on the axis.
        params = torch.tensor(_KB_PARAMS, device=device, dtype=torch.float64)
        rays = torch.tensor(
            [[0.6, 0.8, 0.0], [0.6, 0.8, 1.0], [0.6, 0.8, -1.0], [1e-6, 0.0, 1.0], [0.0, 0.0, 1.0]],
            device=device,
            dtype=torch.float64,
        )

        def project(points):
            return (
                CameraModel(ImageSize(480, 640), CameraModelType.KANNALA_BRANDT_K3, params)
                .project(Vector3(points))
                .data
            )

        self.gradcheck(project, (rays,))

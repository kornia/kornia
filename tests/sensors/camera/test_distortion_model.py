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

from kornia.geometry.calibration import distort_points, undistort_points
from kornia.geometry.camera import (
    distort_points_affine,
    distort_points_kannala_brandt,
    undistort_points_kannala_brandt,
)
from kornia.geometry.vector import Vector2
from kornia.sensors.camera.distortion_model import (
    AffineTransform,
    BrownConradyTransform,
    KannalaBrandtK3Transform,
)

from testing.base import BaseTester


class TestAffineTransform(BaseTester):
    def test_distort(self, device, dtype):
        distortion = AffineTransform()
        points = torch.tensor([[1.0, 1.0], [1.0, 5.0], [2.0, 4.0], [3.0, 9.0]], device=device, dtype=dtype)
        params = torch.tensor([[328.0, 328.0, 150.0, 150.0]], device=device, dtype=dtype)
        expected = torch.tensor(
            [[478.0, 478.0], [478.0, 1790.0], [806.0, 1462.0], [1134.0, 3102.0]], device=device, dtype=dtype
        )
        self.assert_close(distortion.distort(params, Vector2(points)).data, expected)

    def test_undistort(self, device, dtype):
        distortion = AffineTransform()
        points = torch.tensor(
            [[478.0, 478.0], [478.0, 1790.0], [806.0, 1462.0], [1134.0, 3102.0]], device=device, dtype=dtype
        )
        params = torch.tensor([[328.0, 328.0, 150.0, 150.0]], device=device, dtype=dtype)
        expected = torch.tensor([[1.0, 1.0], [1.0, 5.0], [2.0, 4.0], [3.0, 9.0]], device=device, dtype=dtype)
        self.assert_close(distortion.undistort(params, Vector2(points)).data, expected)

    def test_convention_distort_is_the_affine_map_and_undistort_is_its_inverse(self, device, dtype):
        # AffineTransform maps normalized z = 1 points to pixels, u = fx * x + cx, v = fy * y + cy with params
        # (fx, fy, cx, cy), as distort_points_affine does (#4274); undistort is its closed-form inverse.
        # fx != fy and cx != cy with an off-axis point, so a swap changes both components.
        transform = AffineTransform()
        points = torch.tensor([[0.5, 0.25]], device=device, dtype=dtype)
        params = torch.tensor([100.0, 50.0, 4.0, 3.0], device=device, dtype=dtype)
        distorted = transform.distort(params, Vector2(points))
        self.assert_close(distorted.data, torch.tensor([[54.0, 15.5]], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        assert not torch.equal(distorted.data, points)
        self.assert_close(distorted.data, distort_points_affine(points, params))
        self.assert_close(transform.undistort(params, distorted).data, points)
        square = torch.tensor([100.0, 100.0, 4.0, 3.0], device=device, dtype=dtype)
        self.assert_close(
            transform.distort(square, Vector2(points)).data,
            torch.tensor([[54.0, 28.0]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
        )


class TestKannalaBrandtK3Transform(BaseTester):
    def test_distort_matches_geometry(self, device, dtype):
        distortion = KannalaBrandtK3Transform()
        points = torch.tensor(
            [[0.1, 0.2], [-0.3, 0.25]],
            device=device,
            dtype=dtype,
        )
        params = torch.tensor(
            [300.0, 320.0, 160.0, 120.0, 0.01, -0.001, 0.0001, -0.00001],
            device=device,
            dtype=dtype,
        )

        expected = distort_points_kannala_brandt(points, params)
        actual = distortion.distort(params, Vector2(points)).data

        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_undistort_matches_geometry(self, device, dtype):
        distortion = KannalaBrandtK3Transform()
        normalized = torch.tensor(
            [[0.1, 0.2], [-0.3, 0.25]],
            device=device,
            dtype=dtype,
        )
        params = torch.tensor(
            [300.0, 320.0, 160.0, 120.0, 0.01, -0.001, 0.0001, -0.00001],
            device=device,
            dtype=dtype,
        )
        distorted = distort_points_kannala_brandt(normalized, params)

        expected = undistort_points_kannala_brandt(distorted, params)
        actual = distortion.undistort(params, Vector2(distorted)).data

        self.assert_close(actual, expected, atol=0.0, rtol=0.0)


class TestBrownConradyTransform(BaseTester):
    def test_batched_distort_preserves_batch_shape(self, device, dtype):
        distortion = BrownConradyTransform()

        points = torch.tensor(
            [[0.1, 0.2], [-0.2, 0.15]],
            device=device,
            dtype=dtype,
        )

        params = torch.tensor(
            [
                [300.0, 320.0, 160.0, 120.0, 0.01, -0.001, 0.0005, -0.0003, 0.0001, -0.0001, 0.00005, -0.00002],
                [280.0, 300.0, 150.0, 110.0, 0.02, -0.002, 0.0004, -0.0002, 0.0002, -0.0001, 0.00003, -0.00001],
            ],
            device=device,
            dtype=dtype,
        )

        actual = distortion.distort(params, Vector2(points)).data

        # Point i goes through camera i: each row matches the unbatched call with that camera's parameters.
        assert actual.shape == points.shape
        for i in range(2):
            expected = distortion.distort(params[i], Vector2(points[i : i + 1])).data[0]
            self.assert_close(actual[i], expected)

    def test_batched_undistort_preserves_batch_shape(self, device, dtype):
        distortion = BrownConradyTransform()

        normalized = torch.tensor(
            [[0.1, 0.2], [-0.2, 0.15]],
            device=device,
            dtype=dtype,
        )

        params = torch.tensor(
            [
                [300.0, 320.0, 160.0, 120.0, 0.01, -0.001, 0.0005, -0.0003, 0.0001, -0.0001, 0.00005, -0.00002],
                [280.0, 300.0, 150.0, 110.0, 0.02, -0.002, 0.0004, -0.0002, 0.0002, -0.0001, 0.00003, -0.00001],
            ],
            device=device,
            dtype=dtype,
        )

        distorted = distortion.distort(params, Vector2(normalized)).data
        actual = distortion.undistort(params, Vector2(distorted)).data

        # Point i goes through camera i: each row matches the unbatched call with that camera's parameters.
        assert actual.shape == normalized.shape
        for i in range(2):
            expected = distortion.undistort(params[i], Vector2(distorted[i : i + 1])).data[0]
            self.assert_close(actual[i], expected)

    def test_distort_matches_calibration(self, device, dtype):
        distortion = BrownConradyTransform()

        points = torch.tensor(
            [[0.1, 0.2], [-0.2, 0.15]],
            device=device,
            dtype=dtype,
        )

        params = torch.tensor(
            [
                300.0,
                320.0,
                160.0,
                120.0,
                0.01,
                -0.001,
                0.0005,
                -0.0003,
                0.0001,
                -0.0001,
                0.00005,
                -0.00002,
            ],
            device=device,
            dtype=dtype,
        )

        fx, fy, cx, cy = params[:4]

        K = torch.stack(
            [
                torch.stack([fx, torch.zeros_like(fx), cx]),
                torch.stack([torch.zeros_like(fy), fy, cy]),
                torch.stack(
                    [
                        torch.zeros_like(fx),
                        torch.zeros_like(fx),
                        torch.ones_like(fx),
                    ]
                ),
            ]
        )

        identity = torch.eye(3, device=device, dtype=dtype)

        expected = distort_points(
            points,
            K,
            params[4:],
            new_K=identity,
        )

        actual = distortion.distort(params, Vector2(points)).data

        self.assert_close(actual, expected)

    def test_undistort_matches_calibration(self, device, dtype):
        distortion = BrownConradyTransform()

        normalized = torch.tensor(
            [[0.1, 0.2], [-0.2, 0.15]],
            device=device,
            dtype=dtype,
        )

        params = torch.tensor(
            [
                300.0,
                320.0,
                160.0,
                120.0,
                0.01,
                -0.001,
                0.0005,
                -0.0003,
                0.0001,
                -0.0001,
                0.00005,
                -0.00002,
            ],
            device=device,
            dtype=dtype,
        )

        fx, fy, cx, cy = params[:4]

        K = torch.stack(
            [
                torch.stack([fx, torch.zeros_like(fx), cx]),
                torch.stack([torch.zeros_like(fy), fy, cy]),
                torch.stack(
                    [
                        torch.zeros_like(fx),
                        torch.zeros_like(fx),
                        torch.ones_like(fx),
                    ]
                ),
            ]
        )

        identity = torch.eye(3, device=device, dtype=dtype)

        distorted = distort_points(
            normalized,
            K,
            params[4:],
            new_K=identity,
        )

        expected = undistort_points(
            distorted,
            K,
            params[4:],
            new_K=identity,
        )

        actual = distortion.undistort(params, Vector2(distorted)).data

        self.assert_close(actual, expected)

    @pytest.mark.parametrize("height", [2, 4])
    def test_batched_grid_distort_and_undistort_apply_per_camera(self, device, dtype, height):
        # Camera b must map points[b] for higher-rank point grids (B, H, W, 2), both when H != B (which
        # otherwise raises a broadcasting RuntimeError) and when H == B (which otherwise silently broadcasts
        # the camera axis onto the image row axis).
        distortion = BrownConradyTransform()
        params = torch.tensor(
            [
                [300.0, 320.0, 160.0, 120.0, 0.01, -0.001, 0.0005, -0.0003, 0.0001, -0.0001, 0.00005, -0.00002],
                [500.0, 520.0, 260.0, 210.0, 0.02, -0.002, 0.0004, -0.0002, 0.0002, -0.0001, 0.00003, -0.00001],
            ],
            device=device,
            dtype=dtype,
        )
        base = torch.tensor([[0.1, 0.2], [-0.2, 0.15], [0.05, -0.1]], device=device, dtype=dtype)
        points = base.expand(2, height, 3, 2).clone()

        distorted = distortion.distort(params, Vector2(points)).data
        assert distorted.shape == points.shape
        undistorted = distortion.undistort(params, Vector2(distorted)).data
        assert undistorted.shape == points.shape

        for b in range(2):
            expected_dist = distortion.distort(params[b], Vector2(points[b])).data
            expected_undist = distortion.undistort(params[b], Vector2(expected_dist)).data
            self.assert_close(distorted[b], expected_dist)
            self.assert_close(undistorted[b], expected_undist)

    def test_batched_single_point_distort_and_undistort(self, device, dtype):
        # A single (2,) point with batched (B, 12) camera parameters projects through each camera to (B, 2),
        # matching AffineTransform and KannalaBrandtK3Transform.
        distortion = BrownConradyTransform()
        params = torch.tensor(
            [
                [300.0, 320.0, 160.0, 120.0, 0.01, -0.001, 0.0005, -0.0003, 0.0001, -0.0001, 0.00005, -0.00002],
                [500.0, 520.0, 260.0, 210.0, 0.02, -0.002, 0.0004, -0.0002, 0.0002, -0.0001, 0.00003, -0.00001],
            ],
            device=device,
            dtype=dtype,
        )
        point = torch.tensor([0.1, 0.2], device=device, dtype=dtype)

        distorted = distortion.distort(params, Vector2(point)).data
        assert distorted.shape == (2, 2)
        undistorted = distortion.undistort(params, Vector2(distorted)).data
        assert undistorted.shape == (2, 2)

        for b in range(2):
            expected_dist = distortion.distort(params[b], Vector2(point)).data
            expected_undist = distortion.undistort(params[b], Vector2(expected_dist)).data
            self.assert_close(distorted[b], expected_dist)
            self.assert_close(undistorted[b], expected_undist)

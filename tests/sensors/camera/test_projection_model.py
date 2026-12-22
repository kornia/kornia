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

import torch

from kornia.geometry.camera import project_points_orthographic, unproject_points_orthographic
from kornia.geometry.vector import Vector2, Vector3
from kornia.sensors.camera.projection_model import OrthographicProjection, Z1Projection

from testing.base import BaseTester


class TestProjection(BaseTester):
    def test_project(self, device, dtype):
        projection = Z1Projection()
        # x != y in every point, so a swapped or shared coordinate changes the result.
        points = torch.tensor(
            [[0.0, 2.0, 1.0], [1.0, -1.0, 1.0], [6.0, 4.0, 2.0], [9.0, -3.0, 3.0]],
            device=device,
            dtype=dtype,
        )
        expected = torch.tensor([[0.0, 2.0], [1.0, -1.0], [3.0, 2.0], [3.0, -1.0]], device=device, dtype=dtype)
        self.assert_close(projection.project(Vector3(points)).data, expected)

    def test_unproject(self, device, dtype):
        projection = Z1Projection()
        points = torch.tensor([[0.0, 2.0], [1.0, -1.0], [3.0, 2.0], [3.0, -1.0]], device=device, dtype=dtype)
        expected = torch.tensor(
            [[0.0, 2.0, 1.0], [1.0, -1.0, 1.0], [6.0, 4.0, 2.0], [9.0, -3.0, 3.0]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(
            projection.unproject(
                Vector2(points),
                torch.tensor([1.0, 1.0, 2.0, 3.0], device=device, dtype=dtype),
            ).data,
            expected,
        )

    def test_unproject_trailing_unit_depth(self, device, dtype):
        # A (N, 1) depth, as unproject_points_z1 and OrthographicProjection accept, gives the (N,) result.
        projection = Z1Projection()
        points = torch.tensor([[0.0, 2.0], [1.0, -1.0], [3.0, 2.0], [3.0, -1.0]], device=device, dtype=dtype)
        depth = torch.tensor([1.0, 1.0, 2.0, 3.0], device=device, dtype=dtype)
        expected = torch.tensor(
            [[0.0, 2.0, 1.0], [1.0, -1.0, 1.0], [6.0, 4.0, 2.0], [9.0, -3.0, 3.0]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(projection.unproject(Vector2(points), depth[:, None]).data, expected)
        # N = 1 used to broadcast silently to (1, 1, 3).
        self.assert_close(projection.unproject(Vector2(points[:1]), depth[:1, None]).data, expected[:1])
        # Batched (B, N, 2) points with a (B, N, 1) depth.
        batched = projection.unproject(Vector2(points[None].repeat(2, 1, 1)), depth[None, :, None].repeat(2, 1, 1))
        self.assert_close(batched.data, expected[None].repeat(2, 1, 1))

    def test_convention_project_skips_the_divide_at_zero_depth_4267(self, device, dtype):
        # #4267: Z1Projection.project follows project_points_z1. On the camera plane the divide is skipped and
        # (x, y) comes back unchanged, a zero numerator included; a point behind the camera keeps the exact divide
        # (validity is #4555); a nan depth stays nan; an unbatched point takes the same rule.
        projection = Z1Projection()
        on_plane = projection.project(
            Vector3(torch.tensor([[1.0, 2.0, 0.0], [0.0, 2.0, 0.0]], device=device, dtype=dtype))
        )
        self.assert_close(
            on_plane.data, torch.tensor([[1.0, 2.0], [0.0, 2.0]], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )
        behind = projection.project(Vector3(torch.tensor([[1.0, 2.0, -4.0]], device=device, dtype=dtype)))
        self.assert_close(behind.data, torch.tensor([[-0.25, -0.5]], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        nan_depth = projection.project(Vector3(torch.tensor([[1.0, 2.0, float("nan")]], device=device, dtype=dtype)))
        assert torch.isnan(nan_depth.data).all()
        unbatched = projection.project(Vector3(torch.tensor([1.0, 2.0, 0.0], device=device, dtype=dtype)))
        self.assert_close(unbatched.data, torch.tensor([1.0, 2.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_unproject_scalar_depth(self, device, dtype):
        """Regression test: scalar depth must preserve device and dtype.

        PR #4340: Z1Projection.unproject used to build a CPU float32 tensor
        for python int/float depth, which raised RuntimeError on every
        accelerator and widened float16/bfloat16 results to float32.
        """
        projection = Z1Projection()
        points = Vector2(torch.tensor([[0.25, 0.5]], device=device, dtype=dtype))
        expected = projection.unproject(
            points,
            torch.tensor([4.0], device=device, dtype=dtype),
        ).data
        for depth in (4, 4.0):
            out = projection.unproject(points, depth)
            assert out.data.device.type == device.type, f"expected device {device.type}, got {out.data.device.type}"
            assert out.data.dtype == dtype, f"expected dtype {dtype}, got {out.data.dtype}"
            self.assert_close(out.data, expected, atol=0.0, rtol=0.0)


class TestOrthographicProjection(BaseTester):
    def test_orthographic_project_matches_geometry(self, device, dtype):
        projection = OrthographicProjection()
        points = torch.tensor(
            [[1.0, 2.0, 3.0], [-4.0, 5.0, 7.0]],
            device=device,
            dtype=dtype,
        )

        expected = project_points_orthographic(points)
        actual = projection.project(Vector3(points)).data

        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_orthographic_unproject_matches_geometry(self, device, dtype):
        projection = OrthographicProjection()
        points = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]],
            device=device,
            dtype=dtype,
        )
        depth = torch.tensor([5.0, 6.0], device=device, dtype=dtype)

        expected = unproject_points_orthographic(points, depth)
        actual = projection.unproject(Vector2(points), depth).data

        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

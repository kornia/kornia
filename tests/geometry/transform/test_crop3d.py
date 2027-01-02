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

import kornia
from kornia.core._compat import torch_version

from testing.base import (
    BaseTester,
    host_synchronizations,
    supports_bilinear_3d_grid_sample,
    supports_nearest_3d_grid_sample,
)


class TestCropAndResize3D(BaseTester):
    @staticmethod
    def _large_identity_volume(axis, device, dtype):
        # The last output voxel is 257 (bfloat16) or 2049 (float16), which the image dtype cannot hold exactly.
        length = 2050 if dtype == torch.float16 else 258
        ramp = (torch.arange(length, device=device) % 5).to(dtype) / 4
        volume = ramp.view(1, 1, length, 1, 1).expand(1, 1, length, 2, 3)
        volume = torch.cat([volume, 1 - volume]).movedim(2, axis + 2).contiguous()
        d, h, w = volume.shape[-3:]
        box = torch.tensor(
            [
                [
                    [0, 0, 0],
                    [w - 1, 0, 0],
                    [w - 1, h - 1, 0],
                    [0, h - 1, 0],
                    [0, 0, d - 1],
                    [w - 1, 0, d - 1],
                    [w - 1, h - 1, d - 1],
                    [0, h - 1, d - 1],
                ]
            ],
            device=device,
            dtype=torch.float64 if dtype == torch.float64 else torch.float32,
        )
        return volume, box

    @pytest.mark.parametrize("axis", [0, 1, 2], ids=["depth", "height", "width"])
    @pytest.mark.parametrize("align_corners", [False, True])
    def test_large_destination_keeps_identity(self, axis, align_corners, device, dtype):
        if not supports_nearest_3d_grid_sample(device, torch.promote_types(dtype, torch.float32)):
            pytest.skip("nearest 3D grid_sample is unavailable for this device and dtype")
        volume, box = self._large_identity_volume(axis, device, dtype)
        volume.requires_grad_()
        actual = kornia.geometry.transform.crop_and_resize3d(
            volume, box, volume.shape[-3:], interpolation="nearest", align_corners=align_corners
        )
        self.assert_close(actual, volume, rtol=0, atol=0)
        actual.sum().backward()
        self.assert_close(volume.grad, torch.ones_like(volume), rtol=0, atol=0)

        # Supplying both exact boxes already worked; generating the destination from size must agree with it.
        with torch.no_grad():
            explicit = kornia.geometry.transform.crop_by_boxes3d(
                volume, box, box, interpolation="nearest", align_corners=align_corners
            )
        self.assert_close(actual, explicit, rtol=0, atol=0)

    def test_dynamo_large_destination(self, device, dtype, torch_optimizer):
        if not supports_nearest_3d_grid_sample(device, torch.promote_types(dtype, torch.float32)):
            pytest.skip("nearest 3D grid_sample is unavailable for this device and dtype")
        volume, box = self._large_identity_volume(0, device, dtype)
        actual = torch_optimizer(kornia.geometry.transform.crop_and_resize3d)(
            volume, box, volume.shape[-3:], interpolation="nearest"
        )
        self.assert_close(actual, volume, rtol=0, atol=0)

    @pytest.mark.parametrize("operation", ["resize", "boxes"])
    def test_preserves_voxel_corners(self, device, dtype, operation):
        """The output corners sample the eight specified source voxels, without rounding the crop matrix."""
        volume = torch.zeros(1, 1, 16, 64, 64, device=device, dtype=dtype)
        for z in (2, 13):
            for y in (6, 50):
                for x in (4, 57):
                    volume[0, 0, z, y, x] = 1
        box = torch.tensor(
            [[[4, 6, 2], [57, 6, 2], [57, 50, 2], [4, 50, 2], [4, 6, 13], [57, 6, 13], [57, 50, 13], [4, 50, 13]]],
            device=device,
            dtype=dtype,
        )
        if operation == "resize":
            actual = kornia.geometry.transform.crop_and_resize3d(volume, box, (2, 2, 2), align_corners=True)
        else:
            destination = torch.tensor(
                [[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
                device=device,
                dtype=dtype,
            )
            actual = kornia.geometry.transform.crop_by_boxes3d(volume, box, destination, align_corners=True)
        self.assert_close(actual, torch.ones(1, 1, 2, 2, 2, device=device, dtype=dtype))

    def test_crop(self, device, dtype):
        inp = torch.arange(0.0, 64.0, device=device, dtype=dtype).view(1, 1, 4, 4, 4)

        depth, height, width = 2, 2, 2
        # The boxes are voxel coordinates, so they pin the sampling geometry regardless of
        # align_corners: the default (False) now returns the same voxels as align_corners=True,
        # which test_crop_batch pins for the same boxes on its first sample (#4503).
        # Snippet used to generate expected (identical to the call under test):
        #   inp = torch.arange(64.0).view(1, 1, 4, 4, 4)
        #   boxes = torch.tensor([[[0, 0, 1], [3, 0, 1], [3, 2, 1], [0, 2, 1],
        #                          [0, 0, 3], [3, 0, 3], [3, 2, 3], [0, 2, 3]]], dtype=torch.float32)
        #   expected = kornia.geometry.transform.crop_and_resize3d(inp, boxes, (2, 2, 2))
        # Pre-#4503 literal from the same snippet, when the 3D normalization was corner-aligned
        # whatever flag reached grid_sample and the default path therefore resampled off-centre:
        #   [[[[[25.1667, 27.1667], [30.5000, 32.5000]], [[46.5000, 48.5000], [51.8333, 53.8333]]]]]
        expected = torch.tensor(
            [[[[[16.0, 19.0], [24.0, 27.0]], [[48.0, 51.0], [56.0, 59.0]]]]],
            device=device,
            dtype=dtype,
        )

        boxes = torch.tensor(
            [[[0, 0, 1], [3, 0, 1], [3, 2, 1], [0, 2, 1], [0, 0, 3], [3, 0, 3], [3, 2, 3], [0, 2, 3]]],
            device=device,
            dtype=dtype,
        )  # 1x8x3

        patches = kornia.geometry.transform.crop_and_resize3d(inp, boxes, (depth, height, width))
        self.assert_close(patches, expected)

    def test_crop_batch(self, device, dtype):
        inp = torch.cat(
            [
                torch.arange(0.0, 64.0, device=device, dtype=dtype).view(1, 1, 4, 4, 4),
                torch.arange(0.0, 128.0, step=2, device=device, dtype=dtype).view(1, 1, 4, 4, 4),
            ],
            dim=0,
        )

        depth, height, width = 2, 2, 2
        expected = torch.tensor(
            [
                [[[[16.0000, 19.0000], [24.0000, 27.0000]], [[48.0000, 51.0000], [56.0000, 59.0000]]]],
                [[[[0.0000, 6.0000], [16.0000, 22.0000]], [[64.0000, 70.0000], [80.0000, 86.0000]]]],
            ],
            device=device,
            dtype=dtype,
        )

        boxes = torch.tensor(
            [
                [[0, 0, 1], [3, 0, 1], [3, 2, 1], [0, 2, 1], [0, 0, 3], [3, 0, 3], [3, 2, 3], [0, 2, 3]],
                [[0, 0, 0], [3, 0, 0], [3, 2, 0], [0, 2, 0], [0, 0, 2], [3, 0, 2], [3, 2, 2], [0, 2, 2]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x8x3

        patches = kornia.geometry.transform.crop_and_resize3d(inp, boxes, (depth, height, width), align_corners=True)
        self.assert_close(patches, expected)

    def test_gradcheck(self, device):
        img = torch.arange(0.0, 64.0, device=device, dtype=torch.float64).view(1, 1, 4, 4, 4)

        # Fractional corners on purpose. Trilinear sampling is not differentiable where a sample
        # lands exactly on a voxel centre, and with integer corners every sample does, under either
        # align_corners setting, so the numerical and analytical Jacobians disagree there. Before
        # #4503 this gradcheck passed with integer corners only because the default path sampled
        # off-centre by mistake.
        boxes = (
            torch.tensor(
                [[[0, 0, 1], [3, 0, 1], [3, 2, 1], [0, 2, 1], [0, 0, 3], [3, 0, 3], [3, 2, 3], [0, 2, 3]]],
                device=device,
                dtype=torch.float64,
            )
            + 0.25
        )  # 1x8x3

        self.gradcheck(kornia.geometry.transform.crop_and_resize3d, (img, boxes, (4, 3, 2)))

    def test_dynamo(self, device, dtype, torch_optimizer):
        # Define script
        op = kornia.geometry.transform.crop_and_resize3d
        op_script = torch_optimizer(op)

        img = torch.arange(0.0, 64.0, device=device, dtype=dtype).view(1, 1, 4, 4, 4)

        boxes = torch.tensor(
            [[[0, 0, 1], [3, 0, 1], [3, 2, 1], [0, 2, 1], [0, 0, 3], [3, 0, 3], [3, 2, 3], [0, 2, 3]]],
            device=device,
            dtype=dtype,
        )  # 1x8x3

        actual = op_script(img, boxes, (4, 3, 2))
        expected = op(img, boxes, (4, 3, 2))
        self.assert_close(actual, expected)


class TestCenterCrop3D(BaseTester):
    @pytest.mark.parametrize("crop_size", [(3, 5, 7), (5, 3, 7), (7, 3, 5)])
    def test_center_crop_357(self, crop_size, device, dtype):
        inp = torch.arange(0.0, 343.0, device=device, dtype=dtype).view(1, 1, 7, 7, 7)
        expected = inp[
            :,
            :,
            (inp.size(2) // 2 - crop_size[0] // 2) : (inp.size(2) // 2 + crop_size[0] // 2 + 1),
            (inp.size(3) // 2 - crop_size[1] // 2) : (inp.size(3) // 2 + crop_size[1] // 2 + 1),
            (inp.size(4) // 2 - crop_size[2] // 2) : (inp.size(4) // 2 + crop_size[2] // 2 + 1),
        ]
        out_crop = kornia.geometry.transform.center_crop3d(inp, crop_size, align_corners=True)
        self.assert_close(out_crop, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("crop_size", [(3, 5, 7), (5, 3, 7), (7, 3, 5)])
    def test_center_crop_357_batch(self, crop_size, device, dtype):
        inp = torch.cat(
            [
                torch.arange(0.0, 343.0, device=device, dtype=dtype).view(1, 1, 7, 7, 7),
                torch.arange(343.0, 686.0, device=device, dtype=dtype).view(1, 1, 7, 7, 7),
            ]
        )
        expected = inp[
            :,
            :,
            (inp.size(2) // 2 - crop_size[0] // 2) : (inp.size(2) // 2 + crop_size[0] // 2 + 1),
            (inp.size(3) // 2 - crop_size[1] // 2) : (inp.size(3) // 2 + crop_size[1] // 2 + 1),
            (inp.size(4) // 2 - crop_size[2] // 2) : (inp.size(4) // 2 + crop_size[2] // 2 + 1),
        ]
        out_crop = kornia.geometry.transform.center_crop3d(inp, crop_size, align_corners=True)
        self.assert_close(out_crop, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "shape, size, start",
        [
            ((3, 4, 5), (2, 3, 4), (0, 0, 0)),
            ((3, 4, 5), (2, 2, 2), (0, 1, 1)),
            ((5, 4, 6), (2, 3, 3), (1, 0, 1)),
        ],
    )
    def test_convention_center_crop3d_odd_margin_returns_a_sub_volume_6290(self, shape, size, start, device, dtype):
        # Odd margins on every axis. The crop starts at int(src / 2 - dst / 2), as in CenterCrop3D, and leaves the
        # extra voxel at the back/bottom/right, instead of resampling between voxels. The default align_corners=True
        # is the setting that reproduces an integer-voxel slice (see crop_and_resize3d's convention block).
        inp = torch.arange(float(shape[0] * shape[1] * shape[2]), device=device, dtype=dtype).view(1, 1, *shape) ** 2
        z, y, x = start
        expected = inp[..., z : z + size[0], y : y + size[1], x : x + size[2]]

        self.assert_close(kornia.geometry.transform.center_crop3d(inp, size), expected, atol=1e-4, rtol=1e-4)

    def test_gradcheck(self, device):
        img = torch.arange(0.0, 343.0, device=device, dtype=torch.float64).view(1, 1, 7, 7, 7)

        self.gradcheck(kornia.geometry.transform.center_crop3d, (img, (3, 5, 7)))

    @pytest.mark.skipif(
        torch_version() == "2.1.0",
        reason=(
            "https://github.com/pytorch/pytorch/issues/110680"
            " -  unsupported operand type(s) for @: 'FakeTensor' and 'FakeTensor' on `normalize_homography3d`"
        ),
    )
    def test_dynamo(self, device, dtype, torch_optimizer):
        # Define script
        op = kornia.geometry.transform.center_crop3d
        op_script = torch_optimizer(op)
        img = torch.ones(4, 3, 5, 6, 7, device=device, dtype=dtype)

        actual = op_script(img, (4, 3, 2))
        expected = kornia.geometry.transform.center_crop3d(img, (4, 3, 2))
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_convention_align_corners_default_is_true(self, device, dtype):
        # center_crop3d's align_corners default is True, not merely a value that every existing
        # test happens to pass explicitly. The default is pinned on the signature, because the
        # two settings no longer differ on an in-bounds crop: the crop box is given in voxel
        # coordinates, so both conventions resolve it to the same voxel centres (#4503). They
        # still differ in out-of-bounds handling only. Both must equal the plain integer slice.
        import inspect

        assert inspect.signature(kornia.geometry.transform.center_crop3d).parameters["align_corners"].default is True
        inp = torch.arange(0.0, 343.0, device=device, dtype=dtype).view(1, 1, 7, 7, 7)
        out_default = kornia.geometry.transform.center_crop3d(inp, (3, 3, 3))
        out_true = kornia.geometry.transform.center_crop3d(inp, (3, 3, 3), align_corners=True)
        out_false = kornia.geometry.transform.center_crop3d(inp, (3, 3, 3), align_corners=False)
        self.assert_close(out_default, out_true, rtol=1e-2, atol=1e-2)
        self.assert_close(out_true, out_false, rtol=1e-2, atol=1e-2)
        self.assert_close(out_false, inp[:, :, 2:5, 2:5, 2:5], rtol=1e-2, atol=1e-2)


class TestCropByBoxes3D(BaseTester):
    def test_crop_by_boxes3d_empty_batch_6266(self, device, dtype):
        inp = torch.empty(0, 3, 4, 5, 6, device=device, dtype=dtype, requires_grad=True)
        boxes = torch.empty(0, 8, 3, device=device, dtype=dtype, requires_grad=True)

        patches = kornia.geometry.transform.crop_by_boxes3d(inp, boxes, boxes)

        assert patches.shape == (0, 3, 0, 0, 0)
        assert patches.dtype == inp.dtype
        assert patches.device == inp.device
        patches.sum().backward()
        assert inp.grad.shape == inp.shape
        assert boxes.grad.shape == boxes.shape

    def test_crop_by_boxes3d_empty_batch_keeps_checks_6266(self, device, dtype):
        inp = torch.empty(0, 3, 4, 5, 6, device=device, dtype=dtype)
        boxes = torch.empty(0, 8, 3, device=device, dtype=dtype)
        one_box = torch.zeros(1, 8, 3, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="expected mode"):
            kornia.geometry.transform.crop_by_boxes3d(inp, boxes, boxes, interpolation="invalid")
        with pytest.raises(ValueError, match="same shape"):
            kornia.geometry.transform.crop_by_boxes3d(inp, one_box, boxes)

    def test_crop_by_boxes_no_resizing(self, device, dtype):
        inp = torch.arange(0.0, 343.0, device=device, dtype=dtype).view(1, 1, 7, 7, 7)
        src_box = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [3.0, 1.0, 1.0],
                    [3.0, 3.0, 1.0],
                    [1.0, 3.0, 1.0],
                    [1.0, 1.0, 2.0],
                    [3.0, 1.0, 2.0],
                    [3.0, 3.0, 2.0],
                    [1.0, 3.0, 2.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3
        dst_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [2.0, 2.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [2.0, 0.0, 1.0],
                    [2.0, 2.0, 1.0],
                    [0.0, 2.0, 1.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3

        expected = inp[:, :, 1:3, 1:4, 1:4]

        patches = kornia.geometry.transform.crop_by_boxes3d(inp, src_box, dst_box, align_corners=True)
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_crop_by_boxes_resizing(self, device, dtype):
        inp = torch.arange(0.0, 343.0, device=device, dtype=dtype).view(1, 1, 7, 7, 7)
        src_box = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [3.0, 1.0, 1.0],
                    [3.0, 3.0, 1.0],
                    [1.0, 3.0, 1.0],
                    [1.0, 1.0, 2.0],
                    [3.0, 1.0, 2.0],
                    [3.0, 3.0, 2.0],
                    [1.0, 3.0, 2.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3
        dst_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3

        expected = torch.tensor(
            [[[[[57.0000, 59.0000], [71.0000, 73.0000]], [[106.0000, 108.0000], [120.0000, 122.0000]]]]],
            device=device,
            dtype=dtype,
        )

        patches = kornia.geometry.transform.crop_by_boxes3d(inp, src_box, dst_box, align_corners=True)
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_dynamo(self, device, dtype, torch_optimizer):
        # Define script
        op = kornia.geometry.transform.crop_by_boxes3d
        op_script = torch_optimizer(op)
        # Define input
        inp = torch.randn((1, 1, 7, 7, 7), device=device, dtype=dtype)
        src_box = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [3.0, 1.0, 1.0],
                    [3.0, 3.0, 1.0],
                    [1.0, 3.0, 1.0],
                    [1.0, 1.0, 2.0],
                    [3.0, 1.0, 2.0],
                    [3.0, 3.0, 2.0],
                    [1.0, 3.0, 2.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3
        dst_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3

        actual = op_script(inp, src_box, dst_box, align_corners=True)
        expected = op(inp, src_box, dst_box, align_corners=True)
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_gradcheck(self, device):
        dtype = torch.float64
        inp = torch.randn((1, 1, 7, 7, 7), device=device, dtype=dtype)
        src_box = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [3.0, 1.0, 1.0],
                    [3.0, 3.0, 1.0],
                    [1.0, 3.0, 1.0],
                    [1.0, 1.0, 2.0],
                    [3.0, 1.0, 2.0],
                    [3.0, 3.0, 2.0],
                    [1.0, 3.0, 2.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3
        dst_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1x8x3

        self.gradcheck(
            kornia.geometry.transform.crop_by_boxes3d, (inp, src_box, dst_box), requires_grad=(True, False, False)
        )

    def test_convention_align_corners_default_is_false(self, device, dtype):
        # crop_by_boxes3d's align_corners default is False -- every other dedicated test in
        # this class passes align_corners=True explicitly, so the default itself was never
        # exercised until now. The default is pinned on the signature. The box extent
        # (1, 1, 1)..(2, 2, 2) reproduces the exact integer-voxel slice under BOTH settings now:
        # before #4503 the False default interpolated off-centre, because the 3D normalization
        # was corner-aligned whatever flag reached grid_sample.
        import inspect

        assert inspect.signature(kornia.geometry.transform.crop_by_boxes3d).parameters["align_corners"].default is False
        vol = torch.arange(64.0, device=device, dtype=dtype).view(1, 1, 4, 4, 4)
        src_box = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [2.0, 1.0, 1.0],
                    [2.0, 2.0, 1.0],
                    [1.0, 2.0, 1.0],
                    [1.0, 1.0, 2.0],
                    [2.0, 1.0, 2.0],
                    [2.0, 2.0, 2.0],
                    [1.0, 2.0, 2.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        dst_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        expected_slice = vol[:, :, 1:3, 1:3, 1:3]

        out_default = kornia.geometry.transform.crop_by_boxes3d(vol, src_box, dst_box)
        out_true = kornia.geometry.transform.crop_by_boxes3d(vol, src_box, dst_box, align_corners=True)
        out_false = kornia.geometry.transform.crop_by_boxes3d(vol, src_box, dst_box, align_corners=False)

        self.assert_close(out_default, out_false, rtol=1e-2, atol=1e-2)
        self.assert_close(out_true, expected_slice, rtol=1e-2, atol=1e-2)
        self.assert_close(out_default, expected_slice, rtol=1e-2, atol=1e-2)

    def test_convention_crop_by_transform_mat3d_direct(self, device, dtype):
        # crop_by_transform_mat3d has no direct test anywhere in this file -- it is only ever
        # exercised indirectly through crop_by_boxes3d. Pin it directly: align_corners=True
        # default, and out_size in (depth, height, width) order.
        inp = torch.arange(0.0, 64.0, device=device, dtype=dtype).view(1, 1, 4, 4, 4)
        transform = torch.tensor(
            [[[1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, -1.0], [0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        out_default = kornia.geometry.transform.crop_by_transform_mat3d(inp, transform, (2, 2, 2))
        out_true = kornia.geometry.transform.crop_by_transform_mat3d(inp, transform, (2, 2, 2), align_corners=True)
        expected = inp[:, :, 1:3, 1:3, 1:3]
        self.assert_close(out_default, out_true)
        self.assert_close(out_default, expected, rtol=1e-2, atol=1e-2)

    def test_convention_padding_mode_default_zeros_3d(self, device, dtype):
        # crop_by_transform_mat3d's padding_mode default is 'zeros': sampling past the volume
        # bounds fills with 0, not the edge value ('border' would).
        inp = torch.arange(1.0, 65.0, device=device, dtype=dtype).view(1, 1, 4, 4, 4)
        transform = torch.tensor(
            [[[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        out_default = kornia.geometry.transform.crop_by_transform_mat3d(inp, transform, (3, 3, 3), align_corners=True)
        out_zeros = kornia.geometry.transform.crop_by_transform_mat3d(
            inp, transform, (3, 3, 3), align_corners=True, padding_mode="zeros"
        )
        self.assert_close(out_default, out_zeros)

        # Intentionally unguarded on MPS: 3D grid_sample supports padding_mode='border' there;
        # only 2D grid_sample has the MPS 'border' limitation guarded elsewhere (see
        # testing/base.py's supports_2d_border_padding).
        out_border = kornia.geometry.transform.crop_by_transform_mat3d(
            inp, transform, (3, 3, 3), align_corners=True, padding_mode="border"
        )
        assert not torch.allclose(out_default, out_border, atol=1e-2, rtol=1e-2)

    def test_mismatched_batch_error_labels_dimensions_correctly(self, device, dtype):
        # Regression for #6402: the error message used to print depth as "height" and vice versa.
        inp = torch.rand(2, 1, 4, 4, 4, device=device, dtype=dtype)
        src_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [3.0, 3.0, 0.0],
                    [0.0, 3.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [3.0, 0.0, 3.0],
                    [3.0, 3.0, 3.0],
                    [0.0, 3.0, 3.0],
                ],
                [
                    [0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [3.0, 3.0, 0.0],
                    [0.0, 3.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [3.0, 0.0, 3.0],
                    [3.0, 3.0, 3.0],
                    [0.0, 3.0, 3.0],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        # Batch item 0: 2x3x4 (depth=2, height=3, width=4)
        # Batch item 1: 3x3x4 (depth=3, height=3, width=4)
        # Depths differ across the batch, so the error should mention "depth".
        dst_box = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [3.0, 2.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [3.0, 0.0, 1.0],
                    [3.0, 2.0, 1.0],
                    [0.0, 2.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [3.0, 2.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 2.0],
                    [3.0, 0.0, 2.0],
                    [3.0, 2.0, 2.0],
                    [0.0, 2.0, 2.0],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        # Heights are 3 and widths 4 in both items, so the match also pins the height and width labels.
        with pytest.raises(
            AssertionError,
            match=r"Got depth tensor\(\[2\., 3\.\].*, height tensor\(\[3\., 3\.\].* and width tensor\(\[4\., 4\.\]",
        ):
            kornia.geometry.transform.crop_by_boxes3d(inp, src_box, dst_box)

    @staticmethod
    def _axis_box(origin, size, device, dtype):
        x, y, z = origin
        d, h, w = size
        x1, y1, z1 = x + w - 1, y + h - 1, z + d - 1
        corners = [[x, y, z], [x1, y, z], [x1, y1, z], [x, y1, z], [x, y, z1], [x1, y, z1], [x1, y1, z1], [x, y1, z1]]
        return torch.tensor([corners], device=device, dtype=dtype)

    @pytest.mark.parametrize("d, h, w", [(3.0, 2.0, 2.0), (2.0, 3.0, 2.0), (2.0, 2.0, 3.0)])
    def test_crop_by_boxes3d_rejects_each_mismatched_axis(self, device, dtype, d, h, w):
        if not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("bilinear 3D grid_sample is unavailable for this device and dtype")
        inp = torch.rand(2, 1, 8, 8, 8, device=device, dtype=dtype)
        src = self._axis_box((1.0, 1.0, 1.0), (2.0, 2.0, 2.0), device, dtype).repeat(2, 1, 1)
        mismatched_dst = torch.cat(
            [
                self._axis_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), device, dtype),
                self._axis_box((0.0, 0.0, 0.0), (d, h, w), device, dtype),
            ],
            dim=0,
        )
        with pytest.raises(AssertionError, match="Cropping depth, height and width must be exact same in a batch"):
            kornia.geometry.transform.crop_by_boxes3d(inp, src, mismatched_dst)

    def test_crop3d_rejects_non_finite_boxes_and_sizes(self, device, dtype):
        if not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("bilinear 3D grid_sample is unavailable for this device and dtype")
        inp = torch.rand(2, 1, 8, 8, 8, device=device, dtype=dtype)
        src = self._axis_box((1.0, 1.0, 1.0), (2.0, 2.0, 2.0), device, dtype).repeat(2, 1, 1)
        valid_dst = self._axis_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), device, dtype)
        nan_dst = torch.full((1, 8, 3), float("nan"), device=device, dtype=dtype)
        with pytest.raises(AssertionError, match="finite"):
            kornia.geometry.transform.crop_by_boxes3d(inp[:1], src[:1], nan_dst)
        nan_second_dst = torch.cat([valid_dst, nan_dst], dim=0)
        with pytest.raises(AssertionError, match="finite"):
            kornia.geometry.transform.crop_by_boxes3d(inp, src, nan_second_dst)
        with pytest.raises(AssertionError, match="finite"):
            kornia.geometry.transform.crop_by_boxes3d(inp[:1], nan_dst, valid_dst)
        with pytest.raises(AssertionError, match="finite"):
            kornia.geometry.transform.crop_and_resize3d(inp[:1], src[:1], (float("nan"), 2, 2))
        with pytest.raises(AssertionError, match="finite"):
            kornia.geometry.transform.crop_and_resize3d(inp[:1], src[:1], (float("inf"), 2, 2))

    def test_crop3d_reduced_host_synchronizations(self, device, dtype):
        if not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("bilinear 3D grid_sample is unavailable for this device and dtype")
        inp = torch.rand(2, 2, 8, 8, 8, device=device, dtype=dtype)
        src = self._axis_box((1.0, 1.0, 1.0), (3, 4, 5), device, dtype).repeat(2, 1, 1)
        dst = self._axis_box((0.0, 0.0, 0.0), (3, 4, 5), device, dtype).repeat(2, 1, 1)
        flat_src = self._axis_box((1.0, 1.0, 1.0), (1, 4, 5), device, dtype).repeat(2, 1, 1)

        kornia.geometry.transform.crop3d._crop_by_boxes3d_to_size(
            inp, src, dst, (3, 4, 5), validate_src=False, validate_dst=False
        )
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as base_profile:
            kornia.geometry.transform.crop3d._crop_by_boxes3d_to_size(
                inp, src, dst, (3, 4, 5), validate_src=False, validate_dst=False
            )
        baseline_reads = sum(e.count for e in base_profile.key_averages() if e.key == "aten::_local_scalar_dense")

        ops = [
            (kornia.geometry.transform.crop_by_boxes3d, (inp, src, dst), (3, 4, 5), 6),
            (kornia.geometry.transform.crop_and_resize3d, (inp, src, (3, 4, 5)), (3, 4, 5), 4),
            (kornia.geometry.transform.crop_and_resize3d, (inp, flat_src, (1, 4, 5)), (1, 4, 5), 5),
            (kornia.geometry.transform.center_crop3d, (inp, (3, 4, 5)), (3, 4, 5), 3),
            (kornia.geometry.transform.center_crop3d, (inp, (1, 4, 5)), (1, 4, 5), 4),
        ]
        for fn, args, expected_size, cuda_limit in ops:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                out = fn(*args)
            assert out.shape == (2, 2, *expected_size)
            scalar_reads = sum(e.count for e in profile.key_averages() if e.key == "aten::_local_scalar_dense")
            assert scalar_reads <= baseline_reads
            with torch.device("meta"):
                self.assert_close(fn(*args), out)
            if device.type == "cuda":
                assert host_synchronizations(fn, *args) <= cuda_limit


class TestCrop3DSizeValidation:
    """Tests that 3D crop functions properly reject invalid size arguments."""

    def test_crop_and_resize3d_rejects_wrong_length(self, device, dtype):
        inp = torch.rand(1, 1, 4, 4, 4, device=device, dtype=dtype)
        boxes = torch.rand(1, 8, 3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="tuple/list of length 3"):
            kornia.geometry.transform.crop_and_resize3d(inp, boxes, (2, 2))

    def test_crop_and_resize3d_rejects_non_tuple(self, device, dtype):
        inp = torch.rand(1, 1, 4, 4, 4, device=device, dtype=dtype)
        boxes = torch.rand(1, 8, 3, device=device, dtype=dtype)
        with pytest.raises((ValueError, TypeError)):
            kornia.geometry.transform.crop_and_resize3d(inp, boxes, 2)

    def test_center_crop3d_rejects_wrong_length(self, device, dtype):
        inp = torch.rand(1, 1, 4, 4, 4, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="tuple/list of length 3"):
            kornia.geometry.transform.center_crop3d(inp, (2, 2))


class TestCrop3DAffineBoxes(BaseTester):
    # The box crops warp by an affine map, so they take only box pairs that an affine map relates (#6436).

    @staticmethod
    def _coordinate_volume(device, dtype):
        # each voxel stores its own (x, y, z), so a patch voxel reads the source point it was sampled at
        z, y, x = torch.meshgrid(*(torch.arange(10, device=device, dtype=dtype) for _ in range(3)), indexing="ij")
        return torch.stack([x, y, z])[None]

    @staticmethod
    def _box(origin, edges, device, dtype):
        # the parallelepiped origin + i * edges[0] + j * edges[1] + k * edges[2], in bbox_generator3d corner order
        unit = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
        origin_t = torch.tensor(origin, device=device, dtype=dtype)
        edges_t = torch.tensor(edges, device=device, dtype=dtype)
        weights = torch.tensor(unit, device=device, dtype=dtype)
        return (origin_t + weights @ edges_t)[None]

    def _skewed_box(self, device, dtype, corners=(1, 3), shift=1.0):
        # the box of #6436: an axis-aligned box with corners 1 and 3 raised by one voxel in y. Its edges along each
        # axis still span equal extents, so _validate_bbox3d accepts it, but it is not a parallelepiped. Raising
        # corners 4 and 6 instead keeps the corners the homography is solved from, 0, 1, 2, 5 and 7, on a cube.
        box = self._box((2, 2, 2), ((3, 0, 0), (0, 3, 0), (0, 0, 3)), device, dtype)
        for corner in corners:
            box[0, corner, 1] += shift
        return box

    @pytest.mark.parametrize("corners", [(1, 3), (4, 6)])
    def test_crop_and_resize3d_rejects_a_box_that_is_not_a_parallelepiped_6436(self, corners, device, dtype):
        volume = self._coordinate_volume(device, dtype)
        skewed = self._skewed_box(device, dtype, corners)
        with pytest.raises(AssertionError, match="affine map"):
            kornia.geometry.transform.crop_and_resize3d(volume, skewed, (5, 5, 5), align_corners=True)

        # one such box in a batch refuses the call
        cube = self._box((2, 2, 2), ((3, 0, 0), (0, 3, 0), (0, 0, 3)), device, dtype)
        with pytest.raises(AssertionError, match="affine map"):
            kornia.geometry.transform.crop_and_resize3d(
                volume.expand(2, -1, -1, -1, -1), torch.cat([cube, skewed]), (5, 5, 5), align_corners=True
            )

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="the half-precision tolerance admits a 0.1-voxel skew of a box this size"
    )
    @pytest.mark.parametrize("corners", [(1, 3), (4, 6)])
    def test_crop_and_resize3d_rejects_a_sub_voxel_skew_6436(self, corners, device, dtype):
        volume = self._coordinate_volume(device, dtype)
        skewed = self._skewed_box(device, dtype, corners, shift=0.1)
        with pytest.raises(AssertionError, match="affine map"):
            kornia.geometry.transform.crop_and_resize3d(volume, skewed, (4, 4, 4), align_corners=True)

    @pytest.mark.applies_to(
        dtypes=("float16", "bfloat16"), reason="the float32 tolerance of the other dtypes refuses this skew"
    )
    def test_crop_and_resize3d_keeps_the_half_tolerance_for_a_half_volume(self, device, dtype):
        # A half volume's boxes and matrix are solved in float32, but the check keeps the tolerance of the volume
        # dtype it had when they were rounded to it, so a box such a crop took before is still taken.
        volume = self._coordinate_volume(device, dtype)
        skewed = self._skewed_box(device, torch.float32, shift=0.1)
        patch = kornia.geometry.transform.crop_and_resize3d(volume, skewed, (4, 4, 4), align_corners=True)
        assert patch.dtype == dtype

    def test_crop_and_resize3d_takes_a_sheared_parallelepiped_onto_the_patch_corners_6436(self, device, dtype):
        volume = self._coordinate_volume(device, dtype)
        # _validate_bbox3d takes a parallelepiped whose first edge has no y component
        box = self._box((2, 2, 2), ((4, 0, 1), (1, 4, 0), (0, 1, 3)), device, dtype)
        patch = kornia.geometry.transform.crop_and_resize3d(volume, box, (4, 5, 5), align_corners=True)[0]
        corners = [(0, 0, 0), (0, 0, -1), (0, -1, -1), (0, -1, 0), (-1, 0, 0), (-1, 0, -1), (-1, -1, -1), (-1, -1, 0)]
        sampled = torch.stack([patch[:, k, j, i] for k, j, i in corners])
        self.assert_close(sampled, box[0])

    def test_crop_by_boxes3d_takes_translated_copies_of_any_box_6436(self, device, dtype):
        volume = self._coordinate_volume(device, dtype)
        skewed = self._skewed_box(device, dtype)
        patch = kornia.geometry.transform.crop_by_boxes3d(
            volume, skewed, skewed - 2, interpolation="nearest", align_corners=True
        )
        # a translation by (-2, -2, -2): the window of the size crop_by_boxes3d infers from dst_box, (4, 4, 4), read
        # from the source starting at voxel (2, 2, 2)
        self.assert_close(patch, volume[..., 2:6, 2:6, 2:6])

    def test_crop_by_boxes3d_rejects_boxes_no_affine_map_relates_6436(self, device, dtype):
        volume = self._coordinate_volume(device, dtype)
        cube = self._box((2, 2, 2), ((3, 0, 0), (0, 3, 0), (0, 0, 3)), device, dtype)
        skewed = self._skewed_box(device, dtype)
        with pytest.raises(AssertionError, match="affine map"):
            kornia.geometry.transform.crop_by_boxes3d(volume, cube, skewed - 2, align_corners=True)

    @pytest.mark.parametrize("region_dtype", ["bfloat16", "float16"])
    def test_crop_by_boxes3d_takes_fractional_corners_in_a_region_6573(self, region_dtype, device):
        # The two matrix products of the affine check ran in the region's dtype: in bfloat16 their rounding alone failed
        # the check on boxes with fractional corners, which pass outside it.
        if device.type not in ("cpu", "cuda", "mps"):
            pytest.skip("CPU, CUDA and MPS autocast")
        if device.type == "cuda" and region_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            pytest.skip("this CUDA device does not support bfloat16")
        volume = torch.rand(1, 1, 64, 64, 64, generator=torch.Generator().manual_seed(0)).to(device)
        edges = ((11, 0, 0), (0, 7, 0), (0, 0, 5))
        src = self._box((13.37, 27.81, 41.59), edges, device, torch.float32)
        dst = self._box((0, 0, 0), edges, device, torch.float32)
        expected = kornia.geometry.transform.crop_by_boxes3d(volume, src, dst, align_corners=True)
        with torch.autocast(device.type, dtype=getattr(torch, region_dtype)):
            actual = kornia.geometry.transform.crop_by_boxes3d(volume, src, dst, align_corners=True)
        assert actual.dtype == torch.float32
        # Exact: in and out of the region run the same arithmetic on one device.
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("region_dtype", ["bfloat16", "float16"])
    def test_crop_by_boxes3d_still_rejects_in_a_region_6573(self, region_dtype, device):
        if device.type not in ("cpu", "cuda", "mps"):
            pytest.skip("CPU, CUDA and MPS autocast")
        if device.type == "cuda" and region_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            pytest.skip("this CUDA device does not support bfloat16")
        volume = self._coordinate_volume(device, torch.float32)
        cube = self._box((2, 2, 2), ((3, 0, 0), (0, 3, 0), (0, 0, 3)), device, torch.float32)
        skewed = self._skewed_box(device, torch.float32)
        with (
            torch.autocast(device.type, dtype=getattr(torch, region_dtype)),
            pytest.raises(AssertionError, match="affine map"),
        ):
            kornia.geometry.transform.crop_by_boxes3d(volume, cube, skewed - 2, align_corners=True)


class TestCrop3DOneVoxelAxis(BaseTester):
    # A one-voxel axis makes the eight box corners coplanar, and solving the homography from them raised
    # torch.linalg.LinAlgError (#4747). The 3D augmentations stopped solving for it in #4705.

    @staticmethod
    def _box(origin, size, device, dtype):
        # the axis-aligned box of size = (d, h, w) voxels whose first corner is origin = (x, y, z)
        x, y, z = origin
        d, h, w = size
        x1, y1, z1 = x + w - 1, y + h - 1, z + d - 1
        corners = [[x, y, z], [x1, y, z], [x1, y1, z], [x, y1, z], [x, y, z1], [x1, y, z1], [x1, y1, z1], [x, y1, z1]]
        return torch.tensor([corners], device=device, dtype=dtype)

    @staticmethod
    def _skip_unsupported(device, dtype):
        if not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("bilinear 3D grid_sample is unavailable for this device and dtype")

    @pytest.mark.parametrize("size", [(1, 3, 4), (2, 1, 4), (2, 3, 1), (1, 1, 4), (1, 1, 1)])
    def test_center_crop3d_size_one_axis_4747(self, size, device, dtype):
        self._skip_unsupported(device, dtype)
        volume = torch.arange(120, device=device, dtype=dtype).view(1, 1, 4, 5, 6)
        d, h, w = size
        z, y, x = int(2 - d / 2), int(2.5 - h / 2), int(3 - w / 2)

        out = kornia.geometry.transform.center_crop3d(volume, size)

        self.assert_close(out, volume[..., z : z + d, y : y + h, x : x + w])

    @pytest.mark.parametrize("size", [(1, 3, 4), (2, 1, 4), (2, 3, 1), (1, 1, 1)])
    def test_box_crops_size_one_axis_4747(self, size, device, dtype):
        self._skip_unsupported(device, dtype)
        volume = torch.arange(240, device=device, dtype=dtype).view(2, 1, 4, 5, 6)
        # a different box for each volume of the batch
        boxes = torch.cat([self._box((1, 1, 0), size, device, dtype), self._box((2, 0, 1), size, device, dtype)])
        expected = torch.cat(
            [
                volume[:1, :, 0 : size[0], 1 : 1 + size[1], 1 : 1 + size[2]],
                volume[1:, :, 1 : 1 + size[0], 0 : size[1], 2 : 2 + size[2]],
            ]
        )

        out = kornia.geometry.transform.crop_and_resize3d(volume, boxes, size, align_corners=True)
        self.assert_close(out, expected)
        out = kornia.geometry.transform.crop_by_boxes3d(volume, boxes, boxes - boxes[:, :1], align_corners=True)
        self.assert_close(out, expected)

    @staticmethod
    def _skip_without_nearest(device, dtype):
        # a half volume samples in float32
        if not supports_nearest_3d_grid_sample(device, torch.promote_types(dtype, torch.float32)):
            pytest.skip("nearest 3D grid_sample is unavailable for this device and dtype")

    @staticmethod
    def _slice_index_volume(depth, device, dtype):
        # each depth slice holds its index mod 5, small integers every dtype holds exactly, so neighbours differ
        values = torch.arange(depth, device=device) % 5
        return values.to(dtype).view(1, 1, depth, 1, 1).expand(1, 1, depth, 2, 3)

    @pytest.mark.parametrize("z", [256, 257, 2048, 2049])
    def test_box_crops_flat_axis_far_from_origin_4747(self, z, device, dtype):
        # Past 256 (bfloat16) or 2048 (float16) the half types skip voxels, so a half box or transform would land on
        # a neighbouring slice; the boxes come in float32, as from a detector. Nearest keeps the check to which slice
        # is read: MPS solves the box in float32, which at z = 256 scales the map by 1.2e-4, so a bilinear crop that
        # touches the volume's edge blends in 2.4e-4 of the zero padding, for thick boxes as well.
        self._skip_without_nearest(device, dtype)
        volume = self._slice_index_volume(z + 2, device, dtype)
        box = self._box((0, 0, z), (1, 2, 3), device, torch.float32)

        out = kornia.geometry.transform.crop_by_boxes3d(
            volume, box, box - box[:, :1], interpolation="nearest", align_corners=True
        )
        assert out.dtype == dtype
        self.assert_close(out, volume[..., z : z + 1, :, :])

    @pytest.mark.parametrize("depth", [515, 4099])
    def test_center_crop3d_flat_axis_far_from_origin_4747(self, depth, device, dtype):
        # the centred slice is 257 (515) or 2049 (4099), neither a value of the half types
        self._skip_without_nearest(device, dtype)
        volume = self._slice_index_volume(depth, device, dtype)
        z = depth // 2

        out = kornia.geometry.transform.center_crop3d(volume, (1, 2, 3), interpolation="nearest")
        assert out.dtype == dtype
        self.assert_close(out, volume[..., z : z + 1, :, :])

    @pytest.mark.parametrize("z", [256, 257, 2048, 2049])
    def test_box_crops_thick_box_far_from_origin(self, z, device, dtype):
        # A two-voxel-deep box takes the same float32 solve. Rounded to a half type, its far face at z = 257
        # (bfloat16) or 2049 (float16) would land on the near one, a singular solve, and a box from 257 would read
        # slices 256 and 258.
        self._skip_without_nearest(device, dtype)
        volume = self._slice_index_volume(z + 3, device, dtype)
        box = self._box((0, 0, z), (2, 2, 3), device, torch.float32)
        expected = volume[..., z : z + 2, :, :]

        out = kornia.geometry.transform.crop_and_resize3d(
            volume, box, (2, 2, 3), interpolation="nearest", align_corners=True
        )
        assert out.dtype == dtype
        self.assert_close(out, expected)
        out = kornia.geometry.transform.crop_by_boxes3d(
            volume, box, box - box[:, :1], interpolation="nearest", align_corners=True
        )
        self.assert_close(out, expected)

    def test_thick_box_never_widens_4747(self, device, dtype, monkeypatch):
        # Computing both boxes pushes the fused solve kernel of compile(crop_by_boxes3d) past Metal's buffer limit at
        # B >= 2, so a crop with no one-voxel axis has to stay off the widening.
        self._skip_unsupported(device, dtype)

        def no_widening(src_box, dst_box):
            raise AssertionError("a crop with no one-voxel axis has no flat axis to widen")

        monkeypatch.setattr("kornia.geometry.transform.crop3d._widen_one_voxel_axes", no_widening)
        volume = torch.arange(120, device=device, dtype=dtype).view(1, 1, 4, 5, 6)
        box = self._box((1, 1, 1), (2, 2, 3), device, dtype)

        out = kornia.geometry.transform.crop_and_resize3d(volume, box, (2, 2, 3), align_corners=True)

        self.assert_close(out, volume[..., 1:3, 1:3, 1:4])

    @pytest.mark.parametrize("size", [(1, 2, 3), (2, 2, 3)])
    def test_integer_volume_still_raises_4747(self, size, device):
        # A float32 detour would crop it and truncate the samples: bilinear 11.0 returned as 10.
        volume = torch.arange(120, device=device, dtype=torch.uint8).view(1, 1, 4, 5, 6)
        box = self._box((1, 1, 1), size, device, torch.float32)
        with pytest.raises(ValueError, match="floating point"):
            kornia.geometry.transform.crop_and_resize3d(volume, box, size, align_corners=True)

    def test_crop_and_resize3d_resizes_the_other_axes_of_a_flat_box_4747(self, device, dtype):
        # The one-voxel depth keeps its place, and the (2, 3) face is resized to (3, 5), as for a 2-voxel-deep box.
        self._skip_unsupported(device, dtype)
        volume = torch.arange(120, device=device, dtype=dtype).view(1, 1, 4, 5, 6)
        flat = self._box((1, 1, 2), (1, 2, 3), device, dtype)
        two_deep = self._box((1, 1, 2), (2, 2, 3), device, dtype)
        expected = kornia.geometry.transform.crop_and_resize3d(volume, two_deep, (2, 3, 5), align_corners=True)

        out = kornia.geometry.transform.crop_and_resize3d(volume, flat, (1, 3, 5), align_corners=True)

        self.assert_close(out, expected[:, :, :1])

    @pytest.mark.parametrize(
        "box_size, size",
        [
            ((1, 2, 3), (3, 2, 3)),  # a one-voxel depth resized to 3 voxels
            ((2, 2, 3), (1, 2, 3)),  # 2 voxels resized to 1
            ((1, 1, 3), (3, 1, 3)),  # a one-voxel depth resized to 3 voxels, next to a one-voxel height kept
            ((2, 1, 3), (1, 1, 3)),  # 2 voxels resized to 1, next to a one-voxel height kept
        ],
    )
    def test_wart_one_voxel_axis_on_one_side_raises_4747(self, box_size, size, device, dtype):
        # The box homography is solved from src to dst and no invertible map relates a flat box and a thick one,
        # so these still raise.
        volume = torch.arange(120, device=device, dtype=dtype).view(1, 1, 4, 5, 6)
        box = self._box((1, 1, 1), box_size, device, dtype)
        with pytest.raises(torch.linalg.LinAlgError):
            kornia.geometry.transform.crop_and_resize3d(volume, box, size, align_corners=True)

    def test_gradcheck_flat_box_4747(self, device):
        # Finite differences move single corners off the flat box, so only the volume is gradchecked; the box
        # gradient is checked to be finite.
        dtype = torch.float64
        self._skip_unsupported(device, dtype)
        volume = (torch.arange(120, device=device, dtype=dtype) * 0.37).sin().view(1, 1, 4, 5, 6)
        flat = self._box((1.25, 1.5, 2.0), (1, 2, 3), device, dtype)

        self.gradcheck(
            kornia.geometry.transform.crop_and_resize3d,
            (volume, flat, (1, 3, 4), "bilinear", True),
            requires_grad=(True, False, False, False, False),
        )
        flat.requires_grad_(True)
        kornia.geometry.transform.crop_and_resize3d(volume, flat, (1, 3, 4), align_corners=True).sum().backward()
        assert flat.grad.isfinite().all()

    def test_dynamo_size_one_axis_4747(self, device, dtype, torch_optimizer):
        self._skip_unsupported(device, dtype)
        volume = torch.arange(240, device=device, dtype=dtype).view(2, 1, 4, 5, 6)
        op = torch_optimizer(kornia.geometry.transform.center_crop3d)

        self.assert_close(op(volume, (1, 3, 4)), kornia.geometry.transform.center_crop3d(volume, (1, 3, 4)))


class TestCenterCrop3DOneVoxelInputAxis6433(BaseTester):
    def test_convention_pads_around_the_axis(self, device, dtype):
        volume = (torch.arange(4, device=device, dtype=dtype) + 1).reshape(1, 1, 1, 2, 2)
        zero = torch.zeros_like(volume)
        out = kornia.geometry.transform.center_crop3d(volume, (3, 2, 2))
        self.assert_close(out, torch.cat((zero, volume, zero), dim=-3))

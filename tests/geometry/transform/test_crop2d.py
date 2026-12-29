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

import warnings

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import kornia
from kornia.core.exceptions import BaseError

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    deterministic_algorithms_on_cuda,
    dynamo_is_available,
    host_synchronizations,
    requires_torchscript,
    supports_bilinear_2d_grid_sample,
    torchscript_is_available,
)


class TestCropAndResize(BaseTester):
    def test_align_corners_true(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        height, width = 2, 3

        expected = torch.tensor([[[[6.0000, 6.5000, 7.0000], [10.0000, 10.5000, 11.0000]]]], device=device, dtype=dtype)

        boxes = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2

        # default should use align_coners True
        patches = kornia.geometry.transform.crop_and_resize(inp, boxes, (height, width))
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_align_corners_false(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        height, width = 2, 3
        # The box corners are pixel coordinates, so they pin the sampling geometry regardless of
        # align_corners: the box spans src x, y in [1, 2] and the 2x3 output samples pixel centers
        # at x = 1, 1.5, 2 and y = 1, 2 -- the same values the align_corners=True case produces.
        # Snippet used to generate expected (identical to the call under test):
        #   inp = torch.arange(1.0, 17.0).view(1, 1, 4, 4)
        #   boxes = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]])
        #   expected = kornia.geometry.transform.crop_and_resize(inp, boxes, (2, 3), align_corners=False)
        # Pre-#3945 literal from the same snippet (the #3650 correction matrix reparametrized the
        # crop for a grid convention warp_perspective did not actually use):
        #   [[[[6.7222, 7.1667, 7.6111], [9.3889, 9.8333, 10.2778]]]]
        expected = torch.tensor([[[[6.0, 6.5, 7.0], [10.0, 10.5, 11.0]]]], device=device, dtype=dtype)

        boxes = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2

        patches = kornia.geometry.transform.crop_and_resize(inp, boxes, (height, width), align_corners=False)
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_crop_batch(self, device, dtype):
        inp = torch.tensor(
            [
                [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]],
                [[[1.0, 5.0, 9.0, 13.0], [2.0, 6.0, 10.0, 14.0], [3.0, 7.0, 11.0, 15.0], [4.0, 8.0, 12.0, 16.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [[[[6.0, 7.0], [10.0, 11.0]]], [[[7.0, 15.0], [8.0, 16.0]]]], device=device, dtype=dtype
        )

        boxes = torch.tensor(
            [[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]], [[1.0, 2.0], [3.0, 2.0], [3.0, 3.0], [1.0, 3.0]]],
            device=device,
            dtype=dtype,
        )  # 2x4x2

        patches = kornia.geometry.transform.crop_and_resize(inp, boxes, (2, 2))
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_crop_non_parallel_box(self, device, dtype):
        # regression test for https://github.com/kornia/kornia/issues/3560:
        # boxes with non-parallel opposite sides need a perspective warp, not affine
        inp = torch.arange(1.0, 37.0, device=device, dtype=dtype).view(1, 1, 6, 6)

        boxes = torch.tensor(
            [[[1.0, 1.0], [4.0, 0.0], [5.0, 4.0], [0.0, 3.0]]], device=device, dtype=dtype
        )  # 1x4x2 trapezoid

        # Snippet used to generate expected (requires numpy only): solve the DLT for the
        # homography mapping output corners to the box corners, then bilinear-sample:
        #   import numpy as np
        #   img = np.arange(1.0, 37.0).reshape(6, 6)
        #   src = np.array([[1.0, 1.0], [4.0, 0.0], [5.0, 4.0], [0.0, 3.0]])
        #   dst = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
        #   A, b = [], []
        #   for (xs, ys), (xd, yd) in zip(src, dst):
        #       A += [[xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd], [0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd]]
        #       b += [xs, ys]
        #   H = np.append(np.linalg.solve(np.array(A), np.array(b)), 1.0).reshape(3, 3)
        #   expected = np.zeros((3, 3))
        #   for j in range(3):
        #       for i in range(3):
        #           p = H @ np.array([i, j, 1.0])
        #           x, y = p[0] / p[2], p[1] / p[2]
        #           x0, y0 = int(np.floor(x)), int(np.floor(y))
        #           ax, ay = x - x0, y - y0
        #           x1, y1 = min(x0 + 1, 5), min(y0 + 1, 5)
        #           expected[j, i] = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x1] * ax * (1 - ay)
        #                             + img[y1, x0] * (1 - ax) * ay + img[y1, x1] * ax * ay)
        expected = torch.tensor(
            [[[[8.0, 6.9, 5.0], [12.46875, 12.583333, 12.8125], [19.0, 22.055556, 30.0]]]],
            device=device,
            dtype=dtype,
        )

        patches = kornia.geometry.transform.crop_and_resize(inp, boxes, (3, 3))
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_crop_batch_broadcast(self, device, dtype):
        inp = torch.tensor(
            [
                [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]],
                [[[1.0, 5.0, 9.0, 13.0], [2.0, 6.0, 10.0, 14.0], [3.0, 7.0, 11.0, 15.0], [4.0, 8.0, 12.0, 16.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [[[[6.0, 7.0], [10.0, 11.0]]], [[[6.0, 10.0], [7.0, 11.0]]]], device=device, dtype=dtype
        )

        boxes = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2

        patches = kornia.geometry.transform.crop_and_resize(inp, boxes, (2, 2))
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    def test_gradcheck(self, device):
        img = torch.rand(1, 2, 5, 4, device=device, dtype=torch.float64)

        boxes = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=torch.float64)

        self.gradcheck(
            kornia.geometry.transform.crop_and_resize, (img, boxes, (4, 2)), requires_grad=(True, False, False)
        )

    def test_dynamo(self, device, dtype, torch_optimizer):
        # Define script
        op = kornia.geometry.transform.crop_and_resize
        op_optimized = torch_optimizer(op)
        # Define input
        img = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )
        boxes = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2

        crop_height, crop_width = 4, 2
        actual = op_optimized(img, boxes, (crop_height, crop_width))
        expected = op(img, boxes, (crop_height, crop_width))
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_convention_single_image_does_not_broadcast_over_boxes(self, device, dtype):
        # A single box broadcasts over a batch of images (test_crop_batch_broadcast), but a single
        # image does not broadcast over a batch of boxes: it raises.
        inp_one = torch.arange(0.0, 16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        two_boxes = torch.tensor(
            [[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        with pytest.raises(RuntimeError):
            kornia.geometry.transform.crop_and_resize(inp_one, two_boxes, (2, 2))

    def test_convention_padding_mode_default_zeros(self, device, dtype):
        # crop_and_resize's padding_mode default is 'zeros': a box sampling outside the image
        # bounds fills the out-of-bounds region with 0, not the edge value ('border' would).
        inp = torch.arange(1.0, 17.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        boxes = torch.tensor([[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]], device=device, dtype=dtype)

        out_default = kornia.geometry.transform.crop_and_resize(inp, boxes, (3, 3))
        # Snippet used to generate expected (independent F.grid_sample call, not through
        # crop_and_resize's own box-to-grid machinery):
        # import torch.nn.functional as F
        # inp = torch.arange(1.0, 17.0).view(1, 1, 4, 4)
        # xs = ys = torch.tensor([-1.0, 0.0, 1.0])
        # gx, gy = 2 * xs / (4 - 1) - 1, 2 * ys / (4 - 1) - 1
        # grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1).unsqueeze(0)
        # expected = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        expected_zeros = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 5.0, 6.0]]]], device=device, dtype=dtype
        )
        self.assert_close(out_default, expected_zeros, rtol=1e-2, atol=1e-2)

    def test_float32_box_on_a_half_image_keeps_its_far_corner(self, device, dtype):
        # A float32 full-image box with an output of the image size is an identity crop in every dtype. The
        # destination corners follow the box dtype: built in the image dtype, the far corner n - 1 rounded (bfloat16
        # 257 -> 256, float16 2049 -> 2048) on the destination side only, which stretched the crop by n - 1 : n - 2
        # and moved the last columns by up to 15. 2050 is the first float16 size whose far corner rounds.
        n = 2050 if dtype == torch.float16 else 258
        image = (torch.arange(n, device=device, dtype=torch.float32) % 16).expand(1, 1, n, n).to(dtype)
        box = torch.tensor([[[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]]], device=device, dtype=torch.float32)
        out = kornia.geometry.transform.crop_and_resize(image, box, (n, n))
        assert out.dtype == dtype
        self.assert_close(out, image)

    def test_float32_box_on_a_half_image_keeps_its_fraction(self, device, dtype):
        # The source corners keep a float32 box's precision for a half image. Rounded to bfloat16 (271.6 -> 272,
        # 261.3 -> 262) the box moved, and the crop of a random image was 0.60 off the float32 crop of the same image;
        # kept in float32 the two differ by the output rounding only (0.002 in bfloat16).
        image = torch.rand(1, 1, 300, 300, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dtype)
        box = torch.tensor([[[10.3, 20.7], [261.3, 20.7], [261.3, 271.6], [10.3, 271.6]]], device=device)
        out = kornia.geometry.transform.crop_and_resize(image, box, (64, 64))
        expected = kornia.geometry.transform.crop_and_resize(image.float(), box, (64, 64))
        assert out.dtype == dtype
        self.assert_close(out.float(), expected, rtol=0.0, atol=1e-2)


class TestCenterCrop(BaseTester):
    def test_empty_slice_module_keeps_image_gradient_4429(self, device, dtype):
        image = torch.empty(0, 3, 6, 8, device=device, dtype=dtype, requires_grad=True)
        output = kornia.geometry.transform.CenterCrop2D((4, 5))(image)
        assert output.shape == (0, 3, 4, 5)
        output.sum().backward()
        self.assert_close(image.grad, torch.empty_like(image))

    def test_invalid_size_type(self):
        with pytest.raises(TypeError, match="Expected int or tuple\\[int, int\\]"):
            kornia.geometry.transform.CenterCrop2D([4, 6])

    def test_center_crop_h2_w4(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor([[[[5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]]], device=device, dtype=dtype)

        out_crop = kornia.geometry.transform.center_crop(inp, (2, 4))
        self.assert_close(out_crop, expected, rtol=1e-4, atol=1e-4)
        self.assert_close(kornia.geometry.transform.CenterCrop2D((2, 4))(inp), expected, rtol=1e-4, atol=1e-4)

    def test_center_crop_h4_w2(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        height, width = 4, 2
        expected = torch.tensor([[[[2.0, 3.0], [6.0, 7.0], [10.0, 11.0], [14.0, 15.0]]]], device=device, dtype=dtype)

        out_crop = kornia.geometry.transform.center_crop(inp, (height, width))
        self.assert_close(out_crop, expected, rtol=1e-4, atol=1e-4)
        self.assert_close(kornia.geometry.transform.CenterCrop2D((height, width))(inp), expected, rtol=1e-4, atol=1e-4)

    def test_center_crop_h4_w2_batch(self, device, dtype):
        inp = torch.tensor(
            [
                [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]],
                [[[1.0, 5.0, 9.0, 13.0], [2.0, 6.0, 10.0, 14.0], [3.0, 7.0, 11.0, 15.0], [4.0, 8.0, 12.0, 16.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [
                [[[2.0, 3.0], [6.0, 7.0], [10.0, 11.0], [14.0, 15.0]]],
                [[[5.0, 9.0], [6.0, 10.0], [7.0, 11.0], [8.0, 12.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        out_crop = kornia.geometry.transform.center_crop(inp, (4, 2))
        self.assert_close(out_crop, expected, rtol=1e-4, atol=1e-4)
        self.assert_close(kornia.geometry.transform.CenterCrop2D((4, 2))(inp), expected, rtol=1e-4, atol=1e-4)

    def test_gradcheck(self, device):
        img = torch.rand(1, 2, 5, 4, device=device, dtype=torch.float64)

        self.gradcheck(kornia.geometry.transform.center_crop, (img, (4, 2)))
        self.gradcheck(kornia.geometry.transform.CenterCrop2D((4, 2)), (img))

    def test_dynamo(self, device, dtype, torch_optimizer):
        # Define script
        op = kornia.geometry.transform.center_crop
        op_script = torch_optimizer(op)
        # Define input
        img = torch.ones(1, 2, 5, 4, device=device, dtype=dtype)

        actual = op_script(img, (4, 2))
        expected = op(img, (4, 2))
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_convention_align_corners_ignored_for_an_in_bounds_crop(self, device, dtype):
        # CenterCrop2D's align_corners constructor arg has NO effect under the default
        # cropping_mode='slice' (pure integer-index slicing, no resampling). Under
        # cropping_mode='resample' it also has no effect for a crop that samples strictly
        # in bounds: the crop box is specified in pixel coordinates, so both align_corners
        # conventions must resolve it to the same pixel centers (#3904). align_corners still
        # selects grid_sample's convention, which shows up only in out-of-bounds handling.
        inp = torch.arange(0.0, 16.0, device=device, dtype=dtype).view(1, 1, 4, 4)

        out_slice_true = kornia.geometry.transform.CenterCrop2D((2, 2), align_corners=True, cropping_mode="slice")(inp)
        out_slice_false = kornia.geometry.transform.CenterCrop2D((2, 2), align_corners=False, cropping_mode="slice")(
            inp
        )
        self.assert_close(out_slice_true, out_slice_false)

        out_resample_true = kornia.geometry.transform.CenterCrop2D(
            (2, 2), align_corners=True, cropping_mode="resample"
        )(inp)
        out_resample_false = kornia.geometry.transform.CenterCrop2D(
            (2, 2), align_corners=False, cropping_mode="resample"
        )(inp)
        # dtype-aware default rather than a fixed 1e-4: align_corners=True normalizes by 2 / (size - 1),
        # which is 2/3 for this 4x4 input and so is not exactly representable at half precision, leaving
        # the True result a fraction of a pixel off the exact slice that the False result hits exactly
        self.assert_close(out_resample_true, out_resample_false)
        # and both agree with the plain integer-index slice of the same region
        self.assert_close(out_resample_false, inp[:, :, 1:3, 1:3], atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("size", [(1, 3), (3, 1), (1, 1)])
    def test_convention_center_crop_accepts_a_size_one_axis_4751(self, size, device, dtype):
        # A crop is a translation. Solving the perspective system from the box vertices instead returned a
        # matrix of NaNs here, because a size-1 axis makes the vertices collinear.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(25.0, device=device, dtype=dtype).view(1, 1, 5, 5)
        top, left = (5 - size[0]) // 2, (5 - size[1]) // 2
        expected = inp[..., top : top + size[0], left : left + size[1]]

        self.assert_close(kornia.geometry.transform.center_crop(inp, size), expected, atol=1e-4, rtol=1e-4)
        self.assert_close(
            kornia.geometry.transform.CenterCrop2D(size, cropping_mode="resample")(inp), expected, atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize(
        "size, top, left",
        [((3, 4), 0, 0), ((2, 2), 1, 1), ((1, 3), 1, 1), ((4, 2), 0, 1)],
    )
    def test_convention_center_crop_odd_margin_returns_a_sub_image_6290(
        self, size, top, left, mode, align_corners, device, dtype
    ):
        # A 4x5 image with an odd margin on at least one axis. The crop starts at int(src / 2 - dst / 2), as in
        # CenterCrop2D, and leaves the extra pixel at the bottom/right. A fractional start resampled between
        # pixels instead, so bilinear blended neighbours and nearest picked an arbitrary side. In 2D both
        # align_corners conventions resolve the pixel-coordinate box to the same pixel centres (#3904).
        if mode == "bilinear" and not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(20.0, device=device, dtype=dtype).view(1, 1, 4, 5) ** 2
        expected = inp[..., top : top + size[0], left : left + size[1]]

        out = kornia.geometry.transform.center_crop(inp, size, mode=mode, align_corners=align_corners)
        self.assert_close(out, expected, atol=1e-4, rtol=1e-4)
        self.assert_close(out, kornia.geometry.transform.CenterCrop2D(size)(inp), atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("align_corners", [True, False])
    def test_convention_center_crop_oversized_odd_margin_pads_bottom_right_6290(self, align_corners, device, dtype):
        # A size larger than the input pads. With a negative odd margin the start is int(src / 2 - dst / 2), not
        # (src - dst) // 2: -1 rather than -2 on the width (margin -3) and 0 rather than -1 on the height (margin
        # -1). So the extra padding pixel is at the bottom/right, as in CenterCrop2D(cropping_mode="resample").
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]], device=device, dtype=dtype)
        expected = torch.tensor(
            [[[[0.0, 1.0, 2.0, 3.0, 0.0, 0.0], [0.0, 4.0, 5.0, 6.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]],
            device=device,
            dtype=dtype,
        )

        out = kornia.geometry.transform.center_crop(inp, (3, 6), align_corners=align_corners)
        self.assert_close(out, expected, atol=1e-4, rtol=1e-4)
        resample = kornia.geometry.transform.CenterCrop2D((3, 6), align_corners=align_corners, cropping_mode="resample")
        self.assert_close(out, resample(inp), atol=1e-4, rtol=1e-4)

    def test_center_crop_forwards_mode_padding_mode_and_align_corners(self, device, dtype):
        # center_crop hands mode, padding_mode and align_corners on to the warp. The crop is a whole-pixel
        # translation, so mode does not change an in-bounds crop: both modes return the same slice.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = (torch.arange(25, device=device, dtype=dtype) ** 2).view(1, 1, 5, 5)
        self.assert_close(kornia.geometry.transform.center_crop(inp, (2, 2)), inp[..., 1:3, 1:3])
        self.assert_close(kornia.geometry.transform.center_crop(inp, (2, 2), mode="nearest"), inp[..., 1:3, 1:3])

        # A 4x4 crop of a 2x2 image samples pixels -1..2, outside the image on every side.
        small = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], device=device, dtype=dtype)
        replicated = torch.tensor(
            [[[[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0], [3.0, 3.0, 4.0, 4.0]]]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(kornia.geometry.transform.center_crop(small, (4, 4), padding_mode="border"), replicated)
        # reflection mirrors about the edge pixel centres under align_corners=True and about the image border
        # under align_corners=False, so the two settings disagree outside the image.
        mirrored = torch.tensor(
            [[[[4.0, 3.0, 4.0, 3.0], [2.0, 1.0, 2.0, 1.0], [4.0, 3.0, 4.0, 3.0], [2.0, 1.0, 2.0, 1.0]]]],
            device=device,
            dtype=dtype,
        )
        reflected = kornia.geometry.transform.center_crop(small, (4, 4), padding_mode="reflection", align_corners=True)
        self.assert_close(reflected, mirrored)
        reflected = kornia.geometry.transform.center_crop(small, (4, 4), padding_mode="reflection", align_corners=False)
        self.assert_close(reflected, replicated)

    @staticmethod
    def _wide_image_and_its_center(device, dtype):
        # A 3x3 window of a 517 x 517 image starts at pixel 257 (2049 of 4101 x 4101 for float16), the first integer
        # that bfloat16 (float16) cannot hold: in the image dtype it rounded to 256 (2048). Each pixel holds
        # 8 * (row % 7) + col % 7, which the half types hold exactly, so a window one pixel off has other values.
        n, start = (4101, 2049) if dtype == torch.float16 else (517, 257)
        index = (torch.arange(n, device=device) % 7).to(dtype)
        image = (8 * index[:, None] + index).view(1, 1, n, n)
        return image, image[..., start : start + 3, start : start + 3]

    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    def test_center_crop_of_a_wide_half_image_starts_at_its_offset(self, mode, device, dtype):
        image, expected = self._wide_image_and_its_center(device, dtype)
        out = kornia.geometry.transform.center_crop(image, (3, 3), mode=mode)
        assert out.dtype == dtype
        self.assert_close(out, expected)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_center_crop2d_of_a_wide_half_image_starts_at_its_offset(self, cropping_mode, device, dtype):
        # The slice mode got the box 256..260 (2048..2052), five pixels wide, and resized it to 3x3.
        image, expected = self._wide_image_and_its_center(device, dtype)
        out = kornia.geometry.transform.CenterCrop2D((3, 3), resample="nearest", cropping_mode=cropping_mode)(image)
        assert out.dtype == dtype
        self.assert_close(out, expected)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.skipif(not hasattr(torch.compiler, "is_exporting"), reason="needs torch.compiler.is_exporting")
    @pytest.mark.parametrize("window", ["3x3", "one row"])
    def test_exported_center_crop2d_of_a_wide_half_image_starts_at_its_offset(self, window, device, dtype):
        # Under torch.export the slice mode resamples the box through crop_by_indices' export path, which cast the
        # box and the destination corners to the image dtype too: the start 257 (2049) moved the 3x3 window, and the
        # far destination corner 257 (2049) of a row 258 (2050) pixels wide stretched it.
        image, expected = self._wide_image_and_its_center(device, dtype)
        size = (3, 3)
        if window == "one row":
            # starts at row 258 and column 129 (2050 and 1025 for float16), which the half types hold
            size, top, left = ((1, 2050), 2050, 1025) if dtype == torch.float16 else ((1, 258), 258, 129)
            expected = image[..., top : top + 1, left : left + size[1]]
        out = torch.export.export(kornia.geometry.transform.CenterCrop2D(size), (image,)).module()(image)
        assert out.dtype == dtype
        self.assert_close(out, expected)

    # A 4x5 input: overflow on the right only, on every side, with odd margins, and on one axis while the other crops.
    _larger_sizes_6312 = [(4, 6), (6, 6), (5, 7), (2, 7), (7, 3)]

    @pytest.mark.parametrize("size", _larger_sizes_6312)
    def test_center_crop2d_slice_larger_than_input_matches_resample_6312(self, size, device, dtype):
        # The slice mode wrapped the negative start and stretched the wrong pixels; it must zero-pad as resample does.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(1.0, 21.0, device=device, dtype=dtype).view(1, 1, 4, 5).repeat(2, 3, 1, 1)
        out_slice = kornia.geometry.transform.CenterCrop2D(size)(inp)
        out_resample = kornia.geometry.transform.CenterCrop2D(size, cropping_mode="resample")(inp)
        assert out_slice.shape == (2, 3, *size)
        self.assert_close(out_slice, out_resample)

    @pytest.mark.parametrize("size", _larger_sizes_6312)
    def test_dynamo_center_crop2d_slice_larger_than_input_6312(self, size, device, dtype, torch_optimizer):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(1.0, 21.0, device=device, dtype=dtype).view(1, 1, 4, 5)
        out = torch_optimizer(kornia.geometry.transform.CenterCrop2D(size), fullgraph=True)(inp)
        self.assert_close(out, kornia.geometry.transform.CenterCrop2D(size, cropping_mode="resample")(inp))


class TestCropByBoxes(BaseTester):
    def test_crop_by_boxes_empty_batch_6266(self, device, dtype):
        inp = torch.empty(0, 3, 5, 4, device=device, dtype=dtype, requires_grad=True)
        boxes = torch.empty(0, 4, 2, device=device, dtype=dtype, requires_grad=True)

        patches = kornia.geometry.transform.crop_by_boxes(inp, boxes, boxes)

        assert patches.shape == (0, 3, 0, 0)
        assert patches.dtype == inp.dtype
        assert patches.device == inp.device
        patches.sum().backward()
        assert inp.grad.shape == inp.shape
        assert boxes.grad.shape == boxes.shape

    def test_crop_by_boxes_empty_batch_keeps_checks_6266(self, device, dtype):
        inp = torch.empty(0, 3, 5, 4, device=device, dtype=dtype)
        boxes = torch.empty(0, 4, 2, device=device, dtype=dtype)
        one_box = torch.zeros(1, 4, 2, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="expected mode"):
            kornia.geometry.transform.crop_by_boxes(inp, boxes, boxes, mode="invalid")
        with pytest.raises(ValueError, match="expected padding_mode"):
            kornia.geometry.transform.crop_by_boxes(inp, boxes, boxes, padding_mode="invalid")
        with pytest.raises(BaseError, match="Source data shape"):
            kornia.geometry.transform.crop_by_boxes(inp, one_box, boxes)

    def test_crop_by_boxes_no_resizing(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        src = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2

        dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)  # 1x4x2

        expected = torch.tensor([[[[6.0, 7.0], [10.0, 11.0]]]], device=device, dtype=dtype)

        patches = kornia.geometry.transform.crop_by_boxes(inp, src, dst)
        self.assert_close(patches, expected)

    def test_crop_by_boxes_resizing(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        src = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2

        dst = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)  # 1x4x2

        expected = torch.tensor([[[[6.0, 6.5, 7.0], [10.0, 10.5, 11.0]]]], device=device, dtype=dtype)

        patches = kornia.geometry.transform.crop_by_boxes(inp, src, dst)
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("validate_boxes", [True, False])
    def test_validate_boxes_is_deprecated_and_ignored_6401(self, validate_boxes, device, dtype):
        # `validate_boxes` is read nowhere: the boxes are not validated, whatever its value. It now warns when
        # passed, and the result stays what the call without it returns.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        src = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2
        dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)  # 1x4x2
        expected = kornia.geometry.transform.crop_by_boxes(inp, src, dst)

        with pytest.warns(DeprecationWarning, match="validate_boxes") as record:
            out = kornia.geometry.transform.crop_by_boxes(inp, src, dst, validate_boxes=validate_boxes)

        # The warning names the caller's line, not a line inside kornia.
        assert [w.filename for w in record if "validate_boxes" in str(w.message)] == [__file__]
        self.assert_close(out, expected)

    def test_validate_boxes_positional_is_deprecated_6401(self, device, dtype):
        # It is the seventh parameter, so a caller can also pass it by position.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        src = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2
        dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)  # 1x4x2
        expected = kornia.geometry.transform.crop_by_boxes(inp, src, dst)

        with pytest.warns(DeprecationWarning, match="validate_boxes"):
            out = kornia.geometry.transform.crop_by_boxes(inp, src, dst, "bilinear", "zeros", True, True)

        self.assert_close(out, expected)

    @pytest.mark.parametrize("kwargs", [{}, {"validate_boxes": None}], ids=["omitted", "none"])
    def test_no_warning_without_validate_boxes_6401(self, kwargs, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        src = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2
        dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)  # 1x4x2

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            kornia.geometry.transform.crop_by_boxes(inp, src, dst, **kwargs)

    @requires_torchscript
    def test_scriptable_with_the_validate_boxes_deprecation_6401(self, device, dtype):
        # The deprecation warning must not take `crop_by_boxes` out of TorchScript: it scripted before #6401, and
        # the scripted call matches eager.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        src = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)  # 1x4x2
        dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)  # 1x4x2

        scripted = torch.jit.script(kornia.geometry.transform.crop_by_boxes)

        self.assert_close(scripted(inp, src, dst), kornia.geometry.transform.crop_by_boxes(inp, src, dst))

    @pytest.mark.parametrize("validate_boxes", [None, True, False])
    def test_convention_boxes_are_not_validated_6401(self, validate_boxes, device, dtype):
        # A trapezoid is not a rectangle, and `crop_by_boxes` does not require one: it maps `src_box` onto
        # `dst_box` by a perspective transform. No value of `validate_boxes` makes it reject this box, so
        # validating by default would change a result that works today.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(36.0, device=device, dtype=dtype).view(1, 1, 6, 6)
        src = torch.tensor([[[1.0, 1.0], [4.0, 1.0], [5.0, 4.0], [0.0, 4.0]]], device=device, dtype=dtype)  # 1x4x2
        dst = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]], device=device, dtype=dtype)  # 1x4x2
        expected = kornia.geometry.transform.crop_by_boxes(inp, src, dst)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            out = kornia.geometry.transform.crop_by_boxes(inp, src, dst, validate_boxes=validate_boxes)

        assert out.shape == (1, 1, 4, 4)
        assert out.isfinite().all()
        self.assert_close(out, expected)

    @pytest.mark.parametrize("size", [(1, 3), (3, 1), (1, 1)])
    def test_convention_size_one_axis_4747(self, size, device, dtype):
        # A size-1 axis makes the box vertices collinear, and solving the perspective system from them returned
        # a matrix of NaNs. crop_and_resize takes the same path.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(20.0, device=device, dtype=dtype).view(1, 1, 4, 5)
        h, w = size
        src = torch.tensor([[[1.0, 1.0], [w, 1.0], [w, h], [1.0, h]]], device=device, dtype=dtype)
        dst = torch.tensor([[[0.0, 0.0], [w - 1, 0.0], [w - 1, h - 1], [0.0, h - 1]]], device=device, dtype=dtype)
        expected = inp[..., 1 : 1 + h, 1 : 1 + w]

        self.assert_close(kornia.geometry.transform.crop_by_boxes(inp, src, dst), expected)
        self.assert_close(kornia.geometry.transform.crop_and_resize(inp, src, size), expected)

    def test_crop_and_resize_scales_the_other_axis_of_a_size_one_box_4747(self, device, dtype):
        # The size-1 row keeps its place and the 3-pixel width is stretched to 5, as for a 2-row box.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(20.0, device=device, dtype=dtype).view(1, 1, 4, 5)
        row = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 1.0], [1.0, 1.0]]], device=device, dtype=dtype)
        two_rows = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)
        expected = kornia.geometry.transform.crop_and_resize(inp, two_rows, (2, 5))[..., :1, :]

        self.assert_close(kornia.geometry.transform.crop_and_resize(inp, row, (1, 5)), expected, atol=1e-4, rtol=1e-4)

    def test_crop_and_resize_scales_the_other_axis_of_a_size_one_column_4747(self, device, dtype):
        # The transpose of the test above: the size-1 column keeps its place and the 3-pixel height is stretched to 5.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(20.0, device=device, dtype=dtype).view(1, 1, 4, 5)
        column = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [1.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        # rows 1, 1.5, ..., 3 of column 1, where the image is 5 * y + 1
        expected = torch.tensor([6.0, 8.5, 11.0, 13.5, 16.0], device=device, dtype=dtype).view(1, 1, 5, 1)

        self.assert_close(kornia.geometry.transform.crop_and_resize(inp, column, (5, 1)), expected)

    @pytest.mark.parametrize(
        "src_box_coords, out_size, expected_out, expected_grad",
        [
            # inp[y, x] = x + 16 y, so the box gradient is the image slope at the sampled pixels:
            # point: out = I(x0, y0); row: out.sum() = 3 x0 + 1.5 (x2 - x0) + 48 y0
            (
                [[[2.0, 2.0], [2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]],
                (1, 1),
                [[34.0]],
                [[1.0, 16.0], [0, 0], [0, 0], [0, 0]],
            ),
            (
                [[[1.0, 1.0], [3.0, 1.0], [3.0, 1.0], [1.0, 1.0]]],
                (1, 3),
                [[17.0, 18.0, 19.0]],
                [[1.5, 48.0], [0, 0], [1.5, 0], [0, 0]],
            ),
        ],
    )
    def test_supported_size_one_crop_box_gradient_6642(
        self, src_box_coords, out_size, expected_out, expected_grad, device, dtype
    ):
        """Test a crop with one pixel on an axis of both the box and ``size`` has the translation gradient (#6642)."""
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(256.0, device=device, dtype=dtype).view(1, 1, 16, 16).requires_grad_()
        src_box = torch.tensor(src_box_coords, device=device, dtype=dtype, requires_grad=True)
        out = kornia.geometry.transform.crop_and_resize(inp, src_box, out_size)
        self.assert_close(out, torch.tensor(expected_out, device=device, dtype=dtype)[None, None])

        out.sum().backward()
        assert torch.isfinite(inp.grad).all()
        self.assert_close(src_box.grad, torch.tensor([expected_grad], device=device, dtype=dtype))

    def test_degenerate_triangle_onto_same_triangle_is_a_translation_6642(self, device, dtype):
        """Test a triangle mapped onto a translated copy of itself keeps the translation crop (#6642)."""
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(256.0, device=device, dtype=dtype).view(1, 1, 16, 16)
        src_box = torch.tensor([[[1.0, 1.0], [4.0, 1.0], [1.0, 4.0], [1.0, 4.0]]], device=device, dtype=dtype)
        dst_box = src_box - 1
        out = kornia.geometry.transform.crop_by_boxes(inp, src_box, dst_box)
        self.assert_close(out, inp[..., 1:5, 1:5])

    def test_size_one_box_batch_does_not_corrupt_valid_box_6642(self, device, dtype):
        """Test a size-1 box in a batch does not poison gradients of valid boxes (#6642)."""
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(64.0, device=device, dtype=dtype).view(1, 1, 8, 8).repeat(2, 1, 1, 1)
        inp.requires_grad = True
        # Item 0 is valid 2x2 box, Item 1 is size-1 box resized to (2, 2) (documented one-sided NaN)
        src_box = torch.tensor(
            [
                [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],
                [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            ],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        out = kornia.geometry.transform.crop_and_resize(inp, src_box, (2, 2))
        # Item 0 is finite, Item 1 is NaN per #4747 contract
        assert torch.isfinite(out[0]).all()
        assert torch.isnan(out[1]).all()

        out[0].sum().backward()
        assert torch.isfinite(src_box.grad[0]).all()
        assert torch.isfinite(inp.grad[0]).all()

    @pytest.mark.parametrize(
        "src, size",
        [
            ([[1.0, 1.0], [3.0, 1.0], [3.0, 1.0], [1.0, 1.0]], (3, 3)),  # a size-1 row resized to 3 rows
            ([[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]], (1, 3)),  # 2 rows resized to 1
            ([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [3.0, 3.0]], (3, 3)),  # a triangle: vertex 3 repeats vertex 2
        ],
    )
    def test_wart_box_without_an_invertible_matrix_gives_nan_4747(self, src, size, device, dtype):
        # No invertible source-to-destination matrix exists for these boxes, and the crop stays NaN rather than
        # returning a window that was not asked for. A size-1 axis takes the matrix built from the box extents only
        # when it is size 1 in the output too, and a quad that is not a size-1 box keeps the solver's NaN.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(20.0, device=device, dtype=dtype).view(1, 1, 4, 5)
        boxes = torch.tensor([src], device=device, dtype=dtype)

        assert kornia.geometry.transform.crop_and_resize(inp, boxes, size).isnan().all()

    def test_box_with_vertices_0_and_2_on_one_axis_keeps_the_solved_matrix_4747(self, device, dtype):
        # Vertices 0 and 2 of a square turned by 45 degrees share an x coordinate, but the square has a
        # perspective matrix, so its crop does not come from the box extents.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.arange(25.0, device=device, dtype=dtype).view(1, 1, 5, 5)
        diamond = torch.tensor([[[2.0, 0.0], [4.0, 2.0], [2.0, 4.0], [0.0, 2.0]]], device=device, dtype=dtype)
        # output pixel (u, v) samples the image at (x, y) = (2 + u - v, u + v), where the image is 5 * y + x
        expected = torch.tensor(
            [[[[2.0, 8.0, 14.0], [6.0, 12.0, 18.0], [10.0, 16.0, 22.0]]]], device=device, dtype=dtype
        )

        self.assert_close(kornia.geometry.transform.crop_and_resize(inp, diamond, (3, 3)), expected)

    def test_gradcheck_box_with_vertices_0_and_2_on_one_axis_4747(self, device):
        # The extent matrix is discarded for this box, and its zero x extent must not turn the box gradient NaN.
        dtype = torch.float64
        inp = (torch.arange(49.0, device=device, dtype=dtype) * 0.37).sin().view(1, 1, 7, 7)
        diamond = torch.tensor([[[3.13, 0.21], [5.31, 2.39], [3.13, 4.57], [0.95, 2.39]]], device=device, dtype=dtype)

        self.gradcheck(
            kornia.geometry.transform.crop_and_resize, (inp, diamond, (3, 3)), requires_grad=(False, True, False)
        )

    def test_gradcheck(self, device):
        dtype = torch.float64
        inp = torch.randn((1, 1, 3, 3), device=device, dtype=dtype)
        src = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]], device=device, dtype=dtype)
        dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)

        self.gradcheck(kornia.geometry.transform.crop_by_boxes, (inp, src, dst), requires_grad=(True, False, False))

    @pytest.mark.parametrize("w, h", [(2.0, 1.0), (1.0, 2.0)])
    def test_crop_by_boxes_rejects_mismatched_and_nan_dst_boxes(self, device, dtype, w, h):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        src = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype).repeat(
            2, 1, 1
        )
        mismatched_dst = torch.tensor(
            [
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            ],
            device=device,
            dtype=dtype,
        )
        with pytest.raises(AssertionError, match="Cropping height, width and depth must be exact same in a batch"):
            kornia.geometry.transform.crop_by_boxes(inp, src, mismatched_dst)

        if torchscript_is_available():
            scripted = torch.jit.script(kornia.geometry.transform.crop_by_boxes)
            with pytest.raises(torch.jit.Error, match="Cropping height, width and depth must be exact same in a batch"):
                scripted(inp, src, mismatched_dst)
            uniform_dst = mismatched_dst[1:].repeat(2, 1, 1)
            self.assert_close(
                scripted(inp, src, uniform_dst), kornia.geometry.transform.crop_by_boxes(inp, src, uniform_dst)
            )

        nan_dst = torch.full((1, 4, 2), float("nan"), device=device, dtype=dtype)
        with pytest.raises(AssertionError, match="Cropping height, width and depth must be exact same in a batch"):
            kornia.geometry.transform.crop_by_boxes(inp[:1], src[:1], nan_dst)

        nan_second_dst = torch.cat([mismatched_dst[:1], nan_dst], dim=0)
        with pytest.raises(AssertionError, match="Cropping height, width and depth must be exact same in a batch"):
            kornia.geometry.transform.crop_by_boxes(inp, src, nan_second_dst)

    def test_crop_by_boxes_single_host_transfer(self, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        inp = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        src = torch.tensor([[[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0]]], device=device, dtype=dtype).repeat(
            2, 1, 1
        )
        dst = torch.tensor([[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]]], device=device, dtype=dtype).repeat(
            2, 1, 1
        )
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            out = kornia.geometry.transform.crop_by_boxes(inp, src, dst)
        assert out.shape == (2, 3, 6, 6)
        scalar_reads = sum(e.count for e in profile.key_averages() if e.key == "aten::_local_scalar_dense")
        assert scalar_reads == 0
        with torch.device("meta"):
            self.assert_close(kornia.geometry.transform.crop_by_boxes(inp, src, dst), out)
        if device.type == "cuda":
            assert host_synchronizations(kornia.geometry.transform.crop_by_boxes, inp, src, dst) <= 1


class TestCropByTransform(BaseTester):
    def test_crop_by_transform_no_resizing(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        transform = torch.tensor(
            [[[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )  # 1x3x3

        expected = torch.tensor([[[[6.0, 7.0], [10.0, 11.0]]]], device=device, dtype=dtype)

        patches = kornia.geometry.transform.crop_by_transform_mat(inp, transform, (2, 2))
        self.assert_close(patches, expected)

    def test_crop_by_boxes_resizing(self, device, dtype):
        inp = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]],
            device=device,
            dtype=dtype,
        )

        transform = torch.tensor(
            [[[2.0, 0.0, -2.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )  # 1x3x3

        expected = torch.tensor([[[[6.0, 6.5, 7.0], [10.0, 10.5, 11.0]]]], device=device, dtype=dtype)

        patches = kornia.geometry.transform.crop_by_transform_mat(inp, transform, (2, 3))
        self.assert_close(patches, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize("out_size", [(1, 3), (3, 1), (1, 1)])
    def test_convention_one_pixel_output(self, device, dtype, align_corners, out_size):
        # A 1-pixel output dimension behaves like any other size under both conventions (#3929).
        # Snippet used to generate expected (pure slicing, no resampling involved):
        #   inp = torch.arange(16.0).view(1, 1, 4, 4); h, w = out_size
        #   expected = inp[:, :, 1 : 1 + h, 1 : 1 + w]
        inp = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        h, w = out_size
        expected = inp[:, :, 1 : 1 + h, 1 : 1 + w]

        # translate by (-1, -1): destination pixel (0, 0) reads source pixel (1, 1)
        transform = torch.tensor(
            [[[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )  # 1x3x3

        homogeneous = kornia.geometry.transform.crop_by_transform_mat(
            inp, transform, out_size, align_corners=align_corners
        )
        affine = kornia.geometry.transform.crop_by_transform_mat(
            inp, transform[:, :2], out_size, align_corners=align_corners
        )

        assert not homogeneous.isnan().any()
        # the (B, 3, 3) and (B, 2, 3) forms must agree exactly, which is the subject here; matching the
        # exact slice takes the dtype-aware default, since align_corners=True normalizes by 2 / (size - 1)
        self.assert_close(homogeneous, affine, rtol=1e-4, atol=1e-4)
        self.assert_close(homogeneous, expected)

    def test_gradcheck(self, device):
        inp = torch.randn((1, 1, 3, 3), device=device, dtype=torch.float64)
        transform = torch.tensor(
            [[[2.0, 0.0, -2.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]], device=device, dtype=torch.float64
        )  # 1x3x3

        self.gradcheck(
            kornia.geometry.transform.crop_by_transform_mat,
            (inp, transform, (2, 2)),
            requires_grad=(True, False, False),
        )


class TestCropOnePixelInputAxis6433(BaseTester):
    def _row(self, device, dtype):
        return torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype).reshape(1, 1, 1, 4)

    def test_convention_center_crop_pads_above_and_below(self, device, dtype):
        row = self._row(device, dtype)
        zero = torch.zeros_like(row)
        out = kornia.geometry.transform.center_crop(row, (3, 4))
        self.assert_close(out, torch.cat((zero, row, zero), dim=-2))

    def test_convention_center_crop_keeps_the_axis_at_its_size(self, device, dtype):
        row = self._row(device, dtype)
        self.assert_close(kornia.geometry.transform.center_crop(row, (1, 2)), row[..., 1:3])

    def test_convention_center_crop_of_a_column_pads_left_and_right(self, device, dtype):
        column = self._row(device, dtype).transpose(-1, -2)
        zero = torch.zeros_like(column)
        out = kornia.geometry.transform.center_crop(column, (4, 3))
        self.assert_close(out, torch.cat((zero, column, zero), dim=-1))

    def test_convention_center_crop_resample_matches_slice(self, device, dtype):
        # The default slicing mode of CenterCrop2D already zero-pads this input.
        row = self._row(device, dtype)
        resample = kornia.geometry.transform.CenterCrop2D((3, 4), cropping_mode="resample")(row)
        self.assert_close(resample, kornia.geometry.transform.CenterCrop2D((3, 4))(row))

    @pytest.mark.parametrize("matrix_rows", [2, 3])
    def test_convention_crop_by_transform_mat(self, matrix_rows, device, dtype):
        row = self._row(device, dtype)
        matrix = torch.eye(3, device=device, dtype=dtype)[None]
        matrix[0, 1, 2] = 1.0
        out = kornia.geometry.transform.crop_by_transform_mat(row, matrix[:, :matrix_rows], (2, 4))
        self.assert_close(out, torch.cat((torch.zeros_like(row), row), dim=-2))


class TestCropByIndices(BaseTester):
    @pytest.mark.parametrize("batch", [1, 4])
    @pytest.mark.parametrize("layout", ["contiguous", "channels_last", "transposed", "expanded"])
    @pytest.mark.parametrize("size", [(3, 4), [3, 4]])
    @pytest.mark.parametrize("shape_compensation", ["resize", "pad"])
    def test_uniform_exact_size_values_and_gradients_4531(self, batch, layout, size, shape_compensation, device, dtype):
        inp = torch.rand(batch, 2, 8, 9, device=device, dtype=dtype)
        if layout == "channels_last":
            inp = inp.contiguous(memory_format=torch.channels_last)
        elif layout == "transposed":
            inp = inp.transpose(-2, -1)
        elif layout == "expanded":
            inp = inp[:1].expand(batch, -1, -1, -1)
        inp.requires_grad_()
        box = torch.tensor([[[2, 1], [5, 1], [5, 3], [2, 3]]], device=device, dtype=dtype).expand(batch, -1, -1)

        out = kornia.geometry.transform.crop_by_indices(inp, box, size=size, shape_compensation=shape_compensation)
        expected = inp[..., 1:4, 2:6]
        self.assert_close(out, expected, atol=0, rtol=0)
        assert out.is_contiguous()
        assert out.untyped_storage().data_ptr() != inp.untyped_storage().data_ptr()

        weights = torch.arange(1, out.numel() + 1, device=device, dtype=dtype).reshape_as(out)
        (gradient,) = torch.autograd.grad(out, inp, weights)
        expected_gradient = torch.zeros_like(inp)
        expected_gradient[..., 1:4, 2:6] = weights
        self.assert_close(gradient, expected_gradient, atol=0, rtol=0)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "nearest"])
    def test_export_matches_eager(self, interpolation, device, dtype):
        # Export captures the same gather as torch.compile, so a box that is not exactly ``size`` pixels is resized as
        # in eager mode; the warp it used before resampled the box with align_corners=True.
        crop_by_indices = kornia.geometry.transform.crop_by_indices

        class Crop(torch.nn.Module):
            def forward(self, image, box):
                return crop_by_indices(image, box, size=(5, 6), interpolation=interpolation)

        image = torch.rand(2, 3, 16, 20, device=device, dtype=dtype)
        traced = torch.tensor([[[2, 3], [11, 3], [11, 10], [2, 10]]] * 2, device=device, dtype=dtype)
        other = torch.tensor(
            [[[0, 0], [13, 0], [13, 8], [0, 8]], [[5, 2], [19, 2], [19, 15], [5, 15]]], device=device, dtype=dtype
        )
        exported = torch.export.export(Crop(), (image, traced)).module()
        self.assert_close(
            exported(image, other), crop_by_indices(image, other, size=(5, 6), interpolation=interpolation)
        )

    def test_export_flag_during_graph_capture_keeps_eager_values(self, monkeypatch, device, dtype):
        # Some torch releases report is_exporting() as true during a torch.compile capture; the crop must match eager.
        from kornia.geometry.transform import crop2d

        image = torch.rand(2, 3, 16, 20, device=device, dtype=dtype)
        box = torch.tensor(
            [[[0, 0], [13, 0], [13, 8], [0, 8]], [[5, 2], [19, 2], [19, 15], [5, 15]]], device=device, dtype=dtype
        )
        expected = crop2d.crop_by_indices(image, box, size=(5, 6))
        monkeypatch.setattr(crop2d, "is_compiling", lambda: True)
        monkeypatch.setattr(crop2d, "is_exporting", lambda: True)
        self.assert_close(crop2d.crop_by_indices(image, box, size=(5, 6)), expected)

    def test_uniform_exact_size_avoids_per_row_slices_4531(self, device, dtype):
        inp = torch.rand(4, 2, 8, 9, device=device, dtype=dtype)
        box = torch.tensor([[[2, 1], [5, 1], [5, 3], [2, 3]]], device=device, dtype=dtype).expand(4, -1, -1)
        batch_slices = []

        class BatchSlices(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.slice.Tensor and args[0] is inp and args[1] == 0:
                    batch_slices.append(func)
                return func(*args, **(kwargs or {}))

        # Identical boxes need one spatial slice across the batch, rather than B separate row slices.
        with BatchSlices():
            out = kornia.geometry.transform.crop_by_indices(inp, box, size=(3, 4))
        assert out.shape == (4, 2, 3, 4)
        assert not batch_slices

    def test_uniform_full_image_does_not_alias_input_4531(self, device, dtype):
        # Even an already-contiguous full-image slice must be copied, rather than returned by contiguous().
        inp = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        original = inp.clone()
        box = torch.tensor([[[0, 0], [4, 0], [4, 3], [0, 3]]], device=device, dtype=dtype).expand(2, -1, -1)
        out = kornia.geometry.transform.crop_by_indices(inp, box, size=(4, 5))
        self.assert_close(out, original, atol=0, rtol=0)
        out.zero_()
        self.assert_close(inp, original, atol=0, rtol=0)

    def test_uniform_exact_size_gradcheck_4531(self, device):
        inp = torch.rand(2, 1, 5, 6, device=device, dtype=torch.float64)
        box = torch.tensor([[[1, 1], [3, 1], [3, 2], [1, 2]]], device=device).expand(2, -1, -1)
        self.gradcheck(
            kornia.geometry.transform.crop_by_indices, (inp, box, (2, 3)), requires_grad=(True, False, False)
        )

    @pytest.mark.parametrize("batch", [1, 2, 5])
    @pytest.mark.parametrize("requires_grad", [False, True])
    @pytest.mark.parametrize("grad_enabled", [False, True])
    def test_backward_avoids_full_batch_slices_5004(self, batch, requires_grad, grad_enabled, device, dtype):
        img = torch.rand(batch, 2, 8, 9, device=device, dtype=dtype, requires_grad=requires_grad)
        src_box = torch.tensor(
            [[[i, i], [i + 2, i], [i + 2, i + 2], [i, i + 2]] for i in range(batch)],
            device=device,
            dtype=torch.int64,
        )
        full_batch_slices = []
        unbinds = []

        class SliceShapes(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.slice_backward.default and args[2] == 0 and tuple(args[1]) == img.shape:
                    full_batch_slices.append(args[1])
                if func == torch.ops.aten.unbind.int:
                    unbinds.append(func)
                return func(*args, **(kwargs or {}))

        # Each batch slice previously allocated a full input-sized gradient buffer (#5004).
        with torch.set_grad_enabled(grad_enabled), SliceShapes():
            out = kornia.geometry.transform.crop_by_indices(img, src_box, size=(3, 3))
            if out.requires_grad:
                out.sum().backward()
        assert not full_batch_slices
        assert len(unbinds) == int(batch > 1 and requires_grad and grad_enabled)

    @pytest.mark.parametrize("batch", [1, 4])
    @pytest.mark.parametrize("layout", ["contiguous", "channels_last", "transposed", "expanded"])
    @pytest.mark.parametrize("size", [None, (3, 3), [3, 3]])
    def test_per_row_values_and_gradients_5004(self, batch, layout, size, device, dtype):
        img = torch.rand(batch, 2, 8, 9, device=device, dtype=dtype)
        if layout == "channels_last":
            img = img.to(memory_format=torch.channels_last)
        elif layout == "transposed":
            img = img.transpose(-2, -1)
        elif layout == "expanded":
            img = img[:1].expand(batch, -1, -1, -1)
        img.requires_grad_()
        src_box = torch.tensor(
            [[[i, i], [i + 2, i], [i + 2, i + 2], [i, i + 2]] for i in range(batch)],
            device=device,
            dtype=torch.int64,
        )
        out = kornia.geometry.transform.crop_by_indices(img, src_box, size=size)
        expected = torch.stack([img[i, :, i : i + 3, i : i + 3] for i in range(batch)])
        weights = torch.arange(1, batch + 1, device=device, dtype=dtype).view(batch, 1, 1, 1).expand_as(out)
        gradient = torch.autograd.grad(out, img, weights)[0]
        expected_gradient = torch.zeros_like(img)
        for i in range(batch):
            expected_gradient[i, :, i : i + 3, i : i + 3] = i + 1

        self.assert_close(out, expected, rtol=0, atol=0)
        self.assert_close(gradient, expected_gradient, rtol=0, atol=0)
        # A batch is gathered into a new contiguous tensor; one image can take the uniform-box shortcut.
        assert batch == 1 or out.is_contiguous()
        assert out.untyped_storage().data_ptr() != img.untyped_storage().data_ptr()

    @pytest.mark.parametrize("batch", [2, 5])
    @pytest.mark.parametrize("size, shape_compensation", [((3, 3), "resize"), ((4, 5), "resize"), ((4, 5), "pad")])
    def test_backward_avoids_full_output_copies_5004(self, batch, size, shape_compensation, device, dtype):
        img = torch.rand(batch, 2, 8, 9, device=device, dtype=dtype, requires_grad=True)
        src_box = torch.tensor(
            [[[i, i], [i + 2, i], [i + 2, i + 2], [i, i + 2]] for i in range(batch)],
            device=device,
            dtype=torch.int64,
        )
        crop = kornia.geometry.transform.crop_by_indices
        full_output_copies = []

        class OutputCopies(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if func == torch.ops.aten.copy_.default and tuple(result.shape) == tuple(out.shape):
                    full_output_copies.append(func)
                return result

        # On CUDA the bilinear resize's backward (``upsample_bilinear2d_backward``) accumulates with atomics in no
        # fixed order: the batched gradient took 4-6 distinct values over 200 identical backward passes, differing
        # from a row's in the last bit. Deterministic algorithms give every pass one order, and the batched and
        # per-row results then agree bit for bit on CUDA, as they do on CPU. The mode also selects the forward
        # kernel, so both sides are computed inside it.
        with deterministic_algorithms_on_cuda(device):
            out = crop(img, src_box, size=size, shape_compensation=shape_compensation)
            weights = torch.arange(1, out.numel() + 1, device=device, dtype=dtype).reshape(out.shape)
            # Writing each row into a preallocated output made backward copy the whole output gradient once per row.
            with OutputCopies():
                (gradient,) = torch.autograd.grad(out, img, weights)
            assert not full_output_copies
            # A single image takes the batch-slicing path, so each row is checked against it.
            for i in range(batch):
                row = img[i : i + 1].detach().requires_grad_()
                row_out = crop(row, src_box[i : i + 1], size=size, shape_compensation=shape_compensation)
                (row_gradient,) = torch.autograd.grad(row_out, row, weights[i : i + 1])
                self.assert_close(out[i : i + 1], row_out, rtol=0, atol=0)
                self.assert_close(gradient[i : i + 1], row_gradient, rtol=0, atol=0)

    def test_crop_by_indices_no_resizing(self, device, dtype):
        inp = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7, 8, 9]]]], device=device, dtype=dtype)  # 1x3x3

        # provide the indices to crop as 4 points
        indices = torch.tensor([[[0, 0], [1, 0], [1, 1], [0, 1]]], device=device, dtype=torch.int64)
        expected = torch.tensor([[[[1.0, 2.0], [4.0, 5.0]]]], device=device, dtype=dtype)

        self.assert_close(kornia.geometry.transform.crop_by_indices(inp, indices), expected)

    def test_dynamo(self, device, dtype, torch_optimizer):
        op = kornia.geometry.transform.crop_by_indices
        op_script = torch_optimizer(op)
        img = torch.ones(1, 2, 5, 4, device=device, dtype=dtype)
        src_box = torch.tensor([[[0, 0], [1, 0], [1, 1], [0, 1]]], device=device, dtype=torch.int64)

        actual = op_script(img, src_box)
        expected = op(img, src_box)

        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "size, interpolation, align_corners, src_box",
        [
            (
                (8, 8),
                "bilinear",
                None,
                [[[1, 1], [4, 1], [4, 4], [1, 4]]],
            ),
            (
                (2, 2),
                "bilinear",
                True,
                [[[0, 0], [7, 0], [7, 7], [0, 7]]],
            ),
            (
                (8, 8),
                "nearest",
                None,
                [[[0, 0], [3, 0], [3, 3], [0, 3]]],
            ),
            (
                (8, 8),
                "bicubic",
                None,
                [[[0, 0], [3, 0], [3, 3], [0, 3]]],
            ),
        ],
    )
    def test_dynamo_resized(self, size, interpolation, align_corners, src_box, device, dtype, torch_optimizer):
        op = kornia.geometry.transform.crop_by_indices
        img = torch.randn(1, 3, 8, 8, device=device, dtype=dtype)
        src_box = torch.tensor(src_box, device=device, dtype=torch.int64)

        expected = op(
            img,
            src_box,
            size=size,
            interpolation=interpolation,
            align_corners=align_corners,
        )
        actual = torch_optimizer(op, fullgraph=True)(
            img,
            src_box,
            size=size,
            interpolation=interpolation,
            align_corners=align_corners,
        )

        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        ("batch", "interpolation"),
        [(1, "area"), (1, "nearest-exact"), (0, "bilinear")],
    )
    def test_dynamo_resized_keeps_eager_path(self, batch, interpolation, device, dtype, torch_optimizer):
        # The compiled gather implements bilinear, bicubic and nearest only, and needs a box to gather from:
        # other modes and an empty batch must keep the eager path instead of being resampled as bicubic.
        op = kornia.geometry.transform.crop_by_indices
        img = torch.arange(64, device=device, dtype=dtype).reshape(1, 1, 8, 8).repeat(batch, 1, 1, 1)
        src_box = torch.tensor([[[1, 1], [4, 1], [4, 4], [1, 4]]] * batch, device=device, dtype=torch.int64)
        src_box = src_box.reshape(batch, 4, 2)

        expected = op(img, src_box, size=(6, 6), interpolation=interpolation)
        actual = torch_optimizer(op)(img, src_box, size=(6, 6), interpolation=interpolation)

        assert actual.shape == (batch, 1, 6, 6)
        self.assert_close(actual, expected)

    def test_dynamo_resized_nearest_rejects_align_corners(self, device, dtype, torch_optimizer):
        # ``interpolate`` rejects ``align_corners`` for nearest; the compiled crop must not accept it silently.
        img = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        src_box = torch.tensor([[[1, 1], [4, 1], [4, 4], [1, 4]]], device=device, dtype=torch.int64)
        op = torch_optimizer(kornia.geometry.transform.crop_by_indices)
        with pytest.raises((ValueError, RuntimeError), match="align_corners option can only be set"):
            op(img, src_box, size=(6, 6), interpolation="nearest", align_corners=True)

    @pytest.mark.parametrize("size", [(2, 3), (7, 9), (0, 0), None])
    @pytest.mark.parametrize("shape_compensation", ["resize", "pad"])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_crop_by_indices_empty_batch(self, size, shape_compensation, transpose, device, dtype):
        # Empty in, empty out (#4429): the uniform-box fast path read the first box of an empty batch
        # and raised IndexError. With ``size`` the output takes that size; without it there is no box
        # to infer one from, so the spatial dimensions are zero.
        img = torch.rand(0, 3, 5, 4, device=device, dtype=dtype)
        if transpose:
            img = img.transpose(-2, -1)
        img.requires_grad_()
        src_box = torch.zeros(0, 4, 2, device=device, dtype=torch.int64)
        out = kornia.geometry.transform.crop_by_indices(img, src_box, size=size, shape_compensation=shape_compensation)
        assert out.shape == (0, 3, *(size or (0, 0)))
        assert out.dtype == dtype
        assert out.device == device
        # No row is copied on the empty path, but the result must still be differentiable in the image (#4429).
        out.sum().backward()
        self.assert_close(img.grad, torch.empty_like(img))

    @pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
    def test_empty_crop_respects_disabled_grad_mode_4429(self, context, device, dtype):
        img = torch.empty(0, 3, 5, 4, device=device, dtype=dtype, requires_grad=True)
        boxes = torch.empty(0, 4, 2, device=device)
        with context():
            out = kornia.geometry.transform.crop_by_indices(img, boxes, size=(2, 3))
        assert out.shape == (0, 3, 2, 3)
        assert not out.requires_grad

    def test_dynamo_empty_batch_retains_image_gradient_4429(self, device, dtype, torch_optimizer):
        img = torch.empty(0, 3, 5, 4, device=device, dtype=dtype, requires_grad=True)
        boxes = torch.empty(0, 4, 2, device=device, dtype=torch.long)
        op = torch_optimizer(kornia.geometry.transform.crop_by_indices, fullgraph=True)
        out = op(img, boxes, size=(2, 3))
        assert out.shape == (0, 3, 2, 3)
        assert out.device == device
        assert out.dtype == dtype
        out.sum().backward()
        self.assert_close(img.grad, torch.empty_like(img))

    @pytest.mark.parametrize("x, y", [(9, 9), (9, 4), (4, 9)])
    def test_crop_by_indices_variable_sizes_exception(self, device, dtype, x, y):
        img = torch.rand(2, 3, 20, 20, device=device, dtype=dtype)
        src_box = torch.tensor(
            [
                [[0, 0], [4, 0], [4, 4], [0, 4]],  # 5x5 box
                [[0, 0], [x, 0], [x, y], [0, y]],  # a box that differs in width, height or both
            ],
            dtype=dtype,
            device=device,
        )

        with pytest.raises(ValueError, match="All boxes in the batch must have the same height and width"):
            kornia.geometry.transform.crop_by_indices(img, src_box, size=None)

    def test_crop_by_indices_size_none_uniform_no_scalar_reads(self, device, dtype):
        img = torch.rand(4, 2, 6, 7, device=device, dtype=dtype)
        src_box, _ = self._per_row_boxes_4531(device)
        expected = kornia.geometry.transform.crop_by_indices(img, src_box, size=(3, 4))

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = kornia.geometry.transform.crop_by_indices(img, src_box, size=None)

        scalar_reads = sum(e.count for e in profile.key_averages() if e.key == "aten::_local_scalar_dense")
        assert scalar_reads == 0
        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

        neg_box = torch.tensor([[[-1, 0], [1, 0], [1, 1], [-1, 1]]], device=device, dtype=torch.int64)
        out_neg = kornia.geometry.transform.crop_by_indices(img[:1], neg_box, size=None, shape_compensation="pad")
        expected_neg = kornia.geometry.transform.crop_by_indices(
            img[:1], neg_box, size=(2, 3), shape_compensation="pad"
        )
        self.assert_close(out_neg, expected_neg, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("shape_compensation", ["resise", "unknown"])
    def test_crop_by_indices_rejects_invalid_shape_compensation_6402(self, shape_compensation, device, dtype):
        inp = torch.rand(1, 1, 4, 4, device=device, dtype=dtype)
        src_box = torch.tensor([[[0, 0], [2, 0], [2, 2], [0, 2]]], device=device, dtype=torch.int64)

        with pytest.raises(ValueError, match=r"shape_compensation.*resize.*pad.*F\.pad"):
            kornia.geometry.transform.crop_by_indices(inp, src_box, size=(2, 2), shape_compensation=shape_compensation)

    def test_crop_by_indices_accepts_legacy_f_pad_shape_compensation_6402(self, device, dtype):
        inp = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        src_box = torch.tensor([[[0, 0], [2, 0], [2, 2], [0, 2]]], device=device, dtype=torch.int64)

        actual = kornia.geometry.transform.crop_by_indices(inp, src_box, size=(4, 4), shape_compensation="F.pad")
        expected = torch.nn.functional.pad(inp[..., :3, :3], [0, 1, 0, 1])
        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_convention_shape_compensation_pad_vs_resize(self, device, dtype):
        # shape_compensation is pinned per the crop_by_indices Convention block: it applies
        # whenever the cropped slice does not match `size`, whether or not src_box is identical
        # across the batch. 'pad' trims via F.pad's negative padding (keeps the top-left corner,
        # no interpolation) while 'resize' resamples via interpolation.
        inp = torch.arange(0.0, 32.0, device=device, dtype=dtype).view(1, 1, 4, 8).repeat(2, 1, 1, 1)

        # --- identical src_box across the batch: shape_compensation still applies (#4749) ---
        box_3x3 = torch.tensor([[[0, 0], [2, 0], [2, 2], [0, 2]]], device=device, dtype=torch.int64).expand(2, -1, -1)
        box_2x2 = torch.tensor([[[0, 0], [1, 0], [1, 1], [0, 1]]], device=device, dtype=torch.int64).expand(2, -1, -1)
        size = (2, 2)

        # slice (2x2) already matches `size`: exact integer slice under both settings.
        out_resize_match = kornia.geometry.transform.crop_by_indices(
            inp, box_2x2, size=size, shape_compensation="resize"
        )
        out_pad_match = kornia.geometry.transform.crop_by_indices(inp, box_2x2, size=size, shape_compensation="pad")
        expected_slice = inp[..., 0:2, 0:2]
        self.assert_close(out_resize_match, expected_slice, atol=0.0, rtol=0.0)
        self.assert_close(out_pad_match, expected_slice, atol=0.0, rtol=0.0)

        # slice (3x3) differs from `size` (2x2): 'resize' resamples, 'pad' trims — the same
        # result the same box produces in the non-uniform batch below.
        out_resize_diff = kornia.geometry.transform.crop_by_indices(
            inp, box_3x3, size=size, shape_compensation="resize"
        )
        out_pad_diff = kornia.geometry.transform.crop_by_indices(inp, box_3x3, size=size, shape_compensation="pad")
        expected_resize_uniform = torch.tensor([[2.25, 3.75], [14.25, 15.75]], device=device, dtype=dtype)
        expected_pad_uniform = torch.tensor([[0.0, 1.0], [8.0, 9.0]], device=device, dtype=dtype)
        self.assert_close(out_resize_diff[:, 0], expected_resize_uniform.expand(2, -1, -1), rtol=1e-2, atol=1e-2)
        self.assert_close(out_pad_diff[:, 0], expected_pad_uniform.expand(2, -1, -1), rtol=1e-2, atol=1e-2)
        assert out_resize_diff.shape[-2:] == size

        # identical 2x2 box padded UP to (3, 3): zero ring, not a 2x2->3x3 resample (#4749).
        out_pad_grow = kornia.geometry.transform.crop_by_indices(inp, box_2x2, size=(3, 3), shape_compensation="pad")
        expected_grow = torch.nn.functional.pad(inp[..., 0:2, 0:2], [0, 1, 0, 1])
        self.assert_close(out_pad_grow, expected_grow, atol=0.0, rtol=0.0)

        # identical 3x3 box to (4, 2): grows the height and trims the width, so the two axes'
        # pad amounts differ and a swapped F.pad argument order changes the result.
        out_pad_mixed = kornia.geometry.transform.crop_by_indices(inp, box_3x3, size=(4, 2), shape_compensation="pad")
        expected_mixed = torch.nn.functional.pad(inp[..., 0:3, 0:3], [0, -1, 0, 1])
        self.assert_close(out_pad_mixed, expected_mixed, atol=0.0, rtol=0.0)

        # --- non-uniform batch (box 0 != box 1): shape_compensation genuinely takes effect ---
        src_box = torch.tensor(
            [
                [[0, 0], [2, 0], [2, 2], [0, 2]],  # 3x3 box, LARGER than size=(2, 2)
                [[0, 0], [1, 0], [1, 1], [0, 1]],  # 2x2 box, matches size=(2, 2)
            ],
            device=device,
            dtype=torch.int64,
        )

        out_resize = kornia.geometry.transform.crop_by_indices(inp, src_box, size=size, shape_compensation="resize")
        out_pad = kornia.geometry.transform.crop_by_indices(inp, src_box, size=size, shape_compensation="pad")

        # Snippet used to generate expected (requires torch + kornia.geometry.transform.resize):
        # inp = torch.arange(0.0, 32.0).view(1, 1, 4, 8).repeat(2, 1, 1, 1)
        # slice3x3 = inp[0:1, :, 0:3, 0:3]
        # expected_resize_0 = kornia.geometry.transform.resize(
        #     slice3x3, (2, 2), interpolation="bilinear", align_corners=None, side="short", antialias=False
        # )[0, 0]
        # expected_pad_0 = torch.nn.functional.pad(slice3x3, (0, -1, 0, -1))[0, 0]
        expected_resize_0 = torch.tensor([[2.25, 3.75], [14.25, 15.75]], device=device, dtype=dtype)
        expected_pad_0 = torch.tensor([[0.0, 1.0], [8.0, 9.0]], device=device, dtype=dtype)
        self.assert_close(out_resize[0, 0], expected_resize_0, rtol=1e-2, atol=1e-2)
        self.assert_close(out_pad[0, 0], expected_pad_0, rtol=1e-2, atol=1e-2)
        # sample 1's own cropped slice already matches `size`, so its per-item branch takes
        # the plain-copy path, and 'pad'/'resize' agree there too.
        self.assert_close(out_resize[1], out_pad[1])

    @staticmethod
    def _per_row_boxes_4531(device):
        # Four 3x4 (h x w) boxes at different positions in a 6x7 image, as RandomCrop produces:
        # the image's top-left and bottom-right corners, and two interior positions.
        corners = [(0, 0), (3, 3), (1, 2), (2, 0)]  # (x1, y1)
        boxes = [[[x, y], [x + 3, y], [x + 3, y + 2], [x, y + 2]] for x, y in corners]
        return torch.tensor(boxes, device=device, dtype=torch.int64), corners

    def test_crop_by_indices_per_row_boxes_of_the_requested_size_4531(self, device, dtype):
        # Rows whose slices all match `size` are joined with one `cat` instead of a copy per row
        # (#4531). Each row must still be its own box's exact slice.
        inp = torch.rand(4, 2, 6, 7, device=device, dtype=dtype)
        src_box, corners = self._per_row_boxes_4531(device)

        out = kornia.geometry.transform.crop_by_indices(inp, src_box, size=(3, 4))

        expected = torch.stack([inp[i, :, y : y + 3, x : x + 4] for i, (x, y) in enumerate(corners)])
        self.assert_close(out, expected, atol=0.0, rtol=0.0)
        assert out.is_contiguous()

    def test_crop_by_indices_channels_last_input_gives_a_contiguous_output_4531(self, device, dtype):
        # `torch.cat` of channels-last views is channels-last; the per-row loop wrote into a
        # default-format `torch.empty`, so the output format must not depend on the input's.
        inp = torch.rand(4, 3, 6, 7, device=device, dtype=dtype)
        src_box, _ = self._per_row_boxes_4531(device)

        out = kornia.geometry.transform.crop_by_indices(
            inp.contiguous(memory_format=torch.channels_last), src_box, size=(3, 4)
        )

        assert out.is_contiguous()
        self.assert_close(out, kornia.geometry.transform.crop_by_indices(inp, src_box, size=(3, 4)), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("size", [(3, 4), [3, 4]])
    def test_crop_by_indices_copies_once_per_batch_4531(self, size, device, dtype):
        # The per-row loop issued one `copy_` per row, so its kernel launches grew with the batch;
        # rows that already match `size` are now copied by a single `cat`, except on MPS, where the
        # row copies are faster. A list `size`, as RandomCrop passes it, must match the slices too:
        # compared as a list it never equals a `torch.Size`, and every row was resized to its own size.
        import collections

        from torch.utils._python_dispatch import TorchDispatchMode

        class _CountOps(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.calls = collections.Counter()

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.calls[func.overloadpacket.__name__] += 1
                return func(*args, **(kwargs or {}))

        inp = torch.rand(4, 2, 6, 7, device=device, dtype=dtype)
        src_box, _ = self._per_row_boxes_4531(device)
        counter = _CountOps()
        with counter:
            out = kornia.geometry.transform.crop_by_indices(inp, src_box, size=size)

        assert out.shape == (4, 2, 3, 4)
        if device.type == "mps":
            assert counter.calls["cat"] == 0
            assert counter.calls["copy_"] == 4
        else:
            assert counter.calls["cat"] == 1
            assert counter.calls["copy_"] == 0
        assert not any(name.startswith("upsample") for name in counter.calls)

    def test_gradcheck_per_row_boxes_4531(self, device):
        inp = torch.rand(4, 1, 6, 7, device=device, dtype=torch.float64)
        src_box, _ = self._per_row_boxes_4531(device)
        self.gradcheck(
            kornia.geometry.transform.crop_by_indices, (inp, src_box, (3, 4)), requires_grad=(True, False, False)
        )

    # (x1, y1, x2, y2) boxes on a 5x6 image: left of it, above it, and both (#6312).
    _outside_boxes_6312 = {"left": (-2, 1, 3, 3), "above": (1, -1, 4, 2), "left_and_above": (-1, -2, 2, 1)}

    @staticmethod
    def _box_6312(x1, y1, x2, y2, batch, device, dtype):
        box = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return torch.tensor([box] * batch, device=device, dtype=dtype)

    @pytest.mark.parametrize("where", ["left", "above", "left_and_above"])
    def test_box_outside_the_image_pads_in_place_6312(self, where, device, dtype):
        # A negative start used to wrap to the far edge of the axis. With 'pad' the box must give what
        # crop_by_boxes gives: the image pixels at their positions in the box and zeros outside the image.
        x1, y1, x2, y2 = self._outside_boxes_6312[where]
        size = (y2 - y1 + 1, x2 - x1 + 1)
        inp = torch.arange(1.0, 31.0, device=device, dtype=dtype).view(1, 1, 5, 6).repeat(2, 1, 1, 1)
        src_box = self._box_6312(x1, y1, x2, y2, 2, device, torch.int64)
        dst_box = self._box_6312(0, 0, size[1] - 1, size[0] - 1, 2, device, dtype)

        out = kornia.geometry.transform.crop_by_indices(inp, src_box, size=size, shape_compensation="pad")

        expected = kornia.geometry.transform.crop_by_boxes(inp, src_box.to(dtype), dst_box)
        self.assert_close(out, expected)

    @pytest.mark.parametrize("where", ["left", "above", "left_and_above"])
    def test_box_outside_the_image_resizes_the_clipped_slice_6312(self, where, device, dtype):
        # With 'resize' the part inside the image is resized to `size`, as for a box past the right or bottom edge.
        x1, y1, x2, y2 = self._outside_boxes_6312[where]
        size = (y2 - y1 + 1, x2 - x1 + 1)
        inp = torch.arange(1.0, 31.0, device=device, dtype=dtype).view(1, 1, 5, 6)
        src_box = self._box_6312(x1, y1, x2, y2, 1, device, torch.int64)

        out = kornia.geometry.transform.crop_by_indices(inp, src_box, size=size)

        clipped = inp[..., max(y1, 0) : y2 + 1, max(x1, 0) : x2 + 1]
        expected = kornia.geometry.transform.resize(clipped, size, align_corners=None, side="short")
        self.assert_close(out, expected)

    @pytest.mark.parametrize(
        "box", [(-5, 0, -2, 2), (0, -6, 3, -3), (7, 0, 9, 2), (0, 6, 3, 8)], ids=["left", "above", "right", "below"]
    )
    def test_box_entirely_outside_the_image_pads_to_zeros_6312(self, box, device, dtype):
        # With 'pad' a box with no pixel in the image is all padding, on whichever side it lies.
        inp = torch.arange(1.0, 31.0, device=device, dtype=dtype).view(1, 1, 5, 6)
        src_box = self._box_6312(*box, 1, device, torch.int64)
        out = kornia.geometry.transform.crop_by_indices(inp, src_box, size=(3, 4), shape_compensation="pad")
        self.assert_close(out, torch.zeros(1, 1, 3, 4, device=device, dtype=dtype))

    def test_clipped_slice_of_the_requested_size_is_still_padded_6312(self, device, dtype):
        # x = -1..2 is 4 wide; clipped to x = 0..2 it is 3 wide, the requested width, yet the pixels must keep their
        # box positions: a zero for x = -1, then x = 0 and 1, with x = 2 trimmed. Both the identical-box path and the
        # per-row path are checked.
        inp = torch.arange(1.0, 13.0, device=device, dtype=dtype).view(1, 1, 2, 6)
        box = self._box_6312(-1, 0, 2, 0, 1, device, torch.int64)
        expected = torch.tensor([[[[0.0, 1.0, 2.0]]]], device=device, dtype=dtype)
        out = kornia.geometry.transform.crop_by_indices(inp, box, size=(1, 3), shape_compensation="pad")
        self.assert_close(out, expected, atol=0.0, rtol=0.0)

        in_bounds = self._box_6312(0, 1, 2, 1, 1, device, torch.int64)
        out = kornia.geometry.transform.crop_by_indices(
            inp.repeat(2, 1, 1, 1), torch.cat([box, in_bounds]), size=(1, 3), shape_compensation="pad"
        )
        self.assert_close(out[:1], expected, atol=0.0, rtol=0.0)
        self.assert_close(out[1:], inp[..., 1:2, 0:3], atol=0.0, rtol=0.0)

    def test_boxes_with_different_negative_starts_pad_per_row_6312(self, device, dtype):
        # Both starts clip to x = 0, so the boxes look alike once clipped; each row must keep its own left padding.
        inp = torch.arange(1.0, 31.0, device=device, dtype=dtype).view(1, 1, 5, 6).repeat(2, 1, 1, 1)
        src_box = torch.cat(
            [self._box_6312(-1, 0, 3, 2, 1, device, torch.int64), self._box_6312(-2, 0, 2, 2, 1, device, torch.int64)]
        )
        dst_box = self._box_6312(0, 0, 4, 2, 2, device, dtype)

        out = kornia.geometry.transform.crop_by_indices(inp, src_box, size=(3, 5), shape_compensation="pad")

        self.assert_close(out, kornia.geometry.transform.crop_by_boxes(inp, src_box.to(dtype), dst_box))

    @pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "nearest"])
    @pytest.mark.parametrize("where", ["left", "above", "left_and_above"])
    def test_dynamo_box_outside_the_image_6312(self, where, interpolation, device, dtype, torch_optimizer):
        # The fullgraph gather emulated the wrap, so it agreed with the wrong eager result; it must resize the
        # clipped slice instead.
        x1, y1, x2, y2 = self._outside_boxes_6312[where]
        size = (y2 - y1 + 2, x2 - x1 + 2)
        inp = torch.arange(1.0, 31.0, device=device, dtype=dtype).view(1, 1, 5, 6)
        src_box = self._box_6312(x1, y1, x2, y2, 1, device, torch.int64)
        op = kornia.geometry.transform.crop_by_indices

        actual = torch_optimizer(op, fullgraph=True)(inp, src_box, size=size, interpolation=interpolation)

        clipped = inp[..., max(y1, 0) : y2 + 1, max(x1, 0) : x2 + 1]
        expected = kornia.geometry.transform.resize(clipped, size, interpolation=interpolation, side="short")
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


class TestCropSizeValidation:
    """Tests that crop functions properly reject invalid size arguments."""

    def test_crop_and_resize_rejects_wrong_length(self, device, dtype):
        inp = torch.rand(1, 1, 4, 4, device=device, dtype=dtype)
        boxes = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)
        with pytest.raises(ValueError, match="tuple/list of length 2"):
            kornia.geometry.transform.crop_and_resize(inp, boxes, (2, 2, 2))

    def test_crop_and_resize_rejects_non_tuple(self, device, dtype):
        inp = torch.rand(1, 1, 4, 4, device=device, dtype=dtype)
        boxes = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)
        # Passing an int instead of a tuple can raise either ValueError (from an
        # explicit validation check) or TypeError (from calling len() on an int),
        # depending on which code path runs first inside crop_and_resize.
        with pytest.raises((ValueError, TypeError)):
            kornia.geometry.transform.crop_and_resize(inp, boxes, 2)

    def test_center_crop_rejects_wrong_length(self, device, dtype):
        inp = torch.rand(1, 1, 4, 4, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="tuple/list of length 2"):
            kornia.geometry.transform.center_crop(inp, (2, 2, 2))


class TestSliceResizeFullgraphPathEager(BaseTester):
    """The fullgraph slice-resize path, run eagerly against ``crop_by_indices`` in float64."""

    @pytest.mark.parametrize(
        "mode,align_corners", [("bilinear", False), ("bilinear", True), ("bicubic", False), ("nearest-exact", None)]
    )
    def test_float64_coordinates_match_crop_by_indices(self, mode, align_corners):
        # Every mode but legacy nearest samples float64 coordinates for float64 images; float32 ones are ~1e-6 off.
        from kornia.geometry.transform._crop import _compiled_slice_resize

        image = torch.linspace(0, 40, 2 * 3 * 23 * 31, dtype=torch.float64).sin().reshape(2, 3, 23, 31)
        src = torch.tensor([[[2, 1], [20, 1], [20, 17], [2, 17]], [[0, 3], [28, 3], [28, 20], [0, 20]]])
        expected = kornia.geometry.transform.crop_by_indices(
            image, src, (13, 29), interpolation=mode, align_corners=align_corners
        )
        actual = _compiled_slice_resize(image, src, (13, 29), mode, align_corners)
        self.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("mode", ["bilinear", "bicubic", "nearest"])
    def test_box_entirely_left_of_the_image_reads_its_own_rows_6312(self, mode):
        # The eager path raises for the empty slice of a box with no pixel in the image; the gather cannot raise
        # without a host sync. Its empty interval read the last pixel of the previous row; it must stay in the box's
        # rows and read the image edge, as a box entirely past the right edge reads the last column.
        from kornia.geometry.transform._crop import _compiled_slice_resize

        image = torch.arange(1.0, 31.0, dtype=torch.float64).view(1, 1, 5, 6)
        left = torch.tensor([[[-5, 2], [-2, 2], [-2, 3], [-5, 3]]])
        right = torch.tensor([[[8, 2], [10, 2], [10, 3], [8, 3]]])
        out_left = _compiled_slice_resize(image, left, (2, 4), mode, None)
        out_right = _compiled_slice_resize(image, right, (2, 4), mode, None)
        self.assert_close(out_left, image[..., 2:4, :1].expand(-1, -1, -1, 4))
        self.assert_close(out_right, image[..., 2:4, -1:].expand(-1, -1, -1, 4))

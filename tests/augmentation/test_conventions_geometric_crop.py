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

from __future__ import annotations

import pytest
import torch

import kornia.augmentation as K
from kornia.augmentation.container.params import ParamItem
from kornia.constants import DataKey, Resample

from testing.augmentation.utils import oversized_random_crop_params
from testing.base import BaseTester, supports_2d_border_padding, supports_bilinear_2d_grid_sample


class TestGeometricCropConventions(BaseTester):
    """Batch-6 convention pins for crop, resize, and pad augmentations."""

    def test_convention_center_crop_size_mode_and_inverse(self, device, dtype):
        x = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        expected = x[..., 1:5, 2:6]

        slice_crop = K.CenterCrop(4, cropping_mode="slice")
        self.assert_close(slice_crop(x), expected)
        # The inverse pastes the crop back onto a zero canvas of the input size.
        restored = slice_crop.inverse(expected)
        assert restored.shape == x.shape
        self.assert_close(restored[..., 1:5, 2:6], expected)
        self.assert_close(restored[..., :1, :], torch.zeros_like(restored[..., :1, :]))
        self.assert_close(restored[..., :, :2], torch.zeros_like(restored[..., :, :2]))

        resample_crop = K.CenterCrop((4, 4), cropping_mode="resample")
        resample_output = resample_crop(x)
        assert resample_output.shape == expected.shape
        assert resample_crop.inverse(resample_output).shape == x.shape

        nearest = K.CenterCrop((4, 4), resample="nearest", align_corners=False, cropping_mode="resample")
        self.assert_close(nearest(x), expected)

    @staticmethod
    def _wide_image_and_its_center(device, dtype):
        # A 3x3 window of a 517-wide image starts at 257 (2049 of 4101 for float16), the first integer
        # bfloat16 (float16) cannot hold. Each pixel holds a value the half types keep exactly.
        n, start = (4101, 2049) if dtype == torch.float16 else (517, 257)
        index = (torch.arange(n, device=device) % 7).to(dtype)
        image = (8 * index[:, None] + index).view(1, 1, n, n)
        return image, image[..., start : start + 3, start : start + 3], start

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_center_crop_of_a_wide_half_image_starts_at_its_offset(self, cropping_mode, device, dtype):
        # Casting the crop corners to bfloat16 moved the resample window from column 257 to 256, and the
        # recorded translation from -257 to -256. Slice pixels were already right; the matrix was not.
        image, expected, start = self._wide_image_and_its_center(device, dtype)
        crop = K.CenterCrop((3, 3), cropping_mode=cropping_mode, resample="nearest")
        out = crop(image)
        assert out.dtype == dtype
        self.assert_close(out, expected)
        matrix_dtype = torch.promote_types(dtype, torch.float32)
        assert crop.transform_matrix.dtype == matrix_dtype
        self.assert_close(
            crop.transform_matrix[0, :2, 2],
            torch.tensor([-start, -start], device=device, dtype=matrix_dtype),
        )
        restored = crop.inverse(out)
        self.assert_close(restored[..., start : start + 3, start : start + 3], expected)

    @pytest.mark.parametrize("flip_dim", [-1, -2])
    @pytest.mark.parametrize("autocast", [False, True])
    def test_flip_before_center_crop_keeps_exact_translation(self, flip_dim, autocast, device, dtype):
        width, start = (4106, 2049) if dtype == torch.float16 else (522, 257)
        image = torch.zeros((1, 1, 8, width), device=device, dtype=dtype)
        image[..., start] = 1
        expected = image[..., :8].clone()
        expected[..., -1] = 1
        flip_cls = K.RandomHorizontalFlip if flip_dim == -1 else K.RandomVerticalFlip
        if flip_dim == -2:
            image, expected = image.transpose(-1, -2), expected.transpose(-1, -2)
        seq = K.AugmentationSequential(
            flip_cls(p=1.0), K.CenterCrop((8, 8), cropping_mode="resample", resample="nearest")
        )
        autocast_dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast):
            out = seq(image)
            cached = seq.transform_matrix
            recomputed = seq.get_transformation_matrix(image, params=seq._params, recompute=True)

        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        matrix_dtype = torch.promote_types(dtype, torch.float32)
        matrix = torch.eye(3, device=device, dtype=matrix_dtype).unsqueeze(0)
        axis = 0 if flip_dim == -1 else 1
        matrix[0, axis, axis] = -1
        matrix[0, axis, 2] = width - 1 - start
        torch.testing.assert_close(cached, matrix, rtol=0, atol=0)
        torch.testing.assert_close(recomputed, matrix, rtol=0, atol=0)

    @pytest.mark.parametrize("flip_dim", [-1, -2])
    @pytest.mark.parametrize("autocast", [False, True])
    def test_flip_after_size_change_keeps_exact_matrix(self, flip_dim, autocast, device, dtype):
        # A size change before the flip can push the canvas over the exact-offset limit even when the input
        # itself is below it. The flip must decide on the canvas it receives, cached and recomputed alike.
        canvas = 2058 if dtype == torch.float16 else 258
        width = canvas - 34
        start = canvas // 2
        image = torch.zeros((1, 1, 8, width), device=device, dtype=dtype)
        image[..., start] = 1
        expected = torch.zeros((1, 1, 8, 8), device=device, dtype=dtype)
        flip_cls = K.RandomHorizontalFlip if flip_dim == -1 else K.RandomVerticalFlip
        if flip_dim == -1:
            pad_size = (8, canvas)
            expected[..., 3] = 1
        else:
            image = image.transpose(-1, -2)
            pad_size = (canvas, 8)
            expected[..., 3, :] = 1
        seq = K.AugmentationSequential(
            K.PadTo(pad_size),
            flip_cls(p=1.0),
            K.CenterCrop((8, 8), cropping_mode="resample", resample="nearest"),
        )
        autocast_dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast):
            out = seq(image)
            cached = seq.transform_matrix
            recomputed = seq.get_transformation_matrix(image, params=seq._params, recompute=True)

        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        matrix_dtype = torch.promote_types(dtype, torch.float32)
        matrix = torch.eye(3, device=device, dtype=matrix_dtype).unsqueeze(0)
        axis = 0 if flip_dim == -1 else 1
        matrix[0, axis, axis] = -1
        matrix[0, axis, 2] = canvas - 1 - (canvas - 8) // 2
        torch.testing.assert_close(cached, matrix, rtol=0, atol=0)
        torch.testing.assert_close(recomputed, matrix, rtol=0, atol=0)

    def test_random_crop_of_a_wide_half_image_starts_at_its_offset(self, device, dtype):
        image, _, _ = self._wide_image_and_its_center(device, dtype)
        crop = K.RandomCrop((3, 3), cropping_mode="resample", resample="nearest")
        torch.manual_seed(5)
        out = crop(image)
        left, top = (int(v) for v in crop._params["src"][0, 0].tolist())
        expected = image[..., top : top + 3, left : left + 3]
        assert out.dtype == dtype
        self.assert_close(out, expected)
        restored = crop.inverse(out)
        self.assert_close(restored[..., top : top + 3, left : left + 3], expected)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_random_crop_padding_offset_keeps_unrepresentable_half_padding(self, cropping_mode, device, dtype):
        # Casting left padding 257 to bfloat16 records 256, so a 3x3 slice of the original window stored
        # translation -1 instead of 0. CPU autocast rounds the same float32 product.
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3)
        crop = K.RandomCrop((3, 3), padding=(257, 0, 0, 0), cropping_mode=cropping_mode, resample="nearest", p=1.0)
        params = crop.forward_parameters(image.shape)
        matrix_dtype = torch.promote_types(dtype, torch.float32)
        # Keep 257 in a dtype that can hold it: a bfloat16 ``src`` would start the slice at 256.
        params["src"] = torch.tensor([[[257, 0], [259, 0], [259, 2], [257, 2]]], device=device, dtype=matrix_dtype)
        expected_translation = torch.zeros(2, device=device, dtype=matrix_dtype)

        def _assert_replay() -> None:
            out = crop(image, params=params)
            self.assert_close(out, image)
            self.assert_close(crop.transform_matrix[0, :2, 2], expected_translation)
            self.assert_close(crop.inverse(out), image)

        _assert_replay()
        autocast_dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
        with torch.autocast(device.type, dtype=autocast_dtype):
            _assert_replay()

    def test_random_resized_crop_of_a_wide_half_image_matches_float32(self, device, dtype):
        image, _, _ = self._wide_image_and_its_center(device, dtype)
        half = K.RandomResizedCrop((16, 16), cropping_mode="resample", resample="nearest")
        full = K.RandomResizedCrop((16, 16), cropping_mode="resample", resample="nearest")
        torch.manual_seed(13)
        out = half(image)
        torch.manual_seed(13)
        expected = full(image.float()).to(dtype)
        assert out.dtype == dtype
        self.assert_close(out, expected)

    @pytest.mark.parametrize("size", [(1, 3), (3, 1), (1, 1)])
    def test_convention_crop2d_accepts_a_size_one_axis_4751(self, size, device, dtype):
        # A crop is a translation. Solving the perspective system from the box vertices instead returned a
        # matrix of NaNs here, because a size-1 axis makes the vertices collinear.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("bilinear 2D grid_sample is unavailable for this device and dtype")
        x = torch.arange(20, device=device, dtype=dtype).reshape(1, 1, 4, 5)
        for augmentation in (
            K.CenterCrop(size, cropping_mode="resample", p=1.0),
            K.RandomCrop(size, cropping_mode="resample", p=1.0),
        ):
            output = augmentation(x)
            left, top = augmentation._params["src"][0, 0].long().tolist()
            self.assert_close(output, x[..., top : top + size[0], left : left + size[1]])

    @pytest.mark.parametrize("size", [(4, 4), (4, 8), (6, 8)])
    def test_convention_center_crop_slice_returns_a_copy_4413(self, device, dtype, size):
        # #4413: default slice mode returns a copy, so writing to the output leaves the input unchanged.
        # (4, 8) keeps whole rows and (6, 8) is the full image: both slices are already contiguous.
        x = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        original = x.clone()
        output = K.CenterCrop(size, cropping_mode="slice")(x)
        input_storage = x.untyped_storage().data_ptr()
        output_storage = output.untyped_storage().data_ptr()
        assert output_storage != input_storage
        output.fill_(-99)
        self.assert_close(x, original)

    def test_convention_random_crop_padding_modes_and_inverse(self, device, dtype):
        x = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3)
        crop = K.RandomCrop((3, 3), padding=(1, 2, 3, 4), fill=9, p=1.0, cropping_mode="slice")
        assert crop.compute_padding((1, 1, 3, 3)) == [1, 3, 2, 4]
        torch.manual_seed(0)
        padded = crop(x)
        assert padded.shape == x.shape
        assert (padded == 9).any()

        needed = K.RandomCrop((4, 5), pad_if_needed=True, fill=9, p=1.0)
        assert needed.compute_padding((1, 1, 2, 3)) == [2, 2, 2, 2]
        prepared = needed.precrop_padding(torch.ones(1, 1, 2, 3, device=device, dtype=dtype))
        assert prepared.shape == (1, 1, 6, 7)
        assert (prepared[..., 0, :] == 9).all()

        resample = K.RandomCrop((3, 3), p=1.0, cropping_mode="resample")
        output = resample(x)
        assert resample.inverse(output).shape == x.shape
        slice_crop = K.RandomCrop((3, 3), p=1.0, cropping_mode="slice")
        slice_output = slice_crop(x)
        self.assert_close(slice_crop.inverse(slice_output), x)

        image = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        nearest = K.RandomCrop((3, 3), resample="nearest", align_corners=False, p=1.0, cropping_mode="resample")
        params = nearest.forward_parameters(image.shape)
        params["src"] = image.new_tensor([[[2, 1], [4, 1], [4, 3], [2, 3]]])
        self.assert_close(nearest(image, params=params), image[..., 1:4, 2:5])

    @pytest.mark.device_agnostic
    def test_convention_random_crop_merges_needed_padding_per_side(self):
        crop = K.RandomCrop((4, 5), padding=(5, 0, 1, 4), pad_if_needed=True)
        assert crop.compute_padding((1, 1, 2, 3)) == [5, 2, 2, 4]

    @pytest.mark.parametrize(
        "padding_mode, expected",
        [
            ("constant", [[0, 0, 0], [0, 0, 1], [0, 3, 4]]),
            ("replicate", [[0, 0, 1], [0, 0, 1], [3, 3, 4]]),
            ("reflect", [[4, 3, 4], [1, 0, 1], [4, 3, 4]]),
        ],
    )
    def test_convention_random_crop_sampler_padding(self, device, dtype, padding_mode, expected):
        if padding_mode == "replicate" and not supports_2d_border_padding(device):
            pytest.skip("2D border padding is unavailable on this backend")
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3)
        crop = K.RandomCrop((3, 3), cropping_mode="resample", padding_mode=padding_mode, align_corners=True, p=1.0)
        params = crop.forward_parameters(image.shape)
        # Force sampling beyond the top/left edges, where zeros, border and reflection differ.
        params["src"] = image.new_tensor([[[-1, -1], [1, -1], [1, 1], [-1, 1]]])
        self.assert_close(crop(image, params=params), image.new_tensor(expected).reshape_as(image))

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("kind", ["crop", "resized_crop"])
    def test_convention_random_crops_gate_the_whole_batch(self, kind):
        crop = K.RandomCrop((3, 4), p=0.5) if kind == "crop" else K.RandomResizedCrop((3, 4), p=0.5)
        torch.manual_seed(0)
        gates = [crop.forward_parameters((16, 1, 6, 8))["batch_prob"] for _ in range(16)]
        assert all(torch.equal(gate, gate[:1].expand_as(gate)) for gate in gates)
        assert any(gate.all() for gate in gates)
        assert any(not gate.any() for gate in gates)

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_random_crop_explicit_padding_preserves_matrix_4542(self, device, dtype, mode):
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3) / 8
        crop = K.RandomCrop((4, 4), padding=1, cropping_mode=mode, p=1.0)
        seq = K.AugmentationSequential(crop, data_keys=["input", "keypoints", "bbox"])
        params = seq.forward_parameters(image.shape)
        params[0].data["src"] = image.new_tensor([[[0, 0], [3, 0], [3, 3], [0, 3]]])
        points = image.new_tensor([[[2, 2]]])
        boxes = image.new_tensor([[[[1, 1], [2, 1], [2, 2], [1, 2]]]])
        output, out_points, out_boxes = seq(image, points, boxes, params=params)
        # The matrix includes padding and applies directly to original coordinates (#4801).
        self.assert_close(
            crop.transform_matrix, image.new_tensor([[[1, 0, 1], [0, 1, 1], [0, 0, 1]]]).to(crop.transform_matrix.dtype)
        )
        self.assert_close(out_points, image.new_tensor([[[3, 3]]]))
        self.assert_close(out_boxes, boxes + 1)
        expected = [[0, 0, 0, 0], [0, 0, 1, 2], [0, 3, 4, 5], [0, 6, 7, 8]]
        self.assert_close(output, image.new_tensor(expected).reshape(1, 1, 4, 4) / 8)

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_random_crop_explicit_asymmetric_padding_replays_and_skips_4542(self, device, dtype, mode):
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3) / 8
        padding = (2, 1, 1, 2)
        crop = K.RandomCrop((4, 4), padding=padding, cropping_mode=mode, p=1.0)
        seq = K.AugmentationSequential(crop, data_keys=["input", "keypoints", "bbox"])
        params = seq.forward_parameters(image.shape)
        params[0].data["src"] = image.new_tensor([[[0, 0], [3, 0], [3, 3], [0, 3]]])
        points = image.new_tensor([[[2, 2]]])
        boxes = image.new_tensor([[[[1, 1], [2, 1], [2, 2], [1, 2]]]])
        output, out_points, out_boxes = seq(image, points, boxes, params=params)
        expected = image.new_tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 3, 4], [0, 0, 6, 7]]).reshape(1, 1, 4, 4) / 8
        self.assert_close(
            crop.transform_matrix, image.new_tensor([[[1, 0, 2], [0, 1, 1], [0, 0, 1]]]).to(crop.transform_matrix.dtype)
        )
        self.assert_close(output, expected)
        self.assert_close(out_points, image.new_tensor([[[4, 3]]]))
        self.assert_close(out_boxes, boxes + image.new_tensor([2, 1]))
        replay, replay_points, replay_boxes = seq(image, points, boxes, params=params)
        self.assert_close(replay, output)
        self.assert_close(replay_points, out_points)
        self.assert_close(replay_boxes, out_boxes)

        skip = K.AugmentationSequential(
            K.RandomCrop((4, 4), padding=padding, cropping_mode=mode, p=0.0),
            data_keys=["input", "keypoints", "bbox"],
        )
        skipped, skipped_points, skipped_boxes = skip(image, points, boxes)
        self.assert_close(skipped, image)
        self.assert_close(skipped_points, points)
        self.assert_close(skipped_boxes, boxes)

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_random_crop_explicit_padding_replay_uses_stored_canvas_under_flag_overrides(self, device, dtype, mode):
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3) / 8
        crop = K.RandomCrop((4, 4), padding=1, cropping_mode=mode, p=1.0)
        params = crop.forward_parameters(image.shape)
        params["src"] = image.new_tensor([[[0, 0], [3, 0], [3, 3], [0, 3]]])
        crop.flags["padding"] = 0
        output = crop(image, params=params)
        self.assert_close(
            crop.transform_matrix, image.new_tensor([[[1, 0, 1], [0, 1, 1], [0, 0, 1]]]).to(crop.transform_matrix.dtype)
        )
        expected = image.new_tensor([[[[0, 0, 0, 0], [0, 0, 1, 2], [0, 3, 4, 5], [0, 6, 7, 8]]]]) / 8
        self.assert_close(output, expected)

    @pytest.mark.parametrize("override", [{}, {"padding": 0}, {"padding": 2}])
    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_random_crop_explicit_padding_recomputes_static_canvas_without_saved_padding(
        self, device, dtype, mode, override
    ):
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3) / 8
        crop = K.RandomCrop((4, 4), padding=1, cropping_mode=mode, p=1.0)
        params = crop.forward_parameters(image.shape)
        params["src"] = image.new_tensor([[[0, 0], [3, 0], [3, 3], [0, 3]]])
        params.pop("padding_size")
        # The canvas is recomputed from the module's own padding; the matrix must follow the pixels even when the
        # call overrides the padding flag (#4801).
        output = crop(image, params=params, **override)
        self.assert_close(
            crop.transform_matrix, image.new_tensor([[[1, 0, 1], [0, 1, 1], [0, 0, 1]]]).to(crop.transform_matrix.dtype)
        )
        expected = image.new_tensor([[[[0, 0, 0, 0], [0, 0, 1, 2], [0, 3, 4, 5], [0, 6, 7, 8]]]]) / 8
        self.assert_close(output, expected)

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_random_crop_explicit_padding_partial_fit_uses_padded_canvas_4542(self, device, dtype, mode):
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3) / 8
        points = image.new_tensor([[[2, 2]]])
        boxes = image.new_tensor([[[[1, 1], [2, 1], [2, 2], [1, 2]]]])
        crop = K.RandomCrop((6, 4), padding=1, cropping_mode=mode, p=1.0)
        seq = K.AugmentationSequential(crop, data_keys=["input", "keypoints", "bbox"])
        # A forward call rejects the oversized crop (#4414); its replay still scales against the padded canvas.
        params = [
            ParamItem(name, oversized_random_crop_params(child, image.shape)) for name, child in seq.named_children()
        ]
        params[0].data["src"] = image.new_tensor([[[0, 0], [3, 0], [3, 5], [0, 5]]])
        params[0].data["dst"] = image.new_tensor([[[0, 0], [3, 0], [3, 5], [0, 5]]])
        output, out_points, out_boxes = seq(image, points, boxes, params=params)
        # #5463: in slice mode only height exceeds the padded canvas; resample keeps its warp scaling.
        # #5481: the slice stretch is on the half-pixel grid, y' = (y + 0.5) * 6 / 5 - 0.5.
        scale_w = 1.0 if mode == "slice" else 4 / 5
        point = (3.0, 3.7) if mode == "slice" else (2.4, 3.6)
        box_x = (2.0, 3.0) if mode == "slice" else (1.6, 2.4)
        box_y = (2.5, 3.7) if mode == "slice" else (2.4, 3.6)
        matrix_dtype = seq.transform_matrix.dtype
        self.assert_close(seq.transform_matrix[..., 0, 0], torch.tensor([scale_w], device=device, dtype=matrix_dtype))
        self.assert_close(seq.transform_matrix[..., 1, 1], torch.tensor([6 / 5], device=device, dtype=matrix_dtype))
        self.assert_close(out_points, image.new_tensor([[point]]))
        self.assert_close(
            out_boxes,
            image.new_tensor(
                [[[[box_x[0], box_y[0]], [box_x[1], box_y[0]], [box_x[1], box_y[1]], [box_x[0], box_y[1]]]]]
            ),
        )
        expected_rows = {
            "slice": [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.09375, 0.1875],
                [0.0, 0.21875, 0.34375, 0.46875],
                [0.0, 0.53125, 0.65625, 0.78125],
                [0.0, 0.5625, 0.65625, 0.75],
                [0.0, 0.0, 0.0, 0.0],
            ],
            "resample": [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 5 / 192, 0.15625, 5 / 96],
                [0.0, 0.28125, 0.4375, 0.125],
                [0.0, 0.59375, 0.75, 0.203125],
                [0.0, 25 / 48, 0.625, 1 / 6],
                [0.0, 0.0, 0.0, 0.0],
            ],
        }
        expected = image.new_tensor(expected_rows[mode]).reshape(1, 1, 6, 4)
        # Half-precision resampling rounds its matrix and grid, so this is a bound in units of the dtype's eps (3e-3 in
        # float16); the matrix is pinned exactly above. The dominant term is the forward matrix, which
        # normalize_homography already builds in the half dtype: in bfloat16 its x scale 16/15 rounds to 1.0703125
        # and its translation is several ulps off, which alone leaves the right column, next to the canvas edge, about
        # 1.6 eps off with an exact inverse and a float64 grid. Measured 1.54 eps in bfloat16; a first-order worst
        # case is about 3.4 eps.
        half = dtype in (torch.float16, torch.bfloat16)
        tolerance = {"rtol": 0.0, "atol": 3 * torch.finfo(dtype).eps} if half and mode == "resample" else {}
        self.assert_close(output, expected, **tolerance)
        self.assert_close(output[0, 0, 0], image.new_tensor([0, 0, 0, 0]))
        assert output.shape == (1, 1, 6, 4)

    @pytest.mark.parametrize("p", [1.0, 0.0])
    @pytest.mark.parametrize("mode", ["slice", "resample"])
    @pytest.mark.parametrize("size", [(10, 10), (10, 4), (4, 10)])
    def test_convention_random_crop_oversized_size_raises_4414(self, device, dtype, mode, size, p):
        # #4414: a crop larger than the input without pad_if_needed returned an upscale of the input. It raises
        # whether or not the batch is selected, so a p < 1 pipeline does not fail only on some calls.
        image = torch.rand(2, 1, 6, 8, device=device, dtype=dtype)
        crop = K.RandomCrop(size, cropping_mode=mode, p=p)
        with pytest.raises(
            ValueError, match=r"size \(\d+, \d+\) is larger than the input \(6, 8\).*pad_if_needed=True"
        ):
            crop(image)
        with pytest.raises(ValueError, match="pad_if_needed"):
            crop.forward_parameters(image.shape)
        with pytest.raises(ValueError, match="pad_if_needed"):
            K.AugmentationSequential(crop, data_keys=["input", "keypoints"])(image, image.new_zeros(2, 1, 2))

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_convention_random_crop_size_is_checked_against_the_padded_canvas_4414(self, device, dtype, mode):
        image = torch.rand(1, 1, 6, 8, device=device, dtype=dtype)
        # One pixel of padding per side leaves an 8 x 10 canvas: too small for 10 x 10, enough for 8 x 10.
        with pytest.raises(ValueError, match=r"padded canvas \(8, 10\)"):
            K.RandomCrop((10, 10), padding=1, cropping_mode=mode, p=1.0)(image)
        assert K.RandomCrop((8, 10), padding=1, cropping_mode=mode, p=1.0)(image).shape == (1, 1, 8, 10)
        # (1, 2) pads each side of the width by one and of the height by two, a 10 x 10 canvas.
        assert K.RandomCrop((10, 10), padding=(1, 2), cropping_mode=mode, p=1.0)(image).shape == (1, 1, 10, 10)
        assert K.RandomCrop((10, 10), pad_if_needed=True, cropping_mode=mode, p=1.0)(image).shape == (1, 1, 10, 10)
        assert K.RandomCrop((6, 8), cropping_mode=mode, p=1.0)(image).shape == (1, 1, 6, 8)
        # pad_if_needed only pads an input smaller than size, so negative explicit padding can leave a 6 x 7 canvas;
        # with pad_if_needed=True that is not rejected, and the crop keeps its resize.
        for padding in [(-1, 0, 0, 0), -1]:
            crop = K.RandomCrop((6, 8), padding=padding, pad_if_needed=True, cropping_mode=mode, p=1.0)
            assert crop(image).shape == (1, 1, 6, 8)

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    @pytest.mark.parametrize("size", [(10, 10), (10, 4), (4, 10)])
    def test_convention_random_crop_oversized_replay_rescales_matrix_axes_4414(self, device, dtype, mode, size):
        """Replayed oversized params are not checked (#4414): resample mode rescales both matrix axes; slice mode only
        the oversized one, as its resize (#5463), on the resize's half-pixel grid (#5481)."""
        image = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8) / 48
        crop = K.RandomCrop(size, cropping_mode=mode, p=1.0)
        params = oversized_random_crop_params(crop, image.shape)
        h, w = size
        left, top = (2, 0) if size == (10, 4) else ((0, 1) if size == (4, 10) else (0, 0))
        params["src"] = image.new_tensor(
            [[[left, top], [left + w - 1, top], [left + w - 1, top + h - 1], [left, top + h - 1]]]
        )
        output = crop(image, params=params)
        needs_scale = h > 6 or w > 8
        scale_w = (w / 8 if w > 8 else 1.0) if mode == "slice" else (w / 8 if needs_scale else 1.0)
        scale_h = (h / 6 if h > 6 else 1.0) if mode == "slice" else (h / 6 if needs_scale else 1.0)
        shift_x = (scale_w - 1) / 2 if mode == "slice" else 0.0
        shift_y = (scale_h - 1) / 2 if mode == "slice" else 0.0
        self.assert_close(
            crop.transform_matrix,
            torch.tensor(
                [[[scale_w, 0, shift_x - left], [0, scale_h, shift_y - top], [0, 0, 1]]],
                device=device,
                dtype=crop.transform_matrix.dtype,
            ),
        )
        # Explicit ramp rows distinguish the slice resize from the mis-scaled, zero-padded warp.
        rows = {
            ((10, 10), "slice"): [40, 40.7, 41.5, 42.3, 43.1, 43.9, 44.7, 45.5, 46.3, 47],
            ((10, 10), "resample"): [24, 24.48, 24.96, 25.44, 25.92, 26.4, 26.88, 27.36, 27.84, 22.56],
            ((10, 4), "slice"): [2, 3, 4, 5],
            ((10, 4), "resample"): [4, 6, 0, 0],
            ((4, 10), "slice"): [8, 8.7, 9.5, 10.3, 11.1, 11.9, 12.7, 13.5, 14.3, 15],
            ((4, 10), "resample"): [12, 12.8, 13.6, 14.4, 15.2, 16, 16.8, 17.6, 18.4, 15.2],
        }
        row = -1 if size == (10, 10) else 0
        self.assert_close(output[0, 0, row], image.new_tensor(rows[size, mode]) / 48, low_tolerance=True)

    def test_convention_random_resized_crop_size_modes_and_inverse(self, device, dtype):
        x = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        kwargs = {"size": (3, 4), "scale": (1.0, 1.0), "ratio": (0.75, 0.75), "p": 1.0}
        for mode in ("slice", "resample"):
            crop = K.RandomResizedCrop(cropping_mode=mode, **kwargs)
            output = crop(x)
            assert output.shape == (1, 1, 3, 4)
            assert crop.inverse(output).shape == x.shape

        nearest = K.RandomResizedCrop(
            size=(6, 8),
            scale=(1.0, 1.0),
            ratio=(0.75, 0.75),
            resample="nearest",
            align_corners=True,
            cropping_mode="resample",
            p=1.0,
        )
        params = nearest.forward_parameters(x.shape)
        params["src"] = torch.tensor([[[0, 0], [7, 0], [7, 5], [0, 5]]], device=device, dtype=dtype)
        params["dst"] = torch.tensor([[[0, 0], [7, 0], [7, 5], [0, 5]]], device=device, dtype=dtype)
        self.assert_close(nearest(x, params=params), x)

    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize("mode", ["slice", "resample"])
    @pytest.mark.parametrize("crop_cls", [K.CenterCrop, K.RandomCrop])
    @pytest.mark.parametrize("size", [(1, 1), (1, 3), (3, 1)])
    def test_convention_crop_inverse_with_a_one_pixel_axis(self, size, crop_cls, mode, align_corners, device, dtype):
        # grid_sample cannot place a source axis of length 1: the inverse spread the crop's only row or column over
        # the whole canvas (align_corners=True) or into the next pixel. It pastes the crop back like any other.
        torch.manual_seed(0)
        x = (torch.arange(1, 36, device=device, dtype=dtype) / 35).reshape(1, 1, 5, 7)
        kwargs = {"p": 1.0} if crop_cls is K.RandomCrop else {}
        crop = crop_cls(size, cropping_mode=mode, align_corners=align_corners, **kwargs)
        output = crop(x)
        left, top = crop._params["src"][0, 0].long().tolist()
        expected = torch.zeros_like(x)
        expected[..., top : top + size[0], left : left + size[1]] = x[..., top : top + size[0], left : left + size[1]]
        self.assert_close(crop.inverse(output), expected, low_tolerance=True)
        inverse_matrix = crop.compute_inverse_transformation(crop.transform_matrix)
        self.assert_close(
            crop.inverse_masks(output, crop._params, crop.flags, inverse_matrix), expected, low_tolerance=True
        )

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_convention_random_crop_inverse_of_an_oversized_crop(self, mode, device, dtype):
        # The inverse rebuilt the matrix from the crop output's shape, so the scale of an oversized crop was lost and
        # the inverse took the top-left corner of the upscaled crop. It scales against the recorded canvas now.
        ys, xs = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
        ramp = ((xs + 2 * ys) / 15)[None, None].to(device, dtype)
        crop = K.RandomCrop((10, 10), p=1.0, cropping_mode=mode)
        # A forward call rejects the oversized crop (#4414); the inverse of its replay still undoes the scale.
        restored = crop.inverse(crop(ramp, params=oversized_random_crop_params(crop, ramp.shape)))
        # Slice mode upsamples on the half-pixel grid, which clamps at the border.
        self.assert_close(restored[..., 1:-1, 1:-1], ramp[..., 1:-1, 1:-1], low_tolerance=True)

    @pytest.mark.parametrize("padding", [1, -1, (1, -1)])
    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_convention_random_crop_mask_inverse_with_a_per_channel_fill(self, mode, padding, device, dtype):
        # Removing the pre-crop padding from a mask went through the forward padding, whose per-channel image fill
        # does not fit a one-channel mask, and raised.
        crop = K.RandomCrop((3, 5), padding=padding, fill=(0.1, 0.2, 0.3), p=1.0, cropping_mode=mode)
        seq = K.AugmentationSequential(crop, data_keys=["input", "mask"])
        image = torch.rand(1, 3, 5, 7, device=device, dtype=dtype)
        mask = torch.rand(1, 1, 5, 7, device=device, dtype=dtype)
        restored_image, restored_mask = seq.inverse(*seq(image, mask), data_keys=["input", "mask"])
        assert restored_image.shape == image.shape
        assert restored_mask.shape == mask.shape

    @pytest.mark.parametrize("padding", [-1, (1, -1), (-1, 2, 0, -1)])
    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_convention_random_crop_inverse_restores_a_negatively_padded_canvas(self, mode, padding, device, dtype):
        # Negative padding crops the input before the crop: the inverse pads that border back onto the canvas.
        x = torch.arange(35, device=device, dtype=dtype).reshape(1, 1, 5, 7)
        crop = K.RandomCrop((3, 5), padding=padding, p=1.0, cropping_mode=mode)
        restored = crop.inverse(crop(x))
        assert restored.shape == x.shape
        if padding == -1:
            expected = torch.zeros_like(x)
            expected[..., 1:4, 1:6] = x[..., 1:4, 1:6]
            self.assert_close(restored, expected, low_tolerance=True)

    def test_convention_resized_crop_with_a_one_pixel_crop(self, device, dtype):
        # A one-pixel crop axis has no corner-aligned scale. Slice mode repeats the pixel, and resample mode, which
        # returned NaN, now repeats it too instead of sampling its neighbours; the inverse puts it back.
        x = torch.arange(35, device=device, dtype=dtype).reshape(1, 1, 5, 7)
        kwargs = {"size": (3, 3), "scale": (1.0, 1.0), "ratio": (1.0, 1.0), "align_corners": True, "p": 1.0}
        slice_crop = K.RandomResizedCrop(cropping_mode="slice", **kwargs)
        params = slice_crop.forward_parameters(x.shape)
        params["src"] = torch.tensor([[[4.0, 3.0], [4.0, 3.0], [4.0, 3.0], [4.0, 3.0]]], device=device, dtype=dtype)
        slice_output = slice_crop(x, params=params)
        self.assert_close(slice_output, torch.full_like(slice_output, 25))
        resample_output = K.RandomResizedCrop(cropping_mode="resample", **kwargs)(x, params=params)
        self.assert_close(resample_output, slice_output)
        expected = torch.zeros_like(x)
        expected[..., 3, 4] = 25
        self.assert_close(slice_crop.inverse(slice_output, params=params), expected, low_tolerance=True)

    @pytest.mark.parametrize(("canvas", "column", "row"), [(256, 200, 180), (512, 256, 256), (512, 257, 300)])
    def test_convention_resized_crop_with_a_one_pixel_crop_on_a_large_canvas(self, canvas, column, row, device, dtype):
        # A scale large enough to push the next canvas pixel off the output overflowed the translation in float16
        # (448 x 200 > 65504): the matrix held -inf and the inverse NaN. The one-pixel axis is a translation, and
        # the inverse clears the canvas next to the crop by integer index: in bfloat16, 256 and 257 coincide.
        x = torch.ones(1, 1, canvas, canvas, device=device, dtype=dtype)
        kwargs = {"size": (224, 224), "scale": (1.0, 1.0), "ratio": (1.0, 1.0), "align_corners": True, "p": 1.0}
        slice_crop = K.RandomResizedCrop(cropping_mode="slice", **kwargs)
        params = slice_crop.forward_parameters(x.shape)
        params["src"] = torch.tensor([[[column, row]] * 4], device=device, dtype=torch.float32)
        slice_output = slice_crop(x, params=params)
        assert torch.isfinite(slice_crop.transform_matrix).all()
        resample_output = K.RandomResizedCrop(cropping_mode="resample", **kwargs)(x, params=params)
        self.assert_close(resample_output, slice_output)
        restored = slice_crop.inverse(slice_output, params=params)
        if device.type == "mps" and dtype in (torch.float16, torch.bfloat16):
            # MPS samples a half-precision image on a half-precision grid, about 0.1 px off on a 512-pixel axis, so
            # only the place of the restored pixel is exact.
            assert restored.count_nonzero() == 1
            assert restored[..., row, column] > 0.5
        else:
            expected = torch.zeros_like(x)
            expected[..., row, column] = 1
            self.assert_close(restored, expected, low_tolerance=True)
        # Border padding extends the crop's only pixel, which is the pixel itself.
        self.assert_close(
            slice_crop.inverse(slice_output, params=params, padding_mode="border"),
            torch.ones_like(x),
            low_tolerance=True,
        )

    @pytest.mark.parametrize("size", [(1, 1), (1, 3), (3, 1)])
    def test_convention_resized_crop_with_a_one_pixel_output_axis(self, size, device, dtype):
        # The box vertices are collinear along a one-pixel axis, and the solved matrix was NaN: resample mode
        # returned NaN and the slice-mode inverse a canvas of NaN. Corner-aligned resizing samples the crop's first
        # row or column there, so both modes return it and the inverse puts it back.
        x = torch.arange(1, 36, device=device, dtype=dtype).reshape(1, 1, 5, 7)
        kwargs = {"size": size, "scale": (1.0, 1.0), "ratio": (7 / 5, 7 / 5), "align_corners": True, "p": 1.0}
        slice_crop = K.RandomResizedCrop(cropping_mode="slice", **kwargs)
        slice_output = slice_crop(x)
        resample_output = K.RandomResizedCrop(cropping_mode="resample", **kwargs)(x, params=slice_crop._params)
        self.assert_close(resample_output, slice_output, low_tolerance=True)
        expected = torch.zeros_like(x)
        rows = slice(0, 1) if size[0] == 1 else slice(None)
        columns = slice(0, 1) if size[1] == 1 else slice(None)
        expected[..., rows, columns] = x[..., rows, columns]
        self.assert_close(slice_crop.inverse(slice_output), expected, low_tolerance=True)
        assert slice_crop.inverse(slice_output).isfinite().all()

    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize(
        "make_crop",
        [
            lambda ac: K.CenterCrop((8, 11), align_corners=ac, cropping_mode="slice"),
            lambda ac: K.RandomCrop((8, 11), align_corners=ac, p=1.0, cropping_mode="slice"),
            lambda ac: K.RandomCrop((8, 11), padding=(2, 1), align_corners=ac, p=1.0, cropping_mode="slice"),
            lambda ac: K.RandomCrop((24, 33), pad_if_needed=True, align_corners=ac, p=1.0, cropping_mode="slice"),
            lambda ac: K.RandomCrop((24, 33), align_corners=ac, p=1.0, cropping_mode="slice"),
            lambda ac: K.RandomResizedCrop((12, 12), scale=(0.3, 0.5), align_corners=ac, p=1.0, cropping_mode="slice"),
        ],
        ids=["center", "random", "random-padding", "random-pad-if-needed", "random-oversized", "resized"],
    )
    def test_convention_slice_crop_inverse_follows_the_transform_matrix(self, make_crop, align_corners, device, dtype):
        # Slice mode records the crop's transform_matrix like resample mode, and its inverse warps back with it. A
        # bilinear resize and warp reproduce a linear ramp, so the ramp comes back wherever the crop covered it.
        torch.manual_seed(0)
        height, width = 20, 30
        ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        ramp = (torch.stack([xs / width, ys / height, (xs + 2 * ys) / (width + 2 * height)])[None] * 0.9 + 0.05).to(
            device, dtype
        )
        ramp = ramp.expand(2, -1, -1, -1).contiguous()
        crop = make_crop(align_corners)
        if isinstance(crop, K.RandomCrop):
            # A forward call rejects an oversized crop (#4414); its replay still records the stretched matrix.
            restored = crop.inverse(crop(ramp, params=oversized_random_crop_params(crop, ramp.shape)))
        else:
            restored = crop.inverse(crop(ramp))
        assert restored.shape == ramp.shape
        # Canvas pixels that map at least one pixel inside the crop output.
        # Mapped on the CPU in float64 (MPS has no float64).
        points = torch.stack([xs.flatten(), ys.flatten(), torch.ones(height * width, dtype=torch.long)]).double()
        mapped = crop.transform_matrix.cpu().double() @ points
        out_height, out_width = crop(ramp, params=crop._params).shape[-2:]
        u, v = mapped[:, 0] / mapped[:, 2], mapped[:, 1] / mapped[:, 2]
        inside = (u >= 1) & (u <= out_width - 2) & (v >= 1) & (v <= out_height - 2)
        inside = inside.view(2, 1, height, width).to(device).expand_as(ramp)
        assert inside.any()
        self.assert_close(restored[inside], ramp[inside], low_tolerance=True)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize(
        "shape,crops",
        [
            ((8, 8), {(8, 8)}),
            ((8, 6), {(8, 6), (7, 6)}),
            ((6, 8), {(6, 8), (6, 7)}),
            ((7, 8), {(7, 8), (7, 7)}),
        ],
        ids=["square", "portrait", "landscape_at_max_ratio", "landscape"],
    )
    def test_convention_random_resized_crop_full_scale_keeps_the_whole_image_4814(self, shape, crops):
        # #4814: a candidate used to have to be strictly smaller than the input, and the fallback compared
        # H / W with min(ratio), so scale=(1, 1) cropped square, portrait and most landscape inputs
        # (8 x 6 -> 4 x 6, 7 x 8 -> 6 x 8). As in torchvision's get_params, a candidate may equal the input, and
        # one that rounds a pixel short on the longer side (7 x 6 for 8 x 6, in 18% of draws) also fits.
        torch.manual_seed(0)
        src = K.RandomResizedCrop((4, 4), scale=(1.0, 1.0), p=1.0).forward_parameters((256, 1, *shape))["src"]
        heights = (src[:, 2, 1] - src[:, 1, 1] + 1).long().tolist()
        widths = (src[:, 1, 0] - src[:, 0, 0] + 1).long().tolist()
        assert set(zip(heights, widths)) == crops

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize(
        "shape,ratio,crop",
        [
            ((224, 224), (1.5, 2.0), (149, 224)),
            ((100, 60), (3.0 / 4.0, 4.0 / 3.0), (80, 60)),
            ((60, 100), (0.5, 0.75), (60, 45)),
            ((60, 100), torch.tensor([0.5, 0.75]), (60, 45)),
        ],
        ids=["narrower_than_min_ratio", "portrait_narrower_than_min_ratio", "wider_than_max_ratio", "tensor_ratio"],
    )
    def test_convention_random_resized_crop_fallback_follows_torchvision_4814(self, shape, ratio, crop):
        # #4814: when no candidate fits, the crop size matches torchvision's get_params. ``ratio`` is width / height:
        # an input narrower than min(ratio) keeps its width, one wider than max(ratio) keeps its height.
        torch.manual_seed(0)
        aug = K.RandomResizedCrop((4, 4), scale=(1.0, 1.0), ratio=ratio, p=1.0)
        src = aug.forward_parameters((1, 1, *shape))["src"]
        assert ((src[0, 2, 1] - src[0, 1, 1]).item() + 1, (src[0, 1, 0] - src[0, 0, 0]).item() + 1) == crop

    @pytest.mark.device_agnostic
    def test_wart_crop_siblings_disagree_on_integer_size_4417(self):
        # #4417: CenterCrop accepts an int while its random siblings reject it.
        assert K.CenterCrop(4).size == (4, 4)
        with pytest.raises(AssertionError):
            K.RandomCrop(4)(torch.ones(1, 1, 6, 8))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            K.RandomCrop(4, pad_if_needed=True)(torch.ones(1, 1, 6, 8))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            K.RandomResizedCrop(4)  # type: ignore[arg-type]

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_convention_random_crop_matrix_maps_original_coordinates_4801(self, device, dtype, mode):
        # #4801: the recorded matrix and the pixel both map (2, 1) to (3, 2).
        image = torch.zeros(1, 1, 3, 4, device=device, dtype=dtype)
        image[0, 0, 1, 2] = 1  # pixel (x=2, y=1); cropping the whole padded canvas has one placement
        seq = K.AugmentationSequential(
            K.RandomCrop((5, 6), padding=1, cropping_mode=mode, p=1.0), data_keys=["input", "keypoints"]
        )
        output, points = seq(image, image.new_tensor([[[2.0, 1.0]]]))
        assert output[0, 0].argmax().item() == 2 * 6 + 3
        self.assert_close(points, image.new_tensor([[[3.0, 2.0]]]))
        mapped = seq.transform_matrix[0] @ image.new_tensor([2.0, 1.0, 1.0]).to(seq.transform_matrix.dtype)
        self.assert_close(mapped[:2].to(points.dtype), points[0, 0], rtol=0, atol=0)

    @pytest.mark.parametrize("mode", ["slice", "resample"])
    def test_convention_random_crop_pad_if_needed_matrix_includes_padding_4801(self, device, dtype, mode):
        # #4801: automatic padding belongs in the original-input-to-output matrix.
        image = torch.zeros(1, 1, 5, 7, device=device, dtype=dtype)
        image[0, 0, 2, 1] = 1  # pixel (x=1, y=2)
        torch.manual_seed(0)
        seq = K.AugmentationSequential(
            K.RandomCrop((6, 9), pad_if_needed=True, cropping_mode=mode, p=1.0), data_keys=["input", "keypoints"]
        )
        output, points = seq(image, image.new_tensor([[[1.0, 2.0]]]))
        row, col = divmod(output[0, 0].argmax().item(), 9)
        self.assert_close(points, image.new_tensor([[[col, row]]]))  # the keypoint follows the pixel
        via_matrix = seq.transform_matrix[0] @ image.new_tensor([1.0, 2.0, 1.0]).to(seq.transform_matrix.dtype)
        self.assert_close(points[0, 0], via_matrix[:2].to(points.dtype), rtol=0, atol=0)

    @pytest.mark.device_agnostic
    def test_convention_interpolate_matrix_follows_sampled_grid_4804(self):
        # The ramp value is the source x sampled at output column 1.
        ramp = torch.arange(7.0, dtype=torch.float64).expand(1, 1, 5, 7).contiguous()
        for align_corners in (True, False):
            aug = K.Resize((10, 14), align_corners=align_corners)
            aug.set_rng_device_and_dtype("cpu", torch.float64)
            sampled = aug(ramp)[0, 0, 2, 1]
            inverse = torch.linalg.inv(aug.transform_matrix[0])
            self.assert_close(sampled, inverse[0, 0] + inverse[0, 2], atol=1e-12, rtol=1e-12)

    @pytest.mark.device_agnostic
    def test_random_resized_crop_slice_mode_accepts_nearest_4802(self):
        # #4802: slice mode drops the default align_corners for nearest resampling.
        image = torch.rand(1, 1, 8, 8)
        for kwargs in ({"cropping_mode": "resample"}, {"align_corners": None}, {}, {"align_corners": False}):
            aug = K.RandomResizedCrop((4, 4), resample="nearest", p=1.0, **kwargs)
            assert aug(image).shape == (1, 1, 4, 4)
        # Slice mode matches the result of passing align_corners=None explicitly.
        params = aug.forward_parameters(image.shape)
        default = K.RandomResizedCrop((4, 4), resample="nearest", p=1.0)(image, params=params)
        explicit = K.RandomResizedCrop((4, 4), resample="nearest", align_corners=None, p=1.0)(image, params=params)
        assert torch.equal(default, explicit)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("resample", ["nearest", "bilinear", "bicubic"])
    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize("nested", [False, True])
    def test_convention_random_resized_crop_mask_override_none_follows_module_4854(
        self, cropping_mode, resample, align_corners, nested
    ):
        # #4854: a mask override with align_corners=None means the module's align_corners in both cropping modes.
        # Slice mode used to leave it None, which interpolate reads as False, so with the default
        # align_corners=True a bilinear or bicubic mask no longer lined up with the image.
        image = torch.rand(2, 1, 16, 16)
        aug = K.RandomResizedCrop(
            (11, 11), resample=resample, align_corners=align_corners, cropping_mode=cropping_mode, p=1.0
        )
        inner = K.AugmentationSequential(aug, data_keys=["input", "mask"]) if nested else aug
        seq = K.AugmentationSequential(
            inner,
            data_keys=["input", "mask"],
            extra_args={DataKey.MASK: {"resample": Resample.get(resample), "align_corners": None}},
        )
        output, mask = seq(image, image.clone())
        self.assert_close(mask, output)

    def test_convention_resize_side_policies_and_inverse(self, device, dtype):
        x = torch.arange(70, device=device, dtype=dtype).reshape(1, 1, 7, 10)
        exact = K.Resize((3, 5), p=1.0)
        assert exact(x).shape == (1, 1, 3, 5)
        assert exact.inverse(exact(x)).shape == x.shape
        assert K.Resize(4, side="short", p=1.0)(x).shape == (1, 1, 4, 5)
        assert K.Resize(4, side="long", p=1.0)(x).shape == (1, 1, 2, 4)
        assert K.Resize(4, side="vert", p=1.0)(x).shape == (1, 1, 4, 5)
        assert K.Resize(4, side="horz", p=1.0)(x).shape == (1, 1, 2, 4)
        portrait = x.transpose(-1, -2)
        assert K.Resize(4, side="vert", p=1.0)(portrait).shape == (1, 1, 4, 2)
        assert K.Resize(4, side="horz", p=1.0)(portrait).shape == (1, 1, 5, 4)
        assert K.LongestMaxSize(4)(x).shape == (1, 1, 2, 4)
        assert K.SmallestMaxSize(4)(x).shape == (1, 1, 4, 5)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("kind", ["resize", "longest"])
    def test_convention_resize_rejects_a_truncated_zero_dimension(self, kind):
        aug = K.Resize(4, side="long") if kind == "resize" else K.LongestMaxSize(4)
        with pytest.raises(AssertionError, match="2 positive integers"):
            aug(torch.ones(1, 1, 1, 10))

    def test_convention_pad_to_smaller_target_crops_and_inverse_regrows_4410(self, device, dtype):
        # A target smaller than the input crops at the right/bottom. Every kept pixel keeps its coordinates, so the
        # matrix is identity and keypoints and boxes are untouched. inverse restores the input shape and fills the
        # discarded region with zeros, as the crop inverses do: the cropped pixels cannot come back.
        x = torch.arange(1, 49, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        crop = K.PadTo((4, 5), pad_value=9)
        seq = K.AugmentationSequential(crop, data_keys=["input", "keypoints", "bbox"])
        points = x.new_tensor([[[7, 5]]])
        boxes = x.new_tensor([[[[6, 4], [7, 4], [7, 5], [6, 5]]]])
        output, out_points, out_boxes = seq(x, points, boxes)
        self.assert_close(out_points, points)
        self.assert_close(out_boxes, boxes)
        self.assert_close(output, x[..., :4, :5])
        self.assert_close(crop.transform_matrix, torch.eye(3, device=device, dtype=dtype)[None])

        expected = torch.zeros_like(x)
        expected[..., :4, :5] = x[..., :4, :5]
        self.assert_close(crop.inverse(output), expected)
        restored, restored_points, restored_boxes = seq.inverse(output, out_points, out_boxes)
        self.assert_close(restored, expected)
        self.assert_close(restored_points, points)
        self.assert_close(restored_boxes, boxes)

    @pytest.mark.parametrize("pad_mode", ["constant", "replicate", "reflect"])
    def test_convention_pad_to_inverse_of_a_mixed_target_restores_the_shape_4410(self, pad_mode, device, dtype):
        # Crop the height and pad the width. inverse removes the padding exactly and regrows the cropped rows with
        # zeros whatever pad_mode is: replicate or reflect would invent rows from the pixels that were kept.
        x = torch.arange(1, 49, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        pad = K.PadTo((4, 12), pad_mode=pad_mode)
        output = pad(x)
        assert output.shape == (1, 1, 4, 12)
        expected = torch.zeros_like(x)
        expected[..., :4, :] = x[..., :4, :]
        self.assert_close(pad.inverse(output), expected)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64, torch.float32])
    def test_convention_pad_to_mask_inverse_regrows_with_zeros_4410(self, mask_dtype, device):
        # Masks take the same path: a cropped mask inverts to the input shape, background in the regrown region.
        image = torch.rand(2, 3, 6, 8, device=device)
        mask = torch.ones(2, 1, 6, 8, device=device, dtype=mask_dtype)
        seq = K.AugmentationSequential(K.PadTo((4, 10)), data_keys=["input", "mask"])
        _, restored = seq.inverse(*seq(image, mask))
        assert restored.shape == mask.shape
        assert restored.dtype == mask_dtype
        expected = torch.zeros_like(mask)
        expected[..., :4, :] = 1
        assert torch.equal(restored, expected)

    def test_convention_pad_to_crop_if_exceeds_false_inverse_is_identity_4410(self, device, dtype):
        # With crop_if_exceeds=False nothing was cropped, so inverse returns the input unchanged.
        x = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        pad = K.PadTo((4, 5), crop_if_exceeds=False)
        self.assert_close(pad.inverse(pad(x)), x)

    def test_convention_pad_to_right_bottom_padding_round_trips(self, device, dtype):
        x = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        pad = K.PadTo((10, 12), pad_value=9)
        output = pad(x)
        assert output.shape == (1, 1, 10, 12)
        self.assert_close(output[..., :6, :8], x)
        self.assert_close(output[..., 6:, :], torch.full((1, 1, 4, 12), 9, device=device, dtype=dtype))
        self.assert_close(pad.inverse(output), x)

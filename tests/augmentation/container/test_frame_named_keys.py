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

"""Frame-named box and keypoint keys of ``AugmentationSequential`` (kornia#6710).

Expected values are written by hand from the two frames: pixel ``i`` spans ``[i, i + 1)`` in the edge frame and is
centred at ``i`` in the pixel-centre frame. A flip of a ``W``-pixel image maps the edge-frame ``x`` to ``W - x`` and the
pixel-centre ``x`` to ``W - 1 - x``; ``Resize`` 2x with ``align_corners=False`` maps the edge-frame ``x`` to ``2 x`` and
the pixel-centre ``x`` to ``2 x + 1/2``.
"""

import warnings

import pytest
import torch

import kornia.augmentation as K
from kornia.augmentation import BoxFrameWarning
from kornia.augmentation.utils import box_frames
from kornia.constants import DataKey
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints

from testing.base import BaseTester

_BOX = [[[10.0, 12.0, 30.0, 40.0]]]
_CORNERS = [[[[10.0, 12.0], [30.0, 12.0], [30.0, 40.0], [10.0, 40.0]]]]


def _flip_and_resize():
    return (
        ("hflip", lambda: K.RandomHorizontalFlip(p=1.0)),
        ("resize2x", lambda: K.Resize((128, 128), align_corners=False)),
    )


@pytest.fixture
def fresh_warnings(monkeypatch):
    # The warnings fire once per process; give each test its own record.
    monkeypatch.setattr(box_frames, "_warned", set())


class TestConventionFrameNamedKeys(BaseTester):
    @pytest.mark.parametrize(
        "key, expected",
        [
            # edge frame: flip W - x, resize 2 x
            ("bbox_xyxy_edge", {"hflip": [34.0, 12.0, 54.0, 40.0], "resize2x": [20.0, 24.0, 60.0, 80.0]}),
            # pixel-centre frame: flip W - 1 - x, resize 2 x + 1/2, the numbers of the bare key
            ("bbox_xyxy_index", {"hflip": [33.0, 12.0, 53.0, 40.0], "resize2x": [20.5, 24.5, 60.5, 80.5]}),
            ("bbox_xyxy", {"hflip": [33.0, 12.0, 53.0, 40.0], "resize2x": [20.5, 24.5, 60.5, 80.5]}),
        ],
    )
    def test_convention_xyxy_keys_move_boxes_in_their_frame_6710(self, key, expected, device, dtype):
        image = torch.rand(1, 3, 64, 64, device=device, dtype=dtype)
        box = torch.tensor(_BOX, device=device, dtype=dtype)
        for name, make in _flip_and_resize():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", BoxFrameWarning)
                seq = K.AugmentationSequential(make(), data_keys=["input", key])
            out = seq(image, box)[1]
            self.assert_close(out, torch.tensor([[expected[name]]], device=device, dtype=dtype))

    @pytest.mark.parametrize(
        "key, hflip_x",
        [("bbox_edge", (34.0, 54.0)), ("bbox_index", (33.0, 53.0)), ("bbox", (33.0, 53.0))],
    )
    def test_convention_corner_keys_move_boxes_in_their_frame_6710(self, key, hflip_x, device, dtype):
        image = torch.rand(1, 3, 64, 64, device=device, dtype=dtype)
        corners = torch.tensor(_CORNERS, device=device, dtype=dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BoxFrameWarning)
            seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", key])
        out = seq(image, corners)[1]
        x0, x1 = hflip_x
        expected = torch.tensor([[[[x0, 12.0], [x1, 12.0], [x1, 40.0], [x0, 40.0]]]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    def test_convention_keypoints_edge_moves_points_in_the_edge_frame_6710(self, device, dtype):
        image = torch.rand(1, 3, 64, 64, device=device, dtype=dtype)
        points = torch.tensor([[[10.0, 12.0], [30.0, 40.0]]], device=device, dtype=dtype)
        expected = {
            "hflip": {"keypoints_edge": [[54.0, 12.0], [34.0, 40.0]], "keypoints": [[53.0, 12.0], [33.0, 40.0]]},
            "resize2x": {"keypoints_edge": [[20.0, 24.0], [60.0, 80.0]], "keypoints": [[20.5, 24.5], [60.5, 80.5]]},
        }
        for name, make in _flip_and_resize():
            for key in ("keypoints_edge", "keypoints"):
                seq = K.AugmentationSequential(make(), data_keys=["input", key])
                out = seq(image, points)[1]
                assert out.dtype == dtype
                self.assert_close(out, torch.tensor([expected[name][key]], device=device, dtype=dtype))

    @pytest.mark.parametrize("autocast", [False, True])
    def test_convention_integer_edge_keypoints_keep_fractional_resize_6710(self, device, autocast):
        # Pixel edges scale by 6 / 4. Integer input must not truncate the half pixels on export.
        image = torch.zeros(1, 1, 4, 4, device=device)
        points = torch.tensor([[[1, 1], [3, 2]]], device=device)
        seq = K.AugmentationSequential(K.Resize((6, 6), align_corners=False), data_keys=["input", "keypoints_edge"])
        with torch.autocast(device.type, enabled=autocast):
            out = seq(image, points)
            restored = seq.inverse(*out)[1]
        assert out[1].dtype == torch.float32
        self.assert_close(out[1], image.new_tensor([[[1.5, 1.5], [4.5, 3.0]]]))
        self.assert_close(restored, points.float())

    @pytest.mark.parametrize(
        "key, expected",
        [
            ("bbox_xyxy_edge", [1.5, 1.5, 4.5, 3.0]),
            ("bbox_xyxy_index", [1.75, 1.75, 4.75, 3.25]),
            ("bbox_xywh", [1.5, 1.5, 4.5, 3.0]),
        ],
    )
    def test_convention_integer_boxes_keep_fractional_resize_under_autocast_6710(self, key, expected, device):
        # Edges scale by 1.5. Pixel centres acquire an additional (1.5 - 1) / 2 offset.
        image = torch.zeros(1, 1, 4, 4, device=device)
        boxes = torch.tensor([[[1, 1, 3, 2]]], device=device)
        seq = K.AugmentationSequential(K.Resize((6, 6), align_corners=False), data_keys=["input", key])
        with torch.autocast(device.type):
            out = seq(image, boxes)[1]
        assert out.dtype == torch.float32
        self.assert_close(out, image.new_tensor([[expected]]))

    def test_convention_mix_keypoints_use_pixel_centre_handlers_6710(self, device, dtype):
        class FlipMix(K.MixAugmentationBaseV2):
            def apply_transform(self, input, params, flags):
                return input.flip(-1)

            def apply_transform_keypoint(self, input, params, flags):
                return torch.stack((63 - input[..., 0], input[..., 1]), dim=-1)

        image = torch.zeros(1, 1, 4, 64, device=device, dtype=dtype)
        points = image.new_tensor([[[10, 2]]])
        for key, x in (("keypoints", 53), ("keypoints_edge", 54)):
            keys = ["input", key]
            mix = FlipMix(p=1.0, p_batch=1.0, data_keys=keys)
            expected = image.new_tensor([[[x, 2]]])
            self.assert_close(mix(image, points)[1], expected, atol=0, rtol=0)
            seq = K.AugmentationSequential(mix, K.RandomVerticalFlip(p=1.0), data_keys=keys)
            # The next operation must still see the original frame. H - 1 - y = 1 and H - y = 2.
            expected[..., 1] = 2 if key == "keypoints_edge" else 1
            self.assert_close(seq(image, points)[1], expected, atol=0, rtol=0)

    def test_convention_edge_keypoints_keep_half_pixel_6710(self, device, dtype):
        # W - x is exact here. In the image dtype the intermediate x - 0.5 may round to x or x - 1.
        width, x, flipped = (256, 130, 126) if dtype == torch.bfloat16 else (2048, 1025, 1023)
        image = torch.zeros(1, 1, 4, width, device=device, dtype=dtype)
        for label_dtype in (dtype, torch.float32):
            points = torch.tensor([[[x, 2], [flipped, 2]]], device=device, dtype=label_dtype)
            expected = points.new_tensor([[[flipped, 2], [x, 2]]])
            seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "keypoints_edge"])
            out = seq(image, points)
            assert out[1].dtype == label_dtype
            self.assert_close(out[1], expected, atol=0, rtol=0)
            self.assert_close(seq.inverse(*out)[1], points, atol=0, rtol=0)

    def test_convention_edge_keypoints_partial_flip_and_resize_inverse_6710(self, device, dtype):
        image = torch.zeros(2, 1, 4, 8, device=device, dtype=dtype)
        points = torch.tensor([[[1.0, 2.0]], [[3.0, 1.0]]], device=device)
        seq = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5), K.Resize((6, 12), align_corners=False), data_keys=["input", "keypoints_edge"]
        )
        params = seq.forward_parameters(image.shape)
        params[0].data["batch_prob"] = image.new_tensor([1.0, 0.0])
        out = seq(image, points, params=params)
        # Flip only x=1 to 7, then scale both samples by 3/2. The inverse needs 2/3 in the points' precision.
        self.assert_close(out[1], points.new_tensor([[[10.5, 3.0]], [[4.5, 1.5]]]))
        self.assert_close(seq.inverse(*out)[1], points)

    def test_convention_keypoints_object_keeps_pixel_centres_under_edge_key_6710(self, device, dtype):
        image = torch.zeros(1, 1, 4, 8, device=device, dtype=dtype)
        points = Keypoints(image.new_tensor([[[1, 2]]]))
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "keypoints_edge"])
        out = seq(image, points)
        assert isinstance(out[1], Keypoints)
        self.assert_close(out[1].data, image.new_tensor([[[6, 2]]]))  # W - 1 - x
        self.assert_close(seq.inverse(*out)[1].data, points.data)

    def test_convention_video_edge_keypoints_follow_nested_transforms_6710(self, device, dtype):
        video = torch.zeros(1, 2, 1, 4, 8, device=device, dtype=dtype)
        points = video.new_tensor([[[[1, 2]], [[3, 1]]]])
        seq = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0)),
            K.VideoSequential(K.RandomVerticalFlip(p=1.0)),
            data_keys=["input", "keypoints_edge"],
        )
        out = seq(video, points)
        self.assert_close(out[1], video.new_tensor([[[[7, 2]], [[5, 3]]]]))
        self.assert_close(seq.inverse(*out)[1], points)

    def test_convention_edge_keypoints_land_on_edge_box_corners_6710(self, device, dtype):
        # One annotation file in the edge frame: the box corners and the same points move together.
        image = torch.rand(2, 3, 40, 52, device=device, dtype=dtype)
        box = torch.tensor([[[3.0, 5.0, 17.0, 29.0]], [[20.0, 1.0, 41.0, 13.0]]], device=device, dtype=dtype)
        points = box.reshape(2, 2, 2)  # (x1, y1) and (x2, y2)
        aug = K.RandomAffine(degrees=0.0, translate=(0.1, 0.1), scale=(0.7, 1.4), p=1.0)
        seq = K.AugmentationSequential(aug, data_keys=["input", "bbox_xyxy_edge", "keypoints_edge"])
        out_box, out_points = seq(image, box, points)[1:]
        self.assert_close(out_points.reshape(2, 1, 4), out_box)

    @pytest.mark.parametrize(
        "aug",
        [
            K.RandomAffine(degrees=25.0, translate=(0.1, 0.2), scale=(0.6, 1.5), shear=8.0, p=1.0),
            K.RandomPerspective(0.4, p=1.0),
            K.RandomResizedCrop((30, 50), p=1.0),
            K.RandomRotation(40.0, p=1.0),
        ],
    )
    def test_convention_bare_key_is_an_alias_of_the_index_key_6710(self, aug, device, dtype):
        # The bare keys are aliases of the pixel-centre keys: the same matrices on the same corners. They differ by
        # float rounding only: the bare "bbox_xyxy" builds its far corners as x1 + (x2 - x1 + 1) - 1, as before
        # #6710, so that its own outputs keep their bits, and "bbox_xyxy_index" stores x2 as given.
        image = torch.rand(2, 3, 48, 64, device=device, dtype=dtype)
        boxes = torch.tensor(
            [[[3.3, 4.7, 20.9, 30.1], [40.0, 2.0, 64.0, 48.0]], [[0.0, 0.0, 1.0, 1.0], [11.5, 17.25, 12.75, 30.0]]],
            device=device,
            dtype=dtype,
        )
        corners = torch.stack([boxes[..., [0, 1]], boxes[..., [2, 1]], boxes[..., [2, 3]], boxes[..., [0, 3]]], dim=-2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BoxFrameWarning)
            bare = K.AugmentationSequential(aug, data_keys=["input", "bbox_xyxy", "bbox"])
        torch.manual_seed(0)
        out_bare = bare(image, boxes, corners)
        index = K.AugmentationSequential(aug, data_keys=["input", "bbox_xyxy_index", "bbox_index"])
        out_index = index(image, boxes, corners, params=bare._params)
        self.assert_close(out_index[1], out_bare[1])
        self.assert_close(out_index[2], out_bare[2])

    def test_convention_zero_rows_are_no_box_only_under_frame_named_keys_6710(self, device, dtype):
        image = torch.rand(1, 3, 64, 64, device=device, dtype=dtype)
        boxes = torch.tensor([[[10.0, 12.0, 30.0, 40.0], [0.0, 0.0, 0.0, 0.0]]], device=device, dtype=dtype)
        expected_rows = {
            "bbox_xyxy": [63.0, 0.0, 63.0, 0.0],  # a box at the origin, as before #6710
            "bbox_xyxy_index": [0.0, 0.0, 0.0, 0.0],
            "bbox_xyxy_edge": [0.0, 0.0, 0.0, 0.0],
        }
        for key, row in expected_rows.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", BoxFrameWarning)
                seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", key])
            out = seq(image, boxes)[1]
            self.assert_close(out[0, 1], torch.tensor(row, device=device, dtype=dtype))

    def test_convention_index_key_rejects_inverted_boxes_the_bare_key_accepted_6710(self, device, dtype):
        # The bare key keeps its earlier check, an inclusive extent above zero, so x2 = x1 - 0.5 still passes.
        image = torch.rand(1, 3, 16, 16, device=device, dtype=dtype)
        inverted = torch.tensor([[[10.0, 10.0, 9.5, 9.5]]], device=device, dtype=dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BoxFrameWarning)
            bare = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "bbox_xyxy"])
        bare(image, inverted)
        for key in ("bbox_xyxy_index", "bbox_xyxy_edge"):
            seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", key])
            with pytest.raises(ValueError, match="negative widths"):
                seq(image, inverted)

    @pytest.mark.parametrize("key", ["bbox_xyxy_index", "bbox_xyxy_edge", "keypoints_edge"])
    def test_inverse_round_trip_6710(self, key, device, dtype):
        image = torch.rand(2, 3, 32, 40, device=device, dtype=dtype)
        data = torch.tensor([[[3.0, 5.0, 17.0, 29.0]], [[20.0, 1.0, 39.0, 13.0]]], device=device, dtype=dtype)
        if key.startswith("keypoints"):
            data = data.reshape(2, 2, 2)
        # No rotation: the axis-aligned bounds of a rotated box do not map back to the box.
        aug = K.RandomAffine(degrees=0.0, translate=(0.1, 0.1), scale=(0.8, 1.2), p=1.0)
        seq = K.AugmentationSequential(aug, data_keys=["input", key])
        out = seq(image, data)
        restored = seq.inverse(*out)[1]
        self.assert_close(restored, data, low_tolerance=True)

    @pytest.mark.parametrize(
        "key", ["bbox_xyxy", "bbox", "bbox_index", "bbox_xyxy_index", "bbox_edge", "bbox_xyxy_edge"]
    )
    def test_convention_mosaic_replay_and_bare_key_migration_6710(self, key, device, dtype):
        # A single tile covers the entire 64 x 32 window. Both bounds clip, with no crop offset.
        image = torch.zeros(1, 1, 32, 64, device=device, dtype=dtype)
        box = image.new_tensor([[[-2, -2, 66, 34]]])
        bounds = [0, 0, 64, 32] if key.endswith("_edge") else [-0.5, -0.5, 63.5, 31.5]
        expected = image.new_tensor([[bounds]])
        if "xyxy" not in key:
            box = image.new_tensor([[[[-2, -2], [66, -2], [66, 34], [-2, 34]]]])
            x, y, right, bottom = bounds
            expected = image.new_tensor([[[[x, y], [right, y], [right, bottom], [x, bottom]]]])
        keys = [DataKey.INPUT, DataKey.get(key)]
        mosaic = K.RandomMosaic(mosaic_grid=(1, 1), start_ratio_range=(0.0, 0.0), p=1.0)
        seq = K.AugmentationSequential(mosaic, data_keys=keys)
        piped = seq(image, box)[1]
        direct = mosaic(image, box, params=seq._params[0].data, data_keys=keys)[1]
        self.assert_close(piped, expected)
        if key in ("bbox", "bbox_xyxy"):
            # The documented standalone window was [0, W]. Naming the edge frame preserves it in either API.
            edge = (
                image.new_tensor([[[0, 0, 64, 32]]])
                if key == "bbox_xyxy"
                else image.new_tensor([[[[0, 0], [64, 0], [64, 32], [0, 32]]]])
            )
            self.assert_close(direct, edge)
            migrated = seq(image, box, params=seq._params, data_keys=["input", key + "_edge"])[1]
            self.assert_close(migrated, edge)
        else:
            self.assert_close(direct, expected)

    def test_convention_mosaic_legacy_inclusive_pickle_and_bare_line_6710(self, device, dtype):
        image = torch.zeros(1, 1, 8, 8, device=device, dtype=dtype)
        mosaic = K.RandomMosaic(mosaic_grid=(1, 1), start_ratio_range=(0.0, 0.0), min_bbox_size=0, p=1.0)
        seq = K.AugmentationSequential(mosaic, data_keys=["input", "bbox_xyxy"])
        # An old pickle stores inclusive corners and predates both storage and frame tags.
        corners = image.new_tensor([[[[3, 2], [3, 2], [3, 5], [3, 5]]]])
        state = vars(Boxes(corners)).copy()
        del state["_inclusive"], state["_index_frame"]
        legacy = Boxes.__new__(Boxes)
        legacy.__setstate__(state)
        out = seq(image, legacy)[1]
        self.assert_close(out.to_tensor("xyxy"), image.new_tensor([[[3, 2, 4, 6]]]))
        # The same endpoints as a bare tensor instead describe zero continuous width, even without clipping.
        line = image.new_tensor([[[3, 2, 3, 5]]])
        self.assert_close(seq(image, line, params=seq._params)[1], torch.zeros_like(line))

    def test_convention_skipped_mosaic_xywh_keeps_legacy_import_6710(self, device, dtype):
        image = torch.zeros(1, 1, 8, 8, device=device, dtype=dtype)
        line = image.new_tensor([[[4, 3, 0, 2]]])
        keys = ["input", "bbox_xywh"]
        mosaic = K.RandomMosaic(data_keys=keys, p=0.0)
        # A standalone skip preserves the input. The container treats an empty extent as a missing annotation.
        self.assert_close(mosaic(image, line)[1], line)
        self.assert_close(K.AugmentationSequential(mosaic, data_keys=keys)(image, line)[1], torch.zeros_like(line))

    @pytest.mark.parametrize("key", ["bbox_xyxy_edge", "bbox_xyxy_index"])
    def test_convention_standalone_mosaic_import_6710(self, key, device, dtype):
        image = torch.zeros(1, 1, 4, 4, device=device, dtype=dtype)
        mosaic = K.RandomMosaic(data_keys=["input", key], p=0.0)
        line = image.new_tensor([[[2, 1, 2, 3]]])
        self.assert_close(mosaic(image, line)[1], torch.zeros_like(line))
        with pytest.raises(ValueError, match="negative widths"):
            mosaic(image, image.new_tensor([[[2, 1, 1, 3]]]))

    @pytest.mark.parametrize("key", ["bbox_xyxy", "bbox_xyxy_index", "bbox_xyxy_edge"])
    def test_convention_masks_use_pixel_centres_in_the_key_frame_6710(self, key, device, dtype):
        # A custom child reading the internal Boxes should see the same two pixels in either frame.
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", key])
        box = torch.tensor([[[0.25, 0.0, 2.25, 1.0]]], device=device, dtype=dtype)
        boxes = seq._preproc_boxes(box + (0.5 if key.endswith("_edge") else 0.0), DataKey.get(key))
        self.assert_close(boxes.clone()[0].to_mask(1, 3), box.new_tensor([[[0, 1, 1]]]))

    @pytest.mark.parametrize("key", ["bbox_xyxy", "bbox_xyxy_edge", "bbox_xyxy_index"])
    def test_convention_mosaic_clipped_row_stays_empty_during_rotation_6710(self, key, device, dtype):
        image = torch.zeros(1, 1, 8, 8, device=device, dtype=dtype)
        box = image.new_tensor([[[10, 1, 12, 4]]])
        seq = K.AugmentationSequential(
            K.RandomMosaic(mosaic_grid=(1, 1), start_ratio_range=(0.0, 0.0), p=1.0),
            K.RandomRotation((45.0, 45.0), p=1.0),
            data_keys=["input", key],
        )
        self.assert_close(seq(image, box)[1], torch.zeros_like(box))

    @pytest.mark.parametrize("key, hflip_x", [("bbox_xyxy_edge", (34.0, 54.0)), ("bbox_xyxy_index", (33.0, 53.0))])
    def test_convention_video_keys_move_corners_in_their_frame_6710(self, key, hflip_x, device, dtype):
        video = torch.rand(1, 2, 3, 64, 64, device=device, dtype=dtype)
        corners = torch.tensor(_CORNERS, device=device, dtype=dtype)[:, None].repeat(1, 2, 1, 1, 1)
        seq = K.AugmentationSequential(K.VideoSequential(K.RandomHorizontalFlip(p=1.0)), data_keys=["input", key])
        flipped, out = seq(video, corners)
        x0, x1 = hflip_x
        self.assert_close(out, torch.tensor([[[[x0, 12.0, x1, 40.0]]] * 2], device=device, dtype=dtype))
        # Video xyxy keys must accept their own (B, T, N, 4) output as well as four-corner input.
        xyxy = video.new_tensor([[[[10, 12, 30, 40]]] * 2])
        self.assert_close(seq.inverse(flipped, out)[1], xyxy)
        for layout in (corners, xyxy):
            padded = torch.cat([layout, torch.zeros_like(layout)], dim=2)
            self.assert_close(seq(video, padded)[1], torch.cat([out, torch.zeros_like(out)], dim=2))


class TestFrameWarnings:
    @pytest.mark.parametrize("key, replacements", [("bbox_xyxy", "bbox_xyxy_index"), ("bbox", "bbox_index")])
    def test_bare_key_warns_once_and_names_both_replacements(self, key, replacements, fresh_warnings):
        with pytest.warns(BoxFrameWarning, match=replacements) as record:
            K.AugmentationSequential(K.RandomHorizontalFlip(), data_keys=["input", key])
        assert replacements.replace("index", "edge") in str(record[0].message)
        with warnings.catch_warnings():
            warnings.simplefilter("error", BoxFrameWarning)
            K.AugmentationSequential(K.RandomHorizontalFlip(), data_keys=["input", key])

    @pytest.mark.parametrize(
        "keys",
        [
            ["input", "bbox_xyxy_index", "keypoints"],
            ["input", "bbox_xyxy_edge", "keypoints_edge"],
            ["input", "bbox_xywh", "keypoints_edge"],
            ["input", "bbox_edge", "bbox_xyxy_edge", "mask"],
        ],
    )
    def test_frame_named_keys_of_one_frame_do_not_warn(self, keys, fresh_warnings):
        with warnings.catch_warnings():
            warnings.simplefilter("error", BoxFrameWarning)
            K.AugmentationSequential(K.RandomHorizontalFlip(), data_keys=keys)

    @pytest.mark.parametrize(
        "keys",
        [
            ["input", "bbox_xyxy_edge", "keypoints"],
            ["input", "bbox_xywh", "keypoints"],
            ["input", "bbox_xyxy_index", "keypoints_edge"],
            ["input", "bbox_edge", "bbox_index", "keypoints", "keypoints_edge"],
        ],
    )
    def test_mixed_frames_warn(self, keys, fresh_warnings):
        with pytest.warns(BoxFrameWarning, match="different frames"):
            K.AugmentationSequential(K.RandomHorizontalFlip(), data_keys=keys)

    def test_standalone_warns_once_and_mixed_warning_is_independent(self, fresh_warnings):
        mosaic = K.RandomMosaic(p=0.0, data_keys=["input", "bbox_xyxy"])
        image = torch.zeros(1, 1, 4, 4)
        boxes = torch.tensor([[[0.0, 0.0, 4.0, 4.0]]])
        with pytest.warns(BoxFrameWarning, match="bbox_xyxy_edge") as record:
            mosaic(image, boxes)
            mosaic(image, boxes)
        assert len(record) == 1
        assert record[0].filename == __file__
        assert "standalone RandomMosaic" in str(record[0].message)
        with pytest.warns(BoxFrameWarning, match="keypoints_edge") as record:
            K.AugmentationSequential(K.RandomHorizontalFlip(), data_keys=["input", "bbox_xywh", "keypoints"])
        assert "keep" in str(record[0].message).lower()

    def test_dict_keys_resolve_to_frame_named_keys(self, fresh_warnings):
        image = torch.rand(1, 3, 64, 64)
        box = torch.tensor(_BOX)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        with warnings.catch_warnings():
            warnings.simplefilter("error", BoxFrameWarning)
            out = seq({"image": image, "bbox_xyxy_edge": box, "keypoints_edge": box.reshape(1, 2, 2)})
        assert out["bbox_xyxy_edge"].tolist() == [[[34.0, 12.0, 54.0, 40.0]]]
        assert out["keypoints_edge"].tolist() == [[[54.0, 12.0], [34.0, 40.0]]]
        with pytest.warns(BoxFrameWarning, match="bbox_xyxy_index") as record:
            seq({"image": image, "bbox_xyxy": box})
        assert record[0].filename == __file__

    def test_suffixed_frame_keys_take_precedence_over_legacy_prefixes(self, fresh_warnings):
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        box = torch.tensor(_BOX)
        data = {"image": torch.zeros(1, 1, 64, 64), "bbox_xyxy_edge-left": box, "bbox_xyxy_index_left": box}
        out = seq(data)
        assert out["bbox_xyxy_edge-left"].tolist() == [[[34.0, 12.0, 54.0, 40.0]]]
        assert out["bbox_xyxy_index_left"].tolist() == [[[33.0, 12.0, 53.0, 40.0]]]

    def test_forward_override_warns_at_caller(self, fresh_warnings):
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0))
        with pytest.warns(BoxFrameWarning) as record:
            seq(torch.rand(1, 3, 64, 64), torch.tensor(_BOX), data_keys=["input", "bbox_xyxy"])
        assert record[0].filename == __file__

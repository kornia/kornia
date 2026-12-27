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

from kornia.augmentation import AugmentationSequential, RandomGridDistortion
from kornia.constants import DataKey
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints

from testing.base import BaseTester, skip_unsupported_autocast, supports_bilinear_2d_grid_sample


class TestRandomGridDistortion(BaseTester):
    @pytest.mark.device_agnostic
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_steps": 0},
            {"num_steps": -2},
            {"num_steps": True},
            {"distort_limit": (-1.5, 0.2)},
            {"padding_mode": "fill"},
        ],
    )
    def test_invalid_init_params(self, kwargs):
        with pytest.raises(ValueError):
            RandomGridDistortion(**kwargs)

    @pytest.mark.device_agnostic
    def test_scalar_distort_limit_floors_lower_bound(self):
        aug = RandomGridDistortion(distort_limit=2.0)
        assert aug.flags["distort_limit"] == (-1.0, 2.0)

    @pytest.mark.parametrize("keepdim", [False, True])
    def test_smoke_and_keepdim(self, device, dtype, keepdim):
        img = torch.rand(3, 8, 10, device=device, dtype=dtype)
        aug = RandomGridDistortion(num_steps=3, p=1.0, keepdim=keepdim)
        out = aug(img)
        expected_shape = (3, 8, 10) if keepdim else (1, 3, 8, 10)
        assert out.shape == expected_shape

    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("normalized", [False, True])
    def test_zero_distort_is_identity(self, device, dtype, align_corners, normalized):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("2D bilinear grid sampling is unavailable for this device/dtype")
        img = torch.arange(35, device=device, dtype=dtype).reshape(1, 1, 5, 7) / 35
        aug = RandomGridDistortion(
            num_steps=4, distort_limit=(0.0, 0.0), normalized=normalized, align_corners=align_corners, p=1.0
        )
        self.assert_close(aug(img), img)

    def test_normalized_pins_borders_while_unnormalized_shifts_extent(self, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("2D bilinear grid sampling is unavailable for this device/dtype")
        img = torch.arange(5, device=device, dtype=dtype).repeat(5, 1).reshape(1, 1, 5, 5)
        params = {
            "steps_x": torch.tensor([[0.5, 1.5]], device=device, dtype=dtype),
            "steps_y": torch.tensor([[1.0, 1.0]], device=device, dtype=dtype),
            "batch_prob": torch.tensor([True], device=device),
        }
        # For normalized=True, cumulative nodes in [0, 4] are [0.0, 1.0, 4.0]:
        # column x=2 sits halfway in cell 1 -> source x = 1.0 + 0.0*(...) = 1.0,
        # borders x=0 and x=4 stay pinned at 0.0 and 4.0.
        aug_norm = RandomGridDistortion(num_steps=2, normalized=True, align_corners=True, p=1.0)
        out_norm = aug_norm(img, params=params)
        self.assert_close(out_norm[..., 0], img[..., 0])
        self.assert_close(out_norm[..., -1], img[..., -1])
        self.assert_close(out_norm[..., 2], img[..., 1])

        # For normalized=False, cumulative nodes scale by (W - 1)/num_steps = 2.0:
        # nodes = [0.0, 1.0, 4.0] matches sum(steps)=2.0, so vary sum(steps) != 2.0:
        params_unnorm = {
            "steps_x": torch.tensor([[0.5, 0.5]], device=device, dtype=dtype),
            "steps_y": torch.tensor([[1.0, 1.0]], device=device, dtype=dtype),
            "batch_prob": torch.tensor([True], device=device),
        }
        aug_unnorm = RandomGridDistortion(
            num_steps=2, normalized=False, padding_mode="zeros", align_corners=True, p=1.0
        )
        out_unnorm = aug_unnorm(img, params=params_unnorm)
        # Source coordinates shrink to [0, 2], so right border col 4 reads x=2.0 instead of 4.0.
        self.assert_close(out_unnorm[..., -1], img[..., 2])

    def test_normalized_small_and_zero_step_totals_preserve_borders(self, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("2D bilinear grid sampling is unavailable for this device/dtype")
        img = torch.arange(5, device=device, dtype=dtype).repeat(5, 1).reshape(1, 1, 5, 5)

        # Tiny positive step totals (< 1e-6) must normalize by actual sum so borders stay pinned.
        aug_tiny = RandomGridDistortion(num_steps=2, normalized=True, align_corners=True, p=1.0)
        out_tiny = aug_tiny(
            img,
            params={
                "steps_x": torch.tensor([[1e-8, 3e-8]], device=device, dtype=torch.float32),
                "steps_y": torch.tensor([[1e-8, 1e-8]], device=device, dtype=torch.float32),
                "batch_prob": torch.tensor([True], device=device),
            },
        )
        self.assert_close(out_tiny[..., 0], img[..., 0])
        self.assert_close(out_tiny[..., -1], img[..., -1])
        self.assert_close(out_tiny[..., 2], img[..., 1])

        # Zero total steps (distort_limit=(-1, -1)) fall back to an identity mapping preserving borders.
        aug_zero = RandomGridDistortion(
            num_steps=2, distort_limit=(-1.0, -1.0), normalized=True, align_corners=True, p=1.0
        )
        self.assert_close(aug_zero(img), img)

    def test_per_call_flag_overrides_and_mismatched_replay(self, device, dtype):
        img = torch.rand(1, 2, 8, 8, device=device, dtype=dtype)
        aug = RandomGridDistortion(num_steps=5, distort_limit=(-0.3, 0.3), p=1.0)

        out = aug(img, num_steps=2, distort_limit=(0.0, 0.0))
        assert aug._params["steps_x"].shape == (1, 2)
        assert aug._params["steps_y"].shape == (1, 2)
        if supports_bilinear_2d_grid_sample(device, dtype):
            self.assert_close(out, img)

        with pytest.raises(ValueError, match="Expected parameter step length"):
            aug(img, params=aug._params, num_steps=3)

    def test_replay_and_same_on_batch(self, device, dtype):
        torch.manual_seed(0)
        img_same = torch.rand(1, 2, 8, 8, device=device, dtype=dtype).repeat(2, 1, 1, 1)

        aug_same = RandomGridDistortion(num_steps=4, same_on_batch=True, p=1.0)
        out_same = aug_same(img_same)
        self.assert_close(out_same[0], out_same[1])

        img = torch.rand(2, 2, 8, 8, device=device, dtype=dtype)
        aug = RandomGridDistortion(num_steps=4, same_on_batch=False, p=1.0)
        out1 = aug(img)
        out2 = aug(img, params=aug._params)
        self.assert_close(out1, out2)

    def test_default_maps_are_monotone_pinned_and_differ_per_sample(self, device):
        # Warping the coordinate ramps returns the sampling maps: 41 px and 5 steps make cells of 8 px.
        torch.manual_seed(0)
        ramp = torch.arange(41.0, device=device)
        image = torch.stack([ramp.expand(41, 41), ramp[:, None].expand(41, 41)]).expand(32, 2, 41, 41)
        out = RandomGridDistortion(p=1.0)(image)
        map_x, map_y = out[:, 0, 0], out[:, 1, :, 0]
        for coords in (map_x, map_y):
            self.assert_close(coords[:, [0, -1]], ramp[[0, -1]].expand(32, 2))
            assert (coords.diff(dim=-1) > 0).all()
            cells = coords[:, ::8].diff(dim=-1)
            ratio = cells.amax(-1) / cells.amin(-1)
            assert 1.5 < ratio.max() <= 1.3 / 0.7 + 1e-3
            assert not torch.equal(coords[0], coords[1])
        assert not torch.equal(map_x, map_y)

    def test_mask_uses_nearest_and_same_grid_maps(self, device, dtype):
        torch.manual_seed(0)
        img = torch.rand(2, 3, 12, 12, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(torch.arange(12, device=device), torch.arange(12, device=device), indexing="ij")
        mask = ((yy + xx) % 2).to(dtype).expand(2, 1, 12, 12).clone()

        aug = RandomGridDistortion(num_steps=3, distort_limit=(-0.4, 0.4), p=1.0)
        seq = AugmentationSequential(aug, data_keys=["input", "mask"])
        out_img, out_mask = seq(img, mask)

        assert (out_img - img).abs().max().item() > 0.05
        assert (out_mask != mask).sum().item() > 0
        # Discrete label values must remain exact without bilinear blending.
        assert torch.isin(out_mask.unique(), torch.tensor([0.0, 1.0], device=device, dtype=dtype)).all()

        # Direct transform_masks also defaults to nearest interpolation.
        direct_mask = aug.transform_masks(mask, params=aug._params, flags=aug.flags)
        self.assert_close(direct_mask, out_mask)

        # Default align_corners=None mask override from AugmentationSequential must preserve image alignment.
        ramp = torch.arange(5, device=device, dtype=dtype).reshape(1, 1, 1, 5).expand(1, 1, 3, 5).clone()
        aug_unnorm = RandomGridDistortion(
            num_steps=1,
            distort_limit=(1.0, 1.0),
            normalized=False,
            resample="nearest",
            padding_mode="reflection",
            align_corners=True,
            p=1.0,
        )
        seq_unnorm = AugmentationSequential(aug_unnorm, data_keys=["input", "mask"])
        warped_img, warped_mask = seq_unnorm(ramp, ramp)
        self.assert_close(warped_mask, warped_img)

        # Explicit Boolean mask override must still take effect.
        warped_override = aug_unnorm.transform_masks(
            ramp, params=aug_unnorm._params, flags=aug_unnorm.flags, align_corners=False
        )
        assert not torch.equal(warped_override, warped_img)

        seq_override = AugmentationSequential(
            aug_unnorm,
            data_keys=["input", "mask"],
            extra_args={DataKey.MASK: {"align_corners": False}},
        )
        warped_img2, warped_mask2 = seq_override(ramp, ramp)
        self.assert_close(warped_img2, warped_img)
        self.assert_close(warped_mask2, warped_override)

    def test_mask_skipped_by_probability_and_class_passthrough(self, device, dtype):
        img = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        mask = torch.ones_like(img)
        labels = torch.tensor([0, 1], device=device)

        aug = RandomGridDistortion(p=0.0)
        seq = AugmentationSequential(aug, data_keys=["input", "mask", "class"])
        out_img, out_mask, out_labels = seq(img, mask, labels)
        self.assert_close(out_img, img)
        self.assert_close(out_mask, mask)
        assert torch.equal(out_labels, labels)

    def test_boxes_and_keypoints_raise_not_implemented_4420(self, device, dtype):
        img = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 1.0, 5.0, 5.0]]], device=device, dtype=dtype))
        keypoints = Keypoints(torch.tensor([[[2.0, 3.0]]], device=device, dtype=dtype))

        aug = RandomGridDistortion(p=0.0)
        with pytest.raises(NotImplementedError, match=r"RandomGridDistortion does not support box inputs.*4420"):
            aug.apply_transform_box(boxes, {}, aug.flags)
        with pytest.raises(NotImplementedError, match=r"RandomGridDistortion does not support keypoint inputs.*4420"):
            aug.apply_transform_keypoint(keypoints, {}, aug.flags)

        seq_box = AugmentationSequential(aug, data_keys=["input", "bbox"])
        with pytest.raises(NotImplementedError, match=r"RandomGridDistortion does not support bbox inputs.*4420"):
            seq_box(img, boxes)

        seq_kpts = AugmentationSequential(aug, data_keys=["input", "keypoints"])
        with pytest.raises(NotImplementedError, match=r"RandomGridDistortion does not support keypoints inputs.*4420"):
            seq_kpts(img, keypoints)

    def test_empty_batch_and_trivial_spatial_sizes(self, device, dtype):
        aug = RandomGridDistortion(num_steps=3, p=1.0)
        empty = torch.empty(0, 3, 8, 8, device=device, dtype=dtype)
        assert aug(empty).shape == (0, 3, 8, 8)

        one_by_one = torch.ones(2, 1, 1, 1, device=device, dtype=dtype)
        self.assert_close(aug(one_by_one), one_by_one)

        zero_h = torch.empty(1, 2, 0, 4, device=device, dtype=dtype)
        assert aug(zero_h).shape == (1, 2, 0, 4)

    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_autocast_half_precision_matches_float32(self, autocast_dtype, device):
        skip_unsupported_autocast(device, autocast_dtype)
        img = torch.rand(1, 2, 16, 16, generator=torch.Generator().manual_seed(0)).to(device)

        def run():
            torch.manual_seed(3)
            return RandomGridDistortion(num_steps=4, p=1.0)(img)

        expected = run()
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = run()
        self.assert_close(actual, expected, rtol=0, atol=0)

    def test_gradcheck(self, device):
        img = torch.rand(1, 2, 6, 6, device=device, dtype=torch.float64, requires_grad=True)
        steps_x = torch.tensor([[0.83, 1.12, 0.91]], device=device, dtype=torch.float64, requires_grad=True)
        steps_y = torch.tensor([[0.87, 1.09, 0.93]], device=device, dtype=torch.float64, requires_grad=True)
        aug = RandomGridDistortion(num_steps=3, normalized=False, padding_mode="reflection", align_corners=True, p=1.0)
        batch_prob = torch.tensor([True], device=device)

        def fn(x, sx, sy):
            return aug(x, params={"steps_x": sx, "steps_y": sy, "batch_prob": batch_prob})

        self.gradcheck(fn, (img, steps_x, steps_y))

        aug_norm = RandomGridDistortion(num_steps=3, normalized=True, p=1.0)
        self.gradcheck(
            lambda x: aug_norm(
                x, params={"steps_x": steps_x.detach(), "steps_y": steps_y.detach(), "batch_prob": batch_prob}
            ),
            (img,),
        )

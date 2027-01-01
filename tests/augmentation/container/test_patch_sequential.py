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

import pickle
from copy import deepcopy

import pytest
import torch
from torch import nn

import kornia.augmentation as K
from kornia.augmentation.container.params import ParamItem
from kornia.color import RgbToBgr
from kornia.core.exceptions import InputRankError
from kornia.geometry.keypoints import Keypoints

from testing.augmentation.utils import reproducibility_test
from testing.base import BaseTester, autocast_for


@pytest.fixture(autouse=True)
def _restore_global_rng():
    # The restored legacy test now draws parameters; keep it from shifting unrelated tests' RNG state.
    with torch.random.fork_rng(devices=[]):
        yield


# Every pair of values of any two arguments of ``test_forward`` appears in at least one case: 27 of the 324 valid
# combinations (``patchwise_apply=True`` takes only a boolean ``random_apply``). The other combinations reach no
# further line or branch of ``kornia.augmentation`` and catch no further mutant of the containers. Generated greedily:
# repeatedly add the valid combination that covers the most uncovered pairs, preferring the earliest values on a tie.
_EVEN, _ODD = (2, 3, 24, 24), (2, 3, 23, 25)
_FORWARD_CASES = [
    (_EVEN, "same", True, True, True, True),
    (_ODD, "valid", True, False, False, True),
    (_EVEN, "valid", True, None, None, False),
    (_ODD, "same", False, True, None, 1),
    (_EVEN, "same", False, False, False, (2, 2)),
    (_ODD, "valid", False, None, True, (2, 2)),
    (_EVEN, "valid", False, True, False, (1, 2)),
    (_EVEN, "same", False, None, False, (2,)),
    (_ODD, "same", True, False, True, False),
    (_ODD, "same", False, False, None, (1, 2)),
    (_EVEN, "valid", False, False, True, 1),
    (_EVEN, "same", False, True, True, 10),
    (_ODD, "valid", False, True, True, (2,)),
    (_EVEN, "same", False, True, True, True),
    (_EVEN, "same", False, True, True, False),
    (_ODD, "valid", False, False, False, 10),
    (_ODD, "valid", False, False, False, True),
    (_ODD, "valid", False, False, False, False),
    (_EVEN, "same", True, True, False, False),
    (_EVEN, "same", True, None, None, True),
    (_EVEN, "same", False, None, False, 1),
    (_EVEN, "same", False, True, None, (2, 2)),
    (_EVEN, "same", False, None, True, (1, 2)),
    (_EVEN, "same", False, False, None, (2,)),
    (_EVEN, "same", False, None, None, 10),
    (_EVEN, "same", False, None, None, True),
    (_EVEN, "same", False, None, None, False),
]


class TestPatchSequential:
    @pytest.mark.parametrize(
        "error_param",
        [
            {"random_apply": False, "patchwise_apply": True, "grid_size": (2, 3)},
            {"random_apply": 2, "patchwise_apply": True},
            {"random_apply": (2, 3), "patchwise_apply": True},
        ],
    )
    def test_exception(self, error_param):
        with pytest.raises(ValueError, match=r"number of processing modules|Only boolean value allowed"):
            K.PatchSequential(
                K.ImageSequential(
                    K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=0.5),
                    K.RandomPerspective(0.2, p=0.5),
                    K.RandomSolarize(0.1, 0.1, p=0.5),
                ),
                K.ColorJiggle(0.1, 0.1, 0.1, 0.1),
                K.ImageSequential(
                    K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=0.5),
                    K.RandomPerspective(0.2, p=0.5),
                    K.RandomSolarize(0.1, 0.1, p=0.5),
                ),
                K.ColorJiggle(0.1, 0.1, 0.1, 0.1),
                **error_param,
            )

    @pytest.mark.parametrize(
        ("shape", "padding", "patchwise_apply", "same_on_batch", "keepdim", "random_apply"), _FORWARD_CASES
    )
    def test_forward(self, shape, padding, patchwise_apply, same_on_batch, keepdim, random_apply, device, dtype):
        torch.manual_seed(11)
        # Exercise nested colour/geometric/mix operations without the unrelated HSV float16
        # zero-pixel path: perspective padding can introduce black pixels before another colour draw.
        seq = K.PatchSequential(
            RgbToBgr(),
            K.ColorJiggle(0.1, 0.1),
            K.ImageSequential(
                K.ColorJiggle(0.1, 0.1, p=0.5),
                K.RandomPerspective(0.2, p=0.5),
                K.RandomSolarize(0.1, 0.1, p=0.5),
            ),
            K.RandomMixUpV2(p=1.0),
            grid_size=(2, 2),
            padding=padding,
            patchwise_apply=patchwise_apply,
            same_on_batch=same_on_batch,
            keepdim=keepdim,
            random_apply=random_apply,
        )

        # Colour transforms expect RGB values in [0, 1], not a normally distributed image.
        input = torch.rand(*shape, device=device, dtype=dtype)
        out = seq(input)
        expected_shape = shape if padding == "same" else (*shape[:2], shape[2] // 2 * 2, shape[3] // 2 * 2)
        assert out.shape == expected_shape

        reproducibility_test(input, seq)

    def test_intensity_only(self):
        seq = K.PatchSequential(
            K.ImageSequential(
                K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=0.5),
                K.RandomPerspective(0.2, p=0.5),
                K.RandomSolarize(0.1, 0.1, p=0.5),
            ),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1),
            K.ImageSequential(
                K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=0.5),
                K.RandomPerspective(0.2, p=0.5),
                K.RandomSolarize(0.1, 0.1, p=0.5),
            ),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1),
            grid_size=(2, 2),
        )
        assert not seq.is_intensity_only()

        seq = K.PatchSequential(
            K.ImageSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=0.5)),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=0.5),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1),
            grid_size=(2, 2),
        )
        assert seq.is_intensity_only()

    def test_autocast(self, device, dtype):

        tfs = (K.RandomAffine(0.5, (0.1, 0.5), (0.5, 1.5), 1.2, p=1.0), K.RandomGaussianBlur((3, 3), (0.1, 3), p=1))
        aug = K.PatchSequential(*tfs, grid_size=(2, 2), random_apply=True)
        imgs = torch.rand(2, 3, 7, 4, dtype=dtype, device=device)

        with autocast_for(device, dtype):
            output = aug(imgs)

        assert output.dtype == dtype, "Output image dtype should match the input dtype"


class _ScaleShift(nn.Module):
    def __init__(self, scale=1, shift=0):
        super().__init__()
        self.scale = scale
        self.shift = shift

    def forward(self, input):
        return input * self.scale + self.shift


class TestPatchSequentialRegression(BaseTester):
    """Numerical regressions for the patch layout and padding defects in #4421."""

    @pytest.fixture(autouse=True)
    def _seed_rng(self, _restore_global_rng):
        torch.manual_seed(42)

    @pytest.mark.parametrize("channels", [1, 3, 7])
    @pytest.mark.parametrize("grid", [(1, 1), (2, 2), (2, 3)])
    def test_augments_every_patch_row_4421(self, channels, grid, device, dtype):
        # Manual spatial slices are the oracle, independent of the extraction/restoration helpers.
        x = (torch.arange(2 * channels * 8 * 12, device=device) % 251).to(dtype).reshape(2, channels, 8, 12)
        seq = K.PatchSequential(K.RandomHorizontalFlip(p=1), grid_size=grid, patchwise_apply=False)
        expected = x.clone()
        h, w = 8 // grid[0], 12 // grid[1]
        for row in range(grid[0]):
            for col in range(grid[1]):
                rows, cols = slice(row * h, (row + 1) * h), slice(col * w, (col + 1) * w)
                expected[..., rows, cols] = x[..., rows, cols].flip(-1)
        self.assert_close(seq(x), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("empty", [False, True])
    @pytest.mark.parametrize("grid,image_size,tracked_size", [((2, 2), (9, 9), (8, 8)), ((2, 3), (9, 10), (8, 9))])
    def test_nested_valid_padding_updates_tracked_shape_5596(self, empty, grid, image_size, tracked_size):
        patch_seq = K.PatchSequential(
            *([] if empty else [K.RandomHorizontalFlip(p=1.0)]),
            grid_size=grid,
            padding="valid",
            patchwise_apply=False,
        )
        seq = K.ImageSequential(K.ImageSequential(patch_seq), K.RandomCrop((4, 4), p=1.0))
        params = seq.forward_parameters(torch.Size((64, 1, *image_size)))
        crop_input_size = params[1].data["input_size"]
        assert torch.equal(crop_input_size, crop_input_size.new_tensor(tracked_size).expand_as(crop_input_size))

    def test_nested_valid_padding_in_a_video_clip_5596(self, device, dtype):
        x = torch.zeros(2, 3, 1, 9, 9, device=device, dtype=dtype)
        inner = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), grid_size=(2, 2), padding="valid", patchwise_apply=False
        )
        seq = K.AugmentationSequential(K.VideoSequential(inner, same_on_frame=False))
        assert seq(x).shape == (2, 3, 1, 8, 8)

    def test_patch_child_resize_does_not_change_tracked_image_shape_5596(self):
        patch_seq = K.PatchSequential(K.RandomResizedCrop((4, 4), p=1.0), grid_size=(2, 2), patchwise_apply=False)
        seq = K.VideoSequential(
            patch_seq,
            K.RandomCrop((2, 2), p=1.0),
            same_on_frame=False,
        )
        params = seq.forward_parameters(torch.Size((2, 3, 1, 8, 8)))
        assert params[1].data["input_size"][0].tolist() == [8, 8]

    @pytest.mark.parametrize("same_on_batch", [True, False, None])
    def test_location_wise_modules_cover_every_sample(self, same_on_batch, device, dtype):
        seq = K.PatchSequential(
            *[_ScaleShift(shift=i) for i in range(1, 7)], grid_size=(2, 3), same_on_batch=same_on_batch
        )
        x = torch.zeros(2, 3, 4, 6, device=device, dtype=dtype)
        x[1] = 10
        expected = x.clone()
        for row in range(2):
            for col in range(3):
                expected[..., row * 2 : row * 2 + 2, col * 2 : col * 2 + 2] += row * 3 + col + 1
        self.assert_close(seq(x), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("same_on_batch", [True, False, None])
    def test_applies_complete_sequence_in_order(self, same_on_batch, device, dtype):
        seq = K.PatchSequential(
            _ScaleShift(shift=1),
            _ScaleShift(scale=2),
            grid_size=(2, 3),
            patchwise_apply=False,
            same_on_batch=same_on_batch,
        )
        x = torch.ones(2, 3, 4, 6, device=device, dtype=dtype)
        self.assert_close(seq(x), (x + 1) * 2, rtol=0, atol=0)

    @pytest.mark.parametrize("same_on_batch", [True, False, None])
    @pytest.mark.parametrize("child_same_on_batch", [True, False])
    def test_location_wise_parameter_batch(self, same_on_batch, child_same_on_batch):
        # Each location draws a batch of parameters, allowing both sharing and per-sample draws.
        seq = K.PatchSequential(
            *[K.RandomBrightness((0.8, 1.2), p=1, same_on_batch=child_same_on_batch) for _ in range(6)],
            grid_size=(2, 3),
            same_on_batch=same_on_batch,
        )
        params = seq.forward_parameters(torch.Size((2, 6, 3, 2, 2)))
        assert len(params) == 6
        for location, item in enumerate(params):
            assert item.indices == [location, location + 6]
            assert item.param.data["brightness_factor"].shape == (2,)
            expected_same = child_same_on_batch if same_on_batch is None else same_on_batch
            assert seq.get_submodule(item.param.name).same_on_batch is expected_same
            if expected_same:
                self.assert_close(item.param.data["brightness_factor"][0], item.param.data["brightness_factor"][1])

    @pytest.mark.parametrize("same_on_batch", [True, False, None])
    def test_random_patch_schedule_and_replay(self, same_on_batch, device, dtype, monkeypatch):
        seq = K.PatchSequential(
            _ScaleShift(shift=1),
            _ScaleShift(scale=2),
            grid_size=(2, 3),
            random_apply=True,
            same_on_batch=same_on_batch,
        )
        # Supply alternating sequences so sharing is tested without relying on random inequality.
        calls = []
        modules = list(seq.named_children())

        def select(with_mix=True):
            order = modules if len(calls) % 4 < 2 else modules[::-1]
            calls.append(order)
            return iter(order), False

        monkeypatch.setattr(seq, "get_random_forward_sequence", select)
        x = torch.ones(2, 3, 4, 6, device=device, dtype=dtype)
        out = seq(x)
        assert len(calls) == (6 if same_on_batch else 12)
        expected = x.clone()
        for batch in range(2):
            for location in range(6):
                call = location if same_on_batch else batch * 6 + location
                row, col = divmod(location, 3)
                expected[batch, :, row * 2 : row * 2 + 2, col * 2 : col * 2 + 2] = 4 if call % 4 < 2 else 3
        self.assert_close(out, expected, rtol=0, atol=0)
        params = seq._params
        monkeypatch.setattr(seq, "forward_parameters", lambda _: pytest.fail("Replay must not draw parameters"))
        self.assert_close(seq(x, params=params), out, rtol=0, atol=0)
        assert len(calls) == (6 if same_on_batch else 12)

    def test_random_apply_allows_mix_until_one_is_added(self, monkeypatch):
        seq = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), K.RandomMixUpV2(p=1.0), grid_size=(2, 2), random_apply=True
        )
        flip, mix = seq.named_children()
        seen = []

        def select(with_mix=True):
            seen.append(with_mix)
            # Delay the mix until the second selection to exercise both transitions.
            mix_added = with_mix and len(seen) == 2
            return iter([mix if mix_added else flip]), mix_added

        monkeypatch.setattr(seq, "get_random_forward_sequence", select)
        list(seq.generate_parameters(torch.Size([4, 1, 3, 2, 2])))
        # A mix member is allowed from the start, and not after one has been added.
        assert seen == [True, True, False, False]

    # same_on_batch picks how forward_parameters groups the draws only with patchwise_apply (True draws one sequence per
    # patch location, False and None one per patch); without it there is one sequence, whatever same_on_batch says.
    @pytest.mark.parametrize(
        "patchwise_apply,random_apply,same_on_batch",
        [
            (True, True, True),
            (True, True, False),
            (False, True, True),
            (False, True, None),
            (False, 1, None),
            (False, (1, 3), None),
        ],
    )
    def test_random_apply_mix_is_applied_at_most_once(
        self, patchwise_apply, random_apply, same_on_batch, device, dtype
    ):
        seq = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0),
            K.RandomBrightness((0.8, 1.2), p=1.0),
            K.RandomVerticalFlip(p=1.0),
            K.RandomMixUpV2(p=1.0),
            K.RandomMixUpV2(p=1.0),
            grid_size=(2, 2),
            random_apply=random_apply,
            patchwise_apply=patchwise_apply,
            same_on_batch=same_on_batch,
        )
        x = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        mix_counts = []
        for seed in range(50):
            torch.manual_seed(seed)
            out = seq(x)
            assert out.shape == x.shape
            self.assert_close(seq(x, params=seq._params), out, rtol=0, atol=0)
            mix_counts.append(
                sum(isinstance(seq.get_submodule(item.param.name), K.MixAugmentationBaseV2) for item in seq._params)
            )
        assert max(mix_counts) == 1, f"expected a mix member in some calls and at most one per call, got {mix_counts}"

    @pytest.mark.parametrize("patchwise_apply", [True, False])
    def test_random_apply_mix_replacement_never_selects_zero_weight_child(self, patchwise_apply, device, dtype):
        # The mix member replaces a drawn member, so it must come from the mix members and never from a
        # non-mix child whose weight is 0.
        seq = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0),
            K.RandomBrightness((0.8, 1.2), p=1.0),
            K.RandomMixUpV2(p=1.0),
            grid_size=(2, 2),
            random_apply=True if patchwise_apply else 1,
            random_apply_weights=[1.0, 0.0, 1.0],
            patchwise_apply=patchwise_apply,
        )
        x = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        mixes = 0
        for seed in range(100):
            torch.manual_seed(seed)
            seq(x)
            selected = [seq.get_submodule(item.param.name) for item in seq._params]
            assert not any(isinstance(module, K.RandomBrightness) for module in selected)
            mixes += any(isinstance(module, K.MixAugmentationBaseV2) for module in selected)
        assert mixes > 0, "the mix member was never selected, so the replacement path was not exercised"

    @pytest.mark.parametrize("patchwise_apply", [True, False])
    @pytest.mark.parametrize("same_on_batch", [True, False, None])
    @pytest.mark.parametrize("padding", ["same", "valid"])
    def test_random_parameter_replay(self, patchwise_apply, same_on_batch, padding, device, dtype, monkeypatch):
        seq = K.PatchSequential(
            K.RandomBrightness((0.8, 1.2), p=1),
            K.RandomHorizontalFlip(p=0.5),
            grid_size=(2, 3),
            patchwise_apply=patchwise_apply,
            random_apply=True,
            same_on_batch=same_on_batch,
            padding=padding,
        )
        # A constant image would hide whether the replay applies the saved flips.
        x = torch.rand(2, 3, 5, 7, generator=torch.Generator().manual_seed(0)).to(device, dtype)
        out = seq(x)
        params = seq._params
        monkeypatch.setattr(seq, "forward_parameters", lambda _: pytest.fail("Replay must not draw parameters"))
        self.assert_close(seq(x, params=params), out, rtol=0, atol=0)
        assert out.shape == ((2, 3, 5, 7) if padding == "same" else (2, 3, 4, 6))

    @pytest.mark.parametrize(
        "height,width,grid,crop",
        [
            (8, 8, (2, 2), (0, 8, 0, 8)),
            (8, 8, (3, 3), (1, 7, 1, 7)),
            (7, 10, (3, 4), (0, 6, 1, 9)),
            (6, 8, (4, 4), (1, 5, 0, 8)),
        ],
    )
    @pytest.mark.parametrize("padding", ["same", "valid"])
    def test_padding_preserves_batch_and_pixels_4421(self, height, width, grid, crop, padding, device, dtype):
        x = (torch.arange(2 * height * width, device=device) % 251).to(dtype).reshape(2, 1, height, width)
        seq = K.PatchSequential(nn.Identity(), grid_size=grid, padding=padding, patchwise_apply=False)
        top, bottom, left, right = crop
        expected = x if padding == "same" else x[..., top:bottom, left:right]
        self.assert_close(seq(x), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("padding", ["same", "valid"])
    def test_padding_with_flip(self, padding, device, dtype):
        x = torch.arange(1, 16, device=device, dtype=dtype).reshape(1, 1, 3, 5)
        seq = K.PatchSequential(K.RandomHorizontalFlip(p=1), grid_size=(2, 2), padding=padding, patchwise_apply=False)
        # same: pad on right/bottom to 4x6, flip each 2x3 patch, remove that padding.
        # valid: crop right/bottom to 2x4, then flip each 1x2 patch.
        values = (
            [[3, 2, 1, 0, 5], [8, 7, 6, 0, 10], [13, 12, 11, 0, 15]]
            if padding == "same"
            else [[2, 1, 4, 3], [7, 6, 9, 8]]
        )
        expected = torch.tensor(values, device=device, dtype=dtype)[None, None]
        self.assert_close(seq(x), expected, rtol=0, atol=0)

    def test_same_padding_with_grid_larger_than_image(self, device, dtype):
        x = torch.arange(6, device=device, dtype=dtype).reshape(1, 1, 2, 3)
        seq = K.PatchSequential(nn.Identity(), grid_size=(4, 5), patchwise_apply=False)
        self.assert_close(seq(x), x, rtol=0, atol=0)

    @pytest.mark.parametrize("grid", [(0, 2), (-1, 2), (2,), (2, 3, 4), (2.5, 2), (True, 2)])
    def test_invalid_grid(self, grid):
        with pytest.raises(ValueError, match=r"grid_size.*two positive integers"):
            K.PatchSequential(nn.Identity(), grid_size=grid, patchwise_apply=False)

    def test_valid_padding_rejects_empty_patches(self, device, dtype):
        seq = K.PatchSequential(nn.Identity(), grid_size=(3, 4), padding="valid", patchwise_apply=False)
        with pytest.raises(ValueError, match="non-empty patches"):
            seq(torch.ones(2, 1, 2, 3, device=device, dtype=dtype))

    def test_extract_rejects_incompatible_grid(self, device, dtype):
        seq = K.PatchSequential(nn.Identity(), patchwise_apply=False)
        with pytest.raises(ValueError, match="divisible by grid_size"):
            seq.extract_patches(torch.ones(2, 1, 7, 10, device=device, dtype=dtype), grid_size=(3, 4))

    def test_restore_rejects_wrong_patch_count(self, device, dtype):
        seq = K.PatchSequential(nn.Identity(), patchwise_apply=False)
        with pytest.raises(ValueError, match="patch count"):
            seq.restore_from_patches(torch.ones(2, 9, 1, 2, 2, device=device, dtype=dtype), grid_size=(2, 3))

    @pytest.mark.parametrize("padding,patch_shape", [("same", (24, 3, 3, 3)), ("valid", (24, 3, 2, 2))])
    def test_parameters_use_patch_spatial_size(self, padding, patch_shape, device, dtype):
        seq = K.PatchSequential(K.RandomHorizontalFlip(p=1), grid_size=(3, 4), padding=padding, patchwise_apply=False)
        seq(torch.ones(2, 3, 7, 10, device=device, dtype=dtype))
        assert tuple(seq._params[0].param.data["forward_input_shape"].tolist()) == patch_shape

    @pytest.mark.parametrize("padding,patch_size", [("same", 3), ("valid", 2)])
    @pytest.mark.parametrize("patchwise_apply", [True, False])
    # None leaves the children's own same_on_batch, False here, and groups the draws as False does.
    @pytest.mark.parametrize("same_on_batch", [True, False])
    @pytest.mark.parametrize("random_apply", [True, False])
    def test_image_shape_parameter_replay(
        self, padding, patch_size, patchwise_apply, same_on_batch, random_apply, device, dtype, monkeypatch
    ):
        seq = K.PatchSequential(
            *[K.RandomAffine(degrees=20, translate=(0.1, 0.2), p=1) for _ in range(6)],
            grid_size=(2, 3),
            padding=padding,
            patchwise_apply=patchwise_apply,
            same_on_batch=same_on_batch,
            random_apply=random_apply,
        )
        x = torch.arange(210, device=device, dtype=dtype).reshape(2, 3, 5, 7) / 210
        rng = torch.get_rng_state()
        image_params = seq.forward_parameters(x.shape)
        sampled_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        # Independently specified dimensions: 5x7 pads to 6x9 or crops to 4x6 on a 2x3 grid.
        patch_params = seq.forward_parameters(torch.Size((2, 6, 3, patch_size, patch_size)))
        assert torch.equal(torch.get_rng_state(), sampled_rng)
        assert len(image_params) == len(patch_params)
        for image_item, patch_item in zip(image_params, patch_params):
            assert image_item.indices == patch_item.indices
            assert image_item.param.name == patch_item.param.name
            assert image_item.param.data.keys() == patch_item.param.data.keys()
            for key in image_item.param.data:
                self.assert_close(image_item.param.data[key], patch_item.param.data[key], rtol=0, atol=0)

        monkeypatch.setattr(seq, "forward_parameters", lambda _: pytest.fail("Replay must not draw parameters"))
        out = seq(x, params=image_params)
        self.assert_close(out, seq(x, params=patch_params), rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), sampled_rng)
        assert out.shape == ((2, 3, 5, 7) if padding == "same" else (2, 3, 4, 6))

    @pytest.mark.parametrize("grid", [(1, 1), (4, 5)])
    def test_image_shape_parameters_with_small_image(self, grid, device, dtype):
        seq = K.PatchSequential(K.RandomHorizontalFlip(p=1), grid_size=grid, patchwise_apply=False)
        x = torch.arange(12, device=device, dtype=dtype).reshape(2, 1, 2, 3)
        params = seq.forward_parameters(x.shape)
        expected = x.flip(-1) if grid == (1, 1) else x
        self.assert_close(seq(x, params=params), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("method", ["forward", "compute_padding", "extract_patches"])
    def test_three_dimensional_input_raises_value_error(self, method, device, dtype):
        seq = K.PatchSequential(nn.Identity(), grid_size=(2, 2), patchwise_apply=False)
        kwargs = {"padding": "same"} if method == "compute_padding" else {}
        with pytest.raises(ValueError, match=r"Input size must have a shape of \(B, C, H, W\)"):
            getattr(seq, method)(torch.ones(3, 4, 4, device=device, dtype=dtype), **kwargs)

    @pytest.mark.parametrize("shape", [(2, 3, 4), (2, 6, 3, 2, 2, 1)])
    def test_parameters_reject_invalid_rank(self, shape):
        seq = K.PatchSequential(nn.Identity(), grid_size=(2, 3), patchwise_apply=False)
        with pytest.raises(InputRankError, match=r"must have a shape of either \(B, C, H, W\) or \(B, rows \* columns"):
            seq.forward_parameters(torch.Size(shape))

    def test_parameters_reject_invalid_patch_count(self):
        seq = K.PatchSequential(nn.Identity(), grid_size=(2, 3), patchwise_apply=False)
        with pytest.raises(ValueError, match=r"Expected.*shape"):
            seq.forward_parameters(torch.Size((2, 5, 3, 2, 2)))

    @pytest.mark.parametrize("shape", [(2, 3, 1, 2), (2, 3, 0, 4)])
    def test_image_shape_parameters_reject_empty_valid_patches(self, shape):
        seq = K.PatchSequential(nn.Identity(), grid_size=(2, 3), padding="valid", patchwise_apply=False)
        with pytest.raises(ValueError, match="non-empty"):
            seq.forward_parameters(torch.Size(shape))

    def test_noncontiguous_input_is_not_modified(self, device, dtype):
        x = torch.arange(96, device=device, dtype=dtype).reshape(2, 1, 12, 4).transpose(-1, -2)
        original = x.clone()
        seq = K.PatchSequential(_ScaleShift(shift=1), grid_size=(2, 3), patchwise_apply=False)
        self.assert_close(seq(x), original + 1, rtol=0, atol=0)
        self.assert_close(x, original, rtol=0, atol=0)

    def test_mix_parameter_dtype_preserves_image_dtype(self, device, dtype):
        seq = K.PatchSequential(K.RandomMixUpV2(p=1), grid_size=(1, 1), patchwise_apply=False)
        params = seq.forward_parameters(torch.Size((2, 1, 3, 2, 2)))
        # MixUp's parameter generator can produce float32 lambdas for a half-precision image.
        params[0].param.data["mixup_pairs"] = torch.tensor([1, 0])
        params[0].param.data["mixup_lambdas"] = torch.full((2,), 0.25, dtype=torch.float32)
        x = torch.zeros(2, 3, 2, 2, device=device, dtype=dtype)
        x[1] = 1
        self.assert_close(seq(x, params=params), x * 0.75 + x.flip(0) * 0.25, rtol=0, atol=0)

    @pytest.mark.parametrize("padding", ["same", "valid"])
    def test_gradient_support(self, padding, device, dtype):
        x = torch.ones(2, 1, 3, 5, device=device, dtype=dtype, requires_grad=True)
        seq = K.PatchSequential(_ScaleShift(scale=2), grid_size=(2, 2), padding=padding, patchwise_apply=False)
        grad = torch.autograd.grad(seq(x).sum(), x)[0]
        expected = torch.full_like(x, 2)
        if padding == "valid":
            expected[..., -1, :] = 0
            expected[..., :, -1] = 0
        self.assert_close(grad, expected, rtol=0, atol=0)

    @pytest.mark.slow
    @pytest.mark.parametrize("padding", ["same", "valid"])
    def test_gradcheck(self, padding, device):
        x = torch.arange(1, 16, device=device, dtype=torch.float64).reshape(1, 1, 3, 5) / 16
        seq = K.PatchSequential(
            K.RandomHorizontalFlip(p=1),
            _ScaleShift(scale=2),
            grid_size=(2, 2),
            padding=padding,
            patchwise_apply=False,
        )
        seq(x)
        params = seq._params
        self.gradcheck(lambda value: seq(value, params=params), (x.requires_grad_(),))

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    def test_nested_in_a_container_5584(self, container, device, dtype):
        # The parent reads the nested PatchSequential's PatchParamItem list while tracking the image shape; it used
        # to treat the items as ParamItem and raise AttributeError. A patch sequential does not change the image
        # size, so the sibling after it draws its crop for the full image.
        x = torch.arange(2 * 3 * 8 * 8, device=device).to(dtype).reshape(2, 3, 8, 8) / 384
        inner = K.PatchSequential(K.RandomInvert(p=1.0), grid_size=(2, 2), patchwise_apply=False)
        seq = container(inner, K.RandomCrop((6, 6), p=1.0))
        params = seq.forward_parameters(x.shape)
        assert params[1].data["input_size"][0].tolist() == [8, 8]
        out = seq(x, params=params)
        expected = K.RandomCrop((6, 6), p=1.0)(inner(x, params=params[0].data), params=params[1].data)
        self.assert_close(out, expected, rtol=0, atol=0)

    def test_nested_valid_padding_tracks_the_cropped_size_5584(self, device, dtype):
        # padding="valid" crops a 9 x 9 image to 8 x 8 before the patches are taken, and the sibling must see that.
        x = torch.arange(2 * 1 * 9 * 9, device=device).to(dtype).reshape(2, 1, 9, 9)
        inner = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), grid_size=(2, 2), padding="valid", patchwise_apply=False
        )
        seq = K.ImageSequential(inner, K.RandomCrop((4, 4), p=1.0))
        params = seq.forward_parameters(x.shape)
        assert params[1].data["input_size"][0].tolist() == [8, 8]
        assert params[1].data["src"].max().item() <= 7
        assert seq(x, params=params).shape == (2, 1, 4, 4)

    def test_nested_in_video_sequential_5584(self, device, dtype):
        x = torch.arange(2 * 3 * 3 * 9 * 9, device=device).to(dtype).reshape(2, 3, 3, 9, 9)
        inner = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), grid_size=(2, 2), padding="valid", patchwise_apply=False
        )
        seq = K.VideoSequential(inner, K.RandomCrop((4, 4), p=1.0), same_on_frame=False)
        params = seq.forward_parameters(x.shape)
        assert params[1].data["input_size"][0].tolist() == [8, 8]
        assert seq(x, params=params).shape == (2, 3, 3, 4, 4)

    @pytest.mark.parametrize(
        "children, grid_size, padding, image_size, tracked",
        [
            # a child resizing each 4 x 4 patch to 4 x 4 reports output_size 4 x 4; the image stays 8 x 8
            (lambda: [K.RandomResizedCrop((4, 4), p=1.0)], (2, 2), "same", (8, 8), [8, 8]),
            # a non-square grid crops the rows and the columns by their own remainders: 9 x 10 becomes 8 x 9
            (lambda: [K.RandomHorizontalFlip(p=1.0)], (2, 3), "valid", (9, 10), [8, 9]),
            # an empty patch sequential hands the parent an empty parameter list
            (list, (2, 2), "same", (8, 8), [8, 8]),
        ],
        ids=["patch_size_child", "non_square_valid", "no_children"],
    )
    def test_nested_tracks_the_image_shape_5584(self, children, grid_size, padding, image_size, tracked, device, dtype):
        inner = K.PatchSequential(*children(), grid_size=grid_size, padding=padding, patchwise_apply=False)
        seq = K.ImageSequential(inner, K.RandomCrop((2, 2), p=1.0))
        x = torch.zeros(2, 1, *image_size, device=device, dtype=dtype)
        params = seq.forward_parameters(x.shape)
        assert params[1].data["input_size"][0].tolist() == tracked
        assert seq(x, params=params).shape == (2, 1, 2, 2)


@pytest.mark.usefixtures("restore_torch_rng")
class TestConventionPatchSequential(BaseTester):
    """Convention pins for `PatchSequential` after the #4421 repair (#4460)."""

    def test_convention_random_patch_assignment_allows_fewer_modules_than_patches(self, device, dtype):
        with pytest.raises(ValueError, match="number of processing modules must be equal with grid size"):
            K.PatchSequential(K.RandomHorizontalFlip(p=1.0), grid_size=(2, 2), patchwise_apply=True, random_apply=False)
        seq = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), grid_size=(2, 2), patchwise_apply=True, random_apply=True
        )
        image = torch.arange(16, device=device, dtype=dtype).reshape(1, 1, 4, 4)
        assert seq(image).shape == image.shape

    @staticmethod
    def _patch_states(device, dtype, grid, height, width):
        # Per-patch verdict: was this patch horizontally flipped, left untouched, or neither.
        torch.manual_seed(0)
        seq = K.PatchSequential(K.RandomHorizontalFlip(p=1.0), grid_size=grid, patchwise_apply=False)
        x = torch.rand(2, 3, height, width, device=device, dtype=dtype)
        out = seq(x)
        patch_h, patch_w = height // grid[0], width // grid[1]
        states = []
        for b in range(2):
            for row in range(grid[0]):
                for col in range(grid[1]):
                    rows = slice(row * patch_h, (row + 1) * patch_h)
                    cols = slice(col * patch_w, (col + 1) * patch_w)
                    patch_in, patch_out = x[b, :, rows, cols], out[b, :, rows, cols]
                    if torch.equal(patch_out, patch_in.flip(-1)):
                        states.append("flip")
                    elif torch.equal(patch_out, patch_in):
                        states.append("same")
                    else:
                        states.append("other")
        return states

    def test_convention_patch_sequential_augments_every_patch_row(self, device, dtype):
        # Convention pin: the grid splits the image into B x n_patches patch rows and the chain is applied to
        # all of them, for any channel count. Before #4460 the draw was sized B x C, so on a non-square 8x12
        # image with a (2, 3) grid only the first 6 of the 12 patches were augmented (#4421).
        assert self._patch_states(device, dtype, (2, 3), 8, 12) == ["flip"] * 12
        assert self._patch_states(device, dtype, (2, 2), 8, 8) == ["flip"] * 8

    def test_convention_default_patch_mode_augments_each_sample(self, device, dtype):
        # Convention pin: the default (patchwise_apply=True, random_apply=False) processes every sample.
        # Before #4460 the single module flipped sample zero and left sample one unchanged (#4421).
        seq = K.PatchSequential(K.RandomHorizontalFlip(p=1.0), grid_size=(1, 1))
        image = torch.arange(128, device=device, dtype=dtype).reshape(2, 1, 8, 8)
        self.assert_close(seq(image), image.flip(-1))


class TestEmptyPatchSequential(BaseTester):
    """Empty image batches keep patch geometry and the existing container contracts (#4429)."""

    @staticmethod
    def _sequence(padding, patchwise=False, random_apply=False, same_on_batch=None, children=2):
        modules = [K.RandomHorizontalFlip(p=0.5) if i % 2 else K.RandomVerticalFlip(p=1) for i in range(children)]
        return K.PatchSequential(
            *modules,
            grid_size=(2, 3),
            padding=padding,
            patchwise_apply=patchwise,
            random_apply=random_apply,
            same_on_batch=same_on_batch,
        )

    def _assert_params_equal(self, actual, expected):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            assert actual_item.indices == expected_item.indices
            assert actual_item.param.name == expected_item.param.name
            assert actual_item.param.data.keys() == expected_item.param.data.keys()
            for key in actual_item.param.data:
                self.assert_close(actual_item.param.data[key], expected_item.param.data[key], rtol=0, atol=0)

    @pytest.mark.parametrize("padding,patch_size,output_size", [("same", 5, (9, 13)), ("valid", 4, (8, 12))])
    @pytest.mark.parametrize(
        "patchwise,random_apply,same_on_batch,children",
        [
            (False, False, None, 2),
            (False, True, None, 2),
            (False, 2, None, 2),
            (False, (1, 2), None, 2),
            (True, False, None, 6),
            (True, True, False, 2),
            (True, True, True, 2),
            (False, False, None, 0),
        ],
    )
    def test_empty_patch_pipeline_4429(
        self, padding, patch_size, output_size, patchwise, random_apply, same_on_batch, children, device, dtype
    ):
        sequence = self._sequence(padding, patchwise, random_apply, same_on_batch, children)
        image = torch.empty(0, 3, 9, 13, device=device, dtype=dtype, requires_grad=True)
        pad = sequence.compute_padding(image, padding)
        patches = sequence.extract_patches(image, pad=pad)
        assert patches.shape == (0, 6, 3, patch_size, patch_size)
        assert patches.dtype == dtype
        assert patches.device == device
        rng = torch.get_rng_state()
        params = sequence.forward_parameters(image.shape)
        sampled_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        patch_params = sequence.forward_parameters(patches.shape)
        self._assert_params_equal(params, patch_params)
        assert torch.equal(torch.get_rng_state(), sampled_rng)
        for item in params:
            assert item.indices == []
            assert item.param.data["forward_input_shape"].tolist() == [0, 3, patch_size, patch_size]
        transformed = sequence.forward_by_params(patches, params)
        assert transformed.shape == patches.shape
        restored = sequence.restore_from_patches(transformed, pad=pad)
        assert restored.shape == (0, 3, *output_size)
        output = sequence(image, params=params)
        assert output.shape == restored.shape
        assert output.dtype == dtype
        assert output.device == device
        assert output.numel() == 0
        output.sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape

    @pytest.mark.parametrize("padding,output_size", [("same", (9, 13)), ("valid", (8, 12))])
    @pytest.mark.parametrize("patchwise", [False, True])
    @pytest.mark.parametrize("replay_state", ["same_params", "after_forward", "fresh_instance"])
    def test_empty_saved_patch_params_4429(
        self, padding, output_size, patchwise, replay_state, device, dtype, monkeypatch
    ):
        children = 6 if patchwise else 2
        sequence = self._sequence(padding, patchwise, children=children)
        image = torch.empty(0, 3, 9, 13, device=device, dtype=dtype, requires_grad=True)
        sequence(image)
        params = sequence._params if replay_state == "same_params" else deepcopy(sequence._params)
        snapshot = deepcopy(params)
        if replay_state == "after_forward":
            sequence(torch.zeros(2, 3, 7, 11, device=device, dtype=dtype))
        elif replay_state == "fresh_instance":
            sequence = self._sequence(padding, patchwise, children=children)
        monkeypatch.setattr(sequence, "forward_parameters", lambda _: pytest.fail("Replay must not draw parameters"))
        rng = torch.get_rng_state()
        output = sequence(image, params=params)
        assert output.shape == (0, 3, *output_size)
        assert output.dtype == dtype
        assert output.device == device
        assert torch.equal(torch.get_rng_state(), rng)
        self._assert_params_equal(params, snapshot)
        output.sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("padding,tracked_size", [("same", (9, 13)), ("valid", (8, 12))])
    @pytest.mark.parametrize("children", [0, 2])
    def test_empty_nested_patch_shape_history_4429(self, container, padding, tracked_size, children, device, dtype):
        sequence = container(K.ImageSequential(self._sequence(padding, children=children)), K.Resize((3, 4)))
        image = torch.empty(0, 3, 9, 13, device=device, dtype=dtype, requires_grad=True)
        params = sequence.forward_parameters(image.shape)
        assert params[1].data["forward_input_shape"][-2:].tolist() == list(tracked_size)
        received = []
        handle = sequence[1].register_forward_pre_hook(lambda _, args: received.append(args[0].shape))
        try:
            output = sequence(image, params=params)
        finally:
            handle.remove()
        assert received == [torch.Size((0, 3, *tracked_size))]
        assert output.shape == (0, 3, 3, 4)
        assert output.dtype == dtype
        assert output.device == device
        output.sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape

    @pytest.mark.parametrize("layout", ["BTCHW", "BCTHW"])
    @pytest.mark.parametrize("padding,tracked_size", [("same", (9, 13)), ("valid", (8, 12))])
    def test_empty_video_patch_shape_history_4429(self, layout, padding, tracked_size, device, dtype):
        # Nested containers currently support same_on_frame=False only; do not change that contract.
        sequence = K.VideoSequential(self._sequence(padding), K.Resize((3, 4)), data_format=layout, same_on_frame=False)
        shape = (0, 2, 3, 9, 13) if layout == "BTCHW" else (0, 3, 2, 9, 13)
        expected_shape = (0, 2, 3, 3, 4) if layout == "BTCHW" else (0, 3, 2, 3, 4)
        image = torch.empty(*shape, device=device, dtype=dtype, requires_grad=True)
        params = sequence.forward_parameters(image.shape)
        assert params[1].data["forward_input_shape"][-2:].tolist() == list(tracked_size)
        output = sequence(image, params=params)
        assert output.shape == expected_shape
        assert output.dtype == dtype
        assert output.device == device
        output.sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape

    def test_empty_patch_validation_and_unsupported_ops_4429(self, device, dtype):
        sequence = self._sequence("valid")
        with pytest.raises(ValueError, match="non-empty patches"):
            sequence(torch.empty(0, 3, 1, 2, device=device, dtype=dtype))
        with pytest.raises(ValueError, match="non-empty spatial"):
            sequence(torch.empty(0, 3, 0, 13, device=device, dtype=dtype))
        with pytest.raises(ValueError, match="patch count"):
            sequence.restore_from_patches(torch.empty(0, 5, 3, 4, 4, device=device, dtype=dtype))
        image = torch.empty(0, 3, 9, 13, device=device, dtype=dtype)
        output = sequence(image)
        with pytest.raises(NotImplementedError, match="geometric transformations"):
            sequence.inverse(output)
        with pytest.raises(NotImplementedError, match="geometric transformations"):
            sequence.transform_masks(torch.empty(0, 1, 8, 12, device=device, dtype=dtype), sequence._params)

    @pytest.mark.parametrize("padding,output_size", [("same", (9, 13)), ("valid", (8, 12))])
    def test_dynamo_empty_patch_pipeline_4429(self, padding, output_size, device, dtype, torch_optimizer):
        sequence = self._sequence(padding)
        image = torch.empty(0, 3, 9, 13, device=device, dtype=dtype)
        params = sequence.forward_parameters(image.shape)
        actual = torch_optimizer(sequence)(image, params=params)
        assert actual.shape == (0, 3, *output_size)
        assert actual.dtype == dtype
        assert actual.device == device


class TestPatchSequentialAnnotations7154(BaseTester):
    """`padding="valid"` crops the image, so masks, boxes and keypoints must follow that crop (#7154).

    A 10 x 11 image on a (4, 4) grid becomes 8 x 8: one row is cropped at the top and one at the bottom, one column at
    the left and two at the right. The different sides expose a swapped axis or a crop taken from the wrong side.
    """

    KEYS = ("input", "mask", "keypoints", "bbox_xyxy")

    @staticmethod
    def _patch(padding="valid", grid_size=(4, 4), **kwargs):
        # A brightness factor of 1 leaves the pixels unchanged, so only the crop is visible.
        return K.PatchSequential(
            K.RandomBrightness((1.0, 1.0), p=1.0),
            grid_size=grid_size,
            padding=padding,
            patchwise_apply=False,
            **kwargs,
        )

    @staticmethod
    def _data(device, dtype, batch=1, height=10, width=11):
        count = batch * height * width
        image = (torch.arange(count, device=device) % 101).to(dtype).reshape(batch, 1, height, width) / 128
        keypoints = torch.tensor([[[5.0, 6.0], [0.0, 0.0]]], device=device, dtype=dtype).repeat(batch, 1, 1)
        boxes = torch.tensor([[[2.0, 3.0, 6.0, 7.0]]], device=device, dtype=dtype).repeat(batch, 1, 1)
        return image, image.clone(), keypoints, boxes

    @staticmethod
    def _window(image):
        """Return the part of ``image`` that a (4, 4) grid keeps."""
        height, width = image.shape[-2:]
        top, left = height % 4 // 2, width % 4 // 2
        return image[..., top : top + height // 4 * 4, left : left + width // 4 * 4]

    def _assert_cropped(self, output, image):
        out_image, out_mask, out_keypoints, out_boxes = output
        expected = image[..., 1:9, 1:9]
        self.assert_close(out_image, expected)
        self.assert_close(out_mask, expected)
        # Coordinates outside the crop are kept, as CenterCrop keeps them.
        keypoints = torch.tensor([[[4.0, 5.0], [-1.0, -1.0]]], device=image.device, dtype=image.dtype)
        boxes = torch.tensor([[[1.0, 2.0, 5.0, 6.0]]], device=image.device, dtype=image.dtype)
        self.assert_close(out_keypoints, keypoints.expand_as(out_keypoints))
        self.assert_close(out_boxes, boxes.expand_as(out_boxes))

    @pytest.mark.parametrize("batch", [1, 3])
    def test_annotations_follow_the_crop(self, batch, device, dtype):
        data = self._data(device, dtype, batch)
        self._assert_cropped(K.AugmentationSequential(self._patch(), data_keys=self.KEYS)(*data), data[0])

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    def test_nested_container(self, container, device, dtype):
        data = self._data(device, dtype, 2)
        seq = K.AugmentationSequential(container(self._patch()), data_keys=self.KEYS)
        self._assert_cropped(seq(*data), data[0])

    def test_video(self, device, dtype):
        image, mask, keypoints, _ = self._data(device, dtype, 6)
        seq = K.AugmentationSequential(
            K.VideoSequential(self._patch(), same_on_frame=False), data_keys=["input", "mask", "keypoints"]
        )
        out_image, out_mask, out_keypoints = seq(*(x.unflatten(0, (2, 3)) for x in (image, mask, keypoints)))
        self.assert_close(out_image.flatten(0, 1), image[..., 1:9, 1:9])
        self.assert_close(out_mask.flatten(0, 1), image[..., 1:9, 1:9])
        expected = torch.tensor([[4.0, 5.0], [-1.0, -1.0]], device=device, dtype=dtype)
        self.assert_close(out_keypoints, expected.expand_as(out_keypoints))

    def test_mask_list(self, device, dtype):
        image = self._data(device, dtype, 2)[0]
        masks = [image[0], image[1].repeat(3, 1, 1)]
        _, out = K.AugmentationSequential(self._patch(), data_keys=["input", "mask"])(image, masks)
        self.assert_close(out[0].reshape(1, 8, 8), image[0, :, 1:9, 1:9])
        self.assert_close(out[1].reshape(3, 8, 8), image[1, :, 1:9, 1:9].repeat(3, 1, 1))

    def test_next_operation_uses_the_cropped_frame(self, device, dtype):
        data = self._data(device, dtype)
        seq = K.AugmentationSequential(self._patch(), K.RandomHorizontalFlip(p=1.0), data_keys=self.KEYS)
        image, mask, keypoints, _ = seq(*data)
        self.assert_close(mask, image)
        # x = 5 becomes 4 in the 8 px wide crop and 7 - 4 = 3 after the flip.
        self.assert_close(keypoints[0, 0], torch.tensor([3.0, 5.0], device=device, dtype=dtype))

    @pytest.mark.parametrize(
        "padding,height,width,crop",
        [
            ("valid", 8, 12, (0, 8, 0, 12)),  # already divisible: nothing is cropped
            ("valid", 11, 8, (1, 9, 0, 8)),  # only the height is cropped
            ("valid", 8, 9, (0, 8, 0, 8)),  # one extra column, taken from the right: coordinates stay
            ("same", 10, 11, (0, 10, 0, 11)),  # "same" keeps the image size
        ],
    )
    def test_crop_sides_and_inverse(self, padding, height, width, crop, device, dtype):
        data = self._data(device, dtype, 2, height, width)
        seq = K.AugmentationSequential(self._patch(padding), data_keys=self.KEYS)
        output = seq(*data)
        top, bottom, left, right = crop
        window = data[0][..., top:bottom, left:right]
        offset = torch.tensor([left, top], device=device, dtype=dtype)
        self.assert_close(output[0], window)
        self.assert_close(output[1], window)
        self.assert_close(output[2], data[2] - offset)
        self.assert_close(output[3], data[3] - offset.repeat(2))

        image, mask, keypoints, boxes = seq.inverse(*output)
        expected = torch.zeros_like(data[0])
        expected[..., top:bottom, left:right] = window
        self.assert_close(image, expected)
        self.assert_close(mask, expected)
        self.assert_close(keypoints, data[2])
        self.assert_close(boxes, data[3])

    @pytest.mark.parametrize("patchwise_apply,random_apply", [(True, True), (False, True), (False, 1)])
    def test_random_apply(self, patchwise_apply, random_apply, device, dtype):
        patch = K.PatchSequential(
            K.RandomBrightness((1.0, 1.0), p=1.0),
            K.RandomContrast((1.0, 1.0), p=1.0),
            grid_size=(4, 4),
            padding="valid",
            patchwise_apply=patchwise_apply,
            random_apply=random_apply,
        )
        data = self._data(device, dtype, 2)
        self._assert_cropped(K.AugmentationSequential(patch, data_keys=self.KEYS)(*data), data[0])

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("children", [0, 1])
    def test_nothing_selected(self, children, nested, device, dtype):
        # The image is cropped even when no child runs, so an empty draw must record the size too.
        modules = [K.RandomBrightness((1.0, 1.0), p=1.0)] * children
        random_apply = (0, 1) if children else False
        patch = K.PatchSequential(
            *modules, grid_size=(4, 4), padding="valid", patchwise_apply=False, random_apply=random_apply
        )
        seq = K.AugmentationSequential(K.ImageSequential(patch) if nested else patch, data_keys=self.KEYS)
        data = self._data(device, dtype)
        empty = 0
        for seed in range(8):
            torch.manual_seed(seed)
            output = seq(*data)
            empty += len(patch._params) == 0
            self._assert_cropped(output, data[0])
            saved = deepcopy(seq._params)
            seq(*self._data(device, dtype, 1, 11, 15))  # the next image is cropped by other amounts
            restored = seq.inverse(*output, params=saved)
            assert restored[0].shape == data[0].shape
            self.assert_close(restored[2], data[2])
            self.assert_close(restored[3], data[3])
        assert empty > 0, "every draw selected a child, so the empty draw was not exercised"

    @pytest.mark.parametrize("copy", [deepcopy, lambda params: pickle.loads(pickle.dumps(params))])  # noqa: S301
    def test_saved_parameters_replay_without_the_image(self, copy, device, dtype):
        data = self._data(device, dtype)
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        output = seq(*data)
        params = copy(seq._params)
        # A new container, and one that has since seen an image cropped by other amounts.
        used = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        used(*self._data(device, dtype, 1, 11, 15))
        for other in (K.AugmentationSequential(self._patch(), data_keys=self.KEYS), used):
            keys = ["mask", "keypoints", "bbox_xyxy"]
            replayed = other(*data[1:], params=params, data_keys=keys)
            for actual, expected in zip(replayed, output[1:]):
                self.assert_close(actual, expected)
            self.assert_close(other.inverse(output[2], params=params, data_keys=["keypoints"]), data[2])

    # The first size is recorded and the second replayed: other crops both ways, the same crop, and no crop at all.
    REPLAYS = (
        ((10, 11), (8, 8)),
        ((10, 11), (12, 12)),
        ((8, 8), (10, 11)),
        ((10, 11), (11, 15)),
        ((10, 11), (14, 19)),
        ((8, 8), (12, 12)),
    )

    @pytest.mark.parametrize("copy", [lambda params: params, deepcopy])
    @pytest.mark.parametrize("children", [0, 1])
    @pytest.mark.parametrize("first,second", REPLAYS)
    def test_image_replay_uses_its_own_size(self, first, second, children, copy, device, dtype):
        patch = K.PatchSequential(
            *[K.RandomBrightness((1.0, 1.0), p=1.0)] * children,
            grid_size=(4, 4),
            padding="valid",
            patchwise_apply=False,
        )
        image = self._data(device, dtype, 1, *first)[0]
        output = patch(image)
        saved = copy(patch._params)
        other = self._data(device, dtype, 1, *second)[0]
        replayed = patch(other, params=saved)
        self.assert_close(replayed, self._window(other))

        # The new image returns to its own size, and the saved parameters still return the first image to its size.
        for source, result, params in ((other, replayed, None), (image, output, saved)):
            restored = patch.inverse(result, params=params)
            assert restored.shape == source.shape
            self.assert_close(self._window(restored), result)
        self.assert_close(patch(image, params=saved), output)

    @pytest.mark.parametrize("container", [None, K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("children", [0, 1])
    @pytest.mark.parametrize("first,second", REPLAYS)
    def test_paired_replay_follows_the_new_image(self, first, second, children, container, device, dtype):
        patch = K.PatchSequential(
            *[K.RandomBrightness((1.0, 1.0), p=1.0)] * children,
            grid_size=(4, 4),
            padding="valid",
            patchwise_apply=False,
        )
        seq = K.AugmentationSequential(patch if container is None else container(patch), data_keys=self.KEYS)
        data = self._data(device, dtype, 1, *first)
        output = seq(*data)
        saved = seq._params
        other = self._data(device, dtype, 1, *second)
        top, left = second[0] % 4 // 2, second[1] % 4 // 2
        offset = torch.tensor([left, top], device=device, dtype=dtype)
        for params in (saved, deepcopy(saved), pickle.loads(pickle.dumps(saved))):  # noqa: S301
            replayed = seq(*other, params=params)
            current = seq._params
            self.assert_close(replayed[0], self._window(other[0]))
            self.assert_close(replayed[1], replayed[0])
            self.assert_close(replayed[2], other[2] - offset)
            self.assert_close(replayed[3], other[3] - offset.repeat(2))
            # Annotations alone follow the parameters of the call they belong to.
            for source, result, used in ((other, replayed, current), (data, output, params)):
                for actual, expected in zip(seq(*source[1:], params=used, data_keys=self.KEYS[1:]), result[1:]):
                    self.assert_close(actual, expected)
                restored = seq.inverse(*result, params=used)
                assert restored[0].shape == restored[1].shape == source[0].shape
                self.assert_close(self._window(restored[0]), result[0])
                self.assert_close(restored[1], restored[0])
                self.assert_close(restored[2], source[2])
                self.assert_close(restored[3], source[3])

    @pytest.mark.parametrize("container", [K.ImageSequential, K.VideoSequential])
    def test_replay_in_an_image_container(self, container, device, dtype):
        image, other = self._data(device, dtype, 2)[0], self._data(device, dtype, 2, 8, 8)[0]
        if container is K.VideoSequential:
            seq = container(self._patch(), same_on_frame=False)
            image, other = image[None], other[None]
        else:
            seq = container(self._patch())
        output = seq(image)
        saved = seq._params
        replayed = seq(other, params=saved)
        self.assert_close(replayed, other)
        assert seq.inverse(replayed).shape == other.shape
        assert seq.inverse(output, params=saved).shape == image.shape

    @pytest.mark.parametrize("container", [None, K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("children", [0, 1])
    def test_parameters_without_a_size_follow_the_new_image(self, children, container, device, dtype):
        # Older versions saved a plain list. An image replayed with it still supplies the size for its annotations.
        patch = K.PatchSequential(
            *[K.RandomBrightness((1.0, 1.0), p=1.0)] * children,
            grid_size=(4, 4),
            padding="valid",
            patchwise_apply=False,
        )
        seq = K.AugmentationSequential(patch if container is None else container(patch), data_keys=self.KEYS)
        data = self._data(device, dtype)
        seq(*self._data(device, dtype, 1, 8, 8))
        (name, params), records = seq._params[0], patch._params
        params = list(records) if container is None else [ParamItem(params[0].name, list(records))]
        output = seq(*data, params=[ParamItem(name, params)])
        self._assert_cropped(output, data[0])
        restored = seq.inverse(*output)
        assert restored[0].shape == restored[1].shape == data[0].shape
        self.assert_close(restored[2], data[2])
        self.assert_close(restored[3], data[3])

    def test_saved_parameters_share_the_random_values(self, device, dtype):
        # Only the size is separate: a replay applies the recorded values, here to an image of another size.
        patch = K.PatchSequential(
            K.RandomBrightness((0.5, 1.5), p=1.0), grid_size=(4, 4), padding="valid", patchwise_apply=False
        )
        patch(torch.full((1, 1, 10, 11), 0.5, device=device, dtype=dtype))
        saved = patch._params
        image = torch.full((1, 1, 12, 12), 0.5, device=device, dtype=dtype)
        output = patch(image, params=saved)
        factor = saved[0].param.data["brightness_factor"].to(image)
        expected = (0.5 + factor - 1).clamp(0, 1).reshape(1, 1, 4, 4)
        tol = max(1e-3, torch.finfo(dtype).eps)
        self.assert_close(output, expected.repeat_interleave(3, -1).repeat_interleave(3, -2), atol=tol, rtol=tol)

    @pytest.mark.parametrize("nested", [False, True])
    def test_two_images_of_one_call(self, nested, device, dtype):
        patch = self._patch()
        seq = K.AugmentationSequential(K.ImageSequential(patch) if nested else patch, data_keys=["input", "input"])
        image, same = self._data(device, dtype)[0], self._data(device, dtype)[0]
        assert [x.shape for x in seq.inverse(*seq(image, same))] == [image.shape, same.shape]

        # The images are cropped by their own size. One draw cannot undo both crops, so the inverse says so.
        other = self._data(device, dtype, 1, 8, 8)[0]
        output = seq(image, other)
        assert output[0].shape[-2:] == output[1].shape[-2:] == (8, 8)
        with pytest.raises(ValueError, match=r"cropped differently.*\(10, 11\) and \(8, 8\)"):
            seq.inverse(*output)
        # Only that call is affected, also when the next one replays its parameters.
        output = seq(image, same, params=seq._params)
        assert [x.shape for x in seq.inverse(*output)] == [image.shape, same.shape]

    @pytest.mark.parametrize("pickled", [False, True])
    def test_copy_after_a_learnable_range_keeps_the_size(self, pickled, device, dtype):
        brightness = torch.nn.Parameter(torch.tensor([0.8, 1.2], device=device, dtype=dtype))
        patch = K.PatchSequential(
            K.RandomBrightness(brightness, p=1.0), grid_size=(4, 4), padding="valid", patchwise_apply=False
        )
        seq = K.AugmentationSequential(patch, data_keys=["input", "keypoints"])
        image, _, keypoints, _ = self._data(device, dtype)
        output = seq(image, keypoints)
        other = pickle.loads(pickle.dumps(seq)) if pickled else deepcopy(seq)  # noqa: S301
        self.assert_close(other(keypoints, params=other._params, data_keys=["keypoints"]), output[1])
        assert other.inverse(*output)[0].shape == image.shape

    def test_failed_call_leaves_the_parameters_unchanged(self, device, dtype):
        # The 8 x 8 image passes the first grid and fails on the second. The parameters still fit the intended image.
        seq = K.AugmentationSequential(self._patch(), self._patch(grid_size=(9, 9)), data_keys=["input", "keypoints"])
        image, _, keypoints, _ = self._data(device, dtype, 1, 14, 15)
        params = seq.forward_parameters(image.shape)
        with pytest.raises(ValueError, match="non-empty patches"):
            seq(self._data(device, dtype, 1, 8, 8)[0], keypoints, params=params)
        expected = seq(image, keypoints, params=params)
        self.assert_close(seq(keypoints, params=params, data_keys=["keypoints"]), expected[1])

    def test_mask_without_its_image_must_fit_the_crop(self, device, dtype):
        # Nothing else in this call tells which image the mask belongs to, so its crop must be the recorded one.
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        data = self._data(device, dtype)
        seq(*data)
        saved = seq._params
        mask = self._data(device, dtype, 1, 8, 8)[1]
        with pytest.raises(ValueError, match=r"image of size \(10, 11\).* mask of size \(8, 8\)"):
            seq(mask, params=saved, data_keys=["mask"])

    def test_image_sets_the_size_that_was_predicted(self, device, dtype):
        # The container cannot know the output size of a plain module, so it draws for 20 x 22 and not for 10 x 11.
        image = self._data(device, dtype, 1, 20, 22)[0]
        patch = self._patch()
        seq = K.AugmentationSequential(torch.nn.MaxPool2d(2), patch, data_keys=["input"])
        output = seq(image)
        self.assert_close(output, torch.nn.functional.max_pool2d(image, 2)[..., 1:9, 1:9])
        self.assert_close(seq(image, params=seq._params), output)
        assert patch.inverse(output).shape == (1, 1, 10, 11)
        assert seq.inverse(output).shape == (1, 1, 10, 11)

        # The same for parameters drawn from another shape: the image and its annotations share one crop.
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        data = self._data(device, dtype)
        self._assert_cropped(seq(*data, params=seq.forward_parameters(torch.Size((1, 1, 8, 8)))), data[0])

    @pytest.mark.parametrize("key", ["mask", "keypoints", "bbox_xyxy"])
    def test_annotations_before_the_image(self, key, device, dtype):
        # Annotations can use parameters before any image does. An image of another size must not change their crop.
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        data = self._data(device, dtype)
        params = seq.forward_parameters(data[0].shape)
        annotation = data[self.KEYS.index(key)]
        expected = seq(annotation, params=params, data_keys=[key])
        other = self._data(device, dtype, 1, 8, 8)
        for actual, source in zip(seq(*other, params=params), other):
            self.assert_close(actual, source)
        self.assert_close(seq(annotation, params=params, data_keys=[key]), expected)
        self._assert_cropped(seq(*data, params=params), data[0])

    def test_geometric_replay_on_another_image_size(self, device, dtype):
        # No annotation can follow geometric children, so their replay does not depend on the recorded size.
        patch = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), grid_size=(4, 4), padding="valid", patchwise_apply=False
        )
        patch(self._data(device, dtype)[0])
        assert patch(self._data(device, dtype, 1, 8, 8)[0], params=patch._params).shape == (1, 1, 8, 8)

    @pytest.mark.parametrize("padding", ["same", "valid"])
    @pytest.mark.parametrize("patchwise_apply,random_apply", [(True, False), (True, True), (False, False)])
    def test_records_keep_two_fields(self, padding, patchwise_apply, random_apply):
        # Without random_apply, patchwise_apply takes one module per patch.
        count = 16 if patchwise_apply and not random_apply else 1
        patch = K.PatchSequential(
            *[K.RandomBrightness((1.0, 1.0), p=1.0)] * count,
            grid_size=(4, 4),
            padding=padding,
            patchwise_apply=patchwise_apply,
            random_apply=random_apply,
        )
        params = patch.forward_parameters(torch.Size((1, 1, 8, 8)))
        assert isinstance(params, list)
        assert params
        for draw in (params, deepcopy(params), pickle.loads(pickle.dumps(params))):  # noqa: S301
            for indices, param in draw:
                assert set(indices) <= set(range(16))
                assert param.name.startswith("RandomBrightness_")

    def test_unknown_image_size_raises(self, device, dtype):
        patch = self._patch()
        keypoints = Keypoints(self._data(device, dtype)[2])
        params = patch.forward_parameters(torch.Size((1, 16, 1, 2, 2)))  # patch shapes hide the crop
        with pytest.raises(ValueError, match="do not record the image size"):
            patch.transform_keypoints(keypoints, params)
        with pytest.raises(ValueError, match="do not record the image size"):
            self._patch().inverse(torch.zeros(1, 1, 8, 8, device=device, dtype=dtype))

    @pytest.mark.parametrize("random_apply", [False, (0, 1)])
    def test_one_container_used_twice(self, random_apply, device, dtype):
        # The first use crops 11 x 11 to 8 x 8 and the second 6 x 7 to 4 x 4: each needs its own crop.
        patch = self._patch(random_apply=random_apply)
        seq = K.AugmentationSequential(patch, K.CenterCrop((6, 7)), patch, data_keys=["input", "keypoints"])
        image = self._data(device, dtype, 1, 11, 11)[0]
        keypoints = torch.tensor([[[5.0, 5.0]]], device=device, dtype=dtype)
        for seed in range(4 if random_apply else 1):
            torch.manual_seed(seed)
            out_image, out_keypoints = seq(image, keypoints)
            assert out_image.shape == (1, 1, 4, 4)
            x, y = (round(v) for v in out_keypoints[0, 0].tolist())
            self.assert_close(out_image[0, 0, y, x], image[0, 0, 5, 5], atol=1e-3, rtol=1e-3)
            self.assert_close(seq.inverse(out_keypoints, data_keys=["keypoints"]), keypoints, atol=1e-2, rtol=1e-3)

    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8, torch.int64])
    def test_direct_integer_masks(self, mask_dtype, device, dtype):
        patch = self._patch()
        image = self._data(device, dtype)[0]
        patch(image)
        mask = (torch.arange(110, device=device).reshape(1, 1, 10, 11) % 2).to(mask_dtype)
        cropped = patch.transform_masks(mask, patch._params)
        assert cropped.dtype == mask_dtype
        assert torch.equal(cropped, mask[..., 1:9, 1:9])
        restored = patch.inverse_masks(cropped, patch._params)
        assert restored.shape == mask.shape
        assert torch.equal(restored[..., 1:9, 1:9], cropped)
        assert int(restored.sum()) == int(cropped.sum())

    def test_mask_list_inverse(self, device, dtype):
        image = self._data(device, dtype, 2)[0]
        seq = K.AugmentationSequential(self._patch(), data_keys=["input", "mask"])
        image_back, masks_back = seq.inverse(*seq(image, [image[0], image[1]]))
        assert image_back.shape == image.shape
        for mask, expected in zip(masks_back, image_back):
            self.assert_close(mask.reshape(expected.shape), expected)

    def test_box_list_keeps_padding_rows_empty(self, device, dtype):
        # Samples with different box counts are padded with zero rows, which must not turn into boxes at (-1, -1).
        image = self._data(device, dtype, 2)[0]
        boxes = [
            torch.tensor([[2.0, 3.0, 6.0, 7.0], [1.0, 1.0, 4.0, 5.0]], device=device, dtype=dtype),
            torch.tensor([[3.0, 3.0, 5.0, 6.0]], device=device, dtype=dtype),
        ]
        _, out = K.AugmentationSequential(self._patch(), data_keys=["input", "bbox_xyxy"])(image, boxes)
        assert [len(b) for b in out] == [2, 1]
        for actual, expected in zip(out, boxes):
            self.assert_close(actual, expected - 1)

    @pytest.mark.parametrize("key", ["bbox_xyxy", "bbox_xyxy_edge", "bbox_xyxy_index", "bbox_xywh"])
    def test_box_formats(self, key, device, dtype):
        image, _, _, boxes = self._data(device, dtype)
        out = K.AugmentationSequential(self._patch(), data_keys=["input", key])(image, boxes)[1]
        # A translation moves the corner; a width and a height stay as they are.
        offset = [1.0, 1.0, 0.0, 0.0] if key == "bbox_xywh" else [1.0] * 4
        self.assert_close(out, boxes - torch.tensor(offset, device=device, dtype=dtype))

    def test_empty_annotations_and_batches(self, device, dtype):
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        image, mask, keypoints, boxes = self._data(device, dtype)
        output = seq(image, mask, keypoints[:, :0], boxes[:, :0])
        assert [tuple(x.shape) for x in output] == [(1, 1, 8, 8), (1, 1, 8, 8), (1, 0, 2), (1, 0, 4)]
        output = seq(image[:0], mask[:0], keypoints[:0], boxes[:0])
        assert [tuple(x.shape) for x in output] == [(0, 1, 8, 8), (0, 1, 8, 8), (0, 2, 2), (0, 1, 4)]

    def test_inputs_are_not_modified_and_gradients_flow(self, device, dtype):
        data = self._data(device, dtype)
        copies = [x.clone() for x in data]
        leaves = [x.clone().requires_grad_() for x in data]
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        sum(x.sum() for x in seq(*leaves)).backward()
        for leaf, copy in zip(leaves, copies):
            assert torch.equal(leaf.detach(), copy)
            assert torch.isfinite(leaf.grad).all()
        self.assert_close(leaves[2].grad, torch.ones_like(leaves[2]))
        assert int(leaves[1].grad.sum()) == 64

        # A direct call must not write into the caller's keypoints either.
        patch = seq[0]
        keypoints = Keypoints(copies[2].clone())
        patch.transform_keypoints(keypoints, patch._params)
        assert torch.equal(keypoints.data, copies[2])

    def test_geometric_children_still_raise(self, device, dtype):
        patch = K.PatchSequential(
            K.RandomHorizontalFlip(p=1.0), grid_size=(4, 4), padding="valid", patchwise_apply=False
        )
        image, mask, _, _ = self._data(device, dtype)
        with pytest.warns(UserWarning, match="Geometric transformation detected"):
            seq = K.AugmentationSequential(patch, data_keys=["input", "mask"])
        with pytest.raises(NotImplementedError, match="geometric transformations"):
            seq(image, mask)

    def test_dynamo(self, device, dtype, torch_optimizer):
        data = self._data(device, dtype, 2)
        seq = K.AugmentationSequential(self._patch(), data_keys=self.KEYS)
        self._assert_cropped(torch_optimizer(seq)(*data), data[0])

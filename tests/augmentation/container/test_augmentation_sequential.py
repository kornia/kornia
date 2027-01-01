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

import weakref
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

import kornia
import kornia.augmentation as K
from kornia.augmentation.container.augment import _NON_RIGID_WARPS
from kornia.augmentation.container.base import ParamItem
from kornia.constants import BorderType, DataKey, Resample
from kornia.core._compat import torch_version_lt
from kornia.geometry.bbox import bbox_to_mask
from kornia.geometry.boxes import Boxes
from kornia.geometry.transform import resize

from testing.augmentation.utils import oversized_random_crop_params, reproducibility_test
from testing.base import BaseTester, assert_close, autocast_for, raises_value_check, supports_bilinear_2d_grid_sample


class TestAugmentationSequential:
    @pytest.mark.parametrize("as_dict", [False, True])
    def test_numpy_annotations_are_not_scaled_like_images(self, as_dict):
        image = np.zeros((8, 9, 3), dtype=np.uint8)
        mask = np.zeros((8, 9), dtype=np.int64)
        mask[2:5, 3:6] = 3
        boxes = np.array([[[3.0, 2.0, 6.0, 5.0]]], dtype=np.float32)
        keypoints = np.array([[[4.0, 3.0]]], dtype=np.float32)
        data_keys = ["input", "mask", "bbox_xyxy", "keypoints"]
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=None if as_dict else data_keys)

        if as_dict:
            output = aug(dict(zip(data_keys, (image, mask, boxes, keypoints))))
            out_mask, out_boxes, out_keypoints = output["mask"], output["bbox_xyxy"], output["keypoints"]
        else:
            _, out_mask, out_boxes, out_keypoints = aug(image, mask, boxes, keypoints)

        assert out_mask.dtype == torch.int64
        assert set(out_mask.unique().tolist()) == {0, 3}
        assert torch.equal(out_boxes, torch.from_numpy(boxes))
        assert torch.equal(out_keypoints, torch.from_numpy(keypoints))

    @pytest.mark.parametrize(
        "data_keys,error_type,match",
        [
            ("input", KeyError, "'i' is not a valid DataKey"),
            ("image", KeyError, "'i' is not a valid DataKey"),
            (["mask", "input"], NotImplementedError, "first input must be DataKey.IMAGE"),
            (["input", "bbox_yxyx"], KeyError, "'bbox_yxyx' is not a valid DataKey"),
            ([0, 99], ValueError, "99 is not a valid DataKey"),
            ([BorderType.REFLECT], TypeError, "DataKey"),
        ],
    )
    @pytest.mark.parametrize("augmentation_list", [K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0)])
    def test_exception(self, augmentation_list, data_keys, error_type, match):
        with pytest.raises(error_type, match=match):
            K.AugmentationSequential(augmentation_list, data_keys=data_keys)

    @pytest.mark.slow
    @pytest.mark.parametrize("same_on_batch", [True, False])
    @pytest.mark.parametrize("random_apply", [1, (2, 2), (1, 2), (2,), 10, True, False])
    @pytest.mark.parametrize("inp", [torch.randn(1, 3, 1000, 500), torch.randn(3, 1000, 500)])
    def test_mixup(self, inp, random_apply, same_on_batch, device, dtype):
        inp = torch.as_tensor(inp, device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            K.ImageSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
            K.RandomAffine(360, p=1.0),
            K.RandomMixUpV2(p=1.0),
            data_keys=["input"],
            random_apply=random_apply,
            same_on_batch=same_on_batch,
        )
        out = aug(inp)
        assert out.shape[-3:] == inp.shape[-3:]
        reproducibility_test(inp, aug)

    def test_mixup_cutmix_only(self, device, dtype):
        mixup = K.RandomMixUpV2(p=1.0, data_keys=["input"])
        cutmix = K.RandomCutMixV2(p=1.0, data_keys=["input"])
        aug = K.AugmentationSequential(
            mixup,
            cutmix,
            data_keys=["input"],
            random_apply=1,
        )

        input = torch.randn(2, 3, 224, 224, device=device, dtype=dtype)

        out_input = aug(input)

        assert out_input.shape == input.shape

    @pytest.mark.parametrize("as_dict", [False, True])
    @pytest.mark.parametrize("as_path", [False, True])
    @pytest.mark.parametrize("mode", ["L", "P"])
    def test_pil_masks_keep_label_values(self, tmp_path, as_dict, as_path, mode):
        Image = pytest.importorskip("PIL.Image")
        image = np.zeros((8, 9, 3), dtype=np.uint8)
        labels = np.zeros((8, 9), dtype=np.uint8)
        labels[2:5, 1:3] = 3
        mask = Image.fromarray(labels, mode=mode)
        if mode == "P":
            mask.putpalette([0, 0, 0, 128, 0, 0, 0, 128, 0, 128, 128, 0] + [0] * 756)
        if as_path:
            mask_path = tmp_path / "mask.png"
            mask.save(mask_path)
            mask = str(mask_path)

        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=None if as_dict else ["input", "mask"])
        if as_dict:
            output = aug({"input": image, "mask": mask})
            out_mask = output["mask"]
        else:
            _, out_mask = aug(image, mask)

        assert out_mask.shape == (1, 1, 8, 9)
        assert out_mask.dtype == torch.uint8
        assert set(out_mask.unique().tolist()) == {0, 3}

    def test_numpy_mask_with_incompatible_shape_raises(self):
        image = np.zeros((2, 8, 9, 3), dtype=np.uint8)
        mask = np.zeros((2, 8, 9), dtype=np.uint8)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=["input", "mask"])

        with pytest.raises(ValueError, match="Image and mask must have matching spatial dimensions"):
            aug(image, mask)

    @pytest.mark.parametrize("mode", ["I;16", "I;16B"])
    def test_pil_16bit_masks_keep_label_values(self, mode):
        Image = pytest.importorskip("PIL.Image")
        image = np.zeros((8, 9, 3), dtype=np.uint8)
        labels = np.zeros((8, 9), dtype=np.uint16)
        labels[2:5, 1:3] = 1000
        mask = Image.frombytes(mode, (9, 8), labels.astype("<u2" if mode == "I;16" else ">u2").tobytes())
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        _, out_mask = aug(image, mask)

        assert out_mask.dtype == torch.uint16
        expected = torch.from_numpy(np.ascontiguousarray(labels[:, ::-1]).astype(np.int32))[None, None]
        assert torch.equal(out_mask.to(torch.int32), expected)

    def test_tensor_mask_does_not_need_pillow(self, monkeypatch):
        # Pillow is optional: converting PIL masks must not import it for a tensor mask.
        import sys

        from kornia.core.external import PILImage as lazy_pil

        monkeypatch.setattr(lazy_pil, "module", None)
        monkeypatch.setitem(sys.modules, "PIL.Image", None)
        image, mask = torch.rand(2, 3, 8, 9), torch.rand(2, 1, 8, 9)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        _, out_mask = aug(image, mask)

        assert torch.equal(out_mask, mask.flip(-1))

    @pytest.mark.parametrize(
        ("image_shape", "mask_shape", "batch"),
        [
            ((2, 3, 8, 9), (3, 1, 8, 9), 2),
            ((3, 8, 9), (3, 1, 8, 9), 1),
            ((3, 8, 9), (1, 1, 8, 10), 1),
            ((2, 3, 8, 9), (9, 9), 2),
            ((3, 8, 9), (8, 10), 1),
            ((8, 9), (1, 1, 8, 10), 1),
            ((8, 9), (2, 1, 8, 9), 1),
        ],
    )
    def test_mask_with_incompatible_shape_raises(self, image_shape, mask_shape, batch):
        image, mask = torch.zeros(image_shape), torch.zeros(mask_shape)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        with pytest.raises(ValueError, match=rf"compatible batch sizes \(1 or {batch}\)"):
            aug(image, mask)

    def test_pil_rgb_mask_with_a_single_image(self):
        Image = pytest.importorskip("PIL.Image")
        labels = np.zeros((8, 9, 3), dtype=np.uint8)
        labels[2:5, 1:3] = (1, 2, 3)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=["input", "mask"])

        _, out_mask = aug(np.zeros((8, 9, 3), dtype=np.uint8), Image.fromarray(labels, mode="RGB"))

        assert torch.equal(out_mask, torch.from_numpy(labels).permute(2, 0, 1)[None])

    def test_single_mask_with_a_batch_is_broadcast_not_rejected(self):
        image, mask = torch.zeros(2, 3, 8, 9), torch.rand(1, 1, 8, 9)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        _, out_mask = aug(image, mask)

        assert torch.equal(out_mask, mask.flip(-1).expand(2, -1, -1, -1))

    @pytest.mark.parametrize("mask_shape", [(1, 1, 8, 8), (1, 8, 8), (3, 8, 8)])
    @pytest.mark.parametrize(
        "make_child",
        [
            lambda: K.RandomHorizontalFlip(p=1.0),
            lambda: K.RandomHorizontalFlip(p=0.5),
            lambda: K.RandomCrop((4, 4), p=1.0),
            lambda: K.RandomAffine(30.0, p=1.0, resample="nearest"),
        ],
        ids=["flip", "flip_half", "crop", "affine"],
    )
    def test_single_mask_follows_each_samples_own_transform(self, make_child, mask_shape):
        # Every image is a copy of the mask, so each output mask must equal its own augmented image. A mask that was
        # transformed with sample 0's draw only (flip, crop) or that made the warp fail (affine) breaks this.
        mask = torch.rand(*mask_shape)
        image = mask.reshape(1, mask.shape[-3], 8, 8).expand(4, -1, -1, -1).clone()
        for seed in range(5):
            torch.manual_seed(seed)
            aug = K.AugmentationSequential(make_child(), data_keys=["input", "mask"])

            out_image, out_mask = aug(image, mask)

            assert out_mask.shape == out_image.shape
            assert_close(out_mask, out_image)

    @pytest.mark.parametrize("mask_shape", [(1, 1, 8, 8), (1, 8, 8)])
    def test_single_mask_equals_an_explicit_full_batch_mask(self, mask_shape):
        image = torch.rand(3, 3, 8, 8)
        mask = (torch.rand(*mask_shape) > 0.5).float()
        outputs = []
        for candidate in (mask, mask.expand(3, *mask.shape[1:]).clone()):
            torch.manual_seed(7)
            aug = K.AugmentationSequential(
                K.RandomAffine(30.0, p=1.0), K.RandomHorizontalFlip(p=0.5), data_keys=["input", "mask"]
            )
            outputs.append(aug(image, candidate)[1])

        assert outputs[0].shape == (3, 1, 8, 8)
        assert_close(outputs[0], outputs[1])

    @pytest.mark.parametrize("mask_shape", [(2, 1, 8, 8), (2, 8, 8)])
    def test_full_batch_mask_is_not_repeated(self, mask_shape):
        # A leading size equal to the image batch is one mask per image, in both the 3D and the 4D layout.
        mask = torch.rand(*mask_shape)
        image = mask.reshape(2, 1, 8, 8).expand(-1, 3, -1, -1).clone()
        torch.manual_seed(0)
        aug = K.AugmentationSequential(K.RandomCrop((4, 4), p=1.0), data_keys=["input", "mask"])

        out_image, out_mask = aug(image, mask)

        assert out_mask.shape == (2, 1, 4, 4)
        assert_close(out_mask, out_image[:, :1])

    def test_single_mask_broadcast_keeps_the_callers_mask_and_inverts(self):
        image, mask = torch.rand(2, 3, 8, 8), torch.rand(1, 1, 8, 8)
        original = mask.clone()
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        out_image, out_mask = aug(image, mask)
        _, inv_mask = aug.inverse(out_image, out_mask)

        assert torch.equal(mask, original)
        assert_close(inv_mask, original.expand(2, -1, -1, -1))

    def test_single_mask_broadcast_through_a_dict_and_keepdim(self):
        image, mask = torch.rand(2, 3, 8, 8), torch.rand(1, 8, 8)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None, keepdim=True)

        out = aug({"image": image, "mask": mask})

        assert out["mask"].shape == (2, 8, 8)

    def test_dict_output_leaves_unrecognized_keys_alone_5695(self, device, dtype):
        # A dictionary key that is not a data key holds a pass-through value: converting it like an
        # image would move a (B, C, H, W) tensor to channels-last, which is not what the caller passed in.
        image = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
        aux = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=None)

        out = aug({"image": image, "aux": aux}, output_type="numpy")

        assert out["aux"].shape == (1, 3, 8, 8)

    def test_dict_output_keeps_a_three_dimensional_mask_batch_first_5695(self, device, dtype):
        # A (B, H, W) mask returned under keepdim=True is batch-first, like the image: it gets its channel axis
        # back instead of being read as (C, H, W) and permuted to (H, W, B).
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(2, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=None, keepdim=True)

        out = aug({"image": image, "mask": mask}, output_type="numpy")

        assert out["mask"].shape == (2, 8, 8, 1)
        numpy_dtype = torch.float32 if dtype == torch.bfloat16 else dtype
        np.testing.assert_array_equal(out["mask"][..., 0], mask.cpu().to(numpy_dtype).numpy())

    def test_positional_output_converts_each_tensor_of_a_mask_list_5695(self, device, dtype):
        # A mask given as a per-sample list of tensors comes back as a list of arrays for
        # output_type != "pt", each converted like the image.
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        masks = [
            torch.rand(1, 1, 8, 8, device=device, dtype=dtype),
            torch.rand(1, 1, 8, 8, device=device, dtype=dtype),
        ]
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=["input", "mask"])

        _, out_masks = aug(image, masks, output_type="numpy")

        assert [type(m) for m in out_masks] == [np.ndarray, np.ndarray]
        assert out_masks[0].shape == (1, 8, 8, 1)
        assert out_masks[1].shape == (1, 8, 8, 1)

    @pytest.mark.parametrize("batch", [1, 2, 3])
    def test_mask_output_converts_per_sample_like_the_image_5695(self, batch, device, dtype):
        # Every sample's mask is its own PIL image, as every sample's image is, and the NumPy mask has the layout
        # the mask input reads, so feeding it back in gives the same mask.
        image = torch.rand(batch, 3, 6, 8, device=device, dtype=dtype)
        mask = (torch.rand(batch, 1, 6, 8, device=device, dtype=dtype) > 0.5).to(dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        pil_image, pil_mask = aug(image, mask, output_type="pil")

        assert len(pil_image) == len(pil_mask) == batch
        for sample, flipped in zip(pil_mask, mask.flip(-1)):
            assert sample.mode == "L"
            np.testing.assert_array_equal(np.asarray(sample), (flipped[0] * 255).to(torch.uint8).cpu().numpy())

        _, np_mask = aug(image, mask, output_type="numpy")

        assert np_mask.shape == (batch, 6, 8, 1)
        _, fed_back = aug(image.cpu(), np_mask)
        assert_close(fed_back.to(device=device, dtype=dtype), mask)

    @pytest.mark.parametrize(
        "image_shape, mask_shape, expected",
        [
            ((2, 3, 6, 8), (2, 6, 8), (2, 6, 8, 1)),  # (B, H, W): the leading size is the image batch
            ((1, 3, 6, 8), (2, 6, 8), (6, 8, 2)),  # one (C, H, W) mask next to a batch of one
            ((3, 6, 8), (3, 6, 8), (6, 8, 3)),  # one (C, H, W) mask next to an unbatched image
        ],
    )
    def test_keepdim_three_dimensional_mask_reads_like_the_input_5695(
        self, image_shape, mask_shape, expected, device, dtype
    ):
        # A 3D mask is (B, H, W) when its leading size is the batch of a batched image, as on the way in;
        # otherwise it is one (C, H, W) mask and converts like an unbatched image.
        image = torch.rand(*image_shape, device=device, dtype=dtype)
        mask = torch.rand(*mask_shape, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=["input", "mask"], keepdim=True)

        _, out = aug(image, mask, output_type="numpy")

        assert out.shape == expected

    def test_single_mask_with_an_unbatched_image_stays_single(self):
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        _, out_mask = aug(torch.rand(3, 8, 8), torch.rand(1, 1, 8, 8))

        assert out_mask.shape == (1, 1, 8, 8)

    @pytest.mark.parametrize("keepdim", [None, True])
    def test_single_hw_mask_is_broadcast_5611(self, keepdim, device, dtype):
        # An (H, W) tensor mask is one mask for every image, like the NumPy (H, W) mask it may come from.
        mask = torch.rand(8, 8, device=device, dtype=dtype)
        image = mask.expand(4, 3, 8, 8).clone()
        aug = K.AugmentationSequential(
            K.RandomAffine(30.0, p=1.0, resample="nearest"), data_keys=["input", "mask"], keepdim=keepdim
        )

        out_image, out_mask = aug(image, mask)

        assert out_mask.shape == ((4, 8, 8) if keepdim else (4, 1, 8, 8))
        assert_close(out_mask.reshape(4, 1, 8, 8), out_image[:, :1])

    def test_multi_channel_mask_with_a_batch_one_image_is_not_repeated(self, device, dtype):
        # With B == 1 there is nothing to repeat: a (C, H, W) mask keeps its shape under keepdim=True.
        image = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(2, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"], keepdim=True)

        _, out_mask = aug(image, mask)

        assert_close(out_mask, mask.flip(-1))

    def test_video_single_mask_follows_each_samples_own_flip_5624(self, device, dtype):
        # Entry point 1 of #5624: a (1, T, C, H, W) mask next to a (B, T, C, H, W) video; each output mask
        # must equal its own sample's augmented image, and the test uses a fixed per-sample batch_prob so the
        # fixture is deterministic and not dependent on the global RNG.
        mask = torch.rand(1, 4, 1, 8, 8, device=device, dtype=dtype)
        image = mask.expand(2, -1, 3, -1, -1).clone()
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=0.5), data_format="BTCHW"), data_keys=["input", "mask"]
        )
        out_image, out_mask = aug(image, mask)
        aug._params[0].data[0].data["batch_prob"] = torch.tensor(
            [True, False, True, False, False, True, False, True], device=device, dtype=torch.bool
        )
        out_image, out_mask = aug(image, mask, params=aug._params)

        assert out_mask.shape == (2, 4, 1, 8, 8)
        assert_close(out_mask, out_image[:, :, :1])

    @pytest.mark.parametrize("data_format", ["BTCHW", "BCTHW"])
    def test_video_single_mask_equals_an_explicit_full_batch_mask_5624(self, data_format, device, dtype):
        # Entry point 1 of #5624, RandomAffine: a single mask must match an already-expanded one, not just avoid
        # the grid_sampler batch-size error. BCTHW puts the frames on dim 2, so its frame check must not read the
        # channel axis (1 mask channel against 3 image channels).
        channels_first = data_format == "BCTHW"
        image = torch.rand(*((2, 3, 4) if channels_first else (2, 4, 3)), 8, 8, device=device, dtype=dtype)
        mask = torch.rand(*((1, 1, 4) if channels_first else (1, 4, 1)), 8, 8, device=device, dtype=dtype)
        outputs = []
        for candidate in (mask, mask.expand(2, -1, -1, -1, -1).clone()):
            torch.manual_seed(5)
            aug = K.AugmentationSequential(
                K.VideoSequential(K.RandomAffine(30.0, p=1.0), data_format=data_format), data_keys=["input", "mask"]
            )
            outputs.append(aug(image, candidate)[1])

        assert outputs[0].shape == (2, *mask.shape[1:])
        assert_close(outputs[0], outputs[1])

    @pytest.mark.parametrize("nested", [False, True])
    def test_video_replay_single_mask_uses_the_video_batch_5624(self, nested, device, dtype):
        # Entry point 2 of #5624 for a video: with same_on_frame=False each child records B * T rows in
        # forward_input_shape, so a mask-only replay must repeat a single mask to the video batch B that
        # VideoSequential records, also through a nested container.
        video = torch.rand(3, 4, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(1, 4, 1, 8, 8, device=device, dtype=dtype)
        child = K.RandomAffine(30.0, p=1.0)
        aug = K.AugmentationSequential(
            K.VideoSequential(K.ImageSequential(child) if nested else child, same_on_frame=False),
            data_keys=["input", "mask"],
        )
        aug(video, mask.expand(3, -1, -1, -1, -1).clone())

        out_single = aug(mask, params=aug._params, data_keys=["mask"])
        out_full = aug(mask.expand(3, -1, -1, -1, -1).clone(), params=aug._params, data_keys=["mask"])
        assert out_single.shape == (3, 4, 1, 8, 8)
        assert_close(out_single, out_full)

    def test_replay_single_mask_follows_each_samples_own_flip_5624(self, device, dtype):
        # Entry point 2 of #5624: a mask replayed alone (no image) with params recorded for batch > 1 must
        # match an already-expanded replay, and the fixture uses a fixed batch_prob pattern so the result is
        # deterministic and independent of global RNG state.
        image = torch.rand(3, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.5), data_keys=["input", "mask"])
        aug(image, mask.expand(3, -1, -1, -1).clone())
        aug._params[0].data["batch_prob"] = torch.tensor([True, False, True], device=device, dtype=torch.bool)

        out_mask = aug(mask, params=aug._params, data_keys=["mask"])
        expected = aug(mask.expand(3, -1, -1, -1).clone(), params=aug._params, data_keys=["mask"])
        assert out_mask.shape == expected.shape
        assert_close(out_mask, expected)

    def test_replay_single_mask_equals_an_explicit_full_batch_mask_5624(self, device, dtype):
        # Entry point 2 of #5624, RandomAffine: a replayed single mask must match an already-expanded one, not
        # just avoid the grid_sampler batch-size error.
        image = torch.rand(3, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomAffine(30.0, p=1.0), data_keys=["input", "mask"])
        aug(image, mask.expand(3, -1, -1, -1).clone())

        out_single = aug(mask, params=aug._params, data_keys=["mask"])
        out_full = aug(mask.expand(3, -1, -1, -1).clone(), params=aug._params, data_keys=["mask"])
        assert out_single.shape == (3, 1, 8, 8)
        assert_close(out_single, out_full)

    def test_video_mask_batch_mismatch_raises_5624(self, device, dtype):
        # A mask batch that is neither 1 nor the video batch is rejected, as for a 4-D image (#5618).
        image = torch.rand(2, 4, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(3, 4, 1, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0), data_format="BTCHW"), data_keys=["input", "mask"]
        )

        with pytest.raises(ValueError, match="batch"):
            aug(image, mask)

    def test_video_mask_frame_count_mismatch_raises_5624(self, device, dtype):
        image = torch.rand(2, 4, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(2, 3, 1, 8, 8, device=device, dtype=dtype)  # 3 frames, the video has 4
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0), data_format="BTCHW"), data_keys=["input", "mask"]
        )
        with pytest.raises(ValueError, match="frames"):
            aug(image, mask)

    def test_replay_mask_batch_mismatch_raises_5624(self, device, dtype):
        # A replayed mask batch that is neither 1 nor the recorded batch is rejected the same way.
        image = torch.rand(3, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        aug(image, mask.expand(3, -1, -1, -1).clone())
        bad_mask = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="batch"):
            aug(bad_mask, params=aug._params, data_keys=["mask"])

    @pytest.mark.parametrize(
        "data_format,mask_shape",
        [("BTCHW", (8, 8)), ("BTCHW", (4, 8, 8)), ("BTCHW", (1, 2, 4, 1, 8, 8)), ("BCTHW", (2, 4, 8, 8))],
    )
    def test_video_ambiguous_mask_rank_raises_5624(self, data_format, mask_shape, device, dtype):
        # Next to a video a mask is 5D, or (B, T, H, W) for a BTCHW video; any other rank is ambiguous (missing
        # channel? missing batch? a plain 2D mask?), so it must raise here rather than fail later inside
        # VideoSequential's own reshape. A BCTHW video reads its frames from dim 2, which a 4D mask does not have.
        shape = (2, 4, 3, 8, 8) if data_format == "BTCHW" else (2, 3, 4, 8, 8)
        image = torch.rand(*shape, device=device, dtype=dtype)
        mask = torch.rand(*mask_shape, device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0), data_format=data_format), data_keys=["input", "mask"]
        )

        with pytest.raises(ValueError, match="5D"):
            aug(image, mask)

    @pytest.mark.parametrize("mask_batch", [1, 2])
    def test_video_bthw_mask_equals_the_5d_mask_5624(self, mask_batch, device, dtype):
        # A BTCHW video reads a (B, T, H, W) mask with one channel and repeats a single (1, T, H, W) mask like a 5D
        # one. The default same_on_frame=True also needs the batch_prob rule of #5598 for a 4D mask.
        video = torch.rand(2, 4, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(mask_batch, 4, 8, 8, device=device, dtype=dtype)
        outputs = []
        for candidate in (mask, mask.expand(2, -1, -1, -1)[:, :, None].clone()):
            torch.manual_seed(5)
            aug = K.AugmentationSequential(
                K.VideoSequential(K.RandomAffine(30.0, p=1.0), same_on_frame=False), data_keys=["input", "mask"]
            )
            outputs.append(aug(video, candidate)[1])

        assert outputs[0].shape == (2, 4, 1, 8, 8)
        assert_close(outputs[0], outputs[1])

    def test_5d_mask_without_a_video_raises_5624(self, device, dtype):
        # The mirror case: a 5D mask is only meaningful next to a video. Next to a plain 4D image it is
        # ambiguous, so it must raise here rather than fail later with a confusing shape error.
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(1, 4, 1, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])

        with pytest.raises(ValueError, match="5D"):
            aug(image, mask)

    def test_transplantation3d_replay_single_mask_uses_the_recorded_batch(self, device, dtype):
        volume = torch.rand(3, 1, 6, 8, 10, device=device, dtype=dtype)
        mask = torch.randint(0, 4, volume.shape, device=device)
        aug = K.AugmentationSequential(K.RandomTransplantation3D(p=1.0), data_keys=["input", "mask"])
        aug(volume, mask)
        params = aug._params

        single = mask[:1]
        replay = aug(single, params=params, data_keys=["mask"])
        expected = aug(single.expand_as(mask).clone(), params=params, data_keys=["mask"])
        assert replay.shape == mask.shape
        assert_close(replay, expected)

    def test_3d_augmentation_replay_mask_keeps_its_own_error_5624(self, device, dtype):
        # A 3D augmentation's own "not yet supported" mask error must still surface on replay, not the
        # video/5D-mask ValueError meant for a video (3D volumes and videos are both 5D).
        volume = torch.rand(2, 1, 4, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip3D(p=1.0), data_keys=["input", "mask"])
        aug(volume, data_keys=["input"])
        mask = torch.rand(2, 1, 4, 8, 8, device=device, dtype=dtype)

        with pytest.raises(NotImplementedError, match="3d mask"):
            aug(mask, params=aug._params, data_keys=["mask"])

    def test_call_time_data_keys_are_restored_after_forward_exception(self, device, dtype):
        image = torch.rand(1, 3, 16, 20, device=device, dtype=dtype)
        mask = torch.ones(1, 1, 16, 20, device=device, dtype=dtype)

        aug = K.AugmentationSequential(
            K.RandomThinPlateSpline(p=1.0),
            data_keys=["input"],
        )

        with pytest.raises(NotImplementedError):
            aug(image, mask, data_keys=["input", "mask"])

        assert aug.transform_op.data_keys == aug.data_keys

        # A later call without call-time data_keys must use the container defaults.
        out = aug(image)
        assert out.shape == image.shape

    def test_call_time_data_keys_are_restored_after_inverse_exception(self, device, dtype):
        image = torch.rand(1, 1, 4, 8, 8, device=device, dtype=dtype)
        class_label = torch.tensor([1], device=device)

        aug = K.AugmentationSequential(
            K.RandomHorizontalFlip3D(p=1.0),
            data_keys=["input"],
        )

        outputs = aug(image, class_label, data_keys=["input", "class"])

        with pytest.raises(NotImplementedError, match="3d inverse"):
            aug.inverse(*outputs, data_keys=["input", "class"])

        assert aug.transform_op.data_keys == aug.data_keys

        # The next keyless call must still use the container defaults.
        out = aug(image)
        assert out.shape == image.shape

    def test_call_time_data_keys_are_restored_after_successful_inverse(self, device, dtype):
        # A successful ``inverse`` with call-time keys must not leave them behind either (#5136).
        image = torch.rand(1, 3, 8, 10, device=device, dtype=dtype)
        mask = torch.ones(1, 1, 8, 10, device=device, dtype=dtype)

        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input"])

        out_image, out_mask = aug(image, mask, data_keys=["input", "mask"])
        aug.inverse(out_image, out_mask, data_keys=["input", "mask"])

        assert aug.transform_op.data_keys == aug.data_keys
        out = aug(image)
        assert out.shape == image.shape

    def test_video(self, device, dtype):
        input = torch.randn(2, 3, 5, 6, device=device, dtype=dtype)[None]
        bbox = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype).expand(
            2, 1, -1, -1
        )[None]
        points = torch.tensor([[[1.0, 1.0]]], device=device, dtype=dtype).expand(2, -1, -1)[None]
        aug_list = K.AugmentationSequential(
            K.VideoSequential(
                kornia.augmentation.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), kornia.augmentation.RandomAffine(360, p=1.0)
            ),
            data_keys=["input", "mask", "bbox", "keypoints"],
        )
        out = aug_list(input, input, bbox, points)
        assert out[0].shape == input.shape
        assert out[1].shape == input.shape
        assert out[2].shape == bbox.shape
        assert out[3].shape == points.shape

        out_inv = aug_list.inverse(*out)
        assert out_inv[0].shape == input.shape
        assert out_inv[1].shape == input.shape
        assert out_inv[2].shape == bbox.shape
        assert out_inv[3].shape == points.shape

    def test_3d_augmentations(self, device, dtype):
        input = torch.randn(2, 2, 3, 5, 6, device=device, dtype=dtype)
        aug_list = K.AugmentationSequential(
            K.RandomAffine3D(360.0, p=1.0), K.RandomHorizontalFlip3D(p=1.0), data_keys=["input"]
        )
        out = aug_list(input)
        assert out.shape == input.shape

    def test_3d_augmentation_rejects_4d_input(self, device, dtype):
        input = torch.randn(2, 3, 5, 6, device=device, dtype=dtype)
        aug_list = K.AugmentationSequential(K.RandomAffine3D(360.0, p=1.0), data_keys=["input"])

        with pytest.raises(
            RuntimeError,
            match=r"Input size must have a shape of either \(D, H, W\) or \(B, C, D, H, W\)",
        ):
            aug_list(input)

    def test_3d_augmentation_rejects_4d_input_when_replaying_params(self, device, dtype):
        input_5d = torch.randn(1, 2, 3, 5, 6, device=device, dtype=dtype)
        aug_list = K.AugmentationSequential(K.RandomAffine3D(360.0, p=1.0), data_keys=["input"])

        aug_list(input_5d)
        params = aug_list._params

        input_4d = torch.randn(2, 3, 5, 6, device=device, dtype=dtype)

        with pytest.raises(
            RuntimeError,
            match=r"Input size must have a shape of either \(D, H, W\) or \(B, C, D, H, W\)",
        ):
            aug_list(input_4d, params=params)

    def test_identity_matrix_3d(self, device, dtype):
        input = torch.rand(2, 1, 3, 4, 5, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomDepthicalFlip3D(p=1.0))

        assert aug.contains_3d_augmentation

        matrix = aug.identity_matrix(input)

        assert matrix.shape == (2, 4, 4)
        expected = torch.eye(4, device=device, dtype=dtype).expand(2, -1, -1)
        assert_close(matrix, expected)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["image_dtype"] == torch.float64),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("image_dtype", [torch.float16, torch.float32, torch.float64, torch.bfloat16])
    def test_mixed_image_bbox_dtypes(self, device, image_dtype):
        # Regression test for https://github.com/kornia/kornia/issues/3705 and #3706:
        # bbox stays in fp32 while the image uses a half/double compute dtype.
        if device.type == "cpu" and image_dtype in (torch.float16, torch.bfloat16) and torch_version_lt(2, 6, 0):
            pytest.skip("PyTorch <2.6 has no CPU Half/BFloat16 grid_sample kernel")
        torch.manual_seed(0)
        img = torch.rand(2, 3, 32, 32, device=device, dtype=image_dtype)
        bb = torch.tensor(
            [[[[4.0, 4.0], [12.0, 4.0], [12.0, 12.0], [4.0, 12.0]]]] * 2,
            device=device,
            dtype=torch.float32,
        )
        aug = K.AugmentationSequential(K.RandomAffine(degrees=10, p=1.0), data_keys=["image", "bbox"])
        out_img, out_bb = aug(img, bb)
        assert out_img.dtype == image_dtype
        assert out_bb.dtype == torch.float32
        assert out_img.shape == img.shape
        assert out_bb.shape == bb.shape

    def test_random_flips(self, device, dtype):
        inp = torch.randn(1, 3, 255, 510, device=device, dtype=dtype)
        bbox = torch.tensor([[[177, 5], [330, 5], [330, 125], [177, 125]]], device=device, dtype=dtype)

        expected_bbox_vertical_flip = torch.tensor(
            [[[177, 129], [330, 129], [330, 249], [177, 249]]], device=device, dtype=dtype
        )
        expected_bbox_horizontal_flip = torch.tensor(
            [[[179, 5], [332, 5], [332, 125], [179, 125]]], device=device, dtype=dtype
        )

        aug_ver = K.AugmentationSequential(
            K.RandomVerticalFlip(p=1.0), data_keys=["input", "bbox"], same_on_batch=False
        )

        aug_hor = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=1.0), data_keys=["image", "bbox"], same_on_batch=False
        )

        out_ver = aug_ver(inp.clone(), bbox.clone())
        out_hor = aug_hor(inp.clone(), bbox.clone())

        assert_close(out_ver[1], expected_bbox_vertical_flip)
        assert_close(out_hor[1], expected_bbox_horizontal_flip)

    def test_with_mosaic(self, device, dtype):
        width, height = 100, 100
        crop_width, crop_height = 3, 3
        input = torch.randn(3, 3, width, height, device=device, dtype=dtype)
        bbox = torch.tensor(
            [[[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 2.0, 1.0]]], device=device, dtype=dtype
        ).expand(3, -1, -1)
        aug = K.AugmentationSequential(
            K.RandomCrop((crop_width, crop_height), padding=1, cropping_mode="resample", fill=0),
            K.RandomHorizontalFlip(p=1.0),
            K.RandomMosaic(p=1.0),
            data_keys=["input", "bbox_xyxy"],
        )

        reproducibility_test((input, bbox), aug)

    @pytest.mark.parametrize("num_boxes", [1, 2])
    def test_convention_padded_random_crop_accepts_rank2_bboxes_4244(self, num_boxes, device, dtype):
        # kornia#4244: RandomCrop's padded path routed bounding boxes through Boxes.pad and
        # Boxes.unpad until #4801. A rank-2 (N, 4) bbox for a single image builds an *unbatched* Boxes
        # container, which those methods crashed on with "output with shape [1, 4] doesn't match
        # the broadcast shape [1, 1, 4]". This is the reproducer from the issue's follow-up, and it
        # is the only public route to that container: a rank-3 (B, N, 4) bbox builds a batched one,
        # which never crashed. Both box counts are covered because clamp failed differently at N=1
        # (IndexError) and N=2 (RuntimeError) on the unbatched path.
        input = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
        bbox = torch.tensor([[1.0, 1.0, 4.0, 4.0], [2.0, 2.0, 5.0, 6.0]], device=device, dtype=dtype)[:num_boxes]
        aug = K.AugmentationSequential(K.RandomCrop((6, 6), padding=1, p=1.0), data_keys=["input", "bbox_xyxy"])

        out_input, out_bbox = aug(input, bbox)

        assert out_input.shape == (1, 3, 6, 6)
        # the rank of the caller's bbox is preserved on the way out
        assert out_bbox.shape == (num_boxes, 4)
        assert torch.isfinite(out_bbox).all()

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_padded_random_crop_batched_bboxes(self, batch_size, device, dtype):
        # The batched (B, N, 4) companion of the pin above. It builds a batched Boxes container,
        # which always worked, so it passes on either side of the fix and is kept only as a guard
        # that the rank-2 repair did not disturb the batched route.
        input = torch.rand(batch_size, 3, 8, 8, device=device, dtype=dtype)
        bbox = torch.tensor([[[1.0, 1.0, 4.0, 4.0]]], device=device, dtype=dtype).expand(batch_size, -1, -1)
        aug = K.AugmentationSequential(K.RandomCrop((6, 6), padding=1, p=1.0), data_keys=["input", "bbox_xyxy"])

        out_input, out_bbox = aug(input, bbox)

        assert out_input.shape == (batch_size, 3, 6, 6)
        assert out_bbox.shape == (batch_size, 1, 4)
        assert torch.isfinite(out_bbox).all()

    @pytest.mark.parametrize("padding", [None, 2])
    def test_random_crop_accepts_unbatched_keypoints_5021(self, padding, device, dtype):
        # kornia#5021: RandomCrop routes keypoints through Keypoints.pad, with or without padding. A
        # rank-2 (N, 2) keypoints tensor for a single image builds an *unbatched* Keypoints container,
        # which pad crashed on with "output with shape [2] doesn't match the broadcast shape [1, 2]".
        # The same crop on the singleton-batch (1, N, 2) keypoints always worked and is the reference.
        input = torch.rand(1, 1, 7, 11, device=device, dtype=dtype)
        keypoints = torch.tensor([[8.0, 2.0], [3.0, 5.0]], device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomCrop((5, 9), padding=padding, p=1.0), data_keys=["input", "keypoints"])

        torch.manual_seed(0)
        _, expected = aug(input, keypoints[None])
        torch.manual_seed(0)
        out_input, out_keypoints = aug(input, keypoints)

        assert out_input.shape == (1, 1, 5, 9)
        # the rank of the caller's keypoints is preserved on the way out
        assert out_keypoints.shape == (2, 2)
        assert_close(out_keypoints, expected[0])

    def test_random_crops_and_flips(self, device, dtype):
        width, height = 100, 100
        crop_width, crop_height = 3, 3
        input = torch.randn(3, 3, width, height, device=device, dtype=dtype)
        bbox = torch.tensor(
            [[[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 2.0, 1.0]]], device=device, dtype=dtype
        ).expand(3, -1, -1)
        aug = K.AugmentationSequential(
            K.RandomCrop((crop_width, crop_height), padding=1, cropping_mode="resample", fill=0),
            K.RandomHorizontalFlip(p=1.0),
            data_keys=["input", "bbox_xyxy"],
        )

        reproducibility_test((input, bbox), aug)

        _params = aug.forward_parameters(input.shape)
        # specifying the crop locations allows us to compute by hand the expected outputs
        crop_locations = torch.tensor(
            [[1.0, 2.0], [1.0, 1.0], [2.0, 0.0]],
            device=_params[0].data["src"].device,
            dtype=_params[0].data["src"].dtype,
        )
        crops = crop_locations.expand(4, -1, -1).permute(1, 0, 2).clone()
        crops[:, 1:3, 0] += crop_width - 1
        crops[:, 2:4, 1] += crop_height - 1
        _params[0].data["src"] = crops

        # expected output bboxes after crop for specified crop locations and crop size (3,3)
        expected_out_bbox = torch.tensor(
            [
                [[1.0, 0.0, 2.0, 1.0], [0.0, -1.0, 1.0, 1.0], [0.0, -1.0, 2.0, 0.0]],
                [[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 2.0, 1.0]],
                [[0.0, 2.0, 1.0, 3.0], [-1.0, 1.0, 0.0, 3.0], [-1.0, 1.0, 1.0, 2.0]],
            ],
            device=device,
            dtype=dtype,
        )
        # horizontally flip boxes based on crop width
        xmins = expected_out_bbox[..., 0].clone()
        xmaxs = expected_out_bbox[..., 2].clone()
        expected_out_bbox[..., 0] = crop_width - xmaxs - 1
        expected_out_bbox[..., 2] = crop_width - xmins - 1

        out = aug(input, bbox, params=_params)
        assert out[1].shape == bbox.shape
        assert_close(out[1], expected_out_bbox, atol=1e-4, rtol=1e-4)

        out_inv = aug.inverse(*out)
        assert out_inv[1].shape == bbox.shape
        assert_close(out_inv[1], bbox, atol=1e-4, rtol=1e-4)

    def test_random_erasing(self, device, dtype):
        fill_value = 0.5
        # Values below the fill value, so that ``out[0] == fill_value`` marks only erased pixels: a half-precision
        # ``randn`` holds 0.5 itself in a few of these 90000 pixels. The bound is 0.25, not 0.5, because
        # half-precision torch.rand on MPS can return exactly 1.0 (#4553).
        input = 0.25 * torch.rand(3, 3, 100, 100, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomErasing(p=1.0, value=fill_value), data_keys=["image", "mask"])

        reproducibility_test((input, input), aug)

        out = aug(input, input)
        assert torch.all(out[1][out[0] == fill_value] == 0.0)

    def test_resize(self, device, dtype):
        size = 50
        input = torch.randn(3, 3, 100, 100, device=device, dtype=dtype)
        mask = torch.randn(3, 1, 100, 100, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.Resize((size, size), p=1.0), data_keys=["input", "mask"])

        reproducibility_test((input, mask), aug)

        out = aug(input, mask)
        assert out[0].shape == (3, 3, size, size)
        assert out[1].shape == (3, 1, size, size)

    def test_random_crops(self, device, dtype):
        # Test with relaxed tolerance for platform-specific numerical precision
        torch.manual_seed(233)
        input = torch.randn(3, 3, 3, 3, device=device, dtype=dtype)
        bbox = torch.tensor(
            [[[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 2.0, 1.0]]], device=device, dtype=dtype
        ).expand(3, -1, -1)
        points = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]], device=device, dtype=dtype).expand(3, -1, -1)
        aug = K.AugmentationSequential(
            K.RandomCrop((3, 3), padding=1, cropping_mode="resample", fill=0),
            K.RandomAffine((360.0, 360.0), p=1.0),
            data_keys=["input", "mask", "bbox_xyxy", "keypoints"],
            extra_args={},
        )

        reproducibility_test((input, input, bbox, points), aug)

        _params = aug.forward_parameters(input.shape)
        # specifying the crops allows us to compute by hand the expected outputs
        _params[0].data["src"] = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]],
                [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]],
                [[2.0, 0.0], [4.0, 0.0], [4.0, 2.0], [2.0, 2.0]],
            ],
            device=_params[0].data["src"].device,
            dtype=_params[0].data["src"].dtype,
        )

        expected_out_bbox = torch.tensor(
            [
                [[1.0, 0.0, 2.0, 1.0], [0.0, -1.0, 1.0, 1.0], [0.0, -1.0, 2.0, 0.0]],
                [[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 2.0, 1.0]],
                [[0.0, 2.0, 1.0, 3.0], [-1.0, 1.0, 0.0, 3.0], [-1.0, 1.0, 1.0, 2.0]],
            ],
            device=device,
            dtype=dtype,
        )
        expected_out_points = torch.tensor(
            [[[0.0, -1.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]], [[-1.0, 1.0], [0.0, 2.0]]], device=device, dtype=dtype
        )

        # The 360 degree rotation is the identity only up to rounding. That moves the bilinear image samples off the
        # nearest mask samples, and the boxes and points off their expected positions, by a few eps in every dtype:
        # over 50 seeds, up to 8 eps (float32) and 9.8 eps (float16) of the largest input for the image after the
        # inverse, and 5 eps (float32) and 4 eps (float16) of a pixel for the coordinates. The fixed tolerances leave
        # float32 room to spare; a half dtype needs the eps-scaled ones.
        if dtype in (torch.float16, torch.bfloat16):
            eps = torch.finfo(dtype).eps
            image_tol = {"atol": 16 * eps * float(input.abs().max()), "rtol": 0.0}
            box_tol = point_tol = {"atol": 8 * eps, "rtol": 0.0}
        else:
            image_tol = point_tol = {"atol": 1e-4, "rtol": 1e-4}
            box_tol = {"atol": 1e-3, "rtol": 1e-3}

        out = aug(input, input, bbox, points, params=_params)
        assert out[0].shape == (3, 3, 3, 3)
        assert_close(out[0], out[1], **image_tol)
        assert out[2].shape == bbox.shape
        assert_close(out[2], expected_out_bbox, **box_tol)
        assert out[3].shape == points.shape
        assert_close(out[3], expected_out_points, **point_tol)

        out_inv = aug.inverse(*out)
        assert out_inv[0].shape == input.shape
        assert_close(out_inv[0], out_inv[1], **image_tol)
        assert out_inv[2].shape == bbox.shape
        assert_close(out_inv[2], bbox, **box_tol)
        assert out_inv[3].shape == points.shape
        assert_close(out_inv[3], points, **point_tol)

    def test_random_resized_crop(self, device, dtype):
        size = 50
        input = torch.randn(3, 3, 100, 100, device=device, dtype=dtype)
        mask = torch.randn(3, 1, 100, 100, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomResizedCrop((size, size), p=1.0), data_keys=["input", "mask"])

        reproducibility_test((input, mask), aug)

        out = aug(input, mask)
        assert out[0].shape == (3, 3, size, size)
        assert out[1].shape == (3, 1, size, size)

    @pytest.mark.parametrize(
        "bbox",
        [
            [
                torch.tensor([[1, 5, 2, 7], [0, 3, 9, 9]]),
                torch.tensor([[1, 5, 2, 7], [0, 3, 9, 9], [0, 5, 8, 7]]),
                torch.empty((0, 4)),
            ],
            torch.empty((3, 0, 4)),
            torch.tensor([[[1, 5, 2, 7], [0, 3, 9, 9]], [[1, 5, 2, 7], [0, 3, 9, 9]], [[0, 5, 8, 7], [0, 2, 5, 5]]]),
        ],
    )
    @pytest.mark.parametrize(
        "augmentation",
        [K.RandomCrop((30, 30), padding=1, pad_if_needed=True, cropping_mode="resample", fill=0), K.Resize((30, 30))],
    )
    def test_bbox(self, bbox, augmentation, device, dtype):
        img = torch.rand((3, 3, 10, 10), device=device, dtype=dtype)
        if isinstance(bbox, list):
            for i, b in enumerate(bbox):
                bbox[i] = b.to(device=device, dtype=dtype)
        else:
            bbox = bbox.to(device=device, dtype=dtype)

        inputs = [img, bbox]

        aug = K.AugmentationSequential(augmentation, data_keys=["input", "bbox_xyxy"])

        transformed = aug(*inputs)

        assert len(transformed) == len(inputs)
        bboxes_transformed = transformed[-1]
        assert len(bboxes_transformed) == len(bbox)
        assert bboxes_transformed.__class__ == bbox.__class__
        for i in range(len(bbox)):
            assert len(bboxes_transformed[i]) == len(bbox[i])

    def test_class(self):
        img = torch.zeros((5, 1, 5, 5))
        labels = torch.randint(0, 10, size=(5, 1))
        aug = K.AugmentationSequential(K.RandomCrop((3, 3), pad_if_needed=True), data_keys=["input", "class"])

        _, out_labels = aug(img, labels)
        assert labels is out_labels

    @pytest.mark.slow
    @pytest.mark.parametrize("random_apply", [1, (2, 2), (1, 2), (2,), 10, True, False])
    def test_forward_and_inverse(self, random_apply, device, dtype):
        inp = torch.randn(1, 3, 1000, 500, device=device, dtype=dtype)
        bbox = torch.tensor([[[355, 10], [660, 10], [660, 250], [355, 250]]], device=device, dtype=dtype)
        keypoints = torch.tensor([[[465, 115], [545, 116]]], device=device, dtype=dtype)
        mask = bbox_to_mask(
            torch.tensor([[[155, 0], [900, 0], [900, 400], [155, 400]]], device=device, dtype=dtype), size=(1000, 500)
        )[:, None]
        aug = K.AugmentationSequential(
            K.ImageSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.AugmentationSequential(
                K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
                K.RandomAffine(360, p=1.0),
                K.RandomAffine(360, p=1.0),
                data_keys=["input", "mask", "bbox", "keypoints"],
            ),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
            K.RandomAffine(360, p=1.0),
            data_keys=["input", "mask", "bbox", "keypoints"],
            random_apply=random_apply,
        )
        out = aug(inp, mask, bbox, keypoints)
        assert out[0].shape == inp.shape
        assert out[1].shape == mask.shape
        assert out[2].shape == bbox.shape
        assert out[3].shape == keypoints.shape
        assert set(out[1].unique().tolist()).issubset(set(mask.unique().tolist()))

        out_inv = aug.inverse(*out)
        assert out_inv[0].shape == inp.shape
        assert out_inv[1].shape == mask.shape
        assert out_inv[2].shape == bbox.shape
        assert out_inv[3].shape == keypoints.shape
        assert set(out_inv[1].unique().tolist()).issubset(set(mask.unique().tolist()))

        if random_apply is False:
            reproducibility_test((inp, mask, bbox, keypoints), aug)

    @pytest.mark.slow
    def test_individual_forward_and_inverse(self, device, dtype):
        inp = torch.randn(1, 3, 1000, 500, device=device, dtype=dtype)
        bbox = torch.tensor([[[[355, 10], [660, 10], [660, 250], [355, 250]]]], device=device, dtype=dtype)
        keypoints = torch.tensor([[[465, 115], [545, 116]]], device=device, dtype=dtype)
        mask = bbox_to_mask(
            torch.tensor([[[155, 0], [900, 0], [900, 400], [155, 400]]], device=device, dtype=dtype), size=(1000, 500)
        )[:, None]
        crop_size = (200, 200)

        aug = K.AugmentationSequential(
            K.ImageSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.AugmentationSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.RandomAffine(360, p=1.0),
            K.RandomCrop(crop_size, padding=1, cropping_mode="resample", fill=0),
            data_keys=["input", "mask", "bbox", "keypoints"],
            extra_args={},
        )
        # NOTE: Mask data with nearest not passing reproducibility check under float64.
        reproducibility_test((inp, mask, bbox, keypoints), aug)

        out = aug(inp, mask, bbox, keypoints)
        assert out[0].shape == (*inp.shape[:2], *crop_size)
        assert out[1].shape == (*mask.shape[:2], *crop_size)
        assert out[2].shape == bbox.shape
        assert out[3].shape == keypoints.shape

        out_inv = aug.inverse(*out)
        assert out_inv[0].shape == inp.shape
        assert out_inv[1].shape == mask.shape
        assert out_inv[2].shape == bbox.shape
        assert out_inv[3].shape == keypoints.shape

        aug = K.AugmentationSequential(K.RandomAffine(360, p=1.0))
        assert aug(inp, data_keys=["input"]).shape == inp.shape
        aug = K.AugmentationSequential(K.RandomAffine(360, p=1.0))
        assert aug(inp, data_keys=["input"]).shape == inp.shape
        assert aug(mask, data_keys=["mask"], params=aug._params).shape == mask.shape

        assert aug.inverse(inp, data_keys=["input"]).shape == inp.shape
        assert aug.inverse(bbox, data_keys=["bbox"]).shape == bbox.shape
        assert aug.inverse(keypoints, data_keys=["keypoints"]).shape == keypoints.shape
        assert aug.inverse(mask, data_keys=["mask"]).shape == mask.shape

    @pytest.mark.slow
    @pytest.mark.parametrize("random_apply", [2, (1, 1), (2,), 10, True, False])
    def test_forward_and_inverse_return_transform(self, random_apply, device, dtype):
        inp = torch.randn(1, 3, 1000, 500, device=device, dtype=dtype)
        bbox = torch.tensor([[[355, 10], [660, 10], [660, 250], [355, 250]]], device=device, dtype=dtype)
        keypoints = torch.tensor([[[465, 115], [545, 116]]], device=device, dtype=dtype)
        mask = bbox_to_mask(
            torch.tensor([[[155, 0], [900, 0], [900, 400], [155, 400]]], device=device, dtype=dtype), size=(1000, 500)
        )[:, None]
        aug = K.AugmentationSequential(
            K.ImageSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.AugmentationSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
            K.RandomAffine(360, p=1.0),
            data_keys=["input", "mask", "bbox", "keypoints"],
            random_apply=random_apply,
            extra_args={},
        )
        out = aug(inp, mask, bbox, keypoints)
        assert out[0].shape == inp.shape
        assert out[1].shape == mask.shape
        assert out[2].shape == bbox.shape
        assert out[3].shape == keypoints.shape

        reproducibility_test((inp, mask, bbox, keypoints), aug)

        out_inv = aug.inverse(*out)
        assert out_inv[0].shape == inp.shape
        assert out_inv[1].shape == mask.shape
        assert out_inv[2].shape == bbox.shape
        assert out_inv[3].shape == keypoints.shape

    @pytest.mark.slow
    @pytest.mark.parametrize("random_apply", [1, (2, 2), (1, 2), (2,), 10, True, False])
    def test_inverse_and_forward_return_transform(self, random_apply, device, dtype):
        inp = torch.randn(1, 3, 1000, 500, device=device, dtype=dtype)
        bbox = torch.tensor([[[355, 10], [660, 10], [660, 250], [355, 250]]], device=device, dtype=dtype)
        bbox_2 = [
            # torch.tensor([[[355, 10], [660, 10], [660, 250], [355, 250]]], device=device, dtype=dtype),
            torch.tensor(
                [[[355, 10], [660, 10], [660, 250], [355, 250]], [[355, 10], [660, 10], [660, 250], [355, 250]]],
                device=device,
                dtype=dtype,
            )
        ]
        bbox_wh = torch.tensor([[[30, 40, 100, 100]]], device=device, dtype=dtype)
        bbox_wh_2 = [
            # torch.tensor([[30, 40, 100, 100]], device=device, dtype=dtype),
            torch.tensor([[30, 40, 100, 100], [30, 40, 100, 100]], device=device, dtype=dtype)
        ]
        keypoints = torch.tensor([[[465, 115], [545, 116]]], device=device, dtype=dtype)
        mask = bbox_to_mask(
            torch.tensor([[[155, 0], [900, 0], [900, 400], [155, 400]]], device=device, dtype=dtype), size=(1000, 500)
        )[:, None]
        aug = K.AugmentationSequential(
            K.ImageSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.AugmentationSequential(K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(360, p=1.0)),
            K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
            K.RandomAffine(360, p=1.0),
            data_keys=["input", "mask", "bbox", "keypoints", "bbox", "BBOX_XYWH", "BBOX_XYWH"],
            random_apply=random_apply,
        )
        with pytest.raises(ValueError, match=r"No parameters available for inversing"):
            aug.inverse(inp, mask, bbox, keypoints, bbox_2, bbox_wh, bbox_wh_2)

        out = aug(inp, mask, bbox, keypoints, bbox_2, bbox_wh, bbox_wh_2)
        assert out[0].shape == inp.shape
        assert out[1].shape == mask.shape
        assert out[2].shape == bbox.shape
        assert out[3].shape == keypoints.shape

        if random_apply is False:
            reproducibility_test((inp, mask, bbox, keypoints, bbox_2, bbox_wh, bbox_wh_2), aug)

    @pytest.mark.parametrize("batch_prob", [[True, True], [False, True], [False, False]])
    @pytest.mark.parametrize("box", ["bbox", "bbox_xyxy", "bbox_xywh"])
    def test_autocast(self, batch_prob, box, device, dtype):

        def mock_forward_parameters_sequential(batch_shape, cls, batch_prob):
            named_modules = cls.get_forward_sequence()
            params = []
            for name, module in named_modules:
                if isinstance(module, (K.base._AugmentationBase, K.MixAugmentationBaseV2, K.ImageSequential)):
                    with patch.object(module, "__batch_prob_generator__", return_value=batch_prob):
                        mod_param = module.forward_parameters(batch_shape)

                    param = ParamItem(name, mod_param)
                else:
                    param = ParamItem(name, None)
                batch_shape = K.container.image._get_new_batch_shape(param, batch_shape)
                params.append(param)
            return params

        tfs = (K.RandomAffine(0.5, (0.1, 0.5), (0.5, 1.5), 1.2, p=1.0), K.RandomGaussianBlur((3, 3), (0.1, 3), p=1))
        data_keys = ["input", "mask", box, "keypoints"]
        aug = K.AugmentationSequential(*tfs, data_keys=data_keys, random_apply=True)
        bs = len(batch_prob)
        imgs = torch.rand(bs, 3, 7, 4, dtype=dtype, device=device)
        if box == "bbox":
            bb = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], dtype=dtype, device=device).expand(
                bs, 1, -1, -1
            )
        else:
            bb = torch.rand(bs, 1, 4, dtype=dtype, device=device)

        msk = torch.zeros_like(imgs)
        msk[..., 3:, 2] = 1.0
        points = torch.rand(bs, 1, 2, dtype=dtype, device=device)

        to_apply = torch.tensor(batch_prob, device=device)

        fwd_params = partial(mock_forward_parameters_sequential, cls=aug, batch_prob=to_apply)
        with patch.object(aug, "forward_parameters", fwd_params):
            params = aug.forward_parameters(imgs.shape)

        with autocast_for(device, dtype):
            outputs = aug(imgs, msk, bb, points, params=params)

        assert outputs[0].dtype == dtype, "Output image dtype should match the input dtype"
        assert outputs[1].dtype == dtype, "Output mask dtype should match the input dtype"
        assert outputs[2].dtype == dtype, "Output box dtype should match the input dtype"
        assert outputs[3].dtype == dtype, "Output keypoints dtype should match the input dtype"


@pytest.mark.usefixtures("restore_torch_rng")
class TestVolumeMaskAffine(BaseTester):
    @pytest.mark.parametrize("align_corners", [False, True])
    def test_convention_affine_mask_and_replay(self, device, dtype, align_corners):
        # A shift of 3/4 voxel splits the image impulse 1:3. Its label moves one voxel to the right.
        image = torch.zeros(2, 2, 3, 4, 5, device=device, dtype=dtype)
        image[..., 1] = 1
        mask = torch.zeros(2, 1, 3, 4, 5, device=device, dtype=torch.long)
        mask[..., 1] = 257
        affine = K.RandomAffine3D(0.0, p=0.5, align_corners=align_corners)
        aug = K.AugmentationSequential(affine, data_keys=None)
        params = aug.forward_parameters(image.shape)
        params[0].data["translations"][:, 0] = 0.75
        params[0].data["batch_prob"][:] = params[0].data["batch_prob"].new_tensor([1.0, 0.0])

        expected_image = image.clone()
        expected_image[0, ..., 1:3] = image.new_tensor([0.25, 0.75])
        expected_mask = mask.clone()
        expected_mask[0, ..., 1] = 0
        expected_mask[0, ..., 2] = 257
        out, labels = aug(image, mask, params=params, data_keys=["input", "mask"])
        self.assert_close(out, expected_image)
        self.assert_close(labels, expected_mask, atol=0, rtol=0)
        assert labels.dtype == mask.dtype
        expected_matrix = torch.eye(4, device=device, dtype=dtype).repeat(2, 1, 1)
        expected_matrix[0, 0, 3] = 0.75
        self.assert_close(affine.transform_matrix, expected_matrix)
        # Another draw must not change replay. The mask can come first in a dictionary.
        aug(image, mask, data_keys=["input", "mask"])
        replay = aug({"mask": mask, "image": image}, params=params)
        self.assert_close(replay["image"], out)
        self.assert_close(replay["mask"], labels, atol=0, rtol=0)

    def test_one_image_grid_for_integer_labels(self, device, dtype):
        # The translation rounds to an exact tie in both half dtypes.
        # An independent float32 transform for the mask would move the marker differently in half precision.
        image = torch.zeros(1, 1, 3, 3, 5, device=device, dtype=dtype)
        image[..., 2] = 1
        mask = image.long() * 257
        affine = K.RandomAffine3D(0.0, resample="nearest", align_corners=True, p=1.0)
        aug = K.AugmentationSequential(affine, data_keys=["input", "mask"])
        params = aug.forward_parameters(image.shape)
        params[0].data["translations"][:, 0] = 0.5001
        with patch.object(torch.nn.functional, "affine_grid", wraps=torch.nn.functional.affine_grid) as grid:
            out, labels = aug(image, mask, params=params)
        self.assert_close(labels, out.long() * 257, atol=0, rtol=0)
        assert grid.call_count == 1

    @pytest.mark.cuda_device_assert
    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
    def test_label_precision_after_volume_cast(self, device, capfd):
        # A plain child can change the image dtype after the container's integer label check.
        class ToFloat(torch.nn.Module):
            def forward(self, image):
                return image.float()

        image = torch.ones(1, 1, 3, 3, 5, device=device, dtype=torch.float64)
        mask = torch.full_like(image, 2**24 + 2, dtype=torch.long)
        aug = K.AugmentationSequential(ToFloat(), K.RandomAffine3D(0.0, p=1.0), data_keys=["input", "mask"])
        self.assert_close(aug(image, mask)[1], mask, atol=0, rtol=0)
        with raises_value_check(device, "must be exactly representable", capfd):
            aug(image, mask - 1)

    def test_singleton_depth_and_skipped_gradient(self, device, dtype):
        # With align_corners=True, a singleton axis needs the same zero pad on the image and the mask.
        # Moving the only slice by one voxel takes the whole first sample out of the output.
        image = torch.ones(2, 1, 1, 3, 5, device=device, dtype=dtype, requires_grad=True)
        mask = torch.full_like(image, 257, dtype=torch.float32)
        aug = K.AugmentationSequential(K.RandomAffine3D(0.0, p=0.5, align_corners=True), data_keys=["input", "mask"])
        params = aug.forward_parameters(image.shape)
        params[0].data["translations"][:, 2] = 1
        params[0].data["batch_prob"][:] = params[0].data["batch_prob"].new_tensor([1.0, 0.0])
        out, labels = aug(image, mask, params=params)
        expected = torch.ones_like(image)
        expected[0] = 0
        self.assert_close(out, expected)
        self.assert_close(labels, expected.float() * 257, atol=0, rtol=0)
        self.assert_close(torch.autograd.grad(out.sum(), image)[0], expected)

    def test_empty_batch(self, device, dtype):
        image = torch.empty(0, 1, 3, 4, 5, device=device, dtype=dtype, requires_grad=True)
        mask = torch.empty_like(image, dtype=torch.bool)
        aug = K.AugmentationSequential(K.RandomAffine3D(15.0), data_keys=["input", "mask"])
        out, labels = aug(image, mask)
        assert labels.shape == mask.shape
        assert labels.dtype == mask.dtype
        assert out.shape == image.shape
        assert torch.autograd.grad(out.sum(), image)[0].shape == image.shape

    @pytest.mark.parametrize("options", [{"align_corners": True}, {"resample": Resample.BILINEAR}])
    def test_reject_conflicting_mask_options(self, device, dtype, options):
        aug = K.AugmentationSequential(
            K.RandomAffine3D(0.0, align_corners=False), data_keys=["input", "mask"], extra_args={DataKey.MASK: options}
        )
        image = torch.ones(1, 1, 3, 4, 5, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="nearest sampling"):
            aug(image, image.bool())

    @pytest.mark.parametrize("shape", [(1, 1, 3, 4, 5), (2, 1, 4, 4, 5), (2, 3, 4, 5), (2, 2, 3, 4, 5)])
    def test_reject_mismatched_mask(self, device, dtype, shape):
        aug = K.AugmentationSequential(K.RandomAffine3D(0.0, p=1.0), data_keys=["input", "mask"])
        image = torch.zeros(2, 1, 3, 4, 5, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="volume mask"):
            aug(image, torch.zeros(shape, device=device, dtype=torch.long))


class _FailingInverseCrop(K.RandomResizedCrop):
    # A crop whose image and mask inverse raises, to check what an exception inside inverse leaves behind.
    def inverse_transform(self, *args, **kwargs):
        raise NotImplementedError("inverse_transform failed")


@pytest.mark.usefixtures("restore_torch_rng")
class TestConventionAugmentationSequential(BaseTester):
    """Convention checks and pins for documented `AugmentationSequential` limitations."""

    @pytest.mark.parametrize("num_points", [0, 2])
    def test_video_keypoints_noncontiguous_and_empty(self, num_points, device, dtype):
        image = torch.arange(36, device=device, dtype=dtype).reshape(1, 1, 1, 6, 6).expand(2, 3, -1, -1, -1)
        points = torch.arange(3 * 2 * num_points * 2, device=device, dtype=dtype).reshape(3, 2, num_points, 2)
        points = (points % 6).transpose(0, 1)
        expected = points.clone()
        expected[..., 0] = 5 - expected[..., 0]
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0), data_format="BTCHW"),
            data_keys=["input", "keypoints"],
        )

        out_image, out_points = aug(image, points)
        self.assert_close(out_image, image.flip(-1))
        assert out_points.shape == points.shape
        self.assert_close(out_points, expected)
        _, restored = aug.inverse(out_image, out_points)
        self.assert_close(restored, points)

    @pytest.mark.parametrize("num_boxes", [0, 2])
    def test_video_boxes_noncontiguous_and_empty(self, num_boxes, device, dtype):
        image = torch.arange(36, device=device, dtype=dtype).reshape(1, 1, 1, 6, 6).expand(2, 3, -1, -1, -1)
        corners = torch.tensor([[1.0, 1.0], [3.0, 1.0], [3.0, 4.0], [1.0, 4.0]], device=device, dtype=dtype)
        shift = torch.arange(6, device=device, dtype=dtype).reshape(3, 2, 1, 1, 1) * 0.25
        boxes = (corners + shift).expand(3, 2, num_boxes, 4, 2).transpose(0, 1)
        expected = boxes.clone()
        expected[..., 0] = 5 - expected[..., 0]
        expected = expected[..., [1, 0, 3, 2], :]
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0), data_format="BTCHW"),
            data_keys=["input", "bbox"],
        )

        out_image, out_boxes = aug(image, boxes)
        assert out_boxes.shape == boxes.shape
        self.assert_close(out_boxes, expected)
        _, restored = aug.inverse(out_image, out_boxes)
        self.assert_close(restored, boxes)

    def test_video_boxes_inverse_with_partial_gate_5871(self, device, dtype):
        torch.manual_seed(0)
        corners = torch.tensor([[1.0, 1.0], [3.0, 1.0], [3.0, 4.0], [1.0, 4.0]], device=device, dtype=dtype)
        boxes = corners.expand(4, 3, 2, 4, 2).clone()
        aug = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=0.5), data_format="BTCHW"),
            data_keys=["input", "bbox"],
        )

        image, out_boxes = aug(torch.rand(4, 3, 1, 6, 6, device=device, dtype=dtype), boxes)
        # The gate must mix applied and skipped frames, otherwise the round-trip proves nothing.
        flipped = (out_boxes.data.view(4, 3, 2, 4, 2) - boxes).abs().sum(dim=(-1, -2, -3)) > 0
        assert bool(flipped.any()), flipped.tolist()
        assert not bool(flipped.all()), flipped.tolist()

        _, restored = aug.inverse(image, out_boxes)
        self.assert_close(restored, boxes)

    @pytest.mark.parametrize("batch_size", [2, 3])
    @pytest.mark.parametrize("keepdim,child_keepdim", [(True, False), (None, True), (False, True)])
    @pytest.mark.parametrize("mask_layout", ["BHW", "BCHW"])
    @pytest.mark.parametrize("augmentation", ["flip", "affine", "crop"])
    def test_inverse_mask_shape_5597(
        self, batch_size, keepdim, child_keepdim, mask_layout, augmentation, device, dtype
    ):
        image = torch.rand(batch_size, 3, 8, 10, device=device, dtype=dtype)
        mask = (torch.arange(batch_size * 80, device=device).reshape(batch_size, 8, 10) % 3 == 0).to(dtype)
        if mask_layout == "BCHW":
            mask = mask.unsqueeze(1)
        if augmentation == "flip":
            child = K.RandomHorizontalFlip(p=1.0, keepdim=child_keepdim)
        elif augmentation == "affine":
            child = K.RandomAffine((-60.0, 60.0), p=1.0, keepdim=child_keepdim)
        else:
            child = K.RandomCrop((5, 7), cropping_mode="resample", p=1.0, keepdim=child_keepdim)
        seq = K.AugmentationSequential(child, data_keys=["image", "mask"], keepdim=keepdim)

        out_image, out_mask = seq(image, mask)
        inv_image, inv_mask = seq.inverse(out_image, out_mask)

        expected_mask = mask.unsqueeze(1) if mask_layout == "BHW" and keepdim is False else mask
        assert inv_mask.shape == expected_mask.shape
        assert inv_mask.dtype == mask.dtype
        assert inv_mask.device == mask.device
        assert inv_image.shape == image.shape
        assert inv_image.dtype == image.dtype
        assert inv_image.device == image.device
        if augmentation == "flip":
            self.assert_close(inv_image, image, atol=0, rtol=0)
            self.assert_close(inv_mask, expected_mask, atol=0, rtol=0)
        # The established BCHW path is a reference for lossy warps; replay exactly the same parameters.
        reference_mask = out_mask.unsqueeze(1) if out_mask.ndim == 3 else out_mask
        reference_image, reference_mask = seq.inverse(out_image, reference_mask)
        self.assert_close(inv_image, reference_image, atol=0, rtol=0)
        self.assert_close(inv_mask.reshape(reference_mask.shape), reference_mask, atol=0, rtol=0)

    @pytest.mark.parametrize("batch_prob", [[True, True, True], [False, True, False], [False, False, False]])
    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64])
    def test_inverse_bhw_mask_gates_and_dtype_5597(self, batch_prob, mask_dtype, device, dtype):
        image = torch.rand(3, 2, 6, 8, device=device, dtype=dtype)
        mask = (torch.arange(3 * 48, device=device).reshape(3, 6, 8) % 3 == 0).to(mask_dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.5), data_keys=["image", "mask"], keepdim=True)
        params = seq.forward_parameters(image.shape)
        params[0].data["batch_prob"] = torch.tensor(batch_prob, device=device)

        inv_image, inv_mask = seq.inverse(*seq(image, mask, params=params))

        self.assert_close(inv_image, image, atol=0, rtol=0)
        self.assert_close(inv_mask, mask, atol=0, rtol=0)
        assert inv_mask.dtype == mask_dtype
        assert inv_mask.device == mask.device

    @pytest.mark.parametrize("shape", [(6, 8), (2, 6, 8), (1, 2, 6, 8)])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_inverse_unbatched_image_and_mask_shape_5597(self, shape, keepdim, device, dtype):
        image = torch.rand(shape, device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["image", "mask"], keepdim=keepdim)

        inv_image, inv_mask = seq.inverse(*seq(image, image.clone()))

        expected = image if keepdim else image.reshape(1, -1, 6, 8)
        self.assert_close(inv_image, expected, atol=0, rtol=0)
        self.assert_close(inv_mask, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("keepdim", [False, None])
    def test_inverse_bhw_mask_without_keepdim_5597(self, keepdim, device, dtype):
        # A (B, H, W) mask that is not a forward output (a prediction, say) is read per sample, as the forward
        # reads it, and comes back in the batch form (B, 1, H, W) when keepdim is off.
        image = torch.arange(3 * 2 * 6 * 8, device=device, dtype=dtype).reshape(3, 2, 6, 8) / 288
        mask = (torch.arange(3 * 6 * 8, device=device).reshape(3, 6, 8) % 3 == 0).to(dtype)
        seq = K.AugmentationSequential(
            K.RandomAffine((-60.0, 60.0), p=1.0), data_keys=["image", "mask"], keepdim=keepdim
        )
        out_image = seq(image, data_keys=["image"])

        _, inv_mask = seq.inverse(out_image, mask, data_keys=["image", "mask"])
        _, reference = seq.inverse(out_image, mask.unsqueeze(1), data_keys=["image", "mask"])

        assert inv_mask.shape == (3, 1, 6, 8)
        self.assert_close(inv_mask, reference, atol=0, rtol=0)

    @pytest.mark.parametrize("mask_first", [True, False])
    def test_inverse_mask_exception_preserves_next_image_5290(self, mask_first, device, dtype):
        image = torch.arange(16 * 20, device=device, dtype=dtype).reshape(1, 1, 16, 20) / 320
        mask = (image > 0.5).to(dtype)
        seq = K.AugmentationSequential(_FailingInverseCrop((12, 14), p=1.0), data_keys=["input", "mask"])
        reference = K.AugmentationSequential(_FailingInverseCrop((12, 14), p=1.0), data_keys=["input", "mask"])
        out_image, out_mask = seq(image, mask)
        params = seq._params
        original_flags = dict(seq[0].flags)
        inverse_args = (out_mask, out_image) if mask_first else (out_mask,)
        inverse_keys = ["mask", "input"] if mask_first else ["mask"]

        with pytest.raises(NotImplementedError, match="inverse_transform failed"):
            seq.inverse(*inverse_args, data_keys=inverse_keys)

        # Explicit keys keep this independent of the container's separate data_keys restoration bug.
        actual, _ = seq(image, mask, params=params, data_keys=["input", "mask"])
        expected, _ = reference(image, mask, params=params)
        self.assert_close(actual, expected, atol=0, rtol=0)
        assert seq[0].flags == original_flags

    @pytest.mark.parametrize("align_corners", [None, False, True])
    @pytest.mark.parametrize("shared_flags", [True, False])
    def test_direct_inverse_mask_exception_preserves_flags_5290(self, align_corners, shared_flags, device, dtype):
        aug = _FailingInverseCrop((4, 6), align_corners=True, p=1.0)
        mask = aug(torch.ones(1, 1, 6, 8, device=device, dtype=dtype))
        flags = aug.flags if shared_flags else dict(aug.flags)
        original_flags = dict(flags)

        with pytest.raises(NotImplementedError, match="inverse_transform failed"):
            aug.inverse_masks(mask, aug._params, flags, transform=aug.transform_matrix, align_corners=align_corners)

        assert flags["align_corners"] == original_flags["align_corners"]
        assert flags == original_flags
        assert aug.flags == original_flags

    @pytest.mark.parametrize("align_corners", [None, False, True])
    @pytest.mark.parametrize("resample", [None, Resample.BILINEAR])
    @pytest.mark.parametrize("mask_layout", ["BCHW", "BHW"])
    def test_inverse_mask_preserves_sampling_overrides_5290(self, align_corners, resample, mask_layout, device, dtype):
        aug = K.RandomAffine((17.0, 17.0), align_corners=True, p=1.0, keepdim=True)
        mask = (torch.arange(3 * 6 * 8, device=device).reshape(3, 1, 6, 8) % 3 == 0).to(dtype)
        aug(mask)
        transform = torch.linalg.inv(aug.transform_matrix.to(torch.float32)).to(dtype)
        original_flags = dict(aug.flags)
        kwargs = {"align_corners": align_corners}
        if resample is not None:
            kwargs["resample"] = resample

        input_mask = mask[:, 0] if mask_layout == "BHW" else mask
        actual = aug.inverse_masks(input_mask, aug._params, aug.flags, transform=transform, **kwargs)
        expected_flags = dict(original_flags)
        expected_flags["resample"] = Resample.NEAREST if resample is None else resample
        expected_flags["align_corners"] = True if align_corners is None else align_corners
        expected = aug.inverse_inputs(mask, aug._params, expected_flags, transform=transform)
        if mask_layout == "BHW":
            expected = expected[:, 0]

        self.assert_close(actual, expected, atol=0, rtol=0)
        if resample is None:
            assert ((actual == 0) | (actual == 1)).all()
        else:
            assert ((actual > 0) & (actual < 1)).any()
        assert aug.flags == original_flags
        assert kwargs["align_corners"] is align_corners

    def test_convention_flip_is_integer_centre_inclusive_for_every_data_key(self, device, dtype):
        # Convention pin: a horizontal flip maps column x to W - 1 - x, and a vertical flip row y to H - 1 - y,
        # for the image, the mask, keypoints and boxes alike - inclusive pixel coordinates about the integer
        # centre, the same rule `kornia.geometry.transform.hflip` / `vflip` follow.
        # H = 3, W = 4 (asymmetric); hot pixel (row 0, col 1), off both centre lines; keypoint (x=1, y=2).
        # Snippet used to generate expected: this body. hflip:
        # pixel -> (row 0, col 2), keypoint -> (2, 2), bbox_xyxy [0,0,1,1] -> [2, 0, 3, 1], bbox vertices ->
        # [[2,0],[3,0],[3,1],[2,1]]. vflip: pixel -> (row 2, col 1), keypoint -> (1, 0),
        # bbox_xyxy -> [0, 1, 1, 2]. An exclusive reading (x' = W - x) would give keypoint (3, 2) and
        # box [3, 0, 4, 1].
        img = torch.zeros(1, 1, 3, 4, device=device, dtype=dtype)
        img[0, 0, 0, 1] = 1.0
        kpts = torch.tensor([[[1.0, 2.0]]], device=device, dtype=dtype)
        boxes = torch.tensor([[[0.0, 0.0, 1.0, 1.0]]], device=device, dtype=dtype)
        vertices = torch.tensor([[[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]], device=device, dtype=dtype)
        keys = ["input", "mask", "keypoints", "bbox_xyxy", "bbox"]

        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=keys)
        out_img, out_mask, out_kpts, out_boxes, out_vertices = aug(img, img.clone(), kpts, boxes, vertices)
        expected_img = torch.zeros(1, 1, 3, 4, device=device, dtype=dtype)
        expected_img[0, 0, 0, 2] = 1.0
        self.assert_close(out_img, expected_img)
        self.assert_close(out_mask, out_img)
        self.assert_close(out_kpts, torch.tensor([[[2.0, 2.0]]], device=device, dtype=dtype))
        self.assert_close(out_boxes, torch.tensor([[[2.0, 0.0, 3.0, 1.0]]], device=device, dtype=dtype))
        self.assert_close(
            out_vertices,
            torch.tensor([[[[2.0, 0.0], [3.0, 0.0], [3.0, 1.0], [2.0, 1.0]]]], device=device, dtype=dtype),
        )

        aug = K.AugmentationSequential(K.RandomVerticalFlip(p=1.0), data_keys=keys[:-1])
        out_img, out_mask, out_kpts, out_boxes = aug(img, img.clone(), kpts, boxes)
        expected_img = torch.zeros(1, 1, 3, 4, device=device, dtype=dtype)
        expected_img[0, 0, 2, 1] = 1.0
        self.assert_close(out_img, expected_img)
        self.assert_close(out_mask, out_img)
        self.assert_close(out_kpts, torch.tensor([[[1.0, 0.0]]], device=device, dtype=dtype))
        self.assert_close(out_boxes, torch.tensor([[[0.0, 1.0, 1.0, 2.0]]], device=device, dtype=dtype))

    def test_convention_data_key_shapes_are_validated(self, device, dtype):
        # Convention pin: each data key has one accepted layout - `bbox` is (B, N, 4, 2) vertices, `bbox_xyxy`
        # is (B, N, 4) corners, `keypoints` is (B, N, 2) - and feeding one layout under the other key raises
        # `ValueError` naming the expected shape and the box mode.
        # Snippet used to generate expected: this body:
        # "Boxes shape must be (N, 4, 2) or (B, N, 4, 2) when vertices_plus mode. Got torch.Size([1, 1, 4])."
        # "Boxes shape must be (N, 4) or (B, N, 4) when xyxy_plus mode. Got torch.Size([1, 1, 4, 2])."
        # "Keypoints shape must be (N, 2) or (B, N, 2). Got torch.Size([1, 2, 3])."
        img = torch.rand(1, 1, 3, 4, device=device, dtype=dtype)
        cases = [
            ("bbox", torch.rand(1, 1, 4, device=device, dtype=dtype), "must be .N, 4, 2."),
            ("bbox_xyxy", torch.rand(1, 1, 4, 2, device=device, dtype=dtype), "must be .N, 4."),
            ("keypoints", torch.rand(1, 2, 3, device=device, dtype=dtype), "Keypoints shape must be"),
        ]
        for key, wrong, message in cases:
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", key])
            with pytest.raises(ValueError, match=message):
                aug(img, wrong)
        # the accepted layouts pass, including the degenerate N = 0 case
        for key, shape in [("bbox", (2, 0, 4, 2)), ("bbox_xyxy", (2, 0, 4)), ("keypoints", (2, 0, 2))]:
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", key])
            empty = torch.rand(*shape, device=device, dtype=dtype)
            out = aug(torch.rand(2, 1, 3, 4, device=device, dtype=dtype), empty)
            assert out[1].shape == shape
        # `mask` is the one key whose rank changes: (B, H, W) in, (B, 1, H, W) out
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        out = aug(img, torch.rand(1, 3, 4, device=device, dtype=dtype))
        assert out[1].shape == (1, 1, 3, 4)

    @pytest.mark.parametrize("label_dtype", [torch.uint8, torch.int64])
    def test_mask_list_releases_working_copies_between_samples(self, label_dtype, device, dtype, monkeypatch):
        # A ragged instance batch can be several times larger than the images. Observe
        # the promoted masks directly, independent of the device allocator and cache. The
        # precision check of int64 labels makes a promoted copy too, before any child runs.
        image = torch.arange(48, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        masks = [image[:1].to(label_dtype), image[1:].expand(1, 3, 4, 6).remainder(3).bool()]
        originals = [mask.clone() for mask in masks]
        horizontal, vertical = K.RandomHorizontalFlip(p=0.5), K.RandomVerticalFlip(p=1.0)
        seq = K.AugmentationSequential(horizontal, vertical, data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        params[0].data["batch_prob"] = torch.tensor([1.0, 0.0])

        def observe(method):
            refs = []

            def record(mask, *args, **kwargs):
                if refs:
                    assert refs[-1]() is None
                refs.append(weakref.ref(mask))
                return method(mask, *args, **kwargs)

            return record, refs

        results = []
        transform_vertical = vertical.transform_masks

        def keep_result(mask, *args, **kwargs):
            out = transform_vertical(mask, *args, **kwargs)
            results.append(weakref.ref(out))
            return out

        class ReleaseBeforePromotion(TorchFunctionMode):
            # The last child's result must be gone before the next sample is converted.
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.to and any(args[0] is mask for mask in masks) and results:
                    assert results[-1]() is None
                return func(*args, **(kwargs or {}))

        forward, forward_refs = observe(horizontal.transform_masks)
        inverse, inverse_refs = observe(vertical.inverse_masks)
        monkeypatch.setattr(horizontal, "transform_masks", forward)
        monkeypatch.setattr(vertical, "inverse_masks", inverse)
        monkeypatch.setattr(vertical, "transform_masks", keep_result)
        with ReleaseBeforePromotion():
            out_image, out = seq(image, masks, params=params)
        assert len(results) == len(masks)
        self.assert_close(horizontal._params["batch_prob"], params[0].data["batch_prob"])
        self.assert_close(out[0], masks[0].flip((-2, -1)))
        self.assert_close(out[1], masks[1].flip(-2))
        _, restored = seq.inverse(out_image, out, params=params)
        self.assert_close(horizontal._params["batch_prob"], params[0].data["batch_prob"])
        assert len(forward_refs) == len(inverse_refs) == len(masks)
        for actual, source, expected in zip(restored, masks, originals):
            self.assert_close(actual, expected)
            self.assert_close(source, expected)

    def test_mask_list_keeps_fractional_values_between_children(self, device, dtype):
        # Bilinear resizing [0, 2] to four columns gives [0, 2/3, 4/3, 2].
        # The center of the next resize is 1. Casting at the intermediate size
        # would average 0 and 1 instead, then truncate 0.5 to zero.
        image = torch.zeros(2, 1, 2, 2, device=device, dtype=dtype)
        labels = torch.tensor([[0, 2], [0, 2]], device=device, dtype=torch.uint8)
        masks = [labels[None, None], labels.expand(1, 3, 2, 2).long()]
        seq = K.AugmentationSequential(
            K.Resize((2, 4), align_corners=True),
            K.Resize((2, 3), align_corners=True),
            data_keys=["input", "mask"],
            extra_args={DataKey.MASK: {"resample": "bilinear", "align_corners": True}},
        )
        _, outputs = seq(image, masks)
        replayed = seq(masks, params=seq._params, data_keys=["mask"])
        for source, actual, replay in zip(masks, outputs, replayed):
            expected = source.new_tensor([0, 1, 2]).expand(1, source.shape[1], 2, 3)
            self.assert_close(actual, expected)
            self.assert_close(replay, expected)

    def test_mask_list_uses_each_draw_of_a_repeated_child(self, device, dtype):
        # One pixel per mask at (x, y) = (1, 1). The same child moves it twice with different draws, so the
        # later draw must not replace the matrix of the earlier one. The moves are whole pixels.
        image = torch.zeros(2, 1, 5, 6, device=device, dtype=dtype)
        masks = [torch.zeros(1, n, 5, 6, device=device, dtype=torch.uint8) for n in (1, 3)]
        for mask in masks:
            mask[..., 1, 1] = 7
        shift = K.RandomAffine(0.0, translate=(0.1, 0.1), p=1.0)
        seq = K.AugmentationSequential(shift, K.ImageSequential(shift), data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        first, second = params[0].data, params[1].data[0].data
        first["translations"] = first["translations"].new_tensor([[3.0, 0.0], [0.0, 1.0]])
        second["translations"] = second["translations"].new_tensor([[0.0, 2.0], [1.0, 0.0]])
        out_image, out = seq(image, masks, params=params)
        for mask, (x, y) in zip(out, [(4, 3), (2, 2)]):
            expected = torch.zeros_like(mask)
            expected[..., y, x] = 7
            self.assert_close(mask, expected)
        for actual, source in zip(seq.inverse(out_image, out, params=params)[1], masks):
            self.assert_close(actual, source)
        for actual, expected in zip(seq(masks, params=params, data_keys=["mask"]), out):
            self.assert_close(actual, expected)

    @pytest.mark.parametrize("same_on_batch", [False, True])
    @pytest.mark.parametrize("random_apply", [False, 2])
    @pytest.mark.parametrize("refusing", ["warp", "patches"])
    def test_mask_list_refusal_stops_before_later_children(self, refusing, random_apply, same_on_batch, device, dtype):
        # The caller can catch the refusal and go on, so a later child must not have counted the refused batch.
        image = torch.rand(2, 1, 6, 8, device=device, dtype=dtype)
        masks = [torch.zeros(1, n, 6, 8, device=device, dtype=torch.uint8) for n in (1, 3)]
        if refusing == "warp":
            child, message = K.RandomThinPlateSpline(p=1.0), "RandomThinPlateSpline does not support mask inputs"
        else:
            flip = K.RandomHorizontalFlip(p=1.0)
            child = K.PatchSequential(flip, grid_size=(2, 2), patchwise_apply=False)
            message = "PatchSequential"
        norm = torch.nn.BatchNorm2d(1).to(device, dtype)
        seq = K.AugmentationSequential(
            child, norm, data_keys=["input", "mask"], random_apply=random_apply, same_on_batch=same_on_batch
        )
        # ``random_apply`` also shuffles. Keep a draw that puts the refusing child first.
        order = [name for name, _ in seq.named_children()]
        draws = (seq.forward_parameters(image.shape) for _ in range(100))
        params = next(draw for draw in draws if [item.name for item in draw] == order)
        with pytest.raises(NotImplementedError, match=message):
            seq(image, masks, params=params)
        assert norm.num_batches_tracked.item() == 0

    def test_mask_list_passes_when_the_refusing_child_is_not_drawn(self, device, dtype):
        image = torch.rand(2, 1, 6, 8, device=device, dtype=dtype)
        masks = [torch.full((1, n, 6, 8), n, device=device, dtype=torch.uint8) for n in (1, 3)]
        norm = torch.nn.BatchNorm2d(1).to(device, dtype)
        seq = K.AugmentationSequential(
            K.RandomThinPlateSpline(p=1.0),
            norm,
            data_keys=["input", "mask"],
            random_apply=1,
            random_apply_weights=[0.0, 1.0],
        )
        _, out = seq(image, masks)
        assert norm.num_batches_tracked.item() == 1
        for actual, n in zip(out, (1, 3)):
            self.assert_close(actual, torch.full((1, n, 6, 8), n, device=device, dtype=torch.uint8))

    @pytest.mark.parametrize("label_dtype", [None, torch.uint8])
    def test_mask_list_through_intensity_children_is_a_copy(self, label_dtype, device, dtype):
        # These children leave masks alone. Writing to an output must not reach the caller's mask, also when the
        # mask already has the image's dtype.
        label_dtype = label_dtype or dtype
        image = torch.rand(2, 3, 4, 6, device=device, dtype=dtype)
        masks = [torch.full((1, n, 4, 6), n, device=device, dtype=label_dtype) for n in (1, 3)]
        normalize = K.Normalize(mean=torch.zeros(3), std=torch.ones(3)).to(device, dtype)
        seq = K.AugmentationSequential(K.RandomBrightness((0.5, 1.5), p=0.5), normalize, data_keys=["input", "mask"])
        _, out = seq(image, masks)
        for actual, mask, n in zip(out, masks, (1, 3)):
            expected = torch.full((1, n, 4, 6), n, device=device, dtype=label_dtype)
            self.assert_close(actual, expected)
            actual.zero_()
            self.assert_close(mask, expected)

    @pytest.mark.parametrize("label_dtype", [None, torch.uint8])
    def test_mask_list_keeps_the_mask_processing_of_a_custom_child(self, label_dtype, device, dtype):
        # This child mirrors every input in a hook that is not about masks, and inherits its two mask handlers.
        class Mirror(K.RandomBrightness):
            def transform_tensor(self, input, **kwargs):
                return super().transform_tensor(input, **kwargs).flip(-1)

        image = torch.rand(2, 1, 1, 3, device=device, dtype=dtype)
        row = torch.tensor([1, 2, 3], device=device, dtype=label_dtype or dtype)
        masks = [row.expand(1, n, 1, 3).clone() for n in (1, 2)]
        seq = K.AugmentationSequential(Mirror((0.9, 1.1), p=1.0), data_keys=["input", "mask"])
        _, out = seq(image, masks)
        for actual, n in zip(out, (1, 2)):
            self.assert_close(actual, row.new_tensor([3, 2, 1]).expand(1, n, 1, 3))

    @pytest.mark.parametrize("label_dtype", [None, torch.uint8])
    def test_mask_list_protects_the_caller_from_a_later_in_place_child(self, label_dtype, device, dtype):
        # ``Normalize`` leaves masks alone and has always handed the next child a tensor of its own.
        class ClearInPlace(K.IntensityAugmentationBase2D):
            def apply_transform(self, input, params, flags, transform=None):
                return input

            def apply_transform_mask(self, input, params, flags, transform=None):
                return input.zero_()

        image = torch.rand(2, 3, 4, 6, device=device, dtype=dtype)
        masks = [torch.full((1, n, 4, 6), n, device=device, dtype=label_dtype or dtype) for n in (1, 3)]
        normalize = K.Normalize(mean=torch.zeros(3), std=torch.ones(3)).to(device, dtype)
        seq = K.AugmentationSequential(normalize, ClearInPlace(p=1.0), data_keys=["input", "mask"])
        _, out = seq(image, masks)
        for actual, mask, n in zip(out, masks, (1, 3)):
            self.assert_close(actual, torch.zeros_like(mask))
            self.assert_close(mask, torch.full((1, n, 4, 6), n, device=device, dtype=label_dtype or dtype))

    def test_per_sample_mask_lists_follow_mixed_gates_4477(self, device, dtype):
        image = torch.arange(24, device=device, dtype=dtype).reshape(2, 1, 3, 4)
        masks = [image[:1].clone(), image[1:].expand(-1, 2, -1, -1).clone()]
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.5), data_keys=["input", "mask"])
        params = [
            ParamItem(
                "RandomHorizontalFlip_0",
                {"batch_prob": torch.tensor([1.0, 0.0]), "forward_input_shape": torch.tensor(image.shape)},
            )
        ]
        out_image, out_masks = seq(image, masks, params=params)
        self.assert_close(out_masks[0], out_image[:1])
        self.assert_close(out_masks[1], out_image[1:].expand(-1, 2, -1, -1))
        _, restored = seq.inverse(out_image, out_masks, params=params)
        for actual, expected in zip(restored, masks):
            self.assert_close(actual, expected)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_per_sample_mask_lists_use_own_crop_window_4477(self, cropping_mode, device, dtype):
        if cropping_mode == "resample" and not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image crop path requires grid_sample for the selected dtype.")
        image = torch.arange(16, device=device, dtype=dtype).reshape(1, 1, 4, 4).repeat(2, 1, 1, 1)
        masks = [image[:1].clone(), image[1:].expand(-1, 2, -1, -1).clone()]
        crop = K.AugmentationSequential(
            K.RandomCrop((2, 2), p=1.0, cropping_mode=cropping_mode, resample="nearest"), data_keys=["input", "mask"]
        )
        params = crop.forward_parameters(image.shape)
        params[0].data["src"] = torch.tensor(
            [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 3.0]]],
            device=device,
            dtype=dtype,
        )
        output, out_masks = crop(image, masks, params=params)
        self.assert_close(output[0], image[0, :, :2, :2])
        self.assert_close(output[1], image[1, :, 2:, 2:])
        self.assert_close(out_masks[0], output[:1])
        self.assert_close(out_masks[1], output[1:].expand(-1, 2, -1, -1))

    @pytest.mark.parametrize("nested", [False, True])
    def test_per_sample_mask_lists_warp_replay_and_inverse_4477(self, nested, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image warp path requires grid_sample for the selected dtype.")
        image = torch.arange(3 * 8 * 8, device=device, dtype=dtype).reshape(3, 1, 8, 8)
        masks = [image[i : i + 1].expand(-1, i + 1, -1, -1).clone() for i in range(3)]
        rotation = K.RandomRotation((-90.0, 90.0), p=0.5, resample="nearest")
        child = K.ImageSequential(rotation) if nested else rotation
        seq = K.AugmentationSequential(child, data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        draw = params[0].data[0].data if nested else params[0].data
        draw["degrees"] = torch.tensor([-90.0, 90.0, 90.0], device=device, dtype=dtype)
        draw["batch_prob"] = torch.tensor([1.0, 0.0, 1.0], device=device, dtype=dtype)
        output, out_masks = seq(image, masks, params=params)
        for i, mask in enumerate(out_masks):
            self.assert_close(mask, output[i : i + 1].expand(-1, i + 1, -1, -1))
        # A later image draw must not change replay or inverse of these saved params.
        seq(image, data_keys=["input"])
        replay_image, replay_masks = seq(image, masks, params=params)
        self.assert_close(replay_image, output)
        for actual, expected in zip(replay_masks, out_masks):
            self.assert_close(actual, expected)
        _, restored = seq.inverse(output, out_masks, params=params)
        for actual, expected in zip(restored, masks):
            self.assert_close(actual, expected)

    @pytest.mark.parametrize("rank", [2, 3, 4])
    @pytest.mark.parametrize("keepdim", [False, True])
    def test_per_sample_mask_list_ranks_4477(self, rank, keepdim, device, dtype):
        image = torch.arange(24, device=device, dtype=dtype).reshape(2, 1, 3, 4)
        entries = [image[i : i + 1].clone() for i in range(2)]
        if rank < 4:
            entries = [m.squeeze(0) for m in entries]
        if rank == 2:
            entries = [m.squeeze(0) for m in entries]
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"], keepdim=keepdim)
        output, masks = seq(image, entries)
        for i, mask in enumerate(masks):
            assert mask.ndim == (rank if keepdim else 4)
            self.assert_close(mask.reshape(1, 1, 3, 4), output[i : i + 1])

    @pytest.mark.parametrize("padding", [0, 1])
    def test_mask_list_crop_inverse_matches_tensor_masks_4477(self, padding, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image crop path requires grid_sample for the selected dtype.")
        image = torch.arange(2 * 6 * 8, device=device, dtype=dtype).reshape(2, 1, 6, 8)
        entries = [image[:1].clone(), image[1:].expand(-1, 2, -1, -1).clone()]
        seq = K.AugmentationSequential(
            K.RandomCrop((4, 4), padding=padding, p=1.0, cropping_mode="resample", resample="nearest"),
            data_keys=["input", "mask"],
        )
        output, masks = seq(image, entries)
        params = seq._params
        _, tensor_mask = seq(image, image.clone(), params=params)
        for i, mask in enumerate(masks):
            self.assert_close(mask, tensor_mask[i : i + 1].expand(-1, i + 1, -1, -1))
        _, inverse_list = seq.inverse(output, masks, params=params)
        _, inverse_tensor = seq.inverse(output, tensor_mask, params=params)
        for i, mask in enumerate(inverse_list):
            self.assert_close(mask, inverse_tensor[i : i + 1].expand(-1, i + 1, -1, -1))

    @pytest.mark.parametrize(
        "make_resize",
        [
            lambda: K.Resize((2, 3)),
            lambda: K.LongestMaxSize(3),
            lambda: K.RandomResizedCrop((2, 3), scale=(1.0, 1.0), ratio=(1.5, 1.5)),
        ],
        ids=["Resize", "LongestMaxSize", "RandomResizedCrop"],
    )
    def test_mask_list_resize_without_instances(self, device, dtype, make_resize):
        # Only the first image has no annotated objects. Each channel represents one instance.
        image = torch.rand(2, 3, 4, 6, device=device, dtype=dtype)
        empty = torch.empty(0, 4, 6, device=device, dtype=torch.uint8)
        expected = torch.tensor([[[0, 1, 0], [1, 1, 0]]], device=device, dtype=torch.uint8)
        annotated = expected.repeat_interleave(2, -2).repeat_interleave(2, -1)
        seq = K.AugmentationSequential(make_resize(), data_keys=["input", "mask"], keepdim=True)
        out, masks = seq(image, [empty, annotated])
        assert masks[0].shape == (0, 2, 3)
        assert masks[0].dtype == empty.dtype
        assert masks[0].device == empty.device
        self.assert_close(masks[1], expected)

        _, restored = seq.inverse(out, masks, params=seq._params)
        self.assert_close(restored[0], empty)
        self.assert_close(restored[1], annotated)

    def test_empty_mask_list_4477(self, device, dtype):
        image = torch.rand(0, 1, 4, 6, device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        output, masks = seq(image, [])
        assert output.shape == image.shape
        assert masks == []
        restored, masks = seq.inverse(output, masks)
        assert restored.shape == image.shape
        assert masks == []

    @pytest.mark.parametrize("layout", ["short", "long", "full_batch", "spatial", "rank1", "rank5"])
    def test_invalid_mask_list_layout_4477(self, layout, device, dtype):
        image = torch.rand(2, 1, 4, 6, device=device, dtype=dtype)
        entries = [image[:1].clone(), image[1:].clone()]
        if layout == "short":
            entries = entries[:1]
        elif layout == "long":
            entries.append(image[:1].clone())
        elif layout == "full_batch":
            entries = [image.clone(), image.clone()]
        elif layout == "rank1":
            entries[1] = entries[1].flatten()
        elif layout == "rank5":
            entries[1] = entries[1][None]
        else:
            entries[1] = entries[1][..., :2, :]
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        with pytest.raises(ValueError, match="Mask list"):
            seq(image, entries)

    @pytest.mark.parametrize("entry", [None, 1, "mask", [1]])
    def test_invalid_mask_list_entry_type_4477(self, entry, device, dtype):
        image = torch.rand(2, 1, 4, 6, device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        with pytest.raises(ValueError, match=r"Mask list entry 1 must be a torch\.Tensor"):
            seq(image, [image[:1].clone(), entry])

    @pytest.mark.parametrize("use_cached_params", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("layout", ["short", "long", "full_batch", "non_tensor"])
    def test_invalid_mask_list_image_less_inverse_4477(self, layout, nested, use_cached_params, device, dtype):
        image = torch.arange(48, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        flip = K.RandomHorizontalFlip(p=1.0)
        seq = K.AugmentationSequential(K.ImageSequential(flip) if nested else flip, data_keys=["input", "mask"])
        _, masks = seq(image, [image[:1].clone(), image[1:].clone()])
        params = seq._params
        if layout == "short":
            masks = masks[:1]
        elif layout == "long":
            masks.append(masks[0].clone())
        elif layout == "full_batch":
            masks = [image.clone(), image.clone()]
        else:
            masks[1] = None
        with pytest.raises(ValueError, match="Mask list"):
            seq.inverse(masks, params=None if use_cached_params else params, data_keys=["mask"])
        assert seq.transform_op.data_keys == seq.data_keys

    @pytest.mark.parametrize("use_cached_params", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("batch_size", [0, 2])
    def test_mask_list_image_less_inverse_4477(self, batch_size, nested, use_cached_params, device, dtype):
        image = torch.arange(batch_size * 24, device=device, dtype=dtype).reshape(batch_size, 1, 4, 6)
        entries = [image[i : i + 1].expand(-1, i + 1, -1, -1).clone() for i in range(batch_size)]
        flip = K.RandomHorizontalFlip(p=1.0)
        seq = K.AugmentationSequential(
            K.ImageSequential(flip) if nested else flip, K.RandomVerticalFlip(p=1.0), data_keys=["input", "mask"]
        )
        _, masks = seq(image, entries)
        params = seq._params
        if not use_cached_params:
            # Explicit parameters must win over the metadata of a later call with another batch size.
            seq(torch.zeros(3, 1, 4, 6, device=device, dtype=dtype), data_keys=["input"])
        restored = seq.inverse(masks, params=None if use_cached_params else params, data_keys=["mask"])
        assert len(restored) == batch_size
        for actual, expected in zip(restored, entries):
            self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("layout", ["short", "long", "full_batch", "non_tensor", "spatial", "rank1", "rank5"])
    def test_mask_list_beside_rank2_image_validates_before_children_4477(self, layout, device, dtype):
        image = torch.zeros(4, 6, device=device, dtype=dtype)
        masks = [image.clone()]
        if layout == "short":
            masks = []
        elif layout == "long":
            masks.append(image.clone())
        elif layout == "full_batch":
            masks = [image.expand(2, 1, 4, 6).clone()]
        elif layout == "non_tensor":
            masks = [None]
        elif layout == "spatial":
            masks = [image[:2].clone()]
        elif layout == "rank1":
            masks = [image.flatten()]
        else:
            masks = [image.reshape(1, 1, 1, 4, 6)]
        child = K.RandomHorizontalFlip(p=1.0)
        seq = K.AugmentationSequential(child, data_keys=["input", "mask"])
        with (
            patch.object(child, "forward", side_effect=AssertionError("Child must not run before validation")),
            pytest.raises(ValueError, match="Mask list"),
        ):
            seq(image, masks)

    def test_mask_list_beside_rank2_image_matches_tensor_mask_4477(self, device, dtype):
        image = torch.arange(24, device=device, dtype=dtype).reshape(4, 6)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        output, tensor_mask = seq(image, image.clone())
        list_output, masks = seq(image, [image.clone()], params=seq._params)
        self.assert_close(list_output, output)
        assert len(masks) == 1
        self.assert_close(masks[0], tensor_mask)

    def test_mask_list_nested_inverse_runs_children_in_reverse_4477(self, device, dtype):
        # A quarter turn and a flip do not commute, so the inverse order is visible.
        image = torch.arange(2 * 36, device=device, dtype=dtype).reshape(2, 1, 6, 6)
        entries = [image[:1].clone(), image[1:].expand(-1, 2, -1, -1).clone()]
        seq = K.AugmentationSequential(
            K.ImageSequential(K.RandomRotation90((1, 1), p=1.0), K.RandomHorizontalFlip(p=1.0)),
            data_keys=["input", "mask"],
        )
        output, masks = seq(image, entries)
        _, restored = seq.inverse(output, masks)
        for actual, expected in zip(restored, entries):
            self.assert_close(actual, expected)

    def test_mask_list_uses_mask_fill_for_per_channel_image_fill_4477(self, device, dtype):
        image = torch.arange(2 * 3 * 4 * 6, device=device, dtype=dtype).reshape(2, 3, 4, 6)
        mask = torch.arange(2 * 4 * 6, device=device, dtype=dtype).reshape(2, 1, 4, 6) + 1
        seq = K.AugmentationSequential(
            K.RandomCrop((4, 6), padding=2, fill=(7.0, 8.0, 9.0), p=1.0), data_keys=["input", "mask"]
        )
        _, tensor_mask = seq(image, mask)
        _, masks = seq(image, [mask[:1].clone(), mask[1:].clone()], params=seq._params)
        for i, entry in enumerate(masks):
            self.assert_close(entry, tensor_mask[i : i + 1])

    @pytest.mark.parametrize(
        ("fill_value", "mask_override", "mask_padding"),
        [
            ((0.2, 0.5, 0.9), None, 0.0),  # a per-channel image fill pads the mask with background
            ((0.2, 0.5, 0.9), 0.5, 0.5),  # unless the mask sets its own fill_value
            (0.7, None, 0.7),  # a scalar fill applies to both, as before
        ],
    )
    def test_random_affine_mask_fill_follows_the_mask_rule_6021(
        self, fill_value, mask_override, mask_padding, device, dtype
    ):
        # The mask rule read only ``flags["fill"]``; RandomAffine stores ``fill_value``, so a per-channel image
        # fill turned a one-channel mask into three channels holding the image colours.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image warp path requires grid_sample for the selected dtype.")
        image = torch.rand(2, 3, 8, 10, device=device, dtype=dtype)
        mask = torch.ones(2, 1, 8, 10, device=device, dtype=dtype)
        fill = torch.tensor(fill_value, device=device, dtype=dtype)
        extra_args = None if mask_override is None else {DataKey.MASK: {"fill_value": torch.tensor(mask_override)}}
        seq = K.AugmentationSequential(
            K.RandomAffine((30.0, 30.0), padding_mode="fill", fill_value=fill, p=1.0),
            data_keys=["input", "mask"],
            extra_args=extra_args,
        )

        out_image, out_mask = seq(image, mask)

        assert out_image.shape == image.shape
        assert out_mask.shape == mask.shape
        padding = out_mask != 1.0
        assert padding.any()
        self.assert_close(out_mask[padding], torch.full_like(out_mask[padding], mask_padding))

    @pytest.mark.parametrize("as_list", [False, True])
    def test_random_affine_mask_fill_rule_on_inverse_6021(self, as_list, device, dtype):
        # The inverse warps masks with the module's flags as well, so the rule must hold there too: a per-channel
        # image fill would turn a one-channel mask into three channels, or fail the fill_value channel check.
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image warp path requires grid_sample for the selected dtype.")
        image = torch.rand(2, 3, 8, 10, device=device, dtype=dtype)
        mask = torch.ones(2, 1, 8, 10, device=device, dtype=dtype)
        fill = torch.tensor([0.2, 0.5, 0.9], device=device, dtype=dtype)
        seq = K.AugmentationSequential(
            K.RandomAffine((30.0, 30.0), padding_mode="fill", fill_value=fill, p=1.0), data_keys=["input", "mask"]
        )

        out_image, out_mask = seq(image, list(mask) if as_list else mask)
        _, inv_mask = seq.inverse(out_image, out_mask)

        inv_mask = torch.cat(inv_mask) if as_list else inv_mask
        assert inv_mask.shape == mask.shape
        padding = inv_mask != 1.0
        assert padding.any()
        self.assert_close(inv_mask[padding], torch.zeros_like(inv_mask[padding]))

    def test_mask_list_replay_keeps_the_saved_draw_4477(self, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image warp path requires grid_sample for the selected dtype.")
        image = torch.arange(2 * 64, device=device, dtype=dtype).reshape(2, 1, 8, 8)
        entries = [image[:1].clone(), image[1:].clone()]
        seq = K.AugmentationSequential(K.RandomRotation((90.0, 90.0), p=1.0), data_keys=["input", "mask"])
        output, masks = seq(image, entries)
        params = seq._params
        assert params[0].data["forward_input_shape"].tolist() == list(image.shape)
        assert seq[0]._params["batch_prob"].shape == (2,)
        _, expected = seq.inverse(output, masks, params=params)
        assert seq[0]._params["batch_prob"].shape == (2,)
        seq(image, data_keys=["input"])  # a newer draw: the inverse below recomputes the saved matrix
        keypoints = torch.zeros(2, 1, 2, device=device, dtype=dtype)
        restored, _ = seq.inverse(masks, keypoints, params=params, data_keys=["mask", "keypoints"])
        for actual, wanted in zip(restored, expected):
            self.assert_close(actual, wanted)

    @pytest.mark.parametrize("children", [1, 2])
    def test_mask_list_as_the_only_data_key_4477(self, children, device, dtype):
        image = torch.arange(2 * 24, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        entries = [image[:1].clone(), image[1:].expand(-1, 2, -1, -1).clone()]
        modules = [K.RandomHorizontalFlip(p=1.0), K.RandomVerticalFlip(p=1.0)][:children]
        seq = K.AugmentationSequential(*modules, data_keys=["input", "mask"])
        _, masks = seq(image, entries)
        replayed = seq(entries, data_keys=["mask"], params=seq._params)
        assert isinstance(replayed, list)
        assert len(replayed) == 2
        for actual, expected in zip(replayed, masks):
            self.assert_close(actual, expected)
        restored = seq.inverse(masks, data_keys=["mask"])
        assert isinstance(restored, list)
        assert len(restored) == 2
        for actual, expected in zip(restored, entries):
            self.assert_close(actual, expected)

    def test_mask_list_inverse_without_image_validates_layout_4477(self, device, dtype):
        image = torch.rand(2, 1, 4, 6, device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        _, masks = seq(image, [image[:1].clone(), image[1:].clone()])
        keypoints = torch.zeros(2, 1, 2, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Mask list"):
            seq.inverse([*masks, masks[0]], keypoints, data_keys=["mask", "keypoints"])

    @pytest.mark.parametrize("policy_name", ["trivial", "rand", "auto"])
    def test_mask_list_under_auto_operations_matches_tensor_masks_4477(self, policy_name, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image warp path requires grid_sample for the selected dtype.")
        torch.manual_seed(0)
        image = torch.rand(2, 3, 8, 8).to(device, dtype)  # CPU draw: the policy angle below is device-independent
        mask = torch.arange(2 * 64, device=device, dtype=dtype).reshape(2, 1, 8, 8)
        if policy_name == "trivial":
            policy = K.auto.TrivialAugment(policy=[[("rotate", -30.0, 30.0)]])
        elif policy_name == "rand":
            policy = K.auto.RandAugment(1, 15, policy=[[("rotate", -30.0, 30.0)]])
        else:
            policy = K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]])
        seq = K.AugmentationSequential(policy, data_keys=["input", "mask"])
        output, tensor_mask = seq(image, mask)
        params = seq._params
        _, masks = seq(image, [mask[:1].clone(), mask[1:].clone()], params=params)
        _, restored_tensor = seq.inverse(output, tensor_mask, params=params)
        _, restored = seq.inverse(output, masks, params=params)
        assert not torch.equal(tensor_mask, mask)
        for i in range(2):
            self.assert_close(masks[i], tensor_mask[i : i + 1])
            self.assert_close(restored[i], restored_tensor[i : i + 1])

    @pytest.mark.parametrize("child", ["video", "mix", "cutmix", "mosaic", "jigsaw", "patch", "3d"])
    def test_mask_list_unsupported_children_raise_4477(self, child, device, dtype):
        image = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        entries = [torch.zeros(1, 1, 4, 4, device=device, dtype=dtype) for _ in range(2)]
        if child == "video":
            image = torch.rand(2, 2, 3, 4, 4, device=device, dtype=dtype)
            module = K.VideoSequential(K.RandomHorizontalFlip(p=1.0), data_format="BTCHW")
        elif child == "mix":
            module = K.RandomMixUpV2(p=1.0)
        elif child == "cutmix":
            module = K.RandomCutMixV2(p=1.0)
        elif child == "mosaic":
            module = K.RandomMosaic(p=1.0)
        elif child == "jigsaw":
            module = K.RandomJigsaw((2, 2), p=1.0)
        elif child == "patch":
            module = K.PatchSequential(K.RandomHorizontalFlip(p=1.0), grid_size=(2, 2), random_apply=True)
        else:
            image = torch.rand(2, 1, 2, 4, 4, device=device, dtype=dtype)
            entries = [torch.zeros(1, 1, 2, 4, 4, device=device, dtype=dtype) for _ in range(2)]
            module = K.RandomHorizontalFlip3D(p=1.0)
        seq = K.AugmentationSequential(module, data_keys=["input", "mask"])
        with pytest.raises(NotImplementedError):
            seq(image, entries)
        output = seq(image, data_keys=["input"])
        if child not in ("mix", "cutmix", "mosaic", "jigsaw"):
            with pytest.raises(NotImplementedError):
                seq.inverse(output, entries, data_keys=["input", "mask"])
        with pytest.raises(NotImplementedError):
            seq.inverse(entries, data_keys=["mask"])

    @pytest.mark.parametrize("mask_only", [False, True])
    def test_mask_list_transplantation_rejected_before_parameter_calculation_4477(self, mask_only, device, dtype):
        image = torch.arange(2 * 16, device=device, dtype=dtype).reshape(2, 1, 4, 4)
        mask = torch.zeros(2, 1, 4, 4, device=device, dtype=torch.long)
        mask[:, :, :2, :2] = 1
        seq = K.AugmentationSequential(K.RandomTransplantation(p=1.0), data_keys=["input", "mask"])
        # Tensor masks remain supported, and provide a saved draw for mask-only replay.
        output, tensor_mask = seq(image.clone(), mask.clone())
        assert output.shape == image.shape
        assert tensor_mask.shape == mask.shape
        entries = [mask[:1].clone(), mask[1:].clone()]
        args = (entries,) if mask_only else (image, entries)
        kwargs = {"params": seq._params, "data_keys": ["mask"]} if mask_only else {}
        with pytest.raises(NotImplementedError, match="RandomTransplantation does not support mask lists"):
            seq(*args, **kwargs)

    def test_mask_list_passes_through_intensity_patch_sequential_4477(self, device, dtype):
        image = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        entries = [torch.rand(1, 1, 4, 4, device=device, dtype=dtype) for _ in range(2)]
        patch = K.PatchSequential(K.RandomGaussianBlur((3, 3), (0.5, 0.5), p=1.0), grid_size=(2, 2), random_apply=True)
        seq = K.AugmentationSequential(patch, data_keys=["input", "mask"])
        output, masks = seq(image, entries)
        _, restored = seq.inverse(output, masks)
        for actual, restored_entry, expected in zip(masks, restored, entries):
            self.assert_close(actual, expected)
            self.assert_close(restored_entry, expected)

    def test_mix_augmentation_inverse_raises_4693(self, device, dtype):
        image = torch.stack([torch.full((2, 4, 6), float(i + 1), device=device, dtype=dtype) for i in range(3)])
        mask = torch.zeros(3, 4, 6, device=device, dtype=torch.long)

        for i in range(3):
            mask[i, :2, :3] = i + 1

        seq = K.AugmentationSequential(
            K.RandomTransplantation(p=1.0),
            data_keys=["input", "mask"],
        )

        torch.manual_seed(7)
        output = seq(image, mask)

        assert not torch.equal(output[0], image)

        with pytest.raises(RuntimeError, match="Inverse for RandomTransplantation is not supported"):
            seq.inverse(*output)

    def test_mix_augmentation_3d_inverse_raises_4693(self, device, dtype):
        image = torch.stack([torch.full((2, 3, 4, 5), float(i + 1), device=device, dtype=dtype) for i in range(3)])
        mask = torch.zeros(3, 3, 4, 5, device=device, dtype=torch.long)

        for i in range(3):
            mask[i, :2, :2, :3] = i + 1

        seq = K.AugmentationSequential(
            K.RandomTransplantation3D(p=1.0),
            data_keys=["input", "mask"],
        )

        torch.manual_seed(7)
        output = seq(image, mask)

        assert not torch.equal(output[0], image)

        with pytest.raises(RuntimeError, match="Inverse for RandomTransplantation3D is not supported"):
            seq.inverse(*output)

    def test_mix_children_dispatch_annotation_keys_4493(self, device, dtype):
        # #4493: the container dispatches a mix child's annotation keys to the child's own handlers: RandomMosaic
        # transforms boxes, and unsupported keys raise NotImplementedError as a direct call does.
        # A class key raises from the container.

        image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0]], [[1.0, 1.0, 3.0, 3.0]]], device=device, dtype=dtype)
        mask = torch.arange(2, device=device, dtype=dtype).reshape(2, 1, 1, 1).expand(2, 1, 16, 16).clone()
        keypoints = torch.tensor([[[1.0, 1.0]], [[2.0, 2.0]]], device=device, dtype=dtype)

        # RandomMosaic boxes are transformed inside the container.
        seq = K.AugmentationSequential(K.RandomMosaic(p=1.0), data_keys=["input", "bbox_xyxy"])
        torch.manual_seed(0)
        out_image, out_boxes = seq(image, boxes)
        assert not torch.equal(out_image, image)
        assert not torch.equal(out_boxes, boxes)
        params = seq._params[0].data
        # Replay the same draw in the frame used by the bare container key. Standalone bare keys
        # use image edges, and inclusive pickles use a different clipping rule altogether.
        mosaic = K.RandomMosaic(p=1.0, data_keys=["input", "bbox_xyxy_index"])
        expected = mosaic(image, boxes, params=params)[1]
        self.assert_close(out_boxes, expected, rtol=0, atol=0)

        # Unsupported annotation keys raise, matching a direct call (no silent passthrough).
        for factory, key, payload in (
            (lambda: K.RandomMixUpV2(p=1.0), "mask", mask),
            (lambda: K.RandomMixUpV2(p=1.0), "bbox_xyxy", boxes),
            (lambda: K.RandomMixUpV2(p=1.0), "keypoints", keypoints),
            (lambda: K.RandomMosaic(p=1.0), "mask", mask),
            (lambda: K.RandomMosaic(p=1.0), "keypoints", keypoints),
            (lambda: K.RandomCutMixV2(p=1.0), "mask", mask),
            (lambda: K.RandomJigsaw(p=1.0), "mask", mask),
        ):
            with pytest.raises(NotImplementedError):
                K.AugmentationSequential(factory(), data_keys=["input", key])(image, payload)

        with pytest.raises(NotImplementedError, match="class labels"):
            K.AugmentationSequential(K.RandomMixUpV2(p=1.0), data_keys=["input", "class"])(
                image, torch.tensor([0, 1], device=device)
            )

    def test_convention_dictionary_mask_before_image_keeps_float64_precision_4478(self):
        # Convention pin for kornia#4478: a mask is converted with this call's image dtype wherever it sits in the
        # dictionary, so these float64 values, which float32 cannot hold, come back bit for bit in both insertion
        # orders.
        image = torch.zeros(1, 1, 1, 2, dtype=torch.float64)
        mask = torch.tensor([1.0 + 2**-30, 2.0 + 2**-29], dtype=torch.float64).reshape_as(image)
        early_mask = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        image_first = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        expected = mask.flip(-1)
        early_output = early_mask({"mask": mask, "image": image})["mask"]
        assert early_output.dtype == torch.float64
        assert torch.equal(early_output, expected)
        assert torch.equal(image_first({"image": image, "mask": mask})["mask"], expected)

    @pytest.mark.parametrize("input_kind", ["pil", "path", "numpy"])
    def test_dictionary_image_accepts_pil_path_and_numpy_5852(self, input_kind, tmp_path):
        import numpy as np
        from PIL import Image as PILImage

        image = PILImage.new("RGB", (5, 4), color=(200, 100, 25))
        path = tmp_path / "image.png"
        image.save(path)
        value = {"pil": image, "path": str(path), "numpy": np.array(image)}[input_kind]

        positional = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=["input"])(value)
        dictionary = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=None)({"input": value})

        assert torch.equal(dictionary["input"], positional)

    @pytest.mark.parametrize("key", ["input", "image"])
    def test_dictionary_image_missing_path_raises_5852(self, key, tmp_path):
        # The key marks the string as an image path, so a missing file is reported as such.
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=None)
        with pytest.raises(FileNotFoundError):
            aug({key: str(tmp_path / "missing.png")})

    @pytest.mark.parametrize("mask_dtypes", [(torch.int64, torch.bool), (torch.bool, torch.int64)])
    def test_convention_each_mask_keeps_its_own_dtype_4478(self, mask_dtypes, device, dtype):
        # Convention pin for kornia#4478: each mask output comes back in the dtype of its own argument, so labels
        # 2, 3 and 5 survive next to a boolean mask. Both argument orders are covered.
        image = torch.arange(24, device=device, dtype=dtype).reshape(2, 1, 3, 4)
        labels = torch.tensor([0, 2, 3, 5], device=device).reshape(1, 1, 1, 4).expand(2, 1, 3, 4)
        first, second = (labels.to(mask_dtype) for mask_dtype in mask_dtypes)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask", "mask"])
        _, out_first, out_second = seq(image, first, second)
        assert (out_first.dtype, out_second.dtype) == mask_dtypes
        assert torch.equal(out_first, first.flip(-1))
        assert torch.equal(out_second, second.flip(-1))
        integer_output = out_first if mask_dtypes[0] == torch.int64 else out_second
        assert integer_output.unique().tolist() == [0, 2, 3, 5]  # the labels survive next to a boolean mask
        assert seq.mask_dtype == mask_dtypes[1]  # the attribute still records the last mask argument's dtype

    @pytest.mark.parametrize("mask_dtypes", [(torch.int64, torch.bool), (torch.bool, torch.int64)])
    def test_convention_each_list_mask_element_keeps_its_own_dtype_4478(self, mask_dtypes, device, dtype):
        # Convention pin for kornia#4478: a list mask comes back per element in each entry's own dtype. Both
        # element orders are covered.
        image = torch.arange(16, device=device, dtype=dtype).reshape(2, 1, 2, 4)
        labels = torch.tensor([0, 2, 3, 5], device=device).reshape(1, 1, 1, 4).expand(1, 1, 2, 4)
        entries = [labels.to(mask_dtype) for mask_dtype in mask_dtypes]
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        _, out = seq(image, entries)
        assert [m.dtype for m in out] == list(mask_dtypes)
        for out_entry, entry in zip(out, entries):
            assert torch.equal(out_entry, entry.flip(-1))
        assert seq.mask_dtype == mask_dtypes[0]  # the attribute records the first element of the last list mask

    def test_list_mask_inverse_undoes_the_forward_pass_4716(self, device, dtype):
        # kornia#4716: forward accepted a list mask and returned one, but inverse raised
        # "'list' object has no attribute 'dtype'". It now inverts element by element, and each
        # entry comes back in its own dtype, as in the forward pass (#4478).
        image = torch.arange(48, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        labels = torch.arange(24, device=device).reshape(1, 1, 4, 6).expand(2, 1, -1, -1) % 5
        masks = [labels[:1].clone(), (labels[1:] > 2)]
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        out_image, out_masks = seq(image, masks)
        restored_image, restored = seq.inverse(out_image, out_masks)
        self.assert_close(restored_image, image)
        assert isinstance(restored, list)
        assert len(restored) == 2
        assert [m.dtype for m in restored] == [torch.int64, torch.bool]
        for entry, original in zip(restored, masks):
            assert torch.equal(entry, original)

    def test_list_mask_inverse_uses_each_entrys_forward_gate_4716(self, device, dtype):
        # The forward pass gives list entry i the gate of sample i. The inverse has to
        # reuse that same gate, or a mixed-probability batch would come back half re-flipped.
        image = torch.arange(24, device=device, dtype=dtype).reshape(2, 1, 3, 4)
        masks = [image[:1].clone(), image[1:].expand(-1, 2, -1, -1).clone()]
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.5), data_keys=["input", "mask"])
        params = [
            ParamItem(
                "RandomHorizontalFlip_0",
                {"batch_prob": torch.tensor([1.0, 0.0]), "forward_input_shape": torch.tensor(image.shape)},
            )
        ]
        out_image, out_masks = seq(image, masks, params=params)
        _, restored = seq.inverse(out_image, out_masks, params=params)
        self.assert_close(restored[0], masks[0])
        self.assert_close(restored[1], masks[1])

    def test_list_mask_inverse_through_a_nested_sequential_4716(self, device, dtype):
        image = torch.arange(24, device=device, dtype=dtype).reshape(1, 1, 4, 6).repeat(2, 1, 1, 1)
        masks = [image[:1].clone(), image[1:].clone() * 2]
        seq = K.AugmentationSequential(
            K.ImageSequential(K.RandomHorizontalFlip(p=1.0), K.RandomVerticalFlip(p=1.0)),
            data_keys=["input", "mask"],
        )
        out_image, out_masks = seq(image, masks)
        self.assert_close(out_masks[0], image[:1].flip(-1).flip(-2))
        _, restored = seq.inverse(out_image, out_masks)
        for entry, original in zip(restored, masks):
            self.assert_close(entry, original)

    def test_list_mask_inverse_applies_the_inverse_matrix_4716(self, device, dtype):
        # A flip is its own inverse, so a flip round trip cannot tell the inverse matrix from the forward one.
        # A quarter turn can: applying the forward matrix again gives a half turn instead of the identity.
        image = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        labels = torch.arange(64, device=device).reshape(1, 1, 8, 8).expand(2, 1, -1, -1) % 7
        masks = [labels[:1].clone(), labels[1:] > 3]
        seq = K.AugmentationSequential(K.RandomRotation(degrees=(90.0, 90.0), p=1.0), data_keys=["input", "mask"])
        out_image, out_masks = seq(image, masks)
        assert not torch.equal(out_masks[0], labels)
        _, restored = seq.inverse(out_image, out_masks)
        assert [m.dtype for m in restored] == [torch.int64, torch.bool]
        for entry, original in zip(restored, masks):
            assert torch.equal(entry, original)

    @pytest.mark.parametrize("key", ["bbox_xyxy", "bbox_xywh"])
    @pytest.mark.parametrize("suffix", ["", "_2", "-a"])
    def test_dictionary_coordinate_box_keys_4483(self, key, suffix, device, dtype):
        image = torch.arange(20, device=device, dtype=dtype).reshape(1, 1, 4, 5)
        boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0]]], device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        output = seq({"image": image, key + suffix: boxes})
        expected = [2.0, 0.0, 4.0, 2.0] if key == "bbox_xyxy" else [3.0, 0.0, 2.0, 2.0]
        self.assert_close(output[key + suffix], torch.tensor([[expected]], device=device, dtype=dtype))
        restored = seq.inverse(output)
        self.assert_close(restored[key + suffix], boxes)

    def test_dictionary_class_alias_4483(self):
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        keys, metadata = seq._read_datakeys_from_dict(("input", "class", "class-a", "label", "label-a"))
        assert keys == [DataKey.INPUT, DataKey.LABEL, DataKey.LABEL, DataKey.LABEL, DataKey.LABEL]
        assert metadata == []

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("align_corners", [None, False, True])
    def test_resized_crop_mask_accepts_any_align_corners_4802(self, cropping_mode, align_corners, device, dtype):
        # #4802: slice mode drops `align_corners` for nearest resampling, so every override works in both modes.
        image = torch.arange(16, device=device, dtype=dtype).reshape(1, 1, 4, 4) / 16
        mask = torch.arange(16, device=device, dtype=dtype).reshape(1, 1, 4, 4).remainder(2)
        seq = K.AugmentationSequential(
            K.RandomResizedCrop((2, 2), scale=(1.0, 1.0), ratio=(1.0, 1.0), cropping_mode=cropping_mode, p=1.0),
            data_keys=["input", "mask"],
            extra_args={DataKey.MASK: {"resample": Resample.NEAREST, "align_corners": align_corners}},
        )
        out_image, out_mask = seq(image, mask)
        assert out_image.shape == out_mask.shape == (1, 1, 2, 2)
        assert set(out_mask.unique().tolist()).issubset({0.0, 1.0})

    def test_convention_masks_keep_labels_and_add_padding_fill_through_a_rotation(self, device, dtype):
        # Convention pin: masks are resampled with nearest interpolation, so a {2, 3} mask still holds those
        # labels after a 45 degree affine without intermediate values. The zero padding fill is also present,
        # and the mask dtype is preserved, `bool` included.
        # The claim is checked one parameter away from the pin's fixture: B = 2 and B = 1 both hold.
        for batch in (2, 1):
            aug = K.AugmentationSequential(K.RandomAffine(degrees=(45.0, 45.0), p=1.0), data_keys=["input", "mask"])
            mask = torch.full((batch, 1, 6, 8), 2.0, device=device, dtype=dtype)
            mask[:, :, 1:4, 2:6] = 3.0
            out_mask = aug(torch.rand(batch, 3, 6, 8, device=device, dtype=dtype), mask)[1]
            assert sorted(out_mask.unique().tolist()) == [0.0, 2.0, 3.0]
            assert out_mask.dtype == dtype
            assert (out_mask - mask).abs().max().item() == 2.0  # the rotation moved the mask
        aug = K.AugmentationSequential(K.RandomAffine(degrees=(45.0, 45.0), p=1.0), data_keys=["input", "mask"])
        bool_mask = torch.zeros(2, 1, 6, 8, device=device, dtype=torch.bool)
        bool_mask[:, :, 1:4, 2:6] = True
        assert aug(torch.rand(2, 3, 6, 8, device=device, dtype=dtype), bool_mask)[1].dtype == torch.bool

    @pytest.mark.parametrize("mask_dtype", [torch.float32, torch.int64, torch.bool])
    def test_resize_antialias_preserves_mask_labels_4479(self, mask_dtype, device, dtype):
        yy, xx = torch.meshgrid(
            torch.arange(12, device=device),
            torch.arange(16, device=device),
            indexing="ij",
        )
        blocks = ((yy // 2) + (xx // 2)) % 2

        mask = blocks.bool() if mask_dtype == torch.bool else (2 + blocks).to(mask_dtype)

        mask = mask[None, None]
        image = torch.rand(1, 3, 12, 16, device=device, dtype=dtype)

        without_antialias = K.AugmentationSequential(
            K.Resize((6, 8), antialias=False),
            data_keys=["input", "mask"],
        )
        with_antialias = K.AugmentationSequential(
            K.Resize((6, 8), antialias=True),
            data_keys=["input", "mask"],
        )

        expected_mask = without_antialias(image, mask)[1]
        out_image, out_mask = with_antialias(image, mask)
        expected_image = resize(image, (6, 8), "bilinear", align_corners=True, antialias=True)

        assert out_mask.dtype == mask_dtype
        assert torch.equal(out_mask, expected_mask)
        assert set(out_mask.unique().tolist()) == set(mask.unique().tolist())
        self.assert_close(out_image, expected_image)

    def test_resize_mask_explicit_antialias_override_4479(self, device, dtype):
        yy, xx = torch.meshgrid(
            torch.arange(12, device=device),
            torch.arange(16, device=device),
            indexing="ij",
        )
        mask = (((yy // 2) + (xx // 2)) % 2).to(dtype)[None, None]
        image = torch.rand(1, 3, 12, 16, device=device, dtype=dtype)

        aug = K.AugmentationSequential(
            K.Resize((6, 8), antialias=True),
            data_keys=["input", "mask"],
            extra_args={
                DataKey.MASK: {
                    "resample": Resample.BILINEAR,
                    "align_corners": True,
                    "antialias": True,
                }
            },
        )

        out_mask = aug(image, mask)[1]
        expected = resize(mask, (6, 8), "bilinear", align_corners=True, antialias=True)
        without_antialias = resize(mask, (6, 8), "bilinear", align_corners=True, antialias=False)

        self.assert_close(out_mask, expected)
        assert not torch.equal(out_mask, without_antialias)

    @pytest.mark.parametrize(
        ("aug", "corners", "edges"),
        [
            # x from 10 to 30 in a 64-pixel image: a flip mirrors the pixel centres, x' = 63 - x.
            (K.RandomHorizontalFlip(p=1.0), [33.0, 12.0, 53.0, 40.0], [34.0, 12.0, 54.0, 40.0]),
            # A 2x resize with align_corners=False maps pixel centres as x' = 2 x + 1/2 and edges as e' = 2 e.
            (K.Resize((128, 128), align_corners=False), [20.5, 24.5, 60.5, 80.5], [20.0, 24.0, 60.0, 80.0]),
        ],
    )
    def test_convention_box_paths_6710(self, aug, corners, edges, device, dtype):
        # Revision 4 of kornia#6710, the box [10, 12, 30, 40]: a tensor under the bare "bbox_xyxy" or "bbox" key is
        # read as plain corners and keeps its numbers, as keypoints do; a Boxes object under any key and a tensor
        # under "bbox_xywh" are exclusive and take the frame conversion. An all-zero row under the bare key still
        # passes and moves as a point.
        image = torch.rand(1, 3, 64, 64, device=device, dtype=dtype)
        xyxy = torch.tensor([[[10.0, 12.0, 30.0, 40.0], [0.0, 0.0, 0.0, 0.0]]], device=device, dtype=dtype)
        vertices = torch.tensor(
            [[[[10.0, 12.0], [30.0, 12.0], [30.0, 40.0], [10.0, 40.0]]]], device=device, dtype=dtype
        )
        xywh = torch.tensor([[[10.0, 12.0, 20.0, 28.0]]], device=device, dtype=dtype)
        keypoints = torch.tensor([[[10.0, 12.0], [30.0, 40.0]]], device=device, dtype=dtype)
        keys = ["input", "bbox_xyxy", "bbox", "bbox_xywh", "keypoints"]
        seq = K.AugmentationSequential(aug, data_keys=keys)
        _, out_xyxy, out_vertices, out_xywh, out_keypoints = seq(image, xyxy, vertices, xywh, keypoints)

        corners = torch.tensor(corners, device=device, dtype=dtype)
        edges = torch.tensor(edges, device=device, dtype=dtype)
        self.assert_close(out_xyxy[0, 0], corners, atol=0.0, rtol=0.0)
        self.assert_close(out_vertices[0, 0, 0], corners[:2], atol=0.0, rtol=0.0)
        self.assert_close(out_vertices[0, 0, 2], corners[2:], atol=0.0, rtol=0.0)
        self.assert_close(out_keypoints[0].sort(dim=0).values, corners.view(2, 2), atol=0.0, rtol=0.0)
        point = seq.transform_matrix[0, :2, 2]  # where the origin goes
        self.assert_close(out_xyxy[0, 1], point.repeat(2), atol=0.0, rtol=0.0)

        self.assert_close(out_xywh[0, 0, :2], edges[:2], atol=0.0, rtol=0.0)
        self.assert_close(out_xywh[0, 0, 2:], edges[2:] - edges[:2], atol=0.0, rtol=0.0)
        box_object = seq(image, Boxes.from_tensor(xyxy[:, :1]), data_keys=["input", "bbox_xyxy"], params=seq._params)
        self.assert_close(box_object[1].to_tensor("xyxy")[0, 0], edges, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("aug", "corners", "edges"),
        [
            # Inclusive corners x 10..30, y 12..40 in a 64-pixel frame. A flip mirrors pixel centres, x' = 63 - x, so
            # both paths cover pixels 33..53.
            (K.RandomHorizontalFlip(p=1.0), [33.0, 12.0, 53.0, 40.0], [33.0, 12.0, 54.0, 41.0]),
            # A 2x resize with align_corners=False maps pixel centres as x' = 2 x + 1/2 and edges as e' = 2 e: the
            # corners move to 20.5..60.5 and the region [10, 31) to [20, 62).
            (K.Resize((128, 128), align_corners=False), [20.5, 24.5, 60.5, 80.5], [20.0, 24.0, 62.0, 82.0]),
        ],
    )
    def test_convention_video_box_paths_6710(self, aug, corners, edges, device, dtype):
        # The video form of test_convention_box_paths_6710. A pipeline with VideoSequential takes (B, T, N, 4, 2)
        # inclusive corners under every box key. Under the bare "bbox" and "bbox_xyxy" keys they keep the legacy
        # storage and their numbers; under "bbox_xywh" they become the exclusive region [10, 31) x [12, 41) and take
        # the frame conversion, as a VideoBoxes object does.
        from kornia.geometry.boxes import VideoBoxes

        video = torch.rand(1, 2, 3, 64, 64, device=device, dtype=dtype)
        inclusive = torch.tensor([[10.0, 12.0], [30.0, 12.0], [30.0, 40.0], [10.0, 40.0]], device=device, dtype=dtype)
        inclusive = inclusive.expand(1, 2, 1, 4, 2).clone()
        seq = K.AugmentationSequential(K.VideoSequential(aug), data_keys=["input", "bbox", "bbox_xyxy", "bbox_xywh"])
        _, out_vertices, out_xyxy, out_xywh = seq(video, inclusive.clone(), inclusive.clone(), inclusive.clone())

        corners = torch.tensor(corners, device=device, dtype=dtype)
        edges = torch.tensor(edges, device=device, dtype=dtype)
        for frame in range(2):
            self.assert_close(out_vertices[0, frame, 0, 0], corners[:2], atol=0.0, rtol=0.0)
            self.assert_close(out_vertices[0, frame, 0, 2], corners[2:], atol=0.0, rtol=0.0)
            self.assert_close(out_xyxy[0, frame, 0], corners, atol=0.0, rtol=0.0)
            self.assert_close(out_xywh[0, frame, 0, :2], edges[:2], atol=0.0, rtol=0.0)
            self.assert_close(out_xywh[0, frame, 0, 2:], edges[2:] - edges[:2], atol=0.0, rtol=0.0)

        exclusive = Boxes.from_tensor(inclusive.flatten(0, 1), mode="vertices_plus").data.unflatten(0, (1, 2))
        box_object = seq(video, VideoBoxes.from_tensor(exclusive), data_keys=["input", "bbox"], params=seq._params)
        self.assert_close(box_object[1].to_tensor("xyxy")[0, :, 0], edges.expand(2, 4), atol=0.0, rtol=0.0)

    @pytest.mark.applies_to(
        dtypes=("float16", "bfloat16"), reason="only half precision rounds this one-pixel extent to zero"
    )
    def test_convention_video_bbox_xywh_rejects_rounded_zero_extent_6710(self, device, dtype):
        x = 2048 if dtype == torch.float16 else 256
        video = torch.zeros(1, 1, 1, 4, x + 16, device=device)
        corners = torch.tensor([[x, 1], [x, 1], [x, 2], [x, 2]], device=device, dtype=dtype).view(1, 1, 1, 4, 2)
        seq = K.AugmentationSequential(
            K.VideoSequential(K.RandomHorizontalFlip(p=1.0)), data_keys=["input", "bbox_xywh"]
        )
        with pytest.raises(ValueError, match="positive extent that rounds to 0"):
            seq(video, corners)

        # The inclusive centres x..x cover the pixel [x, x+1). Mirrored in a width-(x+16) frame it covers [15, 16).
        expected = torch.tensor([[[[15.0, 1.0, 1.0, 2.0]]]], device=device)
        self.assert_close(seq(video, corners.float())[1], expected, atol=0.0, rtol=0.0)
        # The bare key still moves inclusive centres directly, so the same box is representable in half precision.
        expected_legacy = torch.tensor([[[[15.0, 1.0, 15.0, 2.0]]]], device=device, dtype=dtype)
        legacy = seq(video, corners, data_keys=["input", "bbox_xyxy"], params=seq._params)[1]
        self.assert_close(legacy, expected_legacy, atol=0.0, rtol=0.0)

    def test_convention_mosaic_clamp_follows_the_key_frame_6710(self, device, dtype):
        # kornia#6710: Mosaic clamps boxes to its output window in the frame of the key. For a 20-pixel output that is
        # [0, 20] in the edge frame of a Boxes object, "bbox_xyxy_edge" and "bbox_xywh", and [-0.5, 19.5] in the
        # pixel-centre frame of "bbox_xyxy_index" and its alias, the bare "bbox_xyxy".
        image = torch.rand(2, 3, 20, 20, device=device, dtype=dtype)
        full = torch.tensor([[[0.0, 0.0, 20.0, 20.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        seq = K.AugmentationSequential(K.RandomMosaic((20, 20), p=1.0), data_keys=["input", "bbox_xyxy"])
        torch.manual_seed(0)
        bare = seq(image, full)[1]
        assert bare.amax().item() == 19.5
        box_object = seq(image, Boxes.from_tensor(full), params=seq._params)[1].to_tensor("xyxy")
        assert box_object.amax().item() == 20.0
        for key, far in (("bbox_xyxy_index", 19.5), ("bbox_xyxy_edge", 20.0)):
            key_seq = K.AugmentationSequential(K.RandomMosaic((20, 20), p=1.0), data_keys=["input", key])
            assert key_seq(image, full, params=seq._params)[1].amax().item() == far
        xywh_seq = K.AugmentationSequential(K.RandomMosaic((20, 20), p=1.0), data_keys=["input", "bbox_xywh"])
        xywh = xywh_seq(image, full, params=seq._params)[1]
        assert (xywh[..., :2] + xywh[..., 2:]).amax().item() == 20.0

    @pytest.mark.parametrize("box_dtype", [torch.float16, torch.bfloat16])
    def test_convention_mosaic_area_threshold_meets_the_float32_area_6710(self, box_dtype, device):
        # kornia#6710: min_bbox_size meets the float32 area of half-precision boxes, 49 * 51 = 2499 here, and removes
        # the box, under every key. The bare key compared the area in its own dtype until the frame-named keys: float16
        # rounded it to 2500, and bfloat16 rounded the area and the threshold to 2496, so the box survived.
        image = torch.rand(1, 3, 64, 64, device=device)
        box = torch.tensor([[[0.0, 0.0, 49.0, 51.0]]], device=device, dtype=box_dtype)
        mosaic = K.RandomMosaic((64, 64), mosaic_grid=(1, 1), start_ratio_range=(0.0, 0.0), min_bbox_size=2500, p=1.0)
        for key in ("bbox_xyxy", "bbox_xyxy_index", "bbox_xyxy_edge"):
            seq = K.AugmentationSequential(mosaic, data_keys=["input", key])
            assert not seq(image, box)[1].any()
        box_object = seq(image, Boxes.from_tensor(box), params=seq._params)[1]
        assert not box_object.to_tensor("xyxy").any()

    def test_convention_mixed_dtype_list_follows_the_box_storage_6710(self, device):
        # A list under the bare "bbox_xyxy" key keeps the legacy storage: every sample comes back in the first sample's
        # dtype, as before kornia#6710, so the float32 1.0001 rounds to 1 in float16. Under "bbox_xywh" the samples
        # are built in their promoted dtype, float32, and keep their coordinates.
        image = torch.rand(2, 3, 16, 16, device=device)
        first = torch.tensor([[1.0, 1.0, 4.0, 4.0]], device=device, dtype=torch.float16)
        second = torch.tensor([[1.0001, 2.0, 5.0, 5.0]], device=device)
        for key, dtype in (("bbox_xyxy", torch.float16), ("bbox_xywh", torch.float32)):
            seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.0), data_keys=["input", key])
            out = seq(image, [first, second])[1]
            assert [sample.dtype for sample in out] == [dtype, dtype]
            self.assert_close(out[0], first.to(dtype), atol=0.0, rtol=0.0)
            self.assert_close(out[1], second.to(dtype), atol=0.0, rtol=0.0)

    def test_convention_bare_xyxy_key_moves_corners_and_boxes_objects_take_the_edge_frame_6710(self, device, dtype):
        # Convention pin (kornia#6710): a tensor under the bare "bbox_xyxy" key keeps its numbers, the corners
        # moved by the image matrix as they are, as before the exclusive storage. A Boxes object is exclusive and
        # the pixel-centre matrix is applied in the edge frame, e' = M (e - 1/2) + 1/2.
        # Two asymmetric boxes on a 6x8 image, resized to (3, 4): M = diag(3/7, 2/5) on pixel centres.
        boxes = torch.tensor([[[0.0, 0.0, 3.0, 2.0]], [[2.0, 1.0, 5.0, 4.0]]], device=device, dtype=dtype)
        image = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.Resize((3, 4)), data_keys=["input", "bbox_xyxy"])
        out_boxes = aug(image, boxes.clone())[1]
        corners = torch.tensor(
            [[[0.0, 0.0, 9 / 7, 0.8]], [[6 / 7, 0.4, 15 / 7, 1.6]]], device=device, dtype=dtype
        )  # x * 3/7, y * 2/5
        self.assert_close(out_boxes, corners)

        out_object = aug(image, Boxes.from_tensor(boxes.clone(), mode="xyxy"), params=aug._params)[1]
        edges = torch.tensor(
            [[[2 / 7, 0.3, 11 / 7, 1.1]], [[8 / 7, 0.7, 17 / 7, 1.9]]], device=device, dtype=dtype
        )  # (x - 1/2) * 3/7 + 1/2, (y - 1/2) * 2/5 + 1/2
        self.assert_close(out_object.to_tensor("xyxy"), edges)

    def test_convention_inverse_restores_keypoints_and_loses_rotated_box_corners(self, device, dtype):
        # Convention pin: `.inverse()` restores keypoints moved by the geometric chain, while non-axis-aligned
        # rotations cannot restore tensor boxes. Forward turns both `bbox_xyxy` and vertex `bbox` formats into
        # axis-aligned enclosures, losing the original corners before inverse is called.
        torch.manual_seed(0)
        aug = K.AugmentationSequential(K.RandomAffine(degrees=(45.0, 45.0), p=1.0), data_keys=["input", "keypoints"])
        img = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        kpts = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], device=device, dtype=dtype)
        out_img, out_kpts = aug(img, kpts)
        assert (out_kpts - kpts).abs().max().item() > 1.0  # the forward really moved them
        restored = aug.inverse(out_img, out_kpts)[1]
        self.assert_close(restored, kpts)
        boxes_by_key = {
            "bbox_xyxy": torch.tensor([[[1.0, 2.0, 4.0, 5.0]]], device=device, dtype=dtype),
            "bbox": torch.tensor([[[[1.0, 2.0], [4.0, 2.0], [4.0, 5.0], [1.0, 5.0]]]], device=device, dtype=dtype),
        }
        for key, boxes in boxes_by_key.items():
            box_aug = K.AugmentationSequential(K.RandomAffine(degrees=(45.0, 45.0), p=1.0), data_keys=["input", key])
            out_img, out_boxes = box_aug(torch.rand(1, 3, 8, 8, device=device, dtype=dtype), boxes)
            restored_boxes = box_aug.inverse(out_img, out_boxes)[1]
            assert torch.isfinite(restored_boxes).all()
            if key == "bbox":
                restored_corners = restored_boxes[0, 0]
                original_corners = boxes[0, 0]
            else:
                restored_corners = Boxes.from_tensor(restored_boxes, mode="xyxy_plus").to_tensor(mode="vertices_plus")[
                    0, 0
                ]
                original_corners = Boxes.from_tensor(boxes, mode="xyxy_plus").to_tensor(mode="vertices_plus")[0, 0]
            assert (restored_corners.min(dim=0).values < original_corners.min(dim=0).values - 1).all()
            assert (restored_corners.max(dim=0).values > original_corners.max(dim=0).values + 1).all()

    @pytest.mark.parametrize("nested_first", [False, True])
    @pytest.mark.parametrize("warmed", [False, True])
    @pytest.mark.parametrize("outer_cls", [K.AugmentationSequential, K.ImageSequential])
    def test_convention_nested_container_matrix_4476(self, nested_first, warmed, outer_cls, device, dtype):
        nested = K.AugmentationSequential(K.RandomVerticalFlip(p=1.0), data_keys=["input"])
        if warmed:
            nested(torch.rand(2, 1, 8, 10, device=device, dtype=dtype))
            _ = nested.transform_matrix
        horizontal = K.RandomHorizontalFlip(p=1.0)
        children = [nested, horizontal] if nested_first else [horizontal, nested]
        outer = outer_cls(*children)
        image = torch.arange(24, device=device, dtype=dtype).reshape(1, 1, 4, 6)

        output = outer(image)
        params = outer._params
        self.assert_close(output, image.flip((-2, -1)))
        expected = torch.tensor([[[-1.0, 0.0, 5.0], [0.0, -1.0, 3.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        if outer_cls is K.AugmentationSequential:
            self.assert_close(outer.transform_matrix, expected)
        self.assert_close(outer.get_transformation_matrix(image, params=params), expected)
        self.assert_close(nested.transform_matrix[:, 1, 2], torch.tensor([3.0], device=device, dtype=dtype))
        self.assert_close(outer(image, params=params), output)
        self.assert_close(outer.inverse(output, params=params), image)

    @pytest.mark.parametrize(
        "outer_augmentation,expected_points",
        [
            (K.RandomHorizontalFlip(p=1.0), [[[4.0, 5.0]], [[3.0, 4.0]]]),
            (K.RandomRotation((90.0, 90.0), p=1.0), [[[0.0, 1.0]], [[1.0, 2.0]]]),
        ],
    )
    @pytest.mark.parametrize("nested_cls", [K.AugmentationSequential, K.ImageSequential])
    def test_nested_container_matrix_matches_keypoints_4476(
        self, outer_augmentation, expected_points, nested_cls, device, dtype
    ):
        inner = nested_cls(K.RandomVerticalFlip(p=1.0))
        nested = nested_cls(inner)
        outer = K.AugmentationSequential(outer_augmentation, nested, data_keys=["input", "keypoints"])
        image = torch.rand(2, 1, 6, 6, device=device, dtype=dtype)
        points = torch.tensor([[[1.0, 0.0]], [[2.0, 1.0]]], device=device, dtype=dtype)
        _, output_points = outer(image, points)
        homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
        matrix_points = homogeneous @ outer.transform_matrix.transpose(-2, -1)
        self.assert_close(matrix_points[..., :2], output_points)
        self.assert_close(output_points, torch.tensor(expected_points, device=device, dtype=dtype))

    @pytest.mark.parametrize("nested_first", [False, True])
    def test_convention_nested_non_rigid_container_is_skipped_4476(self, nested_first, device, dtype):
        # A nested container whose children are all non-rigid records no matrix and is skipped, in either order and
        # under the outer ``rigid`` mode too: the nested container's own ``silent`` mode skipped its children.
        image = torch.rand(1, 1, 6, 8, device=device, dtype=dtype)
        expected = torch.tensor([[[-1.0, 0.0, 7.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)

        def children():
            nested = K.AugmentationSequential(K.RandomThinPlateSpline(p=1.0))
            horizontal = K.RandomHorizontalFlip(p=1.0)
            return [nested, horizontal] if nested_first else [horizontal, nested]

        outer = K.AugmentationSequential(*children())
        outer(image)
        self.assert_close(outer.transform_matrix, expected)

        image_outer = K.ImageSequential(*children())
        image_outer(image)
        self.assert_close(image_outer.get_transformation_matrix(image, params=image_outer._params), expected)

        rigid_outer = K.AugmentationSequential(*children(), transformation_matrix_mode="rigid")
        rigid_outer(image)
        self.assert_close(rigid_outer.transform_matrix, expected)

    def test_nested_container_records_its_params_4476(self, device, dtype):
        nested = K.AugmentationSequential(K.RandomVerticalFlip(p=1.0))
        outer = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), nested)
        image = torch.rand(1, 1, 4, 6, device=device, dtype=dtype)
        output = outer(image)
        self.assert_close(nested.inverse(output), image.flip(-1))

    @pytest.mark.parametrize("nested_first", [False, True])
    @pytest.mark.parametrize("mode", ["silent", "silence"])
    def test_nested_image_sequence_matrix_4476(self, nested_first, mode, device, dtype):
        nested = K.ImageSequential(K.RandomVerticalFlip(p=1.0))
        horizontal = K.RandomHorizontalFlip(p=1.0)
        children = [nested, horizontal] if nested_first else [horizontal, nested]
        outer = K.AugmentationSequential(*children, data_keys=["input", "keypoints"], transformation_matrix_mode=mode)
        for batch, height, width in [(2, 8, 10), (1, 4, 6)]:
            image = torch.arange(batch * height * width, device=device, dtype=dtype).reshape(batch, 1, height, width)
            points = torch.tensor([[[1.0, 0.0]]], device=device, dtype=dtype).expand(batch, -1, -1)
            output, moved = outer(image, points)
            params = outer._params
            expected = torch.tensor([[[width - 2.0, height - 1.0]]], device=device, dtype=dtype).expand(batch, -1, -1)
            self.assert_close(output, image.flip((-2, -1)))
            self.assert_close(moved, expected)
            homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
            self.assert_close((homogeneous @ outer.transform_matrix.transpose(-2, -1))[..., :2], expected)
            replay = outer(image, points, params=params)
            self.assert_close(replay[0], output)
            self.assert_close(replay[1], moved)
            self.assert_close(outer.inverse(*replay, params=params)[1], points)

    @pytest.mark.parametrize("nested_container", [False, True])
    def test_repeated_nested_image_member_matrix_4476(self, nested_container, device, dtype):
        image = torch.arange(24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
        horizontal = K.RandomHorizontalFlip(p=0.5)
        child = K.AugmentationSequential(horizontal) if nested_container else horizontal
        nested = K.ImageSequential(child, random_apply=2)
        outer = K.AugmentationSequential(nested)
        first = horizontal.forward_parameters(image.shape)
        first["batch_prob"].fill_(1.0)
        second = horizontal.forward_parameters(image.shape)
        second["batch_prob"].zero_()
        calls = [
            ParamItem("AugmentationSequential_0", [ParamItem("RandomHorizontalFlip_0", p)])
            if nested_container
            else ParamItem("RandomHorizontalFlip_0", p)
            for p in (first, second)
        ]
        params = [ParamItem("ImageSequential_0", calls)]
        output = outer(image, params=params)
        self.assert_close(output, image.flip(-1))
        expected = torch.tensor([[[-1.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        self.assert_close(outer.transform_matrix, expected)
        self.assert_close(outer(image, params=params), output)
        self.assert_close(outer.transform_matrix, expected)

    @pytest.mark.parametrize("repeated_plain", [False, True])
    @pytest.mark.parametrize("override", [False, True])
    def test_repeated_nested_subclass_matrix_4476(self, repeated_plain, override, device, dtype):
        class CustomSequential(K.AugmentationSequential):
            def transform_inputs(self, input, params, extra_args=None):
                output = super().transform_inputs(input, params, extra_args)
                if override:
                    vertical = input.new_tensor([[[1.0, 0.0, 0.0], [0.0, -1.0, 3.0], [0.0, 0.0, 1.0]]])
                    self._transform_matrix = vertical @ self.transform_matrix
                    output = output.flip(-2)
                return output

        image = torch.arange(24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
        horizontal = K.RandomHorizontalFlip(p=0.5)
        child = CustomSequential(horizontal)
        nested = K.ImageSequential(child, random_apply=2)
        if repeated_plain:
            nested = K.ImageSequential(K.ImageSequential(child), random_apply=2)
        outer = K.AugmentationSequential(nested)
        first = horizontal.forward_parameters(image.shape)
        first["batch_prob"].fill_(1.0)
        second = horizontal.forward_parameters(image.shape)
        second["batch_prob"].zero_()
        for draws in ((first, second), (second, first)):
            calls = [ParamItem("CustomSequential_0", [ParamItem("RandomHorizontalFlip_0", p)]) for p in draws]
            if repeated_plain:
                calls = [ParamItem("ImageSequential_0", [call]) for call in calls]
            params = [ParamItem("ImageSequential_0", calls)]
            expected = image.new_tensor([[[-1.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
            for _ in range(2):
                rng = torch.get_rng_state()
                self.assert_close(outer(image, params=params), image.flip(-1))
                self.assert_close(outer.transform_matrix, expected)
                self.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_nested_image_annotation_only_replay_4476(self, device, dtype):
        horizontal = K.RandomHorizontalFlip(p=1.0)
        outer = K.AugmentationSequential(K.ImageSequential(horizontal))
        draw = horizontal.forward_parameters(torch.Size((1, 1, 4, 6)))
        params = [ParamItem("ImageSequential_0", [ParamItem("RandomHorizontalFlip_0", draw)])]
        points = torch.tensor([[[1.0, 0.0]]], device=device, dtype=dtype)
        expected = points.new_tensor([[[-1.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
        for _ in range(2):
            self.assert_close(outer(points, params=params, data_keys=["keypoints"]), points.new_tensor([[[4.0, 0.0]]]))
            self.assert_close(outer.transform_matrix, expected)

    @pytest.mark.parametrize("mode", ["silent", "skip"])
    def test_nested_image_sequence_modes_4476(self, mode, device, dtype):
        nested = K.ImageSequential(K.RandomVerticalFlip(p=1.0), K.RandomThinPlateSpline(p=0.0))
        outer = K.AugmentationSequential(nested, K.RandomHorizontalFlip(p=1.0), transformation_matrix_mode=mode)
        image = torch.arange(24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
        self.assert_close(outer(image), image.flip((-2, -1)))
        if mode == "skip":
            assert outer.transform_matrix is None
        else:
            expected = torch.tensor([[[-1.0, 0.0, 5.0], [0.0, -1.0, 3.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
            self.assert_close(outer.transform_matrix, expected)

    def test_nested_image_sequence_keeps_mix_labels_4476(self, device, dtype):
        outer = K.AugmentationSequential(K.ImageSequential(K.RandomMixUpV2(p=1.0)), data_keys=["input", "class"])
        image = torch.rand(2, 1, 4, 6, device=device, dtype=dtype)
        labels = torch.tensor([0, 1], device=device)
        _, result = outer(image, labels)
        self.assert_close(result, labels, rtol=0, atol=0)

    def test_nested_image_sequence_keeps_inner_skip_mode_4476(self, device, dtype):
        nested = K.ImageSequential(
            K.AugmentationSequential(K.RandomVerticalFlip(p=1.0), transformation_matrix_mode="skip"),
            K.RandomHorizontalFlip(p=1.0),
        )
        outer = K.AugmentationSequential(nested)
        image = torch.rand(1, 1, 4, 6, device=device, dtype=dtype)
        self.assert_close(outer(image), image.flip((-2, -1)))
        expected = torch.tensor([[[-1.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        self.assert_close(outer.transform_matrix, expected)
        # An annotation-only replay reads the matrix from the parameters and keeps the inner skip mode too.
        points = torch.tensor([[[1.0, 0.0]]], device=device, dtype=dtype)
        self.assert_close(
            outer(points, params=outer._params, data_keys=["keypoints"]), points.new_tensor([[[4.0, 3.0]]])
        )
        self.assert_close(outer.transform_matrix, expected)

    def test_nested_image_sequence_3d_matrix_4476(self, device, dtype):
        outer = K.AugmentationSequential(
            K.RandomVerticalFlip3D(p=1.0), K.ImageSequential(K.RandomHorizontalFlip3D(p=1.0))
        )
        image = torch.rand(1, 1, 3, 4, 6, device=device, dtype=dtype)
        self.assert_close(outer(image), image.flip((-2, -1)))
        expected = torch.tensor(
            [[[-1.0, 0.0, 0.0, 5.0], [0.0, -1.0, 0.0, 3.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(outer.transform_matrix, expected)

    def test_repeated_nested_resize_keeps_input_overrides_4476(self, device, dtype):
        nested = K.ImageSequential(K.Resize((4, 6)), random_apply=2)
        outer = K.AugmentationSequential(nested, extra_args={DataKey.INPUT: {"align_corners": False}})
        image = torch.rand(1, 1, 8, 10, device=device, dtype=dtype)
        outer(image)
        expected = torch.tensor([[[0.6, 0.0, -0.2], [0.0, 0.5, -0.25], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        self.assert_close(outer.transform_matrix, expected)

    def test_convention_nested_rigid_container_checks_its_children_4476(self, device, dtype):
        # A nested container records its matrix in its own mode, so ``rigid`` rejects a non-rigid child as a direct
        # call does.
        nested = K.AugmentationSequential(K.RandomThinPlateSpline(p=1.0), transformation_matrix_mode="rigid")
        outer = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), nested)
        with pytest.raises(RuntimeError, match="under `rigid` computation mode"):
            outer(torch.rand(1, 1, 6, 8, device=device, dtype=dtype))

    def _assert_matrix_moves_points_7088(self, outer, points, output_points):
        homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
        matrix_points = (homogeneous @ outer.transform_matrix.transpose(-2, -1))[..., :2]
        # The keypoints and the matrix round differently, by a few eps of the largest coordinate (40 px): up to
        # 1.1e-5 px in float32 over 200 seeds of these setups, and 1.3 eps in float16 and bfloat16 over 30 seeds.
        # The default float32 tolerance is 1e-5 for a coordinate near zero, where the gap reached 8.6e-6 px.
        if points.dtype in (torch.float16, torch.bfloat16):
            tol = {"atol": 4 * torch.finfo(points.dtype).eps * 40, "rtol": 0.0}
        else:
            tol = {"atol": 1e-4, "rtol": 1e-4}
        self.assert_close(matrix_points, output_points, **tol)

    @pytest.mark.parametrize(
        "make_policy",
        [K.auto.AutoAugment, partial(K.auto.RandAugment, 2, 10), K.auto.TrivialAugment],
        ids=["AutoAugment", "RandAugment", "TrivialAugment"],
    )
    @pytest.mark.parametrize("wrap", [False, True])
    def test_policy_matrix_matches_keypoints_7088(self, make_policy, wrap, device, dtype):
        # The default policies record the matrix of the operations they ran. The chained matrix has to move the
        # keypoints as the pipeline does, both for a direct policy child and for one inside a plain ImageSequential.
        policy = make_policy()
        child = K.ImageSequential(policy) if wrap else policy
        outer = K.AugmentationSequential(child, K.RandomHorizontalFlip(p=1.0), data_keys=["input", "keypoints"])
        torch.manual_seed(0)
        image = torch.rand(4, 3, 32, 40, device=device, dtype=dtype)
        points = torch.rand(4, 10, 2, device=device, dtype=dtype) * image.new_tensor([39.0, 31.0])
        for _ in range(8):
            _, output_points = outer(image, points)
            self._assert_matrix_moves_points_7088(outer, points, output_points)

    def test_repeated_policy_matrix_7088(self, device, dtype):
        # ``random_apply`` can run the same policy instance several times in one call. Each run replaces the policy's
        # matrix, so the container has to keep the matrix of every run, not read the last one for all of them.
        policy = K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]])
        nested = K.ImageSequential(policy, random_apply=(3, 3))
        outer = K.AugmentationSequential(nested, data_keys=["input", "keypoints"])
        image = torch.rand(2, 1, 32, 40, device=device, dtype=dtype)
        points = torch.tensor([[[5.0, 6.0], [20.0, 16.0], [35.0, 28.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        torch.manual_seed(0)
        for _ in range(4):
            _, output_points = outer(image, points)
            self._assert_matrix_moves_points_7088(outer, points, output_points)

    def test_convention_policy_child_in_rigid_mode_7088(self, device, dtype):
        # A policy can run a step without a matrix, such as an elastic warp, so ``rigid`` mode keeps rejecting a
        # policy child; only ``silent`` mode reads the matrix it records.
        outer = K.AugmentationSequential(
            K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]]),
            K.RandomHorizontalFlip(p=1.0),
            transformation_matrix_mode="rigid",
        )
        with pytest.raises(RuntimeError, match="under `rigid` computation mode"):
            outer(torch.rand(1, 1, 32, 40, device=device, dtype=dtype))

    @pytest.mark.parametrize("elastic_p", [0.0, 1.0])
    @pytest.mark.parametrize("elastic_first", [False, True])
    @pytest.mark.parametrize("wrap", [False, True])
    def test_policy_step_without_a_matrix_7088(self, elastic_p, elastic_first, wrap, device, dtype):
        # An elastic warp has no matrix, so a policy with such a step has none either. The container reads the
        # policy's matrix on every image call: it has to come back as ``None`` and be skipped, as a direct non-rigid
        # child is. With the elastic step last, chaining its ``None`` raised; with it first, the flip alone was
        # reported. The rule does not look at the gate, which is a traced value under ``torch.compile``: the policy
        # has no matrix also when the elastic step did not run.
        steps = [K.RandomHorizontalFlip(p=1.0), K.RandomElasticTransform(p=elastic_p)]
        if elastic_first:
            steps.reverse()
        policy = K.auto.operations.PolicySequential(*(K.auto.operations.OperationBase(step) for step in steps))
        outer = K.AugmentationSequential(K.ImageSequential(policy) if wrap else policy)
        image = torch.rand(1, 1, 8, 10, device=device, dtype=dtype)
        assert outer(image).shape == image.shape
        assert policy.transform_matrix is None
        assert outer.transform_matrix is None

    @pytest.mark.parametrize("other_batch", [2, 3])
    @pytest.mark.parametrize(
        "layout",
        [
            "direct",
            "sequence",
            "nested",
            "nested_sequence",
            "sequence_nested",
            "nested_pair",
            "nested_twice",
            "subclass",
        ],
    )
    def test_policy_left_out_of_annotation_replay_7088(self, layout, other_batch, device, dtype):
        # A replay with no image runs no image through a policy, so the matrix the policy holds then is the one of
        # its last image call: another draw, possibly of another batch size. Chained with the flip rebuilt from the
        # saved parameters, it raised for a different batch size and reported the other draw's rotation for an equal
        # one. The replay leaves the policy out at any depth, as it did before policies became matrix sources.
        class CustomSequential(K.AugmentationSequential):
            pass

        def nest(*children, cls=K.AugmentationSequential):
            return cls(*children, data_keys=["input"])

        policy = K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]])
        flip = K.RandomHorizontalFlip(p=1.0)
        children = {
            "direct": lambda: (policy, flip),
            "sequence": lambda: (K.ImageSequential(policy, flip),),
            "nested": lambda: (nest(policy), K.ImageSequential(flip)),
            "nested_sequence": lambda: (nest(K.ImageSequential(policy)), K.ImageSequential(flip)),
            "sequence_nested": lambda: (K.ImageSequential(nest(policy), flip),),
            "nested_pair": lambda: (nest(policy, flip),),
            "nested_twice": lambda: (nest(nest(K.ImageSequential(policy), flip)),),
            "subclass": lambda: (K.ImageSequential(nest(policy, cls=CustomSequential), flip),),
        }[layout]()
        outer = K.AugmentationSequential(*children, data_keys=["input", "keypoints"])
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        torch.manual_seed(0)
        _, moved = outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
        saved = outer._params
        outer(torch.rand(other_batch, 3, 32, 40, device=device, dtype=dtype), points[:1].repeat(other_batch, 1, 1))

        # The points still move as in the call that drew the parameters, the policy included.
        self.assert_close(outer(points, params=saved, data_keys=["keypoints"]), moved)
        matrix = outer.transform_matrix
        flip_matrix = torch.tensor([[-1.0, 0.0, 39.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(matrix, flip_matrix.expand_as(matrix))
        assert matrix.shape[0] == 2

    @pytest.mark.parametrize("mode", ["silent", "rigid"])
    @pytest.mark.parametrize("layout", ["pair", "sequence", "sequence_subclass", "repeated"])
    def test_annotation_replay_keeps_the_rest_of_a_nested_container_7088(self, layout, mode, device, dtype):
        # A replay with no image drops only the policy from a nested container's matrix. What else the container
        # recorded in its last image call stays, in order, also for a copy of the pipeline.
        from copy import deepcopy

        class CustomSequential(K.AugmentationSequential):
            pass

        def nest(*children, cls=K.AugmentationSequential):
            return cls(*children, data_keys=["input"])

        affine = K.RandomAffine(20.0, translate=(0.1, 0.1), p=1.0)
        policy = K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]])
        flip = K.RandomHorizontalFlip(p=1.0)
        inner = {
            "pair": lambda: nest(affine, policy, flip),
            "sequence": lambda: nest(affine, K.ImageSequential(policy, flip)),
            "sequence_subclass": lambda: nest(K.ImageSequential(nest(affine, policy, cls=CustomSequential)), flip),
            "repeated": lambda: nest(affine, policy, policy, flip),
        }[layout]()
        crop = K.CenterCrop((24, 30), p=1.0)
        outer = K.AugmentationSequential(inner, crop, data_keys=["input", "keypoints"], transformation_matrix_mode=mode)
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        torch.manual_seed(0)
        outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
        image_matrix = outer.transform_matrix
        without_policy = crop.transform_matrix @ flip.transform_matrix @ affine.transform_matrix
        assert (image_matrix - without_policy).abs().max() > 1e-2

        for pipeline in (outer, deepcopy(outer)):
            pipeline(points, params=outer._params, data_keys=["keypoints"])
            self.assert_close(pipeline.transform_matrix, without_policy, rtol=1e-4, atol=1e-4)

    def test_annotation_replay_of_a_nested_policy_alone_7088(self, device, dtype):
        # Nothing is left of the nested container without its policy, so the replay reports no matrix, while the
        # points are still moved by the policy as they were in the image call.
        inner = K.AugmentationSequential(K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]]), data_keys=["input"])
        outer = K.AugmentationSequential(inner, data_keys=["input", "keypoints"])
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        torch.manual_seed(0)
        _, moved = outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
        assert outer.transform_matrix is not None

        replayed = outer(points, params=outer._params, data_keys=["keypoints"])
        assert outer.transform_matrix is None
        self.assert_close(replayed, moved)

    def test_annotation_replay_reads_the_last_image_call_of_a_nested_container_7088(self, device, dtype):
        # ``random_apply`` runs either the policy or the flip here. A call that ran the policy leaves nothing behind
        # for a replay after a call that ran the flip.
        policy = K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]])
        flip = K.RandomHorizontalFlip(p=1.0)
        inner = K.AugmentationSequential(policy, flip, data_keys=["input"], random_apply=1)
        outer = K.AugmentationSequential(inner, data_keys=["input", "keypoints"])
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        torch.manual_seed(0)
        for name in ("AutoAugment_0", "RandomHorizontalFlip_1"):
            for _ in range(50):
                outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
                if inner._params[0].name == name:
                    break
            assert inner._params[0].name == name

        image_matrix = outer.transform_matrix
        outer(points, params=outer._params, data_keys=["keypoints"])
        self.assert_close(outer.transform_matrix, image_matrix)

    def test_annotation_replay_reads_a_snapshot_of_a_nested_container_7088(self, device, dtype):
        # An image sequence copies the matrices of a nested container, the one without the policies too, so a later
        # change to a child's own matrix does not reach a replay.
        flip = K.RandomHorizontalFlip(p=1.0)
        policy = K.auto.AutoAugment(policy=[[("rotate", 1.0, 9)]])
        nested = K.AugmentationSequential(
            policy, K.AugmentationSequential(flip, data_keys=["input"]), data_keys=["input"]
        )
        inner = K.AugmentationSequential(K.ImageSequential(nested), data_keys=["input"])
        outer = K.AugmentationSequential(inner, data_keys=["input", "keypoints"])
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        torch.manual_seed(0)
        outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
        flip_matrix = flip.transform_matrix.clone()
        flip.transform_matrix.zero_()

        outer(points, params=outer._params, data_keys=["keypoints"])
        self.assert_close(outer.transform_matrix, flip_matrix)

    def test_annotation_replay_of_a_container_from_an_earlier_version_7088(self, device, dtype):
        # A pipeline pickled before containers kept a second record has no attribute for it.
        inner = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input"])
        outer = K.AugmentationSequential(inner, data_keys=["input", "keypoints"])
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
        image_matrix = outer.transform_matrix
        for container in (inner, outer):
            del container._replay_matrices

        outer(points, params=outer._params, data_keys=["keypoints"])
        self.assert_close(outer.transform_matrix, image_matrix)

    def test_annotation_replay_records_nothing_in_skip_mode_7088(self, device, dtype):
        inner = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input"])
        outer = K.AugmentationSequential(inner, data_keys=["input", "keypoints"], transformation_matrix_mode="skip")
        points = torch.tensor([[[4.0, 6.0], [21.0, 24.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        outer(torch.rand(2, 3, 32, 40, device=device, dtype=dtype), points)
        outer(points, params=outer._params, data_keys=["keypoints"])
        assert outer.transform_matrix is None

    @pytest.mark.parametrize("crop_cls", [K.CenterCrop, K.RandomCrop, K.RandomResizedCrop])
    def test_convention_slice_crop_inverse_restores_the_canvas(self, crop_cls, device, dtype):
        # Slice-mode crops invert like resample-mode ones: the output is warped back onto the input canvas.
        seq = K.AugmentationSequential(crop_cls((4, 6), p=1.0), data_keys=["input"])
        image = torch.rand(1, 3, 6, 8, device=device, dtype=dtype)
        out = seq(image)
        restored = seq.inverse(out)
        assert restored.shape == image.shape
        if crop_cls is not K.RandomResizedCrop:
            left, top = seq[0]._params["src"][0, 0].long().tolist()
            self.assert_close(restored[..., top : top + 4, left : left + 6], out)

    def test_convention_3d_inverse_raises_for_geometry_and_skips_intensity(self, device, dtype):
        # Enough voxels in two populated histogram bins force an actual equalization in every dtype.
        image = torch.full((1, 1, 8, 8, 8), 0.2, device=device, dtype=dtype)
        image[:, :, :4] = 0.7
        intensity = K.AugmentationSequential(K.RandomEqualize3D(p=1.0), data_keys=["input"])
        output = intensity(image)
        assert not torch.equal(output, image)
        self.assert_close(intensity.inverse(output), output, atol=0, rtol=0)
        geometric = K.AugmentationSequential(K.RandomHorizontalFlip3D(p=1.0), data_keys=["input"])
        with pytest.raises(NotImplementedError, match="3d inverse"):
            geometric.inverse(geometric(image))

    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("operation", ["flip", "resize", "affine"])
    def test_convention_integer_mask_labels_survive_4478(self, as_list, operation, device, dtype):
        if operation == "affine" and not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("The image path requires bilinear grid_sample for the selected dtype.")
        image = torch.ones(1, 1, 2, 3, device=device, dtype=dtype)
        mask = torch.tensor([0, 257, 2049, 26001, -2049, 65535], device=device).reshape(1, 1, 2, 3)
        children = {
            "flip": K.RandomHorizontalFlip(p=1.0),
            "resize": K.Resize((4, 6)),
            "affine": K.RandomAffine(degrees=(0.0, 0.0), p=1.0),
        }
        seq = K.AugmentationSequential(children[operation], data_keys=["input", "mask"])
        expected = mask.flip(-1) if operation == "flip" else mask
        if operation == "resize":
            expected = mask.repeat_interleave(2, -2).repeat_interleave(2, -1)
        output = seq(image, [mask] if as_list else mask)[1]
        output = output[0] if as_list else output
        assert output.dtype == mask.dtype
        assert torch.equal(output, expected)
        if operation == "flip":
            inverse = seq.inverse(*seq(image, [mask] if as_list else mask))[1]
            inverse = inverse[0] if as_list else inverse
            assert torch.equal(inverse, mask)

    @pytest.mark.parametrize("as_list", [False, True])
    def test_convention_inexact_integer_mask_labels_raise_4478(self, as_list, dtype):
        # CPU assertions report immediately; invalid asynchronous accelerator assertions can poison the stream.
        working = torch.float64 if dtype == torch.float64 else torch.float32
        label = 2**53 + 1 if working == torch.float64 else 2**24 + 1
        image = torch.ones(1, 1, 2, 2, dtype=dtype)
        mask = torch.full_like(image, label, dtype=torch.int64)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        # Invalid labels must fail before the container draws or applies a transform.
        with (
            patch.object(seq, "forward_parameters", side_effect=AssertionError("unexpected parameter draw")),
            pytest.raises(RuntimeError, match=r"Integer mask labels.*exactly representable"),
        ):
            seq(image, [mask] if as_list else mask)

    @pytest.mark.parametrize("mask_dtype", [torch.int32, torch.uint32, torch.int64, torch.uint64])
    def test_integer_mask_boundary_labels_4478(self, dtype, mask_dtype):
        # Keep invalid assertions on CPU: accelerator assertion failures can poison the stream.
        limits = torch.iinfo(mask_dtype)
        precision = 53 if dtype == torch.float64 else 24
        exponent = limits.bits - int(limits.min < 0)
        # The largest representable integer below 2**exponent has spacing 2**(exponent - precision).
        last_exact = limits.max if exponent <= precision else 2**exponent - 2 ** (exponent - precision)
        image = torch.ones(1, 1, 2, 2, dtype=dtype)
        mask = torch.tensor([limits.min, last_exact, 0, limits.min], dtype=mask_dtype).reshape_as(image)
        expected = torch.tensor([last_exact, limits.min, limits.min, 0], dtype=mask_dtype).reshape_as(image)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        assert torch.equal(seq(image, mask)[1], expected)
        if exponent > precision:
            with pytest.raises(RuntimeError, match=r"Integer mask labels.*exactly representable"):
                seq(image, torch.full_like(mask, limits.max))

    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8, torch.int16, torch.int32, torch.int64])
    def test_integer_mask_partial_gate_and_replay_4478(self, mask_dtype, device, dtype):
        labels = [0, 1, 2] if mask_dtype in (torch.bool, torch.uint8) else [257, -2049, 26001]
        mask = torch.tensor(labels, device=device, dtype=mask_dtype).reshape(1, 1, 1, 3).repeat(2, 1, 2, 1)
        image = torch.ones(2, 1, 2, 3, device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.5), data_keys=["input", "mask"])
        seq(image, mask)
        params = seq._params
        params[0].data["batch_prob"] = torch.tensor([1.0, 0.0], device=device, dtype=dtype)
        expected = mask.clone()
        expected[0] = mask[0].flip(-1)
        output = seq(image, mask, params=params)[1]
        assert output.dtype == mask_dtype
        assert torch.equal(output, expected)
        replay = seq(mask, params=params, data_keys=["mask"])
        assert torch.equal(replay, expected)

    def test_integer_masks_keep_labels_under_autocast_4478(self):
        image = torch.ones(1, 1, 2, 3)
        mask = torch.tensor([0, 257, 2049, 26001, -2049, 65535]).reshape(1, 1, 2, 3)
        seq = K.AugmentationSequential(K.RandomAffine(degrees=(0.0, 0.0), p=1.0), data_keys=["input", "mask"])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = seq(image, mask)[1]
        assert torch.equal(output, mask)

    def test_integer_mask_cast_dynamo_4478(self, device, dtype, torch_optimizer):
        # Exercise the dtype conversion and validation with a real fullgraph compiler, without RNG capture.
        mask = torch.tensor([0, 257, 2049, 26001], device=device).reshape(1, 1, 2, 2)

        def op(mask):
            return K.AugmentationSequential._prepare_mask(mask, dtype)[0]

        compiled = torch_optimizer(op, fullgraph=True)
        self.assert_close(compiled(mask), op(mask), atol=0, rtol=0)
        if device.type == "cpu":
            label = 2**53 + 1 if dtype == torch.float64 else 2**24 + 1
            for invalid in (label, torch.iinfo(torch.int64).max):
                with pytest.raises(RuntimeError, match="Integer mask labels"):
                    compiled(torch.full_like(mask, invalid))

    def test_integer_mask_float64_accepts_larger_exact_labels_4478(self):
        image = torch.ones(1, 1, 2, 2, dtype=torch.float64)
        mask = torch.tensor([2**24 + 1, -(2**24 + 1), 2**53, -(2**53)]).reshape(1, 1, 2, 2)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        assert torch.equal(seq(image, mask)[1], mask.flip(-1))

    @pytest.mark.parametrize("padding", [0, 2])
    @pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
    def test_integer_mask_resample_crop_next_to_a_half_image_4478(self, half, padding, device):
        # The integer mask works in float32 and the crop matrix comes from the half-precision image: the resample
        # crop must combine them in one dtype and still cut the labels out exactly.
        if not supports_bilinear_2d_grid_sample(device, half):
            pytest.skip("The image path requires bilinear grid_sample for the selected dtype.")
        image = torch.ones(2, 1, 8, 10, device=device, dtype=half)
        mask = (torch.arange(160, device=device) * 9 + 2049).reshape(2, 1, 8, 10)
        crop = K.RandomCrop((5, 6), padding=padding, cropping_mode="resample", p=1.0)
        seq = K.AugmentationSequential(crop, data_keys=["input", "mask"])

        out_image, out_mask = seq(image, mask)

        padded = torch.nn.functional.pad(mask, [padding] * 4)
        for sample, corner in zip(range(2), seq._params[0].data["src"][:, 0].long().tolist()):
            x0, y0 = corner
            assert torch.equal(out_mask[sample], padded[sample, :, y0 : y0 + 5, x0 : x0 + 6])
        assert seq.inverse(out_image, out_mask)[1].dtype == mask.dtype

    @pytest.mark.parametrize("mask_dtype", [None, torch.int64, torch.bool])
    def test_convention_empty_batch_with_mask_4478(self, mask_dtype, device, dtype):
        # Convention pin for kornia#4478: an empty batch with a mask returns an empty mask, forward and inverse,
        # in the mask's own dtype.
        image = torch.empty(0, 1, 2, 2, device=device, dtype=dtype)
        mask = image.clone() if mask_dtype is None else torch.empty(0, 1, 2, 2, device=device, dtype=mask_dtype)
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        out_image, out_mask = seq(image, mask)
        assert out_image.shape == out_mask.shape == (0, 1, 2, 2)
        assert out_mask.dtype == mask.dtype
        restored_image, restored_mask = seq.inverse(out_image, out_mask)
        assert restored_image.shape == restored_mask.shape == (0, 1, 2, 2)
        assert restored_mask.dtype == mask.dtype

    @pytest.mark.parametrize(
        "make_op", [lambda: K.Resize((4, 5)), lambda: K.CenterCrop((4, 5)), lambda: K.RandomCrop((4, 5), p=1.0)]
    )
    @pytest.mark.parametrize("as_dict", [False, True])
    @pytest.mark.parametrize("mask_dtype", [torch.int64, torch.bool])
    def test_empty_batch_shape_changing_mask_follows_image_4429(self, make_op, as_dict, mask_dtype, device, dtype):
        image = torch.empty(0, 3, 8, 10, device=device, dtype=dtype)
        mask = torch.empty(0, 1, 8, 10, device=device, dtype=mask_dtype)
        seq = K.AugmentationSequential(make_op(), data_keys=None if as_dict else ["input", "mask"])

        if as_dict:
            result = seq({"input": image, "mask": mask})
            out_image, out_mask = result["input"], result["mask"]
        else:
            out_image, out_mask = seq(image, mask)

        assert out_image.shape == (0, 3, 4, 5)
        assert out_mask.shape == (0, 1, 4, 5)
        assert out_image.device == out_mask.device == device
        assert out_image.dtype == dtype
        assert out_mask.dtype == mask_dtype

    @pytest.mark.parametrize(
        "make_op",
        [
            lambda p: K.Resize((4, 5), p=p),
            lambda p: K.CenterCrop((4, 5), cropping_mode="resample", p=p),
            lambda p: K.RandomCrop((4, 5), cropping_mode="resample", p=p),
        ],
        ids=["resize", "center-crop", "crop"],
    )
    @pytest.mark.parametrize("p", [0.5, 1.0])
    def test_empty_batch_mask_round_trip_follows_image_4429(self, make_op, p, device, dtype):
        # An empty batch takes the configured size under every gate (#4429): the mask follows the image onto that
        # canvas, and the inverse restores both.
        image = torch.empty(0, 3, 8, 10, device=device, dtype=dtype)
        mask = torch.empty(0, 1, 8, 10, device=device, dtype=torch.int64)
        seq = K.AugmentationSequential(make_op(p), data_keys=["input", "mask"])
        out_image, out_mask = seq(image, mask)
        assert out_image.shape == (0, 3, 4, 5)
        assert out_mask.shape == (0, 1, 4, 5)
        restored_image, restored_mask = seq.inverse(out_image, out_mask)
        assert restored_image.shape == image.shape
        assert restored_mask.shape == mask.shape
        assert restored_mask.dtype == mask.dtype

    def test_dictionary_preserves_metadata_and_input_4483(self, device, dtype):
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        metadata = {"imagenet_id": 7, "maskrcnn_boxes": "unchanged", "labelled_image": None, "note": "retained"}
        image = torch.arange(4, device=device, dtype=dtype).reshape(1, 1, 2, 2)
        data = {"note": metadata["note"], "image": image, **metadata}
        original = dict(data)
        output = seq(data)
        assert data.keys() == original.keys()
        for key, value in original.items():
            assert data[key] is value
        self.assert_close(output["image"], image.flip(-1))
        for key, value in metadata.items():
            assert output[key] is value
        restored = seq.inverse(output)
        self.assert_close(restored["image"], image)
        for key, value in metadata.items():
            assert restored[key] is value
            assert output[key] is value

    def test_dictionary_key_boundaries_4483(self):
        seq = K.AugmentationSequential(data_keys=None)
        names = ("image", "IMAGE-left", "input_2", "mask_2", "keypoints-right", "bbox_xyxy_2", "bbox_xywh-a", "bbox_2")
        keys, metadata = seq._read_datakeys_from_dict(names)
        assert keys == [
            DataKey.INPUT,
            DataKey.INPUT,
            DataKey.INPUT,
            DataKey.MASK,
            DataKey.KEYPOINTS,
            DataKey.BBOX_XYXY,
            DataKey.BBOX_XYWH,
            DataKey.BBOX,
        ]
        assert metadata == []
        names = (
            "imagenet_id",
            "maskrcnn_boxes",
            "labelled_image",
            "keypoint",
            "classification",
            "inputsize",
            "images",
            "masks",
            "labels",
            "bboxes",
            "inputs",
            "image2",
            "imageLeft",
            "image.2",
            "keypoints2",
        )
        keys, metadata = seq._read_datakeys_from_dict(names)
        assert keys == []
        assert metadata == list(names)

        keys, metadata = seq._read_datakeys_from_dict(
            ("bbox_xyxy2", "bbox_xywh2", "class", "class_id", "class_weights", "class-names")
        )
        assert keys == [DataKey.BBOX, DataKey.BBOX, DataKey.LABEL, DataKey.LABEL, DataKey.LABEL, DataKey.LABEL]
        assert metadata == []

    def test_numpy_mask_is_read_channels_last_without_scaling_5236(self):
        # A NumPy mask is laid out like a NumPy image, (H, W) or (H, W, C), and keeps its labels: an (8, 9, 1) mask
        # becomes (1, 1, 8, 9) and flips with the image. The label block sits off the flip axis (columns 1-2 go to
        # 6-7), and a mask read as (C, H, W) = (8, 9, 1) would come back with another shape.
        image = np.zeros((8, 9, 3), dtype=np.uint8)
        mask = np.zeros((8, 9, 1), dtype=np.int64)
        mask[2:5, 1:3] = 3
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        _, out_mask = aug(image, mask)
        expected = torch.zeros(1, 1, 8, 9, dtype=torch.int64)
        expected[..., 2:5, 6:8] = 3
        assert torch.equal(out_mask, expected)

    def test_numpy_annotations_follow_the_image_to_the_module_device_5207(self):
        # A stateful container converts a NumPy image onto its device; NumPy masks, keypoints and boxes go to the
        # same device and keep their dtype, so a mask keeps its labels. The meta device stands in for an accelerator.
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        aug.register_buffer("reference", torch.empty((), device="meta", dtype=torch.float64))
        mask = aug._convert_non_image(np.zeros((8, 9, 1), dtype=np.int64), DataKey.MASK)
        keypoints = aug._convert_non_image(np.zeros((1, 2, 2), dtype=np.float32), DataKey.KEYPOINTS)
        boxes = aug._convert_non_image(np.zeros((1, 1, 4), dtype=np.float32), DataKey.BBOX_XYXY)
        image = aug.to_tensor(np.zeros((8, 9, 3), dtype=np.uint8))
        assert [x.device.type for x in (image, mask, keypoints, boxes)] == ["meta"] * 4
        assert [x.dtype for x in (image, mask, keypoints, boxes)] == [torch.float64, torch.int64] + [torch.float32] * 2

    def test_numpy_image_and_mask_run_on_the_module_device_5207(self, device):
        # RandomBrightness holds buffers, so the container's NumPy image moves to its device; the mask must follow
        # it, or the flip mixes devices.
        image = np.zeros((8, 9, 3), dtype=np.uint8)
        mask = np.zeros((8, 9), dtype=np.int64)
        mask[2:5, 1:3] = 3
        aug = K.AugmentationSequential(
            K.RandomBrightness((1.0, 1.0), p=1.0), K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"]
        ).to(device)
        out_image, out_mask = aug(image, mask)
        expected = torch.zeros(1, 1, 8, 9, dtype=torch.int64)
        expected[..., 2:5, 6:8] = 3
        assert out_image.device == out_mask.device == torch.device(device)
        assert torch.equal(out_mask.cpu(), expected)

    def test_argument_without_a_data_key_raises(self):
        # ``__call__`` converts NumPy arguments by data key; an argument with no key must still reach ``forward``,
        # which rejects the count, instead of being dropped.
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input"])
        with pytest.raises(AssertionError, match="number of inputs must align"):
            aug(torch.zeros(1, 3, 8, 9), torch.zeros(1, 1, 8, 9))

    def test_convention_same_on_batch_none_does_not_override_a_child(self, device, dtype):
        # Convention pin: `AugmentationSequential(same_on_batch=None)` - the default - keeps whatever each
        # child was built with, while `True` and `False` overwrite the child's own setting in both directions.
        # `keepdim` follows the same three-state rule.
        # Snippet used to generate expected: this body, seed 0, B = 4:
        # None over a same_on_batch=True child -> one distinct angle (36.5752067565918 four times);
        # False over the same child -> four distinct angles; True over a same_on_batch=False child -> one.
        # keepdim: None over a keepdim=True child -> (3, 6, 8), False -> (1, 3, 6, 8), True over False -> (3, 6, 8).
        def angles(container_flag, child_flag):
            torch.manual_seed(0)
            child = K.RandomAffine(degrees=(10.0, 90.0), p=1.0, same_on_batch=child_flag)
            seq = K.AugmentationSequential(child, data_keys=["input"], same_on_batch=container_flag)
            seq(torch.rand(4, 3, 6, 8, device=device, dtype=dtype))
            return child._params["angle"].unique().numel()

        assert angles(None, True) == 1
        assert angles(False, True) == 4
        assert angles(True, False) == 1
        assert angles(None, False) == 4

        def shape(container_flag, child_flag):
            seq = K.AugmentationSequential(
                K.RandomHorizontalFlip(p=1.0, keepdim=child_flag), data_keys=["input"], keepdim=container_flag
            )
            return tuple(seq(torch.rand(3, 6, 8, device=device, dtype=dtype)).shape)

        assert shape(None, True) == (3, 6, 8)
        assert shape(False, True) == (1, 3, 6, 8)
        assert shape(True, False) == (3, 6, 8)

    @pytest.mark.parametrize("factory", [lambda: K.RandomAffine(30.0, p=1.0), lambda: K.RandomElasticTransform(p=1.0)])
    def test_extra_args_mask_resample_accepts_a_string_or_int_4815(self, factory, device, dtype):
        # #4815: the container normalizes a `resample` override as the constructors do.
        image = torch.rand(1, 1, 6, 8, device=device, dtype=dtype)
        masks = []
        for resample in (Resample.NEAREST, "nearest", "NEAREST", 0):
            seq = K.AugmentationSequential(
                factory(), data_keys=["input", "mask"], extra_args={DataKey.MASK: {"resample": resample}}
            )
            assert seq.extra_args[DataKey.MASK]["resample"] is Resample.NEAREST
            torch.manual_seed(0)
            masks.append(seq(image, image.clone())[1])
        for mask in masks[1:]:
            assert torch.equal(mask, masks[0])

    def test_extra_args_rejects_an_unknown_resample_4815(self):
        with pytest.raises(KeyError):
            K.AugmentationSequential(
                K.RandomAffine(30.0, p=1.0), data_keys=["input", "mask"], extra_args={DataKey.MASK: {"resample": "foo"}}
            )

    def test_extra_args_mask_override_reaches_the_sampler_4419(self, device, dtype):
        # #4419: both halves of `extra_args[DataKey.MASK]` reach the sampler; `RandomElasticTransform`, which has
        # its own mask path, honours both too. The align_corners fixture samples outside the frame with
        # padding_mode="reflection", where the two conventions differ (delta 1.0). The elastic fixture uses a
        # checkerboard mask and a displacement large enough to keep the bilinear-vs-nearest delta well above 0.1.

        def mask_of(aug_factory, extra):
            torch.manual_seed(0)
            aug = K.AugmentationSequential(aug_factory(), data_keys=["input", "mask"], extra_args=extra)
            img = torch.rand(1, 3, 6, 8, device=device, dtype=dtype)
            mask = torch.zeros(1, 1, 6, 8, device=device, dtype=dtype)
            mask[:, :, 1:4, 2:6] = 1.0
            return aug(img, mask)[1]

        bilinear = {DataKey.MASK: {"resample": Resample.BILINEAR, "align_corners": None}}
        align = {DataKey.MASK: {"resample": Resample.NEAREST, "align_corners": True}}

        affine = lambda: K.RandomAffine(degrees=(45.0, 45.0), p=1.0)  # noqa: E731
        assert (mask_of(affine, bilinear) - mask_of(affine, None)).abs().max().item() > 0.0

        reflected = lambda: K.RandomAffine(degrees=(45.0, 45.0), p=1.0, padding_mode="reflection")  # noqa: E731
        assert (mask_of(reflected, align) - mask_of(reflected, None)).abs().max().item() == 1.0

        def elastic_mask_of(extra):
            torch.manual_seed(0)
            aug = K.AugmentationSequential(
                K.RandomElasticTransform(alpha=(5.0, 5.0), sigma=(4.0, 4.0), p=1.0),
                data_keys=["input", "mask"],
                extra_args=extra,
            )
            img = torch.rand(1, 3, 6, 8, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(torch.arange(6, device=device), torch.arange(8, device=device), indexing="ij")
            mask = ((yy + xx) % 2).to(dtype).expand(1, 1, 6, 8).clone()
            return aug(img, mask)[1]

        assert (elastic_mask_of(bilinear) - elastic_mask_of(None)).abs().max().item() > 0.1

        # a user dict replaces the container's default wholesale rather than merging into it
        default_args = K.AugmentationSequential(affine(), data_keys=["input", "mask"]).extra_args
        assert default_args == {DataKey.MASK: {"resample": Resample.NEAREST, "align_corners": None}}
        replaced = K.AugmentationSequential(
            affine(), data_keys=["input", "mask"], extra_args={DataKey.MASK: {"align_corners": True}}
        ).extra_args
        assert replaced == {DataKey.MASK: {"align_corners": True}}

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: K.RandomAffine(degrees=(45.0, 45.0), p=1.0),
            lambda: K.RandomRotation(degrees=(45.0, 45.0), p=1.0),
            lambda: K.RandomPerspective(0.5, p=1.0),
            lambda: K.RandomShear((20.0, 20.0), p=1.0),
            lambda: K.Resize((9, 13)),
            lambda: K.RandomResizedCrop((9, 13), p=1.0),
        ],
        ids=["RandomAffine", "RandomRotation", "RandomPerspective", "RandomShear", "Resize", "RandomResizedCrop"],
    )
    def test_extra_args_mask_resample_is_honoured_and_nearest_stays_the_default_4419(self, factory, device, dtype):
        # #4419: a bilinear `resample` under `extra_args[DataKey.MASK]` reaches the sampler on the base 2D
        # geometric mask path, as it already did on `inverse` and on `RandomElasticTransform`. Without one --
        # the container's default dict, or a user dict that leaves `resample` out -- masks stay nearest, so a
        # binary mask stays binary even though these classes resample images bilinearly. A checkerboard mask,
        # so that any bilinear resample produces in-between values wherever the crop or warp lands.
        def mask_of(extra):
            torch.manual_seed(0)
            aug = K.AugmentationSequential(factory(), data_keys=["input", "mask"], extra_args=extra)
            img = torch.rand(1, 3, 6, 8, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(torch.arange(6, device=device), torch.arange(8, device=device), indexing="ij")
            mask = ((yy + xx) % 2).to(dtype).expand(1, 1, 6, 8).clone()
            return aug(img, mask)[1]

        def is_binary(t):
            return bool(((t == 0) | (t == 1)).all())

        default = mask_of(None)
        assert is_binary(default)
        assert is_binary(mask_of({DataKey.MASK: {"align_corners": None}}))

        bilinear = mask_of({DataKey.MASK: {"resample": Resample.BILINEAR, "align_corners": None}})
        assert not is_binary(bilinear)
        assert (bilinear - default).abs().max().item() > 0.0

    def test_direct_transform_masks_call_without_resample_stays_nearest_4419(self, device, dtype):
        # The module's own `resample` is for images. A direct call that does not choose one must not pick it
        # up for the mask.
        torch.manual_seed(0)
        aug = K.RandomAffine(degrees=(45.0, 45.0), p=1.0)
        assert aug.flags["resample"] == Resample.BILINEAR
        img = torch.rand(1, 3, 6, 8, device=device, dtype=dtype)
        mask = torch.zeros(1, 1, 6, 8, device=device, dtype=dtype)
        mask[:, :, 1:4, 2:6] = 1.0
        aug(img)
        out = aug.transform_masks(mask, params=aug._params, flags=aug.flags, transform=aug.transform_matrix)
        assert bool(((out == 0) | (out == 1)).all())
        assert aug.flags["resample"] == Resample.BILINEAR

    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_unsupported_non_rigid_mask_reports_augmentation_4420(self, p, device, dtype):
        image = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        mask = torch.zeros(2, 1, 6, 8, device=device, dtype=dtype)
        with pytest.raises(NotImplementedError, match=r"RandomThinPlateSpline.*mask.*4420"):
            K.AugmentationSequential(K.RandomThinPlateSpline(p=p), data_keys=["input", "mask"])(image, mask)

    def test_tps_mask_precheck_follows_selected_draw(self, device, dtype):
        image = torch.zeros(1, 1, 6, 8, device=device, dtype=dtype)
        mask = torch.zeros(1, 1, 6, 8, device=device, dtype=dtype)
        mask[..., 0] = 1
        tps = K.RandomThinPlateSpline(p=1)
        flip = K.RandomHorizontalFlip(p=1)
        nested = K.ImageSequential(tps, flip, random_apply=1, random_apply_weights=[1.0, 0.0])
        seq = K.AugmentationSequential(nested, data_keys=["input", "mask"])
        with pytest.raises(NotImplementedError, match=r"RandomThinPlateSpline.*mask.*4420"):
            seq(image, mask)
        # A supplied draw that selects only the flip must not be rejected by the configured TPS child.
        flip_params = ParamItem("RandomHorizontalFlip_1", flip.forward_parameters(image.shape))
        params = [ParamItem("ImageSequential_0", [flip_params])]
        _, output_mask = seq(image, mask, params=params)
        self.assert_close(output_mask, mask.flip(-1), atol=0, rtol=0)

    @pytest.mark.parametrize("method", ["apply_transform_mask", "apply_non_transform_mask"])
    def test_unsupported_non_rigid_mask_hooks_report_augmentation_4420(self, method, device, dtype):
        # The container calls the transform hook first even at p=0, so exercise the skipped-input hook directly.
        aug = K.RandomThinPlateSpline()
        mask = torch.zeros(2, 1, 6, 8, device=device, dtype=dtype)
        with pytest.raises(NotImplementedError, match=r"RandomThinPlateSpline.*mask.*4420"):
            getattr(aug, method)(mask, {}, aug.flags)

    @pytest.mark.parametrize("mask_dtype", [torch.int64, torch.uint8, torch.bool, torch.float32])
    def test_convention_fisheye_mask_nearest(self, device, dtype, mask_dtype):
        # Pixel (j, i) has normalized coordinates (x, y) = ((j-2)/2, (i-2)/2).
        # For center (.25, 0) and gamma 2 the source label is given by:
        #   scale = 1 + (x - .25)**2 + y**2
        #   u, v = round(2 + 2*x*scale), round(2 + 2*y*scale)
        #   label = 5*v + u + 1 if 0 <= u < 5 and 0 <= v < 5 else 0
        # No sample lands on a half-pixel tie.
        labels = torch.arange(1, 26, device=device).reshape(1, 1, 5, 5)
        expected = labels.new_tensor(
            [[0, 0, 0, 0, 0], [0, 1, 8, 9, 0], [0, 11, 13, 14, 0], [0, 21, 18, 19, 0], [0, 0, 0, 0, 0]]
        ).reshape_as(labels)
        if mask_dtype == torch.bool:
            labels, expected = labels > 12, expected > 12
        mask = labels.to(mask_dtype)
        image = torch.ones(1, 3, 5, 5, device=device, dtype=dtype)
        warp = K.RandomFisheye(torch.tensor([0.25, 0.25]), torch.zeros(2), torch.full((2,), 2.0), p=1.0)
        seq = K.AugmentationSequential(warp, data_keys=["input", "mask"])
        _, actual = seq(image, mask)
        assert actual.dtype == mask_dtype
        self.assert_close(actual, expected.to(mask_dtype), atol=0, rtol=0)

    def test_fisheye_image_and_mask_share_each_samples_center(self, device, dtype):
        # The two samples have the same horizontal ramp and labels, but opposite optical centers.
        # At (row=2, col=1), x=-.5 and y=0. The source column 2 - (1 + (x-center_x)**2)
        # is .4375 or .9375. The image interpolates the ramp while the mask chooses column 0 or 1.
        image = (torch.arange(5, device=device, dtype=dtype) / 4).expand(2, 1, 5, 5)
        mask = torch.arange(1, 6, device=device).expand(2, 1, 5, 5)
        warp = K.RandomFisheye(torch.tensor([-0.25, 0.25]), torch.zeros(2), torch.full((2,), 2.0), p=1.0)
        seq = K.AugmentationSequential(warp, data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        params[0].data["center_x"] = torch.tensor([0.25, -0.25], device=device, dtype=dtype)
        warped, labels = seq(image, mask, params=params)
        self.assert_close(warped[:, 0, 2, 1], image.new_tensor([0.109375, 0.234375]))
        self.assert_close(labels[:, 0, 2, 1], mask.new_tensor([1, 2]), atol=0, rtol=0)

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_fisheye_mask_replay(self, device, dtype, p):
        bounds = torch.tensor([-0.25, 0.25])
        warp = K.RandomFisheye(bounds, bounds, torch.tensor([1.0, 2.0]), p=p)
        seq = K.AugmentationSequential(warp, data_keys=["input", "mask"])
        image = torch.rand(2, 3, 7, 11, device=device, dtype=dtype)
        # Labels above 2048 catch accidental casts through a half-precision image dtype.
        mask = torch.arange(4097, 4097 + 154, device=device).reshape(2, 1, 7, 11)
        params = seq.forward_parameters(image.shape)
        if p == 0.5:
            params[0].data["batch_prob"] = torch.tensor([1.0, 0.0], device=device)
        warped, labels = seq(image, mask, params=params)
        replay_image, replay_mask = seq(image, mask, params=seq._params)
        self.assert_close(replay_image, warped)
        self.assert_close(replay_mask, labels, atol=0, rtol=0)
        assert labels.dtype == mask.dtype
        self.assert_close(labels[..., 3, 5], mask[..., 3, 5], atol=0, rtol=0)
        if p < 1.0:
            start = 0 if p == 0.0 else 1
            self.assert_close(warped[start:], image[start:])
            self.assert_close(labels[start:], mask[start:], atol=0, rtol=0)
        if p > 0.0:
            assert (labels[0] != mask[0]).any()
            assert (warped[0] != image[0]).any()

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Replay starts in float64 and then switches to float32.")
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("wide_labels", [False, True])
    def test_fisheye_mask_only_replay_keeps_saved_image_precision(self, device, nested, wide_labels):
        # At (row=2, col=3), the source column is 3 + 0.5**gamma. In float64 it is just
        # below 3.5; float32 rounds gamma to 1 and samples column 4 on the half-pixel tie.
        center = torch.zeros(2, device=device, dtype=torch.float64)
        warp = K.RandomFisheye(center, center, torch.ones_like(center), p=1.0)
        child = K.ImageSequential(warp) if nested else warp
        seq = K.AugmentationSequential(child, data_keys=["input", "mask"])
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=torch.float64)
        mask = torch.arange(1, 26, device=device).reshape_as(image)
        if wide_labels:
            mask = mask + 2**24
        raw_params = seq.forward_parameters(image.shape)
        warp_params = raw_params[0].data[0].data if nested else raw_params[0].data
        warp_params["gamma"] = image.new_tensor([1.0 + 1e-9])

        _, expected = seq(image, mask, params=raw_params)
        saved_params = seq._params
        self.assert_close(expected[..., 2, 3], mask[..., 2, 3], atol=0, rtol=0)

        seq(image.float(), data_keys=["input"])
        actual = seq(mask, params=saved_params, data_keys=["mask"])
        assert actual.dtype == mask.dtype
        self.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Replay compares float32 and float64 precision.")
    @pytest.mark.parametrize("two_masks", [False, True])
    def test_fisheye_mask_only_replay_uses_each_masks_dtype(self, device, two_masks):
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=torch.float64)
        labels = torch.arange(1, 26, device=device).reshape_as(image)
        wide_labels = labels + 2**24
        center = image.new_zeros(2)
        warp = K.RandomFisheye(center, center, torch.ones_like(center), p=1.0)
        keys = ["input", "mask", "input", "mask"] if two_masks else ["input", "input", "mask"]
        args = (image.float(), labels, image, wide_labels) if two_masks else (image.float(), image, wide_labels)
        seq = K.AugmentationSequential(warp, data_keys=keys)
        params = seq.forward_parameters(image.shape)
        params[0].data["gamma"] = image.new_tensor([1.0 + 1e-9])
        expected = seq(*args, params=params)
        saved = seq._params
        seq(image.float(), data_keys=["input"])

        if two_masks:
            # The two precisions pick different source columns at the same sampling boundary.
            self.assert_close(expected[1][..., 2, 3], labels[..., 2, 4], atol=0, rtol=0)
            self.assert_close(expected[3][..., 2, 3], wide_labels[..., 2, 3], atol=0, rtol=0)
            replay = seq(labels, wide_labels, data_keys=["mask", "mask"], params=saved)
            self.assert_close(replay[0], expected[1], atol=0, rtol=0)
            self.assert_close(replay[1], expected[3], atol=0, rtol=0)
            with pytest.raises(ValueError, match="same order"):
                seq(wide_labels, data_keys=["mask"], params=saved)
        else:
            replay = seq(wide_labels, data_keys=["mask"], params=saved)
            self.assert_close(replay, expected[-1], atol=0, rtol=0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Large mask labels need float64 working precision.")
    @pytest.mark.parametrize("repeated", [False, True])
    @pytest.mark.parametrize("mixed", [False, True])
    def test_fisheye_mask_replay_from_inner_sequential(self, device, repeated, mixed):
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=torch.float64)
        labels = torch.arange(1, 26, device=device).reshape_as(image)
        wide_labels = labels + 2**24
        center = image.new_zeros(2)
        warp = K.RandomFisheye(center, center, torch.ones_like(center), p=1.0)
        inner = K.AugmentationSequential(warp, K.RandomHorizontalFlip(p=1.0))
        keys = ["input", "mask", "input", "mask"] if mixed else ["input", "mask"]
        outer = K.AugmentationSequential(inner, data_keys=keys)
        params = outer.forward_parameters(image.shape)
        draw = params[0].data
        draw[0].data["gamma"] = image.new_tensor([1.0 + 1e-9])
        if repeated:
            draw.append(draw[-1])  # reuse the rigid child and trigger the nested matrix-cache snapshot path

        if mixed:
            _, expected_wide, _, expected_small = outer(image, wide_labels, image.float(), labels, params=params)
            actual_wide, actual_small = inner(wide_labels, labels, data_keys=["mask", "mask"], params=inner._params)
            self.assert_close(actual_wide, expected_wide, atol=0, rtol=0)
            self.assert_close(actual_small, expected_small, atol=0, rtol=0)
        else:
            _, expected = outer(image, wide_labels, params=params)
            actual = inner(wide_labels, data_keys=["mask"], params=inner._params)
            self.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Large mask labels need float64 working precision.")
    @pytest.mark.parametrize("saved_explicitly", [False, True])
    def test_fisheye_mask_only_inverse_uses_saved_precision(self, device, saved_explicitly):
        image = torch.zeros(1, 1, 5, 5, device=device, dtype=torch.float64)
        mask = torch.full_like(image, 2**24 + 1, dtype=torch.int64)
        center = image.new_zeros(2)
        warp = K.RandomFisheye(center, center, torch.ones_like(center), p=1.0)
        seq = K.AugmentationSequential(warp, data_keys=["input", "mask"])
        _, warped = seq(image, mask)
        self.assert_close(warped[..., 2, 2], mask[..., 2, 2], atol=0, rtol=0)
        if saved_explicitly:
            saved = seq._params
            seq(image.float(), data_keys=["input"])
        else:
            saved = None  # Use the container's cached draw rather than passing params.
        actual = seq.inverse(warped, params=saved, data_keys=["mask"])
        # The inverse deliberately leaves the fisheye warp applied, rather than resampling the mask again.
        self.assert_close(actual, warped, atol=0, rtol=0)

    @staticmethod
    def _non_rigid_warp(augmentation, p, device, dtype):
        if augmentation == "RandomGridDistortion":
            return K.RandomGridDistortion(p=p)
        return K.RandomFisheye(
            torch.tensor([-0.3, 0.3], device=device, dtype=dtype),
            torch.tensor([-0.3, 0.3], device=device, dtype=dtype),
            torch.tensor([0.9, 1.0], device=device, dtype=dtype),
            p=p,
        )

    @pytest.mark.parametrize("augmentation", ["RandomFisheye", "RandomGridDistortion"])
    @pytest.mark.parametrize("data_key", ["keypoints", "bbox", "bbox_xyxy", "bbox_xywh"])
    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_non_rigid_augmentation_refuses_keypoints_and_boxes_4420(self, augmentation, data_key, p, device, dtype):
        # A non-rigid warp has no transformation matrix, so keypoints and boxes used to come back unchanged while the
        # image moved. The container refuses them instead, at any `p`, until the warp moves them too.
        image = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        if data_key == "keypoints":
            coordinates = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], device=device, dtype=dtype)
        elif data_key == "bbox":
            corners = torch.tensor([[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0]], device=device, dtype=dtype)
            coordinates = corners.expand(2, 1, 4, 2).clone()
        else:
            coordinates = torch.tensor([[[0.0, 0.0, 3.0, 2.0]], [[2.0, 1.0, 3.0, 3.0]]], device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            self._non_rigid_warp(augmentation, p, device, dtype), data_keys=["input", data_key]
        )
        with pytest.raises(NotImplementedError, match=rf"{augmentation} does not support {data_key} inputs.*4420"):
            aug(image, coordinates)

    @pytest.mark.parametrize("arrangement", ["random_apply", "nested", "video"])
    def test_non_rigid_refusal_reads_the_pipeline_not_the_draw_4420(self, arrangement, device, dtype):
        # The refusal does not depend on which children a call draws: a `random_apply` weight of zero never draws
        # the warp, yet the call raises, so a pipeline cannot pass on some batches and fail on others. A warp one
        # container down, or applied frame by frame, is refused too.
        flip = K.RandomHorizontalFlip(p=1.0)
        warp = self._non_rigid_warp("RandomFisheye", 1.0, device, dtype)
        image = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        keypoints = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], device=device, dtype=dtype)
        if arrangement == "random_apply":
            aug = K.AugmentationSequential(
                flip, warp, data_keys=["input", "keypoints"], random_apply=1, random_apply_weights=[1.0, 0.0]
            )
        elif arrangement == "nested":
            aug = K.AugmentationSequential(flip, K.ImageSequential(warp), data_keys=["input", "keypoints"])
        else:
            aug = K.AugmentationSequential(K.VideoSequential(flip, warp), data_keys=["input", "keypoints"])
            image = torch.rand(2, 3, 3, 6, 8, device=device, dtype=dtype)
            keypoints = keypoints.unsqueeze(1).expand(2, 3, 1, 2).clone()
        with pytest.raises(NotImplementedError, match=r"RandomFisheye does not support keypoints.*4420"):
            aug(image, keypoints)

    def test_non_rigid_refusal_lists_every_unhandled_augmentation_4420(self):
        # The container moves keypoints and boxes through these children only; a shipped 2D augmentation outside them
        # would return the coordinates unchanged, so it must be refused.
        from kornia.augmentation.container.ops import _POINT_WARPS

        handled = (
            K.RigidAffineAugmentationBase2D,
            K.IntensityAugmentationBase2D,
            K.MixAugmentationBaseV2,
            K.RandomThinPlateSpline,
        )
        unhandled = {
            cls
            for cls in vars(K).values()
            if isinstance(cls, type)
            and issubclass(cls, K.AugmentationBase2D)
            and cls is not K.AugmentationBase2D
            and not issubclass(cls, handled)
        }
        assert unhandled == set(_NON_RIGID_WARPS) | set(_POINT_WARPS)
        assert not set(_NON_RIGID_WARPS) & set(_POINT_WARPS)

    @staticmethod
    def _elastic_reference_box(corners, noise, flags, pixel_centre):
        # 32 points per edge through the point solver, then the clipped axis-aligned box around them.
        from kornia.geometry.transform.elastic_transform import _elastic_transform_points2d

        steps = torch.arange(32, device=corners.device, dtype=corners.dtype) / 32
        edges = corners.roll(-1, dims=-2) - corners
        samples = (corners[..., None, :] + steps[:, None] * edges[..., None, :]).reshape(corners.shape[0], -1, 2)
        offset = 0.0 if pixel_centre else 0.5
        moved = _elastic_transform_points2d(
            samples - offset, noise, flags["kernel_size"], flags["sigma"], flags["alpha"], flags["align_corners"]
        )
        moved = moved + offset
        height, width = noise.shape[-2:]
        start = offset - 0.5
        low, high = moved.amin(dim=-2), moved.amax(dim=-2)
        return torch.stack(
            [
                low[:, 0].clamp(start, width + start),
                low[:, 1].clamp(start, height + start),
                high[:, 0].clamp(start, width + start),
                high[:, 1].clamp(start, height + start),
            ],
            dim=-1,
        )

    @pytest.mark.parametrize("data_key", ["keypoints", "bbox", "bbox_xyxy", "bbox_xywh", "boxes_object"])
    def test_elastic_moves_every_coordinate_key_4420(self, data_key, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            pytest.skip("the reference solve runs in the dtype of the points")
        from kornia.geometry.transform.elastic_transform import _elastic_transform_points2d

        torch.manual_seed(2)
        elastic = K.RandomElasticTransform(kernel_size=(15, 15), sigma=(3.0, 3.0), alpha=(3.0, 3.0), p=1.0)
        key = "bbox_xyxy" if data_key == "boxes_object" else data_key
        aug = K.AugmentationSequential(elastic, data_keys=["input", key])
        image = torch.rand(2, 3, 32, 40, device=device, dtype=dtype)
        xyxy = torch.tensor([[[4.0, 5.0, 20.0, 18.0]], [[10.0, 8.0, 36.0, 28.0]]], device=device, dtype=dtype)
        if data_key == "keypoints":
            data = torch.tensor([[[5.5, 6.5], [20.0, 9.0]], [[14.0, 9.0], [30.5, 21.0]]], device=device, dtype=dtype)
        elif data_key == "bbox":
            x0, y0, x1, y1 = xyxy[:, 0].unbind(-1)
            data = torch.stack([x0, y0, x1, y0, x1, y1, x0, y1], dim=-1).reshape(2, 1, 4, 2)
        elif data_key == "bbox_xyxy":
            data = xyxy
        elif data_key == "bbox_xywh":
            data = torch.cat([xyxy[..., :2], xyxy[..., 2:] - xyxy[..., :2]], dim=-1)
        else:
            data = Boxes.from_tensor(xyxy)
        before = data.clone()
        output = aug(image, data)[1]
        noise = aug._params[0].data["noise"]
        flags = elastic.flags
        if data_key == "keypoints":
            expected = _elastic_transform_points2d(
                data, noise, flags["kernel_size"], flags["sigma"], flags["alpha"], flags["align_corners"]
            )
            self.assert_close(output, expected)
            assert (output - data).abs().max() > 0.1
        else:
            pixel_centre = data_key in ("bbox", "bbox_xyxy")
            rows = []
            for row in range(2):
                x0, y0, x1, y1 = xyxy[row, 0].tolist()
                corners = torch.tensor([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], device=device, dtype=dtype)
                rows.append(self._elastic_reference_box(corners, noise[row : row + 1], flags, pixel_centre))
            expected = torch.cat(rows)
            if data_key == "bbox":
                actual = torch.cat([output[:, 0, 0], output[:, 0, 2]], dim=-1)
            elif data_key == "bbox_xywh":
                actual = torch.cat([output[:, 0, :2], output[:, 0, :2] + output[:, 0, 2:]], dim=-1)
            elif data_key == "boxes_object":
                actual = output.to_tensor("xyxy")[:, 0]
            else:
                actual = output[:, 0]
            self.assert_close(actual, expected, rtol=0, atol=1e-3)
            assert (actual - xyxy[:, 0]).abs().max() > 0.1
        # The call never writes into the caller's coordinates.
        untouched = data.data if isinstance(data, Boxes) else data
        self.assert_close(untouched, before.data if isinstance(before, Boxes) else before, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "key, right, outside",
        [
            ("bbox_xyxy", 15.5, [15.5, 2.0, 15.5, 6.0]),
            ("bbox_xyxy_index", 15.5, [0.0, 0.0, 0.0, 0.0]),
            ("bbox_xyxy_edge", 16.0, [0.0, 0.0, 0.0, 0.0]),
        ],
    )
    def test_elastic_clips_boxes_to_the_image_in_their_frame_4420(self, key, right, outside, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            pytest.skip("pins a value tighter than the resolution of a half dtype")
        elastic = K.RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), alpha=(1.0, 1.0), p=1.0)
        aug = K.AugmentationSequential(elastic, data_keys=["input", key])
        image = torch.rand(1, 3, 16, 16, device=device, dtype=dtype)
        noise = torch.zeros(1, 2, 16, 16, device=device, dtype=dtype)
        noise[:, 0] = -3 / 8  # content moves 3 px to the right
        params = aug.forward_parameters(image.shape)
        params[0].data["noise"] = noise
        box = torch.tensor([[[10.0, 2.0, 15.0, 6.0], [13.5, 2.0, 15.0, 6.0]]], device=device, dtype=dtype)
        # Only a bare key keeps a box moved wholly outside, on the border with zero width.
        _, output = aug(image, box, params=params)
        expected = torch.tensor([[[13.0, 2.0, right, 6.0], outside]], device=device, dtype=dtype)
        self.assert_close(output, expected, rtol=0, atol=1e-4)

    def test_elastic_clips_a_pickled_inclusive_box_to_the_pixel_centres_4420(self, device, dtype):
        # A Boxes object pickled before #6710 holds inclusive corners, which end on the last pixel centre.
        elastic = K.RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), alpha=(1.0, 1.0), p=1.0)
        noise = torch.zeros(1, 2, 16, 16, device=device, dtype=dtype)
        noise[:, 0] = -3 / 8  # content moves 3 px to the right
        params = {"noise": noise, "batch_prob": torch.ones(1, device=device, dtype=dtype)}
        corners = torch.tensor([[[[10.0, 2.0], [15.0, 2.0], [15.0, 6.0], [10.0, 6.0]]]], device=device, dtype=dtype)
        moved = elastic.transform_boxes(Boxes._wrap(corners, "xyxy_plus", inclusive=True), params, elastic.flags)
        expected = torch.tensor([[[13.0, 2.0, 15.0, 6.0]]], device=device, dtype=dtype)
        self.assert_close(moved.to_tensor("xyxy_plus"), expected, rtol=0, atol=1e-4)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_elastic_frames_agree_on_one_draw_6710(self, align_corners, device, dtype):
        # The same annotations written in the edge and in the pixel-centre frame move alike through one draw, half a
        # pixel apart, also where the image clips a box, as they do through an affine matrix.
        if dtype in (torch.float16, torch.bfloat16):
            pytest.skip("compares positions tighter than the resolution of a half dtype")
        torch.manual_seed(0)
        elastic = K.RandomElasticTransform(
            kernel_size=(15, 15), sigma=(3.0, 3.0), alpha=(3.0, 3.0), align_corners=align_corners, p=1.0
        )
        image = torch.rand(2, 1, 48, 64, device=device, dtype=dtype)
        params = K.AugmentationSequential(elastic, data_keys=["input"]).forward_parameters(image.shape)

        def move(key, data):
            return K.AugmentationSequential(elastic, data_keys=["input", key])(image, data, params=params)[1]

        points = torch.tensor([[[5.0, 6.0], [31.0, 20.0], [62.5, 46.0]]], device=device, dtype=dtype).expand(2, 3, 2)
        moved = move("keypoints", points)
        self.assert_close(move("keypoints_edge", points + 0.5) - 0.5, moved, rtol=0, atol=1e-3)
        assert (moved - points).abs().max() > 0.5

        # The second box crosses the right and bottom borders.
        xyxy = torch.tensor([[[10.0, 12.0, 30.0, 40.0], [50.0, 35.0, 63.5, 47.5]]], device=device, dtype=dtype)
        xyxy = xyxy.expand(2, 2, 4)
        corners = xyxy[..., [0, 1, 2, 1, 2, 3, 0, 3]].reshape(2, 2, 4, 2)
        edge = move("bbox_xyxy_edge", xyxy + 0.5)
        assert (edge[:, 1, 2:] == torch.tensor([64.0, 48.0], device=device, dtype=dtype)).any()
        for key in ("bbox_xyxy_index", "bbox_xyxy"):
            self.assert_close(move(key, xyxy) + 0.5, edge, rtol=0, atol=1e-3)
        for key, shift in (("bbox_edge", 0.5), ("bbox_index", 0.0), ("bbox", 0.0)):
            actual = move(key, corners + shift)[..., [0, 2], :].flatten(-2) + 0.5 - shift
            self.assert_close(actual, edge, rtol=0, atol=1e-3)

    @pytest.mark.parametrize("key", ["bbox_edge", "bbox_index"])
    def test_elastic_boxes_take_any_vertex_order_6710(self, key, device, dtype):
        # Read in the given order, a crossed quadrilateral has its diagonals in place of two edges.
        torch.manual_seed(0)
        elastic = K.RandomElasticTransform(kernel_size=(15, 15), sigma=(3.0, 3.0), alpha=(3.0, 3.0), p=1.0)
        aug = K.AugmentationSequential(elastic, data_keys=["input", key])
        image = torch.rand(1, 1, 48, 64, device=device, dtype=dtype)
        box = torch.tensor([[[[10.0, 12.0], [40.0, 12.0], [40.0, 40.0], [10.0, 40.0]]]], device=device, dtype=dtype)
        expected = aug(image, box)[1]
        for order in ([0, 2, 1, 3], [3, 1, 0, 2], [2, 3, 0, 1]):
            self.assert_close(aug(image, box[:, :, order], params=aug._params)[1], expected, rtol=0, atol=0)

    @pytest.mark.parametrize("arrangement", ["nested", "video"])
    def test_elastic_keypoints_in_nested_and_video_containers_4420(self, arrangement, device, dtype):
        flip = K.RandomHorizontalFlip(p=0.0)
        elastic = K.RandomElasticTransform(kernel_size=(9, 9), sigma=(2.0, 2.0), alpha=(3.0, 3.0), p=1.0)
        image = torch.rand(2, 3, 16, 20, device=device, dtype=dtype)
        keypoints = torch.tensor([[[3.0, 4.0], [9.5, 8.0]], [[12.0, 6.0], [5.0, 11.5]]], device=device, dtype=dtype)
        if arrangement == "nested":
            aug = K.AugmentationSequential(flip, K.ImageSequential(elastic), data_keys=["input", "keypoints"])
        else:
            aug = K.AugmentationSequential(K.VideoSequential(flip, elastic), data_keys=["input", "keypoints"])
            image = torch.rand(2, 3, 3, 16, 20, device=device, dtype=dtype)
            keypoints = keypoints.unsqueeze(1).expand(2, 3, 2, 2).clone()
        _, output = aug(image, keypoints)
        assert output.shape == keypoints.shape
        assert (output - keypoints).abs().max() > 0.1

    @staticmethod
    def _elastic_marker_scene(p, extra_args, device, dtype, batch=1):
        # One bright pixel at (8, 8) and a field that moves it 2 px to the left: 0.25 * 16 / 2 pixels.
        elastic = K.RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), p=p)
        aug = K.AugmentationSequential(
            elastic, data_keys=["input", "keypoints", "bbox_xyxy_index"], extra_args=extra_args
        )
        image = torch.zeros(batch, 1, 16, 16, device=device, dtype=dtype)
        image[..., 8, 8] = 1
        points = torch.tensor([[[8.0, 8.0]]], device=device, dtype=dtype).repeat(batch, 1, 1)
        boxes = torch.tensor([[[6.0, 6.0, 10.0, 10.0]]], device=device, dtype=dtype).repeat(batch, 1, 1)
        params = aug.forward_parameters(image.shape)
        params[0].data["batch_prob"] = torch.ones(batch, device=device, dtype=dtype)
        params[0].data["noise"] = torch.zeros(batch, 2, 16, 16, device=device, dtype=dtype)
        params[0].data["noise"][:, 0] = 0.25
        return aug, image, points, boxes, params

    @staticmethod
    def _elastic_overrides(name, device, dtype):
        # Each entry: sampled gate, INPUT override, x and y shift in pixels of the content.
        if name == "none":
            return 1.0, {}, (-2.0, 0.0)
        if name == "gate_off":
            return 1.0, {"batch_prob": torch.zeros(1, device=device, dtype=dtype)}, (0.0, 0.0)
        if name == "gate_on":
            return 0.0, {"batch_prob": torch.ones(1, device=device, dtype=dtype)}, (-2.0, 0.0)
        if name == "zero_alpha":
            return 1.0, {"alpha": (0.0, 0.0)}, (0.0, 0.0)
        if name == "double_alpha":
            return 1.0, {"alpha": (2.0, 1.0)}, (-4.0, 0.0)
        if name == "align_corners":
            return 1.0, {"align_corners": True}, (-1.875, 0.0)
        noise = torch.zeros(1, 2, 16, 16, device=device, dtype=dtype)
        if name == "noise":
            noise[:, 1] = 0.25
            return 1.0, {"noise": noise}, (0.0, -2.0)
        # A flat 1 x 3 kernel averages one column in three at 0.75 to 0.25 everywhere.
        noise[:, 1, :, ::3] = 0.75
        return 1.0, {"noise": noise, "kernel_size": (1, 3), "sigma": (1000.0, 1000.0)}, (0.0, -2.0)

    @pytest.mark.parametrize("replay", ["paired", "annotations"])
    @pytest.mark.parametrize(
        "override", ["none", "gate_off", "gate_on", "zero_alpha", "double_alpha", "align_corners", "noise", "kernel"]
    )
    def test_elastic_annotations_follow_the_image_overrides_4420(self, override, replay, device, dtype):
        gate, options, shift = self._elastic_overrides(override, device, dtype)
        extra_args = {DataKey.INPUT: options}
        aug, image, points, boxes, params = self._elastic_marker_scene(0.5, extra_args, device, dtype)
        params[0].data["batch_prob"].fill_(gate)
        noise = params[0].data["noise"].clone()
        moved_image, moved_points, moved_boxes = aug(image, points, boxes, params=params)
        if replay == "annotations":
            # A second pipeline never saw the image, so nothing recorded by the image call can help it.
            fresh = self._elastic_marker_scene(0.5, extra_args, device, dtype)[0]
            keys = ["keypoints", "bbox_xyxy_index"]
            moved_points, moved_boxes = fresh(points, boxes, params=params, data_keys=keys)
        dx, dy = shift
        offset = torch.tensor([dx, dy], device=device, dtype=dtype)
        self.assert_close(moved_points, points + offset, rtol=0, atol=1e-2)
        self.assert_close(moved_boxes, boxes + offset.repeat(2), rtol=0, atol=1e-2)
        # The bright pixel is the independent witness of where the image went.
        assert moved_image[0, 0].argmax().item() == 16 * round(8 + dy) + round(8 + dx)
        if shift == (0.0, 0.0):
            self.assert_close(moved_image, image)
        # An override belongs to the call. It is not written into the draw.
        assert params[0].data["batch_prob"].tolist() == [gate]
        self.assert_close(params[0].data["noise"], noise, rtol=0, atol=0)

    @pytest.mark.parametrize("replay", ["paired", "annotations"])
    def test_elastic_annotations_follow_per_sample_gate_overrides_4420(self, replay, device, dtype):
        gates = torch.tensor([1.0, 0.0, 1.0, 0.0], device=device, dtype=dtype)
        extra_args = {DataKey.INPUT: {"batch_prob": gates}}
        aug, image, points, boxes, params = self._elastic_marker_scene(0.5, extra_args, device, dtype, batch=4)
        params[0].data["batch_prob"] = torch.tensor([1.0, 1.0, 0.0, 0.0], device=device, dtype=dtype)
        if replay == "paired":
            moved_image, moved_points, moved_boxes = aug(image, points, boxes, params=params)
            assert moved_image.flatten(1).argmax(dim=1).tolist() == [134, 136, 134, 136]
        else:
            moved_points, moved_boxes = aug(points, boxes, params=params, data_keys=["keypoints", "bbox_xyxy_index"])
        assert moved_points[:, 0, 0].round().tolist() == [6.0, 8.0, 6.0, 8.0]
        assert moved_boxes[:, 0, 0].round().tolist() == [4.0, 6.0, 4.0, 6.0]
        assert moved_boxes[:, 0, 2].round().tolist() == [8.0, 10.0, 8.0, 10.0]

    def test_elastic_annotation_replay_does_not_save_the_image_overrides_4420(self, device, dtype):
        # Only an image call may write its overrides into the draw, as for the thin plate spline.
        gate = torch.zeros(1, device=device, dtype=dtype)
        extra_args = {DataKey.INPUT: {"batch_prob": gate, "save_kwargs": True}}
        aug, _, points, boxes, params = self._elastic_marker_scene(0.5, extra_args, device, dtype)
        params[0].data["batch_prob"] = torch.ones(1, device=device, dtype=dtype)
        moved_points, moved_boxes = aug(points, boxes, params=params, data_keys=["keypoints", "bbox_xyxy_index"])
        self.assert_close(moved_points, points)
        self.assert_close(moved_boxes, boxes)
        assert params[0].data["batch_prob"].tolist() == [1.0]

    def test_elastic_at_p1_ignores_a_gate_override_for_every_key_4420(self, device, dtype):
        # With p=1 the image warp does not read ``batch_prob`` (#5585), so its annotations must move too.
        extra_args = {DataKey.INPUT: {"batch_prob": torch.zeros(1, device=device, dtype=dtype)}}
        aug, image, points, boxes, params = self._elastic_marker_scene(1.0, extra_args, device, dtype)
        moved_image, moved_points, moved_boxes = aug(image, points, boxes, params=params)
        assert moved_image[0, 0].argmax().item() == 134
        self.assert_close(moved_points, points + torch.tensor([-2.0, 0.0], device=device, dtype=dtype))
        self.assert_close(moved_boxes, boxes + torch.tensor([-2.0, 0.0] * 2, device=device, dtype=dtype))

    @pytest.mark.parametrize("option", ["batch_prob", "alpha", "align_corners"])
    def test_elastic_ignores_overrides_under_a_coordinate_key_4420(self, option, device, dtype):
        # Such an entry would move the annotations through another field than the image.
        value = {"batch_prob": torch.zeros(1, device=device, dtype=dtype), "alpha": (0.0, 0.0), "align_corners": True}
        extra_args = {key: {option: value[option]} for key in (DataKey.KEYPOINTS, DataKey.BBOX_XYXY_INDEX)}
        aug, image, points, boxes, params = self._elastic_marker_scene(0.5, extra_args, device, dtype)
        moved_image, moved_points, moved_boxes = aug(image, points, boxes, params=params)
        assert moved_image[0, 0].argmax().item() == 134
        self.assert_close(moved_points, points + torch.tensor([-2.0, 0.0], device=device, dtype=dtype))
        self.assert_close(moved_boxes, boxes + torch.tensor([-2.0, 0.0] * 2, device=device, dtype=dtype))

    @pytest.mark.parametrize("key", [DataKey.INPUT, DataKey.KEYPOINTS])
    def test_elastic_policy_operation_moves_keypoints_without_overrides_4420(self, key, device, dtype):
        # A policy operation gives its image no overrides, so its keypoints must not get them either.
        from kornia.augmentation.auto import PolicySequential
        from kornia.augmentation.auto.operations.base import OperationBase

        elastic = K.RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), p=1.0)
        policy = PolicySequential(OperationBase(elastic))
        aug = K.AugmentationSequential(
            policy, data_keys=["input", "keypoints"], extra_args={key: {"alpha": (0.0, 0.0)}}
        )
        image = torch.zeros(1, 1, 16, 16, device=device, dtype=dtype)
        image[..., 8, 8] = 1
        points = torch.tensor([[[8.0, 8.0]]], device=device, dtype=dtype)
        params = aug.forward_parameters(image.shape)
        params[0].data[0].data["noise"] = torch.full((1, 2, 16, 16), 0.25, device=device, dtype=dtype)
        moved_image, moved_points = aug(image, points, params=params)
        assert moved_image[0, 0].argmax().item() == 16 * 6 + 6
        self.assert_close(moved_points, points - 2.0)

    @pytest.mark.parametrize("arrangement", ["image", "augmentation", "repeated", "video"])
    @pytest.mark.parametrize("option", ["batch_prob", "alpha"])
    def test_elastic_annotations_follow_the_image_overrides_in_nested_containers_4420(
        self, arrangement, option, device, dtype
    ):
        # The flip has a sampled gate of one and no ``alpha``: only a gate override may stop it.
        flip = K.RandomHorizontalFlip(p=0.5)
        elastic = K.RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), p=0.5)
        frames = 2 if arrangement == "video" else 1
        gate = torch.zeros(frames, device=device, dtype=dtype)
        extra_args = {DataKey.INPUT: {"batch_prob": gate} if option == "batch_prob" else {"alpha": (0.0, 0.0)}}
        if arrangement == "video":
            child = K.VideoSequential(flip, elastic)
        elif arrangement == "augmentation":
            child = K.AugmentationSequential(flip, K.ImageSequential(elastic))
        else:
            child = K.ImageSequential(flip, elastic)
        aug = K.AugmentationSequential(child, data_keys=["input", "keypoints"], extra_args=extra_args)
        image = torch.zeros(1, 1, 16, 16, device=device, dtype=dtype)
        image[..., 8, 4] = 1
        points = torch.tensor([[[4.0, 8.0]]], device=device, dtype=dtype)
        if arrangement == "video":
            image, points = image[:, None].repeat(1, 2, 1, 1, 1), points[:, None].repeat(1, 2, 1, 1)
        params = aug.forward_parameters(image.shape)

        def fill(items):
            for item in items:
                if isinstance(item.data, list):
                    fill(item.data)
                    continue
                item.data["batch_prob"] = torch.ones(frames, device=device, dtype=dtype)
                if "noise" in item.data:
                    item.data["noise"] = torch.full((frames, 2, 16, 16), 0.25, device=device, dtype=dtype)

        fill(params)
        if arrangement == "repeated":
            params = [ParamItem(params[0].name, [*params[0].data, *params[0].data])]
        moved_image, moved_points = aug(image, points, params=params)
        # One flip maps x = 4 to 11. Two flips, or a closed gate, leave it at 4.
        x = 11 if option == "alpha" and arrangement != "repeated" else 4
        expected = torch.tensor([float(x), 8.0], device=device, dtype=dtype).expand_as(points)
        assert moved_image.reshape(frames, -1).argmax(dim=1).tolist() == [16 * 8 + x] * frames
        self.assert_close(moved_points, expected, rtol=0, atol=1e-2)
        replayed = aug(points, params=params, data_keys=["keypoints"])
        self.assert_close(replayed, moved_points, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "align_corners,image_override,mask_override,image_col,mask_col",
        [
            (True, None, None, 2, 2),
            (False, None, None, 1, 1),
            (True, None, False, 2, 1),
            (False, None, True, 1, 2),
            (True, False, None, 1, 1),
            (False, True, None, 2, 2),
            (True, False, True, 1, 2),
            (False, True, False, 2, 1),
        ],
    )
    def test_convention_elastic_mask_align_corners(
        self, align_corners, image_override, mask_override, image_col, mask_col, device, dtype
    ):
        # With width 6 a displacement of 0.55 samples 1.375 pixels to the right for aligned corners
        # and 1.65 otherwise. Nearest moves the stripe at x=3 left by one or two pixels respectively.
        image = torch.zeros(1, 1, 5, 6, device=device, dtype=dtype)
        image[..., 3] = 1
        extra_args = None
        if image_override is not None or mask_override is not None:
            extra_args = {DataKey.MASK: {"resample": "nearest", "align_corners": mask_override}}
            if image_override is not None:
                extra_args[DataKey.INPUT] = {"align_corners": image_override}
        aug = K.AugmentationSequential(
            K.RandomElasticTransform(
                kernel_size=(1, 1), alpha=(0.55, 0.0), resample="nearest", align_corners=align_corners, p=1.0
            ),
            data_keys=["input", "mask"],
            extra_args=extra_args,
        )
        params = aug.forward_parameters(image.shape)
        params[0].data["noise"].fill_(1.0)
        output, mask = aug(image, image.clone(), params=params)
        expected = torch.zeros_like(image)
        expected[..., image_col] = 1
        self.assert_close(output, expected)
        expected_mask = torch.zeros_like(image)
        expected_mask[..., mask_col] = 1
        self.assert_close(mask, expected_mask)

    def test_nested_elastic_masks_replay_image_alignment(self, device, dtype):
        # The image override reaches the elastic child even in mask-only replay before the first image call.
        child = K.RandomElasticTransform(
            kernel_size=(1, 1), alpha=(0.55, 0.0), resample="nearest", align_corners=True, p=1.0
        )
        # The affine sibling keeps its own mask alignment. Reflection makes the two settings differ at (0, 0).
        sibling = K.RandomAffine(
            degrees=(45.0, 45.0), padding_mode="reflection", resample="nearest", align_corners=True, p=1.0
        )
        aug = K.AugmentationSequential(
            K.ImageSequential(child, sibling),
            data_keys=["input", "mask"],
            extra_args={DataKey.INPUT: {"align_corners": False}, DataKey.MASK: {"resample": "nearest"}},
        )
        image = torch.zeros(1, 1, 5, 6, device=device, dtype=dtype)
        image[..., 3] = 1
        params = aug.forward_parameters(image.shape)
        params[0].data[0].data["noise"].fill_(1.0)
        replay = aug(image, data_keys=["mask"], params=params)
        output, masks = aug(image, [image[0]], params=params)

        # The elastic shift puts the stripe at x = 3 - round(0.55 * 6 / 2) = 1. Undo the clockwise
        # 45-degree rotation about (2.5, 2): the source column is u = 2.5 + (x + y - 4.5) / sqrt(2).
        # round(u) == 1 for x + y in {2, 3}. At (0, 0), u = -0.682 reflects about -0.5 to -0.318
        # for the image (column 0) and about 0 to 0.682 for the mask (column 1).
        expected_image = image.new_tensor(
            [[0, 0, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        ).reshape_as(image)
        expected_mask = image.new_tensor(
            [[1, 0, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        ).reshape_as(image)
        self.assert_close(output, expected_image)
        self.assert_close(replay, expected_mask)
        self.assert_close(masks[0], expected_mask)
        assert child.flags["align_corners"] is True
        assert sibling.flags["align_corners"] is True
        assert "align_corners" not in aug.extra_args[DataKey.MASK]

    def test_convention_non_rigid_augmentation_masks_4420(self, device, dtype):
        # Seed zero and a checkerboard with a stronger displacement expose both the image and mask warp.
        torch.manual_seed(0)
        aug = K.AugmentationSequential(
            K.RandomElasticTransform(p=1.0, alpha=(5.0, 5.0), sigma=(4.0, 4.0)), data_keys=["input", "mask"]
        )
        img = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(torch.arange(6, device=device), torch.arange(8, device=device), indexing="ij")
        mask = ((yy + xx) % 2).to(dtype).expand(2, 1, 6, 8).clone()
        out_img, out_mask = aug(img, mask)
        assert (out_img - img).abs().max().item() > 0.1  # the image really moved
        assert (out_mask != mask).sum().item() > 0  # and so did the mask, through the same displacement field

    @pytest.mark.parametrize("data_style", ["image", "list", "dict", "dict_mask_first"])
    def test_show_and_save_render_a_detached_image_4835(self, data_style, tmp_path, device, dtype):
        # `.show()` / `.save()` render the cache through `.numpy()`, so it must hold the augmented image
        # alone and detached: the raw forward output keeps the autograd graph and, for several data keys,
        # is a list or a dict. It stays on the input device; the helpers move it to the CPU themselves.
        from PIL import Image as PILImage

        image = torch.rand(2, 3, 6, 8, device=device, dtype=dtype, requires_grad=True)
        mask = torch.rand(2, 1, 6, 8, device=device, dtype=dtype)
        if data_style == "image":
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0))
            out_image = aug(image)
        elif data_style == "list":
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
            out_image, _ = aug(image, mask)
        elif data_style == "dict":
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
            out_image = aug({"image": image, "mask": mask})["image"]
        else:  # the image is not the first key, so the cache must pick it by its position
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
            out_image = aug({"mask": mask, "image": image})["image"]

        assert out_image.requires_grad  # the returned image still carries the graph
        cached = aug._output_image
        assert isinstance(cached, torch.Tensor)
        assert not cached.requires_grad
        assert cached.device == out_image.device  # no device-to-host copy in the forward pass
        self.assert_close(cached, out_image.detach())

        assert isinstance(aug.show(display=False), PILImage.Image)
        path = tmp_path / "augmented.jpg"
        aug.save(name=str(path))
        assert path.is_file()

    @pytest.mark.parametrize("no_image_style", ["dict", "data_keys"])
    def test_show_and_save_reject_a_call_that_carried_no_image_4835(self, no_image_style, tmp_path, device, dtype):
        # A call whose data keys hold no `DataKey.INPUT` augments no image, so there is nothing to
        # render: neither the mask that came out nor the raw container output may be cached. Both
        # helpers report the empty cache instead. `forward` only accepts such a call when `params`
        # are supplied, since it otherwise has no image to sample them from.
        mask = torch.rand(2, 1, 6, 8, device=device, dtype=dtype)
        if no_image_style == "dict":
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
            params = aug.forward_parameters((2, 3, 6, 8))
            out = aug({"mask": mask}, params=params)
            assert set(out) == {"mask"}
        else:
            aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
            params = aug.forward_parameters((2, 3, 6, 8))
            out = aug(mask, data_keys=["mask"], params=params)
            assert isinstance(out, torch.Tensor)

        assert aug._output_image is None
        for helper in (lambda: aug.show(display=False), lambda: aug.save(name=str(tmp_path / "none.jpg"))):
            with pytest.raises(ValueError, match="No pre-computed images found"):
                helper()


class TestAugmentationSequentialReplay:
    @pytest.mark.parametrize("edit_in_place", [False, True])
    def test_annotation_replay_uses_edited_params(self, device, dtype, edit_in_place):
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            image = torch.rand(2, 1, 16, 16, device=device, dtype=dtype)
            keypoints = torch.tensor([[[3.0, 4.0]], [[3.0, 4.0]]], device=device, dtype=dtype)
            aug = K.AugmentationSequential(K.RandomAffine(30.0, p=0.5), data_keys=["input", "keypoints"])
            params = aug.forward_parameters(image.shape)
            first_gate = torch.tensor([True, False], device=device)
            second_gate = torch.tensor([False, True], device=device)
            params[0].data["batch_prob"] = first_gate.clone()
            aug(image, keypoints, params=params)

            if edit_in_place:
                params[0].data["batch_prob"][:] = second_gate
            else:
                params[0].data["batch_prob"] = second_gate

            replayed = aug(keypoints, params=params, data_keys=["keypoints"])
            moved = [(replayed[i] - keypoints[i]).abs().max() > 1e-4 for i in range(2)]
            assert [bool(value) for value in moved] == [False, True]

    def test_annotation_replay_after_repeated_replacements(self, device, dtype):
        # Each replacement frees the previous tensor, and the next one can take its address, so a cache keyed by
        # ``id()`` would see the tensor recorded by the image call again. Repeat to make an address reuse likely.
        image = torch.rand(2, 1, 16, 16, device=device, dtype=dtype)
        keypoints = torch.tensor([[[3.0, 4.0]], [[9.0, 12.0]]], device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomAffine(30.0, p=1.0), data_keys=["input", "keypoints"])
        for _ in range(10):
            params = aug.forward_parameters(image.shape)
            aug(image, keypoints, params=params)
            params[0].data["angle"] = params[0].data["angle"] * 0
            params[0].data["angle"] = params[0].data["angle"] + 10.0
            replayed = aug(keypoints, params=params, data_keys=["keypoints"])
            _, expected = aug(image, keypoints, params=params)
            assert_close(replayed, expected)

    def test_annotation_replay_with_inference_tensors(self, monkeypatch):
        # Inference tensors have no version counter: a replaced value is still seen, and the annotations of one call
        # still share the image's matrix instead of recomputing one each.
        calls = []
        generate = K.RandomAffine.generate_transformation_matrix

        def counted(self, *args, **kwargs):
            calls.append(None)
            return generate(self, *args, **kwargs)

        monkeypatch.setattr(K.RandomAffine, "generate_transformation_matrix", counted)
        with torch.inference_mode():
            image = torch.rand(2, 1, 16, 16)
            keypoints = torch.tensor([[[3.0, 4.0]], [[3.0, 4.0]]])
            boxes = torch.tensor([[[2.0, 4.0, 6.0, 8.0]]]).expand(2, -1, -1)
            data_keys = ["input", "mask", "bbox_xyxy", "keypoints"]
            aug = K.AugmentationSequential(K.RandomAffine(30.0, p=0.5), data_keys=data_keys)
            params = aug.forward_parameters(image.shape)
            params[0].data["batch_prob"] = torch.tensor([True, False])
            aug(image, image, boxes, keypoints, params=params)
            assert len(calls) == 1
            params[0].data["batch_prob"] = torch.tensor([False, True])
            replayed = aug(keypoints, params=params, data_keys=["keypoints"])
            moved = [(replayed[i] - keypoints[i]).abs().max() > 1e-4 for i in range(2)]
            assert [bool(value) for value in moved] == [False, True]

    def test_annotation_replay_uses_matrices_from_params(self, device, dtype):
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            image = torch.rand(1, 1, 16, 16, device=device, dtype=dtype)
            mask = torch.zeros_like(image)
            mask[..., 4:8, 2:6] = 1
            boxes = torch.tensor([[[2.0, 4.0, 6.0, 8.0]]], device=device, dtype=dtype)
            keypoints = torch.tensor([[[3.0, 5.0]]], device=device, dtype=dtype)
            data_keys = ["input", "mask", "bbox_xyxy", "keypoints"]
            aug = K.AugmentationSequential(K.RandomAffine(45.0, translate=(0.2, 0.2), p=1.0), data_keys=data_keys)

            first = aug(image, mask, boxes, keypoints)
            params = aug._params
            expected_inverse = aug.inverse(*first, params=params)

            aug(
                torch.rand(2, 1, 16, 16, device=device, dtype=dtype),
                mask.expand(2, -1, -1, -1),
                boxes.expand(2, -1, -1),
                keypoints.expand(2, -1, -1),
            )

            replayed = aug(mask, boxes, keypoints, params=params, data_keys=data_keys[1:])
            assert_close(replayed[0], first[1])
            assert_close(replayed[1], first[2])
            assert_close(replayed[2], first[3])

            actual_inverse = aug.inverse(*first, params=params)
            for actual, expected in zip(actual_inverse, expected_inverse):
                assert_close(actual, expected)

    def test_annotations_reuse_the_matrix_of_the_image_call(self, device, dtype, monkeypatch):
        # Within one call the image records its matrix next to the params dict it was given, and the mask, box and
        # keypoint handlers reuse it instead of recomputing one matrix each. The inverse recomputes the image's matrix
        # once, as an image-only inverse does, and its annotation handlers reuse the recorded one.
        calls = []
        generate = K.RandomAffine.generate_transformation_matrix

        def counted(self, *args, **kwargs):
            calls.append(None)
            return generate(self, *args, **kwargs)

        monkeypatch.setattr(K.RandomAffine, "generate_transformation_matrix", counted)
        image = torch.zeros(2, 1, 16, 16, device=device, dtype=dtype)
        boxes = torch.tensor([[[2.0, 4.0, 6.0, 8.0]]], device=device, dtype=dtype).expand(2, -1, -1)
        keypoints = torch.tensor([[[3.0, 5.0]]], device=device, dtype=dtype).expand(2, -1, -1)
        aug = K.AugmentationSequential(
            K.RandomAffine(45.0, p=1.0), data_keys=["input", "mask", "bbox_xyxy", "keypoints"]
        )
        out = aug(image, image, boxes, keypoints)
        assert len(calls) == 1
        aug.inverse(*out)
        assert len(calls) == 2

    def test_annotation_replay_after_a_direct_leaf_call(self, device, dtype):
        # A child called on its own between the container call and the replay records another draw; the replay
        # must still use the params it is given.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            image = torch.rand(1, 1, 16, 16, device=device, dtype=dtype)
            keypoints = torch.tensor([[[3.0, 5.0]]], device=device, dtype=dtype)
            aug = K.AugmentationSequential(K.RandomAffine(45.0, p=1.0), data_keys=["input", "keypoints"])
            out_image, out_keypoints = aug(image, keypoints)
            params = aug._params
            aug[0](torch.rand(3, 1, 16, 16, device=device, dtype=dtype))
            _, back = aug.inverse(out_image, out_keypoints, params=params)
            assert_close(back, keypoints)

    def test_annotation_replay_of_an_oversized_padded_crop(self, device, dtype):
        # A crop larger than the padded canvas is scaled against that canvas. The replayed matrix must use the
        # unpadded input shape (``forward_input_shape`` minus ``padding_size``), or the keypoints shift.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            image = torch.rand(2, 1, 16, 16, device=device, dtype=dtype)
            keypoints = torch.tensor([[[3.0, 5.0], [9.0, 12.0]]], device=device, dtype=dtype).expand(2, -1, -1)
            aug = K.AugmentationSequential(K.RandomCrop((20, 22), padding=1, p=1.0), data_keys=["input", "keypoints"])

            # A forward call rejects the oversized crop (#4414), so draw its parameters for replay.
            def oversized_params(shape):
                return [
                    ParamItem(name, oversized_random_crop_params(crop, shape)) for name, crop in aug.named_children()
                ]

            params = oversized_params(image.shape)
            _, expected = aug(image, keypoints, params=params)
            other = torch.rand(3, 1, 15, 17, device=device, dtype=dtype)
            aug(other, keypoints[:1].expand(3, -1, -1), params=oversized_params(other.shape))
            replayed = aug(keypoints, params=params, data_keys=["keypoints"])
            assert_close(replayed, expected)

    @pytest.mark.parametrize(
        "layout",
        [
            "direct",
            "mixed",
            "custom_child",
            "color_and_affine",
            "nested_aug",
            "nested_subclass_with_sibling",
            "image_nested_aug",
        ],
    )
    def test_annotation_replay_matrix_after_other_image_call(self, layout, device, dtype):
        class CustomFlip(K.RandomHorizontalFlip):
            pass

        class Nested(K.AugmentationSequential):
            pass

        children = {
            "direct": lambda: (K.RandomAffine(30.0, p=1.0),),
            "mixed": lambda: (K.ImageSequential(K.RandomAffine(30.0, p=1.0)), K.RandomHorizontalFlip(p=1.0)),
            "custom_child": lambda: (CustomFlip(p=1.0),),
            "color_and_affine": lambda: (K.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0), K.RandomAffine(20.0, p=1.0)),
            "nested_aug": lambda: (K.AugmentationSequential(K.RandomAffine(30.0, p=1.0), data_keys=["input"]),),
            "nested_subclass_with_sibling": lambda: (
                Nested(K.RandomHorizontalFlip(p=1.0), data_keys=["input"]),
                K.RandomVerticalFlip(p=1.0),
            ),
            "image_nested_aug": lambda: (
                K.ImageSequential(K.AugmentationSequential(K.RandomAffine(30.0, p=1.0), data_keys=["input"])),
            ),
        }[layout]()
        aug = K.AugmentationSequential(*children, data_keys=["input", "keypoints"])
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            image_b2 = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
            kp_b2 = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
            _, expected_kp = aug(image_b2, kp_b2)
            saved_params = aug._params
            expected_matrix = aug.transform_matrix.clone()

            aug(torch.rand(3, 3, 16, 16, device=device, dtype=dtype), torch.rand(3, 4, 2, device=device, dtype=dtype))
            replayed_kp = aug(kp_b2, params=saved_params, data_keys=["keypoints"])
            assert_close(replayed_kp, expected_kp)
            assert aug.transform_matrix.shape == (2, 3, 3)
            assert_close(aug.transform_matrix, expected_matrix)

    def test_annotation_replay_preserves_subclass_override(self, device, dtype):
        class CustomSequential(K.AugmentationSequential):
            def transform_inputs(self, input, params, extra_args=None):
                output = super().transform_inputs(input, params, extra_args)
                vertical = input.new_tensor([[[1.0, 0.0, 0.0], [0.0, -1.0, 15.0], [0.0, 0.0, 1.0]]])
                self._transform_matrix = vertical @ self.transform_matrix
                return output.flip(-2)

        aug = K.AugmentationSequential(
            CustomSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input"]),
            data_keys=["input", "keypoints"],
        )
        image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        kp = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
        aug(image, kp)
        expected = aug.transform_matrix.clone()
        aug(kp, params=aug._params, data_keys=["keypoints"])
        assert_close(aug.transform_matrix, expected)

    def test_annotation_replay_3d_matrix_after_other_image_call(self, device, dtype):
        from testing.base import supports_bilinear_3d_grid_sample

        if not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("3D grid sampling is unsupported for this device/dtype.")
        aug = K.AugmentationSequential(K.RandomAffine3D(10.0, p=1.0), data_keys=["input", "class"])
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            aug(torch.rand(2, 1, 4, 8, 8, device=device, dtype=dtype), torch.tensor([0, 1], device=device))
            saved_params = aug._params
            expected_matrix = aug.transform_matrix.clone()

            aug(torch.rand(3, 1, 4, 8, 8, device=device, dtype=dtype), torch.tensor([0, 1, 2], device=device))
            aug(torch.tensor([0, 1], device=device), params=saved_params, data_keys=["class"])
            assert aug.transform_matrix.shape == (2, 4, 4)
            assert aug.transform_matrix.dtype == torch.float32
            # Class-only replay supplies integer tensors with no floating reference, so it rebuilds in float32.
            compare_dtype = dtype if dtype in (torch.float16, torch.bfloat16) else torch.float32
            assert_close(aug.transform_matrix.to(compare_dtype), expected_matrix.to(compare_dtype))

    @pytest.mark.parametrize("pattern", ["shared_direct", "shared_nested", "repeated_container"])
    def test_annotation_replay_repeated_child_matrix(self, pattern, device, dtype):
        shared = K.RandomAffine(45.0, p=1.0)
        if pattern == "shared_direct":
            aug = K.AugmentationSequential(shared, shared, data_keys=["input", "keypoints"])
        elif pattern == "shared_nested":
            aug = K.AugmentationSequential(
                K.AugmentationSequential(shared, shared, data_keys=["input"]), data_keys=["input", "keypoints"]
            )
        else:
            inner = K.AugmentationSequential(shared, data_keys=["input"])
            aug = K.AugmentationSequential(inner, inner, data_keys=["input", "keypoints"])

        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(0)
            image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
            kp = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
            _, expected_kp = aug(image, kp)
            saved_params = aug._params
            expected_matrix = aug.transform_matrix.clone()

            replayed_kp = aug(kp, params=saved_params, data_keys=["keypoints"])
            assert_close(replayed_kp, expected_kp)
            assert_close(aug.transform_matrix, expected_matrix)

    def test_annotation_replay_repeated_fisheye_container_matrix(self, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("2D bilinear grid sampling is unsupported for this device/dtype.")
        # Repeated child where only the first draw invokes RandomFisheye must not overwrite _matrix_params
        # belonging to the later draw.
        bound = torch.tensor([-0.3, 0.3], device=device, dtype=dtype)
        dist = torch.tensor([0.9, 1.0], device=device, dtype=dtype)
        fisheye = K.RandomFisheye(bound, bound, dist, p=1.0)
        flip = K.RandomHorizontalFlip(p=0.5)
        inner = K.AugmentationSequential(fisheye, flip, data_keys=["input"], random_apply=True)
        outer = K.AugmentationSequential(inner, inner, data_keys=["input", "mask"])
        image = torch.rand(1, 3, 16, 16, device=device, dtype=dtype)
        mask = torch.ones(1, 1, 16, 16, device=device, dtype=dtype)
        shape = torch.tensor(image.shape, device=device)
        d0 = [
            ParamItem("RandomFisheye_0", fisheye.forward_parameters(image.shape)),
            ParamItem(
                "RandomHorizontalFlip_1",
                {"batch_prob": torch.tensor([True], device=device), "forward_input_shape": shape},
            ),
        ]
        d1 = [
            ParamItem(
                "RandomHorizontalFlip_1",
                {"batch_prob": torch.tensor([False], device=device), "forward_input_shape": shape},
            ),
        ]
        outer(
            image,
            mask,
            params=[ParamItem("AugmentationSequential_0", d0), ParamItem("AugmentationSequential_1", d1)],
        )
        expected_matrix = outer.transform_matrix.clone()
        outer(mask, params=outer._params, data_keys=["mask"])
        assert_close(outer.transform_matrix, expected_matrix)

    @pytest.mark.parametrize("nested", [False, True])
    def test_annotation_replay_edited_params_matrix(self, nested, device, dtype):
        affine = K.RandomAffine(30.0, p=1.0)
        aug = K.AugmentationSequential(
            K.AugmentationSequential(affine, data_keys=["input"]) if nested else affine,
            data_keys=["input", "keypoints"],
        )
        image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        kp = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
        aug(image, kp)
        params = aug._params
        target = params[0].data[0].data if nested else params[0].data
        target["angle"].fill_(90.0)

        replayed_kp = aug(kp, params=params, data_keys=["keypoints"])
        replay_matrix = aug.transform_matrix.clone()
        _, expected_kp = aug(image, kp, params=params)
        assert_close(replayed_kp, expected_kp)
        assert_close(replay_matrix, aug.transform_matrix)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="MPS does not support float64")
    def test_annotation_replay_matrix_float64_reference(self, device, dtype):
        image = torch.rand(2, 3, 16, 16, device=device, dtype=torch.float64)
        kp = torch.rand(2, 4, 2, device=device, dtype=torch.float64) * 10.0
        labels = torch.tensor([0, 1], device=device)

        # Label before keypoints keeps float64 precision on the replay matrix.
        mixed_keys = K.AugmentationSequential(K.RandomAffine(20.0, p=1.0), data_keys=["input", "class", "keypoints"])
        mixed_keys(image, labels, kp)
        saved = mixed_keys._params
        expected = mixed_keys.transform_matrix.clone()
        mixed_keys(
            torch.rand(3, 3, 16, 16, device=device, dtype=torch.float64),
            torch.tensor([0, 1, 2], device=device),
            torch.rand(3, 4, 2, device=device, dtype=torch.float64),
        )
        mixed_keys(labels, kp, params=saved, data_keys=["class", "keypoints"])
        assert mixed_keys.transform_matrix.dtype == torch.float64
        assert_close(mixed_keys.transform_matrix, expected)

    def test_annotation_replay_matrix_reference_and_extra_args(self, device, dtype):
        image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        kp = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0

        mask_seq = K.AugmentationSequential(K.RandomAffine(20.0, p=1.0), data_keys=["input", "mask"])
        mask_seq(torch.rand(0, 3, 16, 16, device=device, dtype=dtype), [])
        empty_params = mask_seq._params
        mask_seq(image, [torch.ones(1, 16, 16, device=device, dtype=dtype) for _ in range(2)])
        assert mask_seq([], params=empty_params, data_keys=["mask"]) == []
        assert mask_seq.transform_matrix.shape == (0, 3, 3)

        resize_seq = K.AugmentationSequential(
            K.Resize((8, 12)),
            K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input"]),
            data_keys=["input", "keypoints"],
            extra_args={DataKey.INPUT: {"align_corners": False}},
        )
        _, expected_kp = resize_seq(image, kp)
        resize_params = resize_seq._params
        resize_matrix = resize_seq.transform_matrix.clone()
        resize_seq(
            torch.rand(3, 3, 16, 16, device=device, dtype=dtype), torch.rand(3, 4, 2, device=device, dtype=dtype)
        )
        replayed_kp = resize_seq(kp, params=resize_params, data_keys=["keypoints"])
        assert_close(replayed_kp, expected_kp)
        assert_close(resize_seq.transform_matrix, resize_matrix)
        inv_tol = {"atol": 5e-2, "rtol": 5e-2} if dtype in (torch.float16, torch.bfloat16) else {}
        assert_close(resize_seq.inverse(replayed_kp, params=resize_params, data_keys=["keypoints"]), kp, **inv_tol)

        # Direct, ImageSequential, and nested AugmentationSequential Resize keep INPUT align_corners=False on replay
        # and annotation-only inverse even after another image call.
        im_6x8 = torch.zeros(1, 1, 6, 8, device=device, dtype=dtype)
        pts_edge = torch.tensor([[[0.0, 0.0], [7.0, 5.0]]], device=device, dtype=dtype)
        box_edge = torch.tensor([[[0.0, 0.0, 8.0, 6.0]]], device=device, dtype=dtype)
        for child in (
            K.Resize((12, 16)),
            K.ImageSequential(K.Resize((12, 16))),
            K.AugmentationSequential(K.Resize((12, 16)), data_keys=["input"]),
        ):
            box_seq = K.AugmentationSequential(
                child,
                data_keys=["input", "keypoints_edge", "bbox_xyxy_edge"],
                extra_args={DataKey.INPUT: {"align_corners": False}},
            )
            _, joint_pts, joint_box = box_seq(im_6x8, pts_edge, box_edge)
            saved_resize = box_seq._params
            expected_box_mat = box_seq.transform_matrix.clone()
            box_seq(im_6x8, pts_edge, box_edge)
            rep_pts, rep_box = box_seq(
                pts_edge, box_edge, params=saved_resize, data_keys=["keypoints_edge", "bbox_xyxy_edge"]
            )
            assert_close(rep_pts, joint_pts)
            assert_close(rep_box, joint_box)
            # Edge-frame keypoints promote internally to at least float32, so the rebuilt matrix is at least float32.
            assert_close(box_seq.transform_matrix.to(dtype), expected_box_mat)
            inv_pts, inv_box = box_seq.inverse(
                rep_pts, rep_box, params=saved_resize, data_keys=["keypoints_edge", "bbox_xyxy_edge"]
            )
            assert_close(inv_pts, pts_edge)
            assert_close(inv_box, box_edge)

        # INPUT align_corners=False and default MASK NEAREST keep mask replay aligned with the image matrix.
        half_mask = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8)
        mask_resize_seq = K.AugmentationSequential(
            K.Resize((12, 16)),
            data_keys=["input", "mask"],
            extra_args={DataKey.INPUT: {"align_corners": False}, DataKey.MASK: {"resample": "NEAREST"}},
        )
        _, joint_mask = mask_resize_seq(im_6x8, half_mask)
        saved_mask_resize = mask_resize_seq._params
        expected_mask_mat = mask_resize_seq.transform_matrix.clone()
        mask_resize_seq(
            torch.zeros(2, 1, 6, 8, device=device, dtype=dtype), torch.ones(2, 1, 6, 8, device=device, dtype=dtype)
        )
        assert_close(mask_resize_seq(half_mask, params=saved_mask_resize, data_keys=["mask"]), joint_mask)
        assert_close(mask_resize_seq.transform_matrix, expected_mask_mat)

        # INPUT parameter overrides (plus combined nested mask & TPS replay and inference-mode override edits).
        angle = torch.tensor([90.0], device=device, dtype=dtype)
        for affine_child in (
            K.RandomAffine(0.0, p=1.0),
            K.AugmentationSequential(K.RandomAffine(0.0, p=1.0), data_keys=["input"]),
        ):
            affine_seq = K.AugmentationSequential(
                affine_child,
                data_keys=["input", "keypoints"],
                extra_args={DataKey.INPUT: {"angle": angle}},
            )
            _, affine_kp = affine_seq(image[:1], kp[:1])
            saved_affine = affine_seq._params
            expected_affine_mat = affine_seq.transform_matrix.clone()
            affine_seq(
                torch.rand(1, 3, 24, 24, device=device, dtype=dtype), torch.rand(1, 4, 2, device=device, dtype=dtype)
            )
            assert_close(affine_seq(kp[:1], params=saved_affine, data_keys=["keypoints"]), affine_kp)
            assert_close(affine_seq.transform_matrix, expected_affine_mat)
            assert_close(affine_seq.inverse(affine_kp, params=saved_affine, data_keys=["keypoints"]), kp[:1], **inv_tol)

        with torch.inference_mode():
            inf_angle = torch.tensor([90.0], device=device, dtype=dtype)
            inf_seq = K.AugmentationSequential(
                K.AugmentationSequential(K.RandomAffine(0.0, p=1.0), data_keys=["input"]),
                data_keys=["input", "keypoints"],
                extra_args={DataKey.INPUT: {"angle": inf_angle}},
            )
            inf_seq(image[:1], kp[:1])
            saved_inf = inf_seq._params
            inf_angle.fill_(0.0)
            inf_kp = inf_seq(kp[:1], params=saved_inf, data_keys=["keypoints"])
            assert_close(inf_kp, kp[:1])
            assert_close(inf_seq.transform_matrix, torch.eye(3, device=device, dtype=dtype).unsqueeze(0))

        # Combined TPS + nested mask & box replay with edited params.
        tps_seq = K.AugmentationSequential(
            K.RandomAffine(15.0, p=1.0),
            K.RandomThinPlateSpline(scale=0.1, p=1.0),
            data_keys=["input", "keypoints_edge", "bbox_xyxy_edge"],
        )
        tps_img = torch.rand(2, 3, 12, 16, device=device, dtype=dtype)
        tps_pts = torch.tensor([[[2.0, 2.0], [10.0, 8.0]], [[3.0, 3.0], [12.0, 9.0]]], device=device, dtype=dtype)
        tps_box = torch.tensor([[[2.0, 2.0, 10.0, 8.0]], [[3.0, 3.0, 12.0, 9.0]]], device=device, dtype=dtype)
        _, expected_tps_pts, expected_tps_box = tps_seq(tps_img, tps_pts, tps_box)
        saved_tps = tps_seq._params
        tps_seq(
            torch.rand(1, 3, 12, 16, device=device, dtype=dtype),
            tps_pts[:1],
            tps_box[:1],
        )
        rep_tps_pts, rep_tps_box = tps_seq(
            tps_pts, tps_box, params=saved_tps, data_keys=["keypoints_edge", "bbox_xyxy_edge"]
        )
        assert_close(rep_tps_pts, expected_tps_pts)
        assert_close(rep_tps_box, expected_tps_box)

    def test_annotation_replay_matrix_modes_and_export(self, device, dtype):
        from copy import deepcopy

        image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        kp = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
        labels = torch.tensor([0, 1], device=device)

        for inner_op, key, arg in [
            (K.RandomElasticTransform(p=1.0), "mask", torch.ones(2, 1, 16, 16, device=device, dtype=dtype)),
            (K.RandomThinPlateSpline(p=1.0), "class", labels),
            (K.ImageSequential(K.RandomHorizontalFlip(p=1.0)), "keypoints", kp),
        ]:
            inner = K.AugmentationSequential(inner_op, transformation_matrix_mode="rigid", data_keys=["input"])
            outer = K.AugmentationSequential(inner, data_keys=["input", key])
            p_rigid = outer.forward_parameters(image.shape)
            with pytest.raises(RuntimeError, match="rigid"):
                outer(arg, params=p_rigid, data_keys=[key])

        skip_seq = K.AugmentationSequential(
            K.RandomAffine(20.0, p=1.0), data_keys=["input", "keypoints"], transformation_matrix_mode="skip"
        )
        skip_seq(image, kp)
        skip_seq(kp, params=skip_seq._params, data_keys=["keypoints"])
        assert skip_seq.transform_matrix is None

        degrees = torch.nn.Parameter(torch.tensor([-15.0, 15.0], device=device, dtype=dtype))
        learnable_seq = K.AugmentationSequential(
            K.AugmentationSequential(K.RandomAffine(degrees, p=1.0), data_keys=["input"]),
            data_keys=["input", "keypoints"],
        )
        _, expected_kp = learnable_seq(image, kp)
        expected_mat = learnable_seq.transform_matrix.detach().clone()
        copied = deepcopy(learnable_seq)
        assert_close(copied(kp, params=copied._params, data_keys=["keypoints"]), expected_kp)
        assert_close(copied.transform_matrix, expected_mat)

        export_seq = K.AugmentationSequential(K.RandomAffine(20.0, p=1.0), data_keys=["input", "keypoints"])
        with patch("kornia.augmentation.container.augment.is_exporting", return_value=True):
            export_seq(image, kp)
        assert export_seq._matrix_params is None
        assert export_seq._matrix_params_snapshot is None

    def test_annotation_replay_matrix_autocast(self, device, dtype):
        aug = K.AugmentationSequential(
            K.RandomAffine(30.0, p=1.0), K.RandomHorizontalFlip(p=1.0), data_keys=["input", "keypoints"]
        )
        x2 = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        kp2 = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
        with autocast_for(device, dtype):
            aug(x2, kp2)
            saved = aug._params
            expected = aug.transform_matrix.clone()
            aug(torch.rand(3, 3, 16, 16, device=device, dtype=dtype), torch.rand(3, 4, 2, device=device, dtype=dtype))
            aug(kp2, params=saved, data_keys=["keypoints"])
            assert aug.transform_matrix.dtype == expected.dtype
            assert_close(aug.transform_matrix, expected)

    def test_annotation_replay_matrix_compile(self, device, dtype, torch_optimizer):
        aug = K.AugmentationSequential(
            K.RandomAffine(30.0, p=1.0),
            K.AugmentationSequential(K.RandomAffine(15.0, p=1.0), data_keys=["input"]),
            data_keys=["input", "keypoints"],
        )
        x2 = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        kp2 = torch.rand(2, 4, 2, device=device, dtype=dtype) * 10.0
        _, expected_kp = aug(x2, kp2)
        saved = aug._params
        expected_matrix = aug.transform_matrix.clone()
        aug(torch.rand(3, 3, 16, 16, device=device, dtype=dtype), torch.rand(3, 4, 2, device=device, dtype=dtype))
        compiled = torch_optimizer(aug, fullgraph=True)
        out_kp = compiled(kp2, params=saved, data_keys=["keypoints"])
        assert_close(out_kp, expected_kp)
        assert_close(aug.transform_matrix, expected_matrix)


class TestCrop3DShapePropagation(BaseTester):
    @pytest.mark.parametrize("batch", [0, 1, 2])
    @pytest.mark.parametrize(
        "first_type,nested", [(K.CenterCrop3D, False), (K.RandomCrop3D, False), (K.CenterCrop3D, True)]
    )
    @pytest.mark.parametrize("second_type", [K.CenterCrop3D, K.RandomCrop3D])
    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_downstream_canvas_and_replay(self, batch, first_type, nested, second_type, p, device, dtype):
        from copy import deepcopy

        from testing.base import supports_bilinear_3d_grid_sample

        if batch and not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("3D grid sampling is unsupported for this device/dtype.")
        image = torch.arange(batch * 8 * 10 * 12, device=device, dtype=dtype).reshape(batch, 1, 8, 10, 12)

        def make_seq():
            first = first_type((4, 5, 6), p=p)
            return K.AugmentationSequential(
                K.AugmentationSequential(first) if nested else first, second_type((2, 3, 4))
            )

        torch.manual_seed(17)
        expected = second_type((2, 3, 4))(first_type((4, 5, 6), p=p)(image))
        seq = make_seq()
        seen = []
        handle = seq[1].register_forward_pre_hook(lambda module, args: seen.append(args[0].shape))
        torch.manual_seed(17)
        actual = seq(image)
        handle.remove()
        self.assert_close(actual, expected)
        saved = deepcopy(seq._params)
        # A skipped crop keeps its input canvas; an empty batch has no sample to skip (#4429).
        canvas = (4, 5, 6) if p == 1.0 or batch == 0 else (8, 10, 12)
        assert seen == [torch.Size((batch, 1, *canvas))]
        assert tuple(saved[1].data["forward_input_shape"]) == seen[0]
        assert saved[1].data["output_size"].shape == (batch, 3)
        src = saved[1].data["src"]
        assert (src >= 0).all()
        assert (src < src.new_tensor(canvas[::-1])).all()
        seq(image)
        self.assert_close(seq(image, params=deepcopy(saved)), actual)
        self.assert_close(make_seq()(image, params=deepcopy(saved)), actual)

    @pytest.mark.parametrize("batch", [0, 2])
    def test_dynamo(self, batch, device, dtype, torch_optimizer):
        from testing.base import supports_bilinear_3d_grid_sample

        if batch and not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("3D grid sampling is unsupported for this device/dtype.")
        image = torch.arange(batch * 8 * 10 * 12, device=device, dtype=dtype).reshape(batch, 1, 8, 10, 12)
        first, second = K.CenterCrop3D((4, 5, 6)), K.CenterCrop3D((2, 3, 4))
        expected = second(first(image))
        seq = K.AugmentationSequential(first, second)
        self.assert_close(torch_optimizer(seq)(image), expected)

    def test_static_shape_does_not_read_scalars(self, device):
        from kornia.augmentation.container.image import _get_new_batch_shape

        shape = torch.Size((2, 1, 8, 10, 12))
        for op in (K.CenterCrop3D((4, 5, 6)), K.RandomCrop3D((4, 5, 6))):
            params = {key: value.to(device) for key, value in op.forward_parameters(shape).items()}
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                actual = _get_new_batch_shape(ParamItem("crop", params), shape, op)
            assert actual == (2, 1, 4, 5, 6)
            assert not any(event.key == "aten::_local_scalar_dense" for event in profiler.key_averages())

    @pytest.mark.parametrize(
        "make_op,expected",
        [
            pytest.param(lambda p: K.Resize((5, 6), p=p), (5, 6), id="Resize"),
            pytest.param(lambda p: K.Resize(5, p=p), (5, 7), id="Resize-side"),
            pytest.param(lambda p: K.CenterCrop((5, 6), p=p), (5, 6), id="CenterCrop"),
            pytest.param(lambda p: K.RandomCrop((5, 6), p=p), (5, 6), id="RandomCrop"),
            pytest.param(lambda p: K.RandomResizedCrop((5, 6), p=p), (5, 6), id="RandomResizedCrop"),
        ],
    )
    def test_static_shape_2d(self, make_op, expected, device):
        from kornia.augmentation.container.image import _get_new_batch_shape

        shape = torch.Size((2, 3, 10, 14))
        for p in (1.0, 0.0):
            op = make_op(p)
            params = {key: value.to(device) for key, value in op.forward_parameters(shape).items()}
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                actual = _get_new_batch_shape(ParamItem("op", params), shape, op)
            assert actual == ((2, 3, *expected) if p == 1.0 else shape)
            if p == 1.0:
                assert not any(event.key == "aten::_local_scalar_dense" for event in profiler.key_averages())

    @pytest.mark.parametrize("size", [4, (4, 4)])
    def test_resize_subclass_that_samples_its_size(self, size, device, dtype):
        # The next child has to get the size that the subclass draws and returns, not the one it was built with.
        class MultiScaleResize(K.Resize):
            def generate_parameters(self, batch_shape):
                return K.Resize(8).generate_parameters(batch_shape)

            def apply_transform(self, input, params, flags, transform=None):
                flags = {**flags, "size": tuple(params["output_size"][0].tolist())}
                return super().apply_transform(input, params, flags, transform)

        aug = K.AugmentationSequential(MultiScaleResize(size), K.CenterCrop(6))
        output = aug(torch.rand(2, 3, 10, 10, device=device, dtype=dtype))
        assert output.shape == (2, 3, 6, 6)
        assert aug._params[1].data["forward_input_shape"].tolist() == [2, 3, 8, 8]

    def test_center_crop_with_a_reassigned_size(self, device, dtype):
        crop = K.CenterCrop(4, cropping_mode="resample")
        crop.size = (8, 8)
        aug = K.AugmentationSequential(crop, K.CenterCrop(6))
        assert aug(torch.rand(2, 3, 10, 10, device=device, dtype=dtype)).shape == (2, 3, 6, 6)
        assert aug._params[1].data["forward_input_shape"].tolist() == [2, 3, 8, 8]

    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_export_shape_respects_static_crop_gate(self, p):
        from kornia.augmentation.container.image import _get_new_batch_shape

        shape = torch.Size((2, 1, 8, 10, 12))
        for crop in (K.CenterCrop3D, K.RandomCrop3D):
            op = crop((4, 5, 6), p=p)
            params = ParamItem("crop", op.forward_parameters(shape))
            with patch("kornia.augmentation.container.image.is_exporting", return_value=True):
                actual = _get_new_batch_shape(params, shape, op)
            assert actual == (shape if p == 0.0 else torch.Size((2, 1, 4, 5, 6)))

    @pytest.mark.parametrize("first_type", [K.CenterCrop3D, K.RandomCrop3D])
    @pytest.mark.parametrize("second_type", [K.CenterCrop3D, K.RandomCrop3D])
    def test_intermediate_probability_follows_gate(self, first_type, second_type, device, dtype):
        from testing.base import supports_bilinear_3d_grid_sample

        if not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("3D grid sampling is unsupported for this device/dtype.")
        image = torch.arange(2 * 8 * 10 * 12, device=device, dtype=dtype).reshape(2, 1, 8, 10, 12)
        canvases = set()
        for seed in range(6):
            torch.manual_seed(seed)
            expected = second_type((2, 3, 4))(first_type((4, 5, 6), p=0.5)(image))
            seq = K.AugmentationSequential(first_type((4, 5, 6), p=0.5), second_type((2, 3, 4)))
            torch.manual_seed(seed)
            self.assert_close(seq(image), expected)
            canvases.add(tuple(seq._params[1].data["forward_input_shape"].tolist()))
        # p < 1 reads the sampled gate; both outcomes must occur and each must set the next crop's canvas.
        assert canvases == {(2, 1, 4, 5, 6), (2, 1, 8, 10, 12)}

    @pytest.mark.parametrize("batch", [0, 2])
    def test_numpy_integer_size(self, batch, device, dtype):
        from kornia.augmentation.container.image import _get_new_batch_shape

        from testing.base import supports_bilinear_3d_grid_sample

        if batch and not supports_bilinear_3d_grid_sample(device, dtype):
            pytest.skip("3D grid sampling is unsupported for this device/dtype.")
        # The 3D crops accept NumPy integer sizes; the tracked shape must hold Python ints for the next generator.
        size = (np.int64(4), np.int64(5), np.int64(6))
        image = torch.arange(batch * 8 * 10 * 12, device=device, dtype=dtype).reshape(batch, 1, 8, 10, 12)
        for first_type in (K.CenterCrop3D, K.RandomCrop3D):
            torch.manual_seed(17)
            expected = K.RandomCrop3D((2, 3, 4))(first_type(size)(image))
            seq = K.AugmentationSequential(first_type(size), K.RandomCrop3D((2, 3, 4)))
            torch.manual_seed(17)
            self.assert_close(seq(image), expected)
            assert tuple(seq._params[1].data["forward_input_shape"].tolist()) == (batch, 1, 4, 5, 6)
            op = first_type(size)
            params = ParamItem("crop", op.forward_parameters(image.shape))
            with patch("kornia.augmentation.container.image.is_exporting", return_value=True):
                actual = _get_new_batch_shape(params, image.shape, op)
            assert [type(dim) for dim in actual] == [int] * 5
            assert actual == (batch, 1, 4, 5, 6)


class TestPadToMosaicShapePropagation(BaseTester):
    @pytest.mark.parametrize(
        "make_first",
        [
            lambda: K.PadTo((40, 48)),
            lambda: K.PadTo((16, 48), crop_if_exceeds=False),  # keeps the larger input height, pads the width
            lambda: K.RandomMosaic(output_size=(20, 30), p=1.0),
        ],
        ids=["PadTo", "PadTo-no-crop", "RandomMosaic"],
    )
    @pytest.mark.parametrize(
        "make_second",
        [lambda: K.Resize(16), lambda: K.CenterCrop(8, cropping_mode="resample")],
        ids=["Resize-int", "CenterCrop-resample"],
    )
    def test_next_child_sees_the_new_canvas_6043(self, make_first, make_second, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("2D bilinear grid sampling is unsupported for this device/dtype.")
        image = torch.rand(2, 3, 24, 40).to(device, dtype)
        seq = K.AugmentationSequential(make_first(), make_second())
        actual = seq(image)
        canvas = seq[0](image, params=seq._params[0].data)
        assert tuple(seq._params[1].data["forward_input_shape"].tolist()) == tuple(canvas.shape)
        self.assert_close(actual, make_second()(canvas))

    @pytest.mark.parametrize("batch", [0, 2])
    @pytest.mark.parametrize("exporting", [False, True])
    def test_tracked_size_6043(self, batch, exporting):
        from kornia.augmentation.container.image import _get_new_batch_shape

        shape = torch.Size((batch, 3, 24, 40))
        # RandomMosaic resizes to ``output_size`` also when the mosaic is skipped, and keeps the size without one.
        cases = [
            (K.PadTo((40, 48)), (40, 48)),
            (K.PadTo((16, 48)), (16, 48)),  # a target below the input height crops it
            (K.PadTo((16, 48), crop_if_exceeds=False), (24, 48)),  # keeps the larger input height
            (K.RandomMosaic(output_size=(20, 30), p=0.0), (20, 30)),
            (K.RandomMosaic(p=1.0), (24, 40)),
        ]
        for op, size in cases:
            params = ParamItem("op", op.forward_parameters(shape))
            with patch("kornia.augmentation.container.image.is_exporting", return_value=exporting):
                assert _get_new_batch_shape(params, shape, op) == (batch, 3, *size)

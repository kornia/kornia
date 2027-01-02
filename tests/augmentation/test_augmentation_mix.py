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

import pytest
import torch
from torch import nn

from kornia.augmentation import (
    AugmentationSequential,
    ImageSequential,
    PatchMix,
    RandomAffine,
    RandomCutMixV2,
    RandomHorizontalFlip,
    RandomJigsaw,
    RandomMixUpV2,
    RandomMosaic,
    RandomRotation,
    RandomTransplantation,
    RandomTransplantation3D,
    VideoSequential,
)
from kornia.geometry.bbox import infer_bbox_shape
from kornia.geometry.boxes import Boxes

from testing.base import BaseTester


class TestMixValidation(BaseTester):
    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_custom_annotation_handler(self, p, device, dtype):
        class KeypointMix(RandomMixUpV2):
            def apply_transform_keypoint(self, input, params, flags):
                return input + 1

        image = torch.zeros(2, 1, 8, 8, device=device, dtype=dtype)
        keypoints = image.new_zeros(2, 1, 2)
        _, output = KeypointMix(p=p)(image, keypoints, data_keys=["input", "keypoints"])
        self.assert_close(output, keypoints + p)

    # A call that draws its own gate uses p; replayed params bring their gate, and p leaves the rejection alone.
    @pytest.mark.parametrize("p,gate", [(0.0, None), (1.0, None), (0.0, [0.0, 0.0]), (0.0, [1.0, 0.0])])
    @pytest.mark.parametrize("constructor_keys", [False, True])
    @pytest.mark.parametrize(
        ("augmentation", "kwargs", "keys", "error"),
        [
            (RandomMixUpV2, {}, ["bbox", "bbox_xyxy", "bbox_xywh", "keypoints", "mask"], NotImplementedError),
            (
                RandomCutMixV2,
                {"use_correct_lambda": True},
                ["bbox", "bbox_xyxy", "bbox_xywh", "keypoints", "mask"],
                NotImplementedError,
            ),
            (
                RandomJigsaw,
                {"grid": (2, 2)},
                ["bbox", "bbox_xyxy", "bbox_xywh", "keypoints", "class", "label", "mask"],
                NotImplementedError,
            ),
            (
                PatchMix,
                {"patch_size": 2},
                ["bbox", "bbox_xyxy", "bbox_xywh", "keypoints", "class", "label", "mask"],
                NotImplementedError,
            ),
            (RandomMosaic, {}, ["keypoints", "mask"], NotImplementedError),
            (RandomMosaic, {}, ["class", "label"], RuntimeError),
        ],
    )
    def test_unsupported_keys_4651(self, augmentation, kwargs, keys, error, p, gate, constructor_keys, device, dtype):
        image = torch.zeros(2, 1, 8, 8, device=device, dtype=dtype)
        boxes = image.new_tensor([[[1, 1, 4, 4]]]).repeat(2, 1, 1)
        annotations = {
            "bbox": image.new_tensor([[[[1, 1], [4, 1], [4, 4], [1, 4]]]]).repeat(2, 1, 1, 1),
            "bbox_xyxy": boxes,
            "bbox_xywh": boxes,
            "keypoints": image.new_zeros(2, 1, 2),
            "class": torch.arange(2, device=device),
            "label": torch.arange(2, device=device),
            "mask": torch.zeros_like(image),
        }
        for key in keys:
            data_keys = ["input", key]
            aug = augmentation(p=p, **kwargs, **({"data_keys": data_keys} if constructor_keys else {}))
            params = None
            if gate is not None:
                params = aug.forward_parameters(image.shape)
                params["batch_prob"] = torch.tensor(gate)
            with pytest.raises(error) as exc:
                aug(image, annotations[key], params=params, **({} if constructor_keys else {"data_keys": data_keys}))
            assert type(exc.value) is error
            if error is RuntimeError:
                assert str(exc.value) == "RandomMosaic does not support `TAG` types."

    @pytest.mark.parametrize("key", ["bbox_xyxy", "keypoints", "mask"])
    def test_container_rejects_skipped_unsupported_keys_4651(self, key, device, dtype):
        image = torch.zeros(2, 1, 8, 8, device=device, dtype=dtype)
        annotations = {
            "bbox_xyxy": image.new_tensor([[[1, 1, 4, 4]]]).repeat(2, 1, 1),
            "keypoints": image.new_zeros(2, 1, 2),
            "mask": torch.zeros_like(image),
        }
        aug = AugmentationSequential(RandomMixUpV2(p=0.0), data_keys=["input", key])
        with pytest.raises(NotImplementedError):
            aug(image, annotations[key])

    def test_supported_mosaic_boxes_skipped(self, device, dtype):
        image = torch.arange(128, device=device, dtype=dtype).reshape(2, 1, 8, 8)
        boxes = image.new_tensor([[[1, 1, 4, 4]]]).repeat(2, 1, 1)
        output, output_boxes = RandomMosaic(p=0.0)(image, boxes, data_keys=["input", "bbox_xyxy"])
        self.assert_close(output, image, rtol=0, atol=0)
        self.assert_close(output_boxes, boxes, rtol=0, atol=0)


class TestRandomMixUpV2(BaseTester):
    def test_smoke(self):
        f = RandomMixUpV2()
        repr = "RandomMixUpV2(lambda_val=None, p=1.0, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr, str(f)

    def test_random_mixup_p1(self, device, dtype):
        torch.manual_seed(0)
        f = RandomMixUpV2(p=1.0, data_keys=["input", "class"])

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)
        lam = torch.tensor([0.1320, 0.3074], device=device, dtype=dtype)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        expected_lambda = torch.tensor([0.1320, 0.3074], device=device, dtype=label_dtype)

        expected = torch.stack(
            [
                torch.ones(1, 3, 4, device=device, dtype=dtype) * (1 - lam[0]),
                torch.ones(1, 3, 4, device=device, dtype=dtype) * lam[1],
            ]
        )

        out_image, out_label = f(input, label)

        if dtype == torch.float16:
            rtol, atol = 1e-3, 1e-3
        else:
            rtol, atol = 1e-4, 1e-4

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        self.assert_close(out_label[:, 0], label.to(label_dtype))
        self.assert_close(
            out_label[:, 1],
            torch.tensor([0, 1], device=device, dtype=label_dtype),
        )
        self.assert_close(
            out_label[:, 2],
            expected_lambda,
            rtol=rtol,
            atol=atol,
        )

    def test_random_mixup_p0(self, device, dtype):
        torch.manual_seed(0)
        f = RandomMixUpV2(p=0.0, data_keys=["input", "class"])

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device)
        lam = torch.tensor([0.0, 0.0], device=device, dtype=dtype)

        expected = input.clone()

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(
            out_label[:, 2],
            lam.to(label_dtype),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_random_mixup_lam0(self, device, dtype):
        torch.manual_seed(0)
        f = RandomMixUpV2(lambda_val=(0.0, 0.0), p=1.0, data_keys=["input", "class"])

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)
        lam = torch.tensor([0.0, 0.0], device=device, dtype=dtype)

        expected = input.clone()

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(out_label[:, 0], label.to(label_dtype))
        self.assert_close(
            out_label[:, 1],
            torch.tensor([0, 1], device=device, dtype=label_dtype),
        )
        self.assert_close(
            out_label[:, 2],
            lam.to(label_dtype),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_random_mixup_same_on_batch(self, device, dtype):
        torch.manual_seed(0)
        f = RandomMixUpV2(same_on_batch=True, p=1.0, data_keys=["input", "class"])

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)
        lam = torch.tensor([0.0885, 0.0885], device=device, dtype=dtype)

        expected = torch.stack(
            [
                torch.ones(1, 3, 4, device=device, dtype=dtype) * (1 - lam[0]),
                torch.ones(1, 3, 4, device=device, dtype=dtype) * lam[1],
            ]
        )

        out_image, out_label = f(input, label)
        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(out_label[:, 0], label.to(label_dtype))
        self.assert_close(
            out_label[:, 1],
            torch.tensor([0, 1], device=device, dtype=label_dtype),
        )
        self.assert_close(
            out_label[:, 2],
            lam.to(label_dtype),
            rtol=1e-4,
            atol=1e-4,
        )

    @pytest.mark.parametrize("image_dtype", [torch.bfloat16, torch.float16])
    def test_class_labels_preserve_precision(self, image_dtype, device):
        image = torch.rand(4, 1, 8, 8, device=device, dtype=image_dtype)
        labels = torch.tensor([257, 999, 2049, 4097], device=device)

        aug = RandomMixUpV2(p=1.0, data_keys=["input", "class"])
        _, output_labels = aug(image, labels)

        self.assert_close(
            output_labels[:, 0],
            labels.to(torch.float32),
        )

    def test_partial_batch_passthrough(self, device, dtype):
        # See TestRandomJigsaw.test_partial_batch_passthrough: output batch size must match the input and unselected
        # samples must be left byte-identical. Here p gates the whole batch, so p=0.5 either skips every sample, like
        # p=0, or applies to every one, like the p=1 numerical tests; only p=0 is kept.
        torch.manual_seed(0)
        f = RandomMixUpV2(p=0.0, data_keys=["input"])

        input = torch.rand((12, 3, 8, 8), device=device, dtype=dtype)
        output = f(input)

        assert output.shape == input.shape
        untouched = ~(f._params["batch_prob"] > 0.5)
        if untouched.any():
            self.assert_close(output[untouched], input[untouched])

    def test_mixup_prob_single_gate(self, device, dtype):
        # Regression test for #4649: p must not be applied twice
        torch.manual_seed(42)
        x = torch.rand(4, 1, 8, 8, device=device, dtype=dtype)
        aug = RandomMixUpV2(p=0.5)
        assert aug._param_generator.p == 1.0

        for _ in range(20):
            aug(x)
            bp = aug._params["batch_prob"]
            if bp[0] > 0:
                # All rows in a selected batch must be mixed
                assert (aug._params["mixup_lambdas"] > 0).all()


class TestRandomCutMixV2(BaseTester):
    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("num_mix", [1, 3])
    def test_empty_image_and_class_batch_4429(self, p, num_mix, device, dtype):
        image = torch.empty(0, 3, 7, 9, device=device, dtype=dtype, requires_grad=True)
        labels = torch.empty(0, device=device, dtype=torch.long)
        aug = RandomCutMixV2(num_mix=num_mix, p=p, data_keys=["input", "class"], use_correct_lambda=True)
        aug = aug.to(device=device, dtype=dtype)

        output_image, output_labels = aug(image, labels)
        assert output_image.shape == (0, 3, 7, 9)
        assert output_image.device == device
        assert output_image.dtype == dtype
        assert output_labels.shape == (num_mix, 0, 3)
        assert output_labels.device == device
        assert output_labels.dtype == (torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype)
        output_image.sum().backward()
        self.assert_close(image.grad, torch.empty_like(image))

        replayed_image, replayed_labels = aug(image, labels, params=aug._params)
        self.assert_close(replayed_image, output_image)
        self.assert_close(replayed_labels, output_labels)

    # A model moved to half precision moves its augmentations too. CutMix's Beta draw used to raise there on CPU
    # ("dirichlet" has no Half kernel), on 0.8.3 as well for a direct .to(); it now draws in float32.
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_module_moved_to_half_precision(self, device, half_dtype):
        torch.manual_seed(0)
        aug = RandomCutMixV2(p=1.0, data_keys=["input", "class"]).to(device=device, dtype=half_dtype)
        image = torch.rand(2, 3, 8, 8, device=device, dtype=half_dtype)
        out_image, out_labels = aug(image, torch.tensor([0, 1], device=device))
        assert out_image.dtype == half_dtype
        assert torch.isfinite(out_image).all()
        assert torch.isfinite(out_labels).all()

    def test_smoke(self):
        f = RandomCutMixV2(data_keys=["input", "class"], use_correct_lambda=True)
        expected_repr = "RandomCutMixV2(cut_size=None, beta=None, num_mix=1, p=1.0, p_batch=1.0, same_on_batch=False)"
        assert str(f) == expected_repr

    def test_random_mixup_p1(self, device, dtype):
        torch.manual_seed(76)
        f = RandomCutMixV2(p=1.0, data_keys=["input", "class"], use_correct_lambda=True)

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)

        expected = torch.tensor(
            [
                [[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]],
                [[[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(out_label[0, :, 0], label.to(label_dtype))
        self.assert_close(
            out_label[0, :, 1],
            torch.tensor([0, 1], device=device, dtype=label_dtype),
        )
        self.assert_close(out_label[0, :, 2], torch.tensor([0.5, 0.5], device=device, dtype=label_dtype))

    def test_full_image_cut_pastes_the_whole_partner_4730(self, device, dtype):
        # kornia#4730: a full-image cut used to start at -1, so the box sat one pixel outside the image and the
        # last row and column kept the original pixels while lambda reported a full cut.
        torch.manual_seed(0)
        batch, height, width = 3, 5, 7
        image = torch.arange(1, batch + 1, device=device, dtype=dtype).view(batch, 1, 1, 1)
        image = image.expand(batch, 2, height, width).contiguous()
        f = RandomCutMixV2(p=1.0, cut_size=(0.0, 0.0), data_keys=["input", "class"], use_correct_lambda=True)
        out_image, out_label = f(image, torch.arange(batch, device=device))
        pairs = f._params["mix_pairs"][0].to(device)
        box = torch.tensor([[0.0, 0.0], [width - 1, 0.0], [width - 1, height - 1], [0.0, height - 1]], device=device)
        self.assert_close(f._params["crop_src"][0].to(box), box.expand(batch, 4, 2), rtol=0.0, atol=0.0)
        self.assert_close(out_image, image[pairs], rtol=0.0, atol=0.0)
        self.assert_close(out_label[0, :, 2], torch.zeros_like(out_label[0, :, 2]), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("num_mix", [1, 3])
    def test_channels_last_is_preserved(self, num_mix, device, dtype):
        torch.manual_seed(0)
        image = torch.rand(4, 3, 8, 10, device=device, dtype=dtype).contiguous(memory_format=torch.channels_last)
        out_image = RandomCutMixV2(num_mix=num_mix, p=1.0, use_correct_lambda=True)(image)
        assert not torch.equal(out_image, image)  # a cut was pasted, so this is not just the input's layout
        assert out_image.is_contiguous(memory_format=torch.channels_last)

    def test_float64_beta_with_float32_image(self, device):
        # MPS has no float64, so a float64 crop must not be moved there. No float64 tensor is made on the device.
        torch.manual_seed(0)
        image = torch.rand(4, 3, 8, 10, device=device, dtype=torch.float32)
        aug = RandomCutMixV2(beta=torch.tensor(1.0, dtype=torch.float64), p=1.0, use_correct_lambda=True)
        out_image = aug(image)
        params = aug._params
        assert params["crop_src"].dtype == torch.float64
        assert not torch.equal(out_image, image)
        replayed = aug(image, params={**params, "crop_src": params["crop_src"].to(torch.float32)})
        self.assert_close(out_image, replayed, rtol=0.0, atol=0.0)

    def test_empty_small_and_full_cuts(self, device, dtype):
        torch.manual_seed(0)
        image = torch.rand(4, 3, 8, 10, device=device, dtype=dtype)
        aug = RandomCutMixV2(p=1.0, use_correct_lambda=True)
        aug(image)
        # Inclusive (x0, y0, x1, y1) per row: empty, one pixel, a 3x2 cut on the far corner, the whole image.
        boxes = [(2, 3, 1, 2), (4, 5, 4, 5), (7, 6, 9, 7), (0, 0, 9, 7)]
        corners = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]] for x0, y0, x1, y1 in boxes]
        crop_src = torch.tensor([corners], dtype=aug._params["crop_src"].dtype)
        pairs = torch.tensor([[1, 2, 3, 0]])
        expected = image.clone()
        for row, (x0, y0, x1, y1) in enumerate(boxes):
            window = (slice(None), slice(y0, y1 + 1), slice(x0, x1 + 1))
            expected[row][window] = image[pairs[0, row]][window]
        out_image = aug(image, params={**aug._params, "mix_pairs": pairs, "crop_src": crop_src})
        self.assert_close(out_image, expected, rtol=0.0, atol=0.0)

    def test_random_mixup_p0(self, device, dtype):
        torch.manual_seed(76)
        f = RandomCutMixV2(p=0.0, data_keys=["input", "class"], use_correct_lambda=True)

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device)

        expected = input.clone()
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        exp_label = torch.tensor([[[1, 1, 0], [0, 0, 0]]], device=device, dtype=label_dtype)

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        self.assert_close(out_label, exp_label)

    def test_random_mixup_beta0(self, device, dtype):
        torch.manual_seed(76)
        # beta 0 => resample 0.5 area
        # beta cannot be 0 after torch 1.8.0
        f = RandomCutMixV2(beta=1e-7, p=1.0, data_keys=["input", "class"], use_correct_lambda=True)

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)

        expected = torch.tensor(
            [
                [[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]],
                [[[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(out_label[0, :, 0], label.to(label_dtype))
        self.assert_close(
            out_label[0, :, 1],
            torch.tensor([0, 1], device=device, dtype=label_dtype),
        )
        # cut area = 4 / 12, but with use_correct_lambda=True the lambda calculation is different
        self.assert_close(
            out_label[0, :, 2],
            torch.tensor([0.66667, 0.66667], device=device, dtype=label_dtype),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_random_mixup_num2(self, device, dtype):
        torch.manual_seed(76)
        f = RandomCutMixV2(num_mix=5, p=1.0, data_keys=["input", "class"], use_correct_lambda=True)

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)

        expected = torch.tensor(
            [
                [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]],
                [[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(out_label[:, :, 0], label.view(1, -1).expand(5, 2).to(label_dtype))
        self.assert_close(
            out_label[:, :, 1],
            torch.tensor(
                [[1, 0], [1, 0], [1, 0], [1, 0], [0, 1]],
                device=device,
                dtype=label_dtype,
            ),
        )
        # Updated expected values for use_correct_lambda=True
        self.assert_close(
            out_label[:, :, 2],
            torch.tensor(
                [[0.9167, 0.6667], [1.0, 0.8333], [0.5, 0.9167], [0.9167, 1.0], [0.5, 0.6667]],
                device=device,
                dtype=torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype,
            ),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_random_mixup_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        f = RandomCutMixV2(same_on_batch=True, p=1.0, data_keys=["input", "class"], use_correct_lambda=True)

        input = torch.stack(
            [torch.ones(1, 3, 4, device=device, dtype=dtype), torch.zeros(1, 3, 4, device=device, dtype=dtype)]
        )
        label = torch.tensor([1, 0], device=device, dtype=dtype)

        expected = torch.tensor(
            [
                [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]],
                [[[0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        out_image, out_label = f(input, label)

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        label_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.assert_close(out_label[0, :, 0], label.to(label_dtype))
        self.assert_close(
            out_label[0, :, 1],
            torch.tensor([0, 1], device=device, dtype=label_dtype),
        )
        self.assert_close(
            out_label[0, :, 2], torch.tensor([0.5000, 0.5000], device=device, dtype=label_dtype), rtol=1e-4, atol=1e-4
        )

    @pytest.mark.parametrize("image_dtype", [torch.bfloat16, torch.float16])
    def test_class_labels_preserve_precision(self, image_dtype, device):
        image = torch.rand(4, 1, 8, 8, device=device, dtype=image_dtype)
        labels = torch.tensor([257, 999, 2049, 4097], device=device)

        aug = RandomCutMixV2(p=1.0, data_keys=["input", "class"], use_correct_lambda=True)
        _, output_labels = aug(image, labels)

        self.assert_close(
            output_labels[0, :, 0],
            labels.to(torch.float32),
        )

    def test_partial_batch_passthrough(self, device, dtype):
        # See TestRandomJigsaw.test_partial_batch_passthrough: output batch size must match the input and unselected
        # samples must be left byte-identical. Here p gates the whole batch, so p=0.5 either skips every sample, like
        # p=0, or applies to every one, like the p=1 numerical tests; only p=0 is kept.
        torch.manual_seed(0)
        f = RandomCutMixV2(p=0.0, data_keys=["input"], use_correct_lambda=True)

        input = torch.rand((12, 3, 8, 8), device=device, dtype=dtype)
        output = f(input)

        assert output.shape == input.shape
        untouched = ~(f._params["batch_prob"] > 0.5)
        if untouched.any():
            self.assert_close(output[untouched], input[untouched])

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
    def test_random_cutmix_float64_lambda(self, device):
        torch.manual_seed(76)
        f = RandomCutMixV2(p=1.0, data_keys=["input", "class"])

        input = torch.stack(
            [
                torch.ones(1, 15, 17, device=device, dtype=torch.float64),
                torch.zeros(1, 15, 17, device=device, dtype=torch.float64),
            ]
        )
        label = torch.tensor([1, 0], device=device, dtype=torch.float64)

        _, out_label = f(input, label)

        w, h = infer_bbox_shape(f._params["crop_src"][0])
        expected_lambda = (
            w.to(device=device, dtype=torch.float64) * h.to(device=device, dtype=torch.float64) / (15 * 17)
        )

        self.assert_close(out_label[0, :, 2], expected_lambda, rtol=0.0, atol=1e-15)

    def test_cutmix_prob_single_gate(self, device, dtype):
        # Regression test for #4649: p must not be applied twice
        from kornia.geometry.bbox import infer_bbox_shape

        torch.manual_seed(42)
        x = torch.rand(4, 1, 16, 16, device=device, dtype=dtype)
        aug = RandomCutMixV2(p=0.5, cut_size=(0.2, 0.8), use_correct_lambda=True)
        assert aug._param_generator.p == 1.0

        for _ in range(20):
            aug(x)
            bp = aug._params["batch_prob"]
            if bp[0] > 0:
                # All rows in a selected batch must have non-empty crops
                w, h = infer_bbox_shape(aug._params["crop_src"][0])
                assert (w > 0).all()
                assert (h > 0).all()


class TestRandomMosaic(BaseTester):
    def test_forward_accepts_a_generator(self, device, dtype):
        image = torch.arange(256, device=device, dtype=dtype).reshape(4, 1, 8, 8)
        boxes = torch.tensor([[[1.0, 1.0, 7.0, 7.0]]], device=device, dtype=dtype).repeat(4, 1, 1)
        aug = RandomMosaic((6, 6), p=0.5, data_keys=["input", "bbox_xyxy_edge"])
        state = torch.get_rng_state()

        out, out_boxes = aug(image, boxes, generator=torch.Generator().manual_seed(7))
        params = aug._params
        again, again_boxes = aug(image, boxes, generator=torch.Generator().manual_seed(7))

        assert out.shape == (4, 1, 6, 6)
        self.assert_close(out, again, rtol=0, atol=0)
        self.assert_close(out_boxes, again_boxes, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), state)

        # A replay draws nothing, so the generator it gets is left alone.
        generator = torch.Generator().manual_seed(11)
        generator_state = generator.get_state()
        replayed, replayed_boxes = aug(image, boxes, params=params, generator=generator)
        self.assert_close(replayed, out, rtol=0, atol=0)
        self.assert_close(replayed_boxes, out_boxes, rtol=0, atol=0)
        assert torch.equal(generator.get_state(), generator_state)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("batch_prob, repeats", [([1.0, 1.0], [6.0, 2.0]), ([1.0, 0.0], [4.0, 1.0])])
    def test_image_gradients(self, device, dtype, cropping_mode, batch_prob, repeats):
        image = (torch.arange(8, device=device, dtype=dtype) / 8).reshape(2, 1, 2, 2).requires_grad_()
        aug = RandomMosaic(output_size=(4, 4), start_ratio_range=(0.0, 0.0), cropping_mode=cropping_mode, p=1.0)
        params = aug.forward_parameters(image.shape)
        params["permutation"] = torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0]])
        params["batch_prob"] = torch.tensor(batch_prob)

        output = aug(image, params=params)
        # The first mosaic contains four copies of image 0. The second contains two copies of each image,
        # or one copy of image 1 and zero padding when its gate is off. Each copied pixel contributes once.
        expected = image.new_tensor(repeats).view(2, 1, 1, 1).expand_as(image)
        gradient = torch.autograd.grad(output.sum(), image)[0]
        self.assert_close(gradient, expected)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_gradcheck(self, device, cropping_mode):
        image = torch.rand(2, 1, 2, 2, device=device, dtype=torch.float64)
        aug = RandomMosaic(start_ratio_range=(0.5, 0.5), cropping_mode=cropping_mode, p=1.0)
        params = aug.forward_parameters(image.shape)
        params["permutation"] = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]])

        self.gradcheck(lambda x: aug(x, params=params), (image,))

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_dynamo_image_gradients(self, device, dtype, torch_optimizer, cropping_mode):
        image = torch.rand(2, 1, 2, 2, device=device, dtype=dtype).requires_grad_()
        aug = RandomMosaic(output_size=(4, 4), start_ratio_range=(0.0, 0.0), cropping_mode=cropping_mode, p=1.0)
        params = aug.forward_parameters(image.shape)
        params["permutation"] = torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0]])

        output = torch_optimizer(aug)(image, params=params)
        expected = image.new_tensor([6.0, 2.0]).view(2, 1, 1, 1).expand_as(image)
        self.assert_close(torch.autograd.grad(output.sum(), image)[0], expected)

    def test_non_square_input_preserves_hw_4438(self):
        torch.manual_seed(0)

        input = torch.rand(4, 3, 6, 8)
        output = RandomMosaic(p=1.0)(input)

        assert output.shape == (4, 3, 6, 8)

    def test_start_ratio_uses_xy_axes_4438(self):
        torch.manual_seed(0)

        aug = RandomMosaic(
            p=1.0,
            start_ratio_range=(0.5, 0.5),
        )
        aug(torch.rand(4, 3, 6, 8))

        top_left = aug._params["src"][0, 0]

        expected = torch.tensor(
            [4.0, 3.0],
            device=top_left.device,
            dtype=top_left.dtype,
        )

        torch.testing.assert_close(top_left, expected)

    def test_boxes_follow_output_size_4652(self, device, dtype):
        torch.manual_seed(2)

        input = torch.rand(4, 1, 6, 8, device=device, dtype=dtype)
        boxes = torch.tensor([[[1.0, 1.0, 4.0, 4.0]]] * 4, device=device, dtype=dtype)

        aug = RandomMosaic(
            output_size=(4, 10),
            p=1.0,
            data_keys=["input", "bbox_xyxy"],
        )

        output, output_boxes = aug(input, boxes)

        assert output.shape == (4, 1, 4, 10)
        assert bool((output_boxes[..., 1] <= 4).all())
        assert bool((output_boxes[..., 3] <= 4).all())

    def test_resample_output_size_none_matches_slice_4652(self, device, dtype):
        torch.manual_seed(2)

        input = torch.rand(4, 1, 6, 8, device=device, dtype=dtype)

        slice_output = RandomMosaic(
            cropping_mode="slice",
            output_size=None,
            p=1.0,
            data_keys=["input"],
        )(input)

        resample_output = RandomMosaic(
            cropping_mode="resample",
            output_size=None,
            p=1.0,
            data_keys=["input"],
        )(input)

        assert resample_output.shape == slice_output.shape == input.shape

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="checks rounding of the mosaic crop origin")
    def test_resample_half_image_follows_box(self, device, dtype):
        # Half the width is 257 or 2049, the first integer the image dtype cannot represent.
        width = 514 if dtype == torch.bfloat16 else 4098
        image = torch.zeros(1, 1, 8, width, device=device, dtype=dtype)
        x = width // 2 + 3
        image[..., 5:7, x : x + 3] = 1
        boxes = torch.tensor([[[x, 5, 3, 2]]], device=device, dtype=torch.float32)
        aug = RandomMosaic(
            start_ratio_range=(0.5, 0.5),
            cropping_mode="resample",
            resample="nearest",
            p=1.0,
            data_keys=["input", "bbox_xywh"],
        )

        output, out_boxes = aug(image, boxes)

        # The crop translates both the image and the box by (-width // 2, -4).
        expected = torch.zeros_like(image)
        expected[..., 1:3, 3:6] = 1
        self.assert_close(output, expected)
        self.assert_close(out_boxes[0, 0], boxes.new_tensor([3, 1, 3, 2]))

    def test_partial_batch_does_not_add_phantom_boxes_4652(self, device, dtype):
        torch.manual_seed(2)

        input = torch.rand(4, 1, 6, 8, device=device, dtype=dtype)
        boxes = torch.tensor([[[1.0, 1.0, 4.0, 4.0]]] * 4, device=device, dtype=dtype)

        aug = RandomMosaic(
            p=0.0,
            data_keys=["input", "bbox_xyxy"],
        )

        params = aug._param_generator(torch.Size(input.shape))
        params["batch_prob"] = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)

        box_object = Boxes.from_tensor(boxes, mode="xyxy")
        output = aug.apply_transform_boxes(box_object, params, aug.flags)

        output_boxes = output.to_tensor("xyxy")

        assert len(output_boxes) == 4
        assert output_boxes[0].shape == (1, 4)
        assert output_boxes[1].shape == (4, 4)
        assert output_boxes[2].shape == (1, 4)
        assert output_boxes[3].shape == (4, 4)

        torch.testing.assert_close(output_boxes[0], boxes[0])
        torch.testing.assert_close(output_boxes[2], boxes[2])

    def test_partial_batch_preserves_unselected_out_of_bounds_boxes_4679(self, device, dtype):
        input = torch.rand(4, 1, 6, 8, device=device, dtype=dtype)
        boxes = torch.tensor(
            [
                [[2.0, 1.0, 30.0, 20.0]],
                [[1.0, 1.0, 4.0, 4.0]],
                [[3.0, 2.0, 25.0, 18.0]],
                [[1.0, 1.0, 4.0, 4.0]],
            ],
            device=device,
            dtype=dtype,
        )

        aug = RandomMosaic(
            p=0.0,
            data_keys=["input", "bbox_xyxy"],
        )

        params = aug._param_generator(torch.Size(input.shape))
        params["batch_prob"] = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)

        box_object = Boxes.from_tensor(boxes, mode="xyxy")
        output = aug.apply_transform_boxes(box_object, params, aug.flags).to_tensor("xyxy")

        torch.testing.assert_close(output[0], boxes[0])
        torch.testing.assert_close(output[2], boxes[2])

    @pytest.mark.parametrize("sequential", [False, True])
    @pytest.mark.parametrize("data_key", ["bbox_xyxy", "bbox_xywh", "bbox"])
    def test_mosaic_filtered_exports_4714(self, sequential, data_key, device, dtype):
        image = torch.zeros(2, 1, 6, 8, device=device, dtype=dtype)
        xyxy = image.new_tensor([[[1.0, 1.0, 2.0, 2.0]], [[1.0, 1.0, 4.0, 4.0]]])
        mode = {"bbox_xyxy": "xyxy", "bbox_xywh": "xywh", "bbox": "vertices_plus"}[data_key]
        if data_key == "bbox" and not sequential:
            mode = "vertices"
        boxes = Boxes.from_tensor(xyxy).to_tensor(mode)
        mosaic = RandomMosaic(p=1.0, min_bbox_size=99.0)
        aug = AugmentationSequential(mosaic, data_keys=["input", data_key]) if sequential else mosaic
        if sequential:
            aug(image, boxes)
            params = aug._params
            params[0].data["batch_prob"] = image.new_tensor([0.0, 1.0])
            _, output = aug(image, boxes, params=params)
        else:
            params = mosaic.forward_parameters(image.shape)
            params["batch_prob"] = image.new_tensor([0.0, 1.0])
            _, output = aug(image, boxes, params=params, data_keys=["input", data_key])
        self.assert_close(output[0, :1], boxes[0], atol=0.0, rtol=0.0)
        assert output[0, 1:].count_nonzero() == 0
        assert output[1].count_nonzero() == 0

    def test_annotation_filter_validity_follows_gate_4714(self, device, dtype):
        class FilterBoxes(RandomHorizontalFlip):
            def apply_transform_box(self, input, params, flags, transform=None):
                return input.filter_boxes_by_area(2.0)

        image = torch.zeros(2, 1, 6, 8, device=device, dtype=dtype)
        xyxy = image.new_tensor([[[1.0, 1.0, 2.0, 2.0]], [[1.0, 1.0, 2.0, 2.0]]])
        boxes = Boxes.from_tensor(xyxy)
        aug = FilterBoxes(p=0.5)
        params = aug.forward_parameters(image.shape)
        params["batch_prob"] = image.new_tensor([0.0, 1.0])
        output = aug.transform_boxes(boxes, params, aug.flags)
        self.assert_close(output.to_tensor("xyxy")[0], xyxy[0])
        assert output.to_tensor("xyxy")[1].count_nonzero() == 0
        self.assert_close(boxes.to_tensor("xyxy"), xyxy)

    def test_mosaic_permutates_filtered_validity_4714(self, device, dtype):
        image = torch.zeros(2, 1, 6, 8, device=device, dtype=dtype)
        boxes = Boxes.from_tensor(
            image.new_tensor([[[1.0, 1.0, 2.0, 2.0]], [[1.0, 1.0, 4.0, 4.0]]])
        ).filter_boxes_by_area(2.0)
        aug = RandomMosaic(p=1.0, output_size=(12, 16), start_ratio_range=(0.0, 0.0))
        params = aug.forward_parameters(image.shape)
        params["permutation"] = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], device=device)
        output = aug.apply_transform_boxes(boxes, params, aug.flags).to_tensor("xyxy")
        invalid = params["permutation"] == 0
        assert output[invalid].count_nonzero() == 0
        # Select whole boxes before slicing coordinates; mixed mask/slice indexing differs across torch versions.
        valid_boxes = output[~invalid]
        assert (valid_boxes[:, 2:] > valid_boxes[:, :2]).all()

    def test_partial_batch_preserves_unselected_filtered_boxes_4679(self, device, dtype):
        input = torch.rand(4, 1, 6, 8, device=device, dtype=dtype)
        boxes = torch.tensor(
            [
                [[1.0, 1.0, 4.0, 4.0]],
                [[1.0, 1.0, 4.0, 4.0]],
                [[1.0, 1.0, 2.0, 2.0]],
                [[1.0, 1.0, 4.0, 4.0]],
            ],
            device=device,
            dtype=dtype,
        )

        aug = RandomMosaic(
            p=0.0,
            min_bbox_size=19.0,
            data_keys=["input", "bbox_xyxy"],
        )

        params = aug._param_generator(torch.Size(input.shape))
        params["batch_prob"] = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)

        box_object = Boxes.from_tensor(boxes, mode="xyxy")
        output = aug.apply_transform_boxes(box_object, params, aug.flags).to_tensor("xyxy")

        torch.testing.assert_close(output[0], boxes[0])
        torch.testing.assert_close(output[2], boxes[2])

    @pytest.mark.parametrize("sequential", [False, True])
    @pytest.mark.parametrize("gate", [(0.0, 0.0), (0.0, 1.0)])
    @pytest.mark.parametrize("data_key", ["bbox_xyxy_edge", "bbox_xyxy_index"])
    def test_unselected_boxes_are_cropped_with_their_image(self, data_key, gate, sequential, device, dtype):
        # An 8x8 image is cropped to its top-left 4x6 window: one box is inside, one is cut and two are outside.
        image = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        shift = 0.5 if data_key == "bbox_xyxy_index" else 0.0
        boxes = [[1.0, 1.0, 3.0, 3.0], [2.0, 2.0, 8.0, 8.0], [6.0, 0.0, 8.0, 2.0], [0.0, 5.0, 2.0, 7.0]]
        boxes = torch.tensor([boxes] * 2, device=device, dtype=dtype) - shift
        expected = torch.tensor([[1.0, 1.0, 3.0, 3.0], [2.0, 2.0, 6.0, 4.0]], device=device, dtype=dtype) - shift
        original = boxes.clone()

        aug = RandomMosaic((4, 6), p=1.0, data_keys=["input", data_key])
        if sequential:
            aug = AugmentationSequential(RandomMosaic((4, 6), p=1.0), data_keys=["input", data_key])
        _, selected = aug(image, boxes)
        params = aug._params
        data = params[0].data if sequential else params
        data["batch_prob"] = data["batch_prob"].new_tensor(gate)
        out_image, out_boxes = aug(image, boxes, params=params)

        self.assert_close(out_image[0], image[0, :, :4, :6])
        self.assert_close(out_boxes[0, :2], expected)
        assert torch.equal(out_boxes[0, 2:], torch.zeros_like(out_boxes[0, 2:]))
        if gate[1]:  # the selected sample is the same whether or not its tiles come from a selected one
            self.assert_close(out_boxes[1], selected[1])
        self.assert_close(boxes, original)

    @pytest.mark.parametrize("output_size", [None, (8, 8), (12, 10)])
    def test_unselected_boxes_are_unchanged_without_a_crop(self, output_size, device, dtype):
        image = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        boxes = torch.tensor([[[-1.0, 2.0, 5.0, 9.0]]] * 2, device=device, dtype=dtype)
        aug = RandomMosaic(output_size, p=0.0, min_bbox_size=100.0, data_keys=["input", "bbox_xyxy_edge"])
        self.assert_close(aug(image, boxes)[1], boxes)

    @pytest.mark.parametrize("sequential", [False, True])
    @pytest.mark.parametrize("image_first", [False, True])
    @pytest.mark.parametrize("drawn, replayed", [(8, 6), (6, 8)])
    def test_replay_on_another_image_size_follows_the_image(
        self, drawn, replayed, image_first, sequential, device, dtype
    ):
        # The 6x6 image is returned as it is, and the 8x8 image is cropped to 6x6, whatever size the draw was made for.
        image = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        boxes = torch.tensor([[[1.0, 1.0, 3.0, 3.0], [2.0, 2.0, 8.0, 8.0]]], device=device, dtype=dtype)
        kept = boxes
        cropped = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 6.0, 6.0]]], device=device, dtype=dtype)
        keys = ["input", "bbox_xyxy_edge"] if image_first else ["bbox_xyxy_edge", "input"]

        def run(size, params=None):
            pair = (image[..., :size, :size], boxes)
            out = aug(*(pair if image_first else pair[::-1]), params=params, data_keys=keys)
            return out[keys.index("bbox_xyxy_edge")]

        aug = RandomMosaic((6, 6), p=0.0, min_bbox_size=5.0)
        if sequential:
            aug = AugmentationSequential(aug)
        expected = {6: kept, 8: cropped}
        self.assert_close(run(drawn), expected[drawn])
        params = aug._params
        self.assert_close(run(replayed, params), expected[replayed])
        # The replay leaves the recorded size alone, which the boxes follow when there is no image.
        boxes_only = aug(boxes, params=params, data_keys=["bbox_xyxy_edge"])
        self.assert_close(boxes_only, expected[drawn])

    @pytest.mark.parametrize("sequential", [False, True])
    def test_failed_replay_leaves_the_recorded_size(self, sequential, device, dtype):
        boxes = torch.tensor([[[2.0, 2.0, 8.0, 8.0]]], device=device, dtype=dtype)
        aug = RandomMosaic((6, 6), p=0.0, data_keys=["input", "bbox_xyxy_edge"])
        if sequential:
            aug = AugmentationSequential(aug, data_keys=["input", "bbox_xyxy_edge"])
        params = aug.forward_parameters(torch.Size([1, 1, 8, 8]))
        with pytest.raises(TypeError):
            aug(torch.zeros(1, 1, 6, 6, device=device, dtype=torch.uint8), boxes, params=params)
        out = aug(boxes, params=params, data_keys=["bbox_xyxy_edge"])
        self.assert_close(out, torch.tensor([[[2.0, 2.0, 6.0, 6.0]]], device=device, dtype=dtype))

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("size", [8, 10, 16])
    def test_selected_boxes_cover_their_object_after_a_module_that_resizes(self, size, nested, device, dtype):
        # The object is white on black, so the boxes are right when they cover exactly the white pixels.
        image = torch.zeros(1, 1, 10, 10, device=device, dtype=dtype)
        image[..., 3:7, 2:8] = 1.0
        boxes = torch.tensor([[[2.0, 3.0, 8.0, 7.0]]], device=device, dtype=dtype)
        # Pad or crop at the far edges only, which keeps the coordinates.
        resize = nn.ZeroPad2d((0, size - 10, 0, size - 10))
        children = [resize, RandomMosaic((9, 9), p=1.0)]
        if nested:
            children = [ImageSequential(*children)]
        aug = AugmentationSequential(*children, data_keys=["input", "bbox_xyxy_edge"])
        for _ in range(5):
            out_image, out_boxes = aug(image, boxes)
            covered = torch.zeros_like(out_image)
            for x1, y1, x2, y2 in out_boxes[0].round().long().tolist():
                covered[..., y1:y2, x1:x2] = 1.0
            self.assert_close(covered, out_image)

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("size, resized", [(8, 4), (4, 8)])
    def test_unselected_boxes_after_a_module_that_resizes(self, size, resized, nested, device, dtype):
        # The container draws the parameters for the size before the plain module.
        image = torch.rand(1, 1, size, size, device=device, dtype=dtype)
        boxes = torch.tensor([[[2.0, 2.0, 8.0, 8.0]]], device=device, dtype=dtype)
        children = [nn.Upsample(size=(resized, resized)), RandomMosaic((6, 6), p=0.0)]
        if nested:
            children = [ImageSequential(*children)]
        aug = AugmentationSequential(*children, data_keys=["input", "bbox_xyxy_edge"])
        end = 6.0 if resized == 8 else 8.0
        expected = torch.tensor([[[2.0, 2.0, end, end]]], device=device, dtype=dtype)

        out_image, out_boxes = aug(image, boxes)
        assert out_image.shape[-2:] == (6, 6)
        self.assert_close(out_boxes, expected)
        self.assert_close(aug(boxes, params=aug._params, data_keys=["bbox_xyxy_edge"]), expected)

    @pytest.mark.parametrize("container", [ImageSequential, VideoSequential])
    @pytest.mark.parametrize("size, resized", [(8, 4), (4, 8)])
    def test_boxes_alone_after_a_standalone_container_that_resizes(self, container, size, resized, device, dtype):
        shape = (1, 1, 1, size, size) if container is VideoSequential else (1, 1, size, size)
        image = torch.rand(shape, device=device, dtype=dtype)
        boxes = Boxes.from_tensor(torch.tensor([[[2.0, 2.0, 8.0, 8.0]]], device=device, dtype=dtype), mode="xyxy")
        aug = container(nn.Upsample(size=(resized, resized)), RandomMosaic((6, 6), p=0.0))
        end = 6.0 if resized == 8 else 8.0
        expected = torch.tensor([[[2.0, 2.0, end, end]]], device=device, dtype=dtype)

        assert aug(image).shape[-2:] == (6, 6)
        self.assert_close(aug.transform_boxes(boxes, aug._params).to_tensor("xyxy"), expected)

    @pytest.mark.parametrize("outer", [ImageSequential, AugmentationSequential])
    def test_replaying_a_nested_container_leaves_the_outer_draw_alone(self, outer, device, dtype):
        inner = AugmentationSequential(RandomMosaic((6, 6), p=0.0), data_keys=["input"])
        aug = outer(inner)
        aug(torch.rand(1, 1, 8, 8, device=device, dtype=dtype))
        inner.transform_inputs(torch.rand(1, 1, 6, 6, device=device, dtype=dtype), params=inner._params)

        boxes = Boxes.from_tensor(torch.tensor([[[2.0, 2.0, 8.0, 8.0]]], device=device, dtype=dtype), mode="xyxy")
        expected = torch.tensor([[[2.0, 2.0, 6.0, 6.0]]], device=device, dtype=dtype)
        for container in (aug, inner):
            self.assert_close(container.transform_boxes(boxes, container._params).to_tensor("xyxy"), expected)

    @pytest.mark.parametrize("sequential", [False, True])
    @pytest.mark.parametrize(
        "size, expected",
        [(8, [[1.0, 1.0, 3.0, 3.0], [4.0, 4.0, 6.0, 6.0]]), (6, [[1.0, 1.0, 3.0, 3.0], [4.0, 4.0, 8.0, 8.0]])],
    )
    def test_replay_of_unselected_boxes_alone_uses_the_recorded_size(self, size, expected, sequential, device, dtype):
        image = torch.rand(1, 1, size, size, device=device, dtype=dtype)
        boxes = torch.tensor([[[1.0, 1.0, 3.0, 3.0], [4.0, 4.0, 8.0, 8.0]]], device=device, dtype=dtype)
        aug = RandomMosaic((6, 6), p=0.0, data_keys=["input", "bbox_xyxy_edge"])
        if sequential:
            aug = AugmentationSequential(RandomMosaic((6, 6), p=0.0), data_keys=["input", "bbox_xyxy_edge"])
        params = aug.forward_parameters(image.shape)
        out = aug(boxes, params=params, data_keys=["bbox_xyxy_edge"])
        self.assert_close(out, torch.tensor([expected], device=device, dtype=dtype))

    def test_min_bbox_size_applies_to_cropped_unselected_boxes(self, device, dtype):
        image = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        boxes = torch.tensor([[[3.0, 0.0, 8.0, 4.0], [0.0, 0.0, 3.0, 3.0]]], device=device, dtype=dtype)
        aug = RandomMosaic((4, 4), p=0.0, min_bbox_size=5.0, data_keys=["input", "bbox_xyxy_edge"])
        expected = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 3.0]]], device=device, dtype=dtype)
        self.assert_close(aug(image, boxes)[1], expected)

    @pytest.mark.parametrize("sequential", [False, True])
    @pytest.mark.parametrize("gate", [(1.0, 1.0, 1.0, 1.0), (1.0, 0.0, 1.0, 0.0)])
    @pytest.mark.parametrize("data_key", ["bbox_xyxy", "bbox_xywh", "bbox"])
    def test_list_boxes_follow_tile_sources_4715(self, data_key, gate, sequential, device, dtype):
        # The samples carry 1, 3, 2 and 1 boxes, so each tile's padding depends on its source image. The window
        # starts at the canvas origin and spans the whole 2x2 canvas, so every box is translated and none is clipped.
        image = torch.rand(4, 1, 6, 8, device=device, dtype=dtype)
        xyxy = [
            torch.tensor(sample, device=device, dtype=dtype)
            for sample in (
                [[1.0, 1.0, 3.0, 3.0]],
                [[1.0, 1.0, 3.0, 3.0], [2.0, 1.0, 6.0, 5.0], [0.5, 0.5, 2.0, 2.0]],
                [[1.0, 1.0, 4.0, 4.0], [2.0, 2.0, 5.0, 5.0]],
                [[0.0, 0.0, 2.0, 2.0]],
            )
        ]
        permutation = torch.tensor([[0, 2, 2, 1], [1, 1, 3, 3], [2, 0, 0, 0], [3, 2, 1, 3]], device=device)

        def convert(boxes: torch.Tensor) -> torch.Tensor:
            if data_key == "bbox_xywh":
                return torch.cat([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], -1)
            if data_key == "bbox":
                x1, y1, x2, y2 = boxes.unbind(-1)
                return torch.stack([torch.stack(v, -1) for v in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))], -2)
            return boxes

        boxes = [convert(b) for b in xyxy]
        kwargs = {"output_size": (12, 16), "start_ratio_range": (0.0, 0.0), "p": 1.0}
        if sequential:
            aug = AugmentationSequential(RandomMosaic(**kwargs), data_keys=["input", data_key])
            aug(image, boxes)
            params = aug._params
            params[0].data["permutation"] = permutation
            params[0].data["batch_prob"] = params[0].data["batch_prob"].new_tensor(gate)
        else:
            aug = RandomMosaic(**kwargs, data_keys=["input", data_key])
            aug(image, boxes)
            params = dict(aug._params)
            params["permutation"] = permutation
            params["batch_prob"] = params["batch_prob"].new_tensor(gate)
        _, out = aug(image, boxes, params=params)

        assert isinstance(out, list)
        assert len(out) == 4
        for b, selected in enumerate(gate):
            if not selected:
                self.assert_close(out[b], boxes[b])
                continue
            tiles = []
            for i in range(2):
                for j in range(2):
                    offset = torch.tensor([8.0 * i, 6.0 * j] * 2, device=device, dtype=dtype)
                    tiles.append(xyxy[int(permutation[b, 2 * i + j])] + offset)
            self.assert_close(out[b], convert(torch.cat(tiles)))

    @pytest.mark.parametrize(("keepdim", "expected_shape"), [(False, (1, 1, 6, 8)), (True, (1, 6, 8))])
    def test_non_square_unbatched_keepdim_4438(self, keepdim, expected_shape):
        torch.manual_seed(0)

        input = torch.rand(1, 6, 8)
        output = RandomMosaic(p=1.0, keepdim=keepdim)(input)

        assert output.shape == expected_shape

    @pytest.mark.parametrize("shape", [(8, 8), (6, 8), (8, 6), (4, 12)])
    def test_boxes_follow_tile_content_on_non_square_input_4468(self, device, dtype, shape):
        # _compose_images puts tile (i, j) at x = W * i, y = H * j; the box offsets used H for x
        # and W for y, which only agree on a square input. The crop starts at each tile's centre
        # and every patch straddles that centre, so all four copies of each patch stay partly in
        # view and no box is clamped away: every output box must lie on marked pixels.
        torch.manual_seed(0)
        height, width = shape
        cx, cy = width // 2, height // 2
        batch_size = 3
        image = torch.zeros(batch_size, 1, height, width, device=device, dtype=dtype)
        for k in range(batch_size):
            image[k, 0, cy - 1 : cy + 1, cx - 1 : cx + 1] = k + 1
        boxes = torch.tensor([[[cx - 1.0, cy - 1.0, cx + 1.0, cy + 1.0]]] * batch_size, device=device, dtype=dtype)
        aug = RandomMosaic(p=1.0, start_ratio_range=(0.5, 0.5), data_keys=["input", "bbox_xyxy"])

        out_image, out_boxes = aug(image, boxes)

        assert out_boxes.shape == (batch_size, 4, 4)
        for n in range(batch_size):
            for x1, y1, x2, y2 in out_boxes[n].round().long().tolist():
                region = out_image[n, 0, y1:y2, x1:x2]
                assert region.numel() > 0, (n, (x1, y1, x2, y2))
                assert bool((region > 0).all()), (n, (x1, y1, x2, y2), out_image[n, 0])

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_unknown_padding_mode_rejected_at_construction_5914(self, cropping_mode):
        with pytest.raises(
            ValueError,
            match=r"'bogus' is not a valid padding_mode\. Expected one of 'constant', 'reflect', 'replicate'\.",
        ):
            RandomMosaic(padding_mode="bogus", cropping_mode=cropping_mode)

    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection", "Constant"])
    def test_grid_sample_padding_names_rejected_5914(self, padding_mode):
        # `cropping_mode="resample"` used to pass grid_sample's own names through; names are matched as given.
        with pytest.raises(ValueError, match=f"'{padding_mode}' is not a valid padding_mode"):
            RandomMosaic(padding_mode=padding_mode, cropping_mode="resample")

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("padding_mode", ["constant", "reflect", "replicate"])
    def test_valid_padding_mode_forward_5914(self, cropping_mode, padding_mode, device, dtype):
        image = torch.rand(2, 3, 32, 48, device=device, dtype=dtype)
        output = RandomMosaic(
            output_size=(32, 48),
            p=1.0,
            padding_mode=padding_mode,
            cropping_mode=cropping_mode,
        )(image)
        assert output.shape == (2, 3, 32, 48)

    def test_smoke(self):
        f = RandomMosaic(data_keys=["input", "class"])
        repr = (
            "RandomMosaic(output_size=None, mosaic_grid=(2, 2), start_ratio_range=(0.3, 0.7), p=0.7,"
            " p_batch=1.0, same_on_batch=False, mosaic_grid=(2, 2), output_size=None, min_bbox_size=0.0,"
            " padding_mode=constant, resample=bilinear, align_corners=True, cropping_mode=slice)"
        )
        assert str(f) == repr

    def test_numerical(self, device, dtype):
        torch.manual_seed(76)
        f = RandomMosaic(p=1.0, data_keys=["input", "bbox_xyxy"])

        input = torch.stack(
            [torch.ones(1, 8, 8, device=device, dtype=dtype), torch.zeros(1, 8, 8, device=device, dtype=dtype)]
        )
        boxes = torch.tensor([[[4, 5, 6, 7], [1, 2, 3, 4]], [[2, 2, 6, 6], [0, 0, 0, 0]]], device=device, dtype=dtype)

        out_image, out_box = f(input, boxes)

        expected = torch.tensor(
            [
                [
                    [
                        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    ]
                ],
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ],
            ],
            device=device,
            dtype=dtype,
        )

        # The start corner is floored to the integer the slice crop uses (issue #5464), so boxes are
        # translated by whole pixels and land on integer coordinates. The boxes are exclusive and clamped to
        # [0, 8]. A box the window clips to zero width or height, such as [1, 2, 3, 4] moved by (-3, -4), is removed
        # and exports as zeros, as min_bbox_size removes boxes (kornia#6710); the inclusive storage left a one-pixel
        # sliver such as [0, 0, 1, 1].
        expected_box = torch.tensor(
            [
                [
                    [1.0, 1.0, 3.0, 3.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 6.0, 3.0, 8.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [6.0, 6.0, 8.0, 8.0],
                ],
                [
                    [0.0, 0.0, 1.0, 3.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [5.0, 0.0, 8.0, 3.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [5.0, 7.0, 8.0, 8.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        if dtype in (torch.float16, torch.bfloat16):
            rtol, atol = 1e-2, 5e-2
        else:
            rtol, atol = 1e-4, 1e-4

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)
        self.assert_close(out_box, expected_box, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("follow", ["flip", "rotation", "shear"])
    @pytest.mark.parametrize("chained", [False, True])
    def test_clipped_away_boxes_stay_removed_6710(self, follow, chained, device, dtype):
        # The 20-pixel window starts 6 to 14 pixels into the 40-pixel canvas (start_ratio_range (0.3, 0.7)), so of
        # the four tile boxes at [0, 2) and [20, 22) only the one at [20, 22) x [20, 22) stays in it, 2 x 2; the other
        # three are clipped to zero width, height or both. They are removed and stay all-zero rows after a later
        # flip, rotation or shear, which would give the line segment of an empty box an area: in the same sequence,
        # and when a second container takes the "bbox_xywh" output as input.
        images = torch.rand(2, 3, 20, 20, device=device, dtype=dtype)
        boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0]], [[0.0, 0.0, 2.0, 2.0]]], device=device, dtype=dtype)
        later = {
            "flip": RandomHorizontalFlip(p=1.0),
            "rotation": RandomRotation((45.0, 45.0), p=1.0),
            "shear": RandomAffine(0.0, shear=(30.0, 30.0), p=1.0),
        }[follow]
        keys = ["input", "bbox_xywh"]
        if chained:
            images, boxes = AugmentationSequential(RandomMosaic((20, 20), p=1.0), data_keys=keys)(images, boxes)
            out = AugmentationSequential(later, data_keys=keys)(images, boxes)[1]
        else:
            out = AugmentationSequential(RandomMosaic((20, 20), p=1.0), later, data_keys=keys)(images, boxes)[1]
        self.assert_close(out[:, :3], torch.zeros_like(out[:, :3]), atol=0.0, rtol=0.0)
        assert bool((out[:, 3, 2:] > 0).all())

    def test_bbox_xywh_zero_extent_rows_are_no_box_6710(self, device, dtype):
        # A zero-width row is accepted and removed: a shear would turn its vertical segment into a 2 x 2 box. The
        # 2 x 2 box next to it is sheared as usual. A negative width still raises.
        images = torch.rand(1, 3, 20, 20, device=device, dtype=dtype)
        boxes = torch.tensor([[[4.0, 3.0, 0.0, 2.0], [4.0, 3.0, 2.0, 2.0]]], device=device, dtype=dtype)
        shear = AugmentationSequential(RandomAffine(0.0, shear=(45.0, 45.0), p=1.0), data_keys=["input", "bbox_xywh"])
        out = shear(images, boxes)[1]
        self.assert_close(out[0, 0], torch.zeros_like(out[0, 0]), atol=0.0, rtol=0.0)
        assert bool((out[0, 1, 2:] >= 2).all())
        boxes[0, 0, 2] = -1.0
        with pytest.raises(ValueError, match="negative widths"):
            shear(images, boxes)

    def test_far_edge_is_formed_before_the_box_dtype_6710(self, device):
        # A 258-pixel output has the far edge 258, which bfloat16 holds, and the last pixel centre 257, which it
        # rounds to 256. The clip bound adds the pixel to the centre before the cast, so boxes over the far edge
        # stop at 258, not 256.
        images = torch.rand(2, 3, 258, 258, device=device)
        corners = torch.tensor([[[0.0, 0.0, 258.0, 258.0]]] * 2, device=device, dtype=torch.bfloat16)
        mosaic = AugmentationSequential(RandomMosaic((258, 258), p=1.0), data_keys=["input", "bbox"])
        _, out = mosaic(images, Boxes.from_tensor(corners))
        assert out.to_tensor("xyxy").amax().item() == 258.0

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_p(self, p, device, dtype):
        f = RandomMosaic(output_size=(300, 300), p=p, data_keys=["input", "bbox_xyxy"])

        input = torch.randn((2, 3, 224, 224), generator=torch.Generator().manual_seed(0)).to(device, dtype)
        boxes = torch.tensor(
            [
                # image 1
                [[70.0, 5, 150, 100], [60, 180, 175, 220]],  # head  # feet
                # image 2
                [[75, 30, 175, 140], [0, 0, 0, 0]],  # head  # placeholder
            ],
            device=device,
            dtype=dtype,
        )

        torch.manual_seed(1)
        out_image, out_boxes = f(input, boxes)
        applied = (f._params["batch_prob"] > 0.5).tolist()
        # Seed 1 gates (skip, skip), (skip, apply) and (apply, apply) for p = 0, 0.5 and 1.
        assert applied == {0.0: [False, False], 0.5: [False, True], 1.0: [True, True]}[p]
        assert out_image.shape == (2, 3, 300, 300)
        assert out_boxes.shape == (2, 8 if any(applied) else 2, 4)
        for b in (b for b, selected in enumerate(applied) if not selected):
            # A skipped sample sits unscaled in the top-left corner of the zero canvas and keeps its boxes,
            # followed by zero padding up to the mosaic box count, including sample 1's zero row.
            self.assert_close(out_image[b, :, :224, :224], input[b], rtol=0, atol=0)
            assert out_image[b, :, 224:].count_nonzero() == 0
            assert out_image[b, :, :, 224:].count_nonzero() == 0
            self.assert_close(out_boxes[b, :2], boxes[b], rtol=0, atol=0)
            assert out_boxes[b, 2:].count_nonzero() == 0


class TestRandomJigsaw(BaseTester):
    @pytest.mark.parametrize("p", [0.0, 1.0])
    @pytest.mark.parametrize("gate", [None, [0.0, 0.0], [1.0, 0.0]])
    @pytest.mark.parametrize(
        ("shape", "grid"),
        [((2, 1, 9, 13), (2, 3)), ((2, 3, 3, 4), (2, 2)), ((2, 1, 8, 13), (2, 3))],
    )
    def test_invalid_grid_before_gate_4651(self, p, gate, shape, grid, device, dtype):
        image = torch.zeros(shape, device=device, dtype=dtype)
        aug = RandomJigsaw(grid=grid, p=p)
        params = None
        if gate is not None:
            params = aug.forward_parameters(image.shape)
            params["batch_prob"] = torch.tensor(gate)
        with pytest.raises(RuntimeError, match="must be divisible by grid"):
            aug(image, params=params)

    def test_single_cell_grid(self, device, dtype):
        # A 1 x 1 grid has one permutation, the one ensure_perm rejects; drawing used to loop forever.
        with pytest.raises(ValueError, match="at least two patches"):
            RandomJigsaw(grid=(1, 1))
        image = torch.rand(2, 1, 4, 4, device=device, dtype=dtype)
        self.assert_close(RandomJigsaw(grid=(1, 1), p=1.0, ensure_perm=False)(image), image)

    def test_smoke(self, device, dtype):
        f = RandomJigsaw(data_keys=["input"])
        repr = "RandomJigsaw(grid=(4, 4), p=0.5, p_batch=1.0, same_on_batch=False, grid=(4, 4))"
        assert str(f) == repr

    @pytest.mark.parametrize(
        ("shape", "grid"), [((2, 1, 4, 8), (2, 4)), ((2, 1, 8, 4), (4, 2)), ((2, 1, 4, 8), (2, 2))]
    )
    def test_non_square_output_is_a_patch_permutation(self, shape, grid, device, dtype):
        # Every patch of the input is distinct, so the output must hold each of them exactly once, in a new order.
        torch.manual_seed(0)
        input = torch.arange(torch.Size(shape).numel(), device=device, dtype=dtype).reshape(shape)
        output = RandomJigsaw(grid=grid, p=1.0, data_keys=["input"])(input)

        def patches(x):
            ph, pw = x.shape[-2] // grid[0], x.shape[-1] // grid[1]
            patch_grid = x.unfold(2, ph, ph).unfold(3, pw, pw).permute(0, 2, 3, 1, 4, 5)
            return patch_grid.reshape(x.shape[0], grid[0] * grid[1], -1)

        # The input's patches are in row-major order with increasing first values; sort the output's the same way.
        out_patches, in_patches = patches(output), patches(input)
        for out_sample, in_sample in zip(out_patches, in_patches):
            order = out_sample[:, 0].argsort()
            self.assert_close(out_sample[order], in_sample, rtol=0, atol=0)
            assert not torch.equal(out_sample, in_sample)

    def test_numerical(self, device, dtype):
        torch.manual_seed(22)
        f = RandomJigsaw(grid=(2, 2), p=1.0, data_keys=["input"])

        input = torch.arange(32, device=device, dtype=dtype).reshape(2, 1, 4, 4)

        out_image = f(input)

        expected = torch.tensor(
            [
                [[[2.0, 3.0, 0.0, 1.0], [6.0, 7.0, 4.0, 5.0], [8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]]],
                [
                    [
                        [24.0, 25.0, 18.0, 19.0],
                        [28.0, 29.0, 22.0, 23.0],
                        [16.0, 17.0, 26.0, 27.0],
                        [20.0, 21.0, 30.0, 31.0],
                    ]
                ],
            ],
            device=device,
            dtype=dtype,
        )

        self.assert_close(out_image, expected, rtol=1e-4, atol=1e-4)

    def test_same_on_batch(self, device, dtype):
        # Identical samples must come out identical: one permutation is drawn for the whole batch.
        torch.manual_seed(76)
        f = RandomJigsaw(grid=(2, 2), p=1.0, data_keys=["input"], same_on_batch=True)
        input = torch.arange(16, device=device, dtype=dtype).reshape(1, 1, 4, 4).repeat(4, 3, 1, 1)
        output = f(input)
        assert not torch.equal(output[0], input[0])
        for sample in output[1:]:
            self.assert_close(sample, output[0], rtol=0, atol=0)

    @pytest.mark.parametrize("p", [0.0, 0.5])
    def test_partial_batch_passthrough(self, p, device, dtype):
        # Regression for the partial-batch corruption where apply_transform sliced the
        # batch down to the to-apply subset and returned it as the whole output.
        # The output batch size must always equal the input, and samples that were not
        # selected for the transform must pass through byte-identical.
        torch.manual_seed(76)
        f = RandomJigsaw(grid=(2, 2), p=p, data_keys=["input"])

        input = torch.randn((12, 3, 16, 16), device=device, dtype=dtype)
        output = f(input)

        assert output.shape == input.shape
        to_apply = f._params["batch_prob"] > 0.5
        untouched = ~to_apply
        if untouched.any():
            self.assert_close(output[untouched], input[untouched])


class TestRandomTransplantation(BaseTester):
    def test_smoke(self, device, dtype):
        torch.manual_seed(22)

        mask = torch.zeros(2, 3, 3, device=device, dtype=dtype)
        mask[0, 0:2, 0:2] = 1
        mask[1, 1:2, 1:2] = 2
        image = mask.clone().unsqueeze(dim=1)

        f = RandomTransplantation(p=1, excluded_labels=[0])
        image_out, mask_out = f(image, mask)

        mask_out_expected = torch.tensor(
            [[[1, 1, 0], [1, 2, 0], [0, 0, 0]], [[1, 1, 0], [1, 1, 0], [0, 0, 0]]], device=device, dtype=dtype
        )

        self.assert_close(mask_out, mask_out_expected)
        self.assert_close(image_out, mask_out_expected.unsqueeze(dim=1))

    def test_no_excluded_labels_transplants(self, device, dtype):
        # With nothing excluded every donor label stays eligible, so with p=1 some pixels change. On MPS the
        # ``all`` reduction over the empty excluded-label axis is undefined (usually False, and it varies between
        # processes) and used to drop every label, which made this class flaky there.
        torch.manual_seed(22)
        mask = torch.zeros(2, 4, 4, device=device, dtype=dtype)
        mask[0, :2, :2] = 1
        mask[1, 2:, 2:] = 2
        image = mask.clone().unsqueeze(dim=1)

        f = RandomTransplantation(p=1)
        image_out, mask_out = f(image, mask)

        assert len(f._params["selected_labels"]) == 2
        assert f._params["selection"].any()
        assert not torch.equal(mask_out, mask)
        self.assert_close(image_out.squeeze(dim=1), mask_out)

    def test_mask_only(self, device, dtype):
        torch.manual_seed(22)

        mask = torch.zeros(2, 3, 3, device=device, dtype=dtype)
        mask[0, 0:2, 0:2] = 1
        mask[1, 1:2, 1:2] = 2

        f = RandomTransplantation(p=1, excluded_labels=[0], data_keys=["mask"])
        mask_out = f(mask)

        mask_out_expected = torch.tensor(
            [[[1, 1, 0], [1, 2, 0], [0, 0, 0]], [[1, 1, 0], [1, 1, 0], [0, 0, 0]]], device=device, dtype=dtype
        )

        self.assert_close(mask_out, mask_out_expected)

    @pytest.mark.parametrize("n_spatial", [2, 3, 4])
    def test_module(self, n_spatial, device, dtype):
        torch.manual_seed(22)

        spatial_dimensions = [10] * n_spatial
        image = torch.rand(4, 3, *spatial_dimensions, device=device, dtype=dtype)
        mask = torch.zeros(4, *spatial_dimensions, device=device, dtype=dtype)
        mask_additional = torch.randint(0, 2, (4, *spatial_dimensions), device=device, dtype=dtype)

        selection = torch.zeros(*spatial_dimensions, device=device, dtype=torch.bool)
        selection[tuple([slice(0, 5)] * n_spatial)] = True
        assert selection.sum() == 5**n_spatial

        # Transplant rectangle from the (i - 1)-th to the i-th image
        for i in range(4):
            mask[i, selection] = i + 1

        image_copy = image.clone()
        mask_copy = mask.clone()
        mask_additional_copy = mask_additional.clone()

        f = RandomTransplantation(p=1, excluded_labels=[0])
        image_out, mask_out, mask_additional_out = f(image, mask, mask_additional, data_keys=["input", "mask", "mask"])

        self.assert_close(image, image_copy)
        self.assert_close(mask, mask_copy)
        self.assert_close(mask_additional, mask_additional_copy)

        for i in range(4):
            selection_moved = mask_out[i, selection]
            selection_unchanged = mask_out[i, ~selection]
            self.assert_close(selection_moved, torch.full_like(selection_moved, (i - 1) % 4 + 1))
            self.assert_close(selection_unchanged, torch.full_like(selection_unchanged, 0))
            self.assert_close(image_out[i, :, selection], image[(i - 1) % 4, :, selection])
            self.assert_close(image_out[i, :, ~selection], image[i, :, ~selection])
            self.assert_close(mask_additional_out[i, selection], mask_additional[(i - 1) % 4, selection])
            self.assert_close(mask_additional_out[i, ~selection], mask_additional[i, ~selection])

    def test_apply_none(self, device, dtype):
        torch.manual_seed(22)
        image = torch.rand(4, 3, 10, 10, device=device, dtype=dtype)
        mask = torch.randint(0, 2, (4, 10, 10), device=device, dtype=dtype)

        f = RandomTransplantation(p=0)
        image_out, mask_out = f(image, mask)

        assert torch.all(f._params["batch_prob"] == 0)
        assert len(f._params["selected_labels"]) == 0

        self.assert_close(image_out, image)
        self.assert_close(mask_out, mask)

    @pytest.mark.parametrize("wrapper", [AugmentationSequential, lambda x: x])
    def test_repeating(self, wrapper, device, dtype):
        torch.manual_seed(22)
        image = torch.rand(4, 3, 10, 10, device=device, dtype=dtype)
        mask = torch.randint(0, 2, (4, 10, 10), device=device, dtype=dtype)

        f = wrapper(RandomTransplantation(p=0.5))
        image_out, mask_out = f(image, mask, data_keys=["input", "mask"])
        image_out_same, mask_out_same = f(image, mask, params=f._params, data_keys=["input", "mask"])
        image_out_different, mask_out_different = f(image, mask, data_keys=["input", "mask"])

        self.assert_close(image_out, image_out_same)
        self.assert_close(mask_out, mask_out_same)
        with pytest.raises(AssertionError):
            self.assert_close(image_out, image_out_different)
        with pytest.raises(AssertionError):
            self.assert_close(mask_out, mask_out_different)

    @pytest.mark.parametrize("wrapper", [AugmentationSequential, lambda x: x])
    def test_data_keys(self, wrapper, device, dtype):
        torch.manual_seed(22)
        image = torch.rand(4, 3, 10, 10, device=device, dtype=dtype)
        mask = torch.randint(0, 2, (4, 10, 10), device=device, dtype=dtype)

        f = wrapper(RandomTransplantation(p=1))
        torch.manual_seed(22)
        image_out, mask_out = f(image, mask, data_keys=["input", "mask"])
        torch.manual_seed(22)
        mask_out2, image_out2 = f(mask, image, data_keys=["mask", "input"])

        self.assert_close(image_out, image_out2)
        self.assert_close(mask_out, mask_out2)

    @pytest.mark.parametrize("wrapper", [AugmentationSequential])
    def test_dict_input(self, wrapper, device, dtype):
        torch.manual_seed(22)
        image = torch.rand(4, 3, 10, 10, device=device, dtype=dtype)
        mask = torch.randint(0, 2, (4, 10, 10), device=device, dtype=dtype)

        f = wrapper(RandomTransplantation(p=1), data_keys=None)
        torch.manual_seed(22)
        dict_input = {"image": image, "mask": mask}
        aug_dict_output = f(dict_input)
        torch.manual_seed(22)
        dict_input2 = {"mask": mask, "image": image}
        aug_dict_output2 = f(dict_input2)

        image_out = aug_dict_output["image"]
        mask_out = aug_dict_output["mask"]
        image_out2 = aug_dict_output2["image"]
        mask_out2 = aug_dict_output2["mask"]

        self.assert_close(image_out, image_out2)
        self.assert_close(mask_out, mask_out2)

    @pytest.mark.parametrize("n_spatial", [2, 3])
    def test_sequential(self, n_spatial, device, dtype):
        torch.manual_seed(22)
        spatial_dimensions = [10] * n_spatial
        image = torch.rand(4, 3, *spatial_dimensions, device=device, dtype=dtype)
        mask = torch.randint(0, 2, (4, *spatial_dimensions), device=device, dtype=dtype)

        if n_spatial == 2:
            f = RandomTransplantation(p=1)
        elif n_spatial == 3:
            f = RandomTransplantation3D(p=1)
        else:
            raise ValueError("n_spatial must be 2 or 3 since AugmentationSequential only supports 2D and 3D input")

        torch.manual_seed(22)
        image_out, mask_out = f(image, mask)

        torch.manual_seed(22)
        image_out2, mask_out2 = AugmentationSequential(f)(image, mask, data_keys=["image", "mask"])

        self.assert_close(image_out, image_out2)
        if n_spatial == 2:
            assert mask_out2.shape == (mask.shape[0], 1, *mask.shape[1:])
            self.assert_close(mask_out, mask_out2[:, 0])
        else:
            self.assert_close(mask_out, mask_out2)

    @pytest.mark.parametrize(
        "input_shape_image, input_shape_mask, target_shape_image",
        [
            ((1, 2, 3, 4), (1, 3, 4), (1, 2, 3, 4)),  # (B, C, H, W)
            ((1, 2, 5, 3, 4), (1, 5, 3, 4), (1, 2, 5, 3, 4)),  # (B, C, D, H, W)
            ((1, 1, 1, 1), (1, 1, 1), (1, 1, 1, 1)),  # (B, C, H, W)
        ],
    )
    def test_cardinality(self, input_shape_image, input_shape_mask, target_shape_image, device, dtype):
        torch.manual_seed(22)
        image = torch.rand(input_shape_image, device=device, dtype=dtype)
        mask = torch.randint(0, 2, input_shape_mask, device=device, dtype=dtype)

        f = RandomTransplantation(p=1)
        image_out, mask_out = f(image, mask)

        assert image_out.shape == target_shape_image
        assert mask_out.shape == torch.Size([s for i, s in enumerate(target_shape_image) if i != 1])

    def test_gradcheck(self, device):
        torch.manual_seed(22)
        # Two samples, so every acceptor takes the labelled pixels of the other one: with a single sample the
        # transplantation copies the image onto itself and the gradient is the identity whatever the op does.
        image = torch.rand(2, 3, 2, 2, device=device, dtype=torch.float64)
        mask = torch.tensor([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 2.0]]], device=device, dtype=torch.float64)
        aug = RandomTransplantation(p=1.0, excluded_labels=[0])
        aug(image, mask)
        params = aug._params

        self.gradcheck(lambda x: aug(x, mask, params=params)[0], (image,))

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
    def test_exception(self, device, dtype):
        torch.manual_seed(22)
        image = torch.rand(1, 3, 2, 2, device=device, dtype=torch.float64)
        mask = torch.randint(0, 2, (1, 2, 2), device=device, dtype=torch.float64)
        f = RandomTransplantation(p=1.0)
        f(image, mask)
        params = f._params

        with pytest.raises(Exception, match="excluded_labels must be a 1-dimensional"):
            RandomTransplantation(p=1.0, excluded_labels=torch.tensor([[0, 1]], device=device, dtype=dtype))

        f = RandomTransplantation(p=1.0)
        with pytest.raises(Exception, match=r"Length of keys.*does not match number of inputs"):
            f(image, mask, data_keys=["input", "mask", "mask"])

        params_copy = copy.deepcopy(params)
        params_copy["selected_labels"] = torch.tensor([[0, 1]], device=device, dtype=dtype)
        del params_copy["selection"]
        with pytest.raises(Exception, match=r"selected_labels must be a 1-dimensional torch\.tensor"):
            f(image, mask, params=params_copy)

        params_copy = copy.deepcopy(params)
        params_copy["selected_labels"] = torch.tensor([0, 1], device=device, dtype=dtype)
        del params_copy["selection"]
        with pytest.raises(Exception, match="There cannot be more selected labels"):
            f(image, mask, params=params_copy)

        with pytest.raises(Exception, match="Every segmentation mask must have one fewer dimension"):
            f(image.unsqueeze(dim=-1), mask)

        image = torch.rand(1, 3, 2, 5, device=device, dtype=torch.float64)
        with pytest.raises(Exception, match="The dimensions of the input image and segmentation mask must match"):
            f(image, mask)

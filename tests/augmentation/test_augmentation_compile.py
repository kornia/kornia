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

import copy
import pickle

import pytest
import torch
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend

import kornia.augmentation as K
from kornia.core._compat import torch_version_lt

from testing.augmentation.utils import oversized_random_crop_params
from testing.base import BaseTester, dynamo_is_available


class TestAugmentationCompile(BaseTester):
    def test_dynamo_color_jiggle(self, device, dtype, torch_optimizer):
        input = torch.rand(4, 3, 64, 64, device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=1.0),
            K.ColorJiggle(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                order=(0, 1, 2, 3),
                p=1.0,
            ),
        )

        compiled = torch_optimizer(aug, fullgraph=True)
        output = compiled(input)

        assert output.shape == input.shape
        assert torch.isfinite(output).all()

    def test_dynamo_sequential_does_not_import_numpy(self, device, dtype, torch_optimizer, monkeypatch):
        # The container's NumPy-input check must not load NumPy through the lazy loader: Dynamo cannot trace
        # ``importlib.import_module``, so the first compiled call in a fresh process broke the graph.
        from kornia.core.external import numpy as lazy_numpy

        monkeypatch.setattr(lazy_numpy, "module", None)
        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0))
        self.assert_close(torch_optimizer(aug, fullgraph=True)(input), input.flip(-1))

    def test_dynamo_sequential_mask_does_not_import_pil(self, device, dtype, torch_optimizer, monkeypatch):
        # Converting a PIL mask must not load PIL through the lazy loader for a tensor mask, for the same reason.
        from kornia.core.external import PILImage as lazy_pil

        monkeypatch.setattr(lazy_pil, "module", None)
        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
        out_input, out_mask = torch_optimizer(aug, fullgraph=True)(input, mask)
        self.assert_close(out_input, input.flip(-1))
        self.assert_close(out_mask, mask.flip(-1))

    @pytest.mark.parametrize("keepdim", [None, True])
    def test_dynamo_sequential_bhw_mask_5598(self, device, dtype, torch_optimizer, keepdim):
        # A (B, H, W) mask takes its batch size from ``batch_prob``; reading it from the ``forward_input_shape``
        # tensor was a data-dependent branch, on the way in and, under keepdim, on the way out.
        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        mask = torch.rand(2, 8, 8, device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=1.0),
            data_keys=["input", "mask"],
            keepdim=keepdim,
        )
        out_input, out_mask = torch_optimizer(aug, fullgraph=True)(input, mask)
        self.assert_close(out_input, input.flip(-1))
        self.assert_close(out_mask, mask.flip(-1) if keepdim else mask.flip(-1).unsqueeze(1))

    def test_dynamo_sequential_fisheye_categorical_mask_4420(self, device, dtype, torch_optimizer):
        center = torch.zeros(2, device=device, dtype=dtype)
        aug = K.AugmentationSequential(
            K.RandomFisheye(center, center, torch.ones_like(center), p=0.5), data_keys=["input", "mask"]
        )
        image = torch.rand(2, 3, 5, 7, device=device, dtype=dtype)
        mask = torch.arange(2049, 2119, device=device).reshape(2, 1, 5, 7)
        params = aug.forward_parameters(image.shape)
        assert params[0].data is not None
        params[0].data["batch_prob"] = torch.tensor([1.0, 0.0], device=device)
        expected_image, expected_mask = aug(image, mask, params=params)
        compiled = torch_optimizer(aug, fullgraph=True)
        out_image, out_mask = compiled(image, mask, params=params)
        self.assert_close(out_image, expected_image)
        self.assert_close(out_mask, expected_mask, atol=0, rtol=0)
        self.assert_close(out_mask[1], mask[1], atol=0, rtol=0)

    def test_dynamo_sequential_bbox(self, device, dtype, torch_optimizer):
        # The 'bbox' key imports through Boxes.from_tensor('vertices_plus'), whose finiteness check is
        # asynchronous, so the box path compiles with fullgraph=True (#4177).
        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        bbox = torch.tensor([[[1.0, 1.0], [4.0, 1.0], [4.0, 5.0], [1.0, 5.0]]], device=device, dtype=dtype)
        bbox = bbox.expand(2, 1, 4, 2).contiguous()
        aug = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "bbox"])
        expected = aug(input, bbox)
        actual = torch_optimizer(aug, fullgraph=True)(input, bbox)
        self.assert_close(actual[0], expected[0])
        self.assert_close(actual[1], expected[1])

    def test_compile_distinct_classes(self, device, dtype, torch_optimizer):
        # More classes than Dynamo's default per-code-object cache limit (#4658).
        augmentations = [
            K.RandomHorizontalFlip(p=1),
            K.RandomVerticalFlip(p=1),
            K.RandomInvert(p=1),
            K.RandomGrayscale(p=1),
            K.RandomBrightness(p=1),
            K.RandomContrast(p=1),
            K.RandomGamma(p=1),
            K.RandomSharpness(p=1),
            K.RandomSolarize(p=1),
        ]
        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        compiled = []
        for aug in augmentations:
            # Isolate shared entry-frame caching here. Crop and CLAHE random-path
            # tests separately trace parameter sampling and check graph reuse.
            params = aug.forward_parameters(input.shape)
            counter = CompileCounter()
            fn = torch_optimizer(aug, backend=counter, fullgraph=True)
            self.assert_close(fn(input, params=params), aug(input, params=params))
            assert counter.frame_count > 0
            compiled.append((aug, fn, params, counter, counter.frame_count))
        for aug, fn, params, counter, frames in compiled:
            self.assert_close(fn(input, params=params), aug(input, params=params))
            assert counter.frame_count == frames

    @pytest.mark.parametrize(
        "resample,align_corners",
        [("bilinear", True), ("bilinear", False), ("bicubic", True), ("bicubic", False), ("nearest", None)],
    )
    @pytest.mark.parametrize("size", [(5, 7), (1, 1)])
    def test_compile_resized_crop_replay(self, device, dtype, torch_optimizer, resample, align_corners, size):
        aug = K.RandomResizedCrop(size, resample=resample, align_corners=align_corners)
        input = torch.rand(2, 3, 12, 15, device=device, dtype=dtype, requires_grad=True)
        counter = CompileCounter()
        fn = torch_optimizer(aug, backend=counter, fullgraph=True)
        # Include singleton crops, up/downsampling, borders and different boxes within a batch.
        boxes = [
            ((0, 0, 15, 12), (2, 3, 7, 6)),
            ((4, 2, 1, 1), (1, 0, 11, 10)),
            ((2, 5, 10, 4), (7, 1, 4, 9)),
            ((0, 0, 5, 7), (3, 2, 7, 5)),
        ]
        for batch_boxes in boxes:
            params = aug.forward_parameters(input.shape)
            params["src"] = torch.tensor(
                [[[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]] for x, y, w, h in batch_boxes],
                device=device,
                dtype=dtype,
            )
            expected = aug(input, params=params)
            actual = fn(input, params=params)
            self.assert_close(actual, expected)
            weights = torch.rand_like(actual)
            actual_grad = torch.autograd.grad(actual, input, weights)[0]
            if (
                device.type == "mps"
                and torch_version_lt(2, 15, 0)
                and size == (1, 1)
                and (resample == "nearest" or (resample == "bilinear" and align_corners))
            ):
                # On MPS before torch 2.15, eager interpolate backward can drop the aligned bilinear
                # gradient or send nearest-exact's to a neighbour. A single output samples exactly
                # the top-left (aligned bilinear) or centre (nearest-exact) pixel of each crop.
                expected_grad = torch.zeros_like(input)
                for i, (x, y, w, h) in enumerate(batch_boxes):
                    if resample == "nearest":
                        x, y = x + w // 2, y + h // 2
                    expected_grad[i, :, y, x] = weights[i, :, 0, 0]
            elif device.type == "cuda" and resample == "nearest":
                # CUDA's nearest-exact interpolate backward, which the eager slice crop uses, can send a pixel's
                # gradient to its neighbour: a crop axis of 12 pixels resized to one reads pixel 6 and sends the
                # gradient to pixel 5. The gather of the compiled crop routes it to the pixel it read, so compare with
                # the eager crop on the CPU, in float32 for half dtypes. This is the PyTorch bug
                # https://github.com/pytorch/pytorch/issues/97135; drop this branch once it is fixed.
                reference_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                reference = input.detach().to("cpu", reference_dtype).requires_grad_()
                cpu_params = {key: value.cpu() if torch.is_tensor(value) else value for key, value in params.items()}
                expected_grad = torch.autograd.grad(
                    aug(reference, params=cpu_params), reference, weights.to("cpu", reference_dtype)
                )[0].to(device, dtype)
            elif device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
                # CUDA half interpolate backward rounds atomic updates. Compare with
                # float32 accumulation, as in the real-backend replay tests below.
                reference = input.detach().float().requires_grad_()
                expected_grad = torch.autograd.grad(aug(reference, params=params), reference, weights.float())[0].to(
                    dtype
                )
            else:
                expected_grad = torch.autograd.grad(expected, input, weights)[0]
            self.assert_close(actual_grad, expected_grad)
        assert counter.frame_count == 1

    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_compile_resized_crop_random(self, device, dtype, torch_optimizer, same_on_batch):
        aug = K.RandomResizedCrop((8, 8), same_on_batch=same_on_batch)
        input = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        counter = CompileCounter()
        fn = torch_optimizer(aug, backend=counter, fullgraph=True)
        outputs = [fn(input) for _ in range(20)]
        assert all(output.shape == (2, 3, 8, 8) for output in outputs)
        assert any(not torch.equal(outputs[0], output) for output in outputs[1:])
        assert counter.frame_count == 1

    def test_forward_code_qualname(self):
        for cls in (K.RandomHorizontalFlip, K.RandomVerticalFlip):
            assert cls.forward.__code__.co_qualname == f"{cls.__qualname__}.forward"

    @pytest.mark.parametrize("backend", ["eager", "inductor"])
    def test_compile_nearest_dynamic_shape(self, device, dtype, torch_optimizer, backend):
        aug = K.RandomResizedCrop((46, 22), resample="nearest", align_corners=None)
        counter = CompileCounter() if backend == "eager" else CompileCounterWithBackend(backend)
        fn = torch_optimizer(aug, backend=counter, fullgraph=True, dynamic=True)
        frames = None
        for height, width in [(14, 26), (18, 30), (22, 34)]:
            input = torch.rand(2, 3, height, width, device=device, dtype=dtype)
            params = aug.forward_parameters(input.shape)
            params["src"] = (
                torch.tensor(
                    [[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]],
                    device=device,
                    dtype=dtype,
                )
                .expand(2, -1, -1)
                .clone()
            )
            self.assert_close(fn(input, params=params), aug(input, params=params), atol=0, rtol=0)
            if frames is None:
                # Cold Inductor can invoke the backend twice during initial dynamic
                # compilation. Changing spatial sizes must reuse the resulting graph.
                frames = counter.frame_count
                assert frames > 0
            assert counter.frame_count == frames

    def test_forward_copy_and_pickle(self, device, dtype):
        aug = K.RandomHorizontalFlip(p=1)
        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        for clone in (copy.deepcopy(aug), pickle.loads(pickle.dumps(aug))):  # noqa: S301
            self.assert_close(clone(input), input.flip(-1))

    @pytest.mark.parametrize(
        "resample,align_corners",
        [("bilinear", True), ("bilinear", False), ("bicubic", True), ("bicubic", False), ("nearest", None)],
    )
    def test_compile_resized_crop_backend(self, device, dtype, torch_optimizer, resample, align_corners):
        aug = K.RandomResizedCrop((9, 11), resample=resample, align_corners=align_corners)
        input = torch.rand(2, 3, 16, 17, device=device, dtype=dtype, requires_grad=True)
        params = aug.forward_parameters(input.shape)
        expected = aug(input, params=params)
        actual = torch_optimizer(aug, fullgraph=True)(input, params=params)
        self.assert_close(actual, expected)
        weights = torch.rand_like(actual)
        actual_grad = torch.autograd.grad(actual, input, weights)[0]
        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
            # CUDA interpolate accumulates half gradients with reduced precision. Use
            # its float32 result as the oracle for our float32 tap accumulation.
            reference = input.detach().float().requires_grad_()
            expected_grad = torch.autograd.grad(aug(reference, params=params), reference, weights.float())[0].to(dtype)
        else:
            expected_grad = torch.autograd.grad(expected, input, weights)[0]
        self.assert_close(actual_grad, expected_grad)
        # Exercise sampling and resizing in one graph, not just parameter replay.
        fresh = K.RandomResizedCrop((9, 11), resample=resample, align_corners=align_corners)
        fn = torch_optimizer(fresh, fullgraph=True)
        assert fn(input).shape == fn(input).shape == (2, 3, 9, 11)

    @pytest.mark.parametrize("backend", ["eager", "inductor"])
    def test_compile_nearest_upsample_gradient(self, device, dtype, torch_optimizer, backend):
        torch.manual_seed(17)
        aug = K.RandomResizedCrop((32, 32), resample="nearest", align_corners=None)
        input = torch.rand(1, 1, 2, 2, device=device, dtype=dtype, requires_grad=True)
        params = aug.forward_parameters(input.shape)
        params["src"] = torch.zeros(1, 4, 2, device=device, dtype=dtype)
        actual = torch_optimizer(aug, backend=backend, fullgraph=True)(input, params=params)
        self.assert_close(actual, aug(input, params=params), atol=0, rtol=0)
        weights = torch.rand_like(actual)
        # All 1024 output gradients accumulate into one pixel. Half atomics can
        # saturate here; use float32 accumulation for both half dtypes as the oracle.
        reference = input.detach().to(torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype)
        reference.requires_grad_()
        expected_grad = torch.autograd.grad(aug(reference, params=params), reference, weights.to(reference))[0]
        self.assert_close(torch.autograd.grad(actual, input, weights)[0], expected_grad.to(dtype))

    def test_compile_nearest_rounding(self, device, dtype, torch_optimizer):
        aug = K.RandomResizedCrop((46, 22), resample="nearest", align_corners=None)
        input = torch.arange(14 * 26, device=device, dtype=dtype).reshape(1, 1, 14, 26)
        params = aug.forward_parameters(input.shape)
        params["src"] = torch.tensor([[[0, 0], [25, 0], [25, 13], [0, 13]]], device=device, dtype=dtype)
        self.assert_close(
            torch_optimizer(aug, fullgraph=True)(input, params=params), aug(input, params=params), atol=0, rtol=0
        )

    def test_compile_nearest_without_resize(self, device, dtype, torch_optimizer):
        aug = K.RandomResizedCrop((4, 4), scale=(1, 1), ratio=(1, 1), resample="nearest")
        input = torch.rand(1, 1, 4, 4, device=device, dtype=dtype)
        self.assert_close(torch_optimizer(aug, fullgraph=True)(input), aug(input))

    def test_compile_inherited_override(self, device, dtype, torch_optimizer):
        class CustomFlip(K.RandomHorizontalFlip):
            def forward(self, input, params=None, *, offset=2):
                return super().forward(input, params=params) + offset

        class InheritedFlip(CustomFlip):
            pass

        input = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        aug = InheritedFlip(p=1)
        self.assert_close(torch_optimizer(aug, fullgraph=True)(input, offset=3), input.flip(-1) + 3)
        self.assert_close(copy.deepcopy(aug)(input), input.flip(-1) + 2)

    @pytest.mark.parametrize("channels,channels_last", [(1, False), (4, False), (4, True)])
    def test_compile_nearest_large_output(self, device, dtype, torch_optimizer, channels, channels_last):
        aug = K.RandomResizedCrop((1, 210), resample="nearest", align_corners=None)
        input = torch.rand(2, channels, 2, 465, device=device, dtype=dtype)
        if channels_last:
            input = input.contiguous(memory_format=torch.channels_last)
        fn = torch_optimizer(aug, fullgraph=True)
        # Large float64 CPU outputs use a different ATen nearest kernel. Full-width
        # cropped rows can change between channels-last and strided batch layouts.
        for boxes in [
            ((0, 0, 465, 2), (0, 0, 465, 2)),
            ((0, 0, 465, 1), (0, 0, 465, 1)),
            ((0, 0, 465, 1), (0, 1, 465, 1)),
            ((1, 0, 463, 2), (0, 0, 465, 2)),
        ]:
            params = aug.forward_parameters(input.shape)
            params["src"] = torch.tensor(
                [[[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]] for x, y, w, h in boxes],
                device=device,
                dtype=dtype,
            )
            self.assert_close(fn(input, params=params), aug(input, params=params), atol=0, rtol=0)

    def test_inherited_static_forward(self, device, dtype):
        class StaticFlip(K.RandomHorizontalFlip):
            @staticmethod
            def forward(input):
                return input + 1

        class InheritedFlip(StaticFlip):
            pass

        input = torch.rand(1, 1, 2, 2, device=device, dtype=dtype)
        self.assert_close(InheritedFlip()(input), input + 1)

    @pytest.mark.parametrize("nested_first", [False, True])
    def test_compile_nested_container_matrix(self, device, dtype, torch_optimizer, nested_first):
        # A nested container records its matrix inside the compiled outer forward (#4476).
        nested = K.AugmentationSequential(K.RandomVerticalFlip(p=1.0))
        horizontal = K.RandomHorizontalFlip(p=1.0)
        aug = K.AugmentationSequential(*([nested, horizontal] if nested_first else [horizontal, nested]))
        input = torch.rand(1, 1, 4, 6, device=device, dtype=dtype)
        self.assert_close(torch_optimizer(aug, fullgraph=True)(input), input.flip((-2, -1)))
        expected = torch.tensor([[[-1.0, 0.0, 5.0], [0.0, -1.0, 3.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        self.assert_close(aug.transform_matrix, expected)


class TestRandomCropCompile(BaseTester):
    @pytest.mark.parametrize("padding_mode", ["constant", "reflect", "replicate"])
    def test_compile_crop_replay(self, device, dtype, torch_optimizer, padding_mode):
        aug = K.RandomCrop((5, 7), padding=(2, 1, 3, 2), padding_mode=padding_mode)
        input = torch.rand(2, 3, 12, 15, device=device, dtype=dtype, requires_grad=True)
        counter = CompileCounter()
        fn = torch_optimizer(aug, backend=counter)
        for offset in range(10):
            params = aug.forward_parameters(input.shape)
            params["src"] = torch.tensor(
                [
                    [[offset, 0], [offset + 6, 0], [offset + 6, 4], [offset, 4]],
                    [[1, 2], [3, 2], [3, 5], [1, 5]],
                ],
                device=device,
                dtype=dtype,
            )
            expected = aug(input, params=params)
            actual = fn(input, params=params)
            self.assert_close(actual, expected)
            weights = torch.rand_like(actual)
            actual_grad = torch.autograd.grad(actual, input, weights)[0]
            if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
                # CUDA half interpolate backward rounds atomic updates. Compare with
                # float32 accumulation, as in the real-backend replay tests below.
                reference = input.detach().float().requires_grad_()
                expected_grad = torch.autograd.grad(aug(reference, params=params), reference, weights.float())[0].to(
                    dtype
                )
            else:
                expected_grad = torch.autograd.grad(expected, input, weights)[0]
            self.assert_close(actual_grad, expected_grad)
            if offset == 1:
                frames = counter.frame_count
        assert counter.frame_count == frames

    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_compile_crop_random(self, device, dtype, torch_optimizer, same_on_batch):
        aug = K.RandomCrop((32, 32), same_on_batch=same_on_batch)
        input = torch.rand(32, 3, 64, 64, device=device, dtype=dtype)
        counter = CompileCounter()
        fn = torch_optimizer(aug, backend=counter)
        outputs = []
        for i in range(40):
            outputs.append(fn(input))
            if i == 1:
                frames = counter.frame_count
        assert all(output.shape == (32, 3, 32, 32) for output in outputs)
        assert any(not torch.equal(outputs[0], output) for output in outputs[1:])
        assert counter.frame_count == frames

    @pytest.mark.parametrize("size,pad_if_needed", [((7, 9), False), ((19, 23), False), ((19, 23), True)])
    def test_compile_crop_backend(self, device, dtype, torch_optimizer, size, pad_if_needed):
        aug = K.RandomCrop(size, pad_if_needed=pad_if_needed, padding=1)
        input = torch.rand(2, 3, 12, 15, device=device, dtype=dtype, requires_grad=True)
        fn = torch_optimizer(aug)
        for _ in range(3):
            # (19, 23) without pad_if_needed exceeds the 14 x 17 padded canvas, which a forward call rejects (#4414);
            # its replayed parameters still reach the oversized-crop scaling.
            params = oversized_random_crop_params(aug, input.shape)
            expected = aug(input, params=params)
            actual = fn(input, params=params)
            self.assert_close(actual, expected)
            weights = torch.rand_like(actual)
            actual_grad = torch.autograd.grad(actual, input, weights)[0]
            if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
                # Compare against opmath accumulation, as for compiled resized crops above.
                reference = input.detach().float().requires_grad_()
                expected_grad = torch.autograd.grad(aug(reference, params=params), reference, weights.float())[0].to(
                    dtype
                )
            else:
                expected_grad = torch.autograd.grad(expected, input, weights)[0]
            self.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("augmentation", [K.RandomCrop, K.RandomResizedCrop])
    @pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
    @pytest.mark.parametrize("resample", ["bilinear", "bicubic"])
    def test_compile_crop_without_resize_nonfinite(
        self, device, dtype, torch_optimizer, augmentation, nonfinite, resample
    ):
        aug = augmentation((3, 3), resample=resample)
        input = torch.arange(16, device=device, dtype=dtype).reshape(1, 1, 4, 4)
        input[..., 1, 1] = nonfinite
        params = aug.forward_parameters(input.shape)
        params["src"] = torch.tensor([[[0, 0], [2, 0], [2, 2], [0, 2]]], device=device, dtype=dtype)
        actual = torch_optimizer(aug)(input, params=params)
        expected = aug(input, params=params)
        self.assert_close(actual.isnan(), expected.isnan())
        self.assert_close(actual.isinf(), expected.isinf())
        self.assert_close(actual.nan_to_num(), expected.nan_to_num(), atol=0, rtol=0)

    @pytest.mark.parametrize("size,align_corners", [(41, False), (42, True)])
    def test_compile_identity_resize_coordinates(self, device, dtype, torch_optimizer, size, align_corners):
        aug = K.RandomResizedCrop((size, size), align_corners=align_corners)
        input = torch.rand(1, 1, size, size, device=device, dtype=dtype)
        params = aug.forward_parameters(input.shape)
        params["src"] = torch.tensor(
            [[[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]]], device=device, dtype=dtype
        )
        self.assert_close(torch_optimizer(aug, fullgraph=True)(input, params=params), input, atol=0, rtol=0)


class TestContainerCompile(BaseTester):
    # Named without "compile" or "dynamo" so the ordinary jobs collect it: the CompileCounter backend needs no
    # optimizer, and those jobs are the only ones that run torch 2.5.1 with Dynamo (Python 3.11 and 3.12).
    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    @pytest.mark.parametrize("disable_features", [True, False])
    @pytest.mark.parametrize(
        "container,data_keys",
        [
            (K.ImageSequential, None),
            (K.AugmentationSequential, ["input"]),
            (K.AugmentationSequential, ["input", "mask"]),
        ],
    )
    def test_eager_backend_traces_container_in_one_graph(self, device, dtype, container, data_keys, disable_features):
        # Dynamo on torch 2.5.1 cannot trace isinstance() against a PEP 604 union (#5223).
        torch._dynamo.reset()
        kwargs = {} if data_keys is None else {"data_keys": data_keys}
        aug = container(K.RandomHorizontalFlip(p=1.0), **kwargs)
        aug.disable_features = disable_features
        input = torch.rand(1, 3, 4, 6, device=device, dtype=dtype)
        args = (input,) * len(data_keys or ["input"])
        counter = CompileCounter()
        fn = torch.compile(aug, backend=counter, fullgraph=True)
        actual, expected = fn(*args), aug(*args)
        if len(args) == 1:
            actual, expected = [actual], [expected]
        assert len(actual) == len(args)
        for out, ref in zip(actual, expected, strict=True):
            self.assert_close(out, ref)
            self.assert_close(out, input.flip(-1))
        assert counter.frame_count == 1

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    @pytest.mark.parametrize(
        "make_first",
        [
            pytest.param(lambda: K.Resize((6, 10)), id="Resize"),
            pytest.param(lambda: K.Resize(6), id="Resize-side"),
            pytest.param(lambda: K.LongestMaxSize(10), id="LongestMaxSize"),
            pytest.param(lambda: K.SmallestMaxSize(6), id="SmallestMaxSize"),
            pytest.param(lambda: K.CenterCrop((6, 10)), id="CenterCrop"),
            pytest.param(lambda: K.RandomCrop((6, 10)), id="RandomCrop"),
            pytest.param(lambda: K.RandomResizedCrop((6, 10)), id="RandomResizedCrop"),
            pytest.param(lambda: K.PadTo((12, 15)), id="PadTo"),
        ],
    )
    @pytest.mark.parametrize("data_keys", [["input"], ["input", "mask"]], ids=["input", "input-mask"])
    def test_eager_backend_traces_resizes_and_crops_in_one_graph(self, device, dtype, make_first, data_keys):
        # The size the second child gets, and the choice between a resized and an untouched mask, were read back from
        # sampled tensors, which a fullgraph trace cannot do.
        if "mask" in data_keys and torch_version_lt(2, 15, 0):
            pytest.skip("Older Dynamo cannot trace the matrix of a mask, rebuilt from the recorded input shape.")
        torch._dynamo.reset()
        aug = K.AugmentationSequential(make_first(), K.CenterCrop((4, 5)), data_keys=data_keys)
        args = (torch.rand(2, 3, 9, 13, device=device, dtype=dtype),) * len(data_keys)
        params = aug.forward_parameters(args[0].shape)
        # The second child draws its parameters for the size the first one returns.
        assert params[1].data["forward_input_shape"].tolist() == list(make_first()(args[0]).shape)
        expected = aug(*args, params=params)
        counter = CompileCounter()
        fn = torch.compile(aug, backend=counter, fullgraph=True)
        torch.manual_seed(3)
        sampled = fn(*args)
        assert counter.frame_count == 1
        torch.manual_seed(3)
        eager = aug(*args)
        actual = fn(*args, params=params)
        if len(args) == 1:
            sampled, eager, actual, expected = [sampled], [eager], [actual], [expected]
        for draw, draw_ref, out, ref in zip(sampled, eager, actual, expected, strict=True):
            assert draw.shape == (2, 3, 4, 5)
            self.assert_close(draw, draw_ref)
            self.assert_close(out, ref)

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    def test_eager_backend_traces_image_sequential_with_a_crop_in_one_graph(self, device, dtype):
        torch._dynamo.reset()
        input = torch.arange(2 * 9 * 13, device=device, dtype=torch.float32).view(2, 1, 9, 13).to(dtype)
        counter = CompileCounter()
        fn = torch.compile(
            K.ImageSequential(K.CenterCrop((7, 9)), K.CenterCrop((3, 5))), backend=counter, fullgraph=True
        )
        self.assert_close(fn(input), input[..., 3:6, 4:9], rtol=0, atol=0)
        assert counter.frame_count == 1

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    @pytest.mark.skipif(torch_version_lt(2, 15, 0), reason="older Dynamo cannot trace the matrix of a mask")
    def test_eager_backend_traces_a_padded_mask_in_one_graph(self, device, dtype):
        torch._dynamo.reset()
        input = torch.arange(2 * 9 * 13, device=device, dtype=torch.float32).view(2, 1, 9, 13).to(dtype)
        aug = K.AugmentationSequential(K.PadTo((12, 15)), K.CenterCrop((8, 13)), data_keys=["input", "mask"])
        counter = CompileCounter()
        out_input, out_mask = torch.compile(aug, backend=counter, fullgraph=True)(input, input + 1)
        # PadTo adds zeros at the bottom and right. The window starts at (2, 1) and holds one padded row and column.
        self.assert_close(out_input, torch.nn.functional.pad(input[..., 2:, 1:], (0, 1, 0, 1)), rtol=0, atol=0)
        self.assert_close(out_mask, torch.nn.functional.pad(input[..., 2:, 1:] + 1, (0, 1, 0, 1)), rtol=0, atol=0)
        assert counter.frame_count == 1

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    def test_eager_backend_traces_mask_container_with_child_flags_in_one_graph(self, device, dtype):
        # The default mask options are filtered against each child's flags; Normalize has flags, a flip has none.
        torch._dynamo.reset()
        aug = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=1.0), K.Normalize(mean=0.0, std=1.0), data_keys=["input", "mask"]
        )
        input = torch.rand(1, 3, 4, 6, device=device, dtype=dtype)
        counter = CompileCounter()
        out_input, out_mask = torch.compile(aug, backend=counter, fullgraph=True)(input, input)
        self.assert_close(out_input, input.flip(-1))
        self.assert_close(out_mask, input.flip(-1))
        assert counter.frame_count == 1

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    @pytest.mark.parametrize("mask_batch", [1, 2])
    def test_eager_backend_traces_video_container_with_mask_in_one_graph(self, device, dtype, mask_batch):
        # The video mask checks (#5624) run on every call; Dynamo on torch 2.5.1 cannot trace next() with a default.
        torch._dynamo.reset()
        aug = K.AugmentationSequential(K.VideoSequential(K.RandomHorizontalFlip(p=1.0)), data_keys=["input", "mask"])
        video = torch.rand(2, 4, 3, 4, 6, device=device, dtype=dtype)
        mask = torch.rand(mask_batch, 4, 1, 4, 6, device=device, dtype=dtype)
        counter = CompileCounter()
        out_video, out_mask = torch.compile(aug, backend=counter, fullgraph=True)(video, mask)
        self.assert_close(out_video, video.flip(-1))
        self.assert_close(out_mask, mask.expand(2, -1, -1, -1, -1).flip(-1))
        assert counter.frame_count == 1

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    def test_eager_backend_traces_replay_without_importing_numpy(self, device, dtype, container, monkeypatch):
        # As in a fresh process: kornia has not loaded NumPy yet, and Dynamo cannot trace the import. ``params`` is
        # not a tensor, so the container checks whether it is an array.
        from kornia.core.external import numpy as lazy_numpy

        torch._dynamo.reset()
        input = torch.rand(2, 3, 4, 6, device=device, dtype=dtype) / 2
        aug = container(K.RandomBrightness((1.0, 1.0), p=1.0))
        params = aug.forward_parameters(input.shape)
        params[0].data["brightness_factor"][:] = 1.25  # its own draws leave the image as it is
        monkeypatch.setattr(lazy_numpy, "module", None)
        counter = CompileCounter()
        fn = torch.compile(aug, backend=counter, fullgraph=True)
        self.assert_close(fn(input, params=params), input + 0.25)
        assert counter.frame_count == 1
        assert lazy_numpy.module is None

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    def test_eager_replay_after_a_traced_image_call_follows_edited_params(self, device, dtype):
        # A traced image call cannot snapshot its params, so an eager replay recomputes from the edited dict.
        torch._dynamo.reset()
        image = torch.rand(2, 1, 16, 16, device=device, dtype=dtype)
        keypoints = torch.tensor([[[3.0, 4.0]], [[9.0, 12.0]]], device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomAffine(30.0, p=1.0), data_keys=["input", "keypoints"])
        params = aug.forward_parameters(image.shape)
        torch.compile(aug, backend=CompileCounter())(image, keypoints, params=params)
        params[0].data["angle"][:] = torch.tensor([0.0, 25.0], device=device, dtype=dtype)
        replayed = aug(keypoints, params=params, data_keys=["keypoints"])
        _, expected = aug(image, keypoints, params=params)
        self.assert_close(replayed, expected)

    def test_dynamo_sequential_annotations_share_the_image_matrix(self, device, dtype, torch_optimizer):
        # Recomputing from ``forward_input_shape`` makes the matrix batch size data-dependent inside fullgraph capture.
        aug = K.AugmentationSequential(
            K.RandomAffine(30.0, p=1.0), K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask", "keypoints"]
        )
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        keypoints = torch.tensor([[[1.0, 2.0], [5.0, 6.0]]], device=device, dtype=dtype).expand(2, -1, -1)
        out_image, out_mask, out_keypoints = torch_optimizer(aug, fullgraph=True)(image, image[:, :1], keypoints)
        assert out_image.shape == image.shape
        assert out_mask.shape == (2, 1, 8, 8)
        assert out_keypoints.shape == keypoints.shape

    @pytest.mark.parametrize("p, alpha", [(1.0, None), (0.5, None), (0.5, (1.0, 0.25))])
    def test_dynamo_sequential_elastic_keypoints_and_boxes_4420(
        self, p, alpha, device, dtype, torch_optimizer, optimizer_backend
    ):
        # The point solver has a fixed step count and no host read, so the whole call stays in one graph.
        if optimizer_backend == "jit":
            pytest.skip("the container does not script")
        from kornia.constants import DataKey

        aug = K.AugmentationSequential(
            K.RandomElasticTransform(kernel_size=(3, 3), alpha=(0.5, 0.5), p=p),
            data_keys=["input", "keypoints", "bbox_xyxy", "bbox_xywh"],
            extra_args=None if alpha is None else {DataKey.INPUT: {"alpha": alpha}},
        )
        image = torch.rand(2, 3, 16, 16, device=device, dtype=dtype)
        keypoints = torch.tensor([[[1.0, 2.0], [5.0, 6.0]]], device=device, dtype=dtype).expand(2, -1, -1).clone()
        boxes = torch.tensor([[[2.0, 3.0, 10.0, 12.0]]], device=device, dtype=dtype).expand(2, -1, -1).clone()
        # The exclusive xywh key takes the path that removes boxes the image clips away.
        xywh = torch.tensor([[[2.0, 3.0, 8.0, 9.0]]], device=device, dtype=dtype).expand(2, -1, -1).clone()
        params = aug.forward_parameters(image.shape)
        expected = aug(image, keypoints, boxes, xywh, params=params)
        actual = torch_optimizer(aug, fullgraph=True)(image, keypoints, boxes, xywh, params=params)
        for out, ref in zip(actual, expected, strict=True):
            self.assert_close(out, ref)

    @pytest.mark.skipif(not dynamo_is_available(), reason="no Dynamo on this torch/python pair")
    def test_traced_replay_of_another_draw_after_a_traced_image_call(self, device, dtype):
        # A traced image call records its params dict without a snapshot. A traced replay of another draw still has to
        # see that its dict is not the recorded one and recompute, instead of reusing the image call's matrix.
        torch._dynamo.reset()
        image = torch.rand(2, 1, 16, 16, device=device, dtype=dtype)
        keypoints = torch.tensor([[[3.0, 4.0]], [[9.0, 12.0]]], device=device, dtype=dtype)
        aug = K.AugmentationSequential(K.RandomAffine(30.0, p=1.0), data_keys=["input", "keypoints"])
        params = aug.forward_parameters(image.shape)
        other = aug.forward_parameters(image.shape)
        traced = torch.compile(aug, backend=CompileCounter())
        traced(image, keypoints, params=params)
        replayed = traced(keypoints, params=other, data_keys=["keypoints"])
        _, expected = aug(image, keypoints, params=other)
        self.assert_close(replayed, expected)

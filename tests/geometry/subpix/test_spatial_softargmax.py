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

import io
import itertools
import math
import warnings

import pytest
import torch
from torch.nn.functional import mse_loss

import kornia
from kornia.geometry.subpix.spatial_soft_argmax import (
    _get_center_kernel2d,
    _get_center_kernel3d,
    conv_quad_interp3d,
)

from testing.base import BaseTester, deterministic_algorithms_on_cuda

# A logit that saturates the softmax to an exact one-hot in every dtype (exp(-1e4) is 0 even in float64) and, unlike
# 1e16, is finite in float16, where an infinite logit turns the softmax into nan.
_PEAK = 1e4


class TestStridedSubpixel(BaseTester):
    @pytest.mark.parametrize(
        "operation", ["conv_soft_argmax2d", "conv_soft_argmax3d", "conv_quad_interp3d", "iterative_quad_interp3d"]
    )
    @pytest.mark.parametrize("layout", ["channels_last", "batch_channel_transpose", "spatial_transpose", "slice"])
    def test_heatmap_layout(self, device, dtype, operation, layout):
        shape = (2, 3, 5, 7) if operation.endswith("2d") else (2, 3, 5, 6, 7)
        sample = torch.arange(math.prod(shape), device=device, dtype=torch.float32)
        sample = sample.sin().reshape(shape).to(dtype)
        if layout == "channels_last":
            memory_format = torch.channels_last if len(shape) == 4 else torch.channels_last_3d
            sample = sample.to(memory_format=memory_format)
        elif layout == "batch_channel_transpose":
            sample = sample.transpose(0, 1)
        elif layout == "spatial_transpose":
            sample = sample.transpose(-1, -2)
        else:
            sample = sample[..., ::2]
        assert not sample.is_contiguous()
        function = getattr(kornia.geometry.subpix, operation)
        kwargs = {"output_value": True} if "soft_argmax" in operation else {}

        expected = function(sample.contiguous(), **kwargs)
        actual = function(sample, **kwargs)

        for result, reference in zip(actual, expected):
            self.assert_close(result, reference, atol=0, rtol=0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="MPS does not support float64")
    @pytest.mark.parametrize("operation", ["conv_soft_argmax2d", "conv_soft_argmax3d"])
    def test_channels_last_gradient(self, device, operation):
        shape = (2, 3, 5, 7) if operation.endswith("2d") else (2, 3, 5, 6, 7)
        sample = torch.arange(math.prod(shape), device=device, dtype=torch.float64).sin().reshape(shape)
        reference = sample.clone().requires_grad_()
        memory_format = torch.channels_last if len(shape) == 4 else torch.channels_last_3d
        strided = sample.to(memory_format=memory_format).requires_grad_()
        function = getattr(kornia.geometry.subpix, operation)

        expected = function(reference, output_value=True)
        actual = function(strided, output_value=True)
        expected_grad = torch.autograd.grad(sum(value.sum() for value in expected), reference)[0]
        actual_grad = torch.autograd.grad(sum(value.sum() for value in actual), strided)[0]

        self.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("operation", ["conv_quad_interp3d", "iterative_quad_interp3d"])
    @pytest.mark.parametrize("layout", ["channels_last", "batch_channel_transpose", "spatial_transpose"])
    def test_precomputed_mask_layout(self, device, dtype, operation, layout):
        sample = torch.arange(2 * 3 * 5 * 6 * 7, device=device, dtype=torch.float32).sin()
        sample = sample.reshape(2, 3, 5, 6, 7).to(dtype)
        mask = kornia.geometry.subpix.nms3d(sample, (3, 3, 3), True)
        if layout == "channels_last":
            mask = mask.to(memory_format=torch.channels_last_3d)
        elif layout == "batch_channel_transpose":
            mask, sample = mask.transpose(0, 1), sample.transpose(0, 1).contiguous()
        else:
            mask, sample = mask.transpose(-1, -2), sample.transpose(-1, -2).contiguous()
        assert not mask.is_contiguous()
        function = getattr(kornia.geometry.subpix, operation)

        expected = function(sample, precomputed_nms_mask=mask.contiguous())
        actual = function(sample, precomputed_nms_mask=mask)

        for result, reference in zip(actual, expected):
            self.assert_close(result, reference, atol=0, rtol=0)


class TestCenterKernel2d(BaseTester):
    def test_smoke(self, device, dtype):
        kernel = _get_center_kernel2d(3, 4, device=device).to(dtype=dtype)
        assert kernel.shape == (2, 2, 3, 4)

    def test_odd(self, device, dtype):
        kernel = _get_center_kernel2d(3, 3, device=device).to(dtype=dtype)
        expected = torch.tensor(
            [
                [
                    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                ],
                [
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(kernel, expected, atol=1e-4, rtol=1e-4)

    def test_even(self, device, dtype):
        kernel = _get_center_kernel2d(2, 2, device=device).to(dtype=dtype)
        expected = torch.ones(2, 2, 2, 2, device=device, dtype=dtype) * 0.25
        expected[0, 1] = 0
        expected[1, 0] = 0
        self.assert_close(kernel, expected, atol=1e-4, rtol=1e-4)


class TestCenterKernel3d(BaseTester):
    def test_smoke(self, device, dtype):
        kernel = _get_center_kernel3d(6, 3, 4, device=device).to(dtype=dtype)
        assert kernel.shape == (3, 3, 6, 3, 4)

    def test_odd(self, device, dtype):
        kernel = _get_center_kernel3d(3, 5, 7, device=device).to(dtype=dtype)
        expected = torch.zeros(3, 3, 3, 5, 7, device=device, dtype=dtype)
        expected[0, 0, 1, 2, 3] = 1.0
        expected[1, 1, 1, 2, 3] = 1.0
        expected[2, 2, 1, 2, 3] = 1.0
        self.assert_close(kernel, expected, atol=1e-4, rtol=1e-4)

    def test_even(self, device, dtype):
        kernel = _get_center_kernel3d(2, 4, 3, device=device).to(dtype=dtype)
        expected = torch.zeros(3, 3, 2, 4, 3, device=device, dtype=dtype)
        expected[0, 0, :, 1:3, 1] = 0.25
        expected[1, 1, :, 1:3, 1] = 0.25
        expected[2, 2, :, 1:3, 1] = 0.25
        self.assert_close(kernel, expected, atol=1e-4, rtol=1e-4)


class TestSpatialSoftArgmax2d(BaseTester):
    def test_smoke(self, device, dtype):
        sample = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.SpatialSoftArgmax2d()
        assert m(sample).shape == (1, 1, 2)

    def test_smoke_batch(self, device, dtype):
        sample = torch.zeros(2, 1, 2, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.SpatialSoftArgmax2d()
        assert m(sample).shape == (2, 1, 2)

    def test_repr(self) -> None:
        # The repr dropped the opening parenthesis: "SpatialSoftArgmax2dtemperature=1.0, ...)".
        assert repr(kornia.geometry.subpix.SpatialSoftArgmax2d()) == (
            "SpatialSoftArgmax2d(temperature=1.0, normalized_coordinates=True)"
        )

    @pytest.mark.parametrize("shape", [(0, 3, 4, 5), (2, 0, 4, 5)])
    def test_empty_batch_or_channels(self, device, dtype, shape):
        sample = torch.rand(shape, device=device, dtype=dtype)
        m = kornia.geometry.subpix.SpatialSoftArgmax2d()
        assert m(sample).shape == (*shape[:2], 2)
        assert kornia.geometry.subpix.spatial_soft_argmax2d(sample).shape == (*shape[:2], 2)

    def test_top_left_normalized(self, device, dtype):
        sample = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        sample[..., 0, 0] = _PEAK

        coord = kornia.geometry.subpix.spatial_soft_argmax2d(sample, normalized_coordinates=True)
        self.assert_close(coord[..., 0].item(), -1.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[..., 1].item(), -1.0, atol=1e-4, rtol=1e-4)

    def test_top_left(self, device, dtype):
        sample = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        sample[..., 0, 0] = _PEAK

        coord = kornia.geometry.subpix.spatial_soft_argmax2d(sample, normalized_coordinates=False)
        self.assert_close(coord[..., 0].item(), 0.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[..., 1].item(), 0.0, atol=1e-4, rtol=1e-4)

    def test_bottom_right_normalized(self, device, dtype):
        sample = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        sample[..., -1, -1] = _PEAK

        coord = kornia.geometry.subpix.spatial_soft_argmax2d(sample, normalized_coordinates=True)
        self.assert_close(coord[..., 0].item(), 1.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[..., 1].item(), 1.0, atol=1e-4, rtol=1e-4)

    def test_bottom_right(self, device, dtype):
        sample = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        sample[..., -1, -1] = _PEAK

        coord = kornia.geometry.subpix.spatial_soft_argmax2d(sample, normalized_coordinates=False)
        self.assert_close(coord[..., 0].item(), 2.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[..., 1].item(), 1.0, atol=1e-4, rtol=1e-4)

    def test_batch2_n2(self, device, dtype):
        sample = torch.zeros(2, 2, 2, 3, device=device, dtype=dtype)
        sample[0, 0, 0, 0] = _PEAK  # top-left
        sample[0, 1, 0, -1] = _PEAK  # top-right
        sample[1, 0, -1, 0] = _PEAK  # bottom-left
        sample[1, 1, -1, -1] = _PEAK  # bottom-right

        coord = kornia.geometry.subpix.spatial_soft_argmax2d(sample)
        self.assert_close(coord[0, 0, 0].item(), -1.0, atol=1e-4, rtol=1e-4)  # top-left
        self.assert_close(coord[0, 0, 1].item(), -1.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[0, 1, 0].item(), 1.0, atol=1e-4, rtol=1e-4)  # top-right
        self.assert_close(coord[0, 1, 1].item(), -1.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[1, 0, 0].item(), -1.0, atol=1e-4, rtol=1e-4)  # bottom-left
        self.assert_close(coord[1, 0, 1].item(), 1.0, atol=1e-4, rtol=1e-4)
        self.assert_close(coord[1, 1, 0].item(), 1.0, atol=1e-4, rtol=1e-4)  # bottom-right
        self.assert_close(coord[1, 1, 1].item(), 1.0, atol=1e-4, rtol=1e-4)

    def test_temperature_divides_input(self, device, dtype):
        # An asymmetric map: a soft-argmax at T = 0.5 must equal the expectation of softmax(x / 0.5).
        sample = torch.tensor([[[[0.0, 1.0, 3.0], [2.0, -1.0, 0.5]]]], device=device, dtype=dtype)
        # The float64 reference is computed on CPU: MPS has no float64.
        probs = torch.softmax(sample.cpu().double().reshape(1, 1, -1) / 0.5, dim=-1).view(1, 1, 2, 3)
        expected = kornia.geometry.subpix.spatial_expectation2d(probs, normalized_coordinates=False)
        expected = expected.to(device=device, dtype=dtype)

        actual = kornia.geometry.subpix.spatial_soft_argmax2d(sample, 0.5, normalized_coordinates=False)
        self.assert_close(actual, expected)
        module = kornia.geometry.subpix.SpatialSoftArgmax2d(temperature=0.5, normalized_coordinates=False)
        self.assert_close(module(sample), expected)

    def test_nonpositive_temperature_raises(self, device, dtype):
        sample = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Temperature should be positive"):
            kornia.geometry.subpix.spatial_soft_argmax2d(sample, 0.0)
        with pytest.raises(ValueError, match="Temperature should be positive"):
            kornia.geometry.subpix.SpatialSoftArgmax2d(temperature=-1.0)(sample)

    def test_gradcheck(self, device):
        sample = torch.rand(2, 3, 3, 2, device=device, dtype=torch.float64)
        self.gradcheck(kornia.geometry.subpix.spatial_soft_argmax2d, (sample))

    def test_end_to_end(self, device, dtype):
        sample = torch.full((1, 2, 7, 7), 1.0, requires_grad=True, device=device, dtype=dtype)
        target = torch.as_tensor([[[0.0, 0.0], [1.0, 1.0]]], device=device, dtype=dtype)
        std = torch.tensor([1.0, 1.0], device=device, dtype=dtype)

        hm = kornia.geometry.subpix.spatial_softmax2d(sample)
        self.assert_close(
            hm.sum(-1).sum(-1), torch.tensor([[1.0, 1.0]], device=device, dtype=dtype), atol=1e-4, rtol=1e-4
        )

        pred = kornia.geometry.subpix.spatial_expectation2d(hm)
        self.assert_close(
            pred, torch.as_tensor([[[0.0, 0.0], [0.0, 0.0]]], device=device, dtype=dtype), atol=1e-4, rtol=1e-4
        )

        loss1 = mse_loss(pred, target, size_average=None, reduce=None, reduction="none").mean(-1, keepdim=False)
        expected_loss1 = torch.as_tensor([[0.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(loss1, expected_loss1, atol=1e-4, rtol=1e-4)

        target_hm = kornia.geometry.subpix.render_gaussian2d(target, std, sample.shape[-2:]).contiguous()

        loss2 = kornia.losses.js_div_loss_2d(hm, target_hm, reduction="none")
        expected_loss2 = torch.as_tensor([[0.0087, 0.0818]], device=device, dtype=dtype)
        self.assert_close(loss2, expected_loss2, rtol=0, atol=1e-3)

        loss = (loss1 + loss2).mean()
        loss.backward()

    def test_dynamo(self, device, dtype, torch_optimizer):
        data = torch.rand((2, 3, 7, 7), dtype=dtype, device=device)
        op = kornia.geometry.subpix.spatial_soft_argmax2d
        op_optimized = torch_optimizer(op)

        self.assert_close(op(data), op_optimized(data))


class TestConvSoftArgmax2d(BaseTester):
    def test_smoke(self, device, dtype):
        sample = torch.zeros(1, 1, 3, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.ConvSoftArgmax2d((3, 3))
        assert m(sample).shape == (1, 1, 2, 3, 3)

    def test_smoke_batch(self, device, dtype):
        sample = torch.zeros(2, 5, 3, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.ConvSoftArgmax2d()
        assert m(sample).shape == (2, 5, 2, 3, 3)

    def test_smoke_with_val(self, device, dtype):
        sample = torch.zeros(1, 1, 3, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.ConvSoftArgmax2d((3, 3), output_value=True)
        coords, val = m(sample)
        assert coords.shape == (1, 1, 2, 3, 3)
        assert val.shape == (1, 1, 3, 3)

    def test_smoke_batch_with_val(self, device, dtype):
        sample = torch.zeros(2, 5, 3, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.ConvSoftArgmax2d((3, 3), output_value=True)
        coords, val = m(sample)
        assert coords.shape == (2, 5, 2, 3, 3)
        assert val.shape == (2, 5, 3, 3)

    def test_gradcheck(self, device):
        sample = torch.rand(2, 3, 5, 5, device=device, dtype=torch.float64)
        self.gradcheck(kornia.geometry.subpix.conv_soft_argmax2d, (sample), nondet_tol=1e-8)

    def test_cold_diag(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax2d(
            (3, 3), (2, 2), (0, 0), temperature=0.05, normalized_coordinates=False, output_value=True
        )
        expected_val = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[1.0, 3.0], [1.0, 3.0]], [[1.0, 1.0], [3.0, 3.0]]]]], device=device, dtype=dtype
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_hot_diag(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax2d(
            (3, 3), (2, 2), (0, 0), temperature=10.0, normalized_coordinates=False, output_value=True
        )
        expected_val = torch.tensor([[[[0.1214, 0.0], [0.0, 0.1214]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[1.0, 3.0], [1.0, 3.0]], [[1.0, 1.0], [3.0, 3.0]]]]], device=device, dtype=dtype
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_cold_diag_norm(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax2d(
            (3, 3), (2, 2), (0, 0), temperature=0.05, normalized_coordinates=True, output_value=True
        )
        expected_val = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[-0.5, 0.5], [-0.5, 0.5]], [[-0.5, -0.5], [0.5, 0.5]]]]], device=device, dtype=dtype
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_hot_diag_norm(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax2d(
            (3, 3), (2, 2), (0, 0), temperature=10.0, normalized_coordinates=True, output_value=True
        )
        expected_val = torch.tensor([[[[0.1214, 0.0], [0.0, 0.1214]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[-0.5, 0.5], [-0.5, 0.5]], [[-0.5, -0.5], [0.5, 0.5]]]]], device=device, dtype=dtype
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_dynamo_tensor_temperature(self, device, dtype, torch_optimizer):
        # The positivity check reads a tensor temperature; it must not break graph capture.
        data = torch.zeros(1, 1, 5, 7, device=device, dtype=dtype)
        data[..., 2, 4] = 1.0
        temperature = torch.tensor(0.5, device=device, dtype=dtype)
        op = kornia.geometry.subpix.conv_soft_argmax2d
        op_opt = torch_optimizer(op, fullgraph=True)
        self.assert_close(op(data, temperature=temperature), op_opt(data, temperature=temperature))

    @pytest.mark.parametrize("kernel_size", [(3, 3), (5, 5), (7, 7), (4, 6)])
    def test_window_offset_in_pixels_5017(self, device, dtype, kernel_size):
        # Every window that holds the one hot pixel puts all its softmax weight on it, so it reports that
        # pixel, whatever the window size. The offset kernel used to span [-1, 1] instead of pixel offsets,
        # which scaled the offset by 2 / (k - 1): a 5-wide window reported x = 7 for a peak at x = 8.
        ky, kx = kernel_size
        data = torch.zeros(1, 1, 15, 17, device=device, dtype=dtype)
        data[..., 7, 8] = 50.0
        coords = kornia.geometry.subpix.conv_soft_argmax2d(
            data, kernel_size, (1, 1), (0, 0), normalized_coordinates=False
        )
        rows = torch.arange(coords.shape[-2], device=device)
        cols = torch.arange(coords.shape[-1], device=device)
        holds_peak = ((rows <= 7) & (rows > 7 - ky))[:, None] & ((cols <= 8) & (cols > 8 - kx))[None, :]
        assert holds_peak.sum().item() == kx * ky
        expected = torch.tensor([8.0, 7.0], device=device, dtype=dtype)[:, None].expand(2, kx * ky)
        self.assert_close(coords[0, 0][:, holds_peak], expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "kernel_size, padding", [((2, 2), (1, 1)), ((4, 4), (2, 2)), ((4, 6), (2, 3)), ((3, 3), (1, 1))]
    )
    @pytest.mark.parametrize("peak", [(0, 0), (6, 8)])
    def test_border_window_centre_with_padding_5066(self, device, dtype, kernel_size, padding, peak):
        # Every window that holds the one hot pixel reports it, including the border windows of an even kernel_size
        # at padding = k / 2, whose centre falls between a border pixel and a padded one. The coordinate grid used to
        # be zero-padded, so those windows averaged 0 into their centre: x = 3.5 instead of 8 at the right border.
        (ky, kx), (py, px), (row, col) = kernel_size, padding, peak
        data = torch.zeros(1, 1, 7, 9, device=device, dtype=dtype)
        data[..., row, col] = 50.0
        coords = kornia.geometry.subpix.conv_soft_argmax2d(
            data, kernel_size, (1, 1), padding, normalized_coordinates=False
        )
        rows = torch.arange(coords.shape[-2], device=device)
        cols = torch.arange(coords.shape[-1], device=device)
        holds_peak = ((rows - py <= row) & (rows - py > row - ky))[:, None] & (
            (cols - px <= col) & (cols - px > col - kx)
        )[None, :]
        n = int(holds_peak.sum())
        assert n > 0
        expected = torch.tensor([float(col), float(row)], device=device, dtype=dtype)[:, None]
        self.assert_close(coords[0, 0][:, holds_peak], expected.expand(2, n), atol=1e-4, rtol=1e-4)

    def test_window_centre_rounds_once_on_wide_maps(self, device, dtype):
        # On a flat map every full window reports its own centre. The padded centre grid is offset before its cast,
        # so a bfloat16 column is rounded once, as on an unpadded grid: offsetting after the cast rounded twice and
        # moved columns above 256 by one bfloat16 step (column 256 read 255).
        data = torch.zeros(1, 1, 3, 600, device=device, dtype=dtype)
        coords = kornia.geometry.subpix.conv_soft_argmax2d(data, (3, 3), (1, 1), (1, 1), normalized_coordinates=False)
        expected = torch.arange(1, 599, device=device, dtype=torch.float32).to(dtype)
        self.assert_close(coords[0, 0, 0, 1, 1:-1], expected, rtol=0, atol=0)

    def test_int_padding_matches_tuple(self, device, dtype):
        data = torch.zeros(1, 1, 5, 9, device=device, dtype=dtype)
        data[0, 0, 2, 8] = 5.0
        data[0, 0, 0, 0] = 3.0
        for kernel_size, padding in (((4, 4), 2), ((3, 3), 1)):
            expected = kornia.geometry.subpix.conv_soft_argmax2d(
                data, kernel_size, (1, 1), (padding, padding), normalized_coordinates=False
            )
            actual = kornia.geometry.subpix.conv_soft_argmax2d(
                data, kernel_size, (1, 1), padding, normalized_coordinates=False
            )
            self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("temperature", [0.0, float("nan"), "tensor"])
    @pytest.mark.parametrize(
        "op, shape", [("conv_soft_argmax2d", (1, 1, 3, 3)), ("conv_soft_argmax3d", (1, 1, 3, 3, 3))]
    )
    def test_nonpositive_temperature_raises(self, device, dtype, temperature, op, shape):
        data = torch.zeros(shape, device=device, dtype=dtype)
        if temperature == "tensor":
            temperature = torch.tensor([0.5, -1.0], device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Temperature should be positive"):
            getattr(kornia.geometry.subpix, op)(data, temperature=temperature)

    @pytest.mark.parametrize(
        "op, shape", [("conv_soft_argmax2d", (2, 3, 5, 7)), ("conv_soft_argmax3d", (2, 3, 4, 5, 7))]
    )
    def test_tensor_temperature_matches_float(self, device, dtype, op, shape):
        # A one-element tensor temperature of any rank that broadcasts against the map gives the float result: the
        # map is divided before its windows are unfolded, so a (1, 1, 1, 1) temperature does not broadcast against
        # the (N, k, L) windows instead.
        data = torch.zeros(shape, device=device, dtype=dtype)
        data[0, 1, ..., 1, 3] = 2.0
        data[1, 2, ..., 3, 5] = 1.0
        fn = getattr(kornia.geometry.subpix, op)
        expected = fn(data, temperature=0.5, output_value=True)
        for temperature_shape in ((), (1,), (1,) * len(shape)):
            temperature = torch.full(temperature_shape, 0.5, device=device, dtype=dtype)
            actual = fn(data, temperature=temperature, output_value=True)
            for got, want in zip(actual, expected):
                self.assert_close(got, want, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "op, kernel_size, padding",
        [
            ("conv_soft_argmax2d", (3, 3), (2, 1)),
            ("conv_soft_argmax2d", (1, 3), (1, 0)),
            ("conv_soft_argmax2d", (3, 3), (1, -1)),
            ("conv_soft_argmax3d", (3, 3, 3), (1, 1, 2)),
            ("conv_soft_argmax3d", (1, 3, 3), (1, 1, 1)),
            ("conv_soft_argmax3d", (3, 3, 3), (-1, 1, 1)),
        ],
    )
    def test_padding_over_half_kernel_raises(self, device, dtype, op, kernel_size, padding):
        # A padding above half the window, or a negative one, raises as the pooling kernels did: past the window
        # size a window would hold padding only and have no softmax, and a negative padding would crop the map.
        data = torch.zeros((1, 1) + (3, 5, 7)[-len(kernel_size) :], device=device, dtype=dtype)
        with pytest.raises(ValueError, match="padding must be non-negative and at most half of kernel_size"):
            getattr(kornia.geometry.subpix, op)(data, kernel_size, (1,) * len(kernel_size), padding)


class TestConvSoftArgmax3d(BaseTester):
    @pytest.mark.parametrize("batch_size,channels", [(0, 2), (2, 0)])
    @pytest.mark.parametrize("output_value", [True, False])
    @pytest.mark.parametrize("as_module", [True, False])
    @pytest.mark.parametrize("normalized_coordinates", [True, False])
    def test_empty_batch_or_channel(
        self, device, dtype, batch_size, channels, output_value, as_module, normalized_coordinates
    ):
        """Empty batch and channel axes preserve output shapes and gradients (gh-5754)."""
        data = torch.empty(batch_size, channels, 3, 8, 8, device=device, dtype=dtype, requires_grad=True)
        if as_module:
            result = kornia.geometry.subpix.ConvSoftArgmax3d(
                (3, 3, 5),
                (1, 2, 3),
                (1, 0, 1),
                output_value=output_value,
                normalized_coordinates=normalized_coordinates,
            )(data)
        else:
            result = kornia.geometry.subpix.conv_soft_argmax3d(
                data,
                (3, 3, 5),
                (1, 2, 3),
                (1, 0, 1),
                output_value=output_value,
                normalized_coordinates=normalized_coordinates,
            )
        outputs = result if isinstance(result, tuple) else (result,)
        assert len(outputs) == (2 if output_value else 1)
        expected_shapes = [(batch_size, channels, 3, 3, 3, 2), (batch_size, channels, 3, 3, 2)]
        for output, expected_shape in zip(outputs, expected_shapes):
            assert output.shape == expected_shape
            assert output.device == device
            assert output.dtype == dtype
        gradient = torch.autograd.grad([output.sum() for output in outputs], data)[0]
        assert gradient.shape == data.shape

    @pytest.mark.applies_to(dtypes=("float32",), reason="The ONNX export is checked once, in float32")
    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("op_name", ["function", "module"])
    @pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
    def test_legacy_onnx_export_matches_eager(self, dtype, op_name, dynamic):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        if op_name == "function":

            class FunctionalWrapper(torch.nn.Module):
                def forward(self, x):
                    return kornia.geometry.subpix.conv_soft_argmax3d(x)

            model = FunctionalWrapper()
        else:
            model = kornia.geometry.subpix.ConvSoftArgmax3d()
        sample = torch.rand(1, 2, 5, 8, 9, dtype=dtype)
        buffer = io.BytesIO()
        export_kwargs = {
            "input_names": ["input"],
            "output_names": ["coords", "values"],
            "opset_version": 17,
            "dynamo": False,
        }
        if dynamic:
            export_kwargs["dynamic_axes"] = {
                "input": {0: "batch", 2: "depth", 3: "height", 4: "width"},
                "coords": {0: "batch", 3: "depth_out", 4: "height_out", 5: "width_out"},
                "values": {0: "batch", 2: "depth_out", 3: "height_out", 4: "width_out"},
            }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, (sample,), buffer, **export_kwargs)

        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        inputs = [sample]
        if dynamic:
            inputs.append(torch.rand(2, 2, 7, 9, 11, dtype=dtype))
        for image in inputs:
            actual = [torch.from_numpy(value) for value in session.run(None, {"input": image.numpy()})]
            expected = model(image)
            assert isinstance(expected, tuple)
            assert len(actual) == len(expected) == 2
            for got, want in zip(actual, expected):
                self.assert_close(got, want, atol=1e-6, rtol=1e-6)

    def test_smoke(self, device, dtype):
        sample = torch.zeros(1, 1, 3, 3, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.ConvSoftArgmax3d((3, 3, 3), output_value=False)
        assert m(sample).shape == (1, 1, 3, 3, 3, 3)

    def test_smoke_with_val(self, device, dtype):
        sample = torch.zeros(1, 1, 3, 3, 3, device=device, dtype=dtype)
        m = kornia.geometry.subpix.ConvSoftArgmax3d((3, 3, 3), output_value=True)
        coords, val = m(sample)
        assert coords.shape == (1, 1, 3, 3, 3, 3)
        assert val.shape == (1, 1, 3, 3, 3)

    @pytest.mark.parametrize("stride", [1, 2])
    def test_int_stride_matches_tuple_stride(self, device: torch.device, dtype: torch.dtype, stride: int) -> None:
        # An int stride raised TypeError in _unfold3d, which unpacks the stride; the 2D form accepts an int.
        sample = torch.rand(1, 1, 4, 5, 6, device=device, dtype=dtype)

        expected = kornia.geometry.subpix.conv_soft_argmax3d(sample, (3, 3, 3), (stride,) * 3, (1, 1, 1))
        actual = kornia.geometry.subpix.conv_soft_argmax3d(sample, (3, 3, 3), stride, (1, 1, 1))

        self.assert_close(actual[0], expected[0])
        self.assert_close(actual[1], expected[1])

    def test_gradcheck(self, device):
        sample = torch.rand(1, 2, 3, 5, 5, device=device, dtype=torch.float64)
        self.gradcheck(kornia.geometry.subpix.conv_soft_argmax3d, (sample), nondet_tol=1e-8)

    def test_cold_diag(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                        ]
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax3d(
            (1, 3, 3), (1, 2, 2), (0, 0, 0), temperature=0.05, normalized_coordinates=False, output_value=True
        )
        expected_val = torch.tensor([[[[[1.0, 0.0], [0.0, 1.0]]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[[0.0, 0.0], [0.0, 0.0]]], [[[1.0, 3.0], [1.0, 3.0]]], [[[1.0, 1.0], [3.0, 3.0]]]]]],
            device=device,
            dtype=dtype,
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_hot_diag(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                        ]
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax3d(
            (1, 3, 3), (1, 2, 2), (0, 0, 0), temperature=10.0, normalized_coordinates=False, output_value=True
        )
        expected_val = torch.tensor([[[[[0.1214, 0.0], [0.0, 0.1214]]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[[0.0, 0.0], [0.0, 0.0]]], [[[1.0, 3.0], [1.0, 3.0]]], [[[1.0, 1.0], [3.0, 3.0]]]]]],
            device=device,
            dtype=dtype,
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_cold_diag_norm(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                        ]
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax3d(
            (1, 3, 3), (1, 2, 2), (0, 0, 0), temperature=0.05, normalized_coordinates=True, output_value=True
        )
        expected_val = torch.tensor([[[[[1.0, 0.0], [0.0, 1.0]]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[[0.0, 0.0], [0.0, 0.0]]], [[[-0.5, 0.5], [-0.5, 0.5]]], [[[-0.5, -0.5], [0.5, 0.5]]]]]],
            device=device,
            dtype=dtype,
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_hot_diag_norm(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0],
                        ]
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        softargmax = kornia.geometry.subpix.ConvSoftArgmax3d(
            (1, 3, 3), (1, 2, 2), (0, 0, 0), temperature=10.0, normalized_coordinates=True, output_value=True
        )
        expected_val = torch.tensor([[[[[0.1214, 0.0], [0.0, 0.1214]]]]], device=device, dtype=dtype)
        expected_coord = torch.tensor(
            [[[[[[0.0, 0.0], [0.0, 0.0]]], [[[-0.5, 0.5], [-0.5, 0.5]]], [[[-0.5, -0.5], [0.5, 0.5]]]]]],
            device=device,
            dtype=dtype,
        )
        coords, val = softargmax(sample)
        self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
        self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)

    def test_dynamo_tensor_temperature(self, device, dtype, torch_optimizer):
        # The positivity check reads a tensor temperature; it must not break graph capture.
        data = torch.zeros(1, 1, 3, 5, 7, device=device, dtype=dtype)
        data[..., 1, 2, 4] = 1.0
        temperature = torch.tensor(0.5, device=device, dtype=dtype)
        op = kornia.geometry.subpix.conv_soft_argmax3d
        op_opt = torch_optimizer(op, fullgraph=True)
        for expected, actual in zip(op(data, temperature=temperature), op_opt(data, temperature=temperature)):
            self.assert_close(expected, actual)

    @pytest.mark.parametrize("kernel_size", [(3, 3, 3), (5, 5, 5), (5, 3, 4), (4, 4, 2)])
    def test_window_offset_in_pixels_5017(self, device, dtype, kernel_size):
        # 3-D counterpart of TestConvSoftArgmax2d::test_window_offset_in_pixels_5017: the depth offset used to
        # come from linspace(-1, 1, d), so a 5-deep window reported depth 4 for a peak at depth 5.
        kz, ky, kx = kernel_size
        data = torch.zeros(1, 1, 11, 11, 13, device=device, dtype=dtype)
        data[..., 5, 4, 6] = 50.0
        coords = kornia.geometry.subpix.conv_soft_argmax3d(
            data, kernel_size, (1, 1, 1), (0, 0, 0), normalized_coordinates=False, output_value=False
        )
        levels = torch.arange(coords.shape[-3], device=device)
        rows = torch.arange(coords.shape[-2], device=device)
        cols = torch.arange(coords.shape[-1], device=device)
        holds_peak = (
            ((levels <= 5) & (levels > 5 - kz))[:, None, None]
            & ((rows <= 4) & (rows > 4 - ky))[None, :, None]
            & ((cols <= 6) & (cols > 6 - kx))[None, None, :]
        )
        assert holds_peak.sum().item() == kx * ky * kz
        # channels are (depth, x, y)
        expected = torch.tensor([5.0, 6.0, 4.0], device=device, dtype=dtype)[:, None].expand(3, kx * ky * kz)
        self.assert_close(coords[0, 0][:, holds_peak], expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "kernel_size, padding", [((3, 3, 4), (1, 1, 2)), ((2, 2, 2), (1, 1, 1)), ((4, 2, 3), (2, 1, 1))]
    )
    @pytest.mark.parametrize("peak", [(0, 0, 0), (4, 5, 6)])
    def test_border_window_centre_with_padding_5066(self, device, dtype, kernel_size, padding, peak):
        # 3-D counterpart of TestConvSoftArgmax2d::test_border_window_centre_with_padding_5066: a zero-padded
        # coordinate grid pulled every channel of an even border window toward 0, not only the straddling axis.
        (kz, ky, kx), (pz, py, px), (lev, row, col) = kernel_size, padding, peak
        data = torch.zeros(1, 1, 5, 6, 7, device=device, dtype=dtype)
        data[..., lev, row, col] = 50.0
        coords = kornia.geometry.subpix.conv_soft_argmax3d(
            data, kernel_size, (1, 1, 1), padding, normalized_coordinates=False, output_value=False
        )
        levels = torch.arange(coords.shape[-3], device=device)
        rows = torch.arange(coords.shape[-2], device=device)
        cols = torch.arange(coords.shape[-1], device=device)
        holds_peak = (
            ((levels - pz <= lev) & (levels - pz > lev - kz))[:, None, None]
            & ((rows - py <= row) & (rows - py > row - ky))[None, :, None]
            & ((cols - px <= col) & (cols - px > col - kx))[None, None, :]
        )
        n = int(holds_peak.sum())
        assert n > 0
        # channels are (depth, x, y)
        expected = torch.tensor([float(lev), float(col), float(row)], device=device, dtype=dtype)[:, None]
        self.assert_close(coords[0, 0][:, holds_peak], expected.expand(3, n), atol=1e-4, rtol=1e-4)

    def test_int_padding_matches_tuple(self, device, dtype):
        data = torch.zeros(1, 1, 4, 5, 7, device=device, dtype=dtype)
        data[0, 0, 3, 4, 6] = 5.0
        data[0, 0, 0, 0, 0] = 3.0
        for kernel_size, padding in (((2, 2, 2), 1), ((3, 3, 3), 1)):
            expected = kornia.geometry.subpix.conv_soft_argmax3d(data, kernel_size, (1, 1, 1), (padding,) * 3)
            actual = kornia.geometry.subpix.conv_soft_argmax3d(data, kernel_size, (1, 1, 1), padding)
            for got, want in zip(actual, expected):
                self.assert_close(got, want, rtol=0, atol=0)


class TestConvQuadInterp3dModule(BaseTester):
    def test_smoke(self, device, dtype):
        sample = torch.randn(2, 3, 3, 4, 4, device=device, dtype=dtype)
        nms = kornia.geometry.ConvQuadInterp3d(1)
        coord, val = nms(sample)
        assert coord.shape == (2, 3, 3, 3, 4, 4)
        assert val.shape == (2, 3, 3, 4, 4)

    def test_gradcheck(self, device):
        sample = torch.rand(1, 1, 3, 5, 5, device=device, dtype=torch.float64)
        sample[0, 0, 1, 2, 2] += 20.0
        # nondet_tol: CUDA's backward accumulates with atomics, so repeated backward passes differ by roundoff.
        self.gradcheck(kornia.geometry.ConvQuadInterp3d(), (sample), atol=1e-3, rtol=1e-3, nondet_tol=1e-8)

    def test_diag(self, device, dtype):
        sample = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0, 0],
                        [0.0, 0.0, 0.0, 0, 0.0],
                        [0.0, 0, 0.0, 0, 0.0],
                        [0.0, 0.0, 0, 0, 0.0],
                        [0.0, 0.0, 0.0, 0, 0.0],
                    ],
                    [
                        [0.0, 0.0, 0.0, 0, 0],
                        [0.0, 0.0, 1, 0, 0.0],
                        [0.0, 1, 1.2, 1.1, 0.0],
                        [0.0, 0.0, 1.0, 0, 0.0],
                        [0.0, 0.0, 0.0, 0, 0.0],
                    ],
                    [
                        [0.0, 0.0, 0.0, 0, 0],
                        [0.0, 0.0, 0.0, 0, 0.0],
                        [0.0, 0, 0.0, 0, 0.0],
                        [0.0, 0.0, 0, 0, 0.0],
                        [0.0, 0.0, 0.0, 0, 0.0],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        sample = kornia.filters.gaussian_blur2d(sample, (5, 5), (0.5, 0.5)).unsqueeze(0)
        softargmax = kornia.geometry.ConvQuadInterp3d(10)
        expected_val = torch.tensor(
            [
                [
                    [
                        [
                            [0.0, 0.0, 0.0, 0, 0],
                            [0.0, 0.0, 0.0, 0, 0.0],
                            [0.0, 0, 0.0, 0, 0.0],
                            [0.0, 0.0, 0, 0, 0.0],
                            [0.0, 0.0, 0.0, 0, 0.0],
                        ],
                        [
                            [2.2504e-04, 2.3146e-02, 1.6808e-01, 2.3188e-02, 2.3628e-04],
                            [2.3146e-02, 1.8118e-01, 7.4338e-01, 1.8955e-01, 2.5413e-02],
                            [1.6807e-01, 7.4227e-01, 1.0865e00, 8.0414e-01, 1.8482e-01],
                            [2.3146e-02, 1.8118e-01, 7.4338e-01, 1.8955e-01, 2.5413e-02],
                            [2.2504e-04, 2.3146e-02, 1.6808e-01, 2.3188e-02, 2.3628e-04],
                        ],
                        [
                            [0.0, 0.0, 0.0, 0, 0],
                            [0.0, 0.0, 0.0, 0, 0.0],
                            [0.0, 0, 0.0, 0, 0.0],
                            [0.0, 0.0, 0, 0, 0.0],
                            [0.0, 0.0, 0.0, 0, 0.0],
                        ],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        expected_coord = torch.tensor(
            [
                [
                    [
                        [
                            [
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                            ],
                            [
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                            ],
                            [
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                            ],
                        ],
                        [
                            [
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                            ],
                            [
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0495, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                            ],
                            [
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                                [0.0, 1.0, 2.0, 3.0, 4.0],
                            ],
                        ],
                        [
                            [
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [3.0, 3.0, 3.0, 3.0, 3.0],
                                [4.0, 4.0, 4.0, 4.0, 4.0],
                            ],
                            [
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [3.0, 3.0, 3.0, 3.0, 3.0],
                                [4.0, 4.0, 4.0, 4.0, 4.0],
                            ],
                            [
                                [0.0, 0.0, 0.0, 0.0, 0.0],
                                [1.0, 1.0, 1.0, 1.0, 1.0],
                                [2.0, 2.0, 2.0, 2.0, 2.0],
                                [3.0, 3.0, 3.0, 3.0, 3.0],
                                [4.0, 4.0, 4.0, 4.0, 4.0],
                            ],
                        ],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        coords, val = softargmax(sample)
        if dtype in (torch.float16, torch.bfloat16):
            # The blurred values (< 1) and the 4-digit expected literals each round by eps / 2 relative, and the
            # refined peak by one more: within the default half-precision tolerances.
            self.assert_close(val, expected_val)
            self.assert_close(coords, expected_coord)
        else:
            self.assert_close(val, expected_val, atol=1e-4, rtol=1e-4)
            self.assert_close(coords, expected_coord, atol=1e-4, rtol=1e-4)


class TestConvQuadInterp3d(BaseTester):
    def test_smoke(self, device, dtype):
        sample = torch.randn(2, 3, 3, 4, 4, device=device, dtype=dtype)
        op = kornia.geometry.subpix.ConvQuadInterp3d(n_iters=3)
        coord, val = op(sample)
        assert coord.shape == (2, 3, 3, 3, 4, 4)
        assert val.shape == (2, 3, 3, 4, 4)

    def test_exception(self, device, dtype):
        with pytest.raises(TypeError):
            conv_quad_interp3d("not_a_tensor")
        with pytest.raises(ValueError):
            conv_quad_interp3d(torch.randn(3, 4, 4, device=device, dtype=dtype))

    def test_cardinality(self, device, dtype):
        for B, C, D, H, W in [(1, 1, 3, 5, 5), (2, 4, 3, 8, 6)]:
            sample = torch.randn(B, C, D, H, W, device=device, dtype=dtype)
            coord, val = conv_quad_interp3d(sample)
            assert coord.shape == (B, C, 3, D, H, W)
            assert val.shape == (B, C, D, H, W)

    def test_gradcheck(self, device):
        sample = torch.rand(1, 1, 3, 5, 5, device=device, dtype=torch.float64)
        sample[0, 0, 1, 2, 2] += 20.0
        self.gradcheck(
            kornia.geometry.subpix.ConvQuadInterp3d(n_iters=1),
            (sample,),
            atol=1e-3,
            rtol=1e-3,
            nondet_tol=1e-8,  # CUDA's backward accumulates with atomics, so repeated passes differ by roundoff
        )

    def test_dynamo(self, device, dtype, torch_optimizer):
        sample = torch.rand(1, 1, 3, 5, 5, device=device, dtype=dtype)
        sample[0, 0, 1, 2, 2] += 20.0
        op = kornia.geometry.subpix.ConvQuadInterp3d(n_iters=1)
        op_opt = torch_optimizer(op)
        self.assert_close(op(sample)[0], op_opt(sample)[0])
        self.assert_close(op(sample)[1], op_opt(sample)[1])

    def test_float16_backward_is_finite(self, device):
        # The Hessian determinant is a product of three second derivatives, so for a
        # [0, 1] response it lands around 1e-4 and below. The forward divides by it
        # once and stays finite, but the backward scales by 1 / det**2, which float16
        # cannot represent, so the gradient used to be NaN over part of the volume.
        # Pinned in float16 specifically: bfloat16 keeps float32's exponent range.
        torch.manual_seed(0)
        sample = torch.rand(1, 1, 5, 40, 40, device=device, dtype=torch.float16, requires_grad=True)
        coords, vals = kornia.geometry.subpix.ConvQuadInterp3d()(sample)
        grad = torch.autograd.grad(coords.sum() + vals.sum(), sample)[0]
        assert torch.isfinite(grad).all()

    def test_peak_at_center(self, device, dtype):
        # A clear peak at scale=1, h=2, w=2 should return coords close to (1, 2, 2).
        sample = torch.zeros(1, 1, 3, 5, 5, device=device, dtype=dtype)
        sample[0, 0, 1, 2, 2] = 10.0
        coord, _val = conv_quad_interp3d(sample)
        # coords_max layout: dim2 = [scale, x(width), y(height)]
        assert coord[0, 0, 0, 1, 2, 2].item() == pytest.approx(1.0, abs=1e-3)  # scale
        assert coord[0, 0, 1, 1, 2, 2].item() == pytest.approx(2.0, abs=1e-3)  # x
        assert coord[0, 0, 2, 1, 2, 2].item() == pytest.approx(2.0, abs=1e-3)  # y

    def test_subpixel_shift(self, device, dtype):
        # Peak shifted slightly — subpixel offset should be non-zero.
        # Use D=5 so the center scale index 2 has valid ±1 neighbours.
        sample = torch.zeros(1, 1, 5, 7, 7, device=device, dtype=dtype)
        # Place a Gaussian-shaped peak slightly off-center (center at d=2, h=3, w=3).
        for dd in range(-1, 2):
            for dh in range(-1, 2):
                for dw in range(-1, 2):
                    dist2 = (dd - 0.2) ** 2 + (dh - 0.1) ** 2 + (dw + 0.15) ** 2
                    sample[0, 0, 2 + dd, 3 + dh, 3 + dw] += float(torch.exp(torch.tensor(-dist2 * 4)))
        coord, _ = conv_quad_interp3d(sample)
        # The refined x (width) coord at the integer peak (d=2, h=3, w=3) should shift toward -0.15.
        x_coord = coord[0, 0, 1, 2, 3, 3].item()
        assert x_coord < 3.0  # shift in negative x direction

    def test_no_keypoints(self, device, dtype):
        # Flat input — no NMS maxima, output should equal input coords/values.
        sample = torch.ones(1, 1, 3, 4, 4, device=device, dtype=dtype)
        coord, val = conv_quad_interp3d(sample)
        assert coord.shape == (1, 1, 3, 3, 4, 4)
        assert val.shape == (1, 1, 3, 4, 4)

    def test_convergence_within_iters(self, device, dtype):
        # With a clear symmetric peak a single iteration should converge.
        sample = torch.zeros(1, 1, 3, 5, 5, device=device, dtype=dtype)
        sample[0, 0, 1, 2, 2] = 5.0
        coord1, _ = conv_quad_interp3d(sample, n_iters=1)
        coord5, _ = conv_quad_interp3d(sample, n_iters=5)
        self.assert_close(coord1, coord5, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("op", ["conv_quad_interp3d", "iterative_quad_interp3d"])
    @pytest.mark.parametrize("n_iters", [1, 2])
    @pytest.mark.parametrize("axis", [0, 1, 2], ids=["scale", "x", "y"])
    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["pos", "neg"])
    def test_last_iteration_move_rejects_5038(self, device, dtype, op, n_iters, axis, sign):
        # Quadratic with its peak (value 0) 0.65 voxel from the candidate at (d, y, x) = (2, 2, 5) along one axis,
        # either way. The solve at the candidate asks for a 0.65 > max_subpixel_shift move, so the centre steps one
        # voxel toward the peak. With n_iters=1 no solve follows: the point has not converged and is rejected,
        # keeping its grid coordinates and the value read at that voxel, -(0.65)**2. It used to be reported at the
        # new centre plus the old shift, one voxel beyond the peak, with the value read at the moved voxel. With
        # n_iters=2 the solve at the new centre converges to the peak.
        D, H, W = 5, 6, 9
        candidate = [2.0, 5.0, 2.0]  # coords_max layout: dim2 = [scale, x(width), y(height)]
        peak = list(candidate)
        peak[axis] += sign * 0.65
        zz, yy, xx = torch.meshgrid(
            torch.arange(D, device=device, dtype=dtype),
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        sample = (-((zz - peak[0]) ** 2) - (xx - peak[1]) ** 2 - (yy - peak[2]) ** 2)[None, None]
        mask = torch.zeros(1, 1, D, H, W, dtype=torch.bool, device=device)
        mask[0, 0, 2, 2, 5] = True
        kwargs = {"dilation_radius": 2} if op == "conv_quad_interp3d" else {}
        coord, val = getattr(kornia.geometry.subpix, op)(sample, n_iters=n_iters, precomputed_nms_mask=mask, **kwargs)
        converged = n_iters == 2
        expected = torch.tensor(peak if converged else candidate, device=device, dtype=dtype)
        self.assert_close(coord[0, 0, :, 2, 2, 5], expected, atol=1e-4, rtol=1e-4)
        # a rejected point keeps the input value at its NMS voxel; the converged one reads the peak value 0. That 0
        # is the sum of terms of about 0.42 = 0.65**2, so a half dtype gets it to one rounding of those terms: CUDA
        # returns 0.0015 in bfloat16 and -0.00024 in float16, where the CPU and MPS on torch 2.14 happen to cancel
        # exactly. The rejected point's value is read, not summed, so it keeps the tight tolerance.
        expected_val = torch.zeros((), device=device, dtype=dtype) if converged else sample[0, 0, 2, 2, 5]
        loose = converged and dtype in (torch.float16, torch.bfloat16)
        self.assert_close(val[0, 0, 2, 2, 5], expected_val, **({} if loose else {"atol": 1e-4, "rtol": 1e-4}))

    @pytest.mark.parametrize("op", ["conv_quad_interp3d", "iterative_quad_interp3d"])
    @pytest.mark.parametrize("amplitude", [1.0, 1e-2, 1e-3])
    def test_determinant_floor_is_relative_5065(self, device, dtype, op, amplitude):
        # A maximum with a neighbour of half its value to the right: the fit is the same parabola at every amplitude
        # and peaks at x = 5 + 1/6. The determinant of its Hessian is cubic in the amplitude (-6e-9 at 1e-3), and the
        # absolute floor |det H| > 1e-7 rejected the fit as singular below an amplitude of about 2.6e-3, leaving x = 5.
        fn = getattr(kornia.geometry.subpix, op)
        volume = torch.zeros(1, 1, 4, 6, 9, device=device, dtype=dtype)
        volume[0, 0, 1, 2, 5] = amplitude
        volume[0, 0, 1, 2, 6] = 0.5 * amplitude
        coords, vals = fn(volume)
        expected = torch.tensor([1.0, 5 + 1 / 6, 2.0], device=device, dtype=dtype)
        self.assert_close(coords[0, 0, :, 1, 2, 5], expected, atol=1e-4, rtol=1e-4)
        # the fit's value at its peak, 1 + 1/48 of the maximum, scales with the amplitude as well
        self.assert_close(vals[0, 0, 1, 2, 5], torch.tensor(49 / 48 * amplitude, device=device, dtype=dtype))

        # A fit that is singular at any amplitude is still rejected: the same x profile repeated at every depth
        # has no curvature along the scale axis, so the candidate keeps its grid coordinates.
        flat = torch.zeros_like(volume)
        flat[0, 0, :, 2, 5] = amplitude
        flat[0, 0, :, 2, 6] = 0.5 * amplitude
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[0, 0, 1, 2, 5] = True
        coords, _ = fn(flat, precomputed_nms_mask=mask)
        self.assert_close(coords[0, 0, :, 1, 2, 5], torch.tensor([1.0, 5.0, 2.0], device=device, dtype=dtype))


class TestAdaptiveQuadInterp3d(BaseTester):
    def test_smoke(self, device, dtype):
        for mode in ("patch", "conv", "auto"):
            x = torch.randn(1, 1, 3, 8, 8, device=device, dtype=dtype)
            coords, vals = kornia.geometry.subpix.AdaptiveQuadInterp3d(mode=mode)(x)
            assert coords.shape == (1, 1, 3, 3, 8, 8)
            assert vals.shape == (1, 1, 3, 8, 8)

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="mode must be one of"):
            kornia.geometry.subpix.AdaptiveQuadInterp3d(mode="bogus")

    def test_patch_conv_agree(self, device, dtype):
        """patch and conv backends must produce numerically identical results."""
        torch.manual_seed(7)
        x = torch.randn(1, 1, 5, 16, 16, device=device, dtype=dtype)
        coords_p, vals_p = kornia.geometry.subpix.AdaptiveQuadInterp3d(mode="patch")(x)
        coords_c, vals_c = kornia.geometry.subpix.AdaptiveQuadInterp3d(mode="conv")(x)
        from kornia.geometry.subpix import nms3d

        mask = nms3d(x, (3, 3, 3), True)
        b, c, d, h, w = torch.where(mask)
        self.assert_close(coords_p[b, c, :, d, h, w], coords_c[b, c, :, d, h, w], atol=1e-5, rtol=1e-5)
        self.assert_close(vals_p[b, c, d, h, w], vals_c[b, c, d, h, w], atol=1e-5, rtol=1e-5)

    def test_auto_dispatches(self, device, dtype):
        """auto mode must use conv on CUDA, patch on CPU (verified via result equality)."""
        x = torch.randn(1, 1, 3, 8, 8, device=device, dtype=dtype)
        auto = kornia.geometry.subpix.AdaptiveQuadInterp3d(mode="auto")
        expected_mode = "conv" if x.is_cuda else "patch"
        ref = kornia.geometry.subpix.AdaptiveQuadInterp3d(mode=expected_mode)
        self.assert_close(auto(x)[0], ref(x)[0], atol=1e-5, rtol=1e-5)
        self.assert_close(auto(x)[1], ref(x)[1], atol=1e-5, rtol=1e-5)

    def test_gradcheck(self, device):
        x = torch.zeros(1, 1, 3, 5, 5, device=device, dtype=torch.float64)
        x[0, 0, 1, 2, 2] = 5.0
        self.gradcheck(
            kornia.geometry.subpix.AdaptiveQuadInterp3d(mode="patch"),
            (x,),
            atol=1e-3,
            rtol=1e-3,
        )

    def test_dynamo(self, device, dtype, torch_optimizer):
        x = torch.rand(1, 1, 3, 5, 5, device=device, dtype=dtype)
        x[0, 0, 1, 2, 2] += 20.0
        op = kornia.geometry.subpix.AdaptiveQuadInterp3d(mode="patch")
        op_opt = torch_optimizer(op)
        self.assert_close(op(x)[0], op_opt(x)[0])

    def test_conv_matches_iterative(self, device, dtype):
        """conv_quad_interp3d and iterative_quad_interp3d must give identical results at NMS maxima.

        Regression test for the c000_safe normalisation bug: dividing the Hessian by |centre|
        before the det-threshold check made conv accept poorly-conditioned positions that
        iterative correctly rejected, causing up to ~1 px coordinate divergence.
        """
        from kornia.geometry.subpix.nms import nms3d_minmax
        from kornia.geometry.subpix.spatial_soft_argmax import conv_quad_interp3d, iterative_quad_interp3d

        torch.manual_seed(7)
        B, C, D, H, W = 1, 1, 5, 32, 32
        # Synthetic DoG-like response: mix of positive and negative small-amplitude blobs
        x = torch.zeros(B, C, D, H, W, device=device, dtype=dtype)
        for d0, h0, w0, sign, amp in [(2, 8, 10, 1, 0.008), (2, 22, 16, -1, 0.005), (3, 14, 24, 1, 0.012)]:
            dd = torch.arange(D, device=device, dtype=dtype) - d0
            dh = torch.arange(H, device=device, dtype=dtype) - h0
            dw = torch.arange(W, device=device, dtype=dtype) - w0
            x[0, 0] += (
                sign
                * amp
                * (
                    torch.exp(-0.5 * dd**2).view(D, 1, 1)
                    * torch.exp(-0.5 * (dh / 2.5) ** 2).view(1, H, 1)
                    * torch.exp(-0.5 * (dw / 2.5) ** 2).view(1, 1, W)
                )
            )

        max_mask, _ = nms3d_minmax(x)
        coord_conv, _ = conv_quad_interp3d(x, n_iters=5, precomputed_nms_mask=max_mask, dilation_radius=3)
        coord_iter, _ = iterative_quad_interp3d(x, n_iters=5)

        d_idx, h_idx, w_idx = torch.where(max_mask.view(D, H, W))
        assert len(d_idx) > 0, "No NMS maxima found — check the synthetic input"
        diff = (coord_conv[0, 0, :, d_idx, h_idx, w_idx] - coord_iter[0, 0, :, d_idx, h_idx, w_idx]).abs().max()
        self.assert_close(diff, torch.zeros_like(diff), atol=1e-5, rtol=0)


class TestPackedQuadraticFit(BaseTester):
    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="Packed quadratic fit is dispatched only for float32/float64"
    )
    @pytest.mark.parametrize("count", [0, 17])
    def test_cramer_reference(self, device, dtype, count):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        # Transposed input exercises the strided columns used by the patch gather.
        system = torch.randn(count, 9, device=device, dtype=dtype).T.detach().requires_grad_()
        if count:
            with torch.no_grad():
                system[:3] += 4
                system[:, :4] = 0
                system[0:2, :4] = 1
                system[2, :4] = system.new_tensor([0, 0.5e-7, 1e-7, 2e-7])
                system[6:, :4] = 0.1
        cpu = system.detach().cpu().requires_grad_()
        expected = subpix._solve_cramer_sym3x3(*cpu)
        actual = subpix._solve_cramer_sym3x3_cuda(*system)
        for got, want in zip(actual, expected):
            self.assert_close(got.cpu(), want, atol=0, rtol=0)
        weights = torch.linspace(0.1, 0.9, count, device=device, dtype=dtype)
        # Threshold cases pin forward/mask semantics. Near-singular derivatives
        # cancel large terms, so compare gradient accumulation on conditioned rows.
        weights[:4] = 0
        grad = torch.autograd.grad(sum((v * weights).sum() for v in actual[:3]), system)[0]
        grad_ref = torch.autograd.grad(sum((v * weights.cpu()).sum() for v in expected[:3]), cpu)[0]
        self.assert_close(grad.cpu(), grad_ref)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="Packed quadratic fit is dispatched only for float32/float64"
    )
    def test_cramer_keeps_input_shape(self, device, dtype):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        # The packed CUDA solve indexes a single batch dimension. A wider caller
        # must keep its shape and its values rather than be flattened on CUDA only.
        torch.manual_seed(0)
        system = torch.randn(9, 2, 5, device=device, dtype=dtype)
        system[:3] += 4.0
        actual = subpix._solve_cramer_sym3x3(*system)
        expected = subpix._solve_cramer_sym3x3(*system.reshape(9, -1))
        for got, want in zip(actual, expected):
            assert got.shape == (2, 5)
            self.assert_close(got.reshape(-1), want, atol=0, rtol=0)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="Packed quadratic fit is dispatched only for float32/float64"
    )
    @pytest.mark.parametrize("solver", ["_solve_cramer_sym3x3", "_solve_cramer_sym3x3_cuda"])
    @pytest.mark.parametrize("amplitude", [1e-3, 1.0, 1e3])
    def test_cramer_relative_floor_5065(self, device, dtype, solver, amplitude):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        # Rows are (dxx, dyy, dss, dxy, dxs, dys). A fit is singular when |det| <= 1e-7 * m**3, with m the largest
        # Hessian magnitude, so each row keeps its status at every amplitude. The first row sits a decade above that
        # floor and the second a decade below. Each later singular row has its unique largest entry in a different
        # slot and would be solved if that slot were left out of m; the last row is all zero.
        e, t = -1e-4, -1e-8
        hessians = [
            (-1.0, -1.0, -1e-6, 0.0, 0.0, 0.0),
            (-1.0, -1.0, -1e-8, 0.0, 0.0, 0.0),
            (-1.0, e, e, 0.0, 0.0, 0.0),
            (e, -1.0, e, 0.0, 0.0, 0.0),
            (e, e, -1.0, 0.0, 0.0, 0.0),
            (e, e, t, 1.0, 0.0, 0.0),
            (e, t, e, 0.0, 1.0, 0.0),
            (t, e, e, 0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ]
        # The right-hand side is larger than the Hessian and must not enter m.
        system = torch.tensor([h + (10.0, 10.0, 10.0) for h in hessians], device=device, dtype=dtype).T * amplitude
        solved = getattr(subpix, solver)(*system)[3]
        assert solved.tolist() == [True] + [False] * 8

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="Packed quadratic fit is dispatched only for float32/float64"
    )
    @pytest.mark.applies_to(
        when=lambda p: not ((p["solver"] == "_solve_cramer_sym3x3_cuda") and (p["device_name"] not in ("cpu", "cuda"))),
        reason="the packed solve runs on CUDA only; CPU checks it bit for bit against the scalar one",
    )
    @pytest.mark.parametrize("solver", ["_solve_cramer_sym3x3", "_solve_cramer_sym3x3_cuda"])
    def test_cramer_backward_of_a_tiny_system_is_finite(self, device, dtype, solver):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        # On a flat float32 image the Hessian entries of a BlobHessian response are rounding noise of about 1e-15.
        # Their determinants reach float32's smallest subnormal, 1.4e-45, and the relative floor 1e-7 * m**3
        # underflows to 0: the shifts were inaccurate, and the backward of num / det, (num / det) / det, was inf. The
        # first rows sit just above the floor; the rest are well conditioned. The solve scales the system by a power
        # of two first, so the same system scaled by 2**-50 gives the same shifts and mask bit for bit and gradients
        # 2**50 times larger.
        generator = torch.Generator().manual_seed(0)
        system = torch.randn(9, 64, generator=generator)
        system[:3] -= 4.0
        system[:, :4] = 0.0
        system[0:2, :4] = -1.0
        system[2, :4] = torch.tensor([-2e-7, -4e-7, -1e-6, -1e-5])
        system[6:, :4] = 1.0
        system = system.to(device, dtype).requires_grad_()
        tiny = (system.detach() * 2.0**-50).requires_grad_()
        expected = getattr(subpix, solver)(*system)
        actual = getattr(subpix, solver)(*tiny)
        assert bool(expected[3].all())
        for got, want in zip(actual, expected):
            self.assert_close(got, want, atol=0, rtol=0)
        weights = torch.linspace(0.1, 0.9, 64, device=device, dtype=dtype)
        # On CUDA the packed solve's repeated-index `index_select` backward accumulates with atomics in no fixed
        # order, so two backward passes differ in the last bits; deterministic algorithms give both one order.
        with deterministic_algorithms_on_cuda(device):
            grad = torch.autograd.grad(sum((v * weights).sum() for v in actual[:3]), tiny)[0]
            grad_ref = torch.autograd.grad(sum((v * weights).sum() for v in expected[:3]), system)[0]
        assert bool(torch.isfinite(grad).all())
        self.assert_close(grad, grad_ref * 2.0**50, atol=0, rtol=0)

    @pytest.mark.applies_to(dtypes=("float32",), reason="float32 only: there a scaled-down determinant underflows")
    @pytest.mark.applies_to(
        when=lambda p: not ((p["solver"] == "_solve_cramer_sym3x3_cuda") and (p["device_name"] not in ("cpu", "cuda"))),
        reason="the packed solve runs on CUDA only; CPU checks it bit for bit against the scalar one",
    )
    @pytest.mark.parametrize("solver", ["_solve_cramer_sym3x3", "_solve_cramer_sym3x3_cuda"])
    @pytest.mark.parametrize("power", [64, 100, 120])
    def test_cramer_large_right_hand_side_is_not_rescaled(self, device, dtype, solver, power):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        # A well-conditioned Hessian of order 1 needs no scaling. A large right-hand side must not scale it down:
        # 2**-57 would take det = 1e-6 to 2**-171 * 1e-6, which underflows to 0 and rejects a solvable system.
        system = torch.tensor([1.0, 1.0, 1e-6, 0.0, 0.0, 0.0, 2.0**power, 0.0, 0.0], device=device, dtype=dtype)
        sx, sy, ss, solved = getattr(subpix, solver)(*system[:, None])
        assert bool(solved.all())
        self.assert_close(sx, system[6:7], atol=0, rtol=0)
        assert torch.stack([sy, ss]).eq(0).all()

    @pytest.mark.applies_to(
        when=lambda p: not ((p["solver"] == "_solve_cramer_sym3x3_cuda") and (p["solve_dtype"] != torch.float32)),
        reason="the packed solve is dispatched only for float32/float64",
    )
    @pytest.mark.applies_to(
        when=lambda p: not ((p["solver"] == "_solve_cramer_sym3x3_cuda") and (p["device_name"] not in ("cpu", "cuda"))),
        reason="the packed solve runs on CUDA only; CPU checks it bit for bit against the scalar one",
    )
    @pytest.mark.applies_to(
        when=lambda p: not ((p["solve_dtype"] == torch.float16) and (p["device_name"] == "mps")),
        reason="checked on CPU and CUDA",
    )
    @pytest.mark.parametrize("solver", ["_solve_cramer_sym3x3", "_solve_cramer_sym3x3_cuda"])
    @pytest.mark.parametrize(
        ("system", "solve_dtype"),
        [
            # A tiny Hessian next to a large finite right-hand side: scaling H to about 1 would take r0 = 2**70 to
            # 2**130, inf in float32, so the factor is capped by the right-hand side.
            ((0.0, 2.0**-60, 2.0**-60, 0.0, 0.0, 0.0, 2.0**70, 0.0, 0.0), torch.float32),
            # Singular in float16: on the scaled system the numerator is -2**19, beyond float16's range, where the
            # unscaled one rounded to 0, so an unsolved shift is returned as 0.
            ((0.0, 2.0**-19, 2.0**-19, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0), torch.float16),
            # A subnormal Hessian: its exponent, -133, is clamped to -126, or the factor 2**133 would be inf in float32
            # and the backward of the scaling NaN.
            ((1e-40, 1e-40, 0.0, 0.0, 0.0, 0.0, 1e-40, 0.0, 0.0), torch.float32),
        ],
        ids=["large-rhs-float32", "singular-float16", "subnormal-hessian-float32"],
    )
    def test_cramer_unsolved_system_is_zero_with_a_finite_backward(self, device, system, solve_dtype, solver):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        entries = [torch.tensor([v], device=device, dtype=solve_dtype, requires_grad=True) for v in system]
        sx, sy, ss, solved = getattr(subpix, solver)(*entries)
        assert not bool(solved.any())
        assert torch.stack([sx, sy, ss]).eq(0).all()
        # The callers form gradient * shift for every row before they keep the solved ones (``gds_u`` in
        # conv_quad_interp3d): a non-finite unsolved shift would turn the zero gradient of the dropped row into NaN.
        gradient = torch.ones(1, device=device, dtype=solve_dtype, requires_grad=True)
        kept = torch.where(solved, gradient * sx, torch.zeros_like(sx))
        grads = torch.autograd.grad(kept.sum() + sy.sum() + ss.sum(), [*entries, gradient])
        assert all(bool(torch.isfinite(g).all()) for g in grads)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="Packed quadratic fit is dispatched only for float32/float64"
    )
    @pytest.mark.parametrize("count", [0, 19])
    def test_patch_derivatives(self, device, dtype, count):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        patch = torch.randn(27, count, device=device, dtype=dtype).T.detach().requires_grad_()
        actual = subpix._quadratic_derivatives3d(patch)
        expected = (
            0.5 * (patch[:, 14] - patch[:, 12]),
            0.5 * (patch[:, 16] - patch[:, 10]),
            0.5 * (patch[:, 22] - patch[:, 4]),
            patch[:, 14] - 2.0 * patch[:, 13] + patch[:, 12],
            patch[:, 16] - 2.0 * patch[:, 13] + patch[:, 10],
            patch[:, 22] - 2.0 * patch[:, 13] + patch[:, 4],
            0.25 * (patch[:, 17] - patch[:, 15] - patch[:, 11] + patch[:, 9]),
            0.25 * (patch[:, 23] - patch[:, 21] - patch[:, 5] + patch[:, 3]),
            0.25 * (patch[:, 25] - patch[:, 19] - patch[:, 7] + patch[:, 1]),
        )
        for got, want in zip(actual, expected):
            self.assert_close(got, want, atol=0, rtol=0)
        loss = sum(v.square().sum() for v in actual)
        loss_ref = sum(v.square().sum() for v in expected)
        grad = torch.autograd.grad(loss, patch, retain_graph=True)[0]
        grad_ref = torch.autograd.grad(loss_ref, patch)[0]
        self.assert_close(grad, grad_ref)

    @pytest.mark.applies_to(
        devices=("cuda",),
        dtypes=("float32", "float64"),
        reason="Compare the packed CUDA path against the scalar CPU path",
    )
    @pytest.mark.parametrize("op_name", ["conv_quad_interp3d", "iterative_quad_interp3d"])
    @pytest.mark.parametrize("n_iters", [1, 5])
    @pytest.mark.parametrize("allow_scale_steps", [False, True])
    def test_public_cuda_reference(self, device, dtype, op_name, n_iters, allow_scale_steps):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        op = getattr(subpix, op_name)
        sample = torch.rand(2, 2, 5, 9, 8, dtype=dtype).requires_grad_()
        cuda_sample = sample.detach().to(device).requires_grad_()
        kwargs = {"n_iters": n_iters, "allow_scale_steps": allow_scale_steps}
        expected = op(sample, **kwargs)
        actual = op(cuda_sample, **kwargs)
        for got, want in zip(actual, expected):
            self.assert_close(got.cpu(), want, atol=0, rtol=0)
        grad = torch.autograd.grad(sum(t.square().mean() for t in actual), cuda_sample)[0]
        grad_ref = torch.autograd.grad(sum(t.square().mean() for t in expected), sample)[0]
        self.assert_close(grad.cpu(), grad_ref)

    @pytest.mark.parametrize("dilation_radius", [1, 2])
    def test_conv_quad_interp3d_sync_count(self, device, dtype, dilation_radius):
        # Filtering the flat dilated voxel index once instead of masking bc/d/h/w separately keeps
        # aten::nonzero to 2 calls (NMS where + flat keep mask) with zero scalar reads.
        sample = torch.rand(1, 1, 5, 16, 16, device=device, dtype=dtype)
        # Warm up device-cached index tensors before profiling.
        kornia.geometry.subpix.conv_quad_interp3d(sample, dilation_radius=dilation_radius)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            kornia.geometry.subpix.conv_quad_interp3d(sample, dilation_radius=dilation_radius)
        events = {event.key: event.count for event in profile.key_averages()}
        assert events.get("aten::nonzero", 0) == 2
        # MPS aten::nonzero reads its output size once (cf. test_border_mask_has_no_host_scalar_reads); kornia adds 0.
        expected_reads = events.get("aten::nonzero", 0) if device.type == "mps" else 0
        assert events.get("aten::_local_scalar_dense", 0) == expected_reads

    def test_iterative_quad_interp3d_sync_count(self, device, dtype):
        sample = torch.rand(1, 1, 5, 16, 16, device=device, dtype=dtype)
        kornia.geometry.subpix.iterative_quad_interp3d(sample)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            kornia.geometry.subpix.iterative_quad_interp3d(sample)
        events = {event.key: event.count for event in profile.key_averages()}
        assert events.get("aten::nonzero", 0) == 1
        # MPS aten::nonzero reads its output size once (cf. test_border_mask_has_no_host_scalar_reads); kornia adds 0.
        expected_reads = events.get("aten::nonzero", 0) if device.type == "mps" else 0
        assert events.get("aten::_local_scalar_dense", 0) == expected_reads

    @pytest.mark.parametrize("op_name", ["conv_quad_interp3d", "iterative_quad_interp3d"])
    def test_cached_indices_created_under_inference_mode_support_autograd(self, device, dtype, op_name):
        from kornia.geometry.subpix import spatial_soft_argmax as subpix

        op = getattr(subpix, op_name)
        subpix._cached_long_tensor.cache_clear()
        probe = torch.rand(1, 1, 5, 9, 9, device=device, dtype=dtype)
        with torch.inference_mode():
            op(probe)
        sample = probe.clone().requires_grad_()
        coords, values = op(sample)
        loss = coords.square().mean() + values.square().mean()
        (grad,) = torch.autograd.grad(loss, sample)
        assert grad.shape == sample.shape
        assert bool(torch.isfinite(grad).all())


def _bump3d(device, dtype):
    # One smooth off-grid peak, built without the RNG: a strict NMS maximum at (1, 3, 3) whose
    # refined value differs from its grid value, so a bonus at that maximum shows in the output.
    d = torch.arange(3, device=device, dtype=dtype).view(3, 1, 1)
    h = torch.arange(7, device=device, dtype=dtype).view(1, 7, 1)
    w = torch.arange(7, device=device, dtype=dtype).view(1, 1, 7)
    return torch.exp(-((d - 1.1) ** 2 + (h - 3.2) ** 2 + (w - 2.8) ** 2) / 2)[None, None]


class TestStrictMaximaBonusDeprecated(BaseTester):
    # `strict_maxima_bonus` is deprecated since kornia 0.9.0. It is still accepted wherever 0.8.3 accepted it,
    # by keyword or in its positional slot, but it warns and is ignored: a call that passes it returns what the
    # call without it returns, and test_default_adds_no_bonus pins that the latter carries no bonus. The argument
    # handling does not depend on the dtype, so these run in float32 only.
    _SOFT = kornia.geometry.subpix.conv_soft_argmax3d
    _CONV = kornia.geometry.subpix.conv_quad_interp3d
    _ITER = kornia.geometry.subpix.iterative_quad_interp3d

    @pytest.mark.parametrize(
        "fn, args, kwargs",
        [
            (_SOFT, (), {"strict_maxima_bonus": 10.0}),
            (_SOFT, ((3, 3, 3), (1, 1, 1), (1, 1, 1), 1.0, False, 1e-8, True, 10.0), {}),
            (_CONV, (), {"strict_maxima_bonus": 10.0}),
            (_CONV, (5, 10.0, 0.6), {}),
            (_ITER, (), {"strict_maxima_bonus": 10.0}),
            (_ITER, (5, 10.0, 0.6), {}),
        ],
        ids=["soft-keyword", "soft-positional", "conv-keyword", "conv-positional", "iter-keyword", "iter-positional"],
    )
    def test_function_warns_and_ignores(self, device, fn, args, kwargs):
        x = _bump3d(device, torch.float32)
        with pytest.warns(DeprecationWarning, match="strict_maxima_bonus") as record:
            actual = fn(x, *args, **kwargs)
        assert len(record) == 1
        assert record[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            expected = fn(x)
        for got, want in zip(actual, expected):
            self.assert_close(got, want, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "cls, kwargs",
        [
            (kornia.geometry.subpix.ConvSoftArgmax3d, {}),
            (kornia.geometry.subpix.ConvQuadInterp3d, {}),
            (kornia.geometry.subpix.IterativeQuadInterp3d, {}),
            (kornia.geometry.subpix.AdaptiveQuadInterp3d, {"mode": "conv"}),
            (kornia.geometry.subpix.AdaptiveQuadInterp3d, {"mode": "patch"}),
        ],
        ids=["ConvSoftArgmax3d", "ConvQuadInterp3d", "IterativeQuadInterp3d", "Adaptive-conv", "Adaptive-patch"],
    )
    def test_module_warns_once_and_ignores(self, device, cls, kwargs):
        x = _bump3d(device, torch.float32)
        with pytest.warns(DeprecationWarning, match="strict_maxima_bonus") as record:
            module = cls(strict_maxima_bonus=10.0, **kwargs)
        assert len(record) == 1
        assert record[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            actual = module(x)
            expected = cls(**kwargs)(x)
        assert "strict_maxima_bonus" not in repr(module)
        for got, want in zip(actual, expected):
            self.assert_close(got, want, atol=0, rtol=0)

    def test_default_adds_no_bonus(self, device):
        # The refined value at the maximum is the quadratic fit's peak, which lies just above the grid value.
        x = _bump3d(device, torch.float32)
        for fn in (kornia.geometry.subpix.conv_quad_interp3d, kornia.geometry.subpix.iterative_quad_interp3d):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                _, vals = fn(x)
            peak = vals[0, 0, 1, 3, 3]
            assert x[0, 0, 1, 3, 3] < peak < 1.0

    def test_scale_space_detector_083_idiom(self, device):
        # The 0.8.3 documented detector setup keeps working and gives the same detections.
        img = torch.arange(64 * 64, device=device, dtype=torch.float32).view(1, 1, 64, 64)
        img = torch.sin(img * 0.37) * torch.cos(img * 0.011)
        with pytest.warns(DeprecationWarning, match="strict_maxima_bonus"):
            subpix = kornia.geometry.subpix.AdaptiveQuadInterp3d(strict_maxima_bonus=0.0, allow_scale_steps=True)
        old = kornia.feature.ScaleSpaceDetector(16, subpix_module=subpix).to(device)
        new = kornia.feature.ScaleSpaceDetector(16).to(device)
        for got, want in zip(old(img), new(img)):
            self.assert_close(got, want, atol=0, rtol=0)


def _window_softmax_reference(data, kernel_size, stride, padding, temperature):
    """Softmax of every window of a ``(1, 1, *spatial)`` map over its in-image pixels, in float64 on the CPU.

    Returns the coordinates, channels ``(x, y)`` in 2D and ``(d, x, y)`` in 3D, and the values.
    """
    data = data.cpu().double()[0, 0]
    spatial = data.shape
    out = [(n + 2 * p - k) // s + 1 for n, k, s, p in zip(spatial, kernel_size, stride, padding)]
    coords = torch.zeros(len(spatial), *out, dtype=torch.float64)
    values = torch.zeros(*out, dtype=torch.float64)
    for index in itertools.product(*(range(n) for n in out)):
        ranges = [
            [q for q in range(i * s - p, i * s - p + k) if 0 <= q < n]
            for i, n, k, s, p in zip(index, spatial, kernel_size, stride, padding)
        ]
        pixels = torch.tensor(list(itertools.product(*ranges)), dtype=torch.float64)
        window = data[tuple(pixels.long().T)]
        weights = torch.softmax(window / temperature, 0)
        position = weights @ pixels  # (row, column) or (depth, row, column)
        coords[(slice(None), *index)] = position[[1, 0]] if len(spatial) == 2 else position[[0, 2, 1]]
        values[index] = weights @ window
    return coords, values


class TestConventionsConvSoftArgmax(BaseTester):
    def test_convention_conv_soft_argmax2d_is_xy(self, device, dtype):
        # Every window returns (x, y) = (column, row) of the input grid: pixel coordinates, or normalized
        # corner-aligned ones (the default). One hot pixel at (row 1, col 6) of a 5 x 8 map: the window on it and the
        # four windows beside it, which see it one step off their centre along one axis, all return (6, 1), so neither
        # the window centres nor the in-window offsets may swap the axes. The transposed map is the relabel control.
        heatmap = torch.zeros(1, 1, 5, 8, device=device, dtype=dtype)
        heatmap[0, 0, 1, 6] = 30.0
        coords = kornia.geometry.subpix.conv_soft_argmax2d(heatmap, (3, 3), normalized_coordinates=False)
        assert coords.shape == (1, 1, 2, 5, 8)
        expected = torch.tensor([6.0, 1.0], device=device, dtype=dtype)
        for row, col in ((1, 6), (1, 5), (1, 7), (0, 6), (2, 6)):
            self.assert_close(coords[0, 0, :, row, col], expected)

        transposed = heatmap.transpose(-2, -1).contiguous()
        coords = kornia.geometry.subpix.conv_soft_argmax2d(transposed, (3, 3), normalized_coordinates=False)
        self.assert_close(coords[0, 0, :, 6, 1], torch.tensor([1.0, 6.0], device=device, dtype=dtype))

        # corner-aligned: (2 * 6 / 7 - 1, 2 * 1 / 4 - 1); a half-pixel normalization gives (0.625, -0.4)
        coords = kornia.geometry.subpix.conv_soft_argmax2d(heatmap, (3, 3))
        self.assert_close(coords[0, 0, :, 1, 6], torch.tensor([5 / 7, -0.5], device=device, dtype=dtype))

    def test_convention_conv_soft_argmax3d_is_dxy(self, device, dtype):
        # The 3-D windows return (d, x, y) = (depth, column, row). D != H != W, one hot voxel at (d 2, row 1, col 6):
        # the window on it and the six beside it return (2, 6, 1). Swapping D and W is the relabel control.
        volume = torch.zeros(1, 1, 4, 5, 8, device=device, dtype=dtype)
        volume[0, 0, 2, 1, 6] = 30.0
        coords, _ = kornia.geometry.subpix.conv_soft_argmax3d(volume, (3, 3, 3))
        assert coords.shape == (1, 1, 3, 4, 5, 8)
        expected = torch.tensor([2.0, 6.0, 1.0], device=device, dtype=dtype)
        for d, row, col in ((2, 1, 6), (1, 1, 6), (3, 1, 6), (2, 0, 6), (2, 2, 6), (2, 1, 5), (2, 1, 7)):
            self.assert_close(coords[0, 0, :, d, row, col], expected)

        permuted = volume.permute(0, 1, 4, 3, 2).contiguous()  # (D, H, W) = (8, 5, 4), hot at (6, 1, 2)
        coords, _ = kornia.geometry.subpix.conv_soft_argmax3d(permuted, (3, 3, 3))
        self.assert_close(coords[0, 0, :, 6, 1, 2], torch.tensor([6.0, 2.0, 1.0], device=device, dtype=dtype))

        coords, _ = kornia.geometry.subpix.conv_soft_argmax3d(volume, (3, 3, 3), normalized_coordinates=True)
        expected = torch.tensor([1 / 3, 5 / 7, -0.5], device=device, dtype=dtype)
        self.assert_close(coords[0, 0, :, 2, 1, 6], expected)

    def test_convention_conv_soft_argmax_far_window_is_its_own_softmax_5020(self, device, dtype):
        # #5020: each window is shifted by its own maximum, so a local peak far below the map maximum keeps the
        # softmax of its own 3 x 3 window and its value, in float16 too, and `eps` plays no part. The map-wide shift
        # used to send this window to (10, 0) from a gap of 40 and to NaN in float16 from a gap of 20.
        heatmap = torch.zeros(1, 1, 7, 15, device=device, dtype=dtype)
        heatmap[0, 0, 3, 10] = 1.0
        heatmap[0, 0, 3, 11] = 0.8  # pulls the window's soft-argmax right of its centre
        window = heatmap[0, 0, 2:5, 9:12].cpu().double().flatten()  # float64 reference on CPU, MPS has no float64
        weights = torch.softmax(window, 0)
        expected_x = (weights * torch.arange(9, 12, dtype=torch.float64).repeat(3)).sum().to(device=device, dtype=dtype)
        expected_value = (weights * window).sum().to(device=device, dtype=dtype)
        for far_maximum in (0.0, 20.0, 40.0, 1000.0):
            heatmap[0, 0, 3, 2] = far_maximum  # eight columns from the window under test
            for eps in (1e-8, 0.0):
                coords, values = kornia.geometry.subpix.conv_soft_argmax2d(
                    heatmap, (3, 3), normalized_coordinates=False, output_value=True, eps=eps
                )
                self.assert_close(coords[0, 0, 0, 3, 10], expected_x)
                self.assert_close(values[0, 0, 3, 10], expected_value)

    def test_convention_conv_soft_argmax2d_even_window_border_centre_5066(self, device, dtype):
        # #5066: an even border window whose centre straddles the padding reports its hot pixel, as an odd one does.
        heatmap = torch.zeros(1, 1, 5, 9, device=device, dtype=dtype)
        heatmap[0, 0, 2, 8] = 50.0
        expected = torch.tensor([8.0, 2.0], device=device, dtype=dtype)
        odd = kornia.geometry.subpix.conv_soft_argmax2d(heatmap, (3, 3), (1, 1), (1, 1), normalized_coordinates=False)
        self.assert_close(odd[0, 0, :, 2, -1], expected)
        even = kornia.geometry.subpix.conv_soft_argmax2d(heatmap, (4, 4), (1, 1), (2, 2), normalized_coordinates=False)
        assert even.shape[-1] == 10
        self.assert_close(even[0, 0, :, 2, -1], expected)

    @pytest.mark.parametrize(
        "op, shape, kernel_size, stride, padding",
        [
            ("conv_soft_argmax2d", (6, 9), (3, 4), (2, 3), (1, 2)),
            ("conv_soft_argmax3d", (5, 6, 7), (3, 2, 3), (2, 1, 2), (1, 1, 1)),
        ],
    )
    def test_convention_conv_soft_argmax_is_the_softmax_of_each_window(
        self, device, dtype, op, shape, kernel_size, stride, padding
    ):
        # Every window, with unequal strides, kernel sides and paddings, is the softmax of its in-image pixels:
        # a padded position carries no weight, not the weight of a 0 logit. A deterministic map in [0, 2] keeps the
        # border windows' padded positions within a few units of temperature of their pixels.
        numel = 1
        for n in shape:
            numel *= n
        data = ((torch.arange(numel, device=device) * 7 % 11) / 5).reshape(1, 1, *shape).to(dtype)
        coords, values = getattr(kornia.geometry.subpix, op)(
            data, kernel_size, stride, padding, 0.5, normalized_coordinates=False, output_value=True
        )
        expected_coords, expected_values = _window_softmax_reference(data, kernel_size, stride, padding, 0.5)
        self.assert_close(coords[0, 0], expected_coords.to(device=device, dtype=dtype))
        self.assert_close(values[0, 0], expected_values.to(device=device, dtype=dtype))


class TestConventionsQuadInterp3d(BaseTester):
    _FUNCTIONS = (kornia.geometry.subpix.conv_quad_interp3d, kornia.geometry.subpix.iterative_quad_interp3d)

    @staticmethod
    def _separable(device, dtype, profile_w, depth_peak=1.0):
        # f(d, h, w) = profile_w[w] - (h - 2) ** 2 - (d - depth_peak) ** 2 on a 4 x 6 x 9 volume: no mixed terms, so
        # the quadratic fit at a voxel solves each axis on its own from the samples either side of it.
        d = torch.arange(4, dtype=torch.float64).view(4, 1, 1)
        h = torch.arange(6, dtype=torch.float64).view(1, 6, 1)
        w = torch.tensor(profile_w, dtype=torch.float64).view(1, 1, 9)
        return (w - (h - 2) ** 2 - (d - depth_peak) ** 2)[None, None].to(device, dtype)

    @pytest.mark.parametrize("fn", _FUNCTIONS, ids=["conv", "iterative"])
    def test_convention_quad_interp3d_coords_are_dxy_voxel_indices(self, device, dtype, fn):
        # The refined coordinates are (d, x, y) = (depth, column, row) absolute voxel indices of the input, not
        # offsets. A 1.0 peak at (d 1, row 2, col 5) with one 0.5 neighbour on one axis at a time moves 1/6 toward
        # it along that axis only; other voxels keep their grid index. The transposed volume is the relabel control.
        cases = (
            ((1, 2, 6), [1.0, 5 + 1 / 6, 2.0]),  # right neighbour: x grows
            ((1, 2, 4), [1.0, 5 - 1 / 6, 2.0]),  # left neighbour: x shrinks
            ((1, 3, 5), [1.0, 5.0, 2 + 1 / 6]),  # neighbour one row down: y grows
            ((2, 2, 5), [1 + 1 / 6, 5.0, 2.0]),  # neighbour one level deeper: d grows
        )
        for neighbour, expected in cases:
            volume = torch.zeros(1, 1, 4, 6, 9, device=device, dtype=dtype)
            volume[0, 0, 1, 2, 5] = 1.0
            volume[(0, 0, *neighbour)] = 0.5
            coords, _ = fn(volume)
            self.assert_close(coords[0, 0, :, 1, 2, 5], torch.tensor(expected, device=device, dtype=dtype))
            self.assert_close(coords[0, 0, :, 3, 4, 7], torch.tensor([3.0, 7.0, 4.0], device=device, dtype=dtype))

        volume = torch.zeros(1, 1, 4, 6, 9, device=device, dtype=dtype)
        volume[0, 0, 1, 2, 5] = 1.0
        volume[0, 0, 1, 2, 6] = 0.5
        coords, _ = fn(volume.transpose(-2, -1).contiguous())  # peak at (1, 5, 2), neighbour one row down
        self.assert_close(coords[0, 0, :, 1, 5, 2], torch.tensor([1.0, 2.0, 5 + 1 / 6], device=device, dtype=dtype))

    @pytest.mark.parametrize("fn", _FUNCTIONS, ids=["conv", "iterative"])
    def test_convention_quad_interp3d_move_and_reject_thresholds(self, device, dtype, fn):
        # A shift above max_subpixel_shift (0.6) on an axis moves the integer centre one voxel and the fit is solved
        # again there; a final shift above 1.5 on any axis rejects the point, which then keeps its grid coordinates.
        # The candidate is forced at (d 1, row 2, col 5) and only the x profile varies. The x samples are not one
        # parabola, so the fit at col 6 disagrees with the fit at col 5 and the reported x shows whether it moved.
        mask = torch.zeros(1, 1, 4, 6, 9, device=device, dtype=torch.bool)
        mask[0, 0, 1, 2, 5] = True
        low = -6.0
        # fit at col 5: shift 0.55, no move -> 5.55 (a move would land on the fit at col 6: 6 - 1/3)
        stays = [low, low, low, low, -2.1, 0.0, 0.1, -0.4, low]
        # fit at col 5: shift 0.65, move; fit at col 6: shift -0.2, stay -> 5.8 (without the move: 5.65)
        moves = [low, low, low, low, -2.3, 0.0, 0.3, -0.4, low]
        for profile, expected in ((stays, 5.55), (moves, 5.8)):
            coords, _ = fn(self._separable(device, dtype, profile), n_iters=2, precomputed_nms_mask=mask)
            self.assert_close(coords[0, 0, :, 1, 2, 5], torch.tensor([1.0, expected, 2.0], device=device, dtype=dtype))

        # With allow_scale_steps=False, the depth shift itself meets the 1.5 bound: 1.4 is kept, 1.6 is rejected.
        parabola = [-((w - 5.0) ** 2) for w in range(9)]
        for depth_peak, expected in ((2.4, [2.4, 5.0, 2.0]), (2.6, [1.0, 5.0, 2.0])):
            volume = self._separable(device, dtype, parabola, depth_peak)
            coords, _ = fn(volume, precomputed_nms_mask=mask, allow_scale_steps=False)
            self.assert_close(coords[0, 0, :, 1, 2, 5], torch.tensor(expected, device=device, dtype=dtype))

        # The same 1.5 bound on x: with max_subpixel_shift=2 an x shift of 1.4 or 1.6 does not move the centre, and
        # only 1.6 rejects the point.
        for peak, expected in ((6.4, 6.4), (6.6, 5.0)):
            volume = self._separable(device, dtype, [-((w - peak) ** 2) for w in range(9)])
            coords, _ = fn(volume, precomputed_nms_mask=mask, max_subpixel_shift=2.0)
            self.assert_close(coords[0, 0, 1, 1, 2, 5], torch.tensor(expected, device=device, dtype=dtype))

        # x peak at 7.4: two moves (col 5 -> 6 -> 7), then the shift 0.4 stays. The conv backend has solved only
        # the voxels within dilation_radius of the candidate, so radius 1 rejects the point and radius 2 keeps it.
        volume = self._separable(device, dtype, [-((w - 7.4) ** 2) for w in range(9)])
        if fn is kornia.geometry.subpix.conv_quad_interp3d:
            coords, _ = fn(volume, precomputed_nms_mask=mask, dilation_radius=1)
            self.assert_close(coords[0, 0, 1, 1, 2, 5], torch.tensor(5.0, device=device, dtype=dtype))
            coords, _ = fn(volume, precomputed_nms_mask=mask, dilation_radius=2)
        else:
            coords, _ = fn(volume, precomputed_nms_mask=mask)
        self.assert_close(coords[0, 0, 1, 1, 2, 5], torch.tensor(7.4, device=device, dtype=dtype))

    @pytest.mark.parametrize("fn", _FUNCTIONS, ids=["conv", "iterative"])
    def test_convention_quad_interp3d_relative_determinant_floor_5065(self, device, dtype, fn):
        # #5065: the Hessian determinant floor is relative, so this peak is refined at unit amplitude and at 1e-3.
        for amplitude in (1.0, 1e-3):
            volume = torch.zeros(1, 1, 4, 6, 9, device=device, dtype=dtype)
            volume[0, 0, 1, 2, 5] = amplitude
            volume[0, 0, 1, 2, 6] = 0.5 * amplitude
            coords, _ = fn(volume)
            self.assert_close(coords[0, 0, 1, 1, 2, 5], torch.tensor(5 + 1 / 6, device=device, dtype=dtype))

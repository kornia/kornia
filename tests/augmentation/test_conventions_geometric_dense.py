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

import math

import pytest
import torch

import kornia.augmentation as K
from kornia.constants import DataKey, Resample, SamplePadding
from kornia.geometry.boxes import Boxes
from kornia.geometry.transform import get_tps_transform, warp_points_tps

from testing.base import BaseTester, supports_bilinear_2d_grid_sample


class TestDenseGeometricConventions(BaseTester):
    @pytest.fixture(autouse=True)
    def require_sampler(self, device, dtype):
        if not supports_bilinear_2d_grid_sample(device, dtype):
            pytest.skip("2D bilinear grid sampling is unavailable for this device/dtype")

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_convention_elastic_zero_displacement(self, device, dtype, align_corners):
        image = torch.arange(35, device=device, dtype=dtype).reshape(1, 1, 5, 7) / 35
        aug = K.RandomElasticTransform(kernel_size=(3, 5), alpha=(0.0, 0.0), align_corners=align_corners, p=1)
        self.assert_close(aug(image), image)
        assert aug.flags["resample"] == Resample.BILINEAR
        assert aug.flags["padding_mode"] == "zeros"
        assert K.RandomElasticTransform().flags["align_corners"] is False

    @pytest.mark.parametrize("axis", [0, 1])
    def test_convention_elastic_normalized_xy_displacement_and_zero_padding(self, device, dtype, axis):
        image = torch.arange(45, device=device, dtype=dtype).reshape(1, 1, 5, 9)
        # With corner alignment, one input pixel is 2/(size - 1) normalized units.
        # These dimensions keep both the identity grid and displacement exact in half precision.
        alpha = (2 / 8, 0.0) if axis == 0 else (0.0, 2 / 4)
        aug = K.RandomElasticTransform(kernel_size=(1, 1), alpha=alpha, align_corners=True, p=1)
        params = aug.forward_parameters(image.shape)
        assert params["noise"].shape == (1, 2, 5, 9)
        params["noise"] = torch.ones(1, 2, 5, 9, device=device, dtype=dtype)
        expected = torch.zeros_like(image)
        if axis == 0:
            expected[..., :-1] = image[..., 1:]
        else:
            expected[..., :-1, :] = image[..., 1:, :]
        self.assert_close(aug(image, params=params), expected)

    @pytest.mark.parametrize("kernel_size", [(3, 1), (1, 3)])
    def test_convention_elastic_kernel_and_sigma_yx(self, device, dtype, kernel_size):
        image = torch.arange(5, device=device, dtype=dtype).repeat(5, 1).reshape(1, 1, 5, 5)
        # sigma_y gives weights (1/4, 1/2, 1/4); sigma_x gives (1/6, 2/3, 1/6).
        sigma = (math.sqrt(1 / (2 * math.log(2))), math.sqrt(1 / (2 * math.log(4))))
        aug = K.RandomElasticTransform(kernel_size=kernel_size, sigma=sigma, alpha=(0.5, 0), align_corners=True, p=1)
        params = aug.forward_parameters(image.shape)
        params["noise"] = torch.zeros(1, 2, 5, 5, device=device, dtype=dtype)
        params["noise"][0, 0, 2, 2] = 1
        expected = image.clone()
        if kernel_size == (3, 1):
            expected[0, 0, 1:4, 2] += image.new_tensor([0.25, 0.5, 0.25])
        else:
            expected[0, 0, 2, 1:4] += image.new_tensor([1 / 6, 2 / 3, 1 / 6])
        self.assert_close(aug(image, params=params), expected)

    def test_convention_fisheye_normalized_radial_sampling(self, device, dtype):
        image = torch.arange(25, device=device, dtype=dtype).reshape(1, 1, 5, 5)
        aug = K.RandomFisheye(torch.tensor([0.5, 0.5]), torch.tensor([0.0, 0.0]), torch.tensor([2.0, 2.0]), p=1)
        # q=(x,y)*(1+(x-.5)^2+y^2), mapped to pixel coordinates by 2*(q+1).
        # Bilinear interpolation with zero outside [0,4] gives this literal;
        # e.g. output (row=3,col=2) reads row=3.5,col=2, averaging 17 and 22.
        expected = image.new_tensor(
            [[0, 0, 0, 0, 0], [0, 0, 4.5, 7, 0], [0, 10, 12, 13, 7], [0, 11.25, 19.5, 19.5, 0], [0, 0, 0, 0, 0]]
        ).reshape_as(image)
        self.assert_close(aug(image), expected)

    @pytest.mark.device_agnostic
    def test_convention_tps_control_points_and_noise_sample_on_cpu(self):
        aug = K.RandomThinPlateSpline(scale=0.2, same_on_batch=True, p=1)
        params = aug.forward_parameters((2, 1, 5, 7))
        expected = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]], dtype=torch.float32)
        assert params["src"].device.type == "cpu"
        assert params["src"].dtype == torch.float32
        assert params["dst"].device.type == "cpu"
        assert params["dst"].dtype == torch.float32
        self.assert_close(params["src"], expected.expand(2, 5, 2))
        assert ((params["dst"] - params["src"]).abs() <= 0.201).all()
        self.assert_close(params["dst"][0], params["dst"][1], atol=0, rtol=0)
        zero = K.RandomThinPlateSpline(scale=0, p=1).forward_parameters((2, 1, 5, 7))
        assert zero["src"].device.type == "cpu"
        assert zero["src"].dtype == torch.float32
        self.assert_close(zero["src"], zero["dst"], atol=0, rtol=0)
        assert aug.flags["padding_mode"] == SamplePadding.ZEROS
        assert aug.flags["align_corners"] is False

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_convention_thin_plate_spline_identity_grid_3928(self, device, dtype, align_corners):
        # A constant image hides a transposed or mirrored grid; a ramp does not.
        image = torch.arange(9, device=device, dtype=dtype).reshape(1, 1, 3, 3) / 9
        aug = K.RandomThinPlateSpline(scale=0, align_corners=align_corners, p=1)
        self.assert_close(aug(image), image)

    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
    def test_tps_annotations_follow_translated_image(self, device, dtype, align_corners, probability):
        image = torch.zeros(2, 1, 17, 21, device=device, dtype=dtype)
        image[:, :, 8, 10] = 1
        keypoints = image.new_tensor([[[10, 8]], [[10, 8]]])
        boxes = image.new_tensor([[[7, 6, 6, 4]], [[7, 6, 6, 4]]])
        child = K.RandomThinPlateSpline(p=probability)
        seq = K.AugmentationSequential(
            K.ImageSequential(child),
            data_keys=["input", "keypoints", "bbox_xywh"],
            extra_args={DataKey.INPUT: {"align_corners": align_corners}},
        )
        params = seq.forward_parameters(image.shape)
        child_params = params[0].data[0].data
        # A normalized control-point translation of (6 / x_span, -4 / y_span)
        # makes the image feature and coordinates move by exactly (+3, -2) pixels.
        x_span, y_span = (20, 16) if align_corners else (21, 17)
        child_params["dst"] = child_params["src"] + torch.tensor([6 / x_span, -4 / y_span])
        gates = torch.tensor([float(probability > 0), float(probability == 1)])
        child_params["batch_prob"] = gates
        output, moved, enclosed = seq(image, keypoints, boxes, params=params)
        shift = gates.to(image).reshape(2, 1, 1) * image.new_tensor([3, -2])
        self.assert_close(moved, keypoints + shift, atol=2e-3, rtol=0)
        self.assert_close(enclosed[..., :2], boxes[..., :2] + shift, atol=2e-3, rtol=0)
        self.assert_close(enclosed[..., 2:], boxes[..., 2:], atol=2e-3, rtol=0)
        peak = output.flatten(1).argmax(-1)
        assert torch.equal(torch.stack((peak % 21, peak // 21), dim=-1), moved[:, 0].round().long())
        replay = seq(keypoints, boxes, data_keys=["keypoints", "bbox_xywh"], params=params)
        self.assert_close(replay[0], moved)
        self.assert_close(replay[1], enclosed)

    @pytest.mark.applies_to(dtypes=("float64",), reason="checks subpixel agreement without coordinate rounding")
    @pytest.mark.parametrize("align_corners", [False, True])
    def test_tps_equivalent_annotation_frames(self, device, dtype, align_corners):
        image = torch.zeros(2, 1, 128, 128, device=device, dtype=dtype)
        points = image.new_tensor([[[30, 40], [70, 80]], [[28, 41], [80, 90]]])
        edge_boxes = image.new_tensor([[[30, 40, 80, 90]], [[2, 20, 50, 70]]])
        seq = K.AugmentationSequential(
            K.RandomThinPlateSpline(p=1, align_corners=align_corners),
            data_keys=["input", "keypoints", "bbox_xyxy_index"],
        )
        for seed in range(4):
            torch.manual_seed(seed)
            params = seq.forward_parameters(image.shape)
            _, moved, index = seq(image, points, edge_boxes - 0.5, params=params)
            _, moved_edge, edge = seq(
                image,
                points + 0.5,
                edge_boxes,
                data_keys=["input", "keypoints_edge", "bbox_xyxy_edge"],
                params=params,
            )
            self.assert_close(moved_edge - 0.5, moved, atol=1e-9, rtol=0)
            self.assert_close(edge - 0.5, index, atol=1e-9, rtol=0)

        # Force a left-border crossing under a shared translation, then check the exact continuous bounds.
        params = seq.forward_parameters(image.shape)
        sampled = params[0].data
        span = 127 if align_corners else 128
        sampled["dst"] = sampled["src"] - sampled["src"].new_tensor([12 / span, 0])
        _, _, index = seq(image, points, edge_boxes - 0.5, params=params)
        _, _, edge = seq(
            image,
            points + 0.5,
            edge_boxes,
            data_keys=["input", "keypoints_edge", "bbox_xyxy_edge"],
            params=params,
        )
        self.assert_close(edge - 0.5, index, atol=1e-9, rtol=0)
        self.assert_close(edge[1, 0, 0], edge.new_tensor(0.0), atol=1e-9, rtol=0)
        self.assert_close(index[1, 0, 0], index.new_tensor(-0.5), atol=1e-9, rtol=0)

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("probability", [0.5, 1.0])
    def test_tps_annotations_use_image_batch_prob_override(self, device, dtype, nested, probability):
        image = torch.zeros(2, 1, 17, 21, device=device, dtype=dtype)
        image[:, :, 8, 10] = 1
        keypoints = image.new_tensor([[[10, 8]], [[10, 8]]])
        boxes = image.new_tensor([[[7, 6, 6, 4]], [[7, 6, 6, 4]]])
        tps = K.RandomThinPlateSpline(scale=0, p=probability)
        original = torch.tensor([1.0, 0.0])
        override = torch.tensor([0.0, 1.0])
        seq = K.AugmentationSequential(
            K.ImageSequential(tps) if nested else tps,
            data_keys=["input", "keypoints", "bbox_xywh"],
            extra_args={DataKey.INPUT: {"batch_prob": override}},
        )
        params = seq.forward_parameters(image.shape)
        sampled = params[0].data[0].data if nested else params[0].data
        sampled["batch_prob"] = original.clone()
        sampled["dst"] = sampled["src"] + sampled["src"].new_tensor([6 / 21, -4 / 17])

        output, moved, enclosed = seq(image, keypoints, boxes, params=params)
        # p=1 bypasses both gates. Otherwise only the second row follows the (+3, -2) translation.
        first_x, first_y = (13, 6) if probability == 1.0 else (10, 8)
        expected_points = image.new_tensor([[[first_x, first_y]], [[13, 6]]])
        expected_boxes = image.new_tensor([[[first_x - 3, first_y - 2, 6, 4]], [[10, 4, 6, 4]]])
        peaks = output.flatten(1).argmax(-1)
        assert peaks.tolist() == [first_y * 21 + first_x, 6 * 21 + 13]
        self.assert_close(moved, expected_points, atol=2e-3, rtol=0)
        self.assert_close(enclosed, expected_boxes, atol=2e-3, rtol=0)

        replay_points, replay_boxes = seq(keypoints, boxes, data_keys=["keypoints", "bbox_xywh"], params=params)
        self.assert_close(replay_points, expected_points, atol=2e-3, rtol=0)
        self.assert_close(replay_boxes, expected_boxes, atol=2e-3, rtol=0)
        assert torch.equal(sampled["batch_prob"], original)
        assert override.tolist() == [0, 1]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("override", ["src", "dst", "both"])
    def test_tps_annotations_use_image_control_point_overrides(self, device, dtype, nested, override):
        image = torch.zeros(1, 1, 17, 21, device=device, dtype=dtype)
        image[0, 0, 8, 10] = 1
        keypoints = image.new_tensor([[[10, 8]]])
        boxes = image.new_tensor([[[7, 6, 6, 4]]])
        child = K.RandomThinPlateSpline(scale=0, p=1)
        control = child.forward_parameters(image.shape)["src"]
        # Moving dst relative to src by (6/21, -4/17) moves the feature by (+3, -2) pixels.
        shift = control.new_tensor([6 / 21, -4 / 17])
        options = {}
        if override in ("src", "both"):
            options["src"] = control - shift / (2 if override == "both" else 1)
        if override in ("dst", "both"):
            options["dst"] = control + shift / (2 if override == "both" else 1)
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "keypoints", "bbox_xywh"],
            extra_args={DataKey.INPUT: options},
        )
        params = seq.forward_parameters(image.shape)
        output, moved, enclosed = seq(image, keypoints, boxes, params=params)
        assert output.flatten().argmax().item() == 6 * 21 + 13
        self.assert_close(moved, image.new_tensor([[[13, 6]]]), atol=2e-3, rtol=0)
        self.assert_close(enclosed, image.new_tensor([[[10, 4, 6, 4]]]), atol=2e-3, rtol=0)
        replay = seq(keypoints, boxes, data_keys=["keypoints", "bbox_xywh"], params=params)
        self.assert_close(replay[0], moved)
        self.assert_close(replay[1], enclosed)
        sampled = params[0].data[0].data if nested else params[0].data
        self.assert_close(sampled["src"], control, atol=0, rtol=0)
        self.assert_close(sampled["dst"], control, atol=0, rtol=0)

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("save_kwargs", [False, True])
    @pytest.mark.parametrize("control_key", ["src", "dst"])
    @pytest.mark.parametrize("align_corners", [False, True])
    def test_image_sequential_preserves_tps_runtime_options(
        self, device, dtype, nested, save_kwargs, control_key, align_corners
    ):
        image = torch.zeros(2, 1, 17, 21, device=device, dtype=dtype)
        image[:, 0, 8, 10] = 1
        child = K.RandomThinPlateSpline(scale=0, p=0.5)
        seq = K.ImageSequential(K.ImageSequential(child) if nested else child)
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"] = torch.zeros(2)
        control = leaf[control_key].clone()
        shift = control.new_tensor([6 / (21 - align_corners), -4 / (17 - align_corners)])
        replacement = control + shift if control_key == "dst" else control - shift
        gate = torch.tensor([0.0, 1.0])
        options = {
            control_key: replacement,
            "batch_prob": gate,
            "align_corners": align_corners,
            "save_kwargs": save_kwargs,
        }

        out = seq(image, params=params, extra_args=options)
        assert out.flatten(1).argmax(-1).tolist() == [8 * 21 + 10, 6 * 21 + 13]
        self.assert_close(seq(image, params=params, extra_args=options), out)
        self.assert_close(leaf[control_key], replacement if save_kwargs else control)
        assert leaf["batch_prob"].tolist() == ([0, 1] if save_kwargs else [0, 0])
        # Parameter overrides are persisted only by save_kwargs; flags remain call-local.
        self.assert_close(
            seq(image, params=params, extra_args={"align_corners": align_corners}),
            out if save_kwargs else image,
        )
        assert child.flags["align_corners"] is False

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("save_kwargs", [False, True])
    @pytest.mark.parametrize("gate_values", [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    def test_mask_matrix_uses_effective_gate(self, device, dtype, nested, as_list, save_kwargs, gate_values):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        child = K.RandomAffine((90.0, 90.0), p=0.5)
        gate = torch.tensor(gate_values)
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "mask"],
            extra_args={
                DataKey.INPUT: {"batch_prob": gate},
                DataKey.MASK: {"batch_prob": gate, "save_kwargs": save_kwargs},
            },
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"] = torch.tensor([0.0, 1.0])
        mask = list(image.clone()) if as_list else image.clone()

        out, moved = seq(image, mask, params=params)
        moved_tensor = torch.cat(moved) if as_list else moved
        assert out.flatten(1).argmax(-1).tolist() == [1 * 7 + 3 if enabled else 3 * 7 + 1 for enabled in gate_values]
        self.assert_close(moved_tensor, out)
        replay = seq(mask, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(replay) if as_list else replay, moved_tensor)
        restored = seq.inverse(moved, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(restored) if as_list else restored, image)
        assert leaf["batch_prob"].tolist() == (gate_values if save_kwargs else [0, 1])

    @pytest.mark.parametrize("container", ["direct", "image", "augmentation"])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("image_alignment", [False, True, None])
    @pytest.mark.parametrize("mask_alignment", [False, True, None])
    @pytest.mark.parametrize("save_angle", [False, True])
    def test_elastic_alignment_and_rigid_label_save_are_independent(
        self, device, dtype, container, as_list, image_alignment, mask_alignment, save_angle
    ):
        # #7201 forwards only the elastic mask's sampling flag. It must not interfere with the
        # rigid sibling's separate read-only image draw and explicit label-save transaction.
        image = torch.zeros(2, 1, 5, 6, device=device, dtype=dtype)
        image[..., 3] = 1
        elastic = K.RandomElasticTransform(
            kernel_size=(1, 1), alpha=(0.55, 0.0), resample="nearest", align_corners=True, p=1.0
        )
        rigid = K.RandomAffine((0.0, 0.0), resample="nearest", align_corners=True, p=1.0)
        image_angle = image.new_tensor([180.0, 0.0])
        mask_angle = image.new_tensor([0.0, 180.0])
        label_opts = {"resample": "nearest", "align_corners": mask_alignment, "save_kwargs": True}
        if save_angle:
            label_opts["angle"] = mask_angle
        modules = {
            "direct": lambda: [elastic, rigid],
            "image": lambda: [K.ImageSequential(elastic, rigid)],
            "augmentation": lambda: [K.AugmentationSequential(elastic, rigid)],
        }[container]()
        seq = K.AugmentationSequential(
            *modules,
            data_keys=["input", "mask"],
            extra_args={
                DataKey.INPUT: {"align_corners": image_alignment, "angle": image_angle},
                DataKey.MASK: label_opts,
            },
        )
        params = seq.forward_parameters(image.shape)
        leaves = params if container == "direct" else params[0].data
        elastic_params, rigid_params = (leaf.data for leaf in leaves)
        elastic_params["noise"].fill_(1.0)
        original_angle = rigid_params["angle"].clone()
        original_noise = elastic_params["noise"].clone()
        # Independent stripe oracle: a .55 displacement moves x=3 to x=2 with aligned
        # corners and x=1 otherwise. A 180-degree rotation flips the column about x=2.5.
        image_col = 2 if image_alignment else 1
        effective_mask_alignment = image_alignment if mask_alignment is None else mask_alignment
        mask_col = 2 if effective_mask_alignment else 1
        expected_image, expected_mask = torch.zeros_like(image), torch.zeros_like(image)
        expected_image[0, ..., 5 - image_col] = 1
        expected_image[1, ..., image_col] = 1
        if save_angle:
            expected_mask[0, ..., mask_col] = 1
            expected_mask[1, ..., 5 - mask_col] = 1
        else:
            expected_mask[0, ..., 5 - mask_col] = 1
            expected_mask[1, ..., mask_col] = 1
        payload = list(image.clone()) if as_list else image.clone()

        def comparable(value):
            return torch.cat(value) if isinstance(value, list) else value

        # Replay before any image call: the elastic flag is inherited from options, not child state.
        replay = seq(payload, params=params, data_keys=["mask"])
        self.assert_close(comparable(replay), expected_mask)
        self.assert_close(rigid_params["angle"], mask_angle if save_angle else original_angle)
        rigid_params["angle"] = original_angle
        out, moved = seq(image, payload, params=params)
        self.assert_close(out, expected_image)
        self.assert_close(comparable(moved), expected_mask)
        self.assert_close(rigid_params["angle"], mask_angle if save_angle else original_angle)
        self.assert_close(elastic_params["noise"], original_noise)
        assert elastic.flags["align_corners"] is True
        assert rigid.flags["align_corners"] is True

    @pytest.mark.parametrize("container", ["direct", "image", "augmentation"])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("image_first", [False, True])
    @pytest.mark.parametrize("saved_gate", [[0.0, 0.0], [1.0, 1.0]])
    @pytest.mark.parametrize("mask_gate", [None, [0.0, 1.0]])
    def test_mask_inherits_image_gate_unless_explicit(
        self, device, dtype, container, as_list, image_first, saved_gate, mask_gate
    ):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        child = K.RandomAffine((90.0, 90.0), p=0.5)
        module = {
            "direct": lambda: child,
            "image": lambda: K.ImageSequential(child),
            "augmentation": lambda: K.AugmentationSequential(child),
        }[container]()
        gate = torch.tensor([1.0, 0.0])
        options = {DataKey.INPUT: {"batch_prob": gate}, DataKey.MASK: {"resample": "nearest"}}
        if mask_gate is not None:
            options[DataKey.MASK]["batch_prob"] = torch.tensor(mask_gate)
        keys = ["input", "mask"] if image_first else ["mask", "input"]
        seq = K.AugmentationSequential(module, data_keys=["input", "mask"], extra_args=options)
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data if container == "direct" else params[0].data[0].data
        leaf["batch_prob"] = torch.tensor(saved_gate)
        mask = list(image.clone()) if as_list else image.clone()

        result = seq(*(image, mask) if image_first else (mask, image), params=params, data_keys=keys)
        out, moved = result if image_first else result[::-1]
        expected_image = [1 * 7 + 3, 3 * 7 + 1]
        expected_mask = expected_image if mask_gate is None else expected_image[::-1]
        assert out.flatten(1).argmax(-1).tolist() == expected_image
        moved_tensor = torch.cat(moved) if as_list else moved
        assert moved_tensor.flatten(1).argmax(-1).tolist() == expected_mask
        replay = seq(mask, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(replay) if as_list else replay, moved_tensor)
        restored = seq.inverse(moved, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(restored) if as_list else restored, image)
        # The effective override is call-local; replay must not silently replace the saved draw.
        assert leaf["batch_prob"].tolist() == saved_gate

    @pytest.mark.parametrize("container", ["direct", "image", "augmentation"])
    @pytest.mark.parametrize("label", ["mask", "mask_list", "bbox_xyxy_edge", "keypoints"])
    @pytest.mark.parametrize("explicit", ["none", "angle", "gate", "both", "same"])
    @pytest.mark.parametrize("label_save", [False, True])
    @pytest.mark.parametrize("image_save", [False, True])
    def test_label_save_only_persists_its_explicit_draw(
        self, device, dtype, container, label, explicit, label_save, image_save
    ):
        # Use a draw with nontrivial inherited gate and angle. A label can read both, but its
        # save flag may only publish the parameters it explicitly overrides, including on replay.
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        key = DataKey.MASK if label == "mask_list" else DataKey.get(label)
        payload = {
            "mask": image.clone(),
            "mask_list": list(image.clone()),
            "bbox_xyxy_edge": image.new_tensor([[[1.0, 3.0, 2.0, 4.0]], [[1.0, 3.0, 2.0, 4.0]]]),
            "keypoints": image.new_tensor([[[1.0, 3.0]], [[1.0, 3.0]]]),
        }[label]
        image_values = {"batch_prob": torch.tensor([1.0, 0.0], device=device), "angle": image.new_tensor([90.0, -90.0])}
        label_values = {}
        if explicit in ("angle", "both"):
            label_values["angle"] = image.new_tensor([-90.0, 90.0])
        if explicit in ("gate", "both"):
            label_values["batch_prob"] = torch.tensor([0.0, 1.0], device=device)
        if explicit == "same":
            label_values.update(image_values)
        effective = {**image_values, **label_values}
        options = {
            DataKey.INPUT: {**image_values, "save_kwargs": image_save},
            key: {**label_values, "save_kwargs": label_save},
        }

        def make_sequence(extra_args):
            child = K.RandomAffine((0.0, 0.0), p=0.5)
            module = {
                "direct": lambda: child,
                "image": lambda: K.ImageSequential(child),
                "augmentation": lambda: K.AugmentationSequential(child),
            }[container]()
            return K.AugmentationSequential(module, data_keys=["input", key], extra_args=extra_args)

        def fresh_params(seq):
            params = seq.forward_parameters(image.shape)
            leaf = params[0].data if container == "direct" else params[0].data[0].data
            leaf["batch_prob"] = torch.ones_like(leaf["batch_prob"])
            leaf["angle"] = torch.zeros_like(leaf["angle"])
            return params, leaf

        def comparable(data):
            return (
                torch.cat([entry.unsqueeze(0) if entry.ndim == 3 else entry for entry in data])
                if isinstance(data, list)
                else data
            )

        def assert_saved(leaf, initial, paired):
            expected = dict(initial)
            if paired and image_save:
                expected.update(image_values)
            if label_save:
                expected.update(label_values)
            for name, value in expected.items():
                self.assert_close(leaf[name], value, atol=0, rtol=0)

        # Reference has no inherited or explicit kwargs. Its saved draw already has the effective
        # values, so comparing to it is independent of the new override propagation path.
        reference = make_sequence({})
        ref_params, ref_leaf = fresh_params(reference)
        ref_leaf.update(effective)
        expected_label = reference(payload, params=ref_params, data_keys=[key])

        seq = make_sequence(options)
        params, leaf = fresh_params(seq)
        initial = {name: value.clone() for name, value in leaf.items()}
        out, moved = seq(image, payload, params=params)
        assert out.flatten(1).argmax(-1).tolist() == [10, 22]
        self.assert_close(comparable(moved), comparable(expected_label))
        assert_saved(leaf, initial, paired=True)

        params, leaf = fresh_params(seq)
        initial = {name: value.clone() for name, value in leaf.items()}
        restored_image, restored_label = seq.inverse(out, moved, params=params)
        self.assert_close(restored_image, image)
        self.assert_close(comparable(restored_label), comparable(payload))
        assert_saved(leaf, initial, paired=True)

        # Fresh annotation-only forward and inverse must neither require an image matrix in
        # memory nor save the image-owned overrides, even if the image key requests saving.
        replay = make_sequence(options)
        params, leaf = fresh_params(replay)
        initial = {name: value.clone() for name, value in leaf.items()}
        moved = replay(payload, params=params, data_keys=[key])
        self.assert_close(comparable(moved), comparable(expected_label))
        assert_saved(leaf, initial, paired=False)
        params, leaf = fresh_params(replay)
        initial = {name: value.clone() for name, value in leaf.items()}
        restored = replay.inverse(moved, params=params, data_keys=[key])
        self.assert_close(comparable(restored), comparable(payload))
        assert_saved(leaf, initial, paired=False)

    @pytest.mark.parametrize("container", ["direct", "image", "augmentation"])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_label_draw_saves_do_not_affect_siblings_or_deferred_mask_steps(
        self, device, dtype, container, as_list, reverse_order
    ):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        boxes = image.new_tensor([[[1.0, 3.0, 2.0, 4.0]], [[1.0, 3.0, 2.0, 4.0]]])
        points = image.new_tensor([[[1.5, 3.5]], [[1.5, 3.5]]])
        children = (K.RandomAffine((0.0, 0.0), p=0.5), K.RandomAffine((0.0, 0.0), p=0.5))
        modules = {
            "direct": lambda: children,
            "image": lambda: (K.ImageSequential(*children),),
            "augmentation": lambda: (K.AugmentationSequential(*children),),
        }[container]()
        keys = ["input", "mask", "bbox_xyxy_edge", "keypoints_edge"]
        seq = K.AugmentationSequential(
            *modules,
            data_keys=keys,
            extra_args={
                DataKey.INPUT: {
                    "batch_prob": torch.tensor([1.0, 0.0], device=device),
                    "angle": image.new_tensor([90.0, -90.0]),
                },
                DataKey.MASK: {"batch_prob": torch.tensor([0.0, 1.0], device=device), "save_kwargs": True},
                DataKey.BBOX_XYXY_EDGE: {"save_kwargs": True},
                DataKey.KEYPOINTS_EDGE: {"save_kwargs": True},
            },
        )
        params = seq.forward_parameters(image.shape)
        leaves = [item.data for item in (params if container == "direct" else params[0].data)]
        for leaf in leaves:
            leaf["batch_prob"].fill_(1.0)
        mask = list(image.clone()) if as_list else image.clone()
        inputs = [image, mask, boxes, points]
        if reverse_order:
            keys, inputs = keys[::-1], inputs[::-1]
        result = seq(*inputs, data_keys=keys, params=params)
        out, labels, bounds, moved = result[::-1] if reverse_order else result
        assert out.flatten(1).argmax(-1).tolist() == [26, 22]
        assert (torch.cat(labels) if as_list else labels).flatten(1).argmax(-1).tolist() == [22, 26]
        self.assert_close(bounds, image.new_tensor([[[5.0, 3.0, 6.0, 4.0]], [[1.0, 3.0, 2.0, 4.0]]]))
        self.assert_close(moved, image.new_tensor([[[5.5, 3.5]], [[1.5, 3.5]]]))
        for leaf in leaves:
            assert leaf["batch_prob"].tolist() == [0.0, 1.0]
            assert leaf["angle"].tolist() == [0.0, 0.0]
            leaf["batch_prob"] = torch.ones_like(leaf["batch_prob"])
        result = seq.inverse(*result, data_keys=keys, params=params)
        out, labels, bounds, moved = result[::-1] if reverse_order else result
        self.assert_close(out, image)
        self.assert_close(torch.cat(labels) if as_list else labels, image)
        self.assert_close(bounds, boxes)
        self.assert_close(moved, points)
        for leaf in leaves:
            assert leaf["batch_prob"].tolist() == [0.0, 1.0]
            assert leaf["angle"].tolist() == [0.0, 0.0]

    @pytest.mark.parametrize("container", ["direct", "image", "augmentation"])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("mask_last", [False, True])
    def test_label_save_order_records_explicit_restoration_of_image_values(
        self, device, dtype, container, as_list, mask_last
    ):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        points = image.new_tensor([[[1.0, 3.0]], [[1.0, 3.0]]])
        image_values = {"batch_prob": torch.tensor([1.0, 0.0], device=device), "angle": image.new_tensor([90.0, -90.0])}
        mask_values = {"batch_prob": torch.tensor([0.0, 1.0], device=device), "angle": image.new_tensor([-90.0, 90.0])}
        child = K.RandomAffine((0.0, 0.0), p=0.5)
        module = {
            "direct": lambda: child,
            "image": lambda: K.ImageSequential(child),
            "augmentation": lambda: K.AugmentationSequential(child),
        }[container]()
        seq = K.AugmentationSequential(
            module,
            data_keys=["input", "mask", "keypoints"],
            extra_args={
                DataKey.INPUT: {**image_values, "save_kwargs": True},
                DataKey.MASK: {**mask_values, "save_kwargs": True},
                # Use the same actual objects as the saved image draw. This is still an explicit write
                # which must supersede the mask's earlier write if it is dispatched later.
                DataKey.KEYPOINTS: {**image_values, "save_kwargs": True},
            },
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data if container == "direct" else params[0].data[0].data
        leaf["batch_prob"].fill_(1.0)
        mask = list(image.clone()) if as_list else image.clone()
        keys = ["input", "keypoints", "mask"] if mask_last else ["input", "mask", "keypoints"]
        result = seq(image, *((points, mask) if mask_last else (mask, points)), params=params, data_keys=keys)
        out, moved, labels = result if mask_last else (result[0], result[2], result[1])
        expected = mask_values if mask_last else image_values
        assert out.flatten(1).argmax(-1).tolist() == [10, 22]
        assert (torch.cat(labels) if as_list else labels).flatten(1).argmax(-1).tolist() == [22, 10]
        self.assert_close(moved, image.new_tensor([[[3.0, 1.0]], [[1.0, 3.0]]]))
        for key, value in expected.items():
            assert leaf[key] is value
        leaf["batch_prob"] = torch.ones_like(leaf["batch_prob"])
        leaf["angle"] = torch.zeros_like(leaf["angle"])
        result = seq.inverse(*result, params=params, data_keys=keys)
        out, moved, labels = result if mask_last else (result[0], result[2], result[1])
        self.assert_close(out, image)
        self.assert_close(torch.cat(labels) if as_list else labels, image)
        self.assert_close(moved, points)
        for key, value in expected.items():
            assert leaf[key] is value

    @pytest.mark.parametrize("container", ["direct", "image", "augmentation"])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_label_save_is_not_visible_to_later_use_of_an_aliased_rigid_draw(
        self, device, dtype, container, as_list, reverse_order
    ):
        from kornia.augmentation.container.params import ParamItem

        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        points = image.new_tensor([[[1.0, 3.0]], [[1.0, 3.0]]])
        children = (K.RandomAffine((90.0, 90.0), p=0.5), K.RandomAffine((90.0, 90.0), p=0.5))
        modules = {
            "direct": lambda: children,
            "image": lambda: (K.ImageSequential(*children),),
            "augmentation": lambda: (K.AugmentationSequential(*children),),
        }[container]()
        seq = K.AugmentationSequential(
            *modules,
            data_keys=["input", "mask", "keypoints"],
            extra_args={
                DataKey.MASK: {"batch_prob": torch.tensor([0.0, 1.0], device=device), "save_kwargs": True},
                DataKey.KEYPOINTS: {"save_kwargs": True},
            },
        )
        params = seq.forward_parameters(image.shape)
        items = params if container == "direct" else params[0].data
        # Reuse one rigid draw on the same canvas. Saving one label's override must not change
        # what another image or annotation sees until the enclosing call is complete.
        items[1] = ParamItem(items[1].name, items[0].data)
        leaf = items[0].data
        leaf["batch_prob"] = torch.tensor([1.0, 0.0], device=device)
        mask = list(image.clone()) if as_list else image.clone()
        keys, args = ["input", "mask", "keypoints"], [image, mask, points]
        if reverse_order:
            keys, args = keys[::-1], args[::-1]
        result = seq(*args, params=params, data_keys=keys)
        out, labels, moved = result[::-1] if reverse_order else result
        assert out.flatten(1).argmax(-1).tolist() == [26, 22]
        assert (torch.cat(labels) if as_list else labels).flatten(1).argmax(-1).tolist() == [22, 26]
        self.assert_close(moved, image.new_tensor([[[5.0, 3.0]], [[1.0, 3.0]]]))
        assert leaf["batch_prob"].tolist() == [0.0, 1.0]
        leaf["batch_prob"] = torch.tensor([1.0, 0.0], device=device)
        result = seq.inverse(*result, params=params, data_keys=keys)
        out, labels, moved = result[::-1] if reverse_order else result
        self.assert_close(out, image)
        self.assert_close(torch.cat(labels) if as_list else labels, image)
        self.assert_close(moved, points)
        assert leaf["batch_prob"].tolist() == [0.0, 1.0]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("inverse", [False, True])
    def test_label_saves_rollback_if_later_mask_processing_raises(self, device, dtype, nested, as_list, inverse):
        class FailingMask(K.RandomAffine):
            def transform_masks(self, input, params, flags, transform=None, **kwargs):
                if input.max() > 1.5:
                    raise RuntimeError("forced later mask failure")
                return super().transform_masks(input, params, flags, transform, **kwargs)

            def inverse_masks(self, input, params, flags, transform=None, **kwargs):
                if input.max() > 1.5:
                    raise RuntimeError("forced later mask failure")
                return super().inverse_masks(input, params, flags, transform, **kwargs)

        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        bad_mask = image.clone()
        bad_mask[1] *= 2
        child, failing = K.RandomAffine((0.0, 0.0), p=0.5), FailingMask((0.0, 0.0), p=0.5)
        children = (failing, child) if inverse else (child, failing)
        seq = K.AugmentationSequential(
            *((K.ImageSequential(*children),) if nested else children),
            data_keys=["input", "mask"],
            extra_args={
                DataKey.INPUT: {
                    "batch_prob": torch.tensor([1.0, 0.0], device=device),
                    "angle": image.new_tensor([90.0, -90.0]),
                },
                DataKey.MASK: {"batch_prob": torch.tensor([0.0, 1.0], device=device), "save_kwargs": True},
            },
        )
        params = seq.forward_parameters(image.shape)
        leaves = [item.data for item in (params[0].data if nested else params)]
        for leaf in leaves:
            leaf["batch_prob"].fill_(1.0)
        originals = [{key: value.clone() for key, value in leaf.items()} for leaf in leaves]
        operation = seq.inverse if inverse else seq
        with pytest.raises(RuntimeError, match="forced later mask failure"):
            operation(image, list(bad_mask) if as_list else bad_mask, params=params)
        for leaf, original in zip(leaves, originals):
            for key, value in original.items():
                self.assert_close(leaf[key], value, atol=0, rtol=0)
        operation(image, list(image.clone()) if as_list else image.clone(), params=params)
        for leaf in leaves:
            assert leaf["batch_prob"].tolist() == [0.0, 1.0]
            assert leaf["angle"].tolist() == [0.0, 0.0]

    @pytest.mark.parametrize("data_format", ["BTCHW", "BCTHW"])
    @pytest.mark.parametrize("same_on_frame", [False, True])
    def test_video_label_save_does_not_persist_inherited_frame_draw(self, device, dtype, data_format, same_on_frame):
        video = torch.zeros(2, 2, 1, 7, 7, device=device, dtype=dtype)
        video[:, :, 0, 3, 1] = 1
        if data_format == "BCTHW":
            video = video.transpose(1, 2)
        boxes = video.new_tensor([1.0, 3.0, 2.0, 4.0]).expand(2, 2, 1, 4).clone()
        points = video.new_tensor([1.5, 3.5]).expand(2, 2, 1, 2).clone()
        seq = K.AugmentationSequential(
            K.VideoSequential(K.RandomAffine((0.0, 0.0), p=0.5), data_format=data_format, same_on_frame=same_on_frame),
            data_keys=["input", "mask", "bbox_xyxy_edge", "keypoints_edge"],
            extra_args={
                DataKey.INPUT: {
                    "batch_prob": torch.tensor([1.0, 0.0, 0.0, 1.0], device=device),
                    "angle": video.new_tensor([90.0, -90.0, 90.0, -90.0]),
                },
                DataKey.MASK: {"save_kwargs": True},
                DataKey.BBOX_XYXY_EDGE: {"save_kwargs": True},
                DataKey.KEYPOINTS_EDGE: {"save_kwargs": True},
            },
        )
        params = seq.forward_parameters(video.shape)
        leaf = params[0].data[0].data
        leaf["batch_prob"].fill_(1.0)
        out, mask, bounds, moved = seq(video, video.clone(), boxes, points, params=params)
        self.assert_close(out, mask)
        self.assert_close(moved, video.new_tensor([[[[3.5, 1.5]], [[1.5, 3.5]]], [[[1.5, 3.5]], [[3.5, 5.5]]]]))
        for actual, expected in zip(
            seq.inverse(out, mask, bounds, moved, params=params), (video, video, boxes, points)
        ):
            self.assert_close(actual, expected)
        assert leaf["batch_prob"].tolist() == [1.0] * 4
        assert leaf["angle"].tolist() == [0.0] * 4

    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_mask_replay_inherits_non_gate_parameter_overrides(self, device, dtype, as_list, nested):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        angle = image.new_tensor([90.0, -90.0])
        gate = torch.tensor([1.0, 0.0])
        options = {DataKey.INPUT: {"angle": angle, "batch_prob": gate}}

        def make_sequence():
            child = K.RandomAffine((0.0, 0.0), p=0.5)
            return K.AugmentationSequential(
                K.ImageSequential(child) if nested else child,
                data_keys=["input", "mask"],
                extra_args=options,
            )

        seq = make_sequence()
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"].fill_(1.0)
        mask = list(image.clone()) if as_list else image.clone()
        out, moved = seq(image, mask, params=params)
        self.assert_close(torch.cat(moved) if as_list else moved, out)
        assert out.flatten(1).argmax(-1).tolist() == [10, 22]

        # A new container has no cached image matrix. It must reconstruct the same draw from runtime options.
        other = make_sequence()
        replay = other(mask, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(replay) if as_list else replay, out)
        self.assert_close(
            torch.cat(other.inverse(replay, params=params, data_keys=["mask"]))
            if as_list
            else other.inverse(replay, params=params, data_keys=["mask"]),
            image,
        )
        # In-place edits to an override must invalidate a previous image matrix.
        angle[0] = -90.0
        replay = seq(mask, params=params, data_keys=["mask"])
        assert (torch.cat(replay) if as_list else replay).flatten(1).argmax(-1).tolist() == [38, 22]
        assert leaf["angle"].tolist() == [0.0, 0.0]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("save_kwargs", [False, True])
    def test_mask_per_sample_control_overrides(self, device, dtype, nested, as_list, save_kwargs):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        child = K.RandomAffine((0.0, 0.0), p=0.5)
        angle = child.forward_parameters(image.shape)["angle"].new_tensor([90.0, -90.0])
        gate = torch.ones(2)
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "mask"],
            extra_args={
                DataKey.INPUT: {"angle": angle, "batch_prob": gate},
                DataKey.MASK: {"angle": angle, "batch_prob": gate, "save_kwargs": save_kwargs},
            },
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"] = torch.zeros(2)
        mask = list(image.clone()) if as_list else image.clone()

        out, moved = seq(image, mask, params=params)
        assert out.flatten(1).argmax(-1).tolist() == [1 * 7 + 3, 5 * 7 + 3]
        self.assert_close(torch.cat(moved) if as_list else moved, out)
        restored = seq.inverse(moved, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(restored) if as_list else restored, image)
        self.assert_close(leaf["angle"], angle if save_kwargs else torch.zeros_like(angle))
        assert leaf["batch_prob"].tolist() == ([1, 1] if save_kwargs else [0, 0])

    @pytest.mark.parametrize("as_list", [False, True])
    def test_repeated_image_draw_mask_uses_its_effective_gate(self, device, dtype, as_list):
        from kornia.augmentation.container.base import ParamItem

        image = torch.zeros(1, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        child = K.RandomAffine((90.0, 90.0), p=0.5)
        seq = K.AugmentationSequential(
            K.ImageSequential(child, random_apply=2),
            data_keys=["input", "mask"],
            extra_args={
                DataKey.INPUT: {"batch_prob": torch.zeros(1)},
                DataKey.MASK: {"batch_prob": torch.ones(1)},
            },
        )
        draws = [child.forward_parameters(image.shape) for _ in range(2)]
        for draw in draws:
            draw["batch_prob"].zero_()
        params = [ParamItem("ImageSequential_0", [ParamItem("RandomAffine_0", draw) for draw in draws])]
        mask = list(image.clone()) if as_list else image.clone()
        out, moved = seq(image, mask, params=params)
        moved_tensor = torch.cat(moved) if as_list else moved
        self.assert_close(out, image)
        assert moved_tensor.flatten().argmax().item() == 3 * 7 + 5
        replay = seq(mask, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(replay) if as_list else replay, moved_tensor)
        restored = seq.inverse(moved, params=params, data_keys=["mask"])
        self.assert_close(torch.cat(restored) if as_list else restored, image)

    @pytest.mark.parametrize("nested", [False, True])
    def test_tps_annotation_only_does_not_save_image_overrides(self, device, dtype, nested):
        image = torch.zeros(1, 1, 17, 21, device=device, dtype=dtype)
        child = K.RandomThinPlateSpline(scale=0, p=1)
        src = child.forward_parameters(image.shape)["src"]
        dst = src + src.new_tensor([6 / 21, -4 / 17])
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "keypoints", "bbox_xywh"],
            extra_args={
                DataKey.INPUT: {"dst": dst},
                DataKey.KEYPOINTS: {"save_kwargs": True},
                DataKey.BBOX_XYWH: {"save_kwargs": True},
            },
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        keypoints = image.new_tensor([[[10.0, 8.0]]])
        boxes = image.new_tensor([[[7.0, 6.0, 6.0, 4.0]]])
        moved, bounds = seq(keypoints, boxes, params=params, data_keys=["keypoints", "bbox_xywh"])
        self.assert_close(moved, image.new_tensor([[[13.0, 6.0]]]), atol=2e-3, rtol=0)
        self.assert_close(bounds, image.new_tensor([[[10.0, 4.0, 6.0, 4.0]]]), atol=2e-3, rtol=0)
        self.assert_close(leaf["dst"], src)

    @pytest.mark.parametrize("nested", [False, True])
    def test_tps_public_private_carrier_is_ignored(self, device, dtype, nested):
        image = torch.zeros(1, 1, 17, 21, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[10.0, 8.0]]])
        child = K.RandomThinPlateSpline(scale=0, p=1)
        control = child.forward_parameters(image.shape)["src"]
        shift = control.new_tensor([6 / 21, -4 / 17])
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "keypoints"],
            extra_args={DataKey.KEYPOINTS: {"_tps_image_options": {"src": control - shift, "dst": control + shift}}},
        )
        with pytest.warns(FutureWarning, match="_tps_image_options"):
            output, moved = seq(image, keypoints)
        self.assert_close(output, image)
        self.assert_close(moved, keypoints)

    @pytest.mark.parametrize("nested", [False, True])
    def test_tps_label_key_controls_do_not_override_the_image_warp(self, device, dtype, nested):
        image = torch.zeros(1, 1, 17, 21, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[10.0, 8.0]]])
        child = K.RandomThinPlateSpline(scale=0, p=1)
        control = child.forward_parameters(image.shape)["src"]
        shift = control.new_tensor([6 / 21, -4 / 17])
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "keypoints"],
            extra_args={DataKey.KEYPOINTS: {"src": control - shift, "dst": control + shift}},
        )
        output, moved = seq(image, keypoints)
        self.assert_close(output, image)
        self.assert_close(moved, keypoints)

    def test_tps_image_gate_override_reaches_rigid_sibling_annotations(self, device, dtype):
        image = torch.zeros(2, 1, 8, 10, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[2.0, 3.0]], [[2.0, 5.0]]])
        saved_gate = torch.tensor([1.0, 0.0], device=device)
        override = torch.tensor([0.0, 1.0], device=device)
        tps = K.RandomThinPlateSpline(scale=0, p=0.5)
        flip = K.RandomHorizontalFlip(p=0.5)
        seq = K.AugmentationSequential(
            K.ImageSequential(tps, flip),
            data_keys=["input", "keypoints"],
            extra_args={DataKey.INPUT: {"batch_prob": override}},
        )
        params = seq.forward_parameters(image.shape)
        for child_param in params[0].data:
            child_param.data["batch_prob"] = saved_gate
        _, moved = seq(image, keypoints, params=params)
        self.assert_close(moved, image.new_tensor([[[2.0, 3.0]], [[7.0, 5.0]]]), atol=0, rtol=0)

    def test_rigid_annotation_inverse_uses_effective_image_gate(self, device, dtype):
        image = torch.zeros(2, 1, 6, 10, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[2.0, 3.0]], [[2.0, 5.0]]])
        boxes = image.new_tensor([[[1.0, 2.0, 3.0, 4.0]], [[1.0, 3.0, 3.0, 5.0]]])
        saved_gate = torch.zeros(2, device=device)
        override = torch.ones(2, device=device)
        seq = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5),
            data_keys=["input", "keypoints", "bbox_xyxy_index"],
            extra_args={DataKey.INPUT: {"batch_prob": override}},
        )
        params = seq.forward_parameters(image.shape)
        params[0].data["batch_prob"] = saved_gate.clone()
        _, moved, moved_boxes = seq(image, keypoints, boxes, params=params)
        self.assert_close(moved, image.new_tensor([[[7.0, 3.0]], [[7.0, 5.0]]]), atol=0, rtol=0)
        self.assert_close(seq.inverse(moved, params=params, data_keys=["keypoints"]), keypoints, atol=0, rtol=0)
        self.assert_close(seq.inverse(moved_boxes, params=params, data_keys=["bbox_xyxy_index"]), boxes, atol=0, rtol=0)
        assert torch.equal(params[0].data["batch_prob"], saved_gate)

    def test_rigid_annotation_replay_matrix_uses_effective_image_gate(self, device, dtype):
        image = torch.zeros(2, 1, 6, 10, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[2.0, 3.0]], [[2.0, 5.0]]])
        boxes = image.new_tensor([[[1.0, 2.0, 3.0, 4.0]], [[1.0, 3.0, 3.0, 5.0]]])
        saved_gate = torch.zeros(2, device=device)
        override = torch.ones(2, device=device)
        flip = K.RandomHorizontalFlip(p=0.5)
        seq = K.AugmentationSequential(
            flip,
            data_keys=["input", "keypoints", "bbox_xyxy_index"],
            extra_args={DataKey.INPUT: {"batch_prob": override}},
        )
        params = seq.forward_parameters(image.shape)
        params[0].data["batch_prob"] = saved_gate.clone()
        moved = seq(keypoints, params=params, data_keys=["keypoints"])
        moved_boxes = seq(boxes, params=params, data_keys=["bbox_xyxy_index"])
        self.assert_close(moved, image.new_tensor([[[7.0, 3.0]], [[7.0, 5.0]]]), atol=0, rtol=0)
        self.assert_close(
            moved_boxes, image.new_tensor([[[6.0, 2.0, 8.0, 4.0]], [[6.0, 3.0, 8.0, 5.0]]]), atol=0, rtol=0
        )
        self.assert_close(seq.inverse(moved, params=params, data_keys=["keypoints"]), keypoints, atol=0, rtol=0)
        assert torch.equal(params[0].data["batch_prob"], saved_gate)

    @pytest.mark.parametrize("nested", [False, True])
    def test_tps_label_key_forward_input_shape_cannot_replace_realized_canvas(self, device, dtype, nested):
        image = torch.zeros(1, 1, 10, 14, device=device, dtype=dtype)
        image[0, 0, 5, 7] = 1
        keypoints = image.new_tensor([[[7.0, 5.0]]])
        tps = K.RandomThinPlateSpline(scale=0, p=1)
        control = tps.forward_parameters(image.shape)["src"]
        seq = K.AugmentationSequential(
            K.ImageSequential(tps) if nested else tps,
            data_keys=["input", "keypoints"],
            extra_args={
                DataKey.INPUT: {"dst": control + control.new_tensor([6 / 14, -4 / 10])},
                DataKey.KEYPOINTS: {
                    "forward_input_shape": image.new_tensor([1, 1, 64, 64]),
                    "save_kwargs": True,
                },
            },
        )
        output, moved = seq(image, keypoints)
        peak = (output[0, 0] == output.max()).nonzero()[0]
        tolerance = {torch.float16: 0.05, torch.bfloat16: 0.3}.get(dtype, 2e-3)
        self.assert_close(moved, image.new_tensor([[[10.0, 3.0]]]), atol=tolerance, rtol=0)
        self.assert_close(moved[0, 0], image.new_tensor([peak[1], peak[0]], dtype=dtype), atol=1.0, rtol=0)
        leaf = seq._params[0].data[0].data if nested else seq._params[0].data
        assert leaf["forward_input_shape"].tolist() == [1, 1, 10, 14]

    def test_tps_failed_reuse_keeps_completed_draw_canvas(self, device, dtype):
        class _RaiseAfterTPS(torch.nn.Module):
            def forward(self, input):
                raise RuntimeError("forced failure")

        image = torch.zeros(1, 1, 8, 10, device=device, dtype=dtype)
        larger = torch.zeros(1, 1, 12, 16, device=device, dtype=dtype)
        keypoints = larger.new_tensor([[[2.0, 3.0]]])
        seq = K.AugmentationSequential(
            K.RandomThinPlateSpline(scale=0, p=1), _RaiseAfterTPS(), data_keys=["input", "keypoints"]
        )
        params = seq.forward_parameters(image.shape)
        before = params[0].data["forward_input_shape"].clone()
        with pytest.raises(RuntimeError, match="forced failure"):
            seq(larger, keypoints, params=params)
        assert torch.equal(params[0].data["forward_input_shape"], before)
        ok = K.AugmentationSequential(K.RandomThinPlateSpline(scale=0, p=1), data_keys=["input", "keypoints"])
        ok_params = ok.forward_parameters(image.shape)
        ok(larger, keypoints, params=ok_params)
        assert ok_params[0].data["forward_input_shape"].tolist() == [1, 1, 12, 16]

    @pytest.mark.parametrize("nested", [False, True])
    def test_tps_uses_runtime_canvas_after_padto_size_override(self, device, dtype, nested):
        image = torch.zeros(1, 1, 10, 14, device=device, dtype=dtype)
        image[0, 0, 5, 7] = 1
        keypoints = image.new_tensor([[[7.0, 5.0]]])
        tps = K.RandomThinPlateSpline(scale=0, p=1)
        pad = K.PadTo((12, 16))
        children = (K.ImageSequential(pad, tps),) if nested else (pad, tps)
        seq = K.AugmentationSequential(
            *children,
            data_keys=["input", "keypoints"],
            extra_args={DataKey.INPUT: {"size": (20, 24)}},
        )
        params = seq.forward_parameters(image.shape)
        tps_params = params[0].data[1].data if nested else params[1].data
        control = tps_params["src"]
        tps_params["dst"] = control + control.new_tensor([6 / 24, -4 / 20])
        output, moved = seq(image, keypoints, params=params)
        peak = (output[0, 0] == output.max()).nonzero()[0]
        self.assert_close(moved[0, 0], image.new_tensor([peak[1], peak[0]], dtype=dtype), atol=1.0, rtol=0)
        assert tps_params["forward_input_shape"].tolist() == [1, 1, 20, 24]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("save_kwargs", [False, True])
    @pytest.mark.parametrize("probability", [0.5, 1.0])
    def test_wrapped_tps_image_and_annotations_share_controls(self, device, dtype, nested, save_kwargs, probability):
        from kornia.augmentation.auto.operations import OperationBase, PolicySequential

        image = torch.zeros(2, 1, 10, 14, device=device, dtype=dtype)
        image[:, 0, 5, 7] = 1
        points = image.new_tensor([[[7.0, 5.0]], [[7.0, 5.0]]])
        boxes = image.new_tensor([[[6.0, 4.0, 8.0, 6.0]], [[6.0, 4.0, 8.0, 6.0]]])
        tps = K.RandomThinPlateSpline(scale=0, p=probability, align_corners=False)
        control = tps.forward_parameters(image.shape)["src"]
        policy = PolicySequential(OperationBase(tps))
        seq = K.AugmentationSequential(
            K.ImageSequential(policy) if nested else policy,
            data_keys=["input", "keypoints", "bbox_xyxy_index"],
            extra_args={
                DataKey.INPUT: {
                    "dst": control + control.new_tensor([4 / 13, -2 / 9]),
                    "batch_prob": torch.tensor([0.0, 1.0], device=device),
                    "align_corners": True,
                    "save_kwargs": save_kwargs,
                }
            },
        )
        params = seq.forward_parameters(image.shape)
        policy_params = params[0].data[0].data if nested else params[0].data
        leaf = policy_params[0].data
        leaf["batch_prob"] = torch.tensor([1.0, 0.0], device=device)
        output, moved, bounds = seq(image, points, boxes, params=params)
        expected = points + points.new_tensor([[[0.0, 0.0]], [[2.0, -1.0]]])
        self.assert_close(moved, expected, atol=0.3, rtol=0)
        for i in range(2):
            peak = (output[i, 0] == output[i].max()).nonzero()[0]
            self.assert_close(moved[i, 0], image.new_tensor([peak[1], peak[0]]), atol=1.0, rtol=0)
        self.assert_close(
            bounds, boxes + boxes.new_tensor([[[0.0, 0.0, 0.0, 0.0]], [[2.0, -1.0, 2.0, -1.0]]]), atol=0.3, rtol=0
        )
        replay_points, replay_boxes = seq(points, boxes, params=params, data_keys=["keypoints", "bbox_xyxy_index"])
        self.assert_close(replay_points, moved)
        self.assert_close(replay_boxes, bounds)
        assert leaf["batch_prob"].tolist() == ([0, 1] if save_kwargs else [1, 0])

    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize(("gate", "columns"), [([0.0, 1.0], [2, 3]), (0.0, [2]), (1.0, [3])])
    def test_wrapped_tps_masks_follow_policy_gate(self, device, dtype, as_list, gate, columns):
        from kornia.augmentation.auto.operations import OperationBase, PolicySequential

        image = torch.zeros(len(columns), 1, 5, 7, device=device, dtype=dtype)
        image[:, 0, 2, 2] = 1
        mask = image.long() * 7
        policy = PolicySequential(OperationBase(K.RandomThinPlateSpline(scale=0, p=1.0, align_corners=True)))
        seq = K.AugmentationSequential(policy, data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        draw = params[0].data[0].data
        draw["batch_prob"] = image.new_tensor(gate)
        # With aligned corners, 2 / (width - 1) shifts the selected row one column right.
        draw["dst"] = draw["src"] + draw["src"].new_tensor([2 / 6, 0])
        output, labels = seq(image, list(mask) if as_list else mask, params=params)
        expected = torch.zeros_like(mask)
        for row, column in enumerate(columns):
            expected[row, 0, 2, column] = 7
        self.assert_close(output.flatten(1).argmax(1), mask.new_tensor([14 + column for column in columns]))
        self.assert_close(torch.cat(labels) if as_list else labels, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
    def test_convention_tps_mask_nearest(self, device, dtype, align_corners, padding):
        # A uniform displacement of all five controls is a translation. Moving right by 1.75 pixels
        # makes column 2 read column .25: bilinear gives .25 / 4, nearest takes the first label.
        image = (torch.arange(5, device=device, dtype=dtype) / 4).expand(1, 1, 3, 5)
        mask = torch.tensor([4097, 7, 11, 13, 23], device=device).expand(1, 1, 3, 5)
        child = K.RandomThinPlateSpline(scale=0, align_corners=align_corners, padding_mode=padding, p=1)
        seq = K.AugmentationSequential(child, data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        draw = params[0].data
        span = 4 if align_corners else 5
        draw["dst"] = draw["src"] + draw["src"].new_tensor([3.5 / span, 0])
        warped, labels = seq(image, mask, params=params)
        # Reflection occurs about the corner pixel centers or the outside edges, respectively.
        left = {"zeros": [0, 0], "border": [4097, 4097], "reflection": [11, 7] if align_corners else [7, 4097]}
        expected = mask.new_tensor(left[padding] + [4097, 7, 11]).expand_as(mask)
        self.assert_close(labels, expected, rtol=0, atol=0)
        self.assert_close(warped[0, 0, 1, 2], image.new_tensor(0.0625))

    @pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("mask_dtype", [torch.uint8, torch.bool, torch.float32])
    def test_tps_mask_replay(self, device, dtype, probability, mask_dtype):
        image = torch.zeros(2, 1, 9, 11, device=device, dtype=dtype)
        image[:, :, 4, 5] = 1
        mask = (image * 7).to(mask_dtype)
        child = K.RandomThinPlateSpline(scale=0, p=probability)
        seq = K.AugmentationSequential(child, data_keys=["input", "mask"])
        params = seq.forward_parameters(image.shape)
        draw = params[0].data
        # Move just the central control, so this tests a non-affine spline. At the destination
        # control the pullback must read the original central pixel exactly.
        draw["dst"][:, 4, 0] = draw["dst"].new_tensor([2 / 11, -2 / 11])
        if probability == 0.5:
            draw["batch_prob"] = torch.tensor([1.0, 0.0])
        warped, labels = seq(image, mask, params=params)
        saved = seq._params
        seq(image.float(), mask)
        replay = seq(mask, data_keys=["mask"], params=saved)
        self.assert_close(replay, labels, atol=0, rtol=0)
        assert labels.dtype == mask_dtype
        for row, column in enumerate([6, 4]):
            if probability == 0 or (probability == 0.5 and row == 1):
                self.assert_close(labels[row], mask[row], atol=0, rtol=0)
                self.assert_close(warped[row], image[row])
            else:
                self.assert_close(labels[row, 0, 4, column], mask[row, 0, 4, 5])
                self.assert_close(warped[row, 0, 4, column], image[row, 0, 4, 5])
                assert labels[row, 0, 4, 5] == 0

    @pytest.mark.parametrize("as_list", [False, True])
    def test_tps_masks_follow_nested_image_overrides(self, device, dtype, as_list):
        image = torch.zeros(2, 1, 5, 5, device=device, dtype=dtype)
        image[..., 2, 2] = 1
        mask = image.to(torch.int64)
        child = K.RandomThinPlateSpline(scale=0, p=1)
        controls = child.forward_parameters(image.shape)["src"]
        # With align_corners=True each step of .5 is one pixel on this canvas.
        dst = controls + controls.new_tensor([[1.0, 0], [-1.0, 0]])[:, None]
        seq = K.AugmentationSequential(
            K.ImageSequential(child),
            data_keys=["input", "mask"],
            extra_args={DataKey.INPUT: {"dst": dst, "align_corners": True}},
        )
        masks = [mask[:1], torch.cat([mask[1:], 2 * mask[1:]], dim=1)] if as_list else mask
        warped, labels = seq(image, masks)
        expected = torch.zeros_like(mask)
        expected[0, 0, 2, 4] = expected[1, 0, 2, 0] = 1
        if as_list:
            self.assert_close(labels[0], expected[:1], atol=0, rtol=0)
            self.assert_close(labels[1], torch.cat([expected[1:], 2 * expected[1:]], dim=1), atol=0, rtol=0)
        else:
            self.assert_close(labels, expected, atol=0, rtol=0)
        self.assert_close(warped, expected.to(dtype))

    @pytest.mark.applies_to(dtypes=("float64",), reason="label requires a float64 working dtype")
    def test_tps_mask_replay_keeps_saved_precision(self, device, dtype):
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(scale=0, p=1), data_keys=["input", "mask"])
        image = torch.zeros(1, 1, 3, 5, device=device, dtype=dtype)
        mask = torch.full_like(image, 2**24 + 1, dtype=torch.int64)
        seq(image, mask)
        saved = seq._params
        seq(image.float(), data_keys=["input"])
        self.assert_close(seq(mask, data_keys=["mask"], params=saved), mask, atol=0, rtol=0)

    def test_tps_mask_padding_override(self, device, dtype):
        image = torch.ones(1, 1, 5, 5, device=device, dtype=dtype)
        child = K.RandomThinPlateSpline(scale=0, p=1)
        params = child.forward_parameters(image.shape)
        seq = K.AugmentationSequential(
            child,
            data_keys=["input", "mask"],
            extra_args={DataKey.INPUT: {"padding_mode": SamplePadding.BORDER, "dst": params["src"] + 2}},
        )
        # All source positions are outside. Only the image's border padding preserves ones.
        warped, labels = seq(image, image.long())
        self.assert_close(warped, image)
        self.assert_close(labels, image.long())

    def test_tps_mask_dynamo(self, device, dtype, torch_optimizer):
        child = K.RandomThinPlateSpline(scale=0, p=0.5)
        seq = K.AugmentationSequential(child, data_keys=["input", "mask"])
        image = torch.rand(2, 1, 9, 11, device=device, dtype=dtype)
        mask = torch.arange(198, device=device).reshape_as(image)
        params = seq.forward_parameters(image.shape)
        draw = params[0].data
        draw["dst"][:, 4, 0] = 2 / 11
        compiled = torch_optimizer(seq, fullgraph=True)
        for gate in ([1.0, 0.0], [0.0, 1.0]):
            draw["batch_prob"] = torch.tensor(gate)
            expected_image, expected_mask = seq(image, mask, params=params)
            actual_image, actual_mask = compiled(image, mask, params=params)
            self.assert_close(actual_image, expected_image)
            self.assert_close(actual_mask, expected_mask, atol=0, rtol=0)

    def test_wrapped_tps_mask_saves_image_draw(self, device, dtype):
        from kornia.augmentation.auto.operations import OperationBase, PolicySequential

        image = torch.zeros(1, 1, 10, 14, device=device, dtype=dtype)
        policy = PolicySequential(OperationBase(K.RandomThinPlateSpline(scale=0, p=1)))
        seq = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5),
            policy,
            data_keys=["input", "mask"],
            extra_args={DataKey.INPUT: {"batch_prob": torch.ones(1), "save_kwargs": True}},
        )
        params = seq.forward_parameters(image.shape)
        params[0].data["batch_prob"] = torch.zeros(1)
        _, labels = seq(image, image, params=params)
        self.assert_close(labels, image)
        assert params[0].data["batch_prob"].tolist() == [1]

    def test_tps_patch_frame_is_not_published_on_outer_failure(self, device, dtype):
        class RaiseAfterPatch(torch.nn.Module):
            def forward(self, input):
                raise RuntimeError("forced failure")

        image = torch.zeros(1, 1, 8, 10, device=device, dtype=dtype)
        larger = torch.zeros(1, 1, 12, 16, device=device, dtype=dtype)
        patch = K.PatchSequential(K.RandomThinPlateSpline(scale=0, p=1), grid_size=(1, 1))
        seq = K.AugmentationSequential(patch, RaiseAfterPatch(), data_keys=["input"])
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].param.data
        before = leaf["forward_input_shape"].clone()
        with pytest.raises(RuntimeError, match="forced failure"):
            seq(larger, params=params)
        assert torch.equal(leaf["forward_input_shape"], before)

    def test_tps_patch_frame_is_published_only_after_restore(self, device, dtype):
        class FailingRestore(K.PatchSequential):
            def restore_from_patches(self, *args, **kwargs):
                raise RuntimeError("forced restore failure")

        image = torch.zeros(1, 1, 8, 10, device=device, dtype=dtype)
        larger = torch.zeros(1, 1, 12, 16, device=device, dtype=dtype)
        patch = FailingRestore(K.RandomThinPlateSpline(scale=0, p=1), grid_size=(1, 1))
        params = patch.forward_parameters(image.shape)
        leaf = params[0].param.data
        before = leaf["forward_input_shape"].clone()
        with pytest.raises(RuntimeError, match="forced restore failure"):
            patch(larger, params=params)
        assert torch.equal(leaf["forward_input_shape"], before)
        ok = K.PatchSequential(K.RandomThinPlateSpline(scale=0, p=1), grid_size=(1, 1))
        ok(larger, params=params)
        assert leaf["forward_input_shape"].tolist() == [1, 1, 12, 16]

    def test_tps_mask_preserves_saved_controls(self, device, dtype):
        image = torch.zeros(2, 1, 17, 21, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[10.0, 8.0]], [[10.0, 8.0]]])
        mask = torch.zeros(2, 1, 17, 21, device=device, dtype=dtype)
        tps = K.RandomThinPlateSpline(scale=0.2, p=1)
        control = tps.forward_parameters(image.shape)["src"]
        seq = K.AugmentationSequential(
            tps,
            data_keys=["input", "keypoints", "mask"],
            extra_args={DataKey.INPUT: {"save_kwargs": True, "src": control + 0.1}},
        )
        params = seq.forward_parameters(image.shape)
        seq(image, keypoints, mask, params=params)
        self.assert_close(params[0].data["src"], control + 0.1)

    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_opaque_tps_wrapper_is_image_only_with_masks(self, device, dtype, as_list, nested):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        opaque = torch.nn.Sequential(K.RandomThinPlateSpline(scale=0.0, p=1))
        seq = K.AugmentationSequential(K.ImageSequential(opaque) if nested else opaque, data_keys=["input", "mask"])
        mask = list(image.clone()) if as_list else image.clone()
        out, moved = seq(image, mask)
        self.assert_close(out, image)
        self.assert_close(torch.stack(moved) if as_list else moved, image)
        out, moved = seq(image, mask, params=seq.forward_parameters(image.shape))
        self.assert_close(out, image)
        self.assert_close(torch.stack(moved) if as_list else moved, image)

    @pytest.mark.parametrize("save_kwargs", [False, True])
    @pytest.mark.parametrize("composite", [False, True])
    def test_standalone_policy_tps_publishes_saved_controls(self, device, dtype, save_kwargs, composite):
        from kornia.augmentation.auto.base import PolicyAugmentBase
        from kornia.augmentation.auto.operations import OperationBase, PolicySequential

        class TPSPolicy(PolicyAugmentBase):
            def compose_subpolicy_sequential(self, subpolicy):
                return PolicySequential(OperationBase(K.RandomThinPlateSpline(scale=0.0, p=1)))

            def get_forward_sequence(self, params=None):
                return self.named_children() if params is None else self.get_children_by_params(params)

        image = torch.zeros(1, 1, 17, 21, device=device, dtype=dtype)
        image[:, 0, 8, 10] = 1
        policy = (
            TPSPolicy([[]]) if composite else PolicySequential(OperationBase(K.RandomThinPlateSpline(scale=0.0, p=1)))
        )
        params = policy.forward_parameters(image.shape)
        leaf = params[0].data[0].data if composite else params[0].data
        dst = leaf["src"] + leaf["src"].new_tensor([6 / 21, -4 / 17])
        out = policy(image, params=params, extra_args={"dst": dst, "save_kwargs": save_kwargs})
        assert out.flatten().argmax().item() == 6 * 21 + 13
        self.assert_close(leaf["dst"], dst if save_kwargs else leaf["src"])
        replay = policy(image, params=params)
        assert replay.flatten().argmax().item() == (6 * 21 + 13 if save_kwargs else 8 * 21 + 10)

    def test_tps_video_frame_publishes_after_restore(self, device, dtype):
        class FailingRestore(K.VideoSequential):
            def _input_shape_convert_back(self, *args, **kwargs):
                raise RuntimeError("forced video restore failure")

        source = torch.zeros(1, 2, 1, 8, 10, device=device, dtype=dtype)
        image = torch.zeros(1, 2, 1, 12, 16, device=device, dtype=dtype)
        seq = FailingRestore(K.RandomThinPlateSpline(scale=0.0, p=1), data_format="BTCHW")
        params = seq.forward_parameters(source.shape)
        leaf = params[0].data
        before = leaf["forward_input_shape"].clone()
        with pytest.raises(RuntimeError, match="forced video restore failure"):
            seq.transform_inputs(image, params)
        assert torch.equal(leaf["forward_input_shape"], before)
        ok = K.VideoSequential(K.RandomThinPlateSpline(scale=0.0, p=1), data_format="BTCHW")
        ok.transform_inputs(image, params)
        assert leaf["forward_input_shape"].tolist() == [2, 1, 12, 16]

    def test_tps_rejects_aliased_draw_on_different_canvases(self, device, dtype):
        from kornia.augmentation.container.params import ParamItem

        image = torch.zeros(1, 1, 17, 21, device=device, dtype=dtype)
        tps = K.RandomThinPlateSpline(scale=0.0, p=1)
        seq = K.AugmentationSequential(K.ImageSequential(tps, K.Resize((25, 31))), data_keys=["input", "keypoints"])
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0]
        params[0].data.append(ParamItem(leaf.name, leaf.data))
        before = leaf.data["forward_input_shape"].clone()
        with pytest.raises(ValueError, match="distinct parameter dictionaries"):
            seq(image, image.new_tensor([[[10.0, 8.0]]]), params=params)
        assert torch.equal(leaf.data["forward_input_shape"], before)

    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("mask_first", [False, True])
    def test_mask_save_does_not_change_sibling_coordinate_draw(self, device, dtype, as_list, nested, mask_first):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        points = image.new_tensor([[[1.0, 3.0]], [[1.0, 3.0]]])
        child = K.RandomAffine((90.0, 90.0), p=0.5)
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "mask", "keypoints"],
            extra_args={DataKey.MASK: {"batch_prob": torch.tensor([0.0, 1.0]), "save_kwargs": True}},
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"] = torch.tensor([1.0, 0.0])
        mask = list(image.clone()) if as_list else image.clone()
        if mask_first:
            out, labels, moved = seq(image, mask, points, params=params)
        else:
            out, moved, labels = seq(image, points, mask, params=params, data_keys=["input", "keypoints", "mask"])
        assert out.flatten(1).argmax(-1).tolist() == [10, 22]
        assert (torch.cat(labels) if as_list else labels).flatten(1).argmax(-1).tolist() == [22, 10]
        self.assert_close(moved, points.new_tensor([[[3.0, 1.0]], [[1.0, 3.0]]]))
        from kornia.geometry.linalg import transform_points

        self.assert_close(transform_points(seq.transform_matrix, points), moved)
        assert leaf["batch_prob"].tolist() == [0.0, 1.0]
        # Inverse with the original draw must likewise be independent of dispatch order.
        leaf["batch_prob"] = torch.tensor([1.0, 0.0])
        if mask_first:
            inv_image, inv_mask, inv_points = seq.inverse(out, labels, moved, params=params)
        else:
            inv_image, inv_points, inv_mask = seq.inverse(
                out, moved, labels, params=params, data_keys=["input", "keypoints", "mask"]
            )
        self.assert_close(inv_image, image)
        self.assert_close(torch.cat(inv_mask) if as_list else inv_mask, image)
        self.assert_close(inv_points, points)
        assert leaf["batch_prob"].tolist() == [0.0, 1.0]

    def test_tps_box_edges_use_cyclic_order_for_any_vertex_order(self, device, dtype):
        image = torch.zeros(1, 1, 33, 41, device=device, dtype=dtype)
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(p=1), data_keys=["input", "bbox"])
        params = seq.forward_parameters(image.shape)
        child_params = params[0].data
        child_params["dst"] = child_params["src"].clone()
        child_params["dst"][:, 4, 1] = 0.35
        corners = image.new_tensor([[[6, 10], [34, 10], [34, 21], [6, 21]]])
        shuffled = corners[..., [0, 2, 1, 3], :]
        canonical = Boxes.from_tensor(corners, mode="vertices_plus")
        noncyc = Boxes.from_tensor(shuffled, mode="vertices_plus")
        _, canonical_out = seq(image, canonical, params=params)
        _, shuffled_out = seq(image, noncyc, params=params)
        self.assert_close(canonical_out.data, shuffled_out.data, atol=0, rtol=0)

    @pytest.mark.parametrize("num_boxes", [0, 1])
    def test_tps_boxes_with_shared_controls(self, device, dtype, num_boxes):
        image = torch.arange(162, device=device, dtype=dtype).reshape(2, 1, 9, 9) / 162
        boxes = image.new_tensor([[[2, 1, 3, 2]], [[3, 2, 2, 3]]])[:, :num_boxes]
        child = K.RandomThinPlateSpline(scale=0, p=1)
        controls = child.forward_parameters(image.shape)["src"][:1]
        dst = controls + controls.new_tensor([2 / 9, 0])

        def warp(src, dst):
            seq = K.AugmentationSequential(
                child, data_keys=["input", "bbox_xywh"], extra_args={DataKey.INPUT: {"src": src, "dst": dst}}
            )
            return seq(image, boxes)

        shared_image, shared_boxes = warp(controls, dst)
        repeated_image, repeated_boxes = warp(controls.repeat(2, 1, 1), dst.repeat(2, 1, 1))
        self.assert_close(shared_image, repeated_image)
        self.assert_close(shared_boxes, repeated_boxes)
        self.assert_close(shared_boxes, boxes + boxes.new_tensor([1, 0, 0, 0]), atol=2e-3, rtol=0)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("align_corners", [False, True])
    def test_tps_annotations_follow_image_on_singleton_axis(self, device, dtype, axis, align_corners):
        height, width = (1, 9) if axis == 0 else (9, 1)
        image = torch.zeros(1, 1, height, width, device=device, dtype=dtype)
        image.flatten()[4] = 1
        keypoints = image.new_tensor([[[4, 0] if axis == 0 else [0, 4]]])
        boxes = image.new_tensor([[[2, 0, 4, 1] if axis == 0 else [0, 2, 1, 4]]])
        seq = K.AugmentationSequential(
            K.RandomThinPlateSpline(scale=0, align_corners=align_corners, p=1),
            data_keys=["input", "keypoints", "bbox_xywh"],
        )
        params = seq.forward_parameters(image.shape)
        child_params = params[0].data
        dst = child_params["dst"]
        src = dst.clone()
        # On the sampled line the long axis moves by one pixel; solving off the
        # line would incorrectly couple the short-axis translation into it.
        src[..., axis] += dst[..., 1 - axis] + 2 / (8 if align_corners else 9)
        src[..., 1 - axis] += 0.5
        child_params["src"] = src
        output, moved, enclosed = seq(image, keypoints, boxes, params=params)
        shift = image.new_tensor([-1, 0] if axis == 0 else [0, -1])
        assert output.flatten().argmax().item() == 3
        self.assert_close(moved, keypoints + shift, atol=2e-3, rtol=0)
        self.assert_close(enclosed[..., :2], boxes[..., :2] + shift, atol=2e-3, rtol=0)
        self.assert_close(enclosed[..., 2:], boxes[..., 2:], atol=2e-3, rtol=0)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_tps_keypoints_invert_sampled_warps(self, device, dtype, align_corners):
        # Sampled controls bend the grid, so one Newton step is not enough. ``warp_points_tps`` gives the input position
        # that an output position samples: it must return each moved keypoint to where it started.
        # Evaluate the reference in float64 on CPU because MPS does not support that dtype.
        height, width, batch = 48, 64, 16
        torch.manual_seed(0)
        seq = K.AugmentationSequential(
            K.RandomThinPlateSpline(align_corners=align_corners, p=1), data_keys=["input", "keypoints"]
        )
        params = seq.forward_parameters(torch.Size((batch, 1, height, width)))
        far = torch.tensor([width - 1, height - 1], device=device)
        keypoints = (torch.rand(batch, 32, 2, device=device) * far).to(dtype)
        moved = seq(keypoints, data_keys=["keypoints"], params=params).cpu().double()
        dst, src = (params[0].data[name].to(moved) for name in ("dst", "src"))
        kernel, affine = get_tps_transform(dst, src)
        size = moved.new_tensor([width, height])
        half, offset = ((size - 1) / 2, 0.0) if align_corners else (size / 2, 0.5)
        sampled = (warp_points_tps((moved + offset) / half - 1, dst, kernel, affine) + 1) * half - offset
        assert (moved - keypoints.cpu().double()).abs().max() > 5
        # The half-precision bounds are the rounding of a coordinate below 64, stretched by the warp.
        tolerance = {torch.float16: 0.03, torch.bfloat16: 0.25, torch.float32: 1e-4, torch.float64: 1e-10}[dtype]
        self.assert_close(sampled, keypoints.cpu().double(), atol=tolerance, rtol=0)

    @pytest.mark.parametrize("mode", ["xyxy", "xywh"])
    def test_tps_boxes_enclose_moved_edge_points(self, device, dtype, mode):
        # A bare ``bbox_xyxy`` holds pixel centres, like keypoints; ``bbox_xywh`` holds pixel edges, half a pixel away.
        height, width, batch = 48, 64, 16
        shift, limit = (0.0, [width - 1, height - 1]) if mode == "xyxy" else (0.5, [width, height])
        torch.manual_seed(0)
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(p=1), data_keys=["input", "keypoints"])
        params = seq.forward_parameters(torch.Size((batch, 1, height, width)))
        corners = torch.tensor([[1, 1, 40, 30], [20, 12, 62, 46]], device=device, dtype=dtype).expand(batch, 2, 4)
        x0, y0, x1, y1 = corners.unbind(-1)
        t = torch.linspace(0, 1, 9, device=device, dtype=dtype)
        x, y = (torch.lerp(low[..., None], high[..., None], t) for low, high in ((x0, x1), (y0, y1)))
        edges = [(x, y0[..., None]), (x, y1[..., None]), (x0[..., None], y), (x1[..., None], y)]
        points = torch.cat([torch.stack(torch.broadcast_tensors(*edge), dim=-1) for edge in edges], dim=-2)
        moved = seq((points - shift).flatten(1, 2), data_keys=["keypoints"], params=params)
        moved = moved.reshape(points.shape) + shift
        zero, limit = moved.new_zeros(2), moved.new_tensor(limit)
        low, high = (torch.minimum(moved.amin(-2).maximum(zero), limit), moved.amax(-2).maximum(zero).minimum(limit))
        assert (low == 0).any()
        assert (high == limit).any()
        origin = 0 if mode == "xyxy" else 1
        boxes = torch.cat([corners[..., :2], corners[..., 2:] - origin * corners[..., :2]], dim=-1)
        actual = seq(boxes, data_keys=[f"bbox_{mode}"], params=params)
        expected = torch.cat([low, high - origin * low], dim=-1)
        tolerance = {torch.float16: 0.1, torch.bfloat16: 0.6}.get(dtype, 1e-3)
        self.assert_close(actual, expected, atol=tolerance, rtol=0)

    @pytest.mark.parametrize("mode, expected", [("xyxy", [0, 40, 0, 44]), ("xywh", [0, 0, 0, 0])])
    def test_tps_box_moved_outside_the_image(self, device, dtype, mode, expected):
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(p=1), data_keys=["input", f"bbox_{mode}"])
        params = seq.forward_parameters(torch.Size((1, 1, 100, 100)))
        src = params[0].data["src"]
        params[0].data["dst"] = src - src.new_tensor([0.5, 0])  # 25 px to the left
        box = torch.tensor([[[2, 40, 6, 44] if mode == "xyxy" else [2, 40, 4, 4]]], device=device, dtype=dtype)
        actual = seq(box, data_keys=[f"bbox_{mode}"], params=params)
        self.assert_close(actual, box.new_tensor([[expected]]), atol=2e-3, rtol=0)

    def test_tps_keypoints_at_folds_keep_the_smallest_residual(self, device, dtype):
        # ``scale=1`` folds about a third of the warps. The result may miss the keypoint there, but it stays finite and
        # never samples farther from the keypoint than the unmoved position does.
        torch.manual_seed(0)
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(scale=1.0, p=1), data_keys=["input", "keypoints"])
        params = seq.forward_parameters(torch.Size((64, 1, 64, 64)))
        keypoints = (torch.rand(64, 32, 2, device=device) * 63).to(dtype)
        moved = seq(keypoints, data_keys=["keypoints"], params=params).cpu().double()
        assert moved.isfinite().all()
        dst, src = (params[0].data[name].to(moved) for name in ("dst", "src"))
        kernel, affine = get_tps_transform(dst, src)
        target = (keypoints.cpu().double() + 0.5) / 32 - 1
        error, start = (
            (warp_points_tps(points, dst, kernel, affine) - target).norm(dim=-1) * 32
            for points in ((moved + 0.5) / 32 - 1, target)
        )
        tolerance = {torch.float16: 0.5, torch.bfloat16: 4.0}.get(dtype, 1e-2)
        assert (error <= start + tolerance).all()

    def test_tps_box_encloses_bent_edge(self, device, dtype):
        image = torch.zeros(1, 1, 33, 41, device=device, dtype=dtype)
        image[0, 0, 21, 20] = 1
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(p=1), data_keys=["input", "keypoints", "bbox_xyxy"])
        params = seq.forward_parameters(image.shape)
        child_params = params[0].data
        child_params["dst"] = child_params["src"].clone()
        child_params["dst"][:, 4, 1] = 0.35
        # The centre control point pulls the lower edge away from the four warped corners.
        keypoints = image.new_tensor([[[6, 10], [34, 10], [34, 21], [6, 21], [20, 21]]])
        boxes = image.new_tensor([[[6, 10, 34, 21]]])
        output, points, enclosed = seq(image, keypoints, boxes, params=params)
        assert points[0, 4, 1] - points[0, :4, 1].max() > 1.5
        self.assert_close(enclosed[0, 0, 3], points[0, 4, 1])
        peak_y = output.flatten().argmax() // image.shape[-1]
        assert (peak_y - points[0, 4, 1]).abs() <= 1

    def test_tps_box_clipping_keeps_padding_and_empty_annotations(self, device, dtype):
        image = torch.zeros(2, 1, 17, 21, device=device, dtype=dtype)
        keypoints = image.new_empty(2, 0, 2)
        boxes = Boxes.from_tensor(
            [image.new_tensor([[1, 2, 3, 4], [16, 1, 4, 4]]), image.new_tensor([[1, 2, 3, 4]])], mode="xywh"
        )
        seq = K.AugmentationSequential(K.RandomThinPlateSpline(p=1), data_keys=["input", "keypoints", "bbox_xywh"])
        params = seq.forward_parameters(image.shape)
        params[0].data["dst"] = params[0].data["src"] + torch.tensor([8 / 21, 0])
        _, moved, output = seq(image, keypoints, boxes, params=params)
        assert moved.shape == keypoints.shape
        padded = output.to_tensor(mode="xywh", as_padded_sequence=True)
        expected = image.new_tensor([[[5, 2, 3, 4], [20, 1, 1, 4]], [[5, 2, 3, 4], [0, 0, 0, 0]]])
        self.assert_close(padded, expected, atol=2e-3, rtol=0)
        assert len(output.to_tensor(mode="xywh")[1]) == 1

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("independent_mask", [False, True])
    def test_rigid_mask_override_dynamo(self, device, dtype, torch_optimizer, nested, independent_mask):
        image = torch.zeros(2, 1, 7, 7, device=device, dtype=dtype)
        image[:, 0, 3, 1] = 1
        points = image.new_tensor([[[1.0, 3.0]], [[1.0, 3.0]]])
        child = K.RandomAffine((0.0, 0.0), p=0.5)
        options = {DataKey.INPUT: {"batch_prob": torch.tensor([1.0, 0.0]), "angle": image.new_tensor([90.0, -90.0])}}
        if independent_mask:
            options[DataKey.MASK] = {"batch_prob": torch.tensor([0.0, 1.0]), "save_kwargs": True}
        seq = K.AugmentationSequential(
            K.ImageSequential(child) if nested else child,
            data_keys=["input", "mask", "keypoints"],
            extra_args=options,
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"].fill_(1.0)
        expected = seq(image, image.clone(), points, params=params)
        leaf["batch_prob"] = torch.ones(2)
        compiled = torch_optimizer(seq, fullgraph=True)
        result = compiled(image, image.clone(), points, params=params)
        for actual, target in zip(result, expected):
            self.assert_close(actual, target)
        assert result[0].flatten(1).argmax(-1).tolist() == [10, 22]
        assert result[1].flatten(1).argmax(-1).tolist() == ([22, 38] if independent_mask else [10, 22])
        assert leaf["angle"].tolist() == [0.0, 0.0]
        assert leaf["batch_prob"].tolist() == ([0.0, 1.0] if independent_mask else [1.0, 1.0])

    @pytest.mark.parametrize("nested", [False, True])
    def test_tps_realized_canvas_dynamo(self, device, dtype, torch_optimizer, nested):
        image = torch.zeros(1, 1, 10, 14, device=device, dtype=dtype)
        image[0, 0, 5, 7] = 1
        points = image.new_tensor([[[7.0, 5.0]]])
        pad, tps = K.PadTo((12, 16)), K.RandomThinPlateSpline(scale=0.0, p=1)
        children = (K.ImageSequential(pad, tps),) if nested else (pad, tps)
        seq = K.AugmentationSequential(
            *children, data_keys=["input", "keypoints"], extra_args={DataKey.INPUT: {"size": (20, 24)}}
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[1].data if nested else params[1].data
        leaf["dst"] = leaf["src"] + leaf["src"].new_tensor([6 / 24, -4 / 20])
        original_frame = leaf["forward_input_shape"].clone()
        expected = seq(image, points, params=params)
        leaf["forward_input_shape"] = original_frame
        compiled = torch_optimizer(seq, fullgraph=True)
        output, moved = compiled(image, points, params=params)
        self.assert_close(output, expected[0])
        self.assert_close(moved, expected[1])
        self.assert_close(moved, points.new_tensor([[[10.0, 3.0]]]), atol=1e-3, rtol=0)
        assert leaf["forward_input_shape"].tolist() == [1, 1, 20, 24]

    def test_tps_annotations_dynamo(self, device, dtype, torch_optimizer):
        image = torch.zeros(2, 1, 9, 11, device=device, dtype=dtype)
        keypoints = image.new_tensor([[[5, 4]], [[4, 3]]])
        boxes = image.new_tensor([[[3, 2, 5, 4]], [[2, 1, 4, 4]]])
        child = K.RandomThinPlateSpline(scale=0, p=0.5)
        dst = child.forward_parameters(image.shape)["src"] + torch.tensor([0.25, -0.1])
        seq = K.AugmentationSequential(
            K.ImageSequential(child),
            data_keys=["input", "keypoints", "bbox_xywh"],
            extra_args={DataKey.INPUT: {"align_corners": True, "dst": dst}},
        )
        params = seq.forward_parameters(image.shape)
        compiled = torch_optimizer(seq, fullgraph=True)
        for gate in ([1.0, 0.0], [0.0, 1.0]):
            params[0].data[0].data["batch_prob"] = torch.tensor(gate)
            expected = seq(image, keypoints, boxes, params=params)
            actual = compiled(image, keypoints, boxes, params=params)
            for result, reference in zip(actual, expected):
                self.assert_close(result, reference)

    def test_tps_identity_keeps_box_extent_on_singleton_axis(self, device, dtype):
        image = torch.ones(1, 1, 1, 9, device=device, dtype=dtype)
        box = image.new_tensor([[[2, 0, 4, 1]]])
        seq = K.AugmentationSequential(
            K.RandomThinPlateSpline(scale=0, align_corners=True, p=1), data_keys=["input", "bbox_xywh"]
        )
        output, moved = seq(image, box)
        self.assert_close(output, image)
        self.assert_close(moved, box)

    @pytest.mark.parametrize("kind", ["elastic", "fisheye", "grid_distortion", "tps"])
    def test_convention_dense_shape_and_matrix_interface(self, device, dtype, kind):
        aug = {
            "elastic": lambda: K.RandomElasticTransform(kernel_size=(3, 3), p=1),
            "fisheye": lambda: K.RandomFisheye(
                torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0]), p=1
            ),
            "grid_distortion": lambda: K.RandomGridDistortion(p=1),
            "tps": lambda: K.RandomThinPlateSpline(scale=0, p=1),
        }[kind]()
        image = torch.ones(2, 1, 5, 7, device=device, dtype=dtype)
        output = aug(image)
        assert output.shape == image.shape
        if kind == "tps":
            assert torch.isfinite(output).all()
        assert not hasattr(aug, "transform_matrix")
        assert not hasattr(aug, "inverse")


class TestThinPlateSplineHalfPrecision(BaseTester):
    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="compares the half-precision image with float32")
    def test_tps_half_image_follows_the_sampled_controls(self, device, dtype):
        # TPS promotes the half image to float32 before sampling, so this regression runs even where
        # native half-precision bilinear grid sampling is unavailable (for example CPU torch 2.5.1).
        torch.manual_seed(0)
        image = torch.rand(4, 1, 256, 256, device=device)
        aug = K.RandomThinPlateSpline(p=1)
        params = aug.forward_parameters(image.shape)
        half = aug(image.to(dtype), params=params)
        assert half.dtype == dtype
        assert (half.float() - aug(image, params=params)).abs().mean() < 2e-3

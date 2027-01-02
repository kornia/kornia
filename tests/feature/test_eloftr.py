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

from kornia.core.exceptions import BaseError
from kornia.feature import EfficientLoFTR
from kornia.feature.efficient_loftr.backbone.repvgg import RepVGGBlock
from kornia.feature.efficient_loftr.efficient_loftr import default_cfg, reparameter
from kornia.feature.efficient_loftr.eloftr_module.fine_preprocess import FinePreprocess
from kornia.feature.efficient_loftr.utils.fine_matching import FineMatching

from testing.base import BaseTester
from testing.reference_data import load_reference_data


class TestELoFTR(BaseTester):
    @pytest.mark.parametrize(("row", "col"), [(0, 0), (0, 3), (4, 0), (3, 5), (7, 7)])
    def test_fine_refinement_uses_padded_window(self, device, dtype, row, col):
        width = 8
        padded = width + 2
        feat0 = torch.zeros(1, width**2, 64, device=device, dtype=dtype)
        feat1 = torch.zeros(1, padded**2, 64, device=device, dtype=dtype)
        feat0[0, 0, 0] = feat1[0, (row + 1) * padded + col + 1, 0] = 10
        feat0[0, 0, -1] = 1
        # Put the strong refinement score one pixel right and up from the selected center.
        feat1[0, row * padded + col + 2, -1] = 1000
        # At a top or left boundary, a still stronger, unrelated score must never wrap into the window.
        if row == 0:
            feat1[0, (padded - 1) * padded + col, -1] = 2000
        if col == 0:
            feat1[0, row * padded + padded - 1, -1] = 2000
        data = {
            "bs": 1,
            "hw0_i": (64, 64),
            "hw0_f": (64, 64),
            "mconf": feat0.new_ones(1),
            "b_ids": torch.zeros(1, device=device, dtype=torch.long),
            "mkpts0_c": feat0.new_full((1, 2), 32),
            "mkpts1_c": feat0.new_full((1, 2), 32),
        }
        FineMatching(default_cfg).eval()(feat0, feat1, data)
        expected = data["mkpts1_f"].new_tensor([[29.5 + col, 27.5 + row]])
        self.assert_close(data["mkpts1_f"], expected)

    def test_matched_windows_at_image_edges(self, device, dtype, monkeypatch):
        # A 2 x 3 coarse grid. The right window includes an extra pixel on each side, zero outside the image.
        layer = FinePreprocess(default_cfg)
        fine = torch.arange(4 * 16 * 24, device=device).reshape(4, 1, 16, 24).to(dtype).requires_grad_()
        monkeypatch.setattr(layer, "inter_fpn", lambda *args: fine)
        coarse = torch.zeros(2, 6, 1, device=device, dtype=dtype)
        data = {
            "hw0_i": (16, 24),
            "hw1_i": (16, 24),
            "hw0_c": (2, 3),
            "hw0_f": (16, 24),
            "feats_x1": None,
            "feats_x2": None,
            "b_ids": torch.tensor([1, 0, 1], device=device),
            "i_ids": torch.tensor([0, 5, 1], device=device),
            "j_ids": torch.tensor([5, 0, 4], device=device),
        }
        left, right = layer(coarse, coarse, data)
        expected_left = torch.stack([fine[1, 0, :8, :8], fine[0, 0, 8:, 16:], fine[1, 0, :8, 8:16]])
        padded = torch.nn.functional.pad(fine[:, 0], (1, 1, 1, 1))
        expected_right = torch.stack([padded[3, 8:, 16:], padded[2, :10, :10], padded[3, 8:, 8:18]])
        self.assert_close(left, expected_left.reshape(3, 64, 1), rtol=0, atol=0)
        self.assert_close(right, expected_right.reshape(3, 100, 1), rtol=0, atol=0)
        # The two overlapping windows in batch item 1 both contribute at the shared edge.
        (grad,) = torch.autograd.grad(right.sum(), fine)
        self.assert_close(grad[3, 0, 7:, 15:17], torch.full((9, 2), 2.0, device=device, dtype=dtype))

    @pytest.mark.parametrize("prefixed", [False, True])
    @pytest.mark.parametrize("assign", [False, True])
    @pytest.mark.parametrize("fused", [False, True])
    def test_checkpoint_can_be_reused(self, device, dtype, prefixed, assign, fused):
        parent = torch.nn.Module()
        parent.matcher = EfficientLoFTR(None).to(device, dtype)
        if fused:
            reparameter(parent.matcher)
        source = parent if prefixed else parent.matcher
        state = source.state_dict()
        entries = tuple(state.items())
        expected = dict(entries)
        metadata = copy.deepcopy(state._metadata)

        restored = EfficientLoFTR(None).to(device, dtype)
        restored.load_state_dict(state, assign=assign)
        for name, value in restored.state_dict().items():
            key = f"matcher.{name}" if prefixed else name
            self.assert_close(value, expected[key], rtol=0, atol=0)
            if assign:
                assert value.data_ptr() == expected[key].data_ptr()
        assert tuple(state) == tuple(key for key, _ in entries)
        assert all(state[key] is value for key, value in entries)
        assert state._metadata == metadata
        source.load_state_dict(state)

    @pytest.mark.parametrize("strict", [False, True])
    def test_failed_checkpoint_load_preserves_mapping(self, device, dtype, strict):
        state = {
            f"matcher.{name}": value for name, value in EfficientLoFTR(None).to(device, dtype).state_dict().items()
        }
        del state["matcher.backbone.layer0.rbr_dense.conv.weight"]
        entries = tuple(state.items())
        restored = EfficientLoFTR(None).to(device, dtype)
        if strict:
            with pytest.raises(RuntimeError, match=r"backbone\.layer0\.rbr_dense\.conv\.weight"):
                restored.load_state_dict(state)
        else:
            result = restored.load_state_dict(state, strict=False)
            assert result.missing_keys == ["backbone.layer0.rbr_dense.conv.weight"]
            assert result.unexpected_keys == []
        assert tuple(state) == tuple(key for key, _ in entries)
        assert all(state[key] is value for key, value in entries)

    @pytest.mark.parametrize("legacy", [False, True])
    def test_checkpoint_batchnorm_version(self, device, dtype, legacy):
        parent = torch.nn.Module()
        parent.matcher = EfficientLoFTR(None).to(device, dtype)
        state = parent.state_dict()
        assert state._metadata["matcher.backbone.layer0.rbr_dense.bn"]["version"] == 2
        del state["matcher.backbone.layer0.rbr_dense.bn.num_batches_tracked"]
        if legacy:
            state = dict(state)
        restored = EfficientLoFTR(None).to(device, dtype)
        if legacy:
            restored.load_state_dict(state)
        else:
            with pytest.raises(RuntimeError, match=r"backbone\.layer0\.rbr_dense\.bn\.num_batches_tracked"):
                restored.load_state_dict(state)

    @pytest.mark.parametrize("shape1", [(64, 88), (56, 96)])
    def test_image_sides_must_be_divisible_by_32(self, device, dtype, shape1):
        # The coarse features are 1/8 of the image, and the attention aggregates 4x4 of them: 88 and 56 are multiples
        # of 8 but not of 32.
        eloftr = EfficientLoFTR(pretrained=None).to(device, dtype).eval()
        image0 = torch.rand(1, 1, 64, 96, device=device, dtype=dtype)
        image1 = torch.rand(1, 1, *shape1, device=device, dtype=dtype)
        with torch.no_grad():
            eloftr({"image0": image0, "image1": image0})
            with pytest.raises(BaseError, match="divisible by 32"):
                eloftr({"image0": image0, "image1": image1})

    def test_pretrained_is_the_first_argument(self):
        # As for LoFTR: EfficientLoFTR(None) builds the model without weights, so its RepVGG blocks stay unfused.
        eloftr = EfficientLoFTR(None)
        assert any(".rbr_dense." in name for name in eloftr.state_dict())

    @pytest.mark.parametrize("names", [("mask0",), ("mask1",), ("mask0", "mask1")])
    def test_masks_are_not_supported(self, device, dtype, names):
        eloftr = EfficientLoFTR(pretrained=None).to(device, dtype).eval()
        image = torch.rand(1, 1, 64, 96, device=device, dtype=dtype)
        data = {"image0": image, "image1": image, **{name: torch.ones(1, 64, 96, device=device) for name in names}}
        with torch.no_grad(), pytest.raises(ValueError, match="does not support"):
            eloftr(data)

    @pytest.mark.applies_to(dtypes=("float32",), reason="the autocast choice does not depend on the dtype")
    @pytest.mark.parametrize("mp", [False, True])
    def test_fine_matching_autocasts_only_with_mp(self, device, dtype, mp, monkeypatch):
        # Upstream autocasts the fine-level matching on CUDA with every config; here only with `half` or `mp`. The spy
        # records what each autocast asks for and runs it disabled, so the test means the same on every device.
        requested = []
        autocast = torch.autocast

        def spy(*args, **kwargs):
            requested.append(kwargs["enabled"])
            return autocast(*args, **{**kwargs, "enabled": False})

        monkeypatch.setattr(torch, "autocast", spy)
        config = copy.deepcopy(default_cfg)
        config["mp"] = mp
        torch.manual_seed(0)
        eloftr = EfficientLoFTR(config=config, pretrained=None).to(device, dtype).eval()
        image = torch.rand(1, 1, 64, 96, device=device, dtype=dtype)
        with torch.no_grad():
            out = eloftr({"image0": image, "image1": image})
        assert len(out["keypoints0"]) > 0  # the fine-level matching ran
        assert any(requested) == mp

    @pytest.mark.parametrize("frozen", [False, True])
    @pytest.mark.parametrize("fused", [False, True])
    def test_state_dict_round_trip(self, device, dtype, fused, frozen):
        # A pretrained model is fused, so its state_dict has rbr_reparam where a model built without weights has the
        # branches; loading either into a model built without weights must work, and keep it frozen or trainable.
        torch.manual_seed(0)
        source = EfficientLoFTR(pretrained=None).to(device, dtype).eval()
        if fused:
            reparameter(source)
        restored = EfficientLoFTR(pretrained=None).to(device, dtype).eval().requires_grad_(not frozen)
        restored.load_state_dict(source.state_dict())
        assert {parameter.requires_grad for parameter in restored.parameters()} == {not frozen}
        image = torch.rand(1, 1, 64, 96, device=device, dtype=dtype)
        with torch.no_grad():
            expected, actual = source({"image0": image, "image1": image}), restored({"image0": image, "image1": image})
        for name in expected:
            self.assert_close(actual[name], expected[name], rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_coarse_attention_with_a_region_cropped_on_both_axes(self, device, dtype, batch_size):
        # A valid top-left 4x4 region of an 8x8 coarse grid: padding it back on one axis at a time used to crash.
        torch.manual_seed(0)
        eloftr = EfficientLoFTR(pretrained=None).to(device, dtype).eval()
        feat = torch.rand(batch_size, 256, 8, 8, device=device, dtype=dtype)
        mask = torch.zeros(batch_size, 8, 8, dtype=torch.bool, device=device)
        mask[:, :4, :4] = True
        with torch.no_grad():
            feat0, feat1 = eloftr.loftr_coarse(feat, feat, mask, mask)
        assert feat0.shape == feat1.shape == feat.shape
        if batch_size == 1:  # a single image is cropped to its valid region and padded back with zeros
            assert not feat0[..., 4:, :].any()
            assert not feat0[..., :4, 4:].any()

    @pytest.mark.parametrize("identity", [False, True])
    def test_repvgg_fusion_keeps_the_device_and_dtype(self, device, dtype, identity):
        # The fused convolution used to get a float32 CPU zero for a missing branch, and an identity kernel cached in
        # the device and dtype of its first use: here a float64 CPU one, from before the block was converted.
        torch.manual_seed(0)
        in_channels, stride = (8, 1) if identity else (4, 2)
        block = RepVGGBlock(in_channels, 8, kernel_size=3, stride=stride, padding=1).eval()
        with torch.no_grad():
            for norm in block.modules():
                if isinstance(norm, torch.nn.BatchNorm2d):
                    norm.running_mean.uniform_(-0.5, 0.5)
                    norm.running_var.uniform_(0.5, 2.0)
            block.double().get_equivalent_kernel_bias()
        block = block.to(device, dtype)
        x = torch.rand(1, in_channels, 16, 16, device=device, dtype=dtype)
        with torch.no_grad():
            expected = block(x)
            block.switch_to_deploy()
            actual = block(x)
        assert block.rbr_reparam.weight.dtype == block.rbr_reparam.bias.dtype == dtype
        # The fused convolution rounds once where the branches round three times: in half precision that moves the
        # outputs by up to two units in the last place, while both stay as close to a float64 run.
        self.assert_close(actual, expected, low_tolerance=dtype in (torch.float16, torch.bfloat16))

    @pytest.mark.slow
    def test_pretrained_outdoor_smoke(self, device, dtype):
        eloftr = EfficientLoFTR().to(device, dtype)
        assert eloftr is not None

    @pytest.mark.slow
    @pytest.mark.applies_to(dtypes=("float32",), reason="the reference matches were computed in float32")
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    def test_matches_the_upstream_reference(self, device, dtype, data):
        # Upstream EfficientLoFTR at ffd4a4644 on this pair cropped to 448x576, written by
        # tests/feature/generate_eloftr_reference.py. The CPU matches it to float32 rounding: bitwise with torch 2.14,
        # within one unit in the last place with 2.15.
        expected = load_reference_data("eloftr_outdoor")
        images = {name: data[name][..., :448, :576].to(device, dtype) for name in ("image0", "image1")}
        eloftr = EfficientLoFTR().to(device, dtype).eval()
        reference_keypoints1 = []

        def reference_refinement(matcher, args, _output):
            # Compute the image-1 refinement independently by sliding a 3x3 window over the padded features.
            # The positions of these windows form a W x W grid, so idx_r addresses them without a coordinate shift.
            left, right, matches = args
            left_ids = matches["idx_l"].flatten()
            right_ids = matches["idx_r"].flatten()
            width = matcher.W
            channels = matcher.local_regress_slicedim
            batch_ids = torch.arange(right_ids.numel(), device=right.device)
            windows = right[..., -channels:].reshape(-1, width + 2, width + 2, channels)
            windows = windows.unfold(1, 3, 1).unfold(2, 3, 1)
            patches = windows[batch_ids, right_ids // width, right_ids % width]
            query = left[batch_ids, left_ids, -channels:]
            logits = (query[..., None, None] * patches).sum(dim=1)
            logits = logits / (channels**0.5 * matcher.local_regress_temperature)
            probs = logits.flatten(1).softmax(dim=1).reshape(-1, 3, 3)
            dx = (probs[:, :, 2] - probs[:, :, 0]).sum(dim=1)
            dy = (probs[:, 2, :] - probs[:, 0, :]).sum(dim=1)
            reference_keypoints1.append(matches["mkpts1_c"] + torch.stack((dx, dy), dim=1) * matcher.scale)

        handle = eloftr.fine_matching.register_forward_hook(reference_refinement)
        try:
            with torch.no_grad():
                out = eloftr(images)
        finally:
            handle.remove()

        self.assert_close(out["keypoints0"], expected["keypoints0"].to(device))
        # The stored image-1 points use the upstream indexing bug. Compare the corrected coordinates to the
        # sliding-window calculation above on the same images and pretrained weights.
        (corrected_keypoints1,) = reference_keypoints1
        self.assert_close(out["keypoints1"], corrected_keypoints1, rtol=0.0, atol=1e-4)
        # MPS differs from the CPU reference by up to 1.7e-5 in the confidences, above the float32 default atol of 1e-5.
        self.assert_close(out["confidence"], expected["confidence"].to(device), rtol=0.0, atol=1e-4)

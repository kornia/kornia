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
import math
import sys

import pytest
import torch
import torch.nn.functional as F

from kornia.feature import LoFTR
from kornia.feature.efficient_loftr.utils.coarse_matching import CoarseMatching as EfficientCoarseMatching
from kornia.feature.loftr import loftr as loftr_module
from kornia.feature.loftr.backbone import ResNetFPN_8_2
from kornia.feature.loftr.loftr import default_cfg
from kornia.feature.loftr.loftr_module import FinePreprocess
from kornia.feature.loftr.loftr_module.linear_attention import LinearAttention
from kornia.feature.loftr.loftr_module.transformer import LoFTREncoderLayer
from kornia.feature.loftr.utils.coarse_matching import CoarseMatching
from kornia.feature.loftr.utils.fine_matching import FineMatching
from kornia.feature.loftr.utils.position_encoding import PositionEncodingSine
from kornia.geometry import resize, transform_points, warp_perspective

from testing.base import BaseTester, requires_torchscript
from testing.casts import dict_to


def _loftr_matching_every_cell(device, dtype):
    """Randomly initialised LoFTR with no confidence threshold and no border removal: every mutual nearest cell
    is a match, so the keypoints show the coarse grid of the whole image."""
    cfg = copy.deepcopy(default_cfg)
    cfg["match_coarse"]["thr"] = 0.0
    cfg["match_coarse"]["border_rm"] = 0
    torch.manual_seed(0)
    return LoFTR(pretrained=None, config=cfg).to(device, dtype).eval()


class TestLoFTR(BaseTester):
    @pytest.mark.slow
    @pytest.mark.skipif(sys.platform == "win32", reason="this test takes so much memory in the CI with Windows")
    @pytest.mark.parametrize("data", ["loftr_fund"], indirect=True)
    def test_pretrained_indoor(self, device, dtype, data):
        if device.type == "cuda":
            # The stored expectations were generated on CPU. The CUDA matcher
            # selects a different set of correspondences (~37% of coordinates
            # differ, and the match count itself changes), so this comparison
            # cannot hold on CUDA until the expectations are regenerated
            # per-device. See https://github.com/kornia/kornia/issues/4092.
            pytest.skip("stored keypoint expectations are CPU-specific")
        loftr = LoFTR("indoor").to(device, dtype)
        data_dev = dict_to(data, device, dtype)
        with torch.no_grad():
            out = loftr(data_dev)
        self.assert_close(out["keypoints0"], data_dev["loftr_indoor_tentatives0"])
        self.assert_close(out["keypoints1"], data_dev["loftr_indoor_tentatives1"])

    @pytest.mark.slow
    @pytest.mark.skipif(sys.platform == "win32", reason="this test takes so much memory in the CI with Windows")
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    def test_pretrained_outdoor(self, device, dtype, data):
        if device.type == "cuda":
            # The stored expectations were generated on CPU. The CUDA matcher
            # selects a different set of correspondences (~37% of coordinates
            # differ, and the match count itself changes), so this comparison
            # cannot hold on CUDA until the expectations are regenerated
            # per-device. See https://github.com/kornia/kornia/issues/4092.
            pytest.skip("stored keypoint expectations are CPU-specific")
        loftr = LoFTR("outdoor").to(device, dtype)
        data_dev = dict_to(data, device, dtype)
        with torch.no_grad():
            out = loftr(data_dev)
        # image0 is 450 x 600; 450 is not a multiple of 8, and its 57 coarse rows sit 8 px apart. The stored
        # tentatives place coarse cell (x, y) at 450 / 57 * (x, y), so they give the matched cells, not the pixels.
        cells0 = torch.round(data_dev["loftr_outdoor_tentatives0"] * 57 / 450)
        self.assert_close(out["keypoints0"], 8 * cells0, rtol=0.0, atol=0.0)
        # keypoints1 follow the ground-truth homography of the pair (pixel-centre frame: subtract 0.5)
        kpts0, kpts1 = out["keypoints0"].cpu().double() - 0.5, out["keypoints1"].cpu().double() - 0.5
        err = (transform_points(data["H_gt"].cpu().double()[None], kpts0[None])[0] - kpts1).norm(dim=-1)
        assert (err < 3).double().mean() > 0.85, err
        assert err.median() < 1.5, err

    def test_masked_cells_do_not_match_5740(self, device):
        """The whole-module view of #5740: with the same coarse cells masked on both sides,
        no returned keypoint may sit in the masked region, for any ``thr``."""
        cfg = copy.deepcopy(default_cfg)
        cfg["match_coarse"]["thr"] = 0.0
        cfg["match_coarse"]["border_rm"] = 0
        gen = torch.Generator(device=device).manual_seed(3)
        patches = torch.rand(1, 1, 64, 64, device=device, generator=gen)
        loftr = LoFTR(pretrained=None, config=cfg).to(device).eval()
        mask = torch.ones(1, 64, 64, device=device)
        mask[..., :16] = 0  # the left quarter of both images is padding
        with torch.no_grad():
            out = loftr({"image0": patches, "image1": patches, "mask0": mask, "mask1": mask})
        kp0, kp1 = out["keypoints0"], out["keypoints1"]
        assert len(kp0) > 0
        # The masked cells are the coarse columns 0 and 1 (pixel x < 16, centers 0 and 8). Before
        # the fix, masked-cell pairs put keypoints at those centers, and the fine level refined
        # them to x in [0, 4] or below 0. A fine refinement of a valid coarse cell (column 2,
        # center 16) can legitimately move a few pixels into the masked band, so the assertion
        # covers the masked cell centres with the fine half-window to spare.
        assert (kp0[:, 0] < 12).sum().item() == 0
        assert (kp1[:, 0] < 12).sum().item() == 0

    @pytest.mark.slow
    @pytest.mark.skipif(sys.platform == "win32", reason="this test takes so much memory in the CI with Windows")
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    def test_pretrained_outdoor_images_of_different_sizes_5728(self, device, dtype, data):
        # image0 is a 325 x 403 crop of the pair's first image, image1 that crop warped by a known homography (8 degree
        # rotation and 0.9 scale about (200, 160)) into 339 x 401. No side is a multiple of 8 and the two sizes
        # differ, so each image's FPN crops to its own skip sizes.
        loftr = LoFTR("outdoor").to(device, dtype)
        image0 = data["image0"][..., 60:385, 100:503].to(device, dtype)
        c, s = 0.9 * math.cos(math.radians(8.0)), 0.9 * math.sin(math.radians(8.0))
        shift = torch.tensor([[1.0, 0.0, -200.0], [0.0, 1.0, -160.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
        rot = torch.tensor([[c, -s, 2.0], [s, c, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
        homography = torch.linalg.inv(shift) @ rot @ shift  # pixel-centre frame
        image1 = warp_perspective(image0, homography[None].to(device, dtype), (339, 401), align_corners=True)
        with torch.no_grad():
            out = loftr({"image0": image0, "image1": image1})
        kpts0, kpts1 = out["keypoints0"].cpu().double() - 0.5, out["keypoints1"].cpu().double() - 0.5
        err = (transform_points(homography[None], kpts0[None])[0] - kpts1).norm(dim=-1)
        assert kpts0.shape[0] > 1000
        assert (err < 1).double().mean() > 0.99, err
        assert err.median() < 0.3, err

    @pytest.mark.parametrize("hw1", [(100, 67), (93, 86)])
    def test_keypoints0_on_the_8px_grid_for_any_size_5728(self, device, dtype, hw1):
        # Coarse cell (x, y) sits on pixel (8x, 8y) whatever the image size: the backbone's stride-2 stages have
        # centred kernels and the map sizes are rounded up. H0 = 100 has 13 coarse rows, so 100 / 13 = 7.69 is not
        # the stride. hw1 = (100, 67) runs both images through the backbone together, (93, 86) one by one.
        model = _loftr_matching_every_cell(device, dtype)
        h0, w0 = 100, 67
        image0 = torch.rand(1, 1, h0, w0).to(device, dtype)
        image1 = torch.rand(1, 1, *hw1).to(device, dtype)
        with torch.no_grad():
            kpts0 = model({"image0": image0, "image1": image1})["keypoints0"]
        assert kpts0.shape[0] > 10
        self.assert_close(kpts0, 8 * torch.round(kpts0 / 8), rtol=0.0, atol=0.0)
        # the last coarse column and row are cells 8 and 12, on pixels 64 and 96; the matches reach far into both
        assert kpts0.min() >= 0
        assert kpts0[:, 0].max() <= 8 * 8
        assert kpts0[:, 1].max() <= 8 * 12
        assert kpts0[:, 0].max() >= 8 * 5
        assert kpts0[:, 1].max() >= 8 * 9

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="half-precision rule")
    def test_half_model_returns_float32_keypoints(self, device, dtype):
        # R4: bfloat16 keypoints resolve 2 px for x in [256, 512); the any-size slow test failed on that alone.
        model = _loftr_matching_every_cell(device, dtype)
        g = torch.Generator().manual_seed(0)
        image0 = torch.rand(1, 1, 300, 424, generator=g).to(device, dtype)
        image1 = torch.rand(1, 1, 296, 432, generator=g).to(device, dtype)
        with torch.no_grad():
            out = model({"image0": image0, "image1": image1})
        assert out["keypoints0"].dtype == torch.float32
        assert out["keypoints1"].dtype == torch.float32
        assert out["confidence"].dtype == dtype
        far = out["keypoints1"][out["keypoints1"][:, 0] > 256, 0]
        assert (far % 2 != 0).any()  # sub-2-px positions exist past 256, which bfloat16 cannot hold

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="half-precision rule")
    def test_position_encoding_growth_preserves_half_dtype(self, device, dtype):
        position_encoding = PositionEncodingSine(4, max_shape=(2, 2)).to(device, dtype)
        features = torch.zeros(1, 4, 3, 3, device=device, dtype=dtype)

        encoded = position_encoding(features)

        assert position_encoding.pe.dtype == dtype
        assert encoded.dtype == dtype
        layer = LoFTREncoderLayer(4, 1).to(device, dtype).eval()
        with torch.no_grad():
            layer(encoded.flatten(2).transpose(1, 2), encoded.flatten(2).transpose(1, 2))

    def test_mask_is_read_at_the_coarse_cell_pixels_5728(self, device, dtype):
        # A coarse cell takes the mask value of the pixel it sits on, (8x, 8y). The masks are 1 only on those pixels
        # (image0: on the ones with y < 64 and x < 40, so coarse rows 0..7 and columns 0..4), so every such cell is
        # valid, while sampling the mask at (x, y) * size / coarse size would hit a 0 everywhere but at (0, 0).
        model = _loftr_matching_every_cell(device, dtype)
        h0, w0 = 100, 67
        image0 = torch.rand(1, 1, h0, w0).to(device, dtype)
        image1 = torch.rand(1, 1, 93, 86).to(device, dtype)
        mask0 = torch.zeros(1, h0, w0, device=device, dtype=dtype)
        mask0[:, :64:8, :40:8] = 1
        mask1 = torch.zeros(1, 93, 86, device=device, dtype=dtype)
        mask1[:, ::8, ::8] = 1
        with torch.no_grad():
            kpts0 = model({"image0": image0, "image1": image1, "mask0": mask0, "mask1": mask1})["keypoints0"]
        assert kpts0.shape[0] > 5
        self.assert_close(kpts0, 8 * torch.round(kpts0 / 8), rtol=0.0, atol=0.0)
        assert kpts0[:, 0].max() <= 32
        assert kpts0[:, 1].max() <= 56
        assert kpts0[:, 1].max() >= 8 * 4

    @pytest.mark.parametrize("masked", [False, True])
    def test_precomputed_features_give_the_same_matches(self, device, dtype, masked):
        # Images of different sizes run through the backbone one by one either way, so matching precomputed
        # features gives bitwise the same output, on either side and on both.
        model = _loftr_matching_every_cell(device, dtype)
        gen = torch.Generator().manual_seed(3)
        image0 = torch.rand(1, 1, 100, 67, generator=gen).to(device, dtype)
        image1 = torch.rand(1, 1, 93, 86, generator=gen).to(device, dtype)
        masks = {}
        if masked:
            masks = {
                "mask0": torch.ones(1, 100, 67, device=device, dtype=dtype),
                "mask1": torch.ones(1, 93, 86, device=device, dtype=dtype),
            }
            masks["mask0"][:, 72:], masks["mask1"][:, :, 64:] = 0, 0
        with torch.no_grad():
            expected = model({"image0": image0, "image1": image1, **masks})
            features0, features1 = model.extract_features(image0), model.extract_features(image1)
            outputs = [
                model({"features0": features0, "features1": features1, **masks}),
                model({"features0": features0, "image1": image1, **masks}),
                model({"image0": image0, "features1": features1, **masks}),
            ]
        assert expected["keypoints0"].shape[0] >= 5  # the masks leave 10
        for out in outputs:
            assert out.keys() == expected.keys()
            for key, value in expected.items():
                self.assert_close(out[key], value, rtol=0.0, atol=0.0)

    def test_extract_features_shapes_and_batching(self, device, dtype):
        model = _loftr_matching_every_cell(device, dtype)
        images = torch.rand(2, 1, 100, 67).to(device, dtype)
        # cuDNN's default TF32 convolutions round differently for each batch size (up to ~1e-3), so compare in fp32
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, allow_tf32=False):
            batched = model.extract_features(images)
            single = model.extract_features(images[1:])
        assert batched["coarse"].shape == (2, 256, 13, 9)
        assert batched["fine"].shape == (2, 128, 50, 34)
        # a batch of images gives each image's features (up to the backend's choice of kernel for the batch size).
        # CUDA half convolutions accumulate in an order that depends on the batch size, so batched and single
        # features differ by up to about eps times the largest feature (0.003 in float16, 0.03 in bfloat16), less
        # than half features differ from float32 ones (0.006 and 0.05); CPU gives the same features for both.
        low_tolerance = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
        self.assert_close(batched["coarse"][1:], single["coarse"], low_tolerance=low_tolerance)
        self.assert_close(batched["fine"][1:], single["fine"], low_tolerance=low_tolerance)

    def test_inputs_are_validated(self, device, dtype):
        model = _loftr_matching_every_cell(device, dtype)
        image = torch.rand(1, 1, 64, 64).to(device, dtype)
        with torch.no_grad():
            features = model.extract_features(image)
            with pytest.raises(ValueError, match="exactly one of `image0` and `features0`"):
                model({"image0": image, "features0": features, "image1": image})
            with pytest.raises(ValueError, match="exactly one of `image1` and `features1`"):
                model({"image0": image})

    # The check compares the two batch sizes, so their order matters only where two images of one size are split
    # from one backbone pass at the first image's batch size.
    @pytest.mark.parametrize(
        "input_keys, batch_sizes",
        [
            (("image0", "image1"), (1, 2)),
            (("image0", "image1"), (2, 1)),
            (("features0", "features1"), (1, 2)),
            (("image0", "features1"), (1, 2)),
            (("features0", "image1"), (1, 2)),
        ],
    )
    def test_mismatched_batch_sizes(self, device, dtype, input_keys, batch_sizes):
        model = _loftr_matching_every_cell(device, dtype)
        with torch.no_grad():
            data = {}
            for key, batch_size in zip(input_keys, batch_sizes):
                image = torch.rand(batch_size, 1, 64, 64, device=device, dtype=dtype)
                data[key] = model.extract_features(image) if key.startswith("features") else image
            with pytest.raises(ValueError, match="same batch size"):
                model(data)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        patches = torch.rand(1, 1, 32, 32, device=device, dtype=torch.float64)
        patches05 = resize(patches, (48, 48))
        loftr = LoFTR().to(patches.device, patches.dtype)

        def proxy_forward(x, y):
            return loftr.forward({"image0": x, "image1": y})["keypoints0"]

        self.gradcheck(proxy_forward, (patches, patches05), eps=1e-4, atol=1e-4)

    def test_empty_batch_6266(self, device, dtype):
        """An empty batch flattens the coarse maps without a -1 to infer and returns no matches."""
        loftr = _loftr_matching_every_cell(device, dtype)
        out = loftr(
            {
                "image0": torch.rand(0, 1, 64, 64, device=device, dtype=dtype),
                "image1": torch.rand(0, 1, 64, 64, device=device, dtype=dtype),
            }
        )
        assert out["keypoints0"].shape == (0, 2)
        assert out["keypoints1"].shape == (0, 2)
        assert out["confidence"].shape == (0,)
        assert out["batch_indexes"].shape == (0,)


class TestLoFTRStateDict(BaseTester):
    @pytest.mark.parametrize("prefixed", [False, True])
    @pytest.mark.parametrize("plain_dict", [False, True])
    @pytest.mark.parametrize("assign", [False, True])
    def test_load_state_dict_preserves_reusable_checkpoint(self, device, dtype, prefixed, plain_dict, assign):
        parent = torch.nn.Module()
        parent.matcher = LoFTR(None).to(device, dtype)
        source = parent if prefixed else parent.matcher
        state = source.state_dict()
        if plain_dict:
            state = dict(state)
        entries = tuple(state.items())
        metadata = copy.deepcopy(getattr(state, "_metadata", None))

        standalone = LoFTR(None).to(device, dtype)
        result = standalone.load_state_dict(state, assign=assign)
        assert result.missing_keys == []
        assert result.unexpected_keys == []
        expected = parent.matcher.state_dict()
        for name, value in standalone.state_dict().items():
            self.assert_close(value, expected[name], rtol=0, atol=0)
            if assign:
                key = f"matcher.{name}" if prefixed else name
                assert value.data_ptr() == state[key].data_ptr()
        assert standalone.training  # Loading a checkpoint does not change the caller's mode.

        assert tuple(state) == tuple(key for key, _ in entries)
        assert all(state[key] is value for key, value in entries)
        assert getattr(state, "_metadata", None) == metadata
        # The same checkpoint still restores the model that produced it, including its matcher prefix.
        source.load_state_dict(state)

    @pytest.mark.parametrize("strict", [False, True])
    @pytest.mark.parametrize("plain_dict", [False, True])
    def test_incomplete_state_dict_is_not_rewritten(self, device, dtype, strict, plain_dict):
        parent = torch.nn.Module()
        parent.matcher = LoFTR(None).to(device, dtype)
        state = parent.state_dict()
        if plain_dict:
            state = dict(state)
        del state["matcher.backbone.conv1.weight"]
        entries = tuple(state.items())
        metadata = copy.deepcopy(getattr(state, "_metadata", None))

        standalone = LoFTR(None).to(device, dtype)
        if strict:
            with pytest.raises(RuntimeError, match=r"backbone\.conv1\.weight"):
                standalone.load_state_dict(state)
        else:
            result = standalone.load_state_dict(state, strict=False)
            assert result.missing_keys == ["backbone.conv1.weight"]
            assert result.unexpected_keys == []

        assert tuple(state) == tuple(key for key, _ in entries)
        assert all(state[key] is value for key, value in entries)
        assert getattr(state, "_metadata", None) == metadata

    @pytest.mark.parametrize("prefixed", [False, True])
    @pytest.mark.parametrize("legacy", [False, True])
    def test_batchnorm_checkpoint_version_is_preserved(self, device, dtype, prefixed, legacy):
        parent = torch.nn.Module()
        parent.matcher = LoFTR(None).to(device, dtype)
        source = parent if prefixed else parent.matcher
        state = source.state_dict()
        prefix = "matcher." if prefixed else ""
        assert state._metadata[f"{prefix}backbone.bn1"]["version"] == 2
        del state[f"{prefix}backbone.bn1.num_batches_tracked"]
        if legacy:
            state = dict(state)  # Older BatchNorm checkpoints have no version or batch counter.
        entries = tuple(state.items())
        metadata = copy.deepcopy(getattr(state, "_metadata", None))

        if legacy:
            parent.matcher.load_state_dict(state)
        else:
            with pytest.raises(RuntimeError, match=r"backbone\.bn1\.num_batches_tracked"):
                parent.matcher.load_state_dict(state)

        assert tuple(state) == tuple(key for key, _ in entries)
        assert all(state[key] is value for key, value in entries)
        assert getattr(state, "_metadata", None) == metadata


class TestLoFTRConfigIsPerInstance(BaseTester):
    """Building a LoFTR must not write into ``default_cfg`` or into a caller-passed config."""

    @pytest.fixture
    def offline_pretrained(self, monkeypatch):
        """Let ``LoFTR(pretrained=name)`` run its config selection without downloading a checkpoint."""
        state = {"state_dict": LoFTR(None).state_dict()}
        monkeypatch.setattr(loftr_module, "load_state_dict_from_url", lambda *args, **kwargs: state)

    def test_indoor_new_leaves_default_cfg_untouched_5719(self, offline_pretrained):
        before = copy.deepcopy(default_cfg)
        LoFTR("indoor_new")
        assert default_cfg == before
        assert default_cfg["coarse"]["temp_bug_fix"] is False

    def test_indoor_new_uses_the_fixed_positional_encoding_5719(self, offline_pretrained):
        indoor_new = LoFTR("indoor_new")
        assert indoor_new.config["coarse"]["temp_bug_fix"] is True
        assert indoor_new.pos_encoding.temp_bug_fix is True
        assert not torch.allclose(indoor_new.pos_encoding.pe, LoFTR(None).pos_encoding.pe)

    def test_later_default_model_keeps_the_outdoor_positional_encoding_5719(self, offline_pretrained):
        expected_pe = LoFTR(None).pos_encoding.pe.clone()
        LoFTR("indoor_new")
        later = LoFTR(None)
        assert later.config["coarse"]["temp_bug_fix"] is False
        assert later.pos_encoding.temp_bug_fix is False
        self.assert_close(later.pos_encoding.pe, expected_pe)

    def test_caller_config_is_not_mutated_5719(self, offline_pretrained):
        config = copy.deepcopy(default_cfg)
        before = copy.deepcopy(config)
        model = LoFTR("indoor_new", config=config)
        assert config == before
        assert model.config is not config
        assert model.config["coarse"]["temp_bug_fix"] is True

    def test_instances_do_not_share_config_5719(self):
        a, b = LoFTR(None), LoFTR(None)
        assert a.config is not b.config
        assert a.config["coarse"] is not b.config["coarse"]
        assert a.config is not default_cfg


class TestCoarseMatching(BaseTester):
    """CoarseMatching.get_coarse_match's training-mode gt-padding branch
    (self.training=True) previously crashed unconditionally: zip() was
    called with 4 separate 2-element lists instead of 2 separate
    4-element lists, so `for x, y in zip(...)` tried to unpack each
    resulting 4-tuple into 2 variables and raised
    `ValueError: too many values to unpack (expected 2)` on every call.
    No existing test exercised this training-mode path at all.

    The grid is deliberately asymmetric (L=16, S=12) and the predictions
    deterministic (no RNG) so the pairing/ordering/count the fix changes
    -- not just "does it crash" or "is the dtype right" -- are pinned.
    Verified against 8 single-token mutations of the production fix
    (reverting the zip() shape, dropping the dtype fix, swapping the gt
    id lists, swapping the concat order, swapping which side is padding,
    flipping the zero-fill to ones, and disabling the branch entirely):
    all 8 are killed by this test, where the previous dtype-only
    assertions caught only 2 of the 8."""

    CFG = {
        "thr": 0.01,
        "border_rm": 0,
        "train_coarse_percent": 0.5,
        "train_pad_num_gt_min": 2,
        "match_type": "dual_softmax",
        "dsmax_temperature": 0.1,
    }
    H0C, W0C, H1C, W1C = 4, 4, 3, 4  # L=16, S=12 -- i/j ranges are distinguishable
    N_PRED, N_GT = 5, 20

    def _data(self, device):
        L, S = self.H0C * self.W0C, self.H1C * self.W1C
        return {
            "hw0_c": (self.H0C, self.W0C),
            "hw1_c": (self.H1C, self.W1C),
            "hw0_i": (self.H0C * 8, self.W0C * 8),
            "hw1_i": (self.H1C * 8, self.W1C * 8),
            "stride_c": 8,
            "spv_b_ids": torch.zeros(self.N_GT, dtype=torch.long, device=device),
            "spv_i_ids": torch.full((self.N_GT,), L - 1, dtype=torch.long, device=device),
            "spv_j_ids": torch.full((self.N_GT,), S - 1, dtype=torch.long, device=device),
        }

    def _conf(self, device, dtype):
        L, S = self.H0C * self.W0C, self.H1C * self.W1C
        conf = torch.zeros(1, L, S, device=device, dtype=dtype)
        for k in range(self.N_PRED):  # exactly N_PRED mutual-NN matches, no RNG
            conf[0, k, k] = 0.5 + 0.01 * k
        return conf

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_training_gt_padding(self, device, dtype):
        cm = CoarseMatching(self.CFG).to(device)
        cm.train()
        out = cm.get_coarse_match(self._conf(device, dtype), self._data(device))

        L, S = self.H0C * self.W0C, self.H1C * self.W1C
        n_train = int(max(L, S) * self.CFG["train_coarse_percent"])  # 8
        n_pad = max(n_train - self.N_PRED, self.CFG["train_pad_num_gt_min"])  # 3
        assert out["b_ids"].shape[0] == self.N_PRED + n_pad
        assert (out["b_ids"] == 0).all()
        assert (out["i_ids"] < L).all()
        assert (out["j_ids"] < S).all()
        assert out["i_ids"][: self.N_PRED].tolist() == list(range(self.N_PRED))
        assert out["j_ids"][: self.N_PRED].tolist() == list(range(self.N_PRED))
        assert (out["i_ids"][self.N_PRED :] == L - 1).all()
        assert (out["j_ids"][self.N_PRED :] == S - 1).all()
        assert not out["gt_mask"][: self.N_PRED].any()
        assert out["gt_mask"][self.N_PRED :].all()
        assert out["mconf"].numel() == self.N_PRED
        assert out["mconf"].dtype == dtype
        assert out["mkpts0_c"].shape == (self.N_PRED, 2)

    @pytest.mark.parametrize("thr", [0.0, -1.0])
    @pytest.mark.parametrize("mask0_on", [False, True])
    @pytest.mark.parametrize("mask1_on", [False, True])
    def test_masked_cell_pair_is_never_a_match_5740(self, device, mask0_on, mask1_on, thr):
        """A pair of masked coarse cells has the confidence 1 / (L * S): the row and the
        column of a fully masked cell are uniform under the two softmaxes, and all other
        entries are exactly 0, so the pair is also a mutual nearest neighbour. With ``thr``
        below 1 / (L * S) it was returned as a match, with keypoints in the padding of both
        images. One-sided masking is covered too: the confidence of any pair that involves a
        masked cell is 0. A negative ``thr`` must not admit those zero confidences either:
        ``get_coarse_match`` drops ``mconf == 0`` from the keypoints but not from ``b_ids``."""
        cfg = {
            "thr": thr,
            "border_rm": 0,
            "train_coarse_percent": 0.5,
            "train_pad_num_gt_min": 2,
            "match_type": "dual_softmax",
            "dsmax_temperature": 0.1,
        }
        gen = torch.Generator(device=device).manual_seed(0)
        feat0 = torch.randn(1, 12, 8, device=device, generator=gen)
        feat1 = torch.randn(1, 9, 8, device=device, generator=gen)
        mask0, mask1 = torch.ones(1, 12, device=device), torch.ones(1, 9, device=device)
        if mask0_on:
            mask0[0, 3] = 0
        if mask1_on:
            mask1[0, 4] = 0
        data = {
            "hw0_c": (3, 4),
            "hw1_c": (3, 3),
            "hw0_i": (24, 32),
            "hw1_i": (24, 24),
            "stride_c": 8,
        }
        cm = CoarseMatching(cfg).to(device)
        cm.eval()
        cm(feat0, feat1, data, mask_c0=mask0, mask_c1=mask1)
        pairs = set(zip(data["i_ids"].tolist(), data["j_ids"].tolist()))
        assert len(data["b_ids"]) == len(data["mconf"]) == len(data["mkpts0_c"])
        if mask0_on or mask1_on:
            # any pair that involves a masked cell has the confidence 0: one-sided masking
            # already achieved that through the -1e9 similarity fill (the softmax over the
            # masked row or column gives it no weight), both-sided masking is what needed the
            # explicit zero fill after the softmaxes
            assert (3, 4) not in pairs
            assert data["conf_matrix"][0, 3, 4].item() == 0.0
        else:
            # control: without any mask the pair keeps its normal confidence, the fix must not
            # suppress it (whether it is a mutual nearest neighbour depends on the RNG, so only
            # the confidence is asserted)
            assert data["conf_matrix"][0, 3, 4].item() > 0.0

    @pytest.mark.parametrize("masked_side", [0, 1])
    def test_independently_optional_coarse_masks_5768(self, device, masked_side):
        cfg = dict(self.CFG)
        cfg["thr"] = 0.0
        generator = torch.Generator(device=device).manual_seed(0)
        feat0 = torch.randn(1, 12, 8, device=device, generator=generator)
        feat1 = torch.randn(1, 9, 8, device=device, generator=generator)
        masked = torch.ones(1, 12 if masked_side == 0 else 9, device=device)
        masked[0, [0, 5, 7, 8, 11] if masked_side == 0 else [0, 3, 5]] = 0
        all_valid = torch.ones(1, 9 if masked_side == 0 else 12, device=device)

        def run(include_other_mask):
            masks = (
                (masked, all_valid if include_other_mask else None)
                if masked_side == 0
                else (all_valid if include_other_mask else None, masked)
            )
            data = {
                "hw0_c": (3, 4),
                "hw1_c": (3, 3),
                "hw0_i": (24, 32),
                "hw1_i": (24, 24),
                "stride_c": 8,
            }
            CoarseMatching(cfg).to(device).eval()(feat0, feat1, data, mask_c0=masks[0], mask_c1=masks[1])
            return data

        one_sided = run(False)
        explicit_valid = run(True)
        assert torch.equal(one_sided["conf_matrix"], explicit_valid["conf_matrix"])
        assert torch.equal(one_sided["i_ids"], explicit_valid["i_ids"])
        assert torch.equal(one_sided["j_ids"], explicit_valid["j_ids"])
        selected = one_sided["i_ids"] if masked_side == 0 else one_sided["j_ids"]
        assert selected.numel() > 0
        assert bool(masked[0, selected].all())

    @pytest.mark.parametrize("masked_side", [0, 1])
    def test_sinkhorn_applies_independently_optional_coarse_masks_5768(self, device, masked_side):
        cfg = dict(self.CFG)
        cfg["thr"] = 0.0
        cfg["sparse_spvs"] = False
        cm = CoarseMatching(cfg).to(device).eval()
        cm.match_type = "sinkhorn"
        cm.skh_prefilter = False
        cm.skh_iters = 1
        cm.bin_score = torch.nn.Parameter(torch.tensor(1.0, device=device))
        transport_inputs = []

        def fake_transport(scores, *_):
            transport_inputs.append(scores.detach().clone())
            return torch.zeros(scores.shape[0], scores.shape[1] + 1, scores.shape[2] + 1, device=device)

        cm.log_optimal_transport = fake_transport
        generator = torch.Generator(device=device).manual_seed(0)
        feat0 = torch.randn(1, 12, 8, device=device, generator=generator)
        feat1 = torch.randn(1, 9, 8, device=device, generator=generator)
        masked = torch.ones(1, 12 if masked_side == 0 else 9, device=device)
        masked[0, [0, 5]] = 0
        masks = (masked, None) if masked_side == 0 else (None, masked)
        data = {
            "hw0_c": (3, 4),
            "hw1_c": (3, 3),
            "hw0_i": (24, 32),
            "hw1_i": (24, 24),
            "stride_c": 8,
        }

        cm(feat0, feat1, data, mask_c0=masks[0], mask_c1=masks[1])
        invalid = ~masked.bool()[..., None] if masked_side == 0 else ~masked.bool()[:, None]
        invalid = invalid.expand_as(transport_inputs[0])
        assert bool((transport_inputs[0][invalid] == -1e9).all())
        assert bool((data["conf_matrix"][invalid] == 0).all())
        selected = data["i_ids"] if masked_side == 0 else data["j_ids"]
        assert selected.numel() > 0
        assert bool(masked[0, selected].all())

    @pytest.mark.parametrize(("mask0_on", "mask1_on"), [(True, False), (False, True), (True, True)])
    def test_masked_sinkhorn_training_backward_5768(self, device, mask0_on, mask1_on):
        """The zero fill after the transport must not write into the ``exp`` output, which autograd saves: an in-place
        fill made ``backward`` raise for every masked Sinkhorn training step."""
        cfg = dict(self.CFG)
        cfg["thr"] = 0.0
        cfg["sparse_spvs"] = False
        cm = CoarseMatching(cfg).to(device).train()
        cm.match_type = "sinkhorn"
        cm.skh_prefilter = False
        cm.skh_iters = 1
        cm.bin_score = torch.nn.Parameter(torch.tensor(1.0, device=device))
        # A differentiable stand-in for SuperGlue's log_optimal_transport (not shipped), with a dustbin row and column.
        cm.log_optimal_transport = lambda scores, *_: F.log_softmax(F.pad(scores, (0, 1, 0, 1)), dim=-1)
        generator = torch.Generator(device=device).manual_seed(0)
        feat0 = torch.randn(1, 12, 8, device=device, generator=generator, requires_grad=True)
        feat1 = torch.randn(1, 9, 8, device=device, generator=generator, requires_grad=True)
        mask0 = torch.ones(1, 12, device=device)
        mask0[0, [0, 5]] = 0
        mask1 = torch.ones(1, 9, device=device)
        mask1[0, 3] = 0
        data = {
            "hw0_c": (3, 4),
            "hw1_c": (3, 3),
            "hw0_i": (24, 32),
            "hw1_i": (24, 24),
            "stride_c": 8,
            "spv_b_ids": torch.zeros(2, dtype=torch.long, device=device),
            "spv_i_ids": torch.tensor([1, 2], device=device),
            "spv_j_ids": torch.tensor([1, 2], device=device),
        }

        cm(feat0, feat1, data, mask_c0=mask0 if mask0_on else None, mask_c1=mask1 if mask1_on else None)
        data["conf_matrix"].sum().backward()
        assert bool(torch.isfinite(feat0.grad).all())
        assert bool(torch.isfinite(feat1.grad).all())

    @pytest.mark.parametrize("masked_side", [0, 1])
    def test_one_sided_mask_is_applied_per_sample_5768(self, device, masked_side):
        """Each sample of a batch keeps its own mask, and the dual softmax runs over that sample's valid cells only:
        the confidences of the valid cells equal the dual softmax of the unmasked submatrix, all others are 0."""
        cfg = dict(self.CFG)
        cfg["thr"] = 0.0
        generator = torch.Generator(device=device).manual_seed(0)
        feat0 = torch.randn(2, 12, 8, device=device, generator=generator)
        feat1 = torch.randn(2, 9, 8, device=device, generator=generator)
        masked = torch.ones(2, 12 if masked_side == 0 else 9, device=device)
        masked[0, [0, 5, 7]] = 0
        masked[1, [1, 2, 8]] = 0
        data = {
            "hw0_c": (3, 4),
            "hw1_c": (3, 3),
            "hw0_i": (24, 32),
            "hw1_i": (24, 24),
            "stride_c": 8,
        }
        masks = (masked, None) if masked_side == 0 else (None, masked)
        CoarseMatching(cfg).to(device).eval()(feat0, feat1, data, mask_c0=masks[0], mask_c1=masks[1])

        sim = torch.einsum("nlc,nsc->nls", feat0 / 8**0.5, feat1 / 8**0.5) / cfg["dsmax_temperature"]
        for b in range(2):
            valid = masked[b].bool()
            expected = torch.zeros_like(sim[b])
            if masked_side == 0:
                expected[valid] = sim[b][valid].softmax(0) * sim[b][valid].softmax(1)
            else:
                expected[:, valid] = sim[b][:, valid].softmax(0) * sim[b][:, valid].softmax(1)
            self.assert_close(data["conf_matrix"][b], expected)

    def test_eval_path_unaffected(self, device):
        """Eval mode skips the gt-padding branch entirely -- assert that
        directly (gt_mask all False, count == predictions only), not just
        a dtype that would also hold if the branch silently ran."""
        cm = CoarseMatching(self.CFG).to(device)
        cm.eval()
        out = cm.get_coarse_match(self._conf(device, torch.float32), self._data(device))
        assert out["mconf"].dtype == torch.float32
        assert out["gt_mask"].sum() == 0
        assert out["mconf"].numel() == out["b_ids"].shape[0] == self.N_PRED

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_masked_dual_softmax_is_finite_5728(self, device, dtype):
        # Masked pairs get a similarity of -1e9, which float16 cannot hold, so float16 takes its lowest finite value
        # instead; -inf would make an entirely masked row or column nan. Cell 3 of image0 and cell 5 of image1 are
        # masked, so row 3 and column 5 of the similarity matrix are masked entirely.
        gen = torch.Generator().manual_seed(0)
        feat0, feat1 = torch.randn(1, 12, 8, generator=gen), torch.randn(1, 9, 8, generator=gen)
        mask0, mask1 = torch.ones(1, 12), torch.ones(1, 9)
        mask0[0, 3], mask1[0, 5] = 0, 0
        cm = CoarseMatching(self.CFG).to(device).eval()

        def conf_matrix(dt):
            data = {"hw0_c": (3, 4), "hw1_c": (3, 3), "stride_c": 8}
            args = (t.to(device, dt) for t in (feat0, feat1, mask0, mask1))
            f0, f1, m0, m1 = args
            cm(f0, f1, data, mask_c0=m0, mask_c1=m1)
            return data["conf_matrix"]

        conf = conf_matrix(dtype)
        assert conf.dtype == dtype
        assert bool(torch.isfinite(conf).all())
        self.assert_close(conf.float(), conf_matrix(torch.float32), rtol=0.0, atol=2e-2)
        valid1 = torch.arange(9, device=device) != 5
        assert conf[0, 3, valid1].float().max() < 1e-3

    def test_keypoints_use_the_coarse_stride_5728(self, device, dtype):
        # image0 100 x 67 -> 13 x 9 coarse cells, image1 93 x 86 -> 12 x 11: cell (x, y) of either image sits on
        # pixel (8x, 8y). The ratios 100 / 13, 93 / 12, 67 / 9 and 86 / 11 all differ from 8 and from each other.
        h0c, w0c, h1c, w1c = 13, 9, 12, 11
        i_ids = torch.tensor([0, 10, 47, h0c * w0c - 1], device=device)
        j_ids = torch.tensor([3, 40, 77, h1c * w1c - 1], device=device)
        conf = torch.zeros(1, h0c * w0c, h1c * w1c, device=device, dtype=dtype)
        conf[0, i_ids, j_ids] = 0.5
        data = {"hw0_i": (100, 67), "hw1_i": (93, 86), "hw0_c": (h0c, w0c), "hw1_c": (h1c, w1c), "stride_c": 8}
        cm = CoarseMatching(self.CFG).to(device).eval()
        out = cm.get_coarse_match(conf, data)
        assert out["i_ids"].tolist() == i_ids.tolist()
        # the keypoints are float32 for a half-precision confidence matrix
        coord = torch.promote_types(dtype, torch.float32)
        expected0 = torch.tensor([[0, 0], [8, 8], [16, 40], [64, 96]], device=device, dtype=coord)
        expected1 = torch.tensor([[24, 0], [56, 24], [0, 56], [80, 88]], device=device, dtype=coord)
        self.assert_close(out["mkpts0_c"], expected0, rtol=0.0, atol=0.0)
        self.assert_close(out["mkpts1_c"], expected1, rtol=0.0, atol=0.0)

    def test_coarse_coordinates_are_built_before_scaling(self, device):
        # Plan review P5: with a half `scale0`, main scaled the integer cell indices in half precision and cast
        # afterwards. LoFTR.forward never passes scale0/scale1, so this drives get_coarse_match directly.
        # bfloat16(1.37) == 1.3671875; cell x = 39 sits at 39 * 8 * 1.3671875 = 426.5625, which bfloat16 rounds to 426.
        h_c, w_c = 2, 40
        n = h_c * w_c
        conf = torch.zeros(1, n, n, device=device, dtype=torch.bfloat16)
        conf[0, torch.arange(n), torch.arange(n)] = 0.9  # every cell is its own mutual nearest neighbour
        scale = torch.tensor([[1.37, 1.37]], device=device, dtype=torch.bfloat16)
        data = {
            "hw0_c": (h_c, w_c),
            "hw1_c": (h_c, w_c),
            "hw0_i": (h_c * 8, w_c * 8),
            "hw1_i": (h_c * 8, w_c * 8),
            "stride_c": 8,
            "scale0": scale,
            "scale1": scale,
        }
        out = CoarseMatching(self.CFG).to(device).eval().get_coarse_match(conf, data)
        i = out["i_ids"]
        expected = torch.stack([i % w_c, i // w_c], 1).to(torch.float32) * (8 * 1.3671875)
        assert out["mkpts0_c"].dtype == torch.float32
        assert out["mkpts1_c"].dtype == torch.float32
        assert torch.equal(out["mkpts0_c"], expected)  # products of small integers and 1.3671875: exact in float32


def _autocast_softmax_dtype(device: torch.device) -> torch.dtype:
    """The dtype ``F.softmax`` returns for a float16 input under float16 autocast on ``device``.

    The coarse confidence is a product of softmaxes, so its dtype follows the device's autocast policy: CPU autocast
    keeps float16, while CUDA autocast runs softmax in float32 (it is on CUDA's float32 list) and returns float32.
    """
    with torch.autocast(device.type, dtype=torch.float16):
        return F.softmax(torch.zeros(1, device=device, dtype=torch.float16), 0).dtype


class TestCoarseMatchingSelection(BaseTester):
    """The row max / column max selection and the dual softmax against their reference formulations."""

    CFG = {**TestCoarseMatching.CFG, "train_pad_num_gt_min": 200}

    @staticmethod
    def _reference_selection(cm, conf_matrix, data):
        """The boolean-mask selection of get_coarse_match before the row max / column max rewrite (eval mode)."""
        from kornia.feature.loftr.utils.coarse_matching import mask_border, mask_border_with_padding

        (h0, w0), (h1, w1), n = data["hw0_c"], data["hw1_c"], conf_matrix.shape[0]
        mask = (conf_matrix > max(cm.thr, 0.0)).reshape(n, h0, w0, h1, w1)
        if "mask0" not in data:
            mask_border(mask, cm.border_rm, False)
        else:
            mask_border_with_padding(mask, cm.border_rm, False, data["mask0"], data["mask1"])
        mask = mask.reshape(n, h0 * w0, h1 * w1)
        mask = (
            mask
            * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0])
            * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])
        )
        mask_v, all_j_ids = mask.max(dim=2)
        b_ids, i_ids = torch.where(mask_v)
        j_ids = all_j_ids[b_ids, i_ids]
        return b_ids, i_ids, j_ids, conf_matrix[b_ids, i_ids, j_ids]

    @staticmethod
    def _features(device, dtype, n, length, size, channels=16, seed=0, scale=4.0):
        # image-1 cells are noisy copies of image-0 cells, so most rows have a clear, untied mutual maximum
        gen = torch.Generator().manual_seed(seed)
        feat_c1 = torch.randn(n, size, channels, generator=gen) * scale
        rows = torch.randint(0, size, (n, length), generator=gen)
        feat_c0 = torch.gather(feat_c1, 1, rows[..., None].expand(-1, -1, channels))
        feat_c0 = feat_c0 + torch.randn(n, length, channels, generator=gen) * (scale / 2)
        return feat_c0.to(device, dtype), feat_c1.to(device, dtype)

    @pytest.mark.parametrize("thr", [0.0, 0.2])
    @pytest.mark.parametrize("border_rm", [0, 1, 2])
    @pytest.mark.parametrize("padded", [False, True])
    def test_selection_matches_the_boolean_mask_reference(self, device, dtype, thr, border_rm, padded):
        cm = CoarseMatching({**self.CFG, "thr": thr, "border_rm": border_rm}).to(device).eval()
        (h0, w0), (h1, w1) = (10, 12), (11, 9)
        feat_c0, feat_c1 = self._features(device, dtype, 2, h0 * w0, h1 * w1)
        data = {"hw0_c": (h0, w0), "hw1_c": (h1, w1), "stride_c": 8}
        if padded:
            # per-sample valid extents, as mask_border_with_padding reads them
            mask0 = torch.zeros(2, h0, w0, device=device)
            mask1 = torch.zeros(2, h1, w1, device=device)
            mask0[0, :9, :10], mask0[1] = 1, 1
            mask1[0], mask1[1, :10, :8] = 1, 1
            data.update(mask0=mask0, mask1=mask1)
        with torch.no_grad():
            cm(feat_c0, feat_c1, data)
        expected = self._reference_selection(cm, data["conf_matrix"], data)
        assert len(expected[0]) >= 5  # border 2 on the padded samples leaves 10
        for name, value in zip(("b_ids", "i_ids", "j_ids", "mconf"), expected):
            self.assert_close(data[name], value, rtol=0.0, atol=0.0)

    @pytest.mark.applies_to(dtypes=("float16",), reason="FP16 intermediate rounding can break a mutual tie")
    @pytest.mark.parametrize("matcher", [CoarseMatching, EfficientCoarseMatching])
    def test_half_matching_keeps_native_softmax_pairs_across_grad_modes(self, device, dtype, matcher):
        # The first two rows compete for column zero. Rounding exp(logit - max) to half before
        # normalization changes which rows survive. Four channels make the feature divisor exactly two.
        logits = torch.tensor(
            [[[0.5498, -1.3105, -0.5967], [0.3921, -1.6758, -1.6367], [-1.8125, 1.0156, 0.2346]]],
            device=device,
            dtype=dtype,
        )
        feat0 = F.pad(logits, (0, 1)).mul(2).requires_grad_()
        feat1 = torch.eye(4, device=device, dtype=dtype)[:3].mul(2).unsqueeze(0)
        cfg = {**self.CFG, "thr": 0.2, "dsmax_temperature": 1.0, "fp16matmul": False, "skip_softmax": False}
        cm = matcher(cfg).eval()
        reference = logits.softmax(1) * logits.softmax(2)
        for enabled in (True, False):
            data = {"hw0_c": (1, 3), "hw1_c": (1, 3), "stride_c": 8}
            with torch.set_grad_enabled(enabled):
                cm(feat0, feat1, data)
            expected = self._reference_selection(cm, reference, data)
            for name, value in zip(("b_ids", "i_ids", "j_ids", "mconf"), expected):
                self.assert_close(data[name], value, rtol=0, atol=0)

    @pytest.mark.parametrize("requires_grad", [False, True])
    @pytest.mark.parametrize("masked", [False, True])
    def test_dual_softmax_is_the_product_of_both_softmaxes(self, device, dtype, requires_grad, masked):
        # Without autograd the confidence is computed in place, with it out of place; both are the product of the
        # softmaxes over either dim of the masked similarity matrix, here against that product in float64.
        cm = CoarseMatching(self.CFG).to(device).eval()
        feat_c0, feat_c1 = self._features(device, dtype, 2, 30, 24, scale=1.0)
        feat_c0.requires_grad_(requires_grad)
        mask_c0 = mask_c1 = None
        if masked:
            mask_c0 = torch.ones(2, 30, device=device)
            mask_c1 = torch.ones(2, 24, device=device)
            mask_c0[0, 25:], mask_c1[1, :4] = 0, 0
        data = {"hw0_c": (5, 6), "hw1_c": (4, 6), "stride_c": 8}
        # Keep the high-precision reference on CPU: MPS cannot hold float64 tensors.
        reference_c0 = feat_c0.detach().cpu().double().requires_grad_(requires_grad)
        with torch.set_grad_enabled(requires_grad):
            cm(feat_c0, feat_c1, data, mask_c0=mask_c0, mask_c1=mask_c1)
            c = feat_c0.shape[-1] ** 0.5
            sim = torch.einsum("nlc,nsc->nls", reference_c0 / c, feat_c1.cpu().double() / c)
            sim = sim / self.CFG["dsmax_temperature"]
            invalid = None
            if masked:
                invalid = ~mask_c0.cpu().bool()[..., None] | ~mask_c1.cpu().bool()[:, None]
                sim = sim.masked_fill(invalid, -1e9)
            expected = F.softmax(sim, 1) * F.softmax(sim, 2)
            if masked:
                expected = expected.masked_fill(invalid, 0.0)
        # confidences are in [0, 1]: absolute tolerances of the input precision
        tol = {torch.float16: 5e-3, torch.bfloat16: 3e-2, torch.float32: 1e-5, torch.float64: 1e-10}[dtype]
        self.assert_close(data["conf_matrix"].cpu().double(), expected, rtol=0.0, atol=tol)
        if requires_grad:
            (grad,) = torch.autograd.grad((data["conf_matrix"] ** 2).sum(), feat_c0)
            (grad_expected,) = torch.autograd.grad((expected**2).sum(), reference_c0)
            self.assert_close(grad.cpu().double(), grad_expected, rtol=0.0, atol=50 * tol)

    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_temperature_scaling_keeps_finite_dot_products(self, device, dtype, requires_grad):
        # Scaling the second feature first overflows fp16, although every similarity is finite.
        cm = CoarseMatching({**self.CFG, "border_rm": 0}).to(device).eval()
        feat0 = torch.zeros(1, 1, 1, device=device, dtype=dtype, requires_grad=requires_grad)
        feat1 = torch.full((1, 1, 1), 10000.0, device=device, dtype=dtype, requires_grad=requires_grad)
        data = {"hw0_c": (1, 1), "hw1_c": (1, 1), "stride_c": 8}
        cm(feat0, feat1, data)
        self.assert_close(data["conf_matrix"], torch.ones_like(data["conf_matrix"]), rtol=0.0, atol=0.0)
        if requires_grad:
            for grad in torch.autograd.grad(data["conf_matrix"].sum(), (feat0, feat1)):
                self.assert_close(grad, torch.zeros_like(grad), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_long_column_softmax_stays_normalized(self, device, dtype, requires_grad):
        # The sum of 65536 exponentials equal to one cannot be represented in fp16.
        length = 65536
        cm = CoarseMatching(self.CFG).to(device).eval()
        feat0 = torch.zeros(1, length, 1, device=device, dtype=dtype, requires_grad=requires_grad)
        feat1 = torch.ones(1, 1, 1, device=device, dtype=dtype)
        data = {"hw0_c": (256, 256), "hw1_c": (1, 1), "stride_c": 8}
        cm(feat0, feat1, data)
        expected = torch.full_like(data["conf_matrix"], 1.0 / length)
        self.assert_close(data["conf_matrix"], expected, rtol=0.0, atol=0.0)
        if requires_grad:
            (grad,) = torch.autograd.grad(data["conf_matrix"][0, 0, 0], feat0)
            assert bool(torch.isfinite(grad).all())
            # The selected probability has a positive derivative; the other logits have negative derivatives.
            reference = torch.zeros_like(feat0, device="cpu", dtype=torch.float64, requires_grad=True)
            prob = (reference / self.CFG["dsmax_temperature"]).softmax(1)[0, 0, 0]
            (grad_expected,) = torch.autograd.grad(prob, reference)
            self.assert_close(grad, grad_expected.to(device=device, dtype=dtype), rtol=1e-2, atol=1e-7)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="float16 autocast regression runs on CPU and CUDA")
    def test_long_column_softmax_autocast(self, device):
        # Float32 features can still produce float16 similarities under autocast.
        cm = CoarseMatching(self.CFG).to(device).eval()
        feat0 = torch.zeros(1, 65536, 2, device=device, dtype=torch.float32)
        feat1 = torch.zeros(1, 1, 2, device=device, dtype=torch.float32)
        data = {"hw0_c": (256, 256), "hw1_c": (1, 1), "stride_c": 8}
        with torch.autocast(device.type, dtype=torch.float16):
            cm(feat0, feat1, data)
        expected = torch.full((1, 65536, 1), 1 / 65536, device=device, dtype=_autocast_softmax_dtype(device))
        self.assert_close(data["conf_matrix"], expected, rtol=0.0, atol=0.0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="float16 autocast regression runs on CPU and CUDA")
    def test_temperature_scaling_autocast(self, device):
        cm = CoarseMatching(self.CFG).to(device).eval()
        feat0 = torch.zeros(1, 1, 2, device=device, dtype=torch.float32, requires_grad=True)
        feat1 = torch.full((1, 1, 2), 10000.0, device=device, dtype=torch.float32, requires_grad=True)
        data = {"hw0_c": (1, 1), "hw1_c": (1, 1), "stride_c": 8}
        with torch.autocast(device.type, dtype=torch.float16):
            cm(feat0, feat1, data)
        expected = torch.ones(1, 1, 1, device=device, dtype=_autocast_softmax_dtype(device))
        self.assert_close(data["conf_matrix"], expected)
        for grad in torch.autograd.grad(data["conf_matrix"].sum(), (feat0, feat1)):
            self.assert_close(grad, torch.zeros_like(grad), rtol=0.0, atol=0.0)


class TestFineMatching(BaseTester):
    @staticmethod
    def _run(device, dtype, peaked):
        """Run FineMatching on a peaked or a uniform heatmap; return `std` and the input it flows back to."""
        M, W, C = 4, 5, 8
        feat_f0 = torch.zeros(M, W * W, C, device=device, dtype=dtype)
        feat_f1 = torch.zeros(M, W * W, C, device=device, dtype=dtype)
        if peaked:
            # One dominant cell, so the softmax is a spike and the variance of both coordinates is zero.
            feat_f0[:, W * W // 2, 0] = 30.0
            feat_f1[:, W * W // 2, 0] = 30.0
        feat_f1.requires_grad_(True)
        data = {
            "hw0_i": (40, 40),
            "hw0_f": (20, 20),
            "stride_f": 2,
            "mkpts0_c": torch.zeros(M, 2, device=device, dtype=dtype),
            "mkpts1_c": torch.zeros(M, 2, device=device, dtype=dtype),
            "mconf": torch.ones(M, device=device, dtype=dtype),
            "b_ids": torch.zeros(M, dtype=torch.long, device=device),
        }
        FineMatching()(feat_f0, feat_f1, data)
        return data["expec_f"][:, 2], feat_f1

    def test_regression_std_gradient_is_finite_on_a_peaked_heatmap_4229(self, device, dtype):
        # A heatmap peaked on one cell has zero variance. `std` was sqrt(clamp(var, min=1e-10)): in float16 the
        # floor is 0, and torch < 2.14 passes clamp's gradient through at the bound, so sqrt'(0) = inf reached
        # the features as nan. torch 2.14 zeroes clamp's gradient at the bound, so on 2.14 this passes on the
        # old code too; the torch 2.5.1 / 2.9.1 legs are the ones that discriminate.
        std, feat_f1 = self._run(device, dtype, peaked=True)
        std.sum().backward()
        assert bool(torch.isfinite(feat_f1.grad).all()), feat_f1.grad
        # The value is unchanged, and it is `2 * sqrt(floor)`, not `sqrt(floor)`: `std` sums over the two
        # coordinate axes, so both floored terms land in it. Asserted exactly -- the sum of two identical
        # terms is their double in every dtype -- because the default tolerance is wider than the quantity
        # being pinned, and would accept `std == 0`, a dropped `sqrt` and a `1e-12` floor alike.
        self.assert_close(std, torch.full_like(std, 1e-10).sqrt() * 2, rtol=0.0, atol=0.0)

    def test_std_is_the_real_deviation_above_the_floor(self, device, dtype):
        # The floor branch is only half the behaviour: nothing else in the repo reads `expec_f` or `std` at
        # all -- the pretrained tests compare keypoints, which come from `coords_normalized` -- so without
        # this, forcing the floor branch to be taken always, which corrupts `std` for every real heatmap,
        # passes the whole file. A uniform heatmap over the normalized grid `linspace(-1, 1, 5)` has
        # `var = mean(g**2) = 0.5` on each axis, so `std` is `2 * sqrt(0.5)` rather than the floor.
        std, feat_f1 = self._run(device, dtype, peaked=False)
        self.assert_close(std, torch.full_like(std, 0.5).sqrt() * 2)
        std.sum().backward()
        assert bool(torch.isfinite(feat_f1.grad).all()), feat_f1.grad

    def test_offset_uses_the_fine_stride_5728(self, device, dtype):
        # The fine window of a match is 5 x 5 fine cells, 2 px apart, so a heatmap expectation at normalized
        # (u, v) moves keypoints1 by (W // 2) * 2 * (u, v) = 4 (u, v) px, whatever the image size. image0
        # 99 x 67 has 50 x 34 fine cells; 99 / 50 = 1.98 is not the stride.
        M, W, C = 3, 5, 8
        feat_f0 = torch.zeros(M, W * W, C, device=device, dtype=dtype)
        feat_f1 = torch.zeros(M, W * W, C, device=device, dtype=dtype)
        feat_f0[:, W * W // 2, 0] = 30.0
        for m, cell in enumerate((4, 16, 21)):  # (x, y) = (4, 0), (1, 3), (1, 4) in the window
            feat_f1[m, cell, 0] = 30.0
        data = {
            "hw0_i": (99, 67),
            "hw0_f": (50, 34),
            "stride_f": 2,
            "mkpts0_c": torch.tensor([[8.0, 16.0], [24.0, 0.0], [64.0, 96.0]], device=device, dtype=dtype),
            "mkpts1_c": torch.tensor([[40.0, 8.0], [0.0, 32.0], [80.0, 88.0]], device=device, dtype=dtype),
            "mconf": torch.ones(M, device=device, dtype=dtype),
            "b_ids": torch.zeros(M, dtype=torch.long, device=device),
        }
        with torch.no_grad():
            FineMatching()(feat_f0, feat_f1, data)
        offset = data["mkpts1_f"] - data["mkpts1_c"]
        self.assert_close(offset, data["expec_f"][:, :2] * 4)
        # the peaks sit 2 fine cells right / up of the centre, 1 left / 1 down, 1 left / 2 down
        self.assert_close(
            offset,
            torch.tensor([[4.0, -4.0], [-2.0, 2.0], [-2.0, 4.0]], device=device, dtype=dtype),
            rtol=0.0,
            atol=0.05,
        )
        self.assert_close(data["mkpts0_f"], data["mkpts0_c"], rtol=0.0, atol=0.0)


class TestFinePreprocess(BaseTester):
    def test_windows_centred_on_the_coarse_cells_5728(self, device, dtype):
        # Coarse cell (x, y) sits on fine cell (4x, 4y) for any image size. image0 100 x 67 has 13 x 9 coarse and
        # 50 x 34 fine cells, image1 93 x 86 has 12 x 11 and 47 x 43; 50 // 13 = 3 is not the stride. The fine
        # maps hold their own (row, column) indices, so each window shows where it was cut.
        cfg = {
            "fine_concat_coarse_feat": False,
            "fine_window_size": 5,
            "coarse": {"d_model": 4},
            "fine": {"d_model": 2},
        }

        def index_map(h, w):
            rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            return torch.stack([rows, cols])[None].to(device, dtype)

        b_ids = torch.zeros(4, dtype=torch.long, device=device)
        i_ids = torch.tensor([0, 10, 47, 13 * 9 - 1], device=device)
        j_ids = torch.tensor([3, 40, 77, 12 * 11 - 1], device=device)
        data = {
            "hw0_c": (13, 9),
            "hw0_f": (50, 34),
            "stride_c": 8,
            "stride_f": 2,
            "b_ids": b_ids,
            "i_ids": i_ids,
            "j_ids": j_ids,
        }
        feat_c = torch.zeros(1, 1, 4, device=device, dtype=dtype)
        with torch.no_grad():
            win0, win1 = FinePreprocess(cfg).to(device, dtype)(
                index_map(50, 34), index_map(47, 43), feat_c, feat_c, data
            )
        assert win0.shape == win1.shape == (4, 25, 2)
        centre0 = torch.stack([i_ids // 9, i_ids % 9], -1) * 4
        centre1 = torch.stack([j_ids // 11, j_ids % 11], -1) * 4
        self.assert_close(win0[:, 12], centre0.to(dtype), rtol=0.0, atol=0.0)
        self.assert_close(win1[:, 12], centre1.to(dtype), rtol=0.0, atol=0.0)
        # the window spans +-2 fine cells: its last element is two cells down and right of the centre
        self.assert_close(win0[1:3, 24], (centre0[1:3] + 2).to(dtype), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("fine_hw", [((50, 34), (47, 43)), ((33, 37), (29, 41))])
    def test_gathered_windows_equal_the_unfolded_ones(self, device, dtype, fine_hw):
        # FinePreprocess cuts only the windows of the matched cells; they must be exactly the windows of
        # F.unfold(feat, 5, stride=4, padding=2) indexed by the cell ids, for both images of a batch of two.
        cfg = {
            "fine_concat_coarse_feat": False,
            "fine_window_size": 5,
            "coarse": {"d_model": 4},
            "fine": {"d_model": 3},
        }
        gen = torch.Generator().manual_seed(0)
        (hf0, wf0), (hf1, wf1) = fine_hw
        feat_f0 = torch.randn(2, 3, hf0, wf0, generator=gen).to(device, dtype)
        feat_f1 = torch.randn(2, 3, hf1, wf1, generator=gen).to(device, dtype)

        def unfolded(feat):
            out = F.unfold(feat, kernel_size=(5, 5), stride=4, padding=2)
            return out.reshape(out.shape[0], feat.shape[1], 25, -1).permute(0, 3, 2, 1)

        ref0, ref1 = unfolded(feat_f0), unfolded(feat_f1)
        b_ids = torch.tensor([0, 1, 1, 0, 1], device=device)
        i_ids = torch.tensor([0, 5, ref0.shape[1] - 1, 17, 30], device=device)
        j_ids = torch.tensor([ref1.shape[1] - 1, 0, 9, 41, 2], device=device)
        data = {"stride_c": 8, "stride_f": 2, "b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids}
        feat_c = torch.zeros(2, 1, 4, device=device, dtype=dtype)
        with torch.no_grad():
            win0, win1 = FinePreprocess(cfg).to(device, dtype)(feat_f0, feat_f1, feat_c, feat_c, data)
        self.assert_close(win0, ref0[b_ids, i_ids], rtol=0.0, atol=0.0)
        self.assert_close(win1, ref1[b_ids, j_ids], rtol=0.0, atol=0.0)


class TestResNetFPN(BaseTester):
    def test_fpn_upsamples_by_2_then_crops_5728(self, device, dtype):
        # Each FPN level adds to its lateral map the coarser level upsampled by 2 (align_corners=True), cropped to
        # the lateral size. A 65 x 74 input (1 and 2 mod 8) crops at both levels: the 1/8 map is 9 x 10 and the 1/4
        # map 17 x 19, not 18 x 20; the 1/4 map is 17 x 19 and the 1/2 map 33 x 37, not 34 x 38. Upsampling to the
        # lateral size instead reads the coarser map at other positions.
        torch.manual_seed(0)
        fpn = ResNetFPN_8_2(default_cfg["resnetfpn"]).to(device, dtype).eval()
        seen = {}

        def keep(name, output=True):
            def hook(module, args, out=None):
                seen[name] = out if output else args[0]

            return hook

        for name, module in (("x1", fpn.layer1), ("x2", fpn.layer2), ("x3_out", fpn.layer3_outconv)):
            module.register_forward_hook(keep(name))
        fpn.layer2_outconv2.register_forward_pre_hook(keep("sum2", output=False))
        fpn.layer2_outconv2.register_forward_hook(keep("x2_out"))
        fpn.layer1_outconv2.register_forward_pre_hook(keep("sum1", output=False))
        with torch.no_grad():
            fpn(torch.rand(1, 1, 65, 74).to(device, dtype))
            assert seen["x3_out"].shape[2:] == (9, 10)
            assert seen["x2"].shape[2:] == (17, 19)
            assert seen["x1"].shape[2:] == (33, 37)
            for coarse, lateral, total in (
                (seen["x3_out"], fpn.layer2_outconv(seen["x2"]), seen["sum2"]),
                (seen["x2_out"], fpn.layer1_outconv(seen["x1"]), seen["sum1"]),
            ):
                h, w = lateral.shape[2:]
                up = F.interpolate(coarse, scale_factor=2.0, mode="bilinear", align_corners=True)[..., :h, :w]
                self.assert_close(total, lateral + up)


class TestLinearAttention(BaseTester):
    @pytest.mark.parametrize("kv_len,heads,dim", [(1024, 8, 32), (32, 1, 1024)])
    @pytest.mark.parametrize("masked", [False, True])
    def test_uniform_values_keep_their_normalized_average(self, device, dtype, kv_len, heads, dim, masked):
        # ELU(1) + 1 = 2, so the normalizer is 4 * dim * valid_keys, above float16's range in both paths.
        # Every value is one: the normalized output is one and each valid value receives valid_queries / valid_keys.
        q = torch.ones(1, 3, heads, dim, device=device, dtype=dtype, requires_grad=True)
        k = torch.ones(1, kv_len, heads, dim, device=device, dtype=dtype, requires_grad=True)
        v = torch.ones_like(k, requires_grad=True)
        q_mask = torch.ones(1, 3, device=device, dtype=torch.bool)
        kv_mask = torch.ones(1, kv_len, device=device, dtype=torch.bool)
        if masked:
            q_mask[:, 1] = False
            kv_mask[:, : kv_len // 4] = False
        out = LinearAttention()(q, k, v, q_mask, kv_mask)
        self.assert_close(out, q_mask[:, :, None, None].expand_as(out).to(dtype))
        grads = torch.autograd.grad(out.sum(), (q, k, v))
        for grad in grads:
            assert bool(torch.isfinite(grad).all())
        valid_queries, valid_keys = (2, 3 * kv_len // 4) if masked else (3, kv_len)
        expected_grad = kv_mask[:, :, None, None].expand_as(v).to(dtype) * (valid_queries / valid_keys)
        self.assert_close(grads[2], expected_grad)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="float16 autocast regression runs on CPU and CUDA")
    def test_uniform_average_under_autocast(self, device, dtype):
        q = torch.ones(1, 3, 8, 32, device=device, dtype=dtype)
        k = torch.ones(1, 1024, 8, 32, device=device, dtype=dtype)
        v = torch.ones_like(k, requires_grad=True)
        with torch.autocast(device.type, dtype=torch.float16):
            out = LinearAttention()(q, k, v)
        self.assert_close(out, torch.ones_like(q))
        (grad,) = torch.autograd.grad(out.sum(), (v,))
        self.assert_close(grad, torch.full_like(v, 3 / 1024))

    @pytest.mark.parametrize("kv_len", [5, 40])
    def test_all_keys_masked_return_zero(self, device, dtype, kv_len):
        q, k, v = (torch.ones(1, n, 2, 4, device=device, dtype=dtype, requires_grad=True) for n in (3, kv_len, kv_len))
        kv_mask = torch.zeros(1, kv_len, device=device, dtype=torch.bool)
        out = LinearAttention()(q, k, v, kv_mask=kv_mask)
        self.assert_close(out, torch.zeros_like(out), rtol=0.0, atol=0.0)
        for grad in torch.autograd.grad(out.sum(), (q, k, v)):
            self.assert_close(grad, torch.zeros_like(grad), rtol=0.0, atol=0.0)

    @requires_torchscript
    @pytest.mark.parametrize("kv_len", [5, 1024])
    def test_jit_uniform_average(self, device, dtype, kv_len):
        q = torch.ones(1, 3, 8, 32, device=device, dtype=dtype)
        k = torch.ones(1, kv_len, 8, 32, device=device, dtype=dtype)
        out = torch.jit.script(LinearAttention())(q, k, k)
        self.assert_close(out, torch.ones_like(q))

    @pytest.mark.parametrize("autocast", [False, True])
    def test_dynamo_uniform_average(self, device, dtype, torch_optimizer, autocast):
        if autocast and device.type not in ("cpu", "cuda"):
            pytest.skip("Inductor on MPS ignores the nested autocast region (pytorch/pytorch#201630)")
        q = torch.ones(1, 3, 8, 32, device=device, dtype=dtype)
        k = torch.ones(1, 1024, 8, 32, device=device, dtype=dtype)
        v = torch.ones_like(k, requires_grad=True)
        op = torch_optimizer(LinearAttention())
        if autocast:
            with torch.autocast(device.type, dtype=torch.float16):
                out = op(q, k, v)
        else:
            out = op(q, k, v)
        self.assert_close(out, torch.ones_like(q))
        (grad,) = torch.autograd.grad(out.sum(), (v,))
        self.assert_close(grad, torch.full_like(v, 3 / 1024))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("kv_len", [5, 40])  # 40 > heads * dim = 8: the dense block-diagonal GEMM path
    def test_padded_queries_stay_finite_5728(self, device, dtype, kv_len):
        # A padded query has a zero feature map, so its normaliser 1 / eps = 1e6 would exceed float16's 65504. The
        # padded rows must come out as 0, not as 0 * inf = nan, the gradients must stay finite as well, and the
        # rest must not change.
        gen = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(1, n, 2, 4, generator=gen) for n in (6, kv_len, kv_len))
        q_mask, kv_mask = torch.ones(1, 6), torch.ones(1, kv_len)
        q_mask[0, [1, 4]], kv_mask[0, 2] = 0, 0

        def attend(dt):
            q_, k_, v_ = (t.to(device, dt).requires_grad_() for t in (q, k, v))
            out = LinearAttention()(q_, k_, v_, q_mask.to(device, dt), kv_mask.to(device, dt))
            out.sum().backward()
            return out.detach(), q_.grad, k_.grad, v_.grad

        out, *grads = attend(dtype)
        out32, *grads32 = attend(torch.float32)
        assert bool(torch.isfinite(out).all())
        self.assert_close(out[0, [1, 4]], torch.zeros_like(out[0, [1, 4]]), rtol=0.0, atol=0.0)
        self.assert_close(out.float(), out32, rtol=0.0, atol=5e-2)
        for grad, grad32 in zip(grads, grads32):
            assert bool(torch.isfinite(grad).all()), grad
            self.assert_close(grad.float(), grad32, rtol=0.0, atol=5e-2)
        self.assert_close(grads[0][0, [1, 4]], torch.zeros_like(grads[0][0, [1, 4]]), rtol=0.0, atol=0.0)

    @staticmethod
    def _reference(queries, keys, values, q_mask=None, kv_mask=None, eps=1e-6):
        """LinearAttention's per-head einsum formulation."""
        Q, K = F.elu(queries) + 1, F.elu(keys) + 1
        if q_mask is not None:
            Q = Q * q_mask[:, :, None, None]
        if kv_mask is not None:
            K = K * kv_mask[:, :, None, None]
            values = values * kv_mask[:, :, None, None]
        KV = torch.einsum("nshd,nshv->nhdv", K, values)
        denominator = torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + eps
        if q_mask is not None:
            denominator = torch.where(q_mask[:, :, None] > 0, denominator, torch.ones_like(denominator))
        return torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, 1 / denominator)

    @pytest.mark.parametrize("kv_len", [5, 40])
    @pytest.mark.parametrize("masked", [False, True])
    @pytest.mark.parametrize("dim_v", [4, 3])
    def test_matches_the_per_head_einsums(self, device, dtype, kv_len, masked, dim_v):
        # Sequences longer than heads * dim run as dense GEMMs over the per-head blocks; both paths compute the
        # per-head linear attention, also when the values are narrower than the queries and keys.
        gen = torch.Generator().manual_seed(1)
        q, k = (torch.randn(2, n, 2, 4, generator=gen).to(device, dtype) for n in (7, kv_len))
        v = torch.randn(2, kv_len, 2, dim_v, generator=gen).to(device, dtype)
        q_mask = kv_mask = None
        if masked:
            q_mask = torch.ones(2, 7, dtype=dtype, device=device)
            kv_mask = torch.ones(2, kv_len, dtype=dtype, device=device)
            q_mask[1, 3], kv_mask[0, 1:3] = 0, 0
        out = LinearAttention()(q, k, v, q_mask, kv_mask)
        q_ref, k_ref, v_ref = (x.cpu().double() for x in (q, k, v))
        qm_ref, km_ref = (None if x is None else x.cpu().double() for x in (q_mask, kv_mask))
        expected = self._reference(q_ref, k_ref, v_ref, qm_ref, km_ref)
        if dtype == torch.float64:
            self.assert_close(out, expected.to(device), rtol=1e-10, atol=1e-12)
        else:
            self.assert_close(out, expected.to(device=device, dtype=dtype))

    def test_off_head_overflow_does_not_contaminate_attention(self, device, dtype):
        q = torch.zeros(1, 1, 2, 1, device=device, dtype=dtype, requires_grad=True)
        k = torch.tensor([1.0, -math.log(10.0)], device=device, dtype=dtype).view(1, 1, 2, 1)
        k = k.repeat(1, 3, 1, 1).requires_grad_()
        v = torch.tensor([0.0, 40000.0], device=device, dtype=dtype).view(1, 1, 2, 1)
        v = v.repeat(1, 3, 1, 1).requires_grad_()
        out = LinearAttention()(q, k, v)
        refs = tuple(x.detach().cpu().double().requires_grad_() for x in (q, k, v))
        expected = self._reference(*refs)
        self.assert_close(out, expected.to(device=device, dtype=dtype))
        grads = torch.autograd.grad((out / 40000).sum(), (q, k, v))
        refs_grad = torch.autograd.grad((expected / 40000).sum(), refs)
        for grad, ref in zip(grads, refs_grad):
            assert bool(torch.isfinite(grad).all())
            self.assert_close(grad, ref.to(device=device, dtype=dtype))

    def test_long_padded_query_stays_zero(self, device, dtype):
        # With Z=1 for a padded query, forming Z * length first overflows fp16.
        q = torch.zeros(1, 1, 1, 1, device=device, dtype=dtype)
        k = torch.zeros(1, 65536, 1, 1, device=device, dtype=dtype)
        v = torch.zeros_like(k)
        q_mask = torch.zeros(1, 1, device=device, dtype=torch.bool)
        out = LinearAttention()(q, k, v, q_mask=q_mask)
        self.assert_close(out, torch.zeros_like(out), rtol=0.0, atol=0.0)

    def test_gradcheck_long_sequence(self, device):
        gen = torch.Generator().manual_seed(2)
        q, k, v = (torch.randn(1, n, 2, 4, generator=gen, dtype=torch.float64).to(device) for n in (6, 20, 20))
        self.gradcheck(LinearAttention(), (q, k, v), requires_grad=(True, True, True))

    @pytest.mark.parametrize("kv_len", [5, 40])
    def test_dynamo(self, device, dtype, torch_optimizer, kv_len):
        q, k, v = (torch.rand(1, n, 2, 4, device=device, dtype=dtype) for n in (6, kv_len, kv_len))
        q_mask = torch.ones(1, 6, device=device, dtype=torch.bool)
        q_mask[:, 0] = False
        op = LinearAttention()
        self.assert_close(torch_optimizer(op)(q, k, v, q_mask), op(q, k, v, q_mask))


class TestConventionsLoFTR(BaseTester):
    # Per batch item: a coarse cell (row, column) of image 0 (59 x 85 pixels, 8 x 11 coarse cells), its partner in
    # image 1 (64 x 74 pixels, 8 x 10 cells), the feature amplitude, and the peak (x, y) of the fine heatmap in the
    # 5 x 5 window of image 1, whose centre is (2, 2). The cells keep border_rm = 2 cells from the edges.
    _PAIRS = {
        0: [((3, 7), (5, 3), 16.0, (3, 1)), ((5, 2), (2, 6), 16.0, (0, 4)), ((4, 4), (3, 4), 4.0, (2, 2))],
        1: [((2, 3), (4, 7), 16.0, (4, 2))],
    }

    def _hooked_loftr(self, device, dtype, swap):
        """Return a random-weight LoFTR whose coarse and fine matching inputs are replaced by designed features."""
        pairs = {
            b: [((p1, p0, a, peak) if swap else (p0, p1, a, peak)) for p0, p1, a, peak in items]
            for b, items in self._PAIRS.items()
        }

        def coarse_features(module, args):
            # one-hot features: each designed cell is similar to its partner only
            feat0, feat1, data = args
            feat0, feat1 = torch.zeros_like(feat0), torch.zeros_like(feat1)
            w0, w1 = data["hw0_c"][1], data["hw1_c"][1]
            channel = 0
            for b, items in pairs.items():
                for (r0, c0), (r1, c1), amplitude, _ in items:
                    feat0[b, r0 * w0 + c0, channel] = amplitude
                    feat1[b, r1 * w1 + c1, channel] = amplitude
                    channel += 1
            return feat0, feat1, data

        def fine_features(module, args):
            # a fine heatmap peaked on the designed cell of each match's window
            feat0, feat1, data = args
            feat0, feat1 = torch.zeros_like(feat0), torch.zeros_like(feat1)
            feat0[:, feat0.shape[1] // 2, 0] = 30.0
            w0 = data["hw0_c"][1]
            peaks = {(b, r0 * w0 + c0): peak for b, items in pairs.items() for (r0, c0), _, _, peak in items}
            for m, (b, i) in enumerate(zip(data["b_ids"].tolist(), data["i_ids"].tolist())):
                x, y = peaks[(b, i)]
                feat1[m, y * 5 + x, 0] = 30.0
            return feat0, feat1, data

        torch.manual_seed(0)
        model = LoFTR(pretrained=None).to(device, dtype).eval()
        model.coarse_matching.register_forward_pre_hook(coarse_features)
        model.fine_matching.register_forward_pre_hook(fine_features)
        return model

    # Without a mask, padded and mask_value do not apply. Both sides masked covers every padding and mask value, as
    # each side converts its mask alike; one side masked alone pins the all-valid mask built for the other side.
    @pytest.mark.parametrize(
        "masked_sides, padded, mask_value",
        [
            ((), False, 1),
            ((0, 1), False, 1),
            ((0, 1), False, 255),
            ((0, 1), True, 1),
            ((0, 1), True, 255),
            ((0,), True, 1),
            ((1,), True, 1),
        ],
    )
    def test_convention_border_follows_each_samples_valid_region_5888(
        self, device, dtype, masked_sides, padded, mask_value
    ):
        # The designed pairs below use real coarse/fine matching. With two cells removed at each border,
        # sample 0's (3, 7) -> (5, 3) is too close to the right/bottom padding on side 0/1 respectively;
        # sample 1's (2, 3) -> (4, 7) is too close to its bottom/right padding. Only (5, 2) -> (2, 6) remains.
        sample = {
            "image0": torch.zeros(2, 1, 59, 85, device=device, dtype=dtype),
            "image1": torch.zeros(2, 1, 64, 74, device=device, dtype=dtype),
        }
        for side in masked_sides:
            mask = torch.ones_like(sample[f"image{side}"][:, 0], dtype=torch.bool)
            if padded:
                if side == 0:
                    mask[0, :, 72:] = False  # 9 valid coarse columns
                    mask[1, 32:] = False  # 4 valid coarse rows
                else:
                    mask[0, 56:] = False  # 7 valid coarse rows
                    mask[1, :, 72:] = False  # 9 valid coarse columns
            sample[f"mask{side}"] = mask if mask_value == 1 else mask.to(dtype) * mask_value
        with torch.no_grad():
            out = self._hooked_loftr(device, dtype, swap=False)(sample)
        if padded and masked_sides:
            expected0, expected1, batches = [[16.0, 40.0]], [[44.0, 20.0]], [0]
        else:
            expected0 = [[56.0, 24.0], [16.0, 40.0], [24.0, 16.0]]
            expected1 = [[26.0, 38.0], [44.0, 20.0], [60.0, 32.0]]
            batches = [0, 0, 1]
        coord = torch.promote_types(dtype, torch.float32)
        self.assert_close(out["keypoints0"], torch.tensor(expected0, device=device, dtype=coord))
        self.assert_close(out["keypoints1"], torch.tensor(expected1, device=device, dtype=coord))
        assert out["batch_indexes"].tolist() == batches

    # The attention multiplies features by the mask, and float16 * bfloat16 promotes to float32, which the
    # float16 projections reject. Masks are passed in the model dtype; that older limit is not tested here.
    @pytest.mark.applies_to(
        when=lambda p: p["dtype_name"] != "float16", reason="a bfloat16 mask needs a model dtype it promotes into"
    )
    @pytest.mark.parametrize("wide", [0, 1])
    @pytest.mark.parametrize("side", [0, 1])
    def test_convention_all_valid_bfloat16_mask_counts_257_columns(self, device, dtype, side, wide, monkeypatch):
        # Integer counting gives 257 columns; a bfloat16 sum rounds it to 256 and wrongly rejects column 254.
        # The 257-column image is either the masked one or the unmasked one, whose all-valid mask LoFTR builds.
        # Cached features avoid a wide backbone pass, but the real coarse/fine matcher still chooses the match.
        monkeypatch.setattr(self, "_PAIRS", {0: [((3, 254), (3, 3), 16.0, (2, 2))]})
        sample = {}
        widths = [257 if current == wide else 8 for current in (0, 1)]
        for current, width in enumerate(widths):
            sample[f"features{current}"] = {
                "coarse": torch.zeros(1, 256, 8, width, device=device, dtype=dtype),
                "fine": torch.zeros(1, 128, 32, 4 * width, device=device, dtype=dtype),
            }
        sample[f"mask{side}"] = torch.ones(1, 64, 8 * widths[side], device=device, dtype=torch.bfloat16)
        model = self._hooked_loftr(device, dtype, swap=bool(wide))
        with torch.no_grad():
            actual = model(sample)
            unmasked = model({key: value for key, value in sample.items() if not key.startswith("mask")})
        coord_dtype = torch.promote_types(dtype, torch.float32)
        for current, expected in ((wide, [[2032.0, 24.0]]), (1 - wide, [[24.0, 24.0]])):
            self.assert_close(actual[f"keypoints{current}"], torch.tensor(expected, device=device, dtype=coord_dtype))
            self.assert_close(actual[f"keypoints{current}"], unmasked[f"keypoints{current}"])
        assert actual["batch_indexes"].tolist() == [0]

    def test_convention_loftr_keypoints_are_eight_times_the_coarse_cell_plus_the_fine_offset(self, device, dtype):
        image0 = torch.rand(2, 1, 59, 85, device=device, dtype=dtype)
        image1 = torch.rand(2, 1, 64, 74, device=device, dtype=dtype)
        with torch.no_grad():
            out = self._hooked_loftr(device, dtype, swap=False)({"image0": image0, "image1": image1})
        # keypoints0 = 8 * (column, row) of the coarse cell. keypoints1 = 8 * (column, row) of the partner plus the
        # fine offset, 2 px per fine cell: the peaks (3, 1), (0, 4), (4, 2) are (+1, -1), (-2, +2), (+2, 0) cells
        # from the window centre. kornia converts neither: both stay in the reference implementation's frame, in which
        # the pretrained models put pixel centres at +0.5 (subtract 0.5 for kornia's frame).
        expected0 = [[56.0, 24.0], [16.0, 40.0], [24.0, 16.0]]
        expected1 = [[24.0 + 2.0, 40.0 - 2.0], [48.0 - 4.0, 16.0 + 4.0], [56.0 + 4.0, 32.0]]
        coord = torch.promote_types(dtype, torch.float32)  # the keypoints are float32 for a half-precision model
        self.assert_close(out["keypoints0"], torch.tensor(expected0, device=device, dtype=coord))
        self.assert_close(out["keypoints1"], torch.tensor(expected1, device=device, dtype=coord))
        assert out["batch_indexes"].tolist() == [0, 0, 1]
        # confidence is the coarse dual-softmax score: similarity 16 * 16 / 256 / 0.1 = 10 against the zero similarity
        # of the 79 other cells of image 1 and the 87 other cells of image 0. The pair of amplitude 4 (similarity
        # 0.625) scores about 5e-4, e**0.625 / (e**0.625 + 79) * e**0.625 / (e**0.625 + 87), below thr = 0.2, and is
        # dropped.
        confidence = 1.0 / ((1.0 + 79.0 * math.exp(-10.0)) * (1.0 + 87.0 * math.exp(-10.0)))
        self.assert_close(out["confidence"], torch.full((3,), confidence, device=device, dtype=dtype))
        # relabelling: with the images swapped the same cell pairs come out with their roles swapped
        with torch.no_grad():
            swapped = self._hooked_loftr(device, dtype, swap=True)({"image0": image1, "image1": image0})
        expected0 = [[48.0, 16.0], [24.0, 40.0], [56.0, 32.0]]
        expected1 = [[16.0 - 4.0, 40.0 + 4.0], [56.0 + 2.0, 24.0 - 2.0], [24.0 + 4.0, 16.0]]
        self.assert_close(swapped["keypoints0"], torch.tensor(expected0, device=device, dtype=coord))
        self.assert_close(swapped["keypoints1"], torch.tensor(expected1, device=device, dtype=coord))
        assert swapped["batch_indexes"].tolist() == [0, 0, 1]

    @pytest.mark.slow
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    def test_convention_pretrained_loftr_puts_pixel_centres_at_one_half(self, device, dtype, data):
        # A 2x bilinear upsampling (align_corners=False) maps x to 2x in the frame where pixel centres sit at i + 0.5,
        # and to 2x + 0.5 in kornia's frame; the pretrained matches follow the first.
        loftr = LoFTR("outdoor").to(device, dtype)
        image0 = data["image0"][..., 60:263, 100:417].to(device, dtype)  # 203 x 317, off-centre
        image1 = F.interpolate(image0, scale_factor=2.0, mode="bilinear", align_corners=False)
        with torch.no_grad():
            out = loftr({"image0": image0, "image1": image1})
        residual = out["keypoints1"].cpu().double() - 2 * out["keypoints0"].cpu().double()
        inliers = residual.norm(dim=-1) < 3
        assert inliers.double().mean() > 0.9
        median = residual[inliers].median(0).values
        assert median.abs().max() < 0.25, median

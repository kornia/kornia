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
from torch import nn

from kornia.models.vit import VisionTransformer

from testing.base import BaseTester


class TestVisionTransformer(BaseTester):
    def test_smoke(self, device, dtype):
        B, H, D, image_size = 2, 3, 240, 32  # batch size, heads, embedding size
        patch_size = 16
        depth = 2
        T = image_size**2 // patch_size**2 + 1  # tokens size

        img = torch.rand(B, 3, image_size, image_size, device=device, dtype=dtype)
        vit = VisionTransformer(image_size=image_size, num_heads=H, embed_dim=D, depth=depth).to(device, dtype)

        out = vit(img)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (B, T, D)

        feats = vit.encoder_results
        assert isinstance(feats, list)
        assert len(feats) == depth
        for f in feats:
            assert f.shape == (B, T, D)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    def test_empty_batch_6266(self, device, dtype):
        """An empty batch keeps the token and embedding dimensions."""
        vit = VisionTransformer(image_size=32, num_heads=2, embed_dim=64, depth=1).to(device, dtype)
        out = vit(torch.rand(0, 3, 32, 32, device=device, dtype=dtype))
        assert out.shape == (0, 5, 64)
        assert [f.shape for f in vit.encoder_results] == [(0, 5, 64)]

    def test_exception(self, device, dtype):
        # 245 is not a multiple of 3 heads
        with pytest.raises(ValueError):
            VisionTransformer(image_size=32, num_heads=3, embed_dim=245).to(device, dtype)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize(
        "shape",
        [(1, 3, 112, 448), (1, 3, 224, 239), (1, 3, 239, 224), (1, 1, 224, 224)],
        ids=["7x28-grid", "224x239", "239x224", "one-channel"],
    )
    def test_forward_rejects_other_sizes(self, device, dtype, shape):
        vit = VisionTransformer(image_size=224, patch_size=16, depth=1).to(device, dtype)
        assert vit(torch.rand(1, 3, 224, 224, device=device, dtype=dtype)).shape == (1, 197, 768)

        # The position table holds (224 // 16) ** 2 + 1 = 197 rows. A 112 x 448 image has a 7 x 28 grid of
        # 196 = 14 * 14 patches, and 224 x 239 and 239 x 224 a 14 x 14 grid (the last 239 - 14 * 16 = 15 columns or
        # rows dropped), so these fit the table; one channel does not. 224 x 239 and 239 x 224 have one side right, so
        # the check must test both.
        with pytest.raises(ValueError, match="224"):
            vit(torch.rand(shape, device=device, dtype=dtype))

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("with_backbone", [False, True], ids=["patches", "adaptive-backbone"])
    def test_dynamo_fullgraph(self, device, dtype, torch_optimizer, with_backbone):
        # The size and token-grid checks read static shapes: they must compile without a graph break. The adaptive
        # backbone gives its 2 x 2 grid for the 32 x 64 input as well.
        backbone = nn.Sequential(nn.Conv2d(3, 64, 16, 16), nn.AdaptiveAvgPool2d((2, 2))) if with_backbone else None
        vit = VisionTransformer(image_size=32, patch_size=16, embed_dim=64, depth=1, num_heads=2, backbone=backbone)
        vit = vit.to(device, dtype).eval()
        img = torch.rand(2, 3, 32, 64 if with_backbone else 32, device=device, dtype=dtype)

        vit_optimized = torch_optimizer(vit, fullgraph=True)

        # Inductor keeps fused half-precision intermediates in float32 where eager rounds every op: on the CPU in
        # bfloat16, one of the 640 outputs differs from eager by 0.031, two bfloat16 steps at its value of 2.9.
        low_tolerance = dtype in (torch.float16, torch.bfloat16)
        with torch.no_grad():
            self.assert_close(vit_optimized(img), vit(img), low_tolerance=low_tolerance)

    def test_backbone(self, device, dtype):
        def backbone_mock(x):
            return torch.ones(1, 128, 14, 14, device=device, dtype=dtype)

        # The mock gives its 14 x 14 grid, the one the position table is built for, whatever the input size.
        img = torch.rand(1, 3, 32, 32, device=device, dtype=dtype)
        vit = VisionTransformer(backbone=backbone_mock, num_heads=8).to(device, dtype)
        out = vit(img)
        assert out.shape == (1, 197, 128)
        assert len(vit.encoder_results) == 12

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    def test_adaptive_backbone_takes_other_sizes(self, device, dtype):
        # Adaptive pooling gives the 14 x 14 grid of a 224 input at every size, so the positions match the tokens:
        # 224 x 448 has a 14 x 28 grid before the pooling.
        backbone = nn.Sequential(nn.Conv2d(3, 64, 16, 16), nn.AdaptiveAvgPool2d((14, 14)))
        vit = VisionTransformer(image_size=224, num_heads=4, depth=1, backbone=backbone).to(device, dtype)

        assert vit(torch.rand(1, 3, 224, 448, device=device, dtype=dtype)).shape == (1, 197, 64)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    def test_backbone_rejects_other_token_grids(self, device, dtype):
        # A stride-16 backbone gives the 14 x 14 grid only for a 224 input. 112 x 448 gives 7 x 28, 196 tokens that
        # fit the table with misplaced positions.
        vit = VisionTransformer(image_size=224, num_heads=4, depth=1, backbone=nn.Conv2d(3, 64, 16, 16))
        vit = vit.to(device, dtype)
        assert vit(torch.rand(1, 3, 224, 224, device=device, dtype=dtype)).shape == (1, 197, 64)

        with pytest.raises(ValueError, match="14x14"):
            vit(torch.rand(1, 3, 112, 448, device=device, dtype=dtype))

    @pytest.mark.device_agnostic
    def test_from_config_pretrained(self):
        # vit_s/32 is the checkpoint whose Hub repository does not follow the URL pattern (#5226).
        model = VisionTransformer.from_config("vit_s/32", pretrained=True).eval()
        with torch.no_grad():
            out = model(torch.rand(1, 3, 224, 224))
        assert out.shape == (1, 50, 384)

    @pytest.mark.device_agnostic
    def test_from_config_mode(self, monkeypatch):
        state_dict = VisionTransformer.from_config("vit_ti/16").state_dict()
        monkeypatch.setattr("kornia.models.vit.load_state_dict_from_url", lambda *args, **kwargs: state_dict)

        # ``training`` of the model and of every submodule: ``{False}`` is evaluation mode throughout.
        assert {m.training for m in VisionTransformer.from_config("vit_ti/16", pretrained=True).modules()} == {False}
        assert {m.training for m in VisionTransformer.from_config("vit_ti/16").modules()} == {True}
        assert {m.training for m in VisionTransformer.from_config("vit_ti/16", pretrained=False).modules()} == {True}

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, (16, 192, 12, 3)),
            ({"patch_size": 8}, (8, 192, 12, 3)),
            ({"embed_dim": 96}, (16, 96, 12, 3)),
            ({"depth": 2}, (16, 192, 2, 3)),
            ({"num_heads": 6}, (16, 192, 12, 6)),
        ],
        ids=["preset", "patch_size", "embed_dim", "depth", "num_heads"],
    )
    def test_from_config_overrides(self, kwargs, expected):
        # The preset of vit_ti/16 only fills the arguments the caller leaves out.
        vit = VisionTransformer.from_config("vit_ti/16", image_size=32, **kwargs)
        patch_size, embed_dim, depth, num_heads = expected

        assert vit.patch_embedding.backbone.kernel_size == (patch_size, patch_size)
        assert len(vit.encoder.blocks) == depth
        # The number of heads does not show in any output or parameter shape.
        assert {m.num_heads for m in vit.modules() if hasattr(m, "num_heads")} == {num_heads}
        assert vit(torch.rand(1, 3, 32, 32)).shape == (1, (32 // patch_size) ** 2 + 1, embed_dim)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("kwargs", [{"num_heads": 6}, {"depth": 2}], ids=["same-shapes", "other-shapes"])
    def test_from_config_pretrained_keeps_variant(self, monkeypatch, kwargs):
        # num_heads changes no parameter shape, so the weights would load into a model that computes something else.
        preset = VisionTransformer.from_config("vit_ti/16", image_size=32).eval()
        monkeypatch.setattr("kornia.models.vit.load_state_dict_from_url", lambda *args, **kwargs: preset.state_dict())
        vit = VisionTransformer.from_config("vit_ti/16", pretrained=True, image_size=32, **kwargs)

        img = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            self.assert_close(vit(img), preset(img))

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("grid", [1, 2])
    def test_backbone_probe_preserves_batchnorm(self, grid):
        bn = nn.BatchNorm2d(3)
        bn.running_mean.fill_(2)
        bn.running_var.fill_(3)
        frozen = nn.BatchNorm2d(3).eval()
        backbone = nn.Sequential(nn.AdaptiveAvgPool2d(grid), bn, frozen)

        vit = VisionTransformer(image_size=8, depth=1, num_heads=1, backbone=backbone)

        self.assert_close(bn.running_mean, torch.full((3,), 2.0))
        self.assert_close(bn.running_var, torch.full((3,), 3.0))
        assert bn.num_batches_tracked.item() == 0
        assert backbone.training
        assert bn.training
        assert not frozen.training
        assert vit(torch.ones(2, 3, 8, 8)).shape == (2, grid**2 + 1, 3)
        assert bn.num_batches_tracked.item() == 1
        assert frozen.num_batches_tracked.item() == 0

    @pytest.mark.device_agnostic
    def test_failed_backbone_probe_preserves_batchnorm(self):
        bn = nn.BatchNorm2d(3)
        backbone = nn.Sequential(bn, nn.Conv2d(4, 3, 1), nn.Dropout().eval())
        original_modes = [module.training for module in backbone.modules()]

        with pytest.raises(RuntimeError, match="channels"):
            VisionTransformer(image_size=8, depth=1, num_heads=1, backbone=backbone)

        assert [module.training for module in backbone.modules()] == original_modes
        assert bn.num_batches_tracked.item() == 0

    @pytest.mark.device_agnostic
    def test_backbone_probe_preserves_spectral_norm(self):
        conv = nn.utils.parametrizations.spectral_norm(nn.Conv2d(3, 4, 1))
        weight = conv.parametrizations.weight
        spectral_norm = weight[0]
        with torch.no_grad():
            # For this weight, a training-mode probe would move _u to a uniform vector.
            weight.original.fill_(1)
            spectral_norm._u.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
            spectral_norm._v.fill_(3**-0.5)
        u = spectral_norm._u.clone()
        v = spectral_norm._v.clone()

        VisionTransformer(image_size=8, depth=1, num_heads=1, backbone=nn.Sequential(conv))

        assert torch.equal(spectral_norm._u, u)
        assert torch.equal(spectral_norm._v, v)
        assert conv.training
        assert spectral_norm.training

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    def test_backbone_probe_matches_device_and_dtype(self, device, dtype):
        backbone = nn.Conv2d(3, 64, 16, 16).to(device=device, dtype=dtype)
        vit = VisionTransformer(image_size=32, patch_size=16, embed_dim=64, depth=1, num_heads=2, backbone=backbone)
        vit = vit.to(device=device, dtype=dtype)
        out = vit(torch.rand(1, 3, 32, 32, device=device, dtype=dtype))
        assert out.shape == (1, 5, 64)

    @pytest.mark.device_agnostic
    def test_backbone_probe_meta_and_buffer_only(self):
        meta_backbone = nn.Conv2d(3, 64, 16, 16, device="meta")
        vit_meta = VisionTransformer(
            image_size=32, patch_size=16, embed_dim=64, depth=1, num_heads=2, backbone=meta_backbone
        )
        assert vit_meta.patch_embedding.out_channels == 64
        assert vit_meta.patch_embedding.grid_size == (2, 2)

        class BufferOnlyBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("scale", torch.ones(1, 4, 1, 1, dtype=torch.float64))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if x.dtype != self.scale.dtype:
                    raise TypeError(f"Expected {self.scale.dtype}, got {x.dtype}")
                return x.mean(dim=(-3, -2, -1), keepdim=True).expand(-1, 4, 2, 2) * self.scale

        vit_buf = VisionTransformer(
            image_size=32, patch_size=16, embed_dim=4, depth=1, num_heads=2, backbone=BufferOnlyBackbone()
        )
        assert vit_buf.patch_embedding.out_channels == 4
        assert vit_buf.patch_embedding.grid_size == (2, 2)

    @pytest.mark.device_agnostic
    def test_backbone_probe_mixed_dtype_fallback(self):
        class MixedDtypeBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = nn.Parameter(torch.ones(1, dtype=torch.float64))
                self.conv = nn.Conv2d(3, 8, 16, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x) * self.scale.to(dtype=x.dtype)

        vit = VisionTransformer(
            image_size=32, patch_size=16, embed_dim=8, depth=1, num_heads=2, backbone=MixedDtypeBackbone()
        )
        assert vit.patch_embedding.out_channels == 8
        assert vit.patch_embedding.grid_size == (2, 2)

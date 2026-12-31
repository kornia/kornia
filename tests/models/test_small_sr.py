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

import os

import pytest
import torch

from kornia.models.small_sr import SmallSRNet, SmallSRNetWrapper
from kornia.models.small_sr import url as small_sr_url

from testing.base import BaseTester
from testing.default_device import default_device


class TestSmallSRNet(BaseTester):
    """Test suite for SmallSRNet - the core super-resolution model."""

    def test_orthogonal_init(self, device, dtype):
        init_device = device
        if device.type == "mps":
            # Exercise the documented CPU construction path only on builds without native MPS QR.
            try:
                torch.linalg.qr(torch.eye(2, device=device, dtype=torch.float32))
            except NotImplementedError:
                init_device = torch.device("cpu")

        # At 8x, conv4 has 64 outputs like conv1 and conv2, but no ReLU follows it.
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with default_device(init_device):
                model = SmallSRNet(upscale_factor=8, pretrained=False)
            assert model.conv1.weight.device == init_device
            model.to(device)
        finally:
            torch.set_default_dtype(previous_dtype)

        # Orthogonal initialization gives gain**2 times the identity on the narrower side.
        for layer, gain_sq in ((model.conv1, 2), (model.conv2, 2), (model.conv3, 2), (model.conv4, 1)):
            weight = layer.weight.detach().flatten(1)
            assert weight.device == device
            assert weight.dtype == dtype
            if weight.size(0) > weight.size(1):
                weight = weight.T
            self.assert_close(weight @ weight.T, gain_sq * torch.eye(weight.size(0), dtype=dtype, device=weight.device))

    def test_smoke_upscale_factor_one(self, device, dtype):
        """Test that upscale_factor=1 works correctly (PixelShuffle acts as identity)."""
        # SmallSRNet doesn't validate upscale_factor, it just uses it in PixelShuffle
        # With upscale_factor=1, PixelShuffle acts as identity (no upscaling)
        model = SmallSRNet(upscale_factor=1, pretrained=False).to(device, dtype)
        assert model is not None

        # Test forward pass - should work without crashing
        x = torch.randn(1, 1, 32, 32, device=device, dtype=dtype)
        output = model(x)

        # With upscale_factor=1, output dimensions should match input dimensions
        assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"
        assert torch.isfinite(output).all()


class TestSmallSRNetWrapper(BaseTester):
    """Test suite for SmallSRNetWrapper - the RGB-input wrapper with color space conversion."""

    def test_exception_invalid_input_channels(self, device, dtype):
        """Test that SmallSRNetWrapper raises an error with wrong number of input channels."""
        model = SmallSRNetWrapper(upscale_factor=3, pretrained=False).to(device, dtype)

        # SmallSRNetWrapper expects 3 channel RGB input, rgb_to_ycbcr will raise ValueError
        x = torch.randn(1, 1, 16, 16, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="Input size must have a shape of"):
            model(x)

    # The forward has no branches on shape or factor: one non-square batch and one other factor cover it.
    @pytest.mark.parametrize(("upscale_factor", "batch_size", "height", "width"), [(3, 2, 32, 48), (4, 1, 48, 32)])
    def test_cardinality(self, device, dtype, upscale_factor, batch_size, height, width):
        """Test that output shape matches expected upscaled dimensions for RGB images."""
        model = SmallSRNetWrapper(upscale_factor=upscale_factor, pretrained=False).to(device, dtype)

        # randn: values outside [0, 1], negative ones included, must still come out finite.
        x = torch.randn(batch_size, 3, height, width, device=device, dtype=dtype)
        output = model(x)

        expected_shape = (batch_size, 3, height * upscale_factor, width * upscale_factor)
        assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
        assert torch.isfinite(output).all()

    @pytest.mark.slow
    def test_feature_pretrained_upscale_3x(self, device, dtype):
        """Test upscaling with pretrained weights (only available for upscale_factor=3)."""
        # Check if pretrained weights are cached to avoid network download attempts in offline CI
        cache_path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(small_sr_url))
        if not os.path.exists(cache_path):
            pytest.skip(f"Pretrained weights not cached at {cache_path}. Skipping to avoid network download.")

        model = SmallSRNetWrapper(upscale_factor=3, pretrained=True).to(device, dtype)
        x = torch.rand(1, 3, 224, 224, device=device, dtype=dtype)
        output = model(x)

        # Check output shape
        assert output.shape == (1, 3, 224 * 3, 224 * 3)

        # Pretrained model's inner SmallSRNet should be in eval mode
        assert not model.model.training

        # Output should be valid
        assert torch.isfinite(output).all()

    def test_feature_color_space_conversion(self, device, dtype):
        """Test that color space conversions (RGB->YCbCr->RGB) work correctly."""
        model = SmallSRNetWrapper(upscale_factor=2, pretrained=False).to(device, dtype)
        model.eval()

        x = torch.rand(1, 3, 32, 32, device=device, dtype=dtype)

        with torch.no_grad():
            # Get wrapper output
            wrapper_output = model(x)

            # Manually replicate the pipeline to verify correctness
            ycbcr = model.rgb_to_ycbcr(x)
            y, cb, cr = ycbcr.split(1, dim=1)
            out_y = model.model(y)
            out_cb = torch.nn.functional.interpolate(cb, scale_factor=2, mode="bicubic")
            out_cr = torch.nn.functional.interpolate(cr, scale_factor=2, mode="bicubic")
            out_ycbcr = torch.cat([out_y, out_cb, out_cr], dim=1)
            expected_output = model.ycbcr_to_rgb(out_ycbcr)

        # Wrapper output should match manual pipeline
        self.assert_close(wrapper_output, expected_output, rtol=1e-4, atol=1e-4)

    def test_gradcheck(self, device):
        """Test that gradients are computed correctly through the wrapper."""
        model = SmallSRNetWrapper(upscale_factor=2, pretrained=False).to(device, torch.float64)
        model.train()

        x = torch.randn(1, 3, 16, 16, device=device, dtype=torch.float64, requires_grad=True)

        self.gradcheck(model, (x,), nondet_tol=1e-4)

    def test_dynamo(self, device, dtype, torch_optimizer):
        """Test that the wrapper works with torch.compile."""
        model = SmallSRNetWrapper(upscale_factor=2, pretrained=False).to(device, dtype)
        x = torch.randn(1, 3, 64, 64, device=device, dtype=dtype)

        op = model
        op_optimized = torch_optimizer(model)

        actual = op(x)
        expected = op_optimized(x)

        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_feature_consistency_across_batch_sizes(self, device, dtype):
        """Test that processing images individually vs in batch produces consistent results."""
        model = SmallSRNetWrapper(upscale_factor=3, pretrained=False).to(device, dtype)
        model.eval()

        # Create two identical images
        x1 = torch.rand(1, 3, 64, 64, device=device, dtype=dtype)
        x2 = x1.clone()
        x_batch = torch.cat([x1, x2], dim=0)

        with torch.no_grad():
            output1 = model(x1)
            output2 = model(x2)
            output_batch = model(x_batch)

        # Individual processing should match batch processing. CUDA half convolutions accumulate in an order that
        # depends on the batch size, which moves an output by up to 0.0005 in float16 and 0.002 in bfloat16, while
        # half outputs differ from float32 ones by about 0.0015 and 0.012, so CUDA half dtypes use the default half
        # tolerance; CPU gives the same outputs for both.
        cuda_half = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
        tol = {} if cuda_half else {"rtol": 1e-4, "atol": 1e-4}
        self.assert_close(output1, output_batch[0:1], **tol)
        self.assert_close(output2, output_batch[1:2], **tol)


class TestSmallSRNetWeights:
    """``load_from_file`` reads a local checkpoint itself and sends a URL through the hub cache."""

    @pytest.mark.parametrize("spelling", ["absolute", "home"])
    def test_a_local_checkpoint_is_read(self, monkeypatch, tmp_path, spelling):
        source = SmallSRNet(upscale_factor=3, pretrained=False)
        path = tmp_path / "weights.pth"
        torch.save(source.state_dict(), path)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        loads = []
        real_load = torch.load
        monkeypatch.setattr(torch, "load", lambda *a, **kw: loads.append(kw.get("weights_only")) or real_load(*a, **kw))
        model = SmallSRNet(upscale_factor=3, pretrained=False).train()
        model.load_from_file(str(path) if spelling == "absolute" else "~/weights.pth")
        assert all(torch.equal(v, source.state_dict()[k]) for k, v in model.state_dict().items())
        assert not model.training
        # A local checkpoint is unpickled with weights_only=True, as the hub path does.
        assert loads == [True]

    def test_local_safetensors(self, monkeypatch, tmp_path):
        from kornia.models import small_sr

        source = SmallSRNet(upscale_factor=3, pretrained=False)
        path = tmp_path / "weights.safetensors"
        path.touch()
        monkeypatch.setattr(small_sr, "load_safetensors", lambda file: source.state_dict() if file == str(path) else {})
        model = SmallSRNet(upscale_factor=3, pretrained=False).train()
        model.load_from_file(str(path))
        assert all(torch.equal(v, source.state_dict()[k]) for k, v in model.state_dict().items())
        assert not model.training

    def test_a_url_goes_through_the_hub_cache(self, monkeypatch, tmp_path):
        from kornia.models import small_sr

        monkeypatch.chdir(tmp_path)
        source = SmallSRNet(upscale_factor=3, pretrained=False)
        calls = []

        def _load(url, **kwargs):
            # No model_dir and no file_name: the torch hub cache, under the URL's base name, which is the key
            # .github/download-models-weights.py prefetches it by.
            calls.append((url, kwargs.get("model_dir"), kwargs.get("file_name")))
            return source.state_dict()

        monkeypatch.setattr(small_sr, "load_state_dict_from_url", _load)
        model = SmallSRNet(upscale_factor=3, pretrained=True)
        # The torch hub cache: no ``model_dir`` overrides it.
        model.load_from_file(small_sr.url)
        assert calls == [(small_sr.urls, None, None), (small_sr.url, None, None)]
        assert all(torch.equal(v, source.state_dict()[k]) for k, v in model.state_dict().items())
        # Not cached under the working directory, where each new one downloaded the weights again.
        assert not any(tmp_path.iterdir())

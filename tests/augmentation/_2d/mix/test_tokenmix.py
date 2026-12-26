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

import pytest
import torch

from kornia.augmentation import TokenMix

from testing.base import BaseTester


class TestTokenMixPublicAPI(BaseTester):
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_convention_token_pixels_and_replay(self, device, dtype, same_on_batch):
        aug = TokenMix(num_tokens=2, same_on_batch=same_on_batch)
        image = torch.arange(32, device=device, dtype=dtype).reshape(2, 1, 4, 4) / 32
        original = image.clone()
        # Each token is 2x2. Copy the top-right token from image 1 into image 0.
        # Image 1 copies image 0's bottom-left token, or top-right for a shared mask.
        masks = [[[False, True], [False, False]], [[False, False], [True, False]]]
        if same_on_batch:
            masks[1] = masks[0]
        params = {
            "batch_prob": torch.ones(2, device=device, dtype=dtype),
            "forward_input_shape": torch.tensor(image.shape, device=device),
            "lam": torch.full((2,), 0.25, device=device, dtype=dtype),
            "num_mix_tokens": torch.ones(2, device=device, dtype=torch.long),
            "batch_perm": torch.tensor([1, 0], device=device),
            "token_mask": torch.tensor(masks, device=device),
        }
        # Hand-derived from arange(32).reshape(2, 1, 4, 4): replace only the
        # specified 2x2 rectangles with the partner's values, then divide by 32.
        first = [[0, 1, 18, 19], [4, 5, 22, 23], [8, 9, 10, 11], [12, 13, 14, 15]]
        second = (
            [[16, 17, 2, 3], [20, 21, 6, 7], [24, 25, 26, 27], [28, 29, 30, 31]]
            if same_on_batch
            else [[16, 17, 18, 19], [20, 21, 22, 23], [8, 9, 26, 27], [12, 13, 30, 31]]
        )
        expected = torch.tensor([[first], [second]], device=device, dtype=dtype) / 32

        output = aug(image, params=params)
        self.assert_close(output, expected)
        self.assert_close(image, original)
        assert output.device == image.device
        assert output.dtype == image.dtype
        self.assert_close(aug(image / 2, params=aug._params), expected / 2)

    def test_replay_different_inputs(self, device, dtype):
        aug = TokenMix(num_tokens=2)
        aug(torch.zeros(3, 1, 4, 6, device=device, dtype=dtype))
        params = aug._params
        # Each partner has a distinct constant value. A 2x2 grid gives 2x3 patches.
        image = torch.arange(3, device=device, dtype=dtype).view(3, 1, 1, 1).expand(3, 1, 4, 6)
        expected = image.clone()
        for i, row, col in params["token_mask"].nonzero().tolist():
            partner = int(params["batch_perm"][i])
            expected[i, :, 2 * row : 2 * row + 2, 3 * col : 3 * col + 3] = partner
        self.assert_close(aug(image, params=params), expected)

    def test_replay_token_count(self, device, dtype):
        aug = TokenMix(num_tokens=2)
        image = torch.arange(2, device=device, dtype=dtype).view(2, 1, 1, 1).expand(2, 1, 2, 2)
        params = aug.forward_parameters(image.shape)
        del params["token_mask"]
        params["num_mix_tokens"] = torch.tensor([1, 3])
        # Without a saved mask the first k tokens are replaced in row-major order.
        expected = torch.tensor([[[[1, 0], [0, 0]]], [[[0, 0], [0, 1]]]], device=device, dtype=dtype)
        self.assert_close(aug(image, params=params), expected)

    def test_batch_probability(self, device, dtype):
        x = torch.rand(4, 3, 32, 32, device=device, dtype=dtype)

        # p=0: never applied, output identical to input
        aug_0 = TokenMix(alpha=1.0, num_tokens=4, p=0.0)
        out_0 = aug_0(x)
        self.assert_close(out_0, x)

        # p=1: always applied
        aug_1 = TokenMix(alpha=1.0, num_tokens=4, p=1.0)
        out_1 = aug_1(x)
        assert out_1.shape == x.shape
        assert bool(aug_1._params["batch_prob"].all())

        # A constant gate would otherwise also pass the replay check.
        for same_on_batch in (False, True):
            seen = set()
            for seed in range(16):
                torch.manual_seed(seed)
                aug = TokenMix(alpha=1.0, num_tokens=4, p=0.5, same_on_batch=same_on_batch)
                out = aug(x)
                bp = aug._params["batch_prob"]
                assert (bp > 0.5).all() or (bp < 0.5).all()
                seen.add(bool((bp > 0.5).all()))
                if (bp < 0.5).all():
                    self.assert_close(out, x)
                # Replay verification
                out_replayed = aug(x, params=aug._params)
                self.assert_close(out, out_replayed)
            assert seen == {False, True}

    def test_shared_strength_and_partner_semantics(self, device, dtype):
        x = torch.rand(4, 3, 32, 32, device=device, dtype=dtype)

        # same_on_batch=True: shared lam and token count across batch
        aug_shared = TokenMix(alpha=1.0, num_tokens=4, p=1.0, same_on_batch=True)
        out_shared = aug_shared(x)
        params_shared = aug_shared._params
        assert (params_shared["num_mix_tokens"] == params_shared["num_mix_tokens"][0]).all()
        assert (params_shared["lam"] == params_shared["lam"][0]).all()

        # Valid partner permutation (a permutation of 0..B-1 without self-pairing for B > 1)
        perm = params_shared["batch_perm"]
        assert torch.equal(torch.sort(perm).values, torch.arange(4, device=perm.device))
        assert not (perm == torch.arange(4, device=perm.device)).any()

        # Shared token mask across batch when same_on_batch=True
        assert "token_mask" in params_shared
        assert torch.equal(params_shared["token_mask"], params_shared["token_mask"][0].repeat(4, 1, 1))

        # Independent sampling when same_on_batch=False
        torch.manual_seed(42)
        aug_indep = TokenMix(alpha=1.0, num_tokens=4, p=1.0, same_on_batch=False)
        aug_indep(x)
        params_indep = aug_indep._params
        assert params_indep["num_mix_tokens"].shape == torch.Size([4])

        # Replay without consuming RNG
        state_before = torch.get_rng_state()
        out_replayed = aug_shared(x, params=params_shared)
        state_after = torch.get_rng_state()
        assert torch.equal(state_before, state_after)
        self.assert_close(out_shared, out_replayed)

    def test_empty_singleton_and_keepdim(self, device, dtype):
        aug = TokenMix(alpha=1.0, num_tokens=4, p=1.0)

        # Empty batch (0, 3, 32, 32)
        x_empty = torch.empty(0, 3, 32, 32, device=device, dtype=dtype)
        out_empty = aug(x_empty)
        assert out_empty.shape == x_empty.shape
        assert out_empty.device == x_empty.device
        assert out_empty.dtype == x_empty.dtype

        # Singleton batch (1, 3, 32, 32) - paired with itself, output == input
        x_single = torch.rand(1, 3, 32, 32, device=device, dtype=dtype)
        out_single = aug(x_single)
        assert out_single.shape == x_single.shape
        self.assert_close(out_single, x_single)

        # Unbatched input with keepdim=True (3, 32, 32)
        aug_keepdim = TokenMix(alpha=1.0, num_tokens=4, p=1.0, keepdim=True)
        x_unbatched = torch.rand(3, 32, 32, device=device, dtype=dtype)
        out_unbatched = aug_keepdim(x_unbatched)
        assert out_unbatched.shape == x_unbatched.shape
        assert out_unbatched.device == x_unbatched.device
        assert out_unbatched.dtype == x_unbatched.dtype

    def test_gradient_with_replay(self, device, dtype):
        if dtype not in (torch.float32, torch.float64):
            pytest.skip("Gradient check requires float32 or float64")
        aug = TokenMix(alpha=1.0, num_tokens=4, p=1.0)
        x = torch.rand(2, 3, 16, 16, device=device, dtype=dtype, requires_grad=True)
        out = aug(x)
        assert out.shape == x.shape
        params = aug._params
        out_replayed = aug(x, params=params)
        out_replayed.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


@pytest.mark.parametrize(
    "batch_size,channels,height,width,num_tokens",
    [
        (4, 3, 32, 32, 4),
        (2, 1, 16, 16, 2),
    ],
)
def test_tokenmix_shape_and_type(batch_size, channels, height, width, num_tokens):
    aug = TokenMix(alpha=1.0, num_tokens=num_tokens, p=1.0)
    x = torch.rand(batch_size, channels, height, width)
    out = aug(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype


def test_tokenmix_params_keys():
    aug = TokenMix(alpha=1.0, num_tokens=4)
    x = torch.rand(4, 3, 32, 32)
    params = aug.generate_parameters(x.shape)
    assert "lam" in params
    assert "num_mix_tokens" in params
    assert "batch_perm" in params
    assert "token_mask" in params
    assert params["lam"].shape[0] == 4
    assert params["batch_perm"].shape[0] == 4
    assert params["token_mask"].shape == (4, 4, 4)


@pytest.mark.parametrize("num_tokens", [0, -1])
def test_tokenmix_invalid_grid(num_tokens):
    with pytest.raises(ValueError, match="num_tokens must be positive"):
        TokenMix(num_tokens=num_tokens, p=0.0)


def test_tokenmix_grad():
    aug = TokenMix(alpha=1.0, num_tokens=4, p=1.0)
    x = torch.rand(2, 3, 16, 16, requires_grad=True)
    out = aug(x)
    out.sum().backward()
    assert x.grad is not None


def test_tokenmix_onnx_exportable():
    aug = TokenMix(num_tokens=4)
    assert not aug.exportable
    assert not TokenMix.ONNX_EXPORTABLE


def test_tokenmix_spatial_validation_before_gate():
    # Spatial checks must fail regardless of probability gate (p=0, p=0.5, p=1.0)
    for p_val in [0.0, 0.5, 1.0]:
        aug = TokenMix(num_tokens=5, p=p_val)
        x_invalid = torch.rand(2, 1, 16, 16)
        with pytest.raises(ValueError, match="divisible"):
            aug(x_invalid)

    # Spatial check fails in generate_parameters
    aug = TokenMix(num_tokens=5, p=1.0)
    with pytest.raises(ValueError, match="divisible"):
        aug.generate_parameters(torch.Size([2, 1, 16, 16]))

    # num_tokens exceeds spatial dimension
    aug_large = TokenMix(num_tokens=64, p=0.0)
    with pytest.raises(ValueError, match="exceeds"):
        aug_large(torch.rand(2, 1, 16, 16))

    # Replay with supplied parameters whose gate is disabled (batch_prob=0)
    aug_valid = TokenMix(num_tokens=4, p=1.0)
    valid_params = aug_valid.forward_parameters(torch.Size([2, 1, 16, 16]))
    valid_params["batch_prob"] = torch.zeros(2)
    # Applying invalid spatial size with disabled gate must still fail
    x_bad = torch.rand(2, 1, 18, 18)
    with pytest.raises(ValueError, match="divisible"):
        aug_valid(x_bad, params=valid_params)


def test_tokenmix_rng_device_and_dtype_migration():
    # float64 dtype migration
    aug = TokenMix(num_tokens=2).to(dtype=torch.float64)
    params = aug.forward_parameters(torch.Size([2, 1, 4, 4]))
    assert params["lam"].dtype == torch.float64
    assert params["batch_prob"].dtype == torch.float64
    assert params["token_mask"].dtype == torch.bool
    assert params["lam"].device == torch.device("cpu")
    assert params["batch_perm"].device == torch.device("cpu")
    assert params["token_mask"].device == torch.device("cpu")

    # set_rng_device_and_dtype
    aug.set_rng_device_and_dtype(torch.device("cpu"), torch.float32)
    params_f32 = aug.forward_parameters(torch.Size([2, 1, 4, 4]))
    assert params_f32["lam"].dtype == torch.float32

    # Empty batch respects device and dtype
    aug_empty = TokenMix(num_tokens=2).to(dtype=torch.float64)
    params_empty = aug_empty.generate_parameters(torch.Size([0, 1, 4, 4]))
    assert params_empty["lam"].dtype == torch.float64
    assert params_empty["lam"].device == torch.device("cpu")
    assert params_empty["num_mix_tokens"].device == torch.device("cpu")
    assert params_empty["batch_perm"].device == torch.device("cpu")
    assert params_empty["token_mask"].device == torch.device("cpu")

    # Reseeding reproducibility
    torch.manual_seed(123)
    aug_seed1 = TokenMix(num_tokens=2)
    p_seed1 = aug_seed1.forward_parameters(torch.Size([2, 1, 4, 4]))
    torch.manual_seed(123)
    aug_seed2 = TokenMix(num_tokens=2)
    p_seed2 = aug_seed2.forward_parameters(torch.Size([2, 1, 4, 4]))
    assert torch.equal(p_seed1["lam"], p_seed2["lam"])
    assert torch.equal(p_seed1["batch_perm"], p_seed2["batch_perm"])
    assert torch.equal(p_seed1["token_mask"], p_seed2["token_mask"])

    # Optional accelerator device migration (CUDA or MPS if present)
    dev_names = []
    if torch.cuda.is_available():
        dev_names.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev_names.append("mps")
    for dev_name in dev_names:
        dev = torch.device(dev_name)
        aug_dev = TokenMix(num_tokens=2).to(device=dev)
        p_dev = aug_dev.forward_parameters(torch.Size([2, 1, 4, 4]))
        assert p_dev["lam"].device.type == dev.type
        assert p_dev["batch_perm"].device.type == dev.type
        assert p_dev["token_mask"].device.type == dev.type
        assert p_dev["num_mix_tokens"].device.type == dev.type

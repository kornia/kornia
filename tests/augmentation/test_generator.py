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

"""Explicit augmentation RNG streams and their isolation from global state."""

import concurrent.futures
import copy
import inspect
import io
import pickle
from unittest import mock

import pytest
import torch

import kornia.augmentation as K
from kornia.augmentation.base import _BasicAugmentationBase
from kornia.augmentation.random_generator import AffineGenerator, Rotation90Generator
from kornia.augmentation.utils import _adapted_rsampling

from testing.augmentation.sync_registry import AUG_CASES, EXCLUDED
from testing.base import BaseTester


def _equal_params(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal_params(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _equal_params(a, b)
    else:
        assert left == right


_REGISTRATION_PATHS = [
    "append",
    "replace",
    "setattr",
    "add_module",
    "fresh",
    "register_module",
    "set_submodule",
    "insert_end",
    "insert_start",
    "insert_negative",
    "extend",
    "iadd",
]


def _register_late_child(seq, registration, child):
    if registration == "append":
        seq.append(child)
    elif registration == "replace":
        seq[0] = child
    elif registration == "setattr":
        setattr(seq, next(iter(seq._modules)), child)
    elif registration == "add_module":
        seq.add_module(next(iter(seq._modules)), child)
    elif registration == "fresh":
        seq.aug = child
    elif registration == "register_module":
        seq.register_module("aug", child)
    elif registration == "set_submodule":
        seq.set_submodule("aug", child)
    elif registration == "insert_end":
        seq.insert(len(seq), child)
    elif registration == "insert_start":
        seq.insert(0, child)
    elif registration == "insert_negative":
        seq.insert(-1, child)
    elif registration == "extend":
        seq.extend([child])
    elif registration == "iadd":
        seq += torch.nn.Sequential(child)


_CASES = [case for case in AUG_CASES if case.kind in ("2d", "3d", "mix") and case.name in K.__all__]


class TestExplicitGenerator(BaseTester):
    def test_registry_covers_exported_augmentations(self):
        """Every concrete built-in with stream support has a parameter-sampling case."""
        exported = {
            name
            for name in K.__all__
            if inspect.isclass(aug := getattr(K, name))
            and issubclass(aug, _BasicAugmentationBase)
            and EXCLUDED.get(name) != "abstract base"
            and aug._supports_explicit_generator
        }
        assert {case.name for case in _CASES} == exported

    def _assert_parameter_draws_match_global_stream(self, case, same_on_batch, sampling_device, dtype):
        """An explicit stream replaces the generator, not the sampling algorithm or draw order."""
        aug = case.build()
        aug.p = 0.5
        aug.same_on_batch = same_on_batch
        aug.set_rng_device_and_dtype(torch.device(sampling_device), dtype)
        shape = torch.Size((4, 3, 8, 32, 32) if case.kind == "3d" else (4, 3, 32, 32))
        torch.manual_seed(123)
        # Some CUDA-configured samplers mix global CPU and CUDA draws; an explicit stream owns both.
        kwargs = (
            {"generator": torch.Generator(device=sampling_device).manual_seed(123)}
            if sampling_device.type == "cuda"
            else {}
        )
        expected = aug.forward_parameters(shape, **kwargs)
        torch.manual_seed(789)
        before = torch.random.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        actual = aug.forward_parameters(shape, generator=torch.Generator(device=sampling_device).manual_seed(123))
        _equal_params(actual, expected)
        assert torch.equal(before, torch.random.get_rng_state())
        if cuda_before is not None:
            assert torch.equal(cuda_before, torch.cuda.get_rng_state())
        assert aug._generator is None

    @pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_parameter_draws_match_global_stream_without_consuming_it_cpu(self, case, same_on_batch, dtype):
        self._assert_parameter_draws_match_global_stream(case, same_on_batch, torch.device("cpu"), dtype)

    @pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
    @pytest.mark.parametrize("same_on_batch", [False, True])
    @pytest.mark.applies_to(devices=("cuda",), reason="CUDA sampling requires the CUDA test device")
    def test_parameter_draws_match_global_stream_without_consuming_it_cuda(self, case, same_on_batch, device, dtype):
        self._assert_parameter_draws_match_global_stream(case, same_on_batch, device, dtype)

    @pytest.mark.parametrize(
        ("factory", "parameter"),
        [
            pytest.param(lambda: K.RandomAffine(180.0, p=1.0), "angle", id="affine"),
            pytest.param(lambda: K.RandomRotation90((0, 3), p=1.0), "times", id="rotation90"),
        ],
    )
    def test_issue_reproduction_4427(self, factory, parameter, device, dtype):
        """Call-local streams control the sampled transform and reproduce it from the same seed."""
        x = torch.linspace(0, 1, 256, device=device, dtype=dtype).reshape(4, 1, 8, 8)
        aug = factory()
        a = aug(x, generator=torch.Generator().manual_seed(1))
        draw = aug._params[parameter].clone()
        b = aug(x, generator=torch.Generator().manual_seed(2))
        assert not torch.equal(draw, aug._params[parameter])
        assert not torch.equal(a, b)
        self.assert_close(a, aug(x, generator=torch.Generator().manual_seed(1)))

    @pytest.mark.parametrize("same_on_batch", [False, True])
    @pytest.mark.parametrize("override", [False, True])
    def test_grid_distortion_forward_generator_and_replay(self, device, dtype, same_on_batch, override):
        """Both ordinary and overridden grid draws use the same explicit stream without touching global RNG."""
        image = torch.linspace(0, 1, 256, device=device, dtype=dtype).reshape(4, 1, 8, 8)
        aug = K.RandomGridDistortion(p=1.0, same_on_batch=same_on_batch)
        kwargs = {"num_steps": 3, "distort_limit": (-0.2, 0.4)} if override else {}
        torch.manual_seed(123)
        expected = aug(image, **kwargs)
        expected_params = aug._params
        torch.manual_seed(789)
        before = torch.random.get_rng_state().clone()
        actual = aug(image, generator=torch.Generator().manual_seed(123), **kwargs)
        self.assert_close(actual, expected, rtol=0, atol=0)
        _equal_params(aug._params, expected_params)
        assert aug._generator is None
        assert torch.equal(before, torch.random.get_rng_state())

        aug.set_generator(torch.Generator().manual_seed(123))
        self.assert_close(aug(image, **kwargs), expected, rtol=0, atol=0)
        _equal_params(aug._params, expected_params)
        replay = torch.Generator().manual_seed(42)
        replay_state = replay.get_state().clone()
        self.assert_close(aug(image, params=expected_params, generator=replay, **kwargs), expected, rtol=0, atol=0)
        assert torch.equal(replay.get_state(), replay_state)
        assert torch.equal(before, torch.random.get_rng_state())

    @pytest.mark.parametrize("sampling_device", ["cpu", "cuda"])
    @pytest.mark.applies_to(
        when=lambda p: p["sampling_device"] == "cpu" or p["device_name"] == "cuda",
        reason="CUDA sampling requires the CUDA test device",
    )
    def test_nested_random_apply_and_replay(self, sampling_device, device, dtype):
        """Order selection, gates, noise, and nested children share the call's stream."""
        x = torch.linspace(0, 1, 768, device=device, dtype=dtype).reshape(4, 3, 8, 8)
        seq = K.AugmentationSequential(
            K.ImageSequential(
                K.RandomHorizontalFlip(p=0.5), K.RandomGaussianNoise(p=1.0), K.RandomRotation90((0, 3), p=1.0)
            ),
            K.RandomAffine(30.0, p=0.5),
            K.ColorJitter(0.2, 0.2, 0.2, 0.2),
            random_apply=(2, 3),
        )
        seq.to(device=sampling_device, dtype=dtype)
        before = torch.random.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        expected = seq(x, generator=torch.Generator(device=sampling_device).manual_seed(20))
        params = seq._params
        assert "ImageSequential_0" in [param.name for param in params]
        assert torch.equal(before, torch.random.get_rng_state())
        torch.rand(17)
        actual = seq(x, generator=torch.Generator(device=sampling_device).manual_seed(20))
        assert torch.equal(expected, actual)
        generator = torch.Generator(device=sampling_device).manual_seed(42)
        state = generator.get_state().clone()
        assert torch.equal(seq(x, params=params, generator=generator), expected)
        assert torch.equal(generator.get_state(), state)
        if cuda_before is not None:
            assert torch.equal(cuda_before, torch.cuda.get_rng_state())
        assert not torch.equal(before, torch.random.get_rng_state())  # only the unrelated draw consumed it

    @pytest.mark.parametrize("persistent", [False, True])
    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Native streams need a CPU or CUDA device")
    def test_rotation90_generator_stream(self, persistent, device, dtype):
        """The standalone quarter-turn sampler accepts persistent and call-local streams."""
        sampler = Rotation90Generator((0, 3)).to(device=device, dtype=dtype)
        stream = torch.Generator(device=device).manual_seed(13)
        if persistent:
            sampler.set_generator(stream)
        before = torch.random.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        expected = sampler((8, 3, 16, 16), **({} if persistent else {"generator": stream}))
        stream.manual_seed(13)
        actual = sampler((8, 3, 16, 16), **({} if persistent else {"generator": stream}))
        _equal_params(actual, expected)
        assert torch.equal(before, torch.random.get_rng_state())
        if cuda_before is not None:
            assert torch.equal(cuda_before, torch.cuda.get_rng_state())
        assert sampler._generator is (stream if persistent else None)

    def test_persistent_streams_and_temporary_override(self):
        """A per-call override restores different persistent streams on shared descendants."""
        child = K.RandomAffine(90.0, p=1.0).set_generator(torch.Generator().manual_seed(3))
        seq = K.ImageSequential(child).set_generator(torch.Generator().manual_seed(7))
        child_generator = torch.Generator().manual_seed(11)
        child.set_generator(child_generator)
        outer_generator = seq._generator
        state = child_generator.get_state().clone()
        seq.forward_parameters(torch.Size((2, 1, 8, 8)), generator=torch.Generator().manual_seed(29))
        assert seq._generator is outer_generator
        assert child._generator is child_generator
        assert torch.equal(state, child_generator.get_state())
        seq.set_generator(None)
        assert all(m._generator is None for m in seq.modules() if hasattr(m, "_generator"))

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("registration", _REGISTRATION_PATHS)
    @pytest.mark.parametrize("nested", [False, True])
    def test_child_added_after_set_generator_inherits_container_stream(
        self, container, registration, nested, device, dtype
    ):
        """Every registration path binds the child and its sampler to the persistent stream."""
        image = torch.linspace(0, 1, 384, device=device, dtype=dtype).reshape(2, 3, 8, 8)

        stream = torch.Generator().manual_seed(23)
        affine = K.RandomAffine(90.0, p=1.0)
        late = K.ImageSequential(affine) if nested else affine
        seq = container(K.RandomHorizontalFlip(p=0.5)).set_generator(stream)
        _register_late_child(seq, registration, late)
        assert late._generator is stream
        assert affine._generator is stream
        assert affine._param_generator._generator is stream

        before = torch.random.get_rng_state().clone()
        state = stream.get_state().clone()
        actual = seq(image)
        assert torch.equal(before, torch.random.get_rng_state())
        assert not torch.equal(state, stream.get_state())
        reference = K.RandomAffine(90.0, p=1.0)
        reference = K.ImageSequential(reference) if nested else reference
        flip = K.RandomHorizontalFlip(p=0.5)
        if registration in ("replace", "setattr", "add_module"):
            children = [reference]
        elif registration in ("insert_start", "insert_negative"):
            children = [reference, flip]
        else:
            children = [flip, reference]
        expected_seq = container(*children).set_generator(torch.Generator().manual_seed(23))
        self.assert_close(actual, expected_seq(image), rtol=0, atol=0)

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("registration", _REGISTRATION_PATHS)
    @pytest.mark.parametrize("unsupported", ["opted_out", "policy", "wrapped_policy"])
    def test_rejected_late_child_does_not_change_container_membership(self, container, registration, unsupported):
        """A rejected child leaves the previous sequence, generators and membership intact."""

        class OptedOut(K.RandomAffine):
            _supports_explicit_generator = False

        original = K.RandomHorizontalFlip(p=1.0)
        stream = torch.Generator().manual_seed(3)
        seq = container(original).set_generator(stream)
        from kornia.augmentation.auto import RandAugment

        if unsupported == "opted_out":
            rejected = K.ImageSequential(OptedOut(45.0))
            match = "OptedOut"
        elif unsupported == "policy":
            rejected = RandAugment(n=1, m=5)
            match = "RandAugment"
        else:
            rejected = torch.nn.Sequential(RandAugment(n=1, m=5))
            match = "RandAugment"
        name = next(iter(seq._modules))
        state = stream.get_state().clone()
        with pytest.raises(NotImplementedError, match=match):
            _register_late_child(seq, registration, rejected)
        assert list(seq._modules) == [name]
        assert seq[0] is original
        assert original._generator is stream
        assert all(m._generator is None for m in rejected.modules() if hasattr(m, "_generator"))
        assert torch.equal(state, stream.get_state())

    def test_late_plain_wrapper_inherits_stream(self, device, dtype):
        """A plain PyTorch wrapper can contain a built-in child that samples on forward."""
        stream = torch.Generator().manual_seed(7)
        seq = K.ImageSequential(K.RandomHorizontalFlip(p=1.0)).set_generator(stream)
        child = K.RandomAffine(30.0, p=1.0)
        seq.aug = torch.nn.Sequential(child)
        assert child._generator is stream
        before, state = torch.random.get_rng_state(), stream.get_state()
        seq(torch.ones(2, 1, 8, 8, device=device, dtype=dtype))
        assert torch.equal(before, torch.random.get_rng_state())
        assert not torch.equal(state, stream.get_state())

    def test_rejected_attribute_registration_restores_buffer(self):
        """Replacing a non-persistent buffer with a rejected child restores the buffer."""
        from kornia.augmentation.auto import RandAugment

        seq = K.ImageSequential(K.RandomHorizontalFlip(p=1.0)).set_generator(torch.Generator())
        buffer = torch.tensor(1.0)
        seq.register_buffer("slot", buffer, persistent=False)
        with pytest.raises(NotImplementedError, match="RandAugment"):
            seq.slot = RandAugment(n=1, m=5)
        assert seq.slot is buffer
        assert "slot" not in seq._modules
        assert "slot" not in seq.state_dict()

    def test_registration_keeps_existing_child_override_and_insert_order(self):
        """Only the incoming subtree is rebound, even when inserted before existing names."""
        first, second = K.RandomHorizontalFlip(p=1.0), K.RandomVerticalFlip(p=1.0)
        stream = torch.Generator().manual_seed(7)
        seq = K.ImageSequential(first, second).set_generator(stream)
        override = torch.Generator().manual_seed(19)
        first.set_generator(override)
        names = list(seq._modules)
        child = K.RandomAffine(30.0, p=1.0)
        seq.insert(1, child)
        assert list(seq) == [first, child, second]
        assert [name for name in seq._modules if name in names] == names
        assert first._generator is override
        assert second._generator is stream
        assert child._generator is stream

    def test_insert_unbound_preserves_named_order(self):
        """Insertion of an unbound sequence also preserves the existing children and their streams."""
        first, second = K.RandomHorizontalFlip(p=1.0), K.RandomVerticalFlip(p=1.0)
        seq = K.ImageSequential(first, second)
        names = list(seq._modules)
        independent = torch.Generator().manual_seed(19)
        child = K.RandomAffine(30.0, p=1.0).set_generator(independent)
        assert seq.insert(-1, child) is seq
        assert list(seq) == [first, child, second]
        assert [name for name in seq._modules if name in names] == names
        assert child._generator is independent
        with pytest.raises(IndexError):
            seq.insert(4, K.RandomAffine(30.0))
        with pytest.raises(TypeError):
            seq.insert(0.5, K.RandomAffine(30.0))
        assert list(seq) == [first, child, second]

    def test_late_custom_set_generator_override_rejection_rolls_back(self):
        """A custom augmentation's own stream setter still runs and rolls back on rejection."""

        class Rejecting(K.RandomAffine):
            def set_generator(self, generator):
                super().set_generator(generator)
                raise NotImplementedError("custom rejection")

        seq = K.ImageSequential(K.RandomHorizontalFlip(p=1.0)).set_generator(torch.Generator())
        original = seq[0]
        child = Rejecting(30.0)
        with pytest.raises(NotImplementedError, match="custom rejection"):
            seq[0] = child
        assert seq[0] is original
        assert child._generator is None
        assert child._param_generator._generator is None

    @pytest.mark.parametrize("registration", ["fresh", "append", "insert_end", "replace"])
    def test_registration_hook_binds_actual_child(self, registration):
        """PyTorch registration hooks can substitute a different module for the proposed child."""
        from torch.nn.modules.module import register_module_module_registration_hook

        stream = torch.Generator().manual_seed(7)
        seq = K.ImageSequential(K.RandomHorizontalFlip(p=1.0)).set_generator(stream)
        child, substitute = K.RandomAffine(30.0), K.RandomAffine(60.0)
        with register_module_module_registration_hook(
            lambda parent, name, module: substitute if parent is seq and module is child else None
        ):
            _register_late_child(seq, registration, child)
        assert substitute in list(seq)
        assert substitute._generator is stream
        assert child._generator is None

    def test_registration_hook_rejected_substitute_restores_membership(self):
        from torch.nn.modules.module import register_module_module_registration_hook

        from kornia.augmentation.auto import RandAugment

        stream = torch.Generator().manual_seed(7)
        seq = K.ImageSequential(K.RandomHorizontalFlip(p=1.0)).set_generator(stream)
        original = seq[0]
        child, rejected = K.RandomAffine(30.0), RandAugment(n=1, m=5)
        with (
            register_module_module_registration_hook(
                lambda parent, name, module: rejected if parent is seq and module is child else None
            ),
            pytest.raises(NotImplementedError, match="RandAugment"),
        ):
            seq[0] = child
        assert len(seq) == 1
        assert seq[0] is original
        assert child._generator is None

    def test_nested_set_submodule_uses_inner_container_stream(self):
        inner = K.ImageSequential(K.RandomHorizontalFlip(p=1.0))
        outer = K.ImageSequential(inner).set_generator(torch.Generator().manual_seed(7))
        override = torch.Generator().manual_seed(19)
        inner.set_generator(override)
        replacement = K.RandomAffine(30.0, p=1.0)
        outer.set_submodule(f"{next(iter(outer._modules))}.fresh", replacement)
        assert replacement._generator is override
        assert replacement._param_generator._generator is override

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("replacement", [False, True])
    @pytest.mark.parametrize("inner_stream", ["outer", "override", "unbound"])
    def test_deep_set_submodule_through_plain_wrapper(self, container, replacement, inner_stream, device, dtype):
        """A public nested registration inherits the closest Kornia ancestor's stream, if any."""
        old = K.RandomHorizontalFlip(p=1.0)
        plain = torch.nn.Sequential(torch.nn.Sequential(old))
        inner = K.ImageSequential(plain)
        outer = container(inner).set_generator(torch.Generator().manual_seed(7))
        if inner_stream == "override":
            inner.set_generator(torch.Generator().manual_seed(19))
        elif inner_stream == "unbound":
            inner.set_generator(None)
        stream = inner._generator
        prefix = f"{next(iter(outer._modules))}.{next(iter(inner._modules))}.0"
        child = K.RandomAffine(30.0, p=1.0)
        outer.set_submodule(f"{prefix}.{'0' if replacement else 'fresh'}", child)
        assert child._generator is stream
        assert child._param_generator._generator is stream
        if stream is not None:
            before, state = torch.random.get_rng_state().clone(), stream.get_state().clone()
            outer(torch.ones(2, 1, 8, 8, device=device, dtype=dtype))
            assert torch.equal(before, torch.random.get_rng_state())
            assert not torch.equal(state, stream.get_state())
        if not replacement:
            assert plain[0][0] is old
            assert old._generator is stream

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("replacement", [False, True])
    @pytest.mark.parametrize("via_hook", [False, True])
    def test_deep_set_submodule_rejects_unsupported_without_mutation(self, container, replacement, via_hook):
        from torch.nn.modules.module import register_module_module_registration_hook

        from kornia.augmentation.auto import RandAugment

        old = K.RandomHorizontalFlip(p=1.0)
        leaf = torch.nn.Sequential(old)
        seq = container(torch.nn.Sequential(leaf)).set_generator(torch.Generator().manual_seed(7))
        stream = seq._generator
        prefix = f"{next(iter(seq._modules))}.0"
        target = f"{prefix}.{'0' if replacement else 'fresh'}"
        rejected = RandAugment(n=1, m=5)
        proposed = K.RandomAffine(30.0) if via_hook else rejected
        state, global_state = stream.get_state().clone(), torch.random.get_rng_state().clone()
        with (
            register_module_module_registration_hook(
                lambda parent, name, module: rejected if via_hook and parent is leaf and module is proposed else None
            ),
            pytest.raises(NotImplementedError, match="RandAugment"),
        ):
            seq.set_submodule(target, proposed)
        assert list(leaf._modules) == ["0"]
        assert leaf[0] is old
        assert old._generator is stream
        assert torch.equal(state, stream.get_state())
        assert torch.equal(global_state, torch.random.get_rng_state())
        if via_hook:
            assert proposed._generator is None

    def test_deep_set_submodule_binds_hook_substitution(self):
        from torch.nn.modules.module import register_module_module_registration_hook

        leaf = torch.nn.Sequential(K.RandomHorizontalFlip(p=1.0))
        stream = torch.Generator().manual_seed(7)
        seq = K.ImageSequential(leaf).set_generator(stream)
        child, substitute = K.RandomAffine(30.0), K.RandomAffine(60.0)
        target = f"{next(iter(seq._modules))}.fresh"
        with register_module_module_registration_hook(
            lambda parent, name, module: substitute if parent is leaf and module is child else None
        ):
            seq.set_submodule(target, child)
        assert leaf.fresh is substitute
        assert substitute._generator is stream
        assert substitute._param_generator._generator is stream
        assert child._generator is None

    def test_deep_set_submodule_preserves_pytorch_validation(self):
        import inspect

        leaf = torch.nn.Sequential(K.RandomHorizontalFlip(p=1.0))
        seq = K.ImageSequential(leaf).set_generator(torch.Generator().manual_seed(7))
        prefix = next(iter(seq._modules))
        original = leaf[0]
        child = K.RandomAffine(30.0)
        with pytest.raises(AttributeError):
            seq.set_submodule(f"{prefix}.missing.child", child)
        if "strict" in inspect.signature(torch.nn.Module.set_submodule).parameters:
            with pytest.raises(AttributeError):
                seq.set_submodule(f"{prefix}.fresh", child, strict=True)
            assert not hasattr(leaf, "fresh")
            assert child._generator is None
            seq.set_submodule(f"{prefix}.0", child, strict=True)
            assert leaf[0] is child
            assert child._generator is seq._generator
        else:
            assert leaf[0] is original

    def test_direct_plain_wrapper_mutation_requires_stream_rebind(self):
        """Ordinary torch containers cannot notify Kornia of their own direct attribute writes."""
        leaf = torch.nn.Sequential(K.RandomHorizontalFlip(p=1.0))
        stream = torch.Generator().manual_seed(7)
        seq = K.ImageSequential(leaf).set_generator(stream)
        child = K.RandomAffine(30.0, p=1.0)
        leaf.aug = child
        seq.set_generator(stream)
        before, state = torch.random.get_rng_state().clone(), stream.get_state().clone()
        seq(torch.ones(2, 1, 8, 8))
        assert torch.equal(before, torch.random.get_rng_state())
        assert not torch.equal(state, stream.get_state())

    @pytest.mark.parametrize("serialization", ["deepcopy", "pickle", "torch"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_copy_with_learnable_range(self, serialization, nested, device, dtype):
        """A copy retains its stream and differentiates through its own learnable range."""
        bounds = torch.nn.Parameter(torch.tensor([0.8, 1.2], device=device, dtype=dtype))
        aug = K.RandomBrightness(bounds, p=1.0)
        module = K.ImageSequential(aug) if nested else aug
        module.set_generator(torch.Generator().manual_seed(3))
        image = torch.full((2, 1, 4, 4), 0.25, device=device, dtype=dtype)
        global_state = torch.random.get_rng_state().clone()
        module(image)

        with torch.no_grad():
            if serialization == "deepcopy":
                clone = copy.deepcopy(module)
            elif serialization == "pickle":
                clone = pickle.loads(pickle.dumps(module))  # noqa: S301
            else:
                buffer = io.BytesIO()
                torch.save(module, buffer)
                buffer.seek(0)
                clone = torch.load(buffer, weights_only=False)

        assert clone._generator is not module._generator
        assert torch.equal(clone._generator.get_state(), module._generator.get_state())
        child = clone[0] if nested else clone
        assert child._generator is clone._generator
        assert child._param_generator._generator is clone._generator
        expected = module(image)
        expected_grad = torch.autograd.grad(expected.sum(), bounds)[0]
        original_state = module._generator.get_state().clone()
        actual = clone(image)
        self.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(original_state, module._generator.get_state())
        assert torch.equal(global_state, torch.random.get_rng_state())
        actual.sum().backward()
        (copied_bounds,) = clone.parameters()
        assert copied_bounds is not bounds
        assert bounds.grad is None
        assert bool(copied_bounds.grad.ne(0).any())
        self.assert_close(copied_bounds.grad, expected_grad)

    @pytest.mark.parametrize("container", ["video", "patch"])
    def test_video_and_patch_streams(self, container, device, dtype):
        """Container-specific parameter sampling shares the stream and can be replayed."""
        children = [K.RandomHorizontalFlip(p=0.5), K.RandomBrightness((0.7, 1.3), p=1.0)]
        if container == "video":
            seq = K.VideoSequential(*children, same_on_frame=True, data_format="BTCHW")
            x = torch.linspace(0, 1, 1152, device=device, dtype=dtype).reshape(2, 3, 3, 8, 8)
        else:
            seq = K.PatchSequential(*children, grid_size=(2, 2), patchwise_apply=False)
            x = torch.linspace(0, 1, 384, device=device, dtype=dtype).reshape(2, 3, 8, 8)
        torch.manual_seed(13)
        expected = seq(x)
        before = torch.random.get_rng_state().clone()
        actual = seq(x, generator=torch.Generator().manual_seed(13))
        assert torch.equal(actual, expected)
        assert torch.equal(before, torch.random.get_rng_state())
        assert torch.equal(seq(x, params=seq._params), expected)

    def test_joint_image_mask_stream(self, device, dtype):
        """The same sampled geometry is applied to aligned inputs."""
        image = torch.arange(192, device=device, dtype=dtype).reshape(4, 1, 6, 8)
        mask = image.clone()
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=0.5), data_keys=["input", "mask"])
        before = torch.random.get_rng_state().clone()
        result, transformed_mask = seq(image, mask, generator=torch.Generator().manual_seed(3))
        assert torch.equal(result, transformed_mask)
        assert not torch.equal(result, image)
        assert torch.equal(before, torch.random.get_rng_state())

    def test_restore_after_exception(self):
        """An invalid input cannot leave a call-local stream installed on the module."""
        aug = K.RandomAffine(30.0).set_generator(torch.Generator().manual_seed(1))
        previous = aug._generator
        with pytest.raises((TypeError, ValueError, AssertionError)):
            aug(torch.ones(2, 3, 4, 4, dtype=torch.int64), generator=torch.Generator().manual_seed(2))
        assert aug._generator is previous
        assert aug._param_generator._generator is previous

    def test_two_thread_streams(self):
        """Different modules can sample concurrently without borrowing the global RNG."""

        def draw(seed):
            aug = K.RandomAffine(180.0, p=0.5).set_generator(torch.Generator().manual_seed(seed))
            return [aug.forward_parameters(torch.Size((8, 1, 8, 8))) for _ in range(4)]

        expected = [draw(1), draw(2)]
        before = torch.random.get_rng_state().clone()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            actual = list(pool.map(draw, [1, 2]))
        _equal_params(actual, expected)
        assert torch.equal(before, torch.random.get_rng_state())

    def test_standalone_parameter_generator(self):
        """Parameter generators expose the same persistent and call-local interfaces."""
        sampler = AffineGenerator(45.0)
        shape = (4, 1, 8, 8)
        expected = sampler(shape, generator=torch.Generator().manual_seed(4))
        sampler.set_generator(torch.Generator().manual_seed(4))
        _equal_params(sampler(shape), expected)

    @pytest.mark.parametrize("factory", [lambda: K.RandomAffine3D(30.0), lambda: K.RandomRotation3D(30.0)])
    def test_three_dimensional_sampling(self, factory):
        """The 3D generators use the same isolated sampling path."""
        aug = factory()
        shape = torch.Size((4, 1, 8, 8, 8))
        torch.manual_seed(3)
        expected = aug.forward_parameters(shape)
        before = torch.random.get_rng_state().clone()
        _equal_params(aug.forward_parameters(shape, generator=torch.Generator().manual_seed(3)), expected)
        assert torch.equal(before, torch.random.get_rng_state())

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Native Dirichlet sampling needs a CPU or CUDA generator")
    def test_beta_reparameterization(self, device):
        """An explicit generator preserves the native Beta sample and its concentration gradients."""
        concentrations = torch.tensor([0.2, 1.0, 5.0], device=device, dtype=torch.float64, requires_grad=True)
        beta = torch.distributions.Beta(concentrations, concentrations + 0.3)
        torch.manual_seed(5)
        expected = beta.rsample((7,))
        expected_gradient = torch.autograd.grad(expected.sum(), concentrations, retain_graph=True)[0]
        before = torch.random.get_rng_state().clone()
        actual = _adapted_rsampling((7,), beta, generator=torch.Generator(device=device).manual_seed(5))
        self.assert_close(actual, expected, rtol=0, atol=0)
        self.assert_close(torch.autograd.grad(actual.sum(), concentrations)[0], expected_gradient, rtol=0, atol=0)
        assert torch.equal(before, torch.random.get_rng_state())

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: K.RandomAffine(30.0, p=0.5),
            lambda: K.RandomCrop((4, 5)),
            lambda: K.RandomGaussianNoise(p=1.0),
            lambda: K.RandomCutMixV2(beta=0.5, p=1.0, use_correct_lambda=True),
            # Distribution and randperm samplers that must draw on the sampling device.
            lambda: K.RandomMixUpV2(p=1.0),
            lambda: K.RandomMosaic(output_size=(4, 4), p=1.0),
            lambda: K.RandomMotionBlur(kernel_size=(3, 5), angle=30.0, direction=0.5, p=1.0),
            lambda: K.RandomMotionBlur3D(kernel_size=(3, 5), angle=30.0, direction=0.5, p=1.0),
            lambda: K.RandomSaltAndPepperNoise(amount=0.1, salt_vs_pepper=0.5, p=1.0),
        ],
    )
    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="This tests native CPU/CUDA generator sampling")
    def test_sampling_device_stream(self, factory, device):
        """Explicit native-device gates and distribution draws leave both global streams untouched."""
        aug = factory()
        aug.set_rng_device_and_dtype(device, torch.float32)
        shape = torch.Size((4, 3, 8, 8))
        torch.manual_seed(7)
        # Global CUDA sampling can also consume the CPU stream. An explicit CUDA stream owns every draw.
        expected = aug.forward_parameters(
            shape, **({"generator": torch.Generator(device=device).manual_seed(7)} if device.type == "cuda" else {})
        )
        cpu_state = torch.random.get_rng_state().clone()
        device_state = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else cpu_state
        actual = aug.forward_parameters(shape, generator=torch.Generator(device=device).manual_seed(7))
        _equal_params(actual, expected)
        assert torch.equal(cpu_state, torch.random.get_rng_state())
        if device.type == "cuda":
            assert torch.equal(device_state, torch.cuda.get_rng_state(device))

    @pytest.mark.parametrize("factory", [K.RandomMixUpV2, K.RandomMosaic])
    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Native generator sampling needs a CPU or CUDA device")
    def test_default_host_range_permutation_stays_on_cpu(self, factory, device):
        """Configuring CUDA sampling does not move a host-range permutation off the global CPU stream."""
        aug = factory(p=1.0)
        aug.set_rng_device_and_dtype(device, torch.float32)
        with mock.patch.object(torch, "randperm", wraps=torch.randperm) as randperm:
            aug.generate_parameters(torch.Size((4, 3, 8, 8)))
        assert randperm.call_count == 1
        assert torch.device(randperm.call_args.kwargs["device"]).type == "cpu"

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Native generator sampling needs a CPU or CUDA device")
    def test_default_motion_blur_index_stays_on_cpu(self, device):
        """The unbound motion-blur kernel index retains its global CPU draw."""
        aug = K.RandomMotionBlur((3, 5), 30.0, 0.5, p=1.0)
        aug.set_rng_device_and_dtype(device, torch.float32)
        params = aug.generate_parameters(torch.Size((4, 3, 8, 8)))
        assert params["idx"].device.type == "cpu"

    @pytest.mark.parametrize("factory", [K.RandomMotionBlur, K.RandomMotionBlur3D])
    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Native generator sampling needs a CPU or CUDA device")
    def test_default_motion_blur_kernel_range_stays_on_cpu(self, factory, device, dtype):
        """Kernel-size bounds keep the host/default dtype independently of the angle sampler."""
        aug = factory((3, 5), 30.0, 0.5, p=1.0)
        aug.set_rng_device_and_dtype(device, dtype)
        assert aug._param_generator.ksize_sampler.low.device.type == "cpu"
        assert aug._param_generator.ksize_sampler.low.dtype == torch.get_default_dtype()

    def test_dynamo_explicit_parameter_replay_4427(self, device, dtype, torch_optimizer):
        """Sample an isolated stream eagerly, then capture deterministic transform application."""
        aug = K.RandomAffine(30.0, p=0.5).set_generator(torch.Generator().manual_seed(7))
        x = torch.linspace(0, 1, 192, device=device, dtype=dtype).reshape(4, 1, 6, 8)
        params = aug.forward_parameters(x.shape)
        state = aug._generator.get_state().clone()
        expected = aug(x, params=params)
        compiled = torch_optimizer(aug, fullgraph=True)
        self.assert_close(compiled(x, params=params), expected)
        assert torch.equal(state, aug._generator.get_state())

    @pytest.mark.parametrize("same_on_batch", [False, True])
    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Native generator sampling needs a CPU or CUDA generator")
    def test_tps_sampling_device_stream(self, device, dtype, same_on_batch):
        """TPS draws on its configured device before converting control-point noise to the output dtype."""
        aug = K.RandomThinPlateSpline(scale=0.2, same_on_batch=same_on_batch, p=1.0)
        aug.set_rng_device_and_dtype(device, dtype)
        dist = torch.distributions.Uniform(aug.dist.low.to(device), aug.dist.high.to(device), validate_args=False)
        torch.manual_seed(17)
        expected_noise = dist.rsample((1 if same_on_batch else 4, 5, 2)).to(dtype).expand(4, 5, 2)
        cpu_state = torch.random.get_rng_state().clone()
        device_state = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else cpu_state
        params = aug.forward_parameters(
            torch.Size((4, 1, 8, 8)), generator=torch.Generator(device=device).manual_seed(17)
        )
        self.assert_close(params["dst"], params["src"] + expected_noise, rtol=0, atol=0)
        assert params["dst"].device == expected_noise.device
        assert params["dst"].dtype == dtype
        assert torch.equal(cpu_state, torch.random.get_rng_state())
        if device.type == "cuda":
            assert torch.equal(device_state, torch.cuda.get_rng_state(device))

    def test_unsupported_policy_and_invalid_generator(self):
        """Unsupported policies fail before installing a stream or consuming global randomness."""
        from kornia.augmentation.auto import RandAugment

        aug = K.RandomAffine(45.0)
        with pytest.raises(TypeError, match=r"torch\.Generator"):
            aug.set_generator(4)
        seq = K.ImageSequential(aug, RandAugment(n=1, m=5))
        with pytest.raises(NotImplementedError, match="RandAugment"):
            seq.set_generator(torch.Generator())
        assert seq._generator is None
        assert aug._generator is None

    def test_opt_out_flag_rejects_subclasses(self):
        """A module that opts out of explicit streams is rejected through its subclasses too."""

        class OptedOut(K.RandomAffine):
            _supports_explicit_generator = False

        with pytest.raises(NotImplementedError, match="OptedOut"):
            OptedOut(45.0).set_generator(torch.Generator())
        with pytest.raises(NotImplementedError, match="OptedOut"):
            K.ImageSequential(OptedOut(45.0)).set_generator(torch.Generator())
        # The flag defaults to opt-in, so an ordinary subclass still accepts a stream.
        K.RandomAffine(45.0).set_generator(torch.Generator().manual_seed(1))

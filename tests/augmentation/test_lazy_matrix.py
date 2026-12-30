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
import gc
import io
import math
import pickle
import weakref
from functools import wraps

import pytest
import torch

import kornia.augmentation as K
from kornia.constants import DataKey

from testing.base import BaseTester


class ContentAwareFlip(K.RandomHorizontalFlip):
    """Flip bright images only; both pixels and coordinates depend on the input."""

    def compute_transformation(self, input, params, flags):
        matrix = super().compute_transformation(input, params, flags)
        selected = input.mean(dim=(1, 2, 3)) > 0.5
        return torch.where(selected[:, None, None], matrix, self.identity_matrix(input))

    def apply_transform(self, input, params, flags, transform=None):
        selected = input.mean(dim=(1, 2, 3)) > 0.5
        return torch.where(selected[:, None, None, None], input.flip(-1), input)


class WrappedContentAwareFlip(ContentAwareFlip):
    # functools.wraps copies function attributes; it must not make a new implementation
    # inherit a promise about whether the original implementation reads pixels.
    @wraps(K.RandomHorizontalFlip.compute_transformation)
    def compute_transformation(self, input, params, flags):
        return super().compute_transformation(input, params, flags)


class InheritedFlip(K.RandomHorizontalFlip):
    pass


class InheritedComputeFlip(K.RandomHorizontalFlip):
    # Overriding compute_transformation, even only to call super(), drops the promise that it ignores pixels.
    def compute_transformation(self, input, params, flags):
        return super().compute_transformation(input, params, flags)


def make_augmentation(name):
    factories = {
        "hflip": lambda: K.RandomHorizontalFlip(p=1.0),
        "vflip": lambda: K.RandomVerticalFlip(p=1.0),
        "invert": lambda: K.RandomInvert(p=1.0),
        "brightness": lambda: K.RandomBrightness((1.1, 1.1), p=1.0),
        "resize": lambda: K.Resize((4, 6)),
        "longest": lambda: K.LongestMaxSize(6),
        "smallest": lambda: K.SmallestMaxSize(4),
        "resized_crop": lambda: K.RandomResizedCrop((4, 6), scale=(0.8, 0.8), cropping_mode="slice"),
        "inherited_flip": lambda: InheritedFlip(p=1.0),
    }
    return factories[name]()


LAZY_OPS = ["hflip", "vflip", "invert", "brightness", "resize", "longest", "smallest", "resized_crop", "inherited_flip"]


class TestLazyMatrixState(BaseTester):
    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("name", ["hflip", "invert", "longest"])
    def test_export_with_unread_matrix(self, name):
        augmentation = make_augmentation(name).eval()
        input = torch.linspace(0, 1, 2 * 3 * 8 * 10).reshape(2, 3, 8, 10)
        expected = augmentation(input)
        # An eager call leaves pending metadata in the module's state. PyTorch 2.5's
        # non-strict exporter must be able to snapshot it without reading the matrix.
        assert augmentation._transform_matrix is None
        assert augmentation._lazy_matrix_args is not None
        exported = torch.export.export(augmentation, (input,), strict=False).module()
        self.assert_close(exported(input), expected)
        other_input = input.flip(-1)
        self.assert_close(exported(other_input), augmentation(other_input))

    def test_forward_releases_input_4482(self, device, dtype):
        # One collection for every operation: a full collection costs far more than the calls themselves.
        augmentations, references = {}, {}
        for name in LAZY_OPS:
            augmentations[name] = make_augmentation(name)
            input = torch.linspace(0, 1, 2 * 3 * 8 * 10, device=device, dtype=dtype).reshape(2, 3, 8, 10)
            references[name] = weakref.ref(input)
            augmentations[name](input)
            assert augmentations[name]._transform_matrix is None, name  # matrix evaluation stays lazy
            del input
        # The augmentations stay alive until the collection, so that one holding its input would show.
        gc.collect()
        assert [name for name, reference in references.items() if reference() is not None] == []

    @pytest.mark.parametrize("serializer", ["pickle", "torch"])
    def test_serialized_size_does_not_scale_with_pixels_4482(self, serializer, device, dtype):
        sizes = []
        for side in (16, 128):
            augmentation = K.RandomHorizontalFlip(p=1.0)
            augmentation(torch.zeros(2, 3, side, side, device=device, dtype=dtype))
            if serializer == "pickle":
                payload = pickle.dumps(augmentation)
            else:
                stream = io.BytesIO()
                torch.save(augmentation, stream)
                payload = stream.getvalue()
            sizes.append(len(payload))
        # Leave room for protocol/metadata differences, but not another image's storage.
        assert sizes[1] < sizes[0] + 4096

    @pytest.mark.parametrize("augmentation_cls", [ContentAwareFlip, WrappedContentAwareFlip])
    def test_custom_pixel_dependent_matrix(self, augmentation_cls, device, dtype):
        augmentation = augmentation_cls(p=1.0)
        dark = torch.linspace(0, 0.4, 24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
        input = torch.cat([dark, dark + 0.6])
        output = augmentation(input)
        assert augmentation._transform_matrix is None
        self.assert_close(output, torch.cat([dark, (dark + 0.6).flip(-1)]))
        expected = torch.tensor(
            [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 5], [0, 1, 0], [0, 0, 1]]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(augmentation.transform_matrix, expected)

    @pytest.mark.parametrize("nested", [False, True])
    def test_container_pixel_dependent_matrix_with_image_gate(self, device, dtype, nested):
        augmentation = ContentAwareFlip(p=1.0)
        dark = torch.linspace(0, 0.4, 24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
        image = torch.cat([dark, dark + 0.6])
        points = image.new_tensor([[[1.0, 2.0]], [[1.0, 2.0]]])
        gate = torch.ones(2, device=device)
        seq = K.AugmentationSequential(
            K.ImageSequential(augmentation) if nested else augmentation,
            data_keys=["input", "keypoints"],
            extra_args={DataKey.INPUT: {"batch_prob": gate}},
        )
        params = seq.forward_parameters(image.shape)
        leaf = params[0].data[0].data if nested else params[0].data
        leaf["batch_prob"] = torch.zeros_like(gate)
        output, moved = seq(image, points, params=params)
        expected = points.new_tensor([[[1.0, 2.0]], [[4.0, 2.0]]])
        self.assert_close(output, torch.cat([dark, (dark + 0.6).flip(-1)]))
        self.assert_close(moved, expected)
        self.assert_close(seq(points, params=params, data_keys=["keypoints"]), expected)
        self.assert_close(seq.inverse(moved, params=params, data_keys=["keypoints"]), points)
        assert leaf["batch_prob"].tolist() == [0, 0]

    @pytest.mark.parametrize("layout", ["direct", "nested", "repeated"])
    @pytest.mark.parametrize("explicit_annotation", [False, True])
    @pytest.mark.parametrize("as_list", [False, True])
    def test_pixel_dependent_matrix_with_non_gate_override(self, device, dtype, layout, explicit_annotation, as_list):
        class ContentAwareAffine(K.RandomAffine):
            def compute_transformation(self, input, params, flags):
                matrix = super().compute_transformation(input, params, flags)
                selected = input.mean(dim=(1, 2, 3)) > 0.5
                return torch.where(selected[:, None, None], matrix, self.identity_matrix(input))

        dark = torch.zeros(1, 1, 7, 7, device=device, dtype=dtype)
        dark[:, :, 3, 1] = 0.4
        image = torch.cat([dark, dark + 0.6])
        points = image.new_tensor([[[1.0, 3.0]], [[1.0, 3.0]]])
        center = image.new_tensor([[3.0, 3.0], [3.0, 3.0]])
        child = ContentAwareAffine((90.0, 90.0), p=0.5)
        options = {DataKey.INPUT: {"center": center}}
        if explicit_annotation:
            options[DataKey.KEYPOINTS] = {"center": center}
            options[DataKey.MASK] = {"center": center}
        seq = K.AugmentationSequential(
            (
                K.ImageSequential(child, random_apply=2)
                if layout == "repeated"
                else K.ImageSequential(child)
                if layout == "nested"
                else child
            ),
            data_keys=["input", "keypoints", "mask"],
            extra_args=options,
        )
        params = seq.forward_parameters(image.shape)
        leaves = [params[0].data] if layout == "direct" else [item.data for item in params[0].data]
        assert len(leaves) == (2 if layout == "repeated" else 1)
        for leaf in leaves:
            leaf["batch_prob"].fill_(1.0)
            leaf["center"].zero_()
        mask = torch.zeros_like(image)
        mask[:, :, 3, 1] = 1.0
        out, moved, labels = seq(image, points, list(mask) if as_list else mask, params=params)
        expected_index = 26 if layout == "repeated" else 10
        expected_point = [5.0, 3.0] if layout == "repeated" else [3.0, 1.0]
        assert out.flatten(1).argmax(-1).tolist() == [22, expected_index]
        self.assert_close(moved, points.new_tensor([[[1.0, 3.0]], [expected_point]]))
        assert (torch.cat(labels) if as_list else labels).flatten(1).argmax(-1).tolist() == [22, expected_index]
        if layout != "repeated":
            self.assert_close(seq(points, params=params, data_keys=["keypoints"]), moved)
            self.assert_close(seq.inverse(moved, params=params, data_keys=["keypoints"]), points)
        assert all(torch.count_nonzero(leaf["center"]) == 0 for leaf in leaves)

    @pytest.mark.parametrize("nested", [False, True])
    def test_inference_override_edit_invalidates_effective_matrix(self, device, dtype, nested):
        with torch.inference_mode():
            image = torch.zeros(1, 1, 7, 7, device=device, dtype=dtype)
            image[:, 0, 3, 1] = 1
            angle = image.new_tensor([90.0])
            points = image.new_tensor([[[1.0, 3.0]]])
            child = K.RandomAffine((0.0, 0.0), p=0.5)
            seq = K.AugmentationSequential(
                K.ImageSequential(child) if nested else child,
                data_keys=["input", "mask", "keypoints"],
                extra_args={
                    DataKey.INPUT: {"angle": angle},
                    DataKey.MASK: {"angle": angle},
                    DataKey.KEYPOINTS: {"angle": angle},
                },
            )
            params = seq.forward_parameters(image.shape)
            leaf = params[0].data[0].data if nested else params[0].data
            leaf["batch_prob"].fill_(1.0)
            _, mask, moved = seq(image, image.clone(), points, params=params)
            assert mask.flatten().argmax().item() == 10
            self.assert_close(moved, points.new_tensor([[[3.0, 1.0]]]))
            angle.fill_(-90.0)
            mask, moved = seq(image.clone(), points, params=params, data_keys=["mask", "keypoints"])
            assert mask.flatten().argmax().item() == 38
            self.assert_close(moved, points.new_tensor([[[3.0, 5.0]]]))

    @pytest.mark.parametrize(
        "method_name",
        ["transform_tensor", "generate_transformation_matrix", "compute_transformation", "identity_matrix"],
    )
    def test_custom_matrix_path_receives_real_pixels(self, method_name, device, dtype):
        input = torch.linspace(0, 1, 24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
        original = getattr(K.RandomHorizontalFlip, method_name)
        calls = []

        def implementation(self, actual, *args, **kwargs):
            calls.append(True)
            torch.testing.assert_close(actual, input)
            return original(self, actual, *args, **kwargs)

        custom_cls = type("CustomMatrixPath", (K.RandomHorizontalFlip,), {method_name: implementation})
        augmentation = custom_cls(p=0.5)
        params = augmentation.forward_parameters(input.shape)
        params["batch_prob"] = torch.ones(1, device=device)
        augmentation(input, params=params)
        matrix = augmentation.transform_matrix
        assert calls
        expected = torch.tensor([[[-1, 0, 5], [0, 1, 0], [0, 0, 1]]], device=device, dtype=dtype)
        self.assert_close(matrix, expected)

    @pytest.mark.parametrize("name", LAZY_OPS)
    def test_replay_matches_eager_matrix_path(self, name, device, dtype):
        augmentation = make_augmentation(name)
        eager = copy.deepcopy(augmentation)
        eager._compute_matrix_lazily = False
        input = torch.linspace(0, 1, 2 * 3 * 8 * 10, device=device, dtype=dtype).reshape(2, 3, 10, 8).transpose(-1, -2)
        params = augmentation.forward_parameters(input.shape)
        rng = torch.get_rng_state()
        output = augmentation(input, params=params)
        assert torch.equal(torch.get_rng_state(), rng)
        assert augmentation._transform_matrix is None
        expected_output = eager(input, params=params)
        matrix = augmentation.transform_matrix
        assert matrix is not None
        expected_dtype = torch.promote_types(dtype, torch.float32) if name == "resized_crop" else dtype
        assert matrix.dtype == expected_dtype
        assert matrix.device == input.device
        self.assert_close(output, expected_output)
        self.assert_close(matrix, eager.transform_matrix)
        assert augmentation.transform_matrix is matrix
        self.assert_close(augmentation(input, params=params), output)

    @pytest.mark.parametrize("gate", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    def test_partial_batch_matrix_and_image(self, gate, device, dtype):
        augmentation = K.RandomHorizontalFlip(p=0.5)
        input = torch.arange(48, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        params = augmentation.forward_parameters(input.shape)
        params["batch_prob"] = torch.tensor(gate)  # CPU params also exercise accelerator placement.
        output = augmentation(input, params=params)
        expected_output = torch.stack([row.flip(-1) if selected else row for row, selected in zip(input, gate)])
        flip = torch.tensor([[-1, 0, 5], [0, 1, 0], [0, 0, 1]], device=device, dtype=dtype)
        identity = torch.eye(3, device=device, dtype=dtype)
        expected_matrix = torch.stack([flip if selected else identity for selected in gate])
        self.assert_close(output, expected_output)
        self.assert_close(augmentation.transform_matrix, expected_matrix)

    def test_next_call_replaces_cached_shape(self, device, dtype):
        augmentation = K.RandomHorizontalFlip(p=1.0)
        for shape in [(2, 1, 4, 6), (3, 1, 7, 9)]:
            augmentation(torch.zeros(shape, device=device, dtype=dtype))
            assert augmentation._transform_matrix is None
            expected = torch.tensor([[-1, 0, shape[-1] - 1], [0, 1, 0], [0, 0, 1]], device=device, dtype=dtype)
            self.assert_close(augmentation.transform_matrix, expected.expand(shape[0], 3, 3))

    @pytest.mark.parametrize("shape", [(4, 6), (1, 4, 6), (0, 1, 4, 6)])
    def test_unbatched_and_empty_input(self, shape, device, dtype):
        augmentation = K.RandomHorizontalFlip(p=1.0, keepdim=True)
        # A zero image is its own flip; a ramp shows that the unbatched input is flipped, not passed through.
        input = torch.arange(math.prod(shape), device=device, dtype=dtype).reshape(shape)
        self.assert_close(augmentation(input), input.flip(-1))
        batch = 0 if len(shape) == 4 else 1
        expected = torch.tensor([[-1, 0, 5], [0, 1, 0], [0, 0, 1]], device=device, dtype=dtype).expand(batch, 3, 3)
        self.assert_close(augmentation.transform_matrix, expected)

    def test_input_gradient_and_graph_release(self, device, dtype):
        augmentation = K.RandomHorizontalFlip(p=1.0)
        leaf = torch.linspace(0, 1, 24, device=device, dtype=dtype).reshape(1, 1, 4, 6).requires_grad_()
        leaf_reference = weakref.ref(leaf)
        input = leaf.square()
        reference = weakref.ref(input)
        output = augmentation(input)
        output.sum().backward()
        self.assert_close(leaf.grad, 2 * leaf)
        del leaf, input, output
        gc.collect()
        assert reference() is None
        assert leaf_reference() is None
        assert augmentation.transform_matrix is not None

    def test_matrix_parameter_gradcheck(self, device):
        augmentation = K.Resize((3, 4))
        input = torch.zeros(1, 1, 5, 6, device=device, dtype=torch.float64)
        params = augmentation.forward_parameters(input.shape)
        params["src"] = params["src"].to(input)
        destination = params["dst"].to(input).requires_grad_()

        def matrix_from_destination(dst):
            augmentation(input, params={**params, "dst": dst})
            return augmentation.transform_matrix

        self.gradcheck(matrix_from_destination, (destination,))

    def test_container_releases_input(self, device, dtype):
        # One collection for every mode, as in test_forward_releases_input_4482.
        children, containers, references = {}, {}, {}
        for mode in ("image", "silent", "skip", "silent-custom"):
            # A subclass that overrides the matrix path may read pixels, so its lazy matrix keeps the input.
            child = children[mode] = (
                InheritedComputeFlip(p=1.0) if mode == "silent-custom" else K.RandomHorizontalFlip(p=1.0)
            )
            # Kept alive until the collection, so that a container holding its input would show.
            augmentation = containers[mode] = (
                K.ImageSequential(child)
                if mode == "image"
                else K.AugmentationSequential(child, transformation_matrix_mode=mode.split("-")[0])
            )
            input = torch.linspace(0, 1, 24, device=device, dtype=dtype).reshape(1, 1, 4, 6)
            references[mode] = weakref.ref(input)
            output = augmentation(input)
            self.assert_close(output, input.flip(-1))
            del input, output
        gc.collect()
        assert [mode for mode, reference in references.items() if reference() is not None] == []
        assert [mode for mode, child in children.items() if child.transform_matrix is None] == []

    def test_dynamo(self, device, dtype, torch_optimizer):
        augmentation = K.RandomHorizontalFlip(p=0.5)
        compiled = torch_optimizer(copy.deepcopy(augmentation))
        input = torch.arange(48, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        params = augmentation.forward_parameters(input.shape)
        params["batch_prob"] = torch.tensor([1.0, 0.0])
        self.assert_close(compiled(input, params=params), augmentation(input, params=params))
        self.assert_close(compiled.transform_matrix, augmentation.transform_matrix)

    @pytest.mark.parametrize("serializer", ["pickle", "deepcopy", "torch"])
    def test_serialization_preserves_unread_matrix(self, serializer, device, dtype):
        augmentation = K.RandomHorizontalFlip(p=1.0)
        input = torch.arange(48, device=device, dtype=dtype).reshape(2, 1, 4, 6)
        output = augmentation(input)
        if serializer == "pickle":
            restored = pickle.loads(pickle.dumps(augmentation))  # noqa: S301
        elif serializer == "deepcopy":
            restored = copy.deepcopy(augmentation)
        else:
            stream = io.BytesIO()
            torch.save(augmentation, stream)
            stream.seek(0)
            restored = torch.load(stream, weights_only=False)
        assert restored._transform_matrix is None
        expected = torch.tensor([[-1, 0, 5], [0, 1, 0], [0, 0, 1]], device=device, dtype=dtype).expand(2, 3, 3)
        self.assert_close(restored.transform_matrix, expected)
        self.assert_close(restored(input, params=restored._params), output)

    def test_container_defers_child_matrices(self, device, dtype):
        def pipeline(*data_keys):
            torch.manual_seed(0)
            children = [K.RandomHorizontalFlip(p=0.5), make_augmentation("resized_crop"), K.RandomBrightness(p=1.0)]
            return K.AugmentationSequential(*children, data_keys=list(data_keys)), children

        input = torch.rand(4, 3, 8, 10, device=device, dtype=dtype)
        points = torch.rand(4, 5, 2, device=device, dtype=dtype) * 8
        augmentation, (flip, crop, _) = pipeline("input")
        augmentation(input)
        # The container keeps the children's matrices lazy until its own matrix is read.
        assert flip._transform_matrix is None
        assert crop._transform_matrix is None
        actual = augmentation.transform_matrix
        # Read first, the container builds each matrix through its child, which keeps it for its own reads.
        assert flip._transform_matrix is not None
        assert crop._transform_matrix is not None
        # Keypoints read every child's matrix during the forward, so this container builds them eagerly.
        eager, _ = pipeline("input", "keypoints")
        eager(input, points)
        self.assert_close(actual, eager.transform_matrix)

    def test_container_matrix_keeps_the_call_gradient_mode(self, device, dtype):
        augmentation = K.AugmentationSequential(K.Resize((4, 6)))
        input = torch.rand(2, 1, 8, 10, device=device, dtype=dtype)
        augmentation(input)
        item = augmentation._params[0]
        destination = item.data["dst"].clone().requires_grad_(True)
        augmentation(input, params=[type(item)(item.name, {**item.data, "dst": destination})])
        # Read under no_grad, the matrix still carries the graph of the call that ran with gradients enabled.
        with torch.no_grad():
            matrix = augmentation.transform_matrix
        assert matrix.requires_grad
        matrix.sum().backward()
        assert destination.grad is not None

    def test_container_matrix_survives_a_later_child_call(self, device, dtype):
        flip = K.RandomHorizontalFlip(p=1.0)
        augmentation = K.AugmentationSequential(flip, make_augmentation("resized_crop"))
        augmentation(torch.rand(2, 1, 8, 10, device=device, dtype=dtype))
        # Calling the child again, on an input of another width, must not change the container's unread matrix.
        flip(torch.rand(3, 1, 5, 7, device=device, dtype=dtype))
        crop = augmentation[1]
        flip_10 = torch.tensor([[-1.0, 0.0, 9.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        chained = crop.transform_matrix @ flip_10.to(crop.transform_matrix.dtype).expand(2, 3, 3)
        self.assert_close(augmentation.transform_matrix, chained)
        self.assert_close(flip.transform_matrix[:, 0, 2], torch.full((3,), 6.0, device=device, dtype=dtype))

    @pytest.mark.parametrize("serializer", ["pickle", "deepcopy", "torch"])
    def test_container_serialization_preserves_unread_matrix(self, serializer, device, dtype):
        augmentation = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), make_augmentation("resized_crop"))
        input = torch.rand(2, 1, 8, 10, device=device, dtype=dtype)
        augmentation(input)
        if serializer == "pickle":
            restored = pickle.loads(pickle.dumps(augmentation))  # noqa: S301
        elif serializer == "deepcopy":
            restored = copy.deepcopy(augmentation)
        else:
            stream = io.BytesIO()
            torch.save(augmentation, stream)
            stream.seek(0)
            restored = torch.load(stream, weights_only=False)
        self.assert_close(restored.transform_matrix, augmentation.transform_matrix)

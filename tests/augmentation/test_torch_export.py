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
"""``torch.export`` tracking test for deterministic kornia.augmentation transforms.

Distinct from ``torch.onnx.export`` (see ``test_onnx_export.py``): ``torch.export.export``
is the newer full-graph capture that downstream projects rely on to ship a model together
with its preprocessing (Normalize / Resize / CenterCrop / Pad) as a single exported program.
TorchGeo migrated its inference-time transforms off kornia onto ``torchvision.transforms.v2``
citing exactly this gap ("kornia augmentations can't be torch.exported").

The augmentation base ``forward`` stashes per-call state on ``self`` (``_params`` and the lazy
transform matrix). ``torch.compiler.is_exporting`` lets the base skip those side effects during
``torch.export`` capture without changing the captured image output. This capability was added in
torch 2.7, so the tests are skipped on earlier versions.

The cases cover deterministic single transforms and ``AugmentationSequential`` containers. Random
augmentations that sample parameters during capture are excluded because their RNG bookkeeping does
not line up with a separate eager call.
"""

from __future__ import annotations

from typing import Callable, Tuple

import pytest
import torch
from torch.export.graph_signature import InputKind

import kornia.augmentation as K
from kornia.core._compat import torch_version_ge

from testing.base import DYNAMO_UNAVAILABLE_REASON, dynamo_is_available

_HAS_TORCH_EXPORT_TRACKING = hasattr(torch, "compiler") and hasattr(torch.compiler, "is_exporting")
_TORCH_EXPORT_TRACKING_REASON = "torch.export tracking requires torch.compiler.is_exporting (torch>=2.7)"


# A zero mean and a unit std are the identity, which an exported program that dropped the op would also reproduce.
_MEAN = (0.1, -0.2, 0.3)
_STD = (0.5, 2.0, 0.25)


def _normalize() -> torch.nn.Module:
    return K.Normalize(mean=torch.tensor(_MEAN), std=torch.tensor(_STD))


def _denormalize() -> torch.nn.Module:
    return K.Denormalize(mean=torch.tensor(_MEAN), std=torch.tensor(_STD))


def _resize() -> torch.nn.Module:
    return K.Resize((24, 24))


def _center_crop() -> torch.nn.Module:
    return K.CenterCrop(24)


def _pad_to() -> torch.nn.Module:
    return K.PadTo((40, 40))


def _pad_to_no_crop() -> torch.nn.Module:
    # The 32 x 32 input is taller than the target, so its height passes through and its width is padded.
    return K.PadTo((16, 40), crop_if_exceeds=False)


TORCH_EXPORT_DETERMINISTIC: list[Tuple[str, Callable[[], torch.nn.Module]]] = [
    ("Normalize", _normalize),
    ("Denormalize", _denormalize),
    ("Resize", _resize),
    ("CenterCrop", _center_crop),
    ("PadTo", _pad_to),
    ("PadTo[no-crop]", _pad_to_no_crop),
]


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("name,factory", TORCH_EXPORT_DETERMINISTIC, ids=[n for n, _ in TORCH_EXPORT_DETERMINISTIC])
@pytest.mark.device_agnostic
def test_torch_export_deterministic(name: str, factory: Callable[[], torch.nn.Module]) -> None:
    """Deterministic inference transform captures via ``torch.export`` and matches eager."""
    torch.manual_seed(0)
    x = torch.randn(1, 3, 32, 32)
    aug = factory()
    aug.eval()
    eager = aug(x)
    exported = torch.export.export(aug, (x,))
    out = exported.module()(x)
    assert out.shape == eager.shape, f"{name}: shape {out.shape} vs {eager.shape}"
    torch.testing.assert_close(out, eager, atol=1e-5, rtol=1e-5)


def _seq_pointwise() -> torch.nn.Module:
    return K.AugmentationSequential(_normalize(), K.RandomBrightness((1.2, 1.2), p=1.0), data_keys=["input"])


def _seq_resize() -> torch.nn.Module:
    return K.AugmentationSequential(_normalize(), K.Resize((16, 16)), data_keys=["input"])


def _seq_crop_pad() -> torch.nn.Module:
    return K.AugmentationSequential(_normalize(), K.CenterCrop(20), K.PadTo((24, 24)), data_keys=["input"])


def _seq_resize_then_resample_crop() -> torch.nn.Module:
    # A resample-mode crop bakes its geometry from the *tracked* batch shape at parameter-generation
    # time, so a preceding size change must update that shape under export — otherwise the crop uses
    # the stale pre-resize shape and the exported output silently diverges from eager.
    return K.AugmentationSequential(K.Resize((16, 16)), K.CenterCrop(8, cropping_mode="resample"), data_keys=["input"])


def _seq_nested_resize_then_resample_crop() -> torch.nn.Module:
    return K.AugmentationSequential(
        K.ImageSequential(K.Resize((16, 16))),
        K.CenterCrop(8, cropping_mode="resample"),
        data_keys=["input"],
    )


TORCH_EXPORT_CONTAINERS: list[Tuple[str, Callable[[], torch.nn.Module]]] = [
    ("Seq[Norm,Bright]", _seq_pointwise),
    ("Seq[Norm,Resize]", _seq_resize),
    ("Seq[Norm,CenterCrop,PadTo]", _seq_crop_pad),
    ("Seq[Resize,CenterCrop-resample]", _seq_resize_then_resample_crop),
    ("Seq[NestedResize,CenterCrop-resample]", _seq_nested_resize_then_resample_crop),
]


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("name,factory", TORCH_EXPORT_CONTAINERS, ids=[n for n, _ in TORCH_EXPORT_CONTAINERS])
@pytest.mark.device_agnostic
def test_torch_export_container(name: str, factory: Callable[[], torch.nn.Module]) -> None:
    """A deterministic ``AugmentationSequential`` pipeline captures via ``torch.export`` and matches eager."""
    torch.manual_seed(0)
    x = torch.randn(1, 3, 32, 32)
    seq = factory()
    eager = seq(x)
    exported = torch.export.export(seq, (x,))
    out = exported.module()(x)
    assert out.shape == eager.shape, f"{name}: shape {out.shape} vs {eager.shape}"
    torch.testing.assert_close(out, eager, atol=1e-5, rtol=1e-5)


def _resize_int() -> torch.nn.Module:
    return K.Resize(16)


def _longest_max_size() -> torch.nn.Module:
    return K.LongestMaxSize(16)


def _smallest_max_size() -> torch.nn.Module:
    return K.SmallestMaxSize(16)


INT_SIZE_RESIZES: list[Tuple[str, Callable[[], torch.nn.Module]]] = [
    ("Resize", _resize_int),
    ("LongestMaxSize", _longest_max_size),
    ("SmallestMaxSize", _smallest_max_size),
]


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("name,factory", INT_SIZE_RESIZES, ids=[n for n, _ in INT_SIZE_RESIZES])
@pytest.mark.parametrize("then_crop", [False, True], ids=["alone", "then_resample_crop"])
@pytest.mark.device_agnostic
def test_torch_export_container_int_size_resize_6024(
    name: str, factory: Callable[[], torch.nn.Module], then_crop: bool
) -> None:
    """An integer-size resize tracks its aspect-preserving output shape under ``torch.export`` (#6024)."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 24, 40)
    augs = [factory()]
    if then_crop:
        augs.append(K.CenterCrop(8, cropping_mode="resample"))
    seq = K.AugmentationSequential(*augs, data_keys=["input"])
    eager = seq(x)
    exported = torch.export.export(seq, (x,))
    out = exported.module()(x)
    assert out.shape == eager.shape, f"{name}: shape {out.shape} vs {eager.shape}"
    torch.testing.assert_close(out, eager, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(
    not torch_version_ge(2, 8), reason="export resolves min/max of symbolic sizes statically before 2.8"
)
@pytest.mark.parametrize("name,factory", INT_SIZE_RESIZES, ids=[n for n, _ in INT_SIZE_RESIZES])
@pytest.mark.parametrize("in_sequential", [False, True], ids=["module", "sequential"])
@pytest.mark.device_agnostic
def test_torch_export_int_size_resize_dynamic_hw(
    name: str, factory: Callable[[], torch.nn.Module], in_sequential: bool
) -> None:
    """With dynamic H and W, an exported integer-size resize sizes every input from its own shape.

    The example is landscape; portrait and square inputs must not hit a guard on the orientation.
    """
    if in_sequential and torch_version_ge(2, 9) and not torch_version_ge(2, 10):
        pytest.skip("torch 2.9's exported guard function raises NameError: name 'L' is not defined")
    torch.manual_seed(0)
    aug = K.AugmentationSequential(factory(), data_keys=["input"]) if in_sequential else factory()
    dims = {2: torch.export.Dim("h", min=8, max=128), 3: torch.export.Dim("w", min=8, max=128)}
    dynamic_shapes = {"args": (dims,)} if in_sequential else {"input": dims}
    exported = torch.export.export(aug, (torch.randn(1, 3, 24, 40),), dynamic_shapes=dynamic_shapes, strict=False)
    for shape in [(24, 40), (30, 32), (40, 24), (21, 21)]:
        x = torch.randn(1, 3, *shape)
        expected = aug(x)
        out = exported.module()(x)
        assert out.shape == expected.shape, f"{name} {shape}: shape {tuple(out.shape)} vs {tuple(expected.shape)}"
        torch.testing.assert_close(out, expected)


PAD_TO_FOLLOWERS: list[Tuple[str, Callable[[], list[torch.nn.Module]]]] = [
    ("Resize", lambda: [K.Resize(16)]),
    ("CenterCrop-resample", lambda: [K.CenterCrop(8, cropping_mode="resample")]),
    ("Resize,CenterCrop-resample", lambda: [K.Resize(16), K.CenterCrop(8, cropping_mode="resample")]),
]


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("name,factory", PAD_TO_FOLLOWERS, ids=[n for n, _ in PAD_TO_FOLLOWERS])
@pytest.mark.device_agnostic
def test_torch_export_container_pad_to_then_shape_dependent_6043(
    name: str, factory: Callable[[], list[torch.nn.Module]]
) -> None:
    """A shape-dependent child after ``PadTo`` plans for the padded canvas under ``torch.export`` (#6043)."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 24, 40)
    augs = [K.PadTo((40, 48)), *factory()]
    expected = x
    for aug in augs:
        expected = aug(expected)
    seq = K.AugmentationSequential(*augs, data_keys=["input"])
    out = torch.export.export(seq, (x,)).module()(x)
    assert out.shape == expected.shape, f"{name}: shape {out.shape} vs {expected.shape}"
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


class _RecomputedMatrix(torch.nn.Module):
    def __init__(self, aug: K.AugmentationSequential, params: list) -> None:
        super().__init__()
        self.aug = aug
        self.params = params

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.aug.get_transformation_matrix(input, self.params, recompute=True)


def test_torch_export_recomputed_matrix_dynamic_height() -> None:
    """The size after the resize lies inside the dynamic range and must not fix the height of the input."""
    if not torch_version_ge(2, 10):
        pytest.skip("torch 2.5 cannot export the in-place matrix writes, and 2.9's guard function raises NameError")
    aug = K.AugmentationSequential(K.Resize((40, 50)), K.RandomRotation((30.0, 30.0), p=1.0), data_keys=["input"])
    x = torch.randn(2, 3, 32, 24)
    aug(x)
    dynamic_shapes = {"input": {2: torch.export.Dim("h", min=20, max=64)}}
    exported = torch.export.export(
        _RecomputedMatrix(aug, aug._params), (x,), dynamic_shapes=dynamic_shapes, strict=False
    )
    torch.testing.assert_close(exported.module()(x), aug.transform_matrix)


def test_torch_export_recomputed_matrix_after_a_skipped_crop() -> None:
    """A crop that was not drawn leaves the size unchanged, so the rotation keeps the center of the input."""
    if not torch_version_ge(2, 10):
        pytest.skip("torch 2.5 cannot export the in-place matrix writes, and 2.9's guard function raises NameError")
    aug = K.AugmentationSequential(
        K.CenterCrop((16, 20), p=0.0), K.RandomRotation((180.0, 180.0), p=1.0), data_keys=["input"]
    )
    x = torch.randn(2, 3, 32, 24)
    aug(x)
    exported = torch.export.export(_RecomputedMatrix(aug, aug._params), (x,), strict=False)
    # A 180 degree turn of a 32 x 24 image maps x to 23 - x and y to 31 - y.
    expected = torch.tensor([[-1.0, 0.0, 23.0], [0.0, -1.0, 31.0], [0.0, 0.0, 1.0]]).expand(2, -1, -1)
    torch.testing.assert_close(exported.module()(x), expected, atol=1e-4, rtol=1e-4)


def _mask_export_case(case: str) -> Tuple[torch.nn.Module, tuple, Callable[[object], torch.Tensor], torch.Tensor]:
    """Build a float64 image/mask pipeline for ``case``: the module, its arguments, a mask getter, the expected mask."""
    image = torch.zeros(1, 1, 1, 2, dtype=torch.float64)
    # float32 cannot hold either value, so any conversion through a narrower dtype rounds them
    mask = torch.tensor([1.0 + 2**-30, 2.0 + 2**-29], dtype=torch.float64).reshape_as(image)
    if case == "dict_mask_first":
        seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=None)
        return seq, ({"mask": mask, "image": image},), lambda out: out["mask"], mask.flip(-1)
    seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
    if case == "after_float16_call":
        # an earlier eager call with a float16 image leaves float16 behind in the container's state
        seq(torch.zeros(1, 1, 1, 2, dtype=torch.float16), torch.zeros(1, 1, 1, 2))
    return seq, (image, mask), lambda out: out[1], mask.flip(-1)


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("case", ["fresh", "after_float16_call", "dict_mask_first"])
@pytest.mark.device_agnostic
def test_torch_export_mask_uses_the_call_image_dtype_4478(case: str) -> None:
    """A mask is converted with this call's image dtype under ``torch.export``, exactly as in eager (#4478).

    The call's image dtype used to be resolved only outside export, because the attribute that holds it is not
    written during capture. Mask conversion read that attribute anyway, so an exported pipeline converted a
    float64 mask through float32 on a fresh container, or through whatever dtype an earlier eager call had left
    behind, and baked the rounding into the graph. The mask now comes back bit for bit in all three setups.
    """
    seq, args, get_mask, expected = _mask_export_case(case)
    # ``input_dtype`` and ``mask_dtype`` are class attributes until the first eager call writes them. Export must
    # not create or change them: torch 2.9 rejects an attribute created during capture, and torch 2.14 lets it
    # through silently, so the state is pinned here as well as by the export itself.
    state_before = {k: vars(seq).get(k, "<unset>") for k in ("input_dtype", "mask_dtype")}
    exported = torch.export.export(seq, args)
    state_after = {k: vars(seq).get(k, "<unset>") for k in ("input_dtype", "mask_dtype")}
    assert state_after == state_before, f"{case}: export changed the container state {state_before} -> {state_after}"
    mask = get_mask(exported.module()(*args))
    assert mask.dtype == torch.float64
    assert torch.equal(mask, expected), f"{case}: {mask.flatten().tolist()} vs {expected.flatten().tolist()}"


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("image_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.device_agnostic
def test_torch_export_integer_mask_labels_4478(image_dtype: torch.dtype) -> None:
    """Export retains both the integer label precision and the exact-representability assertion."""
    image = torch.ones(1, 1, 2, 2, dtype=image_dtype)
    mask = torch.tensor([257, 2049, 26001, -2049]).reshape(1, 1, 2, 2)
    seq = K.AugmentationSequential(K.RandomHorizontalFlip(p=1.0), data_keys=["input", "mask"])
    exported = torch.export.export(seq, (image, mask)).module()
    output = exported(image, mask)[1]
    assert output.dtype == mask.dtype
    assert torch.equal(output, mask.flip(-1))
    label = 2**53 + 1 if image_dtype == torch.float64 else 2**24 + 1
    for invalid in (label, torch.iinfo(torch.int64).max):
        with pytest.raises(RuntimeError, match="Integer mask labels"):
            exported(image, torch.full_like(mask, invalid))


class _ReplayWithConstantParams(torch.nn.Module):
    """Call ``seq`` with the params of its last eager call held constant, as an exported replay does."""

    def __init__(self, seq: torch.nn.Module, params: list) -> None:
        super().__init__()
        self.seq = seq
        self.params = params

    def forward(self, *args: torch.Tensor) -> object:
        return self.seq(*args, params=self.params)


@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
@pytest.mark.skipif(not _HAS_TORCH_EXPORT_TRACKING, reason=_TORCH_EXPORT_TRACKING_REASON)
@pytest.mark.parametrize("data_key", ["mask", "keypoints", "bbox_xyxy"])
@pytest.mark.device_agnostic
def test_torch_export_annotation_replay_copies_no_constant_6166(data_key: str) -> None:
    """The annotation handlers recompute a child's matrix from copies of constant params under export (#6166).

    Params held constant are graph constants in the exported program. ``RandomAffine`` writes ``center`` as-is into
    its matrix, and torch 2.9's dynamo ONNX exporter drops the same-dtype cast it lowers that ``copy`` to, renames the
    constant after the copy and then rejects it, so the export failed. The decomposed graph that exporter lowers must
    hold no ``copy`` of a constant on any torch, and the exported annotations must match eager.
    """
    torch.manual_seed(0)
    image = torch.rand(2, 3, 16, 20)
    extra = {
        "mask": (torch.rand(2, 1, 16, 20) > 0.5).float(),
        "keypoints": torch.tensor([[[3.0, 4.0], [12.0, 9.0]]]).repeat(2, 1, 1),
        "bbox_xyxy": torch.tensor([[[2.0, 3.0, 10.0, 12.0]]]).repeat(2, 1, 1),
    }[data_key]
    seq = K.AugmentationSequential(K.RandomAffine(15.0, p=1.0), data_keys=["input", data_key])
    seq(image, extra)
    model = _ReplayWithConstantParams(seq, seq._params)
    eager = model(image, extra)

    program = torch.export.export(model, (image, extra), strict=False)
    graph = program.run_decompositions()
    constants = {spec.arg.name for spec in graph.graph_signature.input_specs if spec.kind == InputKind.CONSTANT_TENSOR}
    copies_of_constants = [
        node.name
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.copy.default and getattr(node.args[1], "name", None) in constants
    ]
    assert not copies_of_constants, f"{data_key}: {copies_of_constants} copy a graph constant as-is"

    out = program.module()(image, extra)
    assert len(out) == len(eager) == 2
    for got, expected in zip(out, eager, strict=True):
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

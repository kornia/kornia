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
import pickle
import warnings
from copy import copy as shallow_copy
from copy import deepcopy
from functools import partial
from operator import setitem

import pytest
import torch

from kornia.core._compat import torch_version_lt
from kornia.core.check import are_checks_enabled, disable_checks, enable_checks
from kornia.geometry import boxes as boxes_module
from kornia.geometry.bbox import bbox_to_mask, bbox_to_mask3d, infer_bbox_shape, infer_bbox_shape3d
from kornia.geometry.boxes import Boxes, Boxes3D, VideoBoxes
from kornia.geometry.linalg import transform_points

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamo_is_available,
    raises_value_check,
    skip_unsupported_autocast,
)


def _coordinate_tolerances(dtype, scale):
    """Return the float32/float64 tolerance of the box-transform pins, or a half-precision one at coordinate ``scale``.

    In half precision each coordinate goes through up to four roundings of at most ``eps / 2 * scale``: the width and
    the corner of the conversion to corners, the transform, and the expected literal's own conversion.
    """
    if dtype in (torch.float16, torch.bfloat16):
        return {"atol": 2 * torch.finfo(dtype).eps * scale, "rtol": 0.0}
    return {"atol": 1e-4, "rtol": 1e-4}


# Rows of the list-built boxes of the #6283 tests, in exclusive ``xyxy``; ``None`` marks a padding row. Sample 0 holds
# one box and two padding rows, sample 1 three boxes. ``_NEW`` is the box the writes that do not copy a row bring in.
_A = [1.0, 1.0, 3.0, 3.0]
_B0 = [2.0, 2.0, 4.0, 5.0]
_B1 = [3.0, 1.0, 6.0, 3.0]
_B2 = [5.0, 4.0, 8.0, 7.0]
_NEW = [0.0, 1.0, 2.0, 6.0]
_SAMPLE_0 = [_A, None, None]
_SAMPLE_1 = [_B0, _B1, _B2]

# Each write takes the list-built boxes, the dense one-box ``(1, 4, 2)`` boxes of ``_NEW`` and a tensor factory on the
# test device, and is listed with the rows it must leave.
_PADDING_WRITES = {
    # Whole samples.
    "int": (lambda lb, new, t: setitem(lb, 0, lb[1]), [_SAMPLE_1, _SAMPLE_1]),
    "int_writes_padding": (lambda lb, new, t: setitem(lb, 1, lb[0]), [_SAMPLE_0, _SAMPLE_0]),
    "scalar_tensor": (lambda lb, new, t: setitem(lb, t(0), lb[t(1)]), [_SAMPLE_1, _SAMPLE_1]),
    "slice": (lambda lb, new, t: setitem(lb, slice(0, 1), lb[1:2]), [_SAMPLE_1, _SAMPLE_1]),
    "index_tensor": (lambda lb, new, t: setitem(lb, t([0]), lb[t([1])]), [_SAMPLE_1, _SAMPLE_1]),
    "bool_batch": (lambda lb, new, t: setitem(lb, t([True, False]), lb[t([False, True])]), [_SAMPLE_1, _SAMPLE_1]),
    # Single rows, by a boolean mask over (B, N) and by tuple keys. A row written behind a padding row leaves a hole.
    "bool_rows": (
        lambda lb, new, t: setitem(lb, t([[False, True, False], [False] * 3]), new),
        [[_A, _NEW, None], _SAMPLE_1],
    ),
    "bool_rows_hole": (
        lambda lb, new, t: setitem(lb, t([[False, False, True], [False] * 3]), new),
        [[_A, None, _NEW], _SAMPLE_1],
    ),
    "bool_rows_write_padding": (
        lambda lb, new, t: setitem(
            lb, t([[False] * 3, [False, True, False]]), lb[t([[False, True, False], [False] * 3])]
        ),
        [_SAMPLE_0, [_B0, None, _B2]],
    ),
    "tuple_int_slice": (lambda lb, new, t: setitem(lb, (0, slice(1, 2)), new), [[_A, _NEW, None], _SAMPLE_1]),
    "tuple_tensors": (lambda lb, new, t: setitem(lb, (t([0]), t([2])), new), [[_A, None, _NEW], _SAMPLE_1]),
    "tuple_slices": (
        lambda lb, new, t: setitem(lb, (slice(None), slice(2, 3)), new),
        [[_A, None, _NEW], [_B0, _B1, _NEW]],
    ),
    "tuple_read": (
        lambda lb, new, t: setitem(lb, (1, slice(0, 1)), lb[(0, slice(1, 2))]),
        [_SAMPLE_0, [None, _B1, _B2]],
    ),
    # Through and from the unbatched object of one sample, which shares the storage of its coordinates and masks.
    "unbatched_view": (lambda lb, new, t: setitem(lb[0], slice(1, 2), new), [[_A, _NEW, None], _SAMPLE_1]),
    "unbatched_value": (lambda lb, new, t: setitem(lb, (1, slice(1, 2)), lb[0][1:2]), [_SAMPLE_0, [_B0, None, _B2]]),
    # A singleton broadcasts over the rows it is written to.
    "singleton": (lambda lb, new, t: setitem(lb, 0, new), [[_NEW, _NEW, _NEW], _SAMPLE_1]),
    "singleton_padding": (lambda lb, new, t: setitem(lb, 1, lb[0][1:2]), [_SAMPLE_0, [None, None, None]]),
    "singleton_batched": (lambda lb, new, t: setitem(lb, 0, lb[1:2][:, 2:3]), [[_B2, _B2, _B2], _SAMPLE_1]),
    # index_put, with the same keys.
    "index_put_sample": (
        lambda lb, new, t: lb.index_put((t([0]),), lb[1:2].clone(), inplace=True),
        [_SAMPLE_1, _SAMPLE_1],
    ),
    "index_put_writes_padding": (
        lambda lb, new, t: lb.index_put((t([1]),), lb[0:1].clone(), inplace=True),
        [_SAMPLE_0, _SAMPLE_0],
    ),
    "index_put_row": (
        lambda lb, new, t: lb.index_put((t([0]), t([1])), new, inplace=True),
        [[_A, _NEW, None], _SAMPLE_1],
    ),
    "index_put_list": (
        lambda lb, new, t: lb.index_put([t([0]), t([2])], new, inplace=True),
        [[_A, None, _NEW], _SAMPLE_1],
    ),
    "index_put_row_padding": (
        lambda lb, new, t: lb.index_put((t([1]), t([1])), lb[0][1:2].clone(), inplace=True),
        [_SAMPLE_0, [_B0, None, _B2]],
    ),
}


def _other_dtype(dtype: torch.dtype) -> torch.dtype:
    # Not float64, which MPS cannot allocate.
    return torch.float16 if dtype == torch.float32 else torch.float32


def _batch_rows(boxes: Boxes) -> int:
    return boxes.data.shape[0] if boxes.data.ndim == 4 else 1


def _identity(boxes: Boxes) -> torch.Tensor:
    return torch.eye(3, device=boxes.device, dtype=boxes.dtype).repeat(_batch_rows(boxes), 1, 1)


def _one_box_per_sample(boxes: Boxes) -> Boxes:
    corners = torch.zeros(boxes.data.shape[:-3] + (1, 4, 2), device=boxes.device, dtype=boxes.dtype)
    return Boxes(corners, False)


def _bounds(boxes: Boxes, value: float, width: int = 2) -> torch.Tensor:
    return torch.full((_batch_rows(boxes), width), value, device=boxes.device, dtype=boxes.dtype)


# Every public method that changes the object it is called on, as ``name: (method, call)``. Those that move the
# coordinates to other storage must take the masks along. The test below fails until a new public method is listed here
# or in ``_LEAVES_THE_OBJECT_ALONE``, so that it is checked on a view before anything relies on it.
_IN_PLACE_OPERATIONS = {
    "to_dtype": ("to", lambda b: b.to(dtype=_other_dtype(b.dtype))),
    "to_same": ("to", lambda b: b.to(dtype=b.dtype)),
    "to_cpu": ("to", lambda b: b.to(device=torch.device("cpu"))),
    "type_dtype": ("type", lambda b: b.type(_other_dtype(b.dtype))),
    "type_same": ("type", lambda b: b.type(b.dtype)),
    "transform_boxes": ("transform_boxes", lambda b: b.transform_boxes(_identity(b), inplace=True)),
    "transform_boxes_": ("transform_boxes_", lambda b: b.transform_boxes_(_identity(b))),
    "translate": ("translate", lambda b: b.translate(_bounds(b, 0.0), inplace=True)),
    "clamp": ("clamp", lambda b: b.clamp(_bounds(b, -1.0), _bounds(b, 100.0), inplace=True)),
    "pad": ("pad", lambda b: b.pad(_bounds(b, 0.0, 4))),
    "unpad": ("unpad", lambda b: b.unpad(_bounds(b, 0.0, 4))),
    "filter_boxes_by_area": ("filter_boxes_by_area", lambda b: b.filter_boxes_by_area(min_area=0.0, inplace=True)),
    "merge": ("merge", lambda b: b.merge(_one_box_per_sample(b), inplace=True)),
    "index_put": (
        "index_put",
        lambda b: b.index_put((torch.tensor([0], device=b.device),), b.data[:1] + 0.0, inplace=True),
    ),
}
_LEAVES_THE_OBJECT_ALONE = {
    "clone",
    "compute_area",
    "data",
    "device",
    "dtype",
    "from_tensor",
    "get_boxes_shape",
    "mode",
    "shape",
    "to_mask",
    "to_tensor",
    "trim",
}


def _same_storage(first: torch.Tensor, second: torch.Tensor) -> bool:
    return first.untyped_storage()._cdata == second.untyped_storage()._cdata


def _legacy_onnx_to_mask_pairs(
    model: torch.nn.Module, vertices: list[torch.Tensor]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Export ``model`` with the legacy exporter on ``vertices[0]``; return ``(onnxruntime, eager)`` for each set."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (vertices[0],), buffer, input_names=["vertices"], opset_version=18, dynamo=False)
    session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
    assert [graph_input.name for graph_input in session.get_inputs()] == ["vertices"]
    return [(torch.from_numpy(session.run(None, {"vertices": boxes.numpy()})[0]), model(boxes)) for boxes in vertices]


def _unbatched_geometry_data(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [
            [[1.0, 2.0], [4.0, 2.0], [4.0, 5.0], [1.0, 5.0]],
            [[8.0, 0.0], [10.0, 0.0], [10.0, 1.0], [8.0, 1.0]],
        ],
        device=device,
        dtype=dtype,
    )


@pytest.mark.parametrize(
    "container,vertices,coordinates,mode", [(Boxes, 4, 2, "xyxy_plus"), (Boxes3D, 8, 3, "xyzxyz_plus")]
)
class TestBoxesIndexing(BaseTester):
    @staticmethod
    def _key(kind: str, device: torch.device) -> int | torch.Tensor:
        return {"first": 0, "last": -1, "scalar_tensor": torch.tensor(-1, device=device, dtype=torch.long)}[kind]

    @pytest.mark.parametrize("num_boxes", [1, 3])
    @pytest.mark.parametrize("key_kind", ["first", "last", "scalar_tensor"])
    @pytest.mark.parametrize("strided", [False, True])
    def test_scalar_unbatched_6478(
        self,
        container: type[Boxes] | type[Boxes3D],
        vertices: int,
        coordinates: int,
        mode: str,
        num_boxes: int,
        key_kind: str,
        strided: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        # #6478: an integer or scalar tensor index on an unbatched container keeps a singleton box axis.
        source = torch.arange(num_boxes * 2 * coordinates, device=device, dtype=dtype).reshape(
            num_boxes, 2, coordinates
        )
        boxes = container.from_tensor(source.reshape(num_boxes, -1).clone(), mode=mode)
        if strided:
            data = boxes.data.transpose(1, 2).contiguous().transpose(1, 2)
            boxes = container(data, mode=mode)
        key = self._key(key_kind, device)

        selected = boxes[key]

        assert type(selected) is container
        assert selected.shape == (1, vertices, coordinates)
        assert not selected._is_batched
        assert selected.mode == boxes.mode
        assert selected.data.device == device
        assert selected.data.dtype == dtype
        self.assert_close(selected.data, boxes.data[key].unsqueeze(0), atol=0, rtol=0)
        if container is Boxes:
            assert selected._N is None
            assert selected._valid.shape == (1,)
            self.assert_close(selected._valid, torch.ones(1, device=device, dtype=torch.bool))
            self.assert_close(selected.to_tensor(mode), boxes.to_tensor(mode)[key].unsqueeze(0), atol=0, rtol=0)

    def test_scalar_selection_keeps_a_view_6478(
        self,
        container: type[Boxes] | type[Boxes3D],
        vertices: int,
        coordinates: int,
        mode: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        # The selection shares storage with the container, like the raw tensor indexing it wraps.
        data = torch.arange(3 * vertices * coordinates, device=device, dtype=dtype).reshape(3, vertices, coordinates)
        boxes = container(data, mode=mode)

        selected = boxes[1]
        selected.data.add_(1.0)
        self.assert_close(boxes.data[1], selected.data[0], atol=0, rtol=0)

        boxes[2] = container(torch.full((1, vertices, coordinates), 7.0, device=device, dtype=dtype), mode=mode)
        self.assert_close(
            boxes.data[2], torch.full((vertices, coordinates), 7.0, device=device, dtype=dtype), atol=0, rtol=0
        )

    @pytest.mark.parametrize("batched", [False, True])
    def test_existing_selection_6478(
        self,
        container: type[Boxes] | type[Boxes3D],
        vertices: int,
        coordinates: int,
        mode: str,
        batched: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        # Slices, index tensors, masks and (batched) scalars keep their tensor-selection shape.
        shape = (2, 3, vertices, coordinates) if batched else (3, vertices, coordinates)
        count = (6 if batched else 3) * vertices * coordinates
        data = torch.arange(count, device=device, dtype=dtype).reshape(shape)
        boxes = container(data, mode=mode)
        keys = [
            slice(None, 1),
            slice(0, 0),
            slice(None, None, 2),
            torch.tensor([1, 0], device=device),
            torch.arange(data.shape[0], device=device) % 2 == 0,
        ]
        if batched:
            keys.extend([0, -1, torch.tensor(-1, device=device)])

        for key in keys:
            selected = boxes[key]
            assert selected.shape == data[key].shape
            assert selected._is_batched == (data[key].ndim == 4)
            assert selected.mode == boxes.mode
            self.assert_close(selected.data, data[key], atol=0, rtol=0)
            if container is Boxes:
                assert selected._N is None
                assert selected._valid.shape == selected.data.shape[:-2]
                self.assert_close(selected._valid, boxes._valid[key])

        empty = container(data[:0], mode=mode)
        assert empty[:].shape == data[:0].shape
        for key in [0, -1, torch.tensor(0, device=device)]:
            with pytest.raises(IndexError):
                empty[key]

    @pytest.mark.parametrize(
        "batched,key",
        [
            (False, (slice(None), 0)),
            (False, (slice(None), -1)),
            (False, (Ellipsis, 0, slice(None))),
            (True, (0, 1)),
            (True, (-1, -1)),
        ],
    )
    def test_tuple_key_selection_raises_6478(
        self,
        container: type[Boxes] | type[Boxes3D],
        vertices: int,
        coordinates: int,
        mode: str,
        batched: bool,
        key: tuple,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        # A tuple key that leaves a (vertices, coordinates) tensor, as ``[:, 0]`` does with as many boxes as vertices,
        # is not the selection of one box by an integer: it raises, as it did before #6478.
        shape = (2, vertices, vertices, coordinates) if batched else (vertices, vertices, coordinates)
        boxes = container(torch.rand(shape, device=device, dtype=dtype), mode=mode)
        with pytest.raises(ValueError, match="shape must be"):
            boxes[key]

    def test_gradcheck_scalar_6478(
        self,
        container: type[Boxes] | type[Boxes3D],
        vertices: int,
        coordinates: int,
        mode: str,
        device: torch.device,
    ) -> None:
        data = torch.arange(3 * vertices * coordinates, device=device, dtype=torch.float64).reshape(
            3, vertices, coordinates
        )
        self.gradcheck(lambda x: container(x, mode=mode)[-1].data, (data,))

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_dynamo_scalar_6478(
        self,
        container: type[Boxes] | type[Boxes3D],
        vertices: int,
        coordinates: int,
        mode: str,
        device: torch.device,
        dtype: torch.dtype,
        torch_optimizer: object,
    ) -> None:
        # The getter is pure tensor indexing plus an unsqueeze, so a scalar selection stays fullgraph.
        data = torch.arange(3 * vertices * coordinates, device=device, dtype=dtype).reshape(3, vertices, coordinates)

        def select_last(x: torch.Tensor) -> torch.Tensor:
            return container(x, mode=mode)[-1].data

        self.assert_close(torch_optimizer(select_last, fullgraph=True)(data), data[-1:].clone(), atol=0, rtol=0)


class TestBoxes2D(BaseTester):
    def test_convention_from_tensor_xyxy_stores_exclusive_vertices_in_tl_tr_br_bl_order(self, device, dtype):
        # Convention pin: Boxes stores four exclusive (x, y) vertices in clockwise
        # top-left, top-right, bottom-right, bottom-left order (kornia#6710). The asymmetric
        # xyxy input makes the coordinate order observable; the far corner is stored as given.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype), mode="xyxy")
        expected = torch.tensor([[[[1.0, 2.0], [5.0, 2.0], [5.0, 4.0], [1.0, 4.0]]]], device=device, dtype=dtype)
        self.assert_close(boxes.data, expected, atol=0.0, rtol=0.0)

    def test_convention_from_tensor_cxcywh_stores_exclusive_vertices(self, device, dtype):
        # Exclusive center-coordinate cxcywh conversion:
        # Given center (3.0, 3.0), width 4.0, height 2.0:
        # xmin = 3.0 - 0.5 * 4.0 = 1.0, ymin = 3.0 - 0.5 * 2.0 = 2.0
        # Exclusive stored corners span [1.0, 2.0] to [5.0, 4.0].
        boxes = Boxes.from_tensor(torch.tensor([[[3.0, 3.0, 4.0, 2.0]]], device=device, dtype=dtype), mode="cxcywh")
        expected = torch.tensor([[[[1.0, 2.0], [5.0, 2.0], [5.0, 4.0], [1.0, 4.0]]]], device=device, dtype=dtype)
        self.assert_close(boxes.data, expected, atol=0.0, rtol=0.0)

    def test_convention_from_tensor_cxcywh_plus_stores_exclusive_vertices(self, device, dtype):
        # Inclusive center-coordinate cxcywh_plus conversion:
        # Given center (2.5, 2.5), width 4.0, height 2.0:
        # xmin = 2.5 - 0.5 * (4.0 - 1) = 1.0, ymin = 2.5 - 0.5 * (2.0 - 1) = 2.0
        # Exclusive stored corners span [1.0, 2.0] to [5.0, 4.0].
        boxes = Boxes.from_tensor(
            torch.tensor([[[2.5, 2.5, 4.0, 2.0]]], device=device, dtype=dtype), mode="cxcywh_plus"
        )
        expected = torch.tensor([[[[1.0, 2.0], [5.0, 2.0], [5.0, 4.0], [1.0, 4.0]]]], device=device, dtype=dtype)
        self.assert_close(boxes.data, expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("mode", ["cxcywh", "cxcywh_plus"])
    @pytest.mark.parametrize(
        "invalid_coords",
        [
            [10.0, 10.0, -4.0, 2.0],  # negative width
            [10.0, 10.0, 4.0, -2.0],  # negative height
            [10.0, 10.0, 0.0, 2.0],  # zero width
            [10.0, 10.0, 4.0, 0.0],  # zero height
        ],
    )
    def test_from_tensor_cxcywh_rejects_negative_or_zero_extents(self, mode, invalid_coords, device, dtype):
        source = torch.tensor([invalid_coords], device=device, dtype=dtype)
        with pytest.raises(ValueError, match=r"Some boxes have negative (widths|heights) or 0."):
            Boxes.from_tensor(source, mode=mode, validate_boxes=True)

    def test_cxcywh_cross_mode_conversions(self, device, dtype):
        # Cross-conversion consistency between xyxy, xywh, and cxcywh
        xyxy = torch.tensor([[10.0, 20.0, 50.0, 60.0]], device=device, dtype=dtype)
        xywh = torch.tensor([[10.0, 20.0, 40.0, 40.0]], device=device, dtype=dtype)
        cxcywh = torch.tensor([[30.0, 40.0, 40.0, 40.0]], device=device, dtype=dtype)

        b_from_xyxy = Boxes.from_tensor(xyxy, mode="xyxy")
        self.assert_close(b_from_xyxy.to_tensor("cxcywh"), cxcywh, atol=0.0, rtol=0.0)
        self.assert_close(b_from_xyxy.to_tensor("xywh"), xywh, atol=0.0, rtol=0.0)

        b_from_cxcywh = Boxes.from_tensor(cxcywh, mode="cxcywh")
        self.assert_close(b_from_cxcywh.to_tensor("xyxy"), xyxy, atol=0.0, rtol=0.0)
        self.assert_close(b_from_cxcywh.to_tensor("xywh"), xywh, atol=0.0, rtol=0.0)
        self.assert_close(b_from_cxcywh.to_tensor("cxcywh"), cxcywh, atol=0.0, rtol=0.0)

    def test_cxcywh_fractional_subpixel_round_trip(self, device, dtype):
        # Sub-pixel fractional coordinates round-trip exactly with extents >= 1
        source = torch.tensor([[[15.25, 25.75, 10.5, 8.5]]], device=device, dtype=dtype)
        b = Boxes.from_tensor(source, mode="cxcywh")
        out = b.to_tensor("cxcywh")
        self.assert_close(out, source, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus"])
    def test_convention_from_tensor_rejects_non_finite_coordinates_4238(self, mode, device, dtype):
        # Pin kornia#4238: eager validation rejects non-finite values in both
        # unbatched and batched inputs, even when valid rows are present too.
        source = torch.tensor([[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 5.0, 5.0]], device=device, dtype=dtype)
        for source_layout in [source, source.unsqueeze(0)]:
            for coordinate_index in range(4):
                for non_finite in [float("nan"), float("inf"), float("-inf")]:
                    invalid_source = source_layout.clone()
                    invalid_source.reshape(-1, 4)[1, coordinate_index] = non_finite
                    with pytest.raises(ValueError, match="non-finite coordinates"):
                        Boxes.from_tensor(invalid_source, mode=mode, validate_boxes=True)

    @pytest.mark.applies_to(devices=("cpu",), reason="the vertex check raises synchronously only on CPU")
    @pytest.mark.parametrize("mode", ["vertices", "vertices_plus"])
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_convention_vertex_modes_reject_non_finite_coordinates_4177(self, mode, value, device, dtype):
        # Kornia#4177: vertex modes accept arbitrary finite quadrilaterals, but
        # validate_boxes=True rejects non-finite coordinates.
        vertices = torch.tensor(
            [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]],
            device=device,
            dtype=dtype,
        )
        vertices[0, 1, 0] = value

        with pytest.raises(RuntimeError, match="non-finite coordinates"):
            Boxes.from_tensor(vertices, mode=mode, validate_boxes=True)

    @pytest.mark.parametrize("mode", ["vertices", "vertices_plus"])
    def test_dynamo_vertex_import_is_fullgraph_4177(self, mode, device, dtype, torch_optimizer):
        # The finiteness check is asynchronous. Include coincident centres to exercise the one-pixel conversion.
        vertices = torch.tensor(
            [[[1.0, 2.0], [4.0, 1.0], [5.0, 4.0], [2.0, 5.0]], [[4.0, 4.0]] * 4], device=device, dtype=dtype
        )

        def import_boxes(data: torch.Tensor) -> torch.Tensor:
            return Boxes.from_tensor(data, mode=mode, validate_boxes=True).data

        self.assert_close(torch_optimizer(import_boxes, fullgraph=True)(vertices), import_boxes(vertices))

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_onnx_inclusive_vertex_import_handles_reordered_corners(self, tmp_path):
        pytest.importorskip("onnx")
        pytest.importorskip("onnxscript")
        ort = pytest.importorskip("onnxruntime")

        class ImportInclusive(torch.nn.Module):
            def forward(self, corners):
                return Boxes.from_tensor(corners, mode="vertices_plus").data

        # Inclusive x=2 and y=1..3 cover [2, 3) x [1, 4). The corner order starts with the vertical side.
        corners = torch.tensor([[[2.0, 1.0], [2.0, 3.0], [2.0, 3.0], [2.0, 1.0]]])
        expected = torch.tensor([[[2.0, 1.0], [2.0, 4.0], [3.0, 4.0], [3.0, 1.0]]])
        path = tmp_path / "boxes.onnx"
        torch.onnx.export(ImportInclusive().eval(), (corners,), path, input_names=["corners"], dynamo=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        actual = torch.from_numpy(session.run(None, {"corners": corners.numpy()})[0])
        self.assert_close(actual, expected, atol=0.0, rtol=0.0)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus"])
    def test_coordinate_import_checks_skipped_under_any_capture_5037(self, mode, device, dtype):
        # The coordinate modes check finiteness and extents on the host, which a fullgraph trace cannot do, so any
        # capture skips the check, not only export (#5037). Eager still raises on a non-finite coordinate; a traced
        # call does not.
        from torch._dynamo.testing import CompileCounter

        def import_boxes(data: torch.Tensor) -> torch.Tensor:
            return Boxes.from_tensor(data, mode=mode).data

        valid = torch.tensor([[[1.0, 2.0, 6.0, 7.0], [0.0, 0.0, 3.0, 4.0]]], device=device, dtype=dtype)
        invalid = valid.clone()
        invalid[0, 1, 0] = float("nan")
        counter = CompileCounter()
        torch._dynamo.reset()
        traced = torch.compile(import_boxes, backend=counter, fullgraph=True)
        self.assert_close(traced(valid), import_boxes(valid), atol=0.0, rtol=0.0)
        assert counter.frame_count == 1
        with pytest.raises(ValueError, match="non-finite coordinates"):
            import_boxes(invalid)
        assert torch.isnan(traced(invalid)).any()

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_to_mask_traces_the_vectorized_path_5037(self, device, dtype):
        # The CPU loop slices with bounds read from the boxes, host reads that inductor cannot lower in a fullgraph
        # trace; any capture takes the vectorized path, not only export (#5037), and it fills the same mask.
        from torch._dynamo.testing import EagerAndRecordGraphs

        def to_mask(data: torch.Tensor) -> torch.Tensor:
            return Boxes(data, mode="vertices_plus").to_mask(9, 11)

        xyxy = [[[1.0, 2.0, 6.0, 7.0], [-2.0, -1.0, 4.0, 3.0], [1.4, 1.6, 5.5, 4.4]]]
        data = Boxes.from_tensor(torch.tensor(xyxy, device=device, dtype=dtype), mode="xyxy_plus").data
        backend = EagerAndRecordGraphs()
        torch._dynamo.reset()
        traced = torch.compile(to_mask, backend=backend, fullgraph=True)
        self.assert_close(traced(data), to_mask(data), atol=0.0, rtol=0.0)
        assert len(backend.graphs) == 1
        assert ".item()" not in backend.graphs[0].code

    @pytest.mark.parametrize("container", ["Boxes", "Boxes3D"])
    def test_convention_from_tensor_opt_out_preserves_non_finite_input_4238(self, container, device, dtype):
        # kornia#4238 (2D) and kornia#4258 (3D): validate_boxes=False keeps a non-finite coordinate.
        if container == "Boxes":
            source = torch.tensor([[0.0, 0.0, float("nan"), 4.0]], device=device, dtype=dtype)
            boxes = Boxes.from_tensor(source, mode="xyxy", validate_boxes=False)
        else:
            source = torch.tensor([[0.0, 0.0, 0.0, float("nan"), 4.0, 4.0]], device=device, dtype=dtype)
            boxes = Boxes3D.from_tensor(source, mode="xyzxyz", validate_boxes=False)
        assert torch.isnan(boxes.data).any()

    @pytest.mark.parametrize(
        "mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "vertices", "vertices_plus"]
    )
    def test_convention_axis_aligned_box_round_trips_in_each_mode(self, mode, device, dtype):
        # Convention pin: an axis-aligned rectangle whose extent is at least one unit
        # per axis round-trips in each mode. The source values describe the same
        # asymmetric box with exclusive extent (4, 2). Sub-unit extents are the
        # documented boundary of this guarantee and are pinned separately below.
        source_by_mode = {
            "xyxy": [1.0, 2.0, 5.0, 4.0],
            "xyxy_plus": [1.0, 2.0, 4.0, 3.0],
            "xywh": [1.0, 2.0, 4.0, 2.0],
            "cxcywh": [3.0, 3.0, 4.0, 2.0],
            "cxcywh_plus": [2.5, 2.5, 4.0, 2.0],
            "vertices": [[1.0, 2.0], [5.0, 2.0], [5.0, 4.0], [1.0, 4.0]],
            "vertices_plus": [[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]],
        }
        source = torch.tensor([source_by_mode[mode]], device=device, dtype=dtype)
        output = Boxes.from_tensor(source, mode=mode).to_tensor(mode=mode)
        self.assert_close(output, source, atol=0.0, rtol=0.0)

    def test_convention_bfloat16_xyxy_round_trip_is_exact_3934(self, device):
        # kornia#3934: the xyxy round trip used to go through the +/-1 inclusive offsets, which bfloat16 cannot
        # represent at 256, so [256, 256, 258, 258] came back as [256, 256, 256, 256]. The exclusive storage keeps
        # the corners as given (kornia#6710).
        source = torch.tensor([[256.0, 256.0, 258.0, 258.0]], device=device, dtype=torch.bfloat16)
        output = Boxes.from_tensor(source, mode="xyxy").to_tensor("xyxy")
        self.assert_close(output, source, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        "mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "vertices", "vertices_plus"]
    )
    def test_convention_sub_unit_extent_round_trips_4061(self, mode, device, dtype):
        # kornia#4061: the inclusive storage placed the top-right vertex at ``xmin + width - 1``, left of the
        # top-left vertex for a sub-unit extent, so to_tensor recovered a larger box. The exclusive storage keeps
        # every normalized box (kornia#6710).
        source_by_mode = {
            "xyxy": [0.1, 0.1, 0.6, 0.9],
            "xyxy_plus": [0.1, 0.1, 0.6, 0.9],
            "xywh": [0.1, 0.1, 0.5, 0.8],
            "cxcywh": [0.35, 0.5, 0.5, 0.8],
            "cxcywh_plus": [-0.15, 0.0, 0.5, 0.8],
            "vertices": [[0.1, 0.1], [0.6, 0.1], [0.6, 0.9], [0.1, 0.9]],
            "vertices_plus": [[0.1, 0.1], [0.6, 0.1], [0.6, 0.9], [0.1, 0.9]],
        }
        source = torch.tensor([source_by_mode[mode]], device=device, dtype=dtype)
        # validate_boxes=True does not reject the input: the extents are positive.
        output = Boxes.from_tensor(source, mode=mode, validate_boxes=True).to_tensor(mode=mode)
        self.assert_close(output, source)

    def test_convention_get_boxes_shape_is_the_exclusive_extent_3934(self, device, dtype):
        # kornia#3934: raw exclusive vertices spanning x=1..4 and y=2..3 report (height, width) = (1, 3),
        # with no inclusive +1 (kornia#6710).
        vertices = torch.tensor([[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        heights, widths = Boxes(vertices).get_boxes_shape()
        self.assert_close(heights, torch.tensor([1.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(widths, torch.tensor([3.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_convention_get_boxes_shape_reports_list_padding_as_zero_3934(self, device, dtype):
        # kornia#3934: get_boxes_shape uses the padded xywh export, so padding entries appear, as zero-size boxes,
        # even though an ordinary to_tensor export trims them. The inclusive storage reported them as 1-by-1.
        first = torch.tensor([[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        second = torch.cat([first, first])
        boxes = Boxes([first, second])
        exported = boxes.to_tensor("xywh")
        assert isinstance(exported, list)
        assert [item.shape for item in exported] == [(1, 4), (2, 4)]

        heights, widths = boxes.get_boxes_shape()
        expected_heights = torch.tensor([[1.0, 0.0], [1.0, 1.0]], device=device, dtype=dtype)
        expected_widths = torch.tensor([[3.0, 0.0], [3.0, 3.0]], device=device, dtype=dtype)
        self.assert_close(heights, expected_heights, atol=0.0, rtol=0.0)
        self.assert_close(widths, expected_widths, atol=0.0, rtol=0.0)

    def test_convention_vertices_export_is_exclusive_for_inclusive_bbox_consumers_4009(self, device, dtype):
        # Convention pin (kornia#4009, by design in kornia#6710): vertices is an exclusive export, while
        # infer_bbox_shape reads pixel-index corners and therefore adds one per axis.
        boxes = Boxes.from_tensor(torch.tensor([[1.0, 2.0, 5.0, 4.0]], device=device, dtype=dtype), mode="xyxy")
        heights, widths = infer_bbox_shape(boxes.to_tensor("vertices"))
        self.assert_close(heights, torch.tensor([3.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(widths, torch.tensor([5.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("mode", ["vertices", "vertices_plus"])
    @pytest.mark.parametrize(
        ("quadrilateral", "exclusive"),
        [
            # Rotated about a square of bounds [1, 1, 5, 5]. Scale both coordinates by 5/4 about (1, 1).
            ([[1.0, 2.0], [4.0, 1.0], [5.0, 4.0], [2.0, 5.0]], [[1.0, 2.25], [4.75, 1.0], [6.0, 4.75], [2.25, 6.0]]),
            # Sheared: scale x by 5/4 about x=3 and y by 2 about y=2.
            ([[3.0, 2.0], [6.0, 2.0], [7.0, 3.0], [4.0, 3.0]], [[3.0, 2.0], [6.75, 2.0], [8.0, 4.0], [4.25, 4.0]]),
            # Projective: scale x by 9/8 and y by 7/6 about the origin.
            (
                [[0.0, 0.0], [8.0, 1.0], [7.0, 6.0], [1.0, 5.0]],
                [[0.0, 0.0], [9.0, 7 / 6], [7.875, 7.0], [1.125, 35 / 6]],
            ),
            # Same inclusive rectangle as [1, 1, 5, 5], starting at its bottom-right corner after a half turn.
            ([[5.0, 5.0], [1.0, 5.0], [1.0, 1.0], [5.0, 1.0]], [[6.0, 6.0], [1.0, 6.0], [1.0, 1.0], [6.0, 1.0]]),
            # Rotated corner order of a one-pixel-wide strip. The first two vertices still share their x edge.
            ([[2.0, 1.0], [2.0, 3.0], [2.0, 3.0], [2.0, 1.0]], [[2.0, 1.0], [2.0, 4.0], [3.0, 4.0], [3.0, 1.0]]),
            # Rotated corner order of a one-pixel-high strip. The first two vertices cover opposite y edges.
            ([[1.0, 2.0], [1.0, 2.0], [3.0, 2.0], [3.0, 2.0]], [[1.0, 2.0], [1.0, 3.0], [4.0, 3.0], [4.0, 2.0]]),
        ],
    )
    def test_convention_vertex_modes_accept_arbitrary_quadrilaterals_4177(
        self, mode, quadrilateral, exclusive, device, dtype
    ):
        # kornia#4177: both modes accept the quadrilaterals a transform produces. The inclusive-to-exclusive
        # conversion grows the axis-aligned bounds by one at the far edges and preserves vertex order.
        corners = torch.tensor([quadrilateral], device=device, dtype=dtype)
        boxes = Boxes.from_tensor(corners, mode=mode, validate_boxes=True)
        expected = corners if mode == "vertices" else torch.tensor([exclusive], device=device, dtype=dtype)
        self.assert_close(boxes.data, expected)
        if mode == "vertices_plus":
            lower, upper = corners.amin(-2), corners.amax(-2)
            self.assert_close(boxes.to_tensor("xyxy_plus"), torch.cat((lower, upper), dim=-1), atol=0.0, rtol=0.0)

    def test_vertices_plus_import_accepts_one_pixel_box_4177(self, device, dtype):
        # Kornia#4177: vertices_plus may represent a one-pixel box with four
        # identical vertices, and validate_boxes=True must accept it. It is stored as the exclusive pixel square.
        vertices = torch.tensor(
            [[[5.0, 5.0], [5.0, 5.0], [5.0, 5.0], [5.0, 5.0]]],
            device=device,
            dtype=dtype,
        )

        boxes = Boxes.from_tensor(vertices, mode="vertices_plus", validate_boxes=True)

        expected = torch.tensor([[[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]]], device=device, dtype=dtype)
        self.assert_close(boxes.data, expected, atol=0.0, rtol=0.0)
        self.assert_close(boxes.to_tensor("vertices_plus"), vertices, atol=0.0, rtol=0.0)

    def test_vertices_plus_import_gradient_at_strips_and_single_pixels_6710(self, device, dtype):
        # The vertices_plus import divides by each axis's span, guarded where an axis has a single coordinate.
        # On such an axis the output is the input plus a constant pixel corner, so the gradient is the identity
        # (NaN without the guard). On a spanned axis torch's amin/amax split the gradient evenly between tied
        # vertices, which gives w_j + (w_j - w_k) / (2 * span) for loss weights w, where k is the other vertex on
        # vertex j's edge. Rows: a one-pixel-wide strip, a one-pixel-high strip, four coincident centres.
        corners = torch.tensor(
            [
                [[2.0, 1.0], [2.0, 1.0], [2.0, 3.0], [2.0, 3.0]],
                [[1.0, 2.0], [3.0, 2.0], [3.0, 2.0], [1.0, 2.0]],
                [[5.0, 5.0], [5.0, 5.0], [5.0, 5.0], [5.0, 5.0]],
            ],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        weights = torch.arange(1, 25, device=device, dtype=dtype).view(3, 4, 2)

        boxes = Boxes.from_tensor(corners, mode="vertices_plus", validate_boxes=True)
        (grad,) = torch.autograd.grad((boxes.data * weights).sum(), corners)

        expected = torch.tensor(
            [
                [[1.0, 1.5], [3.0, 4.5], [5.0, 5.5], [7.0, 8.5]],
                [[7.5, 10.0], [10.5, 12.0], [13.5, 14.0], [16.5, 16.0]],
                [[17.0, 18.0], [19.0, 20.0], [21.0, 22.0], [23.0, 24.0]],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(grad, expected, atol=0.0, rtol=0.0)

    @pytest.mark.applies_to(
        dtypes=("float16", "bfloat16"), reason="only half precision rounds this one-pixel extent to zero"
    )
    @pytest.mark.parametrize("axis", [0, 1])
    def test_convention_vertices_plus_rejects_rounded_zero_extent_6710(self, axis, device, dtype):
        # The centre itself is representable, but the next pixel edge is not. A one-pixel box in either axis
        # must raise in the inclusive vertex import, as it does in the equivalent xyxy_plus import.
        centre = 2048.0 if dtype == torch.float16 else 256.0
        corners = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)
        corners[..., axis] = centre
        with pytest.raises(ValueError, match="positive extent that rounds to 0"):
            Boxes.from_tensor(corners, mode="vertices_plus")

    def test_convention_constructor_mode_is_only_an_export_label(self, device, dtype):
        # The constructor wraps the stored exclusive vertices; ``mode`` is only the default export, and
        # from_tensor converts from it.
        vertices = torch.tensor([[[1.0, 2.0], [5.0, 2.0], [5.0, 4.0], [1.0, 4.0]]], device=device, dtype=dtype)
        constructed = Boxes(vertices, mode="vertices_plus").to_tensor()
        imported = Boxes.from_tensor(vertices, mode="vertices_plus").to_tensor()
        expected_constructed = torch.tensor(
            [[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype
        )
        self.assert_close(constructed, expected_constructed, atol=0.0, rtol=0.0)
        self.assert_close(imported, vertices, atol=0.0, rtol=0.0)
        self.assert_close(Boxes(vertices).to_tensor(), vertices, atol=0.0, rtol=0.0)

    def test_convention_to_tensor_exports_axis_aligned_bounds_of_a_rotated_box(self, device, dtype):
        # Convention pin: to_tensor reduces the stored vertices with amin/amax, so it
        # exports axis-aligned bounds. After a shear the export is lossy and
        # to_tensor('vertices') is not the identity on data. The pixel-centre shear x' = x + y moves an edge
        # vertex e to e_x + e_y - 1/2.
        boxes = Boxes(torch.tensor([[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype))
        shear = torch.tensor([[[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        sheared = boxes.transform_boxes(shear)
        expected_data = torch.tensor([[[2.5, 2.0], [5.5, 2.0], [6.5, 3.0], [3.5, 3.0]]], device=device, dtype=dtype)
        self.assert_close(sheared.data, expected_data, atol=0.0, rtol=0.0)
        imported = Boxes.from_tensor(sheared.data, mode="vertices", validate_boxes=True)
        self.assert_close(imported.data, sheared.data, atol=0.0, rtol=0.0)
        expected_export = torch.tensor([[[2.5, 2.0], [6.5, 2.0], [6.5, 3.0], [2.5, 3.0]]], device=device, dtype=dtype)
        self.assert_close(sheared.to_tensor("vertices"), expected_export, atol=0.0, rtol=0.0)

    def test_convention_constructor_rejects_integers_from_tensor_casts_4012(self, device):
        # Convention (kornia#4012): the constructor rejects integer coordinates unless
        # raise_if_not_floating_point=False, while from_tensor casts them to the default dtype.
        vertices = torch.tensor([[[1, 2], [4, 2], [4, 3], [1, 3]]], device=device)
        with pytest.raises(ValueError, match="floating point"):
            Boxes(vertices)
        coordinates = torch.tensor([[1, 2, 5, 4]], device=device)
        assert Boxes.from_tensor(coordinates, mode="xyxy").dtype == torch.get_default_dtype()

        # Every list element is checked for floating-point dtype before merging.
        floating = vertices.to(torch.float32)
        floating[..., 0] += 0.5
        with pytest.raises(ValueError, match="floating point"):
            Boxes([floating, vertices])
        with pytest.raises(ValueError, match="floating point"):
            Boxes([vertices, floating])

        # Integer boxes are cast when raise_if_not_floating_point=False.
        boxes_float_first = Boxes([floating, vertices], raise_if_not_floating_point=False)
        boxes_int_first = Boxes([vertices, floating], raise_if_not_floating_point=False)
        assert boxes_float_first.dtype == torch.float32
        assert boxes_int_first.dtype == torch.float32
        self.assert_close(boxes_float_first.data[0, 0], floating[0])
        self.assert_close(boxes_int_first.data[1, 0], floating[0])

        # from_tensor casts an integer list element to the default dtype and builds the list in the promoted dtype,
        # so mixed float16/integer inputs give the same dtype in either order. Until #6824 the batch took the dtype
        # of the first element.
        half = vertices.to(torch.float16)
        assert Boxes.from_tensor([half, vertices], mode="vertices_plus").dtype == torch.get_default_dtype()
        assert Boxes.from_tensor([vertices, half], mode="vertices_plus").dtype == torch.get_default_dtype()

    @pytest.mark.applies_to(
        when=lambda p: p["device_name"] != "mps",
        reason="MPS does not support float64; this test merges float64 boxes",
    )
    def test_large_integer_coordinates_merge_with_float64_4012(self, device):
        vertices = torch.tensor([[[1, 2], [4, 2], [4, 3], [1, 3]]], device=device)
        float64_boxes = vertices.to(torch.float64)
        integer_boxes = vertices.clone()
        integer_boxes[0, 0, 0] = 16777217

        boxes = Boxes([float64_boxes, integer_boxes], raise_if_not_floating_point=False)
        assert boxes.dtype == torch.float64
        assert boxes.data[1, 0, 0, 0].item() == 16777217

        boxes = Boxes([integer_boxes, float64_boxes], raise_if_not_floating_point=False)
        assert boxes.dtype == torch.float64
        assert boxes.data[0, 0, 0, 0].item() == 16777217

    def test_integer_list_uses_at_least_float32_4012(self, device):
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            vertices = torch.tensor([[[2049, 2], [4, 2], [4, 3], [1, 3]]], device=device)
            boxes = Boxes([vertices, vertices.clone()], raise_if_not_floating_point=False)

            assert boxes.dtype == torch.float32
            assert boxes.data[0, 0, 0, 0].item() == 2049
        finally:
            torch.set_default_dtype(original_dtype)

    def test_convention_merge_concatenates_batched_boxes_without_mutating_by_default(self, device, dtype):
        first = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype))
        second = Boxes.from_tensor(torch.tensor([[[6.0, 3.0, 9.0, 8.0]]], device=device, dtype=dtype))
        first_before = first.data.clone()
        second_before = second.data.clone()
        merged = first.merge(second)
        assert merged is not first
        assert merged.data.shape == (1, 2, 4, 2)
        self.assert_close(merged.data[:, 0], first_before[:, 0], atol=0.0, rtol=0.0)
        self.assert_close(merged.data[:, 1], second_before[:, 0], atol=0.0, rtol=0.0)
        self.assert_close(first.data, first_before, atol=0.0, rtol=0.0)
        self.assert_close(second.data, second_before, atol=0.0, rtol=0.0)

    def test_convention_index_put_replaces_coordinates_without_mutating_by_default(self, device, dtype):
        boxes = Boxes.from_tensor(
            torch.tensor([[[1.0, 2.0, 5.0, 4.0], [6.0, 3.0, 9.0, 8.0]]], device=device, dtype=dtype)
        )
        replacement = Boxes.from_tensor(torch.tensor([[10.0, 20.0, 14.0, 23.0]], device=device, dtype=dtype))
        boxes_before = boxes.data.clone()
        replacement_before = replacement.data.clone()
        updated = boxes.index_put((torch.tensor([0], device=device), torch.tensor([1], device=device)), replacement)
        assert updated is not boxes
        self.assert_close(updated.data[:, 0], boxes_before[:, 0], atol=0.0, rtol=0.0)
        self.assert_close(updated.data[:, 1], replacement_before, atol=0.0, rtol=0.0)
        self.assert_close(boxes.data, boxes_before, atol=0.0, rtol=0.0)
        self.assert_close(replacement.data, replacement_before, atol=0.0, rtol=0.0)

    def test_getitem_preserves_list_padding_metadata(self, device, dtype):
        # #4179: slicing a list-backed Boxes must keep _N so pad rows stay trimmed.
        first = torch.tensor([[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        lb = Boxes([first, torch.cat([first, first]), torch.cat([first, first, first])])
        assert lb._N == [2, 1, 0]
        sliced = lb[0:1]
        assert sliced._N == [2]
        exported = sliced.to_tensor("xyxy")
        assert isinstance(exported, list)
        assert len(exported) == 1
        assert exported[0].shape == (1, 4)

        mask = torch.tensor([True, False, True], device=device)
        indices = torch.tensor([0, 2], device=device)
        masked, indexed = lb[mask], lb[indices]
        assert masked._N == indexed._N == [2, 0]
        masked_boxes, indexed_boxes = masked.to_tensor("xyxy"), indexed.to_tensor("xyxy")
        assert isinstance(masked_boxes, list)
        assert isinstance(indexed_boxes, list)
        for actual, expected in zip(masked_boxes, indexed_boxes):
            self.assert_close(actual, expected)
        assert [boxes.shape[0] for boxes in masked_boxes] == [1, 3]

        scalar = lb[torch.tensor(1, device=device)]
        assert scalar._N is None
        assert isinstance(scalar.to_tensor("xyxy"), torch.Tensor)

    @staticmethod
    def _padding_boxes(device, dtype):
        first = torch.tensor([_A], device=device, dtype=dtype)
        second = torch.tensor(_SAMPLE_1, device=device, dtype=dtype)
        return Boxes.from_tensor([first, second], mode="xyxy")

    def _assert_padding_rows(self, boxes, rows, device, dtype, height=10, width=10):
        # The default export holds exactly the rows that are not padding, in order, and only those draw a mask.
        exported = boxes.to_tensor("xyxy")
        assert isinstance(exported, list)
        assert len(exported) == len(rows)
        assert boxes._N == [sum(row is None for row in sample) for sample in rows]
        masks = boxes.to_mask(height, width)
        assert masks.shape == (len(rows), len(rows[0]), height, width)
        for out, sample, sample_masks in zip(exported, rows, masks):
            real = [row for row in sample if row is not None]
            self.assert_close(out, torch.tensor(real, device=device, dtype=dtype).reshape(-1, 4), atol=0.0, rtol=0.0)
            for row, row_mask in zip(sample, sample_masks):
                expected = torch.zeros(height, width, device=device, dtype=dtype)
                if row is not None:
                    expected[int(row[1]) : int(row[3]), int(row[0]) : int(row[2])] = 1.0
                self.assert_close(row_mask, expected, atol=0.0, rtol=0.0)
        for mode in ("xyxy_plus", "xywh", "vertices", "vertices_plus"):
            lengths = [len(out) for out in boxes.to_tensor(mode)]
            assert lengths == [sum(row is not None for row in sample) for sample in rows], mode

    def test_unbatched_selection_draws_no_padding_rows_6602(self, device, dtype):
        # A selection knows which of its rows are padding, so it draws what the list-built object draws: one box of
        # _A = (1, 1, 3, 3) has area 2 x 2 = 4, and the two padding rows are empty rather than a pixel at the origin.
        boxes = self._padding_boxes(device, dtype)
        expected = torch.tensor([4.0, 0.0, 0.0], device=device, dtype=dtype)
        self.assert_close(boxes.to_mask(8, 8)[0].sum((-1, -2)), expected, atol=0.0, rtol=0.0)
        self.assert_close(boxes[0].to_mask(8, 8).sum((-1, -2)), expected, atol=0.0, rtol=0.0)
        self.assert_close(boxes[0].to_mask(8, 8), boxes.to_mask(8, 8)[0], atol=0.0, rtol=0.0)
        # The sample without padding rows is unchanged: _B0, _B1 and _B2 all draw.
        self.assert_close(boxes[1].to_mask(8, 8), boxes.to_mask(8, 8)[1], atol=0.0, rtol=0.0)
        assert boxes[1].to_mask(8, 8).sum((-1, -2)).count_nonzero() == 3

    def test_unbatched_selection_draws_the_row_written_over_padding_6602(self, device, dtype):
        # Padding belongs to the row, not to its position: a real box written over a padding row draws, and a padding
        # row written over a real box does not.
        boxes = self._padding_boxes(device, dtype)
        selected = boxes[0].clone()
        selected[1] = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        # _NEW = (0, 1, 2, 6) has area 2 x 5 = 10.
        expected = torch.tensor([4.0, 10.0, 0.0], device=device, dtype=dtype)
        self.assert_close(selected.to_mask(8, 8).sum((-1, -2)), expected, atol=0.0, rtol=0.0)
        selected[0] = boxes[0][1:2]
        expected = torch.tensor([0.0, 10.0, 0.0], device=device, dtype=dtype)
        self.assert_close(selected.to_mask(8, 8).sum((-1, -2)), expected, atol=0.0, rtol=0.0)

    def test_unbatched_selection_ignores_moved_padding_corners_6602(self, device, dtype):
        # The transform moves the stored corners of a padding row, which must still draw nothing.
        boxes = self._padding_boxes(device, dtype)
        shift = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        masks = boxes[0].transform_boxes(shift).to_mask(8, 8)
        expected = torch.tensor([4.0, 0.0, 0.0], device=device, dtype=dtype)
        self.assert_close(masks.sum((-1, -2)), expected, atol=0.0, rtol=0.0)

    @pytest.mark.applies_to(
        when=lambda p: p["optimizer_backend"] != "jit", reason="TorchScript cannot compile a Boxes method"
    )
    def test_dynamo_unbatched_selection_mask_6602(self, device, dtype, torch_optimizer, optimizer_backend):
        boxes = self._padding_boxes(device, dtype)
        function = lambda selected: selected.to_mask(8, 8)  # noqa: E731
        compiled = torch_optimizer(function, fullgraph=True)
        for selected in (boxes[0], boxes[1]):
            self.assert_close(compiled(selected), function(selected), atol=0.0, rtol=0.0)

    def test_list_padding_reported_cases_6283(self, device, dtype):
        b = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        lb = Boxes([b, torch.cat([b + 2, b + 4, b + 6])])
        lb[0] = lb[1]
        assert [len(t) for t in lb.to_tensor("xyxy")] == [3, 3]

        lb = Boxes([b, torch.cat([b + 2, b + 4, b + 6])])
        out = lb.index_put((torch.tensor([0], device=device),), lb[1:2])
        assert [len(t) for t in out.to_tensor("xyxy")] == [3, 3]
        assert [len(t) for t in lb.to_tensor("xyxy")] == [1, 3]

        a = b[0]
        v = VideoBoxes.from_tensor(a.reshape(1, 1, 1, 4, 2).repeat(2, 2, 1, 1, 1))
        v = v.merge(Boxes([a[None], torch.stack([a, a + 2]), a[None], a[None]]))
        assert v.to_tensor().shape == (2, 2, 2 + 1, 4, 2)
        assert v.to_mask(8, 8).shape == (2, 2, 2 + 1, 8, 8)

    @pytest.mark.parametrize("write", _PADDING_WRITES.keys())
    def test_list_padding_follows_every_write_6283(self, write, device, dtype):
        # The padding follows each indexed write with the coordinates, so the trimmed export neither cuts a real box
        # nor keeps a padding row, and the padded export and the masks agree with it.
        writer, rows = _PADDING_WRITES[write]
        boxes = self._padding_boxes(device, dtype)
        new = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        writer(boxes, new, lambda value: torch.tensor(value, device=device))
        self._assert_padding_rows(boxes, rows, device, dtype)
        assert boxes.to_tensor("xyxy", as_padded_sequence=True).shape == (2, 3, 4)

    @pytest.mark.parametrize("write", ["int", "bool_rows_hole", "unbatched_view", "index_put_row_padding"])
    def test_list_padding_after_a_write_survives_copies_6283(self, write, device, dtype):
        writer, rows = _PADDING_WRITES[write]
        boxes = self._padding_boxes(device, dtype)
        new = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        writer(boxes, new, lambda value: torch.tensor(value, device=device))
        identity = torch.eye(3, device=device, dtype=dtype).expand(2, -1, -1)
        low, high = torch.zeros(2, 2, device=device, dtype=dtype), torch.full((2, 2), 9.0, device=device, dtype=dtype)
        buffer = io.BytesIO()
        torch.save(boxes, buffer)
        buffer.seek(0)
        for copied in (
            boxes.clone(),
            shallow_copy(boxes),
            deepcopy(boxes),
            pickle.loads(pickle.dumps(boxes)),  # noqa: S301
            torch.load(buffer, map_location=device, weights_only=False),
            boxes.clone().to(device=device),
            boxes.clone().type(dtype),
            boxes.transform_boxes(identity),
            boxes.clamp(low, high),
            boxes.filter_boxes_by_area(min_area=0.0),
            boxes[0:2],
            boxes[torch.tensor([True, True], device=device)],
        ):
            self._assert_padding_rows(copied, rows, device, dtype)

    def test_list_padding_copies_are_independent_6283(self, device, dtype):
        boxes = self._padding_boxes(device, dtype)
        new = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        cloned = boxes.clone()
        cloned[0, 1:2] = new
        self._assert_padding_rows(cloned, [[_A, _NEW, None], _SAMPLE_1], device, dtype)
        self._assert_padding_rows(boxes, [_SAMPLE_0, _SAMPLE_1], device, dtype)
        written = boxes.index_put((torch.tensor([0], device=device), torch.tensor([2], device=device)), new)
        self._assert_padding_rows(written, [[_A, None, _NEW], _SAMPLE_1], device, dtype)
        self._assert_padding_rows(boxes, [_SAMPLE_0, _SAMPLE_1], device, dtype)

    def test_list_padding_follows_a_move_to_the_device_6283(self, device, dtype):
        # The object is built elsewhere and moved, so its keys and its tensors are on the device of the test.
        boxes = self._padding_boxes(torch.device("cpu"), dtype).to(device=device)
        self._assert_padding_rows(boxes, [_SAMPLE_0, _SAMPLE_1], device, dtype)
        new = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        boxes[torch.tensor([0], device=device), torch.tensor([1], device=device)] = new
        self._assert_padding_rows(boxes, [[_A, _NEW, None], _SAMPLE_1], device, dtype)
        selected = boxes[torch.tensor([True, False], device=device)]
        self._assert_padding_rows(selected, [[_A, _NEW, None]], device, dtype)

    def test_list_padding_write_then_merge_6283(self, device, dtype):
        # The merge moves every padding row behind the real rows of both operands, holes included.
        boxes = self._padding_boxes(device, dtype)
        new = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        boxes[0, 2:3] = new
        extra = Boxes.from_tensor(torch.tensor([[_B0], [_B1]], device=device, dtype=dtype), mode="xyxy")
        merged = boxes.merge(extra)
        self._assert_padding_rows(merged, [[_A, _NEW, _B0, None], [_B0, _B1, _B2, _B1]], device, dtype)
        reverse = extra.merge(boxes)
        self._assert_padding_rows(reverse, [[_B0, _A, _NEW, None], [_B1, _B0, _B1, _B2]], device, dtype)
        both = boxes.merge(self._padding_boxes(device, dtype))
        self._assert_padding_rows(both, [[_A, _NEW, _A, None, None, None], [*_SAMPLE_1, *_SAMPLE_1]], device, dtype)
        boxes.merge(extra, inplace=True)
        self._assert_padding_rows(boxes, [[_A, _NEW, _B0, None], [_B0, _B1, _B2, _B1]], device, dtype)

    def test_list_padding_merge_of_unbatched_selections_6283(self, device, dtype):
        # Each operand exports all of its rows, as the batched object's padded export does, and the merge keeps their
        # order: an unbatched object has no ragged export to trim for. The merged rows remember which were padding.
        boxes = self._padding_boxes(device, dtype)
        padded = boxes.to_tensor("xyxy", as_padded_sequence=True)
        merged = boxes[0].merge(boxes[1])
        self.assert_close(merged.to_tensor("xyxy"), padded.flatten(0, 1), atol=0.0, rtol=0.0)
        assert merged.data.shape == (6, 4, 2)
        restored = self._padding_boxes(device, dtype)
        restored[1] = merged[0:3]
        self._assert_padding_rows(restored, [_SAMPLE_0, _SAMPLE_0], device, dtype)

    def test_rebatched_selection_of_list_boxes_is_the_slice_6283(self, device, dtype):
        boxes = self._padding_boxes(device, dtype)
        rebatched = boxes[0][None].to_tensor("xyxy")
        assert isinstance(rebatched, list)
        self.assert_close(rebatched[0], boxes[0:1].to_tensor("xyxy")[0], atol=0.0, rtol=0.0)

    def test_convention_list_padding_is_not_filter_validity_6283(self, device, dtype):
        # The two record different things and export differently. A filtered row stays where it is as a zero row. A
        # padding row is trimmed from the default export and stays a stored row in the padded one, so ``_valid`` alone
        # could not express it. A stored padding row is zero, which the exclusive 'xyxy' export keeps as zeros.
        # The areas are 4 for _A, 6 for _B0 and _B1 and 9 for _B2, which the filter removes.
        boxes = self._padding_boxes(device, dtype).filter_boxes_by_area(max_area=8.0)
        exported = boxes.to_tensor("xyxy")
        zero = [0.0, 0.0, 0.0, 0.0]
        self.assert_close(exported[0], torch.tensor([_A], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(exported[1], torch.tensor([_B0, _B1, zero], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        padded = torch.tensor([[_A, zero, zero], [_B0, _B1, zero]], device=device, dtype=dtype)
        self.assert_close(boxes.to_tensor("xyxy", as_padded_sequence=True), padded, atol=0.0, rtol=0.0)
        masks = boxes.to_mask(10, 10)
        assert masks[0, 1:].count_nonzero() == 0
        assert masks[1, 2].count_nonzero() == 0

    def test_convention_index_put_raw_tensor_keeps_the_padding_6283(self, device, dtype):
        # A raw tensor brings coordinates and nothing else: padding stays padding, as a filtered row stays filtered, so
        # shifting a whole sample moves its padding rows without turning them into boxes.
        boxes = self._padding_boxes(device, dtype)
        shifted = boxes.index_put((torch.tensor([0], device=device),), boxes.data[:1] + 1.0)
        exported = shifted.to_tensor("xyxy")
        self.assert_close(exported[0], torch.tensor([_A], device=device, dtype=dtype) + 1.0, atol=0.0, rtol=0.0)
        assert [len(out) for out in exported] == [1, 3]

    @pytest.mark.parametrize(
        "mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "vertices", "vertices_plus"]
    )
    @pytest.mark.parametrize("index_put", [False, True])
    def test_convention_padding_written_to_dense_boxes_is_invalid_6283(self, index_put, mode, device, dtype):
        # A dense container has no trimmed export, so a padding row written to it is not a box: it exports as an exact
        # zero row instead of the stored zero corners' one-pixel box, and it draws no mask.
        list_boxes = self._padding_boxes(device, dtype)
        dense = Boxes.from_tensor(torch.tensor([_SAMPLE_1, _SAMPLE_1], device=device, dtype=dtype), mode="xyxy")
        real = dense.to_tensor(mode)
        if index_put:
            dense.index_put((torch.tensor([0], device=device),), list_boxes[0:1], inplace=True)
        else:
            dense[0] = list_boxes[0]
        assert dense._N is None
        exported = dense.to_tensor(mode)
        assert isinstance(exported, torch.Tensor)
        assert exported[0, 1:].count_nonzero() == 0
        self.assert_close(exported[1], real[1], atol=0.0, rtol=0.0)
        first = Boxes.from_tensor(torch.tensor([_A], device=device, dtype=dtype), mode="xyxy").to_tensor(mode)
        self.assert_close(exported[0, :1], first, atol=0.0, rtol=0.0)
        masks = dense.to_mask(10, 10)
        assert masks[0, 0].count_nonzero() > 0
        assert masks[0, 1:].count_nonzero() == 0

    def test_unpickle_with_padding_counts_6283(self, device, dtype):
        # A Boxes pickled by an earlier kornia records its padding as trailing counts, and loads as the same padding.
        boxes = self._padding_boxes(device, dtype)
        boxes.__dict__.pop("_padding", None)
        boxes.__dict__["_N"] = [2, 0]
        restored = pickle.loads(pickle.dumps(boxes))  # noqa: S301
        self._assert_padding_rows(restored, [_SAMPLE_0, _SAMPLE_1], device, dtype)
        restored[0] = restored[1]
        self._assert_padding_rows(restored, [_SAMPLE_1, _SAMPLE_1], device, dtype)

    def test_list_export_gradcheck_follows_the_written_rows_6283(self, device):
        def export(first, second, written):
            boxes = Boxes([first, second])
            boxes[0, 1:2] = Boxes(written)
            assert [len(rows) for rows in boxes.to_tensor("xyxy")] == [2, 2]
            return tuple(boxes.to_tensor("xyxy"))

        corners = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]], device=device, dtype=torch.float64)
        first = corners.clone().requires_grad_()
        second = torch.cat([corners + 1.0, corners + 2.0]).requires_grad_()
        written = (corners + 3.0).requires_grad_()
        self.gradcheck(export, (first, second, written))

    def test_padded_helper_zeroes_list_padding_6283(self, device, dtype):
        from kornia.augmentation.utils.helpers import _boxes_to_padded_tensor

        first = torch.tensor([_A], device=device, dtype=dtype)
        second = torch.tensor([_B0, _B1], device=device, dtype=dtype)
        exported = _boxes_to_padded_tensor(Boxes.from_tensor([first, second], mode="xyxy"), "xyxy")
        assert exported.shape == (2, 2, 4)
        assert (exported[0, 1] == 0).all()
        self.assert_close(exported[1], second)

    def test_tuple_key_of_device_tensors_on_list_boxes_6283(self, device, dtype):
        first = torch.tensor([_A], device=device, dtype=dtype)
        second = torch.tensor([_B0, _B1], device=device, dtype=dtype)
        boxes = Boxes.from_tensor([first, second], mode="xyxy")
        selected = boxes[(torch.tensor([1], device=device), torch.tensor([1], device=device))]
        self.assert_close(selected.to_tensor("xyxy", as_padded_sequence=True), second[1:])

    def test_loaded_list_boxes_keep_their_padding_on_the_cpu_6283(self, device, dtype):
        first = torch.tensor([_A], device=device, dtype=dtype)
        second = torch.tensor([_B0, _B1], device=device, dtype=dtype)
        buffer = io.BytesIO()
        torch.save(Boxes.from_tensor([first, second], mode="xyxy"), buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, map_location=device, weights_only=False)
        assert loaded._padding.device.type == "cpu"
        assert loaded._N == [1, 0]

    def test_scalar_selection_of_a_list_view_keeps_its_padding_6283(self, device, dtype):
        # A scalar selection of an unbatched object keeps a box axis (#6478). The padding mask takes that axis as
        # ``_valid`` does and stays shared, so a write through the selection marks the row of the parent as real.
        for key in (1, -2, torch.tensor(1, device=device)):
            boxes = self._padding_boxes(device, dtype)
            selected = boxes[0][key]
            assert selected.shape == (1, 4, 2)
            assert selected._padding.shape == selected._valid.shape == (1,)
            assert _same_storage(selected.data, boxes.data)
            assert _same_storage(selected._valid, boxes._valid)
            assert _same_storage(selected._padding, boxes._padding)
            selected[0] = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
            self._assert_padding_rows(boxes, [[_A, _NEW, None], _SAMPLE_1], device, dtype)

    def test_view_sweep_lists_every_public_method_6283(self):
        listed = {method for method, _ in _IN_PLACE_OPERATIONS.values()} | _LEAVES_THE_OBJECT_ALONE
        assert {name for name in dir(Boxes) if not name.startswith("_")} == listed

    @pytest.mark.parametrize("selection", ["int", "slice"])
    @pytest.mark.parametrize("target", ["view", "parent"])
    @pytest.mark.parametrize("operation", _IN_PLACE_OPERATIONS.keys())
    def test_view_shares_coordinates_and_masks_together_6283(self, operation, target, selection, device, dtype):
        # A selection shares its coordinates, its validity and its padding with its parent, all three or none. Rows
        # flagged through a mask whose coordinates another object holds would come apart from them on the next write.
        boxes = self._padding_boxes(device, dtype)
        view, row = (boxes[0], slice(1, 2)) if selection == "int" else (boxes[0:1], (0, slice(1, 2)))
        _IN_PLACE_OPERATIONS[operation][1](view if target == "view" else boxes)

        shared = _same_storage(view.data, boxes.data)
        assert _same_storage(view._valid, boxes._valid) == shared
        assert _same_storage(view._padding, boxes._padding) == shared

        def state(box):
            return box.data.clone(), box._valid.clone(), box._padding.clone()

        def written(box):
            value = Boxes.from_tensor(torch.tensor([_NEW], device=box.device, dtype=box.dtype), mode="xyxy")
            filtered = value.clone()
            filtered._valid[:] = False
            return value, filtered

        # A write through the view reaches the parent wholly or not at all, and the other way around.
        parent_before = state(boxes)
        value, filtered = written(view)
        view[row] = value
        view[row] = filtered
        data, valid, padding = state(boxes)
        if shared:
            assert not padding[0, 1]
            assert not valid[0, 1]
            self.assert_close(data[0, 1], value.data[0].to(data.dtype), atol=0.0, rtol=0.0)
        else:
            for after, before in zip((data, valid, padding), parent_before):
                assert torch.equal(after, before)

        view_before = state(view)
        value, filtered = written(boxes)
        boxes[0, 2:3] = value
        boxes[0, 2:3] = filtered
        data, valid, padding = state(view)
        data, valid, padding = (data, valid, padding) if selection == "int" else (data[0], valid[0], padding[0])
        if shared:
            assert not padding[2]
            assert not valid[2]
            self.assert_close(data[2], value.data[0].to(data.dtype), atol=0.0, rtol=0.0)
        else:
            for after, before in zip(state(view), view_before):
                assert torch.equal(after, before)

    def test_view_rebound_to_another_dtype_keeps_its_parents_rows_6283(self, device, dtype):
        boxes = self._padding_boxes(device, dtype)
        sample = boxes[0].to(dtype=_other_dtype(dtype))
        sample[1:2] = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        self._assert_padding_rows(boxes, [_SAMPLE_0, _SAMPLE_1], device, dtype)
        written = sample.to_tensor("xyxy", as_padded_sequence=True)
        self.assert_close(written[1], torch.tensor(_NEW, device=device, dtype=written.dtype), atol=0.0, rtol=0.0)

    def test_view_of_a_rebound_parent_keeps_its_rows_6283(self, device, dtype):
        boxes = self._padding_boxes(device, dtype)
        sample = boxes[0]
        boxes.to(dtype=_other_dtype(dtype))
        sample[1:2] = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy")
        assert boxes._N == [2, 0]
        assert boxes.data[0, 1].count_nonzero() == 0

    def test_selection_the_constructor_casts_shares_nothing_6283(self, device, dtype):
        # ``type`` accepts an integer dtype, and the constructor casts a selection of it to floating point, so the
        # selection holds a copy of the coordinates and must not share the masks.
        boxes = self._padding_boxes(device, dtype).type(torch.long)
        selected = boxes[0]
        assert selected.data.is_floating_point()
        assert not _same_storage(selected.data, boxes.data)
        assert not _same_storage(selected._valid, boxes._valid)
        assert not _same_storage(selected._padding, boxes._padding)
        selected[1:2] = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=selected.dtype), mode="xyxy")
        assert boxes._N == [2, 0]

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("export", ["trimmed", "padded", "to_mask"])
    def test_dynamo_list_padding_of_a_preconstructed_object_6283(self, export, device, dtype, torch_optimizer):
        # The object is built outside the graph, so its mask is an input of it. One compiled function follows objects
        # whose padding differs, an object that was written to included.
        if export == "trimmed" and torch_version_lt(2, 10, 0):
            pytest.skip(
                "fullgraph raises Unsupported at nonzero on torch 2.5.1 to 2.9.1 (measured); it passes from 2.10.0"
            )
        functions = {
            "trimmed": lambda boxes: boxes.to_tensor("xyxy"),
            "padded": lambda boxes: boxes.to_tensor("xyxy", as_padded_sequence=True),
            "to_mask": lambda boxes: boxes.to_mask(10, 10),
        }
        function = functions[export]
        compiled = torch_optimizer(function, fullgraph=True)
        first = torch.tensor([_A], device=device, dtype=dtype)
        three = torch.tensor(_SAMPLE_1, device=device, dtype=dtype)
        other = Boxes.from_tensor([three, three[:2]], mode="xyxy")
        written = self._padding_boxes(device, dtype)
        written[0] = written[1]
        for boxes in (Boxes.from_tensor([first, three], mode="xyxy"), other, written):
            actual, expected = compiled(boxes), function(boxes)
            pairs = list(zip(actual, expected)) if isinstance(expected, list) else [(actual, expected)]
            assert len(pairs) == (len(expected) if isinstance(expected, list) else 1)
            for out, want in pairs:
                self.assert_close(out, want, atol=0.0, rtol=0.0)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.skipif(
        torch_version_lt(2, 10, 0),
        reason="fullgraph raises Unsupported at nonzero for any list-built object on torch 2.5.1 to 2.9.1 (measured); "
        "it passes from 2.10.0",
    )
    def test_dynamo_list_padding_is_fullgraph_6283(self, device, dtype, torch_optimizer):
        # Writes, merges and both exports stay in one graph, for a written object as for one nothing touched.
        first = torch.tensor([_A], device=device, dtype=dtype)
        second = torch.tensor(_SAMPLE_1, device=device, dtype=dtype)
        new = Boxes.from_tensor(torch.tensor([_NEW], device=device, dtype=dtype), mode="xyxy").data

        def untouched(x, y):
            boxes = Boxes.from_tensor([x, y], mode="xyxy", validate_boxes=False)
            return boxes.to_tensor("xyxy"), boxes.to_tensor("xyxy", as_padded_sequence=True), boxes.to_mask(10, 10)

        def written(x, y, z):
            boxes = Boxes.from_tensor([x, y], mode="xyxy", validate_boxes=False)
            boxes[0, 1:2] = Boxes(z)
            merged = boxes.merge(Boxes(z.expand(2, -1, -1, -1)))
            return merged.to_tensor("xyxy"), merged.to_tensor("xyxy", as_padded_sequence=True), merged.to_mask(10, 10)

        for function, args in ((untouched, (first, second)), (written, (first, second, new))):
            exported, padded, masks = torch_optimizer(function, fullgraph=True)(*args)
            expected_exported, expected_padded, expected_masks = function(*args)
            assert len(exported) == len(expected_exported)
            for actual, expected in zip(exported, expected_exported):
                self.assert_close(actual, expected, atol=0.0, rtol=0.0)
            self.assert_close(padded, expected_padded, atol=0.0, rtol=0.0)
            self.assert_close(masks, expected_masks, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("key_kind", ["first", "last", "scalar_tensor"])
    def test_scalar_selection_keeps_validity_in_step_6478(
        self,
        key_kind: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        # #6478: a scalar selection carries the per-box validity of the row it selected.
        xyxy = torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 4.0, 4.0]], device=device, dtype=dtype)
        key = TestBoxesIndexing._key(key_kind, device)
        target = Boxes.from_tensor(xyxy)
        filtered = target.filter_boxes_by_area(min_area=2.0)

        selected = filtered[key]

        assert selected.shape == (1, 4, 2)
        assert selected._N is None
        assert selected._valid.shape == (1,)
        self.assert_close(selected._valid, filtered._valid[key].reshape(1), atol=0, rtol=0)
        self.assert_close(selected.to_tensor("xyxy"), filtered.to_tensor("xyxy")[key].unsqueeze(0), atol=0, rtol=0)

    def test_smoke(self, device, dtype):
        def _create_tensor_box():
            # Sample two points of the rectangle
            points = torch.rand(1, 4, device=device, dtype=dtype)

            # Fill according missing points
            tensor_boxes = torch.zeros(1, 4, 2, device=device, dtype=dtype)
            tensor_boxes[0, 0] = points[0][:2]
            tensor_boxes[0, 1, 0] = points[0][2]
            tensor_boxes[0, 1, 1] = points[0][1]
            tensor_boxes[0, 2] = points[0][2:]
            tensor_boxes[0, 3, 0] = points[0][0]
            tensor_boxes[0, 3, 1] = points[0][3]
            return tensor_boxes

        # Validate
        assert Boxes(_create_tensor_box())  # Validate 1 box

        # 2 boxes without batching (N, 4, 2) where N=2
        two_boxes = torch.cat([_create_tensor_box(), _create_tensor_box()])
        assert Boxes(two_boxes)

        # 2 boxes in batch (B, 1, 4, 2) where B=2
        batched_bbox = torch.stack([_create_tensor_box(), _create_tensor_box()])
        assert Boxes(batched_bbox)

    @pytest.mark.applies_to(
        when=lambda p: p["device_name"] != "mps",
        reason="MPS does not support float64; this test exercises the cast under float64",
    )
    def test_integer_input_respects_default_dtype_4379(self, device):
        # kornia#4379: integer boxes and transformation matrices were hardcoded to
        # float32 (`.float()`) regardless of the caller's default dtype. They now
        # cast to torch.get_default_dtype(). Pin the fix end to end and restore the
        # global default so the test cannot leak state to siblings.
        old_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            # Boxes constructor path (integer (N, 4, 2) vertex tensor, no mode conversion).
            boxes = Boxes(
                torch.tensor([[[0, 0], [2, 0], [0, 2], [2, 2]]], device=device),
                raise_if_not_floating_point=False,
            )
            assert boxes.data.dtype == torch.float64
            # _boxes_to_quadrilaterals path via from_tensor (integer xyxy input).
            boxes_from = Boxes.from_tensor(torch.tensor([[1, 1, 4, 3]], device=device), mode="xyxy")
            assert boxes_from.data.dtype == torch.float64
            # _transform_boxes path: an integer transformation matrix is cast to
            # the default dtype before the homography is applied.
            transformed = boxes_from.transform_boxes(torch.eye(3, dtype=torch.int64, device=device))
            assert transformed.data.dtype == torch.float64
            assert transformed.data.dtype == boxes_from.data.dtype
            # Value pin for the _transform_boxes cast: a translation above 2**24 is not
            # representable in float32, so reverting the cast to `.float()` cannot pass.
            # Under float64 (the default set above) it is preserved exactly.
            big = 2**24 + 5
            translate = torch.tensor([[1, 0, big], [0, 1, big], [0, 0, 1]], dtype=torch.int64, device=device)
            translated = boxes_from.transform_boxes(translate)
            assert translated.data.dtype == torch.float64
            expected = boxes_from.data.to(torch.float64) + big
            self.assert_close(translated.data, expected, atol=0.0, rtol=0.0)
        finally:
            torch.set_default_dtype(old_default)

    def test_get_boxes_shape(self, device, dtype):
        # The stored vertices are exclusive, so the extents are the plain coordinate differences.
        box = Boxes(torch.tensor([[[1.0, 1.0], [3.0, 2.0], [1.0, 2.0], [3.0, 1.0]]], device=device, dtype=dtype))
        t_boxes = torch.tensor(
            [[[1.0, 1.0], [3.0, 1.0], [1.0, 2.0], [3.0, 2.0]], [[5.0, 4.0], [2.0, 2.0], [5.0, 2.0], [2.0, 4.0]]],
            device=device,
            dtype=dtype,
        )  # (2, 4, 2)
        boxes = Boxes(t_boxes)
        boxes_batch = Boxes(t_boxes[None])  # (1, 2, 4, 2)

        # Single box
        h, w = box.get_boxes_shape()
        assert (h.item(), w.item()) == (1, 2)

        # Boxes
        h, w = boxes.get_boxes_shape()
        assert h.ndim == 1
        assert w.ndim == 1
        assert len(h) == 2
        assert len(w) == 2
        self.assert_close(h, torch.as_tensor([1.0, 2.0], device=device, dtype=dtype))
        self.assert_close(w, torch.as_tensor([2.0, 3.0], device=device, dtype=dtype))

        # Box batch
        h, w = boxes_batch.get_boxes_shape()
        assert h.ndim == 2
        assert w.ndim == 2
        assert h.shape == (1, 2)
        assert w.shape == (1, 2)
        self.assert_close(h, torch.as_tensor([[1.0, 2.0]], device=device, dtype=dtype))
        self.assert_close(w, torch.as_tensor([[2.0, 3.0]], device=device, dtype=dtype))

    def test_get_boxes_shape_batch(self, device, dtype):
        t_box1 = torch.tensor([[[1.0, 1.0], [3.0, 2.0], [3.0, 1.0], [1.0, 2.0]]], device=device, dtype=dtype)
        t_box2 = torch.tensor([[[5.0, 2.0], [2.0, 2.0], [5.0, 4.0], [2.0, 4.0]]], device=device, dtype=dtype)
        batched_boxes = Boxes(torch.stack([t_box1, t_box2]))

        h, w = batched_boxes.get_boxes_shape()
        assert h.ndim == 2
        assert w.ndim == 2
        assert h.shape == (2, 1)
        assert w.shape == (2, 1)
        self.assert_close(h, torch.as_tensor([[1], [2]], device=device, dtype=dtype))
        self.assert_close(w, torch.as_tensor([[2], [3]], device=device, dtype=dtype))

    @pytest.mark.parametrize("shape", [(1, 4), (1, 1, 4)])
    def test_from_tensor(self, shape, device, dtype):
        box_xyxy = torch.as_tensor([[1, 2, 3, 4]], device=device, dtype=dtype).view(*shape)
        box_xyxy_plus = torch.as_tensor([[1, 2, 2, 3]], device=device, dtype=dtype).view(*shape)
        box_xywh = torch.as_tensor([[1, 2, 2, 2]], device=device, dtype=dtype).view(*shape)
        box_vertices = torch.as_tensor([[[1, 2], [3, 2], [3, 4], [1, 4]]], device=device, dtype=dtype).view(*shape, 2)
        box_vertices_plus = torch.as_tensor([[[1, 2], [2, 2], [2, 3], [1, 3]]], device=device, dtype=dtype).view(
            *shape, 2
        )

        # The stored form is the exclusive 'vertices' one.
        expected_box = torch.as_tensor([[[1, 2], [3, 2], [3, 4], [1, 4]]], device=device, dtype=dtype).view(*shape, 2)

        boxes_xyxy = Boxes.from_tensor(box_xyxy, mode="xyxy").data
        boxes_xyxy_plus = Boxes.from_tensor(box_xyxy_plus, mode="xyxy_plus").data
        boxes_xywh = Boxes.from_tensor(box_xywh, mode="xywh").data
        box_vertices = Boxes.from_tensor(box_vertices, mode="vertices").data
        boxes_vertices_plus = Boxes.from_tensor(box_vertices_plus, mode="vertices_plus").data

        assert boxes_xyxy.shape == expected_box.shape
        self.assert_close(boxes_xyxy, expected_box)

        assert boxes_xyxy_plus.shape == expected_box.shape
        self.assert_close(boxes_xyxy_plus, expected_box)

        assert boxes_xywh.shape == expected_box.shape
        self.assert_close(boxes_xywh, expected_box)

        assert box_vertices.shape == expected_box.shape
        self.assert_close(box_vertices, expected_box)

        assert boxes_vertices_plus.shape == expected_box.shape
        self.assert_close(boxes_vertices_plus, expected_box)

    @pytest.mark.parametrize(
        "mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "vertices", "vertices_plus"]
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_from_tensor_accepts_nested_numeric_list(self, mode, batched, device, dtype):
        """A nested Python list converts like the tensor it spells, in every mode."""
        rows = [[1.0, 2.0, 5.0, 4.0], [6.0, 3.0, 9.0, 8.0]]
        if mode.startswith("vertices"):
            rows = Boxes.from_tensor(torch.tensor(rows), mode="xyxy").to_tensor(mode).tolist()
        if batched:
            rows = [rows]
        boxes = Boxes.from_tensor(rows, mode=mode)
        expected = Boxes.from_tensor(torch.tensor(rows, device=device, dtype=dtype), mode=mode)
        assert boxes.data.shape == expected.data.shape
        self.assert_close(boxes.data.to(device=device, dtype=dtype), expected.data)
        self.assert_close(boxes.to_tensor(mode).to(device=device, dtype=dtype), expected.to_tensor(mode))

    def test_from_tensor_nested_numeric_list_honours_validate_boxes(self):
        with pytest.raises(ValueError, match="negative widths"):
            Boxes.from_tensor([[1.0, 2.0, -3.0, 4.0]], mode="xyxy")
        assert Boxes.from_tensor([[1.0, 2.0, -3.0, 4.0]], mode="xyxy", validate_boxes=False).data.shape == (1, 4, 2)

    @pytest.mark.parametrize("mode", ["xyxy", "xywh", "cxcywh", "cxcywh_plus", "vertices"])
    def test_from_tensor_accepts_empty_list(self, mode):
        """An empty Python list yields an empty boxes tensor, as an empty (0, 4) tensor does."""
        boxes = Boxes.from_tensor([], mode=mode)
        assert boxes.data.shape == (0, 4, 2)
        assert boxes.to_tensor("xyxy").shape == (0, 4)

    def test_from_tensor_empty_list_checks_mode(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            Boxes.from_tensor([], mode="bogus")

    @pytest.mark.parametrize("shape", [(1, 4), (1, 1, 4)])
    def test_from_invalid_tensor(self, shape, device, dtype):
        box_xyxy = torch.as_tensor([[1, 2, -3, 4]], device=device, dtype=dtype).view(*shape)  # Invalid width
        box_xyxy_plus = torch.as_tensor([[1, 2, 0, 3]], device=device, dtype=dtype).view(*shape)  # Invalid height

        try:
            Boxes.from_tensor(box_xyxy, mode="xyxy")
            raise AssertionError("Boxes.from_tensor should have raised any exception")
        except ValueError:
            pass

        try:
            Boxes.from_tensor(box_xyxy_plus, mode="xyxy_plus")
            raise AssertionError("Boxes.from_tensor should have raised any exception")
        except ValueError:
            pass

    @pytest.mark.parametrize("shape", [(1, 4), (1, 1, 4)])
    def test_boxes_to_tensor(self, shape, device, dtype):
        # quadrilateral with randomized vertices to reflect possible transforms, stored as exclusive vertices.
        box = Boxes(torch.as_tensor([[[3, 2], [3, 4], [1, 4], [1, 2]]], device=device, dtype=dtype).view(*shape, 2))

        expected_box_xyxy = torch.as_tensor([[1, 2, 3, 4]], device=device, dtype=dtype).view(*shape)
        expected_box_xyxy_plus = torch.as_tensor([[1, 2, 2, 3]], device=device, dtype=dtype).view(*shape)
        expected_box_xywh = torch.as_tensor([[1, 2, 2, 2]], device=device, dtype=dtype).view(*shape)
        expected_box_cxcywh = torch.as_tensor([[2, 3, 2, 2]], device=device, dtype=dtype).view(*shape)
        expected_box_cxcywh_plus = torch.as_tensor([[1.5, 2.5, 2, 2]], device=device, dtype=dtype).view(*shape)
        expected_vertices = torch.as_tensor([[[1, 2], [3, 2], [3, 4], [1, 4]]], device=device, dtype=dtype).view(
            *shape, 2
        )
        expected_vertices_plus = torch.as_tensor([[[1, 2], [2, 2], [2, 3], [1, 3]]], device=device, dtype=dtype).view(
            *shape, 2
        )

        boxes_xyxy = box.to_tensor(mode="xyxy")
        boxes_xyxy_plus = box.to_tensor(mode="xyxy_plus")
        boxes_xywh = box.to_tensor(mode="xywh")
        boxes_cxcywh = box.to_tensor(mode="cxcywh")
        boxes_cxcywh_plus = box.to_tensor(mode="cxcywh_plus")
        boxes_vertices = box.to_tensor(mode="vertices")
        boxes_vertices_plus = box.to_tensor(mode="vertices_plus")

        assert boxes_xyxy.shape == expected_box_xyxy.shape
        self.assert_close(boxes_xyxy, expected_box_xyxy)

        assert boxes_xyxy_plus.shape == expected_box_xyxy_plus.shape
        self.assert_close(boxes_xyxy_plus, expected_box_xyxy_plus)

        assert boxes_xywh.shape == expected_box_xywh.shape
        self.assert_close(boxes_xywh, expected_box_xywh)

        assert boxes_cxcywh.shape == expected_box_cxcywh.shape
        self.assert_close(boxes_cxcywh, expected_box_cxcywh)

        assert boxes_cxcywh_plus.shape == expected_box_cxcywh_plus.shape
        self.assert_close(boxes_cxcywh_plus, expected_box_cxcywh_plus)

        assert boxes_vertices.shape == expected_vertices.shape
        self.assert_close(boxes_vertices, expected_vertices)

        assert boxes_vertices_plus.shape == expected_vertices_plus.shape
        self.assert_close(boxes_vertices_plus, expected_vertices_plus)

    @pytest.mark.parametrize(
        "mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "vertices", "vertices_plus"]
    )
    def test_boxes_list_to_tensor_list(self, mode, device, dtype):
        if mode == "vertices":
            item = torch.as_tensor([[[1, 2], [3, 2], [3, 4], [1, 4]]], device=device, dtype=dtype)
        elif mode == "vertices_plus":
            item = torch.as_tensor([[[1, 2], [2, 2], [2, 3], [1, 3]]], device=device, dtype=dtype)
        else:
            item = torch.as_tensor([[1, 1, 5, 5]], device=device, dtype=dtype)
        src = [item, torch.cat([item, item])]
        box = Boxes.from_tensor(src, mode=mode)
        out = box.to_tensor(mode)
        assert isinstance(out, list)
        self.assert_close(out[0], src[0], atol=0.0, rtol=0.0)
        self.assert_close(out[1], src[1], atol=0.0, rtol=0.0)

    def test_boxes_to_mask(self, device, dtype):
        # Exclusive stored vertices: the first box covers columns 1-3 and rows 1-2.
        t_box1 = torch.tensor(
            [[[1.0, 1.0], [4.0, 1.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype
        )  # (1, 4, 2)
        t_box2 = torch.tensor(
            [[[2.0, 2.0], [5.0, 2.0], [5.0, 6.0], [2.0, 5.0]]], device=device, dtype=dtype
        )  # (1, 4, 2)
        box1, box2 = Boxes(t_box1), Boxes(t_box2)
        two_boxes = Boxes(torch.cat([t_box1, t_box2]))  # (2, 4, 2)
        batched_boxes = Boxes(torch.stack([t_box1, t_box2]))  # (2, 1, 4, 2)

        height, width = 7, 5

        expected_mask1 = torch.tensor(
            [
                [
                    [0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0],
                    [0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_mask2 = torch.tensor(
            [
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 1, 1, 1],
                    [0, 0, 1, 1, 1],
                    [0, 0, 1, 1, 1],
                    [0, 0, 1, 1, 1],
                    [0, 0, 0, 0, 0],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        expected_two_masks = torch.cat([expected_mask1, expected_mask2])
        expected_batched_masks = torch.stack([expected_mask1, expected_mask2])

        mask1 = box1.to_mask(height, width)
        mask2 = box2.to_mask(height, width)
        two_masks = two_boxes.to_mask(height, width)
        batched_masks = batched_boxes.to_mask(height, width)

        assert mask1.shape == expected_mask1.shape
        self.assert_close(mask1, expected_mask1)

        assert mask2.shape == expected_mask2.shape
        self.assert_close(mask2, expected_mask2)

        assert two_masks.shape == expected_two_masks.shape
        self.assert_close(two_masks, expected_two_masks)

        assert batched_masks.shape == expected_batched_masks.shape
        self.assert_close(batched_masks, expected_batched_masks)

    def test_to(self, device, dtype):
        boxes = Boxes.from_tensor(torch.as_tensor([[1, 2, 3, 4]], device="cpu", dtype=torch.float32))
        assert boxes.to(device=device).data.device == device
        assert boxes.to(dtype=dtype).data.dtype == dtype

        boxes_moved = boxes.to(device, dtype)
        assert boxes_moved is boxes  # to is an inplace op.
        assert boxes_moved.data.device == device, boxes_moved.data.dtype == dtype

    def test_gradcheck(self, device):
        def apply_boxes_method(tensor: torch.Tensor, method: str, **kwargs):
            boxes = Boxes(tensor)
            result = getattr(boxes, method)(**kwargs)
            return result.data if isinstance(result, Boxes) else result

        t_boxes1 = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]]], device=device, dtype=torch.float64)

        t_boxes2 = t_boxes1.detach().clone()
        t_boxes3 = t_boxes1.detach().clone()
        t_boxes4 = t_boxes1.detach().clone()
        t_boxes_xyxy = torch.tensor([[1.0, 3.0, 5.0, 6.0]])
        t_boxes_xyxy1 = t_boxes_xyxy.detach().clone()

        self.gradcheck(partial(apply_boxes_method, method="to_tensor"), (t_boxes2,))
        self.gradcheck(partial(apply_boxes_method, method="to_tensor", mode="xyxy_plus"), (t_boxes3,))
        self.gradcheck(partial(apply_boxes_method, method="to_tensor", mode="vertices_plus"), (t_boxes4,))
        self.gradcheck(partial(apply_boxes_method, method="get_boxes_shape"), (t_boxes1,))
        self.gradcheck(lambda x: Boxes.from_tensor(x, mode="xyxy_plus").data, (t_boxes_xyxy,))
        self.gradcheck(lambda x: Boxes.from_tensor(x, mode="xywh").data, (t_boxes_xyxy1,))

    def test_merge(self, device, dtype):
        # --- Unbatched: (N, 4, 2) + (M, 4, 2) -> (N+M, 4, 2) ---
        # On base (dim=1) this produced shape (1, 8, 2) and to_tensor("xyxy")
        # returned the single union row [[1, 2, 9, 8]] instead of two rows.
        a = Boxes.from_tensor(torch.tensor([[1.0, 2.0, 5.0, 4.0]], device=device, dtype=dtype), mode="xyxy")
        b = Boxes.from_tensor(torch.tensor([[6.0, 3.0, 9.0, 8.0]], device=device, dtype=dtype), mode="xyxy")
        m = a.merge(b)

        assert m.data.shape == (2, 4, 2), f"Unbatched merge shape: expected (2, 4, 2), got {m.data.shape}"
        expected_unbatched = torch.tensor([[1.0, 2.0, 5.0, 4.0], [6.0, 3.0, 9.0, 8.0]], device=device, dtype=dtype)
        self.assert_close(m.to_tensor("xyxy"), expected_unbatched)

        # --- Batched: (B, N, 4, 2) + (B, M, 4, 2) -> (B, N+M, 4, 2) ---
        # Verify that dim=-3 leaves the batched axis unchanged.
        a_b = Boxes.from_tensor(
            torch.tensor([[[1.0, 2.0, 5.0, 4.0]], [[0.0, 0.0, 3.0, 3.0]]], device=device, dtype=dtype), mode="xyxy"
        )
        b_b = Boxes.from_tensor(
            torch.tensor([[[6.0, 3.0, 9.0, 8.0]], [[4.0, 4.0, 7.0, 7.0]]], device=device, dtype=dtype), mode="xyxy"
        )
        m_b = a_b.merge(b_b)

        assert m_b.data.shape == (2, 2, 4, 2), f"Batched merge shape: expected (2, 2, 4, 2), got {m_b.data.shape}"
        expected_batched = torch.tensor(
            [[[1.0, 2.0, 5.0, 4.0], [6.0, 3.0, 9.0, 8.0]], [[0.0, 0.0, 3.0, 3.0], [4.0, 4.0, 7.0, 7.0]]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(m_b.to_tensor("xyxy"), expected_batched)

        # --- Inplace path returns self and updates data ---
        a2 = Boxes.from_tensor(torch.tensor([[1.0, 2.0, 5.0, 4.0]], device=device, dtype=dtype), mode="xyxy")
        b2 = Boxes.from_tensor(torch.tensor([[6.0, 3.0, 9.0, 8.0]], device=device, dtype=dtype), mode="xyxy")
        result = a2.merge(b2, inplace=True)
        assert result is a2, "inplace=True must return self"
        assert a2.data.shape == (2, 4, 2)
        self.assert_close(a2.to_tensor("xyxy"), expected_unbatched)

        # --- List padding is moved behind merged boxes and remains metadata ---
        # Build from a list so that _N is set (variable-length list padding).
        # from_tensor with a list of (N, 4) tensors of different lengths produces a
        # batched (B, max_N, 4, 2) tensor with _N recording per-batch padding.
        src1 = torch.tensor([[1.0, 2.0, 5.0, 4.0]], device=device, dtype=dtype)  # (1, 4) — 1 box
        src2 = torch.tensor(
            [[1.0, 2.0, 5.0, 4.0], [6.0, 3.0, 9.0, 8.0]], device=device, dtype=dtype
        )  # (2, 4) — 2 boxes
        list_boxes = Boxes.from_tensor([src1, src2], mode="xyxy")
        assert list_boxes._N is not None, "Prerequisite: _N must be set for list-constructed Boxes"
        # list_boxes is batched (B=2, max_N=2, 4, 2); extra must match batch dim B=2.
        extra_batched = Boxes.from_tensor(
            torch.tensor([[[6.0, 3.0, 9.0, 8.0]], [[0.0, 0.0, 3.0, 3.0]]], device=device, dtype=dtype),
            mode="xyxy",
        )
        merged_list = list_boxes.merge(extra_batched)
        assert merged_list._N == [1, 0]
        merged_tensors = merged_list.to_tensor("xyxy")
        assert isinstance(merged_tensors, list)
        extra_tensors = extra_batched.to_tensor("xyxy")
        assert isinstance(extra_tensors, torch.Tensor)
        self.assert_close(merged_tensors[0], torch.cat([src1, extra_tensors[0]]))
        self.assert_close(merged_tensors[1], torch.cat([src2, extra_tensors[1]]))

        # Both operands may be list-backed, so their per-row padding counts must be combined.
        other_list = Boxes.from_tensor(
            [
                torch.tensor([[6.0, 3.0, 9.0, 8.0], [0.0, 0.0, 3.0, 3.0]], device=device, dtype=dtype),
                torch.tensor([[4.0, 4.0, 7.0, 7.0]], device=device, dtype=dtype),
            ],
            mode="xyxy",
        )
        other_tensors = other_list.to_tensor("xyxy")
        assert isinstance(other_tensors, list)
        expected_list = [torch.cat([src1, other_tensors[0]]), torch.cat([src2, other_tensors[1]])]

        merged_lists = list_boxes.merge(other_list)
        assert merged_lists._N == [1, 1]
        actual_list = merged_lists.to_tensor("xyxy")
        assert isinstance(actual_list, list)
        for actual, expected in zip(actual_list, expected_list):
            self.assert_close(actual, expected)

        # The dense operand may also be on the left of a list-backed operand.
        dense_first = extra_batched.merge(other_list)
        assert dense_first._N == [0, 1]
        actual_dense_first = dense_first.to_tensor("xyxy")
        assert isinstance(actual_dense_first, list)
        for dense_row, other_row, actual in zip(extra_tensors, other_tensors, actual_dense_first):
            self.assert_close(actual, torch.cat([dense_row, other_row]))

        result = list_boxes.merge(other_list, inplace=True)
        assert result is list_boxes
        assert list_boxes._N == [1, 1]
        actual_inplace = list_boxes.to_tensor("xyxy")
        assert isinstance(actual_inplace, list)
        for actual, expected in zip(actual_inplace, expected_list):
            self.assert_close(actual, expected)

    def test_compute_area(self):
        # Rectangle
        box_1 = [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]]
        # Trapezoid
        box_2 = [[0.0, 0.0], [60.0, 0.0], [40.0, 50.0], [20.0, 50.0]]
        # Parallelogram
        box_3 = [[0.0, 0.0], [100.0, 0.0], [120.0, 50.0], [20.0, 50.0]]
        # Random quadrilateral
        box_4 = [
            [50.0, 50.0],
            [150.0, 250.0],
            [0.0, 500.0],
            [27.0, 80],
        ]
        # Random quadrilateral
        box_5 = [
            [0.0, 0.0],
            [150.0, 0.0],
            [150.0, 150.0],
            [0.0, 0.5],
        ]
        # Rectangle with minus coordinates
        box_6 = [[-500.0, -500.0], [-300.0, -500.0], [-300.0, -300.0], [-500.0, -300.0]]

        expected_values = [5000.0, 2000.0, 5000.0, 31925.0, 11287.5, 40000.0]
        box_coordinates = torch.tensor([box_1, box_2, box_3, box_4, box_5, box_6])
        computed_areas = Boxes(box_coordinates).compute_area().tolist()
        computed_areas_w_batch = Boxes(box_coordinates.reshape(2, 3, 4, 2)).compute_area().tolist()
        flattened_computed_areas_w_batch = [area for batch in computed_areas_w_batch for area in batch]
        assert all(
            computed_area == expected_area for computed_area, expected_area in zip(computed_areas, expected_values)
        )
        assert all(
            computed_area == expected_area
            for computed_area, expected_area in zip(flattened_computed_areas_w_batch, expected_values)
        )

    def test_compute_area_translated_values_and_gradients(self, device, dtype):
        # Areas are width*height, (parallel sides' sum)*height/2, and the determinant of the two edge vectors.
        # For these CCW corners, dA/d(x_i,y_i) = (y_next-y_prev, x_prev-x_next)/2.
        corners = torch.tensor(
            [
                [[300, 300], [310, 300], [310, 310], [300, 310]],
                [[300, 300], [316, 300], [312, 308], [304, 308]],
                [[300, 300], [316, 304], [312, 312], [296, 308]],
            ],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        area = Boxes(corners).compute_area()
        assert area.dtype == dtype
        self.assert_close(area, torch.tensor([100, 96, 144], device=device, dtype=dtype), atol=0, rtol=0)
        expected_grad = torch.tensor(
            [
                [[-5, -5], [5, -5], [5, 5], [-5, 5]],
                [[-4, -6], [4, -6], [4, 6], [-4, 6]],
                [[-2, -10], [6, -6], [2, 10], [-6, 6]],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(torch.autograd.grad(area.sum(), corners)[0], expected_grad, atol=0, rtol=0)

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="these dtypes represent adjacent pixels at 8192")
    def test_compute_area_small_box_far_from_origin(self, device, dtype):
        corners = torch.tensor([[[8192, 8192], [8193, 8192], [8193, 8193], [8192, 8193]]], device=device, dtype=dtype)
        self.assert_close(Boxes(corners).compute_area(), torch.ones(1, device=device, dtype=dtype), atol=0, rtol=0)

    @pytest.mark.applies_to(dtypes=("float16",), reason="the area fits float16, the doubled shoelace sum does not")
    def test_compute_area_float16_sum_above_range(self, device, dtype):
        # 200 * 300 = 60000 <= 65504, while the shoelace terms sum to 2 * 60000.
        corners = torch.tensor([[[0, 0], [200, 0], [200, 300], [0, 300]]], device=device, dtype=dtype)
        expected = torch.tensor([60000], device=device, dtype=dtype)
        self.assert_close(Boxes(corners).compute_area(), expected, atol=0, rtol=0)

    def test_filter_boxes_by_area_keeps_translated_small_boxes(self, device, dtype):
        corners = torch.tensor([[[300, 300], [310, 300], [310, 310], [300, 310]]], device=device, dtype=dtype)
        filtered = Boxes(corners).filter_boxes_by_area(min_area=50, max_area=150)
        self.assert_close(filtered.data, corners, atol=0, rtol=0)

    def test_gradcheck_compute_area_translated(self, device):
        corners = torch.tensor(
            [[[300, 300], [316, 304], [312, 312], [296, 308]]],
            device=device,
            dtype=torch.float64,
            requires_grad=True,
        )
        self.gradcheck(lambda data: Boxes(data).compute_area(), (corners,))

    @pytest.mark.applies_to(
        when=lambda p: p["optimizer_backend"] != "jit", reason="TorchScript cannot compile a Boxes method"
    )
    def test_dynamo_compute_area_translated(self, device, dtype, torch_optimizer, optimizer_backend):
        corners = torch.tensor([[[300, 300], [310, 300], [310, 310], [300, 310]]], device=device, dtype=dtype)
        actual = torch_optimizer(lambda data: Boxes(data).compute_area(), fullgraph=True)(corners)
        self.assert_close(actual, torch.tensor([100], device=device, dtype=dtype), atol=0, rtol=0)

    def test_compute_area_supports_non_contiguous_batched_boxes(self, device, dtype):
        boxes_n_b = torch.tensor(
            [
                [
                    [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]],
                    [[10.0, 10.0], [12.0, 10.0], [12.0, 12.0], [10.0, 12.0]],
                ],
                [
                    [[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]],
                    [[1.0, 1.0], [6.0, 1.0], [6.0, 7.0], [1.0, 7.0]],
                ],
                [
                    [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 4.0]],
                    [[2.0, 2.0], [5.0, 2.0], [5.0, 6.0], [2.0, 6.0]],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        boxes_b_n = boxes_n_b.transpose(0, 1)
        assert boxes_b_n.shape == (2, 3, 4, 2)
        assert not boxes_b_n.is_contiguous()

        area = Boxes(boxes_b_n).compute_area()

        expected = torch.tensor([[12.0, 6.0, 12.0], [4.0, 30.0, 12.0]], device=device, dtype=dtype)
        assert torch.equal(area, expected)

        # transform_boxes (and translate, which calls it) flattened the same layout with .view too.
        shift = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, dtype=dtype)
        translated = Boxes(boxes_b_n).translate(shift).data
        expected_translated = boxes_b_n.contiguous() + shift[:, None, None, :]
        assert torch.equal(translated, expected_translated)

    def test_convention_compute_area_is_shoelace_of_exclusive_vertices_4010(self, device, dtype):
        # kornia#4010: compute_area applied shoelace to the stored inclusive vertices, so a valid exclusive
        # 2-by-1 box collapsed to a line. On the exclusive vertices it has area two, and a raw rectangle spanning
        # x = 1..4 and y = 1..3 has area six, as get_boxes_shape reports.
        two_by_one = Boxes.from_tensor(torch.tensor([[[1.0, 1.0, 3.0, 2.0]]], device=device, dtype=dtype), mode="xyxy")
        four_by_three = Boxes(
            torch.tensor([[[1.0, 1.0], [4.0, 1.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        )
        self.assert_close(
            two_by_one.compute_area(), torch.tensor([[2.0]], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )
        self.assert_close(
            four_by_three.compute_area(), torch.tensor([6.0], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )

    def test_convention_compute_area_matches_get_boxes_shape_product_4010(self, device, dtype):
        # kornia#4010: the area agrees with the container's own height and width terms.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 1.0, 3.0, 2.0]]], device=device, dtype=dtype), mode="xyxy")
        heights, widths = boxes.get_boxes_shape()
        self.assert_close(boxes.compute_area(), heights * widths)

    def test_convention_pad_and_unpad_use_left_right_top_bottom_in_place(self, device, dtype):
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype), mode="xyxy")
        original = boxes.data.clone()
        padding = torch.tensor([[10.0, 99.0, 20.0, 88.0]], device=device, dtype=dtype)
        result = boxes.pad(padding)
        assert result is boxes
        expected = original + torch.tensor([10.0, 20.0], device=device, dtype=dtype)
        self.assert_close(boxes.data, expected, atol=0.0, rtol=0.0)
        assert boxes.unpad(padding) is boxes
        self.assert_close(boxes.data, original, atol=0.0, rtol=0.0)

    def test_wart_clamp_tuple_bounds_and_outside_box_behavior_4017(self, device, dtype):
        # Wart pin for kornia#4017: tuple bounds are no longer advertised and raise, as documented;
        # tensor bounds clamp every vertex, collapsing a wholly outside box.
        boxes = Boxes.from_tensor(
            torch.tensor([[[8.0, 9.0, 10.0, 11.0]]], device=device, dtype=dtype),
            mode="xyxy",
        )
        with pytest.raises(NotImplementedError, match=r"\(B, 2\).*torch\.Tensor.*tuple"):
            boxes.clamp((0, 0), (5, 5))
        clamped = boxes.clamp(
            torch.tensor([[0.0, 0.0]], device=device, dtype=dtype),
            torch.tensor([[5.0, 5.0]], device=device, dtype=dtype),
        )
        expected = torch.full((1, 1, 4, 2), 5.0, device=device, dtype=dtype)
        self.assert_close(clamped.data, expected, atol=0.0, rtol=0.0)
        self.assert_close(
            boxes.data,
            Boxes.from_tensor(torch.tensor([[[8.0, 9.0, 10.0, 11.0]]], device=device, dtype=dtype), mode="xyxy").data,
            atol=0.0,
            rtol=0.0,
        )

    def test_wart_trim_is_deprecated_and_fast_translate_is_unsupported_4017(self, device, dtype):
        # Wart pin for kornia#4017: trim warns that it's deprecated and still raises,
        # and "fast" is no longer advertised and raises.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype), mode="xyxy")
        with pytest.raises(NotImplementedError, match=r"accepts `method='warp'`"):
            boxes.translate(torch.tensor([[1.0, 2.0]], device=device, dtype=dtype), method="fast")
        with (
            pytest.warns(DeprecationWarning, match=r"Boxes\.trim") as record,
            pytest.raises(NotImplementedError, match=r"Boxes\.trim.*not implemented"),
        ):
            boxes.trim()
        assert len(record) == 1
        assert record[0].filename == __file__

    def test_convention_transform_boxes_in_place_rebinds_data(self, device, dtype):
        # transform_boxes leaves its input unchanged by default. Its in-place
        # twin returns self but rebinds storage, leaving prior data references stale.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype), mode="xyxy")
        original = boxes.data
        matrix = torch.tensor([[[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        transformed = boxes.transform_boxes(matrix)
        assert transformed is not boxes
        self.assert_close(transformed.data, original + torch.tensor([10.0, 20.0], device=device, dtype=dtype))
        self.assert_close(boxes.data, original, atol=0.0, rtol=0.0)
        assert boxes.transform_boxes_(matrix) is boxes
        assert boxes.data.data_ptr() != original.data_ptr()
        self.assert_close(
            original,
            Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype), mode="xyxy").data,
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_translate_warp_uses_batched_xy_displacements(self, device, dtype):
        # Convention pin: each row of size supplies an (x, y) displacement for
        # its batch item. Asymmetric values catch an accidental axis swap.
        boxes = Boxes.from_tensor(
            torch.tensor([[[1.0, 2.0, 5.0, 4.0]], [[10.0, 20.0, 14.0, 23.0]]], device=device, dtype=dtype),
            mode="xyxy",
        )
        translated = boxes.translate(torch.tensor([[3.0, -7.0], [-5.0, 11.0]], device=device, dtype=dtype))
        expected = torch.tensor(
            [
                [[[4.0, -5.0], [8.0, -5.0], [8.0, -3.0], [4.0, -3.0]]],
                [[[5.0, 31.0], [9.0, 31.0], [9.0, 34.0], [5.0, 34.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(translated.data, expected, atol=0.0, rtol=0.0)
        assert translated is not boxes

    def test_translate_unknown_method_raises(self, device, dtype):
        # The message names the accepted method and repeats the rejected one, so a typo is visible.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype), mode="xyxy")
        with pytest.raises(NotImplementedError, match=r"accepts `method='warp'`; got method='wrap'"):
            boxes.translate(torch.tensor([[1.0, 2.0]], device=device, dtype=dtype), method="wrap")

    def test_convention_filter_boxes_by_area_reads_the_exclusive_area_4010(self, device, dtype):
        # kornia#4010: filtering acts on compute_area, which gave the valid two-by-one box an area of zero, so
        # min_area=1 zeroed it. Its area is two: it stays at min_area=2 and is zeroed, not removed, above that.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 1.0, 3.0, 2.0]]], device=device, dtype=dtype), mode="xyxy")
        self.assert_close(boxes.filter_boxes_by_area(min_area=2.0).data, boxes.data, atol=0.0, rtol=0.0)
        filtered = boxes.filter_boxes_by_area(min_area=2.5)
        assert filtered is not boxes
        self.assert_close(filtered.data, torch.zeros_like(boxes.data), atol=0.0, rtol=0.0)
        assert filtered.data.shape == boxes.data.shape
        assert not torch.equal(boxes.data, torch.zeros_like(boxes.data))

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("batched", [False, True])
    def test_filter_exports_and_masks_4714(self, inplace, batched, device, dtype, monkeypatch):
        xyxy = torch.tensor(
            [[1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 2.0, 2.0], [2.0, 2.0, 5.0, 5.0]], device=device, dtype=dtype
        )
        if batched:
            xyxy = torch.stack([xyxy, xyxy.flip(0).roll(1, 0)])
        boxes = Boxes.from_tensor(xyxy)
        before = boxes.clone()
        filtered = boxes.filter_boxes_by_area(min_area=2.0, inplace=inplace)
        invalid = (xyxy[..., 2] - xyxy[..., 0]) == 1
        assert (filtered is boxes) == inplace
        for mode in ("xyxy", "xywh", "vertices", "xyxy_plus", "vertices_plus"):
            expected = before.to_tensor(mode)
            expected[invalid] = 0
            self.assert_close(filtered.to_tensor(mode), expected, atol=0.0, rtol=0.0)
        expected_mask = before.to_mask(6, 6)
        expected_mask[invalid] = 0
        self.assert_close(filtered.to_mask(6, 6), expected_mask, atol=0.0, rtol=0.0)
        monkeypatch.setattr(boxes_module, "is_compiling", lambda: True)
        self.assert_close(filtered.to_mask(6, 6), expected_mask, atol=0.0, rtol=0.0)
        if not inplace:
            self.assert_close(boxes.to_tensor("xyxy"), xyxy, atol=0.0, rtol=0.0)

    def test_filter_origin_all_none_and_repeat_4714(self, device, dtype):
        # The valid origin pixel, of area one, is kept apart from a filtered box, which exports as exact zeros.
        xyxy = torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 4.0, 4.0]], device=device, dtype=dtype)
        boxes = Boxes.from_tensor(xyxy)
        filtered = boxes.filter_boxes_by_area(max_area=1.0)
        self.assert_close(filtered.to_tensor("xyxy"), xyxy.new_tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))
        assert filtered.to_mask(5, 5)[0, 0, 0] == 1
        assert filtered.to_mask(5, 5)[1].count_nonzero() == 0
        for mode in ("xyxy", "xywh", "vertices", "xyxy_plus", "vertices_plus"):
            self.assert_close(
                boxes.filter_boxes_by_area(min_area=0.0).to_tensor(mode), boxes.to_tensor(mode), atol=0.0, rtol=0.0
            )
            assert boxes.filter_boxes_by_area(min_area=99.0).to_tensor(mode).count_nonzero() == 0
            self.assert_close(
                filtered.filter_boxes_by_area().to_tensor(mode), filtered.to_tensor(mode), atol=0.0, rtol=0.0
            )
        assert boxes.filter_boxes_by_area(min_area=99.0).to_mask(5, 5).count_nonzero() == 0
        empty = Boxes.from_tensor(xyxy[:0]).filter_boxes_by_area(2.0)
        assert empty.to_tensor("xyxy").shape == (0, 4)

    def test_filter_copy_index_and_transforms_4714(self, device, dtype):
        xyxy = torch.tensor([[[1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 2.0, 2.0]]], device=device, dtype=dtype)
        boxes = Boxes.from_tensor(xyxy.repeat(2, 1, 1)).filter_boxes_by_area(2.0)
        expected = boxes.to_tensor("xyxy")
        for key in (slice(None), 0, torch.tensor([1, 0], device=device), torch.tensor([True, False], device=device)):
            self.assert_close(boxes[key].to_tensor("xyxy"), expected[key], atol=0.0, rtol=0.0)
        cloned = boxes.clone()
        cloned.filter_boxes_by_area(99.0, inplace=True)
        self.assert_close(boxes.to_tensor("xyxy"), expected, atol=0.0, rtol=0.0)
        assert cloned.to_tensor("xyxy").count_nonzero() == 0
        offset = xyxy.new_tensor([[2.0, 3.0]])
        moved = boxes.translate(offset.expand(2, -1))
        for mode in ("xyxy", "xywh", "vertices", "xyxy_plus", "vertices_plus"):
            assert moved.to_tensor(mode)[:, 1].count_nonzero() == 0
        padding = xyxy.new_tensor([[2.0, 0.0, 3.0, 0.0]])
        for result in (boxes.clone().pad(padding), moved.clamp(xyxy.new_zeros(1, 2), xyxy.new_full((1, 2), 9.0))):
            assert result.to_mask(10, 10)[:, 1].count_nonzero() == 0
        self.assert_close(boxes.clone().pad(padding).unpad(padding).to_tensor("xyxy"), expected)
        converted = boxes.clone().to(device=torch.device("cpu"), dtype=torch.float32).type(dtype).to(device=device)
        self.assert_close(converted.to_tensor("xyxy"), expected)
        assert converted._valid.dtype == torch.bool
        assert converted._valid.device == converted.device
        # Basic slices share both coordinates and filtering state.
        original = Boxes.from_tensor(xyxy)
        original[:].filter_boxes_by_area(2.0, inplace=True)
        assert original.to_tensor("xyxy")[:, 1].count_nonzero() == 0

    @pytest.mark.parametrize("inplace", [False, True])
    def test_filter_assignment_4714(self, inplace, device, dtype):
        xyxy = torch.tensor([[[1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 2.0, 2.0]]], device=device, dtype=dtype)
        boxes = Boxes.from_tensor(xyxy.repeat(2, 1, 1))
        filtered = boxes[:1].filter_boxes_by_area(2.0)
        index = torch.tensor([1], device=device)
        updated = boxes.index_put((index,), filtered, inplace=inplace)
        assert updated.to_tensor("xyxy")[1, 1].count_nonzero() == 0
        self.assert_close(updated.to_tensor("xyxy")[0], xyxy[0])
        updated[index] = Boxes.from_tensor(xyxy)
        self.assert_close(updated.to_tensor("xyxy")[1], xyxy[0])
        updated[index] = filtered
        assert updated.to_mask(5, 5)[1, 1].count_nonzero() == 0
        if not inplace:
            self.assert_close(boxes.to_tensor("xyxy"), xyxy.repeat(2, 1, 1))

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_filter_merge_and_padding_4714(self, inplace, reverse, device, dtype):
        xyxy = torch.tensor(
            [[1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 2.0, 2.0], [2.0, 2.0, 5.0, 5.0]], device=device, dtype=dtype
        )
        first = Boxes.from_tensor([xyxy, xyxy[:1]]).filter_boxes_by_area(2.0)
        second = Boxes.from_tensor(xyxy[:1].expand(2, 1, 4))
        if reverse:
            first, second = second, first
        first_out = first.to_tensor("xyxy")
        second_out = second.to_tensor("xyxy")
        expected = [torch.cat([a, b]) for a, b in zip(first_out, second_out)]
        merged = first.merge(second, inplace=inplace)
        assert merged._N == [0, 2]
        assert merged.to_tensor("xyxy")[0][2 if reverse else 1].count_nonzero() == 0
        for actual, wanted in zip(merged.to_tensor("xyxy"), expected):
            self.assert_close(actual, wanted, atol=0.0, rtol=0.0)
        assert merged.to_mask(6, 6)[1, 2:].count_nonzero() == 0
        dense = Boxes.from_tensor(xyxy).filter_boxes_by_area(2.0)
        dense_merged = dense.merge(Boxes.from_tensor(xyxy[:1]))
        self.assert_close(dense_merged.to_tensor("xyxy"), torch.cat([dense.to_tensor("xyxy"), xyxy[:1]]))

    def test_unpickle_without_filter_validity_4714(self, device, dtype):
        # A Boxes pickled by an earlier kornia has no ``_valid``: it loads with every box valid and can be filtered.
        xyxy = torch.tensor([[[1.0, 1.0, 4.0, 4.0], [0.0, 0.0, 1.0, 1.0]]], device=device, dtype=dtype)
        boxes = Boxes.from_tensor(xyxy)
        del boxes._valid
        restored = pickle.loads(pickle.dumps(boxes))  # noqa: S301
        self.assert_close(restored.to_tensor("xyxy"), xyxy, atol=0.0, rtol=0.0)
        filtered = restored.filter_boxes_by_area(min_area=2.0).to_tensor("xyxy")
        self.assert_close(filtered, torch.cat([xyxy[:, :1], torch.zeros_like(xyxy[:, 1:])], 1), atol=0.0, rtol=0.0)

    def test_filter_gradcheck_4714(self, device):
        xyxy = torch.tensor(
            [[1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 2.0, 2.0]], device=device, dtype=torch.float64, requires_grad=True
        )
        self.gradcheck(lambda x: Boxes.from_tensor(x).filter_boxes_by_area(2.0).to_tensor("xyxy"), (xyxy,))

    def test_convention_filter_boxes_by_area_maximum_zeroes_in_place(self, device, dtype):
        # The shoelace areas are 2 and 8. Equal lower/upper bounds retain the
        # first box, pinning both inclusive endpoints; the larger box is zeroed.
        # In-place filtering returns the original wrapper and keeps its shape.
        boxes = Boxes(
            torch.tensor(
                [
                    [
                        [[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]],
                        [[1.0, 1.0], [5.0, 1.0], [5.0, 3.0], [1.0, 3.0]],
                    ]
                ],
                device=device,
                dtype=dtype,
            )
        )
        first = boxes.data[:, :1].clone()
        assert boxes.filter_boxes_by_area(min_area=2.0, max_area=2.0, inplace=True) is boxes
        self.assert_close(boxes.data[:, :1], first, atol=0.0, rtol=0.0)
        self.assert_close(boxes.data[:, 1:], torch.zeros_like(boxes.data[:, 1:]), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize("bound", ["topleft", "botright"])
    @pytest.mark.parametrize("position", [0, 1])
    def test_convention_clamp_leaves_coordinates_alone_for_a_non_finite_bound_4244(
        self, non_finite, bound, position, device, dtype
    ):
        # clamp applies the lower bound, then the upper bound, by comparison: a NaN bound leaves the coordinate
        # alone (where torch.maximum/minimum would propagate the NaN), and an infinite bound clamps on one side.
        data = torch.tensor([[[[1.0, 2.0], [5.0, 2.0], [5.0, 4.0], [1.0, 4.0]]]], device=device, dtype=dtype)
        topleft = torch.tensor([[0.0, 0.0]], device=device, dtype=dtype)
        botright = torch.tensor([[10.0, 10.0]], device=device, dtype=dtype)
        if bound == "topleft":
            topleft[0, position] = non_finite
        else:
            botright[0, position] = non_finite

        out = Boxes(data.clone()).clamp(topleft, botright, inplace=False).data

        # topleft=+inf raises every coordinate, and the botright pass lowers it to 10; botright=-inf lowers it to
        # -inf; every other case leaves the coordinate alone.
        expected = data.clone()
        if bound == "topleft" and non_finite == float("inf"):
            expected[..., position] = botright[0, position]
        elif bound == "botright" and non_finite == float("-inf"):
            expected[..., position] = float("-inf")
        self.assert_close(out, expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("operation, inplace", [("pad", None), ("unpad", None), ("clamp", False), ("clamp", True)])
    @pytest.mark.parametrize("num_boxes", [1, 2])
    def test_convention_unbatched_geometry_operations_match_singleton_batch_4244(
        self, operation, inplace, num_boxes, device, dtype
    ):
        data = _unbatched_geometry_data(device, dtype)[:num_boxes]
        batched = Boxes(data[None].clone())
        unbatched = Boxes(data.clone())
        if operation == "clamp":
            limits = (
                torch.tensor([[2.0, 3.0]], device=device, dtype=dtype),
                torch.tensor([[6.0, 7.0]], device=device, dtype=dtype),
            )
            try:
                expected = batched.clamp(*limits, inplace=inplace)
            except (RuntimeError, IndexError) as error:
                raise AssertionError("The supported singleton-batch reference must succeed") from error
            assert (expected is batched) is inplace
            actual = unbatched.clamp(*limits, inplace=inplace)
            assert (actual is unbatched) is inplace
            if not inplace:
                self.assert_close(unbatched.data, data, atol=0.0, rtol=0.0)
        else:
            padding = torch.tensor([[10.0, 99.0, 20.0, 88.0]], device=device, dtype=dtype)
            try:
                expected = getattr(batched, operation)(padding)
            except (RuntimeError, IndexError) as error:
                raise AssertionError("The supported singleton-batch reference must succeed") from error
            assert expected is batched
            actual = getattr(unbatched, operation)(padding)
            assert actual is unbatched
        self.assert_close(actual.data, expected.data.squeeze(0), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("operation, inplace", [("pad", None), ("unpad", None), ("clamp", False), ("clamp", True)])
    def test_single_row_broadcasts_across_batch(self, operation, inplace, device, dtype):
        data = _unbatched_geometry_data(device, dtype)[:2]
        batched = Boxes(torch.stack([data, data]))
        if operation == "clamp":
            limits_single = (
                torch.tensor([[2.0, 3.0]], device=device, dtype=dtype),
                torch.tensor([[6.0, 7.0]], device=device, dtype=dtype),
            )
            limits_full = (
                torch.tensor([[2.0, 3.0], [2.0, 3.0]], device=device, dtype=dtype),
                torch.tensor([[6.0, 7.0], [6.0, 7.0]], device=device, dtype=dtype),
            )
            expected = Boxes(batched.data.clone()).clamp(*limits_full, inplace=inplace)
            actual = batched.clamp(*limits_single, inplace=inplace)
        else:
            padding_single = torch.tensor([[10.0, 99.0, 20.0, 88.0]], device=device, dtype=dtype)
            padding_full = torch.tensor(
                [[10.0, 99.0, 20.0, 88.0], [10.0, 99.0, 20.0, 88.0]], device=device, dtype=dtype
            )
            expected = getattr(Boxes(batched.data.clone()), operation)(padding_full)
            actual = getattr(batched, operation)(padding_single)
        self.assert_close(actual.data, expected.data, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_convention_transform_boxes_empty_container_keeps_its_tensor(self, batched, inplace, device, dtype):
        # Transforming an empty container keeps its tensor: the non-inplace wrapper is new but aliases the input
        # data, and the in-place wrapper remains self.
        data = torch.empty((1, 0, 4, 2) if batched else (0, 4, 2), device=device, dtype=dtype)
        boxes = Boxes(data)
        original = boxes.data
        matrix = torch.eye(3, device=device, dtype=dtype)
        transformed = boxes.transform_boxes_(matrix) if inplace else boxes.transform_boxes(matrix)
        assert (transformed is boxes) is inplace
        assert transformed.data is original
        assert transformed.data.shape == original.shape

    def test_wart_to_mask_and_bbox_to_mask_take_opposite_size_orders_4014(self, device, dtype):
        # Wart pin for kornia#4014: Boxes.to_mask(height, width) and bbox_to_mask(boxes, size=(height, width))
        # are the same call, and both return (N, height, width) in the box dtype. The deprecated pair stays
        # wrapped at the bottom, because the opposite order it implied is the wart that was reported.
        # bbox_to_mask reads inclusive corners, so it takes the 'vertices_plus' export of the exclusive storage.
        vertices = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)
        inclusive = Boxes(vertices).to_tensor("vertices_plus")
        method = Boxes(vertices).to_mask(3, 5)
        assert method.shape == (1, 3, 5)
        assert method.dtype == dtype
        assert method.sum().item() == 2.0
        self.assert_close(method, bbox_to_mask(inclusive, size=(3, 5)), atol=0.0, rtol=0.0)
        assert Boxes(vertices).to_mask(5, 3).shape == (1, 5, 3)
        assert Boxes(vertices[None]).to_mask(3, 5).shape == (1, 1, 3, 5)
        with pytest.warns(DeprecationWarning, match=r"size=\(height, width\)"):
            self.assert_close(method, bbox_to_mask(inclusive, 5, 3), atol=0.0, rtol=0.0)

    def test_wart_to_mask_rounds_the_exclusive_export_half_open_4015(self, device, dtype):
        # Wart pin for kornia#4015: the fractional box [1.4, 3.6) x [1.4, 2.6) exports as xyxy
        # [1.4, 1.4, 3.6, 2.6], rounds to [1, 1, 4, 3], and fills the half-open ranges: six pixels,
        # where bbox_to_mask, reading the same corners as inclusive, fills two (test_bbox.py). A box entirely
        # outside the image is clamped onto the border and fills nothing, and a box that requires grad is rejected.
        boxes = torch.tensor([[[1.4, 1.4], [3.6, 1.4], [3.6, 2.6], [1.4, 2.6]]], device=device, dtype=dtype)
        expected = torch.zeros(1, 5, 6, device=device, dtype=dtype)
        expected[0, 1:3, 1:4] = 1.0
        self.assert_close(Boxes(boxes).to_mask(5, 6), expected, atol=0.0, rtol=0.0)
        assert bbox_to_mask(boxes, size=(5, 6)).sum().item() == 2.0

        outside = torch.tensor([[[6.0, 6.0], [9.0, 6.0], [9.0, 9.0], [6.0, 9.0]]], device=device, dtype=dtype)
        assert Boxes(outside).to_mask(5, 5).sum().item() == 0.0
        with pytest.raises(RuntimeError, match="differentiable"):
            Boxes(boxes.clone().requires_grad_()).to_mask(5, 6)

    @pytest.mark.parametrize("export_path", [False, True])
    @pytest.mark.parametrize("offset", [0, 2])
    def test_convention_to_mask_leaves_list_padding_empty_4252(self, export_path, offset, device, dtype, monkeypatch):
        # Padding must stay empty even after transforms, while a real one-pixel box at the origin still covers it.
        point = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)
        box = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        boxes = Boxes([point[:0], point, torch.cat([point, box])])
        if offset:
            transform = torch.eye(3, device=device, dtype=dtype)
            transform[:2, 2] = offset
            boxes = boxes.transform_boxes(transform.expand(3, -1, -1))
        original_data = boxes.data.clone()
        if export_path:
            monkeypatch.setattr(boxes_module, "is_compiling", lambda: True)
        mask = boxes.to_mask(6, 6)
        expected = torch.zeros(3, 2, 6, 6, device=device, dtype=dtype)
        expected[1:, 0, offset, offset] = 1.0
        expected[2, 1, offset + 1 : offset + 3, offset + 1 : offset + 3] = 1.0
        self.assert_close(mask, expected, atol=0.0, rtol=0.0)
        self.assert_close(boxes.data, original_data, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("case", ["fractional", "outside", "negative", "rotated", "batched"])
    def test_convention_to_mask_export_path_matches_loop_path(self, case, device, dtype, monkeypatch):
        # Convention pin: the CPU/MPS loop path and the vectorized path taken on CUDA and under
        # graph capture produce the same mask. The vectorized branch is selected by patching the module's
        # is_compiling predicate; on CUDA both calls already take it.
        fractional = torch.tensor([[[1.4, 1.4], [3.6, 1.4], [3.6, 2.6], [1.4, 2.6]]], device=device, dtype=dtype)
        data = {
            "fractional": fractional,
            "outside": torch.tensor([[[3.0, 3.0], [9.0, 3.0], [9.0, 9.0], [3.0, 9.0]]], device=device, dtype=dtype),
            "negative": fractional - 3.0,
            "rotated": torch.tensor([[[2.0, 0.0], [4.0, 2.0], [2.0, 4.0], [0.0, 2.0]]], device=device, dtype=dtype),
            "batched": fractional.expand(2, 3, 4, 2).contiguous(),
        }[case]
        loop = Boxes(data).to_mask(5, 6)
        monkeypatch.setattr(boxes_module, "is_compiling", lambda: True)
        vectorized = Boxes(data).to_mask(5, 6)
        assert loop.shape == vectorized.shape
        self.assert_close(loop, vectorized, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("size", [(0, 6), (5, 0), (0, 0)])
    @pytest.mark.parametrize("batched", [False, True])
    def test_convention_to_mask_zero_size_image_matches_export_path(self, size, batched, device, dtype, monkeypatch):
        # Convention pin: an image with a side of 0 gives an empty (N, H, W) or (B, N, H, W) mask on the CPU loop path
        # as on the vectorized one. The loop used to raise in view(-1, height, width), which cannot infer B * N there.
        data = torch.tensor([[[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)
        if batched:
            data = data.expand(2, 3, 4, 2).contiguous()
        loop = Boxes(data).to_mask(*size)
        monkeypatch.setattr(boxes_module, "is_compiling", lambda: True)
        vectorized = Boxes(data).to_mask(*size)
        assert loop.shape == vectorized.shape == (*data.shape[:-2], *size)
        assert loop.dtype == vectorized.dtype == dtype

    @pytest.mark.device_agnostic
    def test_to_mask_legacy_onnx_export_reads_its_input_6164(self):
        # The legacy exporter traces outside is_compiling(). It used to trace the CPU loop and lose its in-place
        # writes: a graph with no input that returned zeros for every box (#6164). The graph must read the boxes, so
        # boxes other than the traced ones (overlapping, fractional, partly or wholly outside the image) give their
        # own masks.
        class ToMask(torch.nn.Module):
            def forward(self, vertices: torch.Tensor) -> torch.Tensor:
                return Boxes(vertices).to_mask(9, 11)

        xyxy = [
            [[[1.0, 2.0, 6.0, 7.0], [0.0, 0.0, 2.0, 1.0]]],
            [[[-2.0, -1.0, 4.0, 3.0], [3.0, 3.0, 14.0, 12.0]]],
            [[[1.4, 1.6, 5.5, 4.4], [20.0, 20.0, 25.0, 25.0]]],
        ]
        vertices = [Boxes.from_tensor(torch.tensor(boxes), mode="xyxy_plus").data for boxes in xyxy]
        for actual, expected in _legacy_onnx_to_mask_pairs(ToMask(), vertices):
            assert expected.sum() > 0
            self.assert_close(actual, expected, atol=0.0, rtol=0.0)


class TestExclusiveStorage6710(BaseTester):
    """Exclusive box storage and the pixel-centre reading of image matrices (kornia#6710)."""

    # The box [2, 3, 10, 13) of a 20 x 20 image through matrices on pixel centres. Flips, quarter turns and integer
    # translations give the numbers of the inclusive storage; scaling and shear are read in the edge frame,
    # e' = M (e - 1/2) + 1/2, where the inclusive storage gave [4.5, 6.5, 19.5, 25.5] and [3.5, 3, 16, 13].
    @pytest.mark.parametrize(
        ("matrix", "expected"),
        [
            ([[-1.0, 0.0, 19.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [10.0, 3.0, 18.0, 13.0]),  # horizontal flip
            ([[0.0, 1.0, 0.0], [-1.0, 0.0, 19.0], [0.0, 0.0, 1.0]], [3.0, 10.0, 13.0, 18.0]),  # quarter turn
            ([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [5.0, 3.0, 13.0, 13.0]),  # translation
            ([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]], [4.0, 6.0, 20.0, 26.0]),  # 2x, align_corners=False
            ([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [3.25, 3.0, 16.25, 13.0]),  # shear
        ],
    )
    def test_convention_transform_boxes_reads_pixel_centre_matrices(self, matrix, expected, device, dtype):
        boxes = Boxes.from_tensor(torch.tensor([[2.0, 3.0, 10.0, 13.0]], device=device, dtype=dtype))
        matrix = torch.tensor(matrix, device=device, dtype=dtype)
        expected = torch.tensor([expected], device=device, dtype=dtype)
        self.assert_close(boxes.transform_boxes(matrix).to_tensor("xyxy"), expected, atol=0.0, rtol=0.0)

    def test_convention_frame_conversion_is_the_half_pixel_conjugate(self, device, dtype):
        # The closed form equals T(+1/2) @ M @ T(-1/2) for projective 2D and 3D matrices, batched or not, in float32
        # or wider: the half-pixel terms of a half-precision matrix would round.
        working = torch.promote_types(dtype, torch.float32)
        for size in (3, 4):
            matrix = torch.randn(5, size, size, device=device, dtype=dtype)
            to_edges = torch.eye(size, device=device, dtype=working)
            to_centres = torch.eye(size, device=device, dtype=working)
            to_edges[:-1, -1] = 0.5
            to_centres[:-1, -1] = -0.5
            converted = boxes_module._pixel_centre_matrix_to_edge_frame(matrix, dtype)
            assert converted.dtype == working
            self.assert_close(converted, to_edges @ matrix.to(working) @ to_centres)
            self.assert_close(boxes_module._pixel_centre_matrix_to_edge_frame(matrix[0], dtype), converted[0])

    def test_frame_conversion_keeps_a_translation_far_below_one_half(self, device):
        # The frame correction of an identity is zero, and it is formed before it meets the translation: subtracting
        # one half from 2**-27 first, then adding it back, rounded the translation away in float32.
        matrix = torch.eye(3, device=device)
        matrix[0, 2] = 2.0**-27
        converted = boxes_module._pixel_centre_matrix_to_edge_frame(matrix, torch.float32)
        self.assert_close(converted, matrix, atol=0.0, rtol=0.0)

    def test_convention_perspective_moves_the_vertices_as_their_centre_frame_points(self, device, dtype):
        # A vertex e is the point e - 1/2 of the pixel-centre frame: transforming that point and shifting it back
        # gives the transformed vertex, under perspective too.
        homography = torch.tensor(
            [[[0.9, -0.2, 3.0], [0.1, 1.1, -2.0], [1e-3, -2e-3, 1.0]]], device=device, dtype=dtype
        )
        boxes = Boxes.from_tensor(torch.tensor([[[2.0, 3.0, 10.0, 13.0]]], device=device, dtype=dtype))
        expected = transform_points(homography, boxes.data.reshape(1, 4, 2) - 0.5) + 0.5
        actual = boxes.transform_boxes(homography).data.reshape(1, 4, 2)
        self.assert_close(actual, expected, **_coordinate_tolerances(dtype, 16))

    def test_convention_constructor_and_data_round_trip(self, device, dtype):
        # The constructor wraps the stored exclusive vertices and data returns them, so wrapping data again gives
        # the same boxes; the constructor's default label exports the vertices it was given.
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype))
        rewrapped = Boxes(boxes.data)
        assert rewrapped.mode == "vertices"
        self.assert_close(rewrapped.to_tensor(), boxes.data, atol=0.0, rtol=0.0)
        self.assert_close(rewrapped.to_tensor("xyxy"), boxes.to_tensor("xyxy"), atol=0.0, rtol=0.0)
        self.assert_close(rewrapped.compute_area(), torch.tensor([[8.0]], device=device, dtype=dtype))

    @pytest.mark.parametrize("container", ["Boxes", "Boxes3D"])
    def test_convention_objects_pickled_before_6710_keep_their_inclusive_storage(self, container, device, dtype):
        # An object pickled before the change holds inclusive corners and no storage tag. It is read back as
        # inclusive: its exports and its transforms give the numbers they gave when it was pickled.
        if container == "Boxes":
            corners = torch.tensor([[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
            current = Boxes(corners, mode="vertices_plus")
            matrix = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
            mode, expected_export, expected_moved = "xyxy", [[1.0, 2.0, 5.0, 4.0]], [[2.0, 4.0, 9.0, 7.0]]
        else:
            corners = Boxes3D.from_tensor(
                torch.tensor([[1.0, 2.0, 3.0, 4.0, 4.0, 7.0]], device=device, dtype=dtype), mode="xyzxyz_plus"
            ).to_tensor("vertices_plus")
            current = Boxes3D(corners)
            matrix = torch.diag(torch.tensor([2.0, 2.0, 2.0, 1.0], device=device, dtype=dtype))
            mode, expected_export = "xyzxyz", [[1.0, 2.0, 3.0, 5.0, 5.0, 8.0]]
            expected_moved = [[2.0, 4.0, 6.0, 9.0, 9.0, 15.0]]
        state = dict(current.__dict__)
        del state["_inclusive"]
        legacy = type(current).__new__(type(current))
        legacy.__setstate__(state)
        assert legacy._inclusive
        self.assert_close(legacy.data, corners, atol=0.0, rtol=0.0)
        expected = torch.tensor(expected_export, device=device, dtype=dtype)
        self.assert_close(legacy.to_tensor(mode), expected, atol=0.0, rtol=0.0)
        moved = torch.tensor(expected_moved, device=device, dtype=dtype)
        self.assert_close(legacy.transform_boxes(matrix).to_tensor(mode), moved, atol=0.0, rtol=0.0)
        restored = pickle.loads(pickle.dumps(legacy))  # noqa: S301
        assert restored._inclusive
        self.assert_close(restored.to_tensor(mode), expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("operation", ["merge", "setitem", "index_put"])
    def test_convention_combining_inclusive_and_exclusive_storage_raises(self, operation, device, dtype):
        boxes = Boxes.from_tensor(torch.tensor([[[1.0, 2.0, 5.0, 4.0]]], device=device, dtype=dtype))
        legacy = Boxes._from_tensor(boxes.to_tensor("xyxy"), mode="xyxy", inclusive=True)
        combine = {
            "merge": lambda: boxes.merge(legacy),
            "setitem": lambda: boxes.__setitem__(0, legacy),
            "index_put": lambda: boxes.index_put((torch.tensor([0], device=device),), legacy),
        }[operation]
        with pytest.raises(ValueError, match="inclusive corners"):
            combine()

    @pytest.mark.parametrize(
        ("mode", "values"),
        [
            ("cxcywh", [3.0, 3.0, 4.0, 2.0]),
            ("cxcywh_plus", [2.5, 2.5, 4.0, 2.0]),
        ],
    )
    def test_convention_legacy_inclusive_storage_round_trips_cxcywh(self, mode, values, device, dtype):
        # Legacy inclusive Boxes containers support importing and exporting both exclusive "cxcywh" and
        # inclusive "cxcywh_plus" representations while storing inclusive vertices.
        expected_corners = torch.tensor([[[1.0, 2.0], [4.0, 2.0], [4.0, 3.0], [1.0, 3.0]]], device=device, dtype=dtype)
        legacy = Boxes._from_tensor(torch.tensor([values], device=device, dtype=dtype), mode=mode, inclusive=True)
        assert legacy._inclusive
        self.assert_close(legacy.data, expected_corners, atol=0.0, rtol=0.0)
        self.assert_close(legacy.to_tensor("cxcywh"), torch.tensor([[3.0, 3.0, 4.0, 2.0]], device=device, dtype=dtype))
        self.assert_close(
            legacy.to_tensor("cxcywh_plus"), torch.tensor([[2.5, 2.5, 4.0, 2.0]], device=device, dtype=dtype)
        )
        self.assert_close(legacy.to_tensor("xyxy"), torch.tensor([[1.0, 2.0, 5.0, 4.0]], device=device, dtype=dtype))

    def test_convention_boxes3d_applies_matrices_to_the_stored_vertices(self, device, dtype):
        # 3D takes the exclusive storage only (kornia#6710 revision 4): the matrix moves the stored vertices as
        # given, so a 2x scale of the cube [0, 2) gives [0, 4), where reading it on pixel centres gave [-0.5, 3.5).
        boxes = Boxes3D.from_tensor(torch.tensor([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]], device=device, dtype=dtype))
        scale = torch.diag(torch.tensor([2.0, 2.0, 2.0, 1.0], device=device, dtype=dtype))
        expected = torch.tensor([[0.0, 0.0, 0.0, 4.0, 4.0, 4.0]], device=device, dtype=dtype)
        self.assert_close(boxes.transform_boxes(scale).to_tensor("xyzxyz"), expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("mode", "source", "representable"),
        [
            ("xyxy_plus", [256.0, 0.0, 256.0, 0.0], [254.0, 0.0, 255.0, 0.0]),
            ("xywh", [256.0, 0.0, 1.0, 1.0], [256.0, 0.0, 2.0, 1.0]),
            ("cxcywh", [256.0, 0.5, 1.0, 1.0], [258.0, 0.5, 4.0, 1.0]),
            ("cxcywh_plus", [256.0, 0.0, 1.0, 1.0], [258.0, 0.0, 4.0, 1.0]),
        ],
    )
    def test_convention_low_precision_extent_that_rounds_to_zero_raises(self, mode, source, representable, device):
        # bfloat16 has no 257, so the far edge of one pixel at x = 256 rounds onto the near edge. Validation raises
        # instead of storing an empty box; without it the rounded corner is stored, as torch rounds 256 + 1. A width
        # that survives the rounding imports as before.
        def boxes(values):
            return torch.tensor([values], device=device, dtype=torch.bfloat16)

        with pytest.raises(ValueError, match=r"rounds to 0 in torch\.bfloat16"):
            Boxes.from_tensor(boxes(source), mode=mode)
        stored = Boxes.from_tensor(boxes(source), mode=mode, validate_boxes=False)
        self.assert_close(stored.to_tensor("xyxy"), boxes([256.0, 0.0, 256.0, 1.0]), atol=0.0, rtol=0.0)
        kept = Boxes.from_tensor(boxes(representable), mode=mode)
        self.assert_close(kept.to_tensor(mode), boxes(representable), atol=0.0, rtol=0.0)

    def test_convention_low_precision_far_edge_rounds_as_torch_rounds_it(self, device):
        # A nonzero extent keeps the rounding of the box dtype: bfloat16 rounds 258 + 1 to 260, as torch does.
        source = torch.tensor([[256.0, 0.0, 258.0, 2.0]], device=device, dtype=torch.bfloat16)
        assert (source[0, 2] + 1).item() == 260.0
        stored = Boxes.from_tensor(source, mode="xyxy_plus")
        expected = source.new_tensor([[256.0, 0.0, 260.0, 3.0]])
        self.assert_close(stored.to_tensor("xyxy"), expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("mode", "source"),
        [("xyzxyz_plus", [256.0, 0.0, 0.0, 256.0, 0.0, 0.0]), ("xyzwhd", [256.0, 0.0, 0.0, 1.0, 1.0, 1.0])],
    )
    def test_convention_low_precision_extent_that_rounds_to_zero_raises_3d(self, mode, source, device):
        source = torch.tensor([source], device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=r"rounds to 0 in torch\.bfloat16"):
            Boxes3D.from_tensor(source, mode=mode)
        stored = Boxes3D.from_tensor(source, mode=mode, validate_boxes=False)
        expected = source.new_tensor([[256.0, 0.0, 0.0, 256.0, 1.0, 1.0]])
        self.assert_close(stored.to_tensor("xyzxyz"), expected, atol=0.0, rtol=0.0)

    def test_list_of_mixed_dtypes_is_built_in_the_promoted_dtype(self, device):
        # The padded batch takes the promoted dtype, as torch.cat would, and each sample is built in it. Built in
        # float32 and padded into the first sample's float16, the far edge 2048 + 1 of the second box rounded onto
        # 2048 after the extent check, and the box exported with width 0.
        first = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device, dtype=torch.float16)
        second = torch.tensor([[2048.0, 0.0, 1.0, 2.0]], device=device)
        boxes = Boxes.from_tensor([first, second], mode="xywh")
        assert boxes.dtype == torch.float32
        exported = boxes.to_tensor("xywh")
        self.assert_close(exported[0], first.float(), atol=0.0, rtol=0.0)
        self.assert_close(exported[1], second, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("box_dtype", [torch.float16, torch.bfloat16])
    def test_convention_half_precision_area_thresholds_read_the_float32_area(self, box_dtype, device):
        # The exclusive 6 x 6 box at 250 has the area 36 in both half dtypes (#6853), so min_area=40 removes it. The
        # thresholds meet the float32 area: float16 rounds the area 65536 of a 256 x 256 box to inf, and both dtypes
        # round 49 * 49 = 2401 to 2400, so min_area=70000 and max_area=2400 kept those boxes. compute_area keeps
        # the box dtype.
        def boxes(xyxy):
            return Boxes.from_tensor(torch.tensor([xyxy], device=device, dtype=box_dtype))

        def kept(box, **thresholds):
            return bool(box.filter_boxes_by_area(**thresholds).to_tensor("xyxy").any())

        small = boxes([250.0, 250.0, 256.0, 256.0])
        expected = torch.tensor([36.0], device=device, dtype=box_dtype)
        self.assert_close(small.compute_area(), expected, atol=0.0, rtol=0.0)
        assert not kept(small, min_area=40.0)
        assert kept(small, min_area=36.0)
        large = boxes([0.0, 0.0, 256.0, 256.0])
        assert large.compute_area().dtype == box_dtype
        assert not kept(large, min_area=70000.0)
        assert kept(large, max_area=70000.0)
        square = boxes([0.0, 0.0, 49.0, 49.0])
        assert not kept(square, max_area=2400.0)
        assert kept(square, max_area=2401.0)

    @pytest.mark.parametrize(
        "mode", ["xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "xyzxyz", "xyzxyz_plus", "xyzwhd"]
    )
    def test_import_keeps_float16_boxes_in_a_bfloat16_autocast_region(self, mode, device):
        # The corners are written into one float16 allocation: torch.stack is on autocast's promote list, which
        # raises for float16 input in a bfloat16 region (``Unexpected floating ScalarType``).
        skip_unsupported_autocast(device, "bfloat16")
        source_by_mode = {
            "xyxy": [0.0, 0.0, 1.0, 1.0],
            "xyxy_plus": [0.0, 0.0, 0.0, 0.0],
            "xywh": [0.0, 0.0, 1.0, 1.0],
            "cxcywh": [0.5, 0.5, 1.0, 1.0],
            "cxcywh_plus": [0.0, 0.0, 1.0, 1.0],
            "xyzxyz": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            "xyzxyz_plus": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "xyzwhd": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        }
        source = torch.tensor([source_by_mode[mode]], device=device, dtype=torch.float16)
        is_3d = mode.startswith("xyz")
        with torch.autocast(device.type, dtype=torch.bfloat16):
            boxes = (Boxes3D if is_3d else Boxes).from_tensor(source, mode=mode)
        assert boxes.data.dtype == torch.float16
        expected = source.new_tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0] if is_3d else [0.0, 0.0, 1.0, 1.0]])
        self.assert_close(boxes.to_tensor("xyzxyz" if is_3d else "xyxy"), expected, atol=0.0, rtol=0.0)

    def test_half_precision_matrix_is_converted_in_float32(self, device):
        # A bfloat16 flip of a 257-pixel image has the pixel-centre translation 256 and the edge-frame translation
        # 257, which bfloat16 rounds to 256. The conversion runs in float32, so the edges [254, 256) map to [1, 3).
        boxes = Boxes.from_tensor(torch.tensor([[254.0, 0.0, 256.0, 2.0]], device=device))
        flip = torch.tensor([[-1.0, 0.0, 256.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.bfloat16)
        expected = torch.tensor([[1.0, 0.0, 3.0, 2.0]], device=device)
        self.assert_close(boxes.transform_boxes(flip).to_tensor("xyxy"), expected, atol=0.0, rtol=0.0)

    def test_float16_matrix_in_a_bfloat16_autocast_region(self, device):
        # The converted matrix is float32 before its torch.cat, which a bfloat16 region accepts; a float16 one raised.
        skip_unsupported_autocast(device, "bfloat16")
        boxes = Boxes.from_tensor(torch.tensor([[2.0, 3.0, 10.0, 13.0]], device=device))
        flip = torch.tensor([[-1.0, 0.0, 19.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float16)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            moved = boxes.transform_boxes(flip)
        assert moved.data.dtype == torch.float32
        expected = torch.tensor([[10.0, 3.0, 18.0, 13.0]], device=device)
        self.assert_close(moved.to_tensor("xyxy"), expected, atol=0.0, rtol=0.0)


class TestTransformBoxes2D(BaseTester):
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_transform_6601(self, autocast_dtype, device):
        # They inherit transform_points' half-precision product: up to 0.89 px off in bfloat16 at 256 px.
        skip_unsupported_autocast(device, autocast_dtype)
        boxes = torch.tensor([[[10.3, 20.7, 200.1, 180.9]]], device=device)
        homography = torch.tensor([[[0.9, -0.4, 50.0], [0.4, 0.9, 20.0], [1e-3, 2e-3, 1.0]]], device=device)
        expected = Boxes.from_tensor(boxes, mode="xyxy").transform_boxes(homography).data
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = Boxes.from_tensor(boxes, mode="xyxy").transform_boxes(homography).data
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=0, atol=0)

    def test_transform_boxes(self, device, dtype):
        # Define boxes in XYXY format for simplicity.
        # The matrix maps pixel centres x' = 512 - x, so exclusive vertices map as e' = 513 - e.
        boxes_xyxy = torch.tensor([[139.2640, 103.0150, 398.3120, 411.5225]], device=device, dtype=dtype)
        expected_boxes_xyxy = torch.tensor([[373.7360, 103.0150, 114.6880, 411.5225]], device=device, dtype=dtype)

        boxes = Boxes.from_tensor(boxes_xyxy)
        expected_boxes = Boxes.from_tensor(expected_boxes_xyxy, validate_boxes=False)

        trans_mat = torch.tensor([[[-1.0, 0.0, 512.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)

        transformed_boxes = boxes.transform_boxes(trans_mat)
        self.assert_close(transformed_boxes.data, expected_boxes.data, **_coordinate_tolerances(dtype, 512))
        # inplace check
        assert transformed_boxes is not boxes

    def test_transform_boxes_(self, device, dtype):
        # Define boxes in XYXY format for simplicity.
        # The matrix maps pixel centres x' = 512 - x, so exclusive vertices map as e' = 513 - e.
        boxes_xyxy = torch.tensor([[139.2640, 103.0150, 398.3120, 411.5225]], device=device, dtype=dtype)
        expected_boxes_xyxy = torch.tensor([[373.7360, 103.0150, 114.6880, 411.5225]], device=device, dtype=dtype)

        boxes = Boxes.from_tensor(boxes_xyxy)
        expected_boxes = Boxes.from_tensor(expected_boxes_xyxy, validate_boxes=False)

        trans_mat = torch.tensor([[[-1.0, 0.0, 512.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)

        transformed_boxes = boxes.transform_boxes_(trans_mat)
        self.assert_close(transformed_boxes.data, expected_boxes.data, **_coordinate_tolerances(dtype, 512))
        # inplace check
        assert transformed_boxes is boxes

    def test_transform_multiple_boxes(self, device, dtype):
        # Define boxes in XYXY format for simplicity.
        boxes_xyxy = torch.tensor(
            [
                [139.2640, 103.0150, 398.3120, 411.5225],
                [1.0240, 80.5547, 513.0000, 513.0000],
                [165.2053, 262.1440, 511.6347, 509.9280],
                [119.8080, 144.2067, 258.0240, 411.1292],
            ],
            device=device,
            dtype=dtype,
        ).repeat(2, 1, 1)  # 2 x 4 x 4 two images 4 boxes each

        # The first matrix maps pixel centres x' = 512 - x, so exclusive vertices map as e' = 513 - e.
        expected_boxes_xyxy = torch.tensor(
            [
                [
                    [373.7360, 103.0150, 114.6880, 411.5225],
                    [511.9760, 80.5547, 0.0000, 513.0000],
                    [347.7947, 262.1440, 1.3653, 509.9280],
                    [393.1920, 144.2067, 254.9760, 411.1292],
                ],
                [
                    [139.2640, 103.0150, 398.3120, 411.5225],
                    [1.0240, 80.5547, 513.0000, 513.0000],
                    [165.2053, 262.1440, 511.6347, 509.9280],
                    [119.8080, 144.2067, 258.0240, 411.1292],
                ],
            ],
            device=device,
            dtype=dtype,
        )

        trans_mat = torch.tensor(
            [
                [[-1.0, 0.0, 512.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ],
            device=device,
            dtype=dtype,
        )

        boxes = Boxes.from_tensor(boxes_xyxy)
        expected_boxes = Boxes.from_tensor(expected_boxes_xyxy, validate_boxes=False)

        out = boxes.transform_boxes(trans_mat)
        self.assert_close(out.data, expected_boxes.data, **_coordinate_tolerances(dtype, 513))

    def test_gradcheck(self, device):
        # Define boxes in XYXY format for simplicity.
        boxes_xyxy = torch.tensor(
            [
                [139.2640, 103.0150, 258.0480, 307.5075],
                [1.0240, 80.5547, 510.9760, 431.4453],
                [165.2053, 262.1440, 345.4293, 546.7840],
                [119.8080, 144.2067, 137.2160, 265.9225],
            ],
            device=device,
            dtype=torch.float64,
        )
        boxes = Boxes.from_tensor(boxes_xyxy)

        trans_mat = torch.tensor(
            [[[-1.0, 0.0, 512.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=torch.float64
        )

        def _wrapper_transform_boxes(quadrilaterals, M):
            boxes = Boxes(quadrilaterals)
            boxes = boxes.transform_boxes(M)
            return boxes.data

        self.gradcheck(_wrapper_transform_boxes, (boxes.data, trans_mat))


class TestBbox3D(BaseTester):
    @pytest.mark.parametrize("mode", ["xyzxyz", "xyzxyz_plus", "xyzwhd"])
    def test_convention_from_tensor_rejects_non_finite_coordinates_4258(self, mode, device, dtype):
        # kornia#4258, the 3D counterpart of #4238: eager validation rejects non-finite values in the unbatched
        # and batched layouts, even when a valid row is present too.
        source = torch.tensor(
            [[0.0, 0.0, 0.0, 4.0, 4.0, 4.0], [1.0, 1.0, 1.0, 5.0, 5.0, 5.0]], device=device, dtype=dtype
        )
        for source_layout in [source, source.unsqueeze(0)]:
            for coordinate_index in range(6):
                for non_finite in [float("nan"), float("inf"), float("-inf")]:
                    invalid_source = source_layout.clone()
                    invalid_source.reshape(-1, 6)[1, coordinate_index] = non_finite
                    with pytest.raises(ValueError, match="non-finite coordinates"):
                        Boxes3D.from_tensor(invalid_source, mode=mode, validate_boxes=True)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("mode", ["xyzxyz", "xyzxyz_plus", "xyzwhd"])
    def test_import_checks_skipped_under_any_capture_5037(self, mode, device, dtype):
        # The import checks finiteness and extents on the host, which a fullgraph trace cannot do, so any capture
        # skips the check, not only export (#5037). Eager still raises on a non-finite coordinate; a traced call
        # does not.
        from torch._dynamo.testing import CompileCounter

        def import_boxes(data: torch.Tensor) -> torch.Tensor:
            return Boxes3D.from_tensor(data, mode=mode).data

        valid = torch.tensor(
            [[[1.0, 2.0, 1.0, 5.0, 7.0, 4.0], [0.0, 0.0, 0.0, 3.0, 4.0, 2.0]]], device=device, dtype=dtype
        )
        invalid = valid.clone()
        invalid[0, 1, 0] = float("nan")
        counter = CompileCounter()
        torch._dynamo.reset()
        traced = torch.compile(import_boxes, backend=counter, fullgraph=True)
        self.assert_close(traced(valid), import_boxes(valid), atol=0.0, rtol=0.0)
        assert counter.frame_count == 1
        with pytest.raises(ValueError, match="non-finite coordinates"):
            import_boxes(invalid)
        assert torch.isnan(traced(invalid)).any()

    def test_smoke(self, device, dtype):
        def _create_tensor_box():
            # Sample two points of the 3d rect
            points = torch.rand(1, 6, device=device, dtype=dtype)

            # Fill according missing points
            tensor_boxes = torch.zeros(1, 8, 3, device=device, dtype=dtype)
            tensor_boxes[0, 0] = points[0][:3]
            tensor_boxes[0, 1, 0] = points[0][3]
            tensor_boxes[0, 1, 1] = points[0][1]
            tensor_boxes[0, 1, 2] = points[0][2]
            tensor_boxes[0, 2, 0] = points[0][3]
            tensor_boxes[0, 2, 1] = points[0][4]
            tensor_boxes[0, 2, 2] = points[0][2]
            tensor_boxes[0, 3, 0] = points[0][0]
            tensor_boxes[0, 3, 1] = points[0][4]
            tensor_boxes[0, 3, 2] = points[0][2]
            tensor_boxes[0, 4, 0] = points[0][0]
            tensor_boxes[0, 4, 1] = points[0][1]
            tensor_boxes[0, 4, 2] = points[0][5]
            tensor_boxes[0, 5, 0] = points[0][3]
            tensor_boxes[0, 5, 1] = points[0][1]
            tensor_boxes[0, 5, 2] = points[0][5]
            tensor_boxes[0, 6] = points[0][3:]
            tensor_boxes[0, 7, 0] = points[0][0]
            tensor_boxes[0, 7, 1] = points[0][4]
            tensor_boxes[0, 7, 2] = points[0][5]
            return tensor_boxes

        # Validate
        assert Boxes3D(_create_tensor_box())  # Validate 1 box

        # 2 boxes without batching (N, 8, 3) where N=2
        two_boxes = torch.cat([_create_tensor_box(), _create_tensor_box()])
        assert Boxes3D(two_boxes)

        # 2 boxes in batch (B, 1, 8, 3) where B=2
        batched_bbox = torch.stack([_create_tensor_box(), _create_tensor_box()])
        assert Boxes3D(batched_bbox)

    def test_get_boxes_shape(self, device, dtype):
        # The stored vertices are exclusive, so the extents are the plain coordinate differences.
        box = Boxes3D(
            torch.tensor(
                [[[0, 1, 2], [0, 1, 32], [10, 21, 2], [0, 21, 2], [10, 1, 32], [10, 21, 32], [10, 1, 2], [0, 21, 32]]],
                device=device,
                dtype=dtype,
            )
        )  # 1x8x3
        t_boxes = torch.tensor(
            [
                [[0, 21, 32], [0, 1, 2], [10, 1, 2], [0, 21, 2], [0, 1, 32], [10, 21, 2], [10, 1, 32], [10, 21, 32]],
                [[3, 4, 5], [3, 4, 65], [43, 54, 5], [3, 54, 5], [43, 4, 5], [43, 4, 65], [43, 54, 65], [3, 54, 65]],
            ],
            device=device,
            dtype=dtype,
        )  # 2x8x3
        boxes = Boxes3D(t_boxes)
        boxes_batch = Boxes3D(t_boxes[None])  # (1, 2, 8, 3)

        # Single box
        d, h, w = box.get_boxes_shape()
        assert (d.item(), h.item(), w.item()) == (30.0, 20.0, 10.0)

        # Boxes
        d, h, w = boxes.get_boxes_shape()
        assert h.ndim == 1
        assert w.ndim == 1
        assert len(d) == 2
        assert len(h) == 2
        assert len(w) == 2
        self.assert_close(d, torch.as_tensor([30.0, 60.0], device=device, dtype=dtype))
        self.assert_close(h, torch.as_tensor([20.0, 50.0], device=device, dtype=dtype))
        self.assert_close(w, torch.as_tensor([10.0, 40.0], device=device, dtype=dtype))

        # Box batch
        d, h, w = boxes_batch.get_boxes_shape()
        assert h.ndim == 2
        assert w.ndim == 2
        assert h.shape == (1, 2)
        assert w.shape == (1, 2)
        self.assert_close(d, torch.as_tensor([[30.0, 60.0]], device=device, dtype=dtype))
        self.assert_close(h, torch.as_tensor([[20.0, 50.0]], device=device, dtype=dtype))
        self.assert_close(w, torch.as_tensor([[10.0, 40.0]], device=device, dtype=dtype))

    @pytest.mark.applies_to(
        when=lambda p: p["device_name"] != "mps",
        reason="MPS does not support float64; this test exercises the cast under float64",
    )
    def test_integer_input_respects_default_dtype_4379(self, device):
        old_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            # Boxes3D constructor path with integer input.
            boxes = Boxes3D(
                torch.tensor(
                    [[[0, 1, 2], [0, 1, 3], [1, 1, 2], [0, 1, 2], [0, 2, 2], [1, 1, 3], [1, 2, 2], [0, 2, 3]]],
                    device=device,
                ),
                raise_if_not_floating_point=False,
            )
            assert boxes.data.dtype == torch.float64
            # Boxes3D.from_tensor path with integer input.
            boxes_from = Boxes3D.from_tensor(torch.tensor([[0, 1, 2, 4, 5, 6]], device=device), mode="xyzxyz")
            assert boxes_from.data.dtype == torch.float64
        finally:
            torch.set_default_dtype(old_default)

    def test_get_boxes_shape_batch(self, device, dtype):
        # The stored vertices are exclusive, so the extents are the plain coordinate differences.
        t_box1 = torch.tensor(
            [[[0, 1, 2], [0, 1, 32], [10, 21, 2], [0, 21, 2], [10, 1, 32], [10, 21, 32], [10, 1, 2], [0, 21, 32]]],
            device=device,
            dtype=dtype,
        )
        t_box2 = torch.tensor(
            [[[3, 4, 5], [3, 4, 65], [43, 54, 5], [3, 54, 5], [43, 4, 5], [43, 4, 65], [43, 54, 65], [3, 54, 65]]],
            device=device,
            dtype=dtype,
        )
        batched_boxes = Boxes3D(torch.stack([t_box1, t_box2]))

        d, h, w = batched_boxes.get_boxes_shape()
        assert d.ndim == 2
        assert h.ndim == 2
        assert w.ndim == 2
        assert d.shape == (2, 1)
        assert h.shape == (2, 1)
        assert w.shape == (2, 1)
        self.assert_close(d, torch.as_tensor([[30.0], [60.0]], device=device, dtype=dtype))
        self.assert_close(h, torch.as_tensor([[20.0], [50.0]], device=device, dtype=dtype))
        self.assert_close(w, torch.as_tensor([[10.0], [40.0]], device=device, dtype=dtype))

    @pytest.mark.parametrize("shape", [(1, 6), (1, 1, 6)])
    def test_from_tensor(self, shape, device, dtype):
        box_xyzxyz = torch.as_tensor([[1, 2, 3, 3, 5, 7]], device=device, dtype=dtype).view(*shape)
        box_xyzxyz_plus = torch.as_tensor([[1, 2, 3, 2, 4, 6]], device=device, dtype=dtype).view(*shape)
        box_xyzwhd = torch.as_tensor([[1, 2, 3, 2, 3, 4]], device=device, dtype=dtype).view(*shape)

        # The stored form is exclusive.
        expected_box = torch.as_tensor(
            [[[1, 2, 3], [3, 2, 3], [3, 5, 3], [1, 5, 3], [1, 2, 7], [3, 2, 7], [3, 5, 7], [1, 5, 7]]],  # Front  # Back
            device=device,
            dtype=dtype,
        ).view(*shape[:-1], 8, 3)

        kornia_xyzxyz = Boxes3D.from_tensor(box_xyzxyz, mode="xyzxyz").data
        kornia_xyzxyz_plus = Boxes3D.from_tensor(box_xyzxyz_plus, mode="xyzxyz_plus").data
        kornia_xyzwhd = Boxes3D.from_tensor(box_xyzwhd, mode="xyzwhd").data

        assert kornia_xyzxyz.shape == expected_box.shape
        self.assert_close(kornia_xyzxyz, expected_box)

        assert kornia_xyzxyz_plus.shape == expected_box.shape
        self.assert_close(kornia_xyzxyz_plus, expected_box)

        assert kornia_xyzwhd.shape == expected_box.shape
        self.assert_close(kornia_xyzwhd, expected_box)

    @pytest.mark.parametrize("shape", [(1, 6), (1, 1, 6)])
    def test_from_invalid_tensor(self, shape, device, dtype):
        box_xyzxyz = torch.as_tensor([[1, 2, 3, 4, -5, 6]], device=device, dtype=dtype).view(*shape)
        box_xyzxyz_plus = torch.as_tensor([[1, 2, 3, 0, 6, 4]], device=device, dtype=dtype).view(*shape)

        try:
            Boxes3D.from_tensor(box_xyzxyz, mode="xyzxyz")
            raise AssertionError("Boxes3D.from_tensor should have raised any exception")
        except ValueError:
            pass

        try:
            Boxes3D.from_tensor(box_xyzxyz_plus, mode="xyzxyz_plus")
            raise AssertionError("Boxes3D.from_tensor should have raised any exception")
        except ValueError:
            pass

    @pytest.mark.parametrize("shape", [(1, 6), (1, 1, 6)])
    def test_boxes_to_tensor(self, shape, device, dtype):
        # Hexahedron with randomized vertices to reflect possible transforms, stored as exclusive vertices.
        box = Boxes3D(
            torch.as_tensor(
                [[[3, 2, 1], [1, 2, 1], [3, 4, 3], [1, 4, 3], [3, 2, 3], [1, 4, 1], [3, 4, 1], [1, 2, 3]]],
                device=device,
                dtype=dtype,
            ).view(*shape[:-1], 8, 3)
        )

        expected_box_xyzxyz = torch.as_tensor([[1, 2, 1, 3, 4, 3]], device=device, dtype=dtype).view(*shape)
        expected_box_xyzxyz_plus = torch.as_tensor([[1, 2, 1, 2, 3, 2]], device=device, dtype=dtype).view(*shape)
        expected_box_xyzwhd = torch.as_tensor([[1, 2, 1, 2, 2, 2]], device=device, dtype=dtype).view(*shape)
        expected_vertices = torch.as_tensor(
            [[[1, 2, 1], [3, 2, 1], [3, 4, 1], [1, 4, 1], [1, 2, 3], [3, 2, 3], [3, 4, 3], [1, 4, 3]]],  # Front  # Back
            device=device,
            dtype=dtype,
        ).view(*shape[:-1], 8, 3)
        expected_vertices_plus = torch.as_tensor(
            [[[1, 2, 1], [2, 2, 1], [2, 3, 1], [1, 3, 1], [1, 2, 2], [2, 2, 2], [2, 3, 2], [1, 3, 2]]],  # Front  # Back
            device=device,
            dtype=dtype,
        ).view(*shape[:-1], 8, 3)

        kornia_xyzxyz = box.to_tensor(mode="xyzxyz")
        kornia_xyzxyz_plus = box.to_tensor(mode="xyzxyz_plus")
        kornia_xyzwhd = box.to_tensor(mode="xyzwhd")
        kornia_vertices = box.to_tensor(mode="vertices")
        kornia_vertices_plus = box.to_tensor(mode="vertices_plus")

        assert kornia_xyzxyz.shape == expected_box_xyzxyz.shape
        self.assert_close(kornia_xyzxyz, expected_box_xyzxyz)

        assert kornia_xyzxyz_plus.shape == expected_box_xyzxyz_plus.shape
        self.assert_close(kornia_xyzxyz_plus, expected_box_xyzxyz_plus)

        assert kornia_xyzwhd.shape == expected_box_xyzwhd.shape
        self.assert_close(kornia_xyzwhd, expected_box_xyzwhd)

        assert kornia_vertices.shape == expected_vertices.shape
        self.assert_close(kornia_vertices, expected_vertices)

        assert kornia_vertices_plus.shape == expected_vertices_plus.shape
        self.assert_close(kornia_vertices_plus, expected_vertices_plus)

    def test_bbox_to_mask(self, device, dtype):
        # Exclusive stored vertices: the first box covers columns 1-3, rows 1-2 and depths 1-2.
        t_box1 = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [4.0, 1.0, 1.0],
                    [4.0, 3.0, 1.0],
                    [1.0, 3.0, 1.0],  # Front
                    [1.0, 1.0, 3.0],
                    [4.0, 1.0, 3.0],
                    [4.0, 3.0, 3.0],
                    [1.0, 3.0, 3.0],  # Back
                ]
            ],
            device=device,
            dtype=dtype,
        )  # (1, 8, 3)
        t_box2 = torch.tensor(
            [
                [
                    [2.0, 2.0, 1.0],
                    [5.0, 2.0, 1.0],
                    [5.0, 6.0, 1.0],
                    [5.0, 2.0, 1.0],  # Front
                    [2.0, 2.0, 2.0],
                    [5.0, 2.0, 2.0],
                    [5.0, 6.0, 2.0],
                    [5.0, 6.0, 2.0],  # Back
                ]
            ],
            device=device,
            dtype=dtype,
        )  # (1, 8, 3)

        box1, box2 = Boxes3D(t_box1), Boxes3D(t_box2)
        two_boxes = Boxes3D(torch.cat([t_box1, t_box2]))  # (2, 8, 3)
        batched_boxes = Boxes3D(torch.stack([t_box1, t_box2]))  # (2, 1, 8, 3)

        depth, height, width = 3, 7, 5

        expected_mask1 = torch.tensor(
            [
                [
                    [  # Depth 0
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                    [  # Depth 1
                        [0, 0, 0, 0, 0],
                        [0, 1, 1, 1, 0],
                        [0, 1, 1, 1, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                    [  # Depth 2
                        [0, 0, 0, 0, 0],
                        [0, 1, 1, 1, 0],
                        [0, 1, 1, 1, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_mask2 = torch.tensor(
            [
                [
                    [  # Depth 0
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                    [  # Depth 1
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 1, 1, 1],
                        [0, 0, 1, 1, 1],
                        [0, 0, 1, 1, 1],
                        [0, 0, 1, 1, 1],
                        [0, 0, 0, 0, 0],
                    ],
                    [  # Depth 2
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        expected_two_masks = torch.cat([expected_mask1, expected_mask2])
        expected_batched_masks = torch.stack([expected_mask1, expected_mask2])

        mask1 = box1.to_mask(depth, height, width)
        mask2 = box2.to_mask(depth, height, width)
        two_masks = two_boxes.to_mask(depth, height, width)
        batched_masks = batched_boxes.to_mask(depth, height, width)

        assert mask1.shape == expected_mask1.shape
        self.assert_close(mask1, expected_mask1)

        assert mask2.shape == expected_mask2.shape
        self.assert_close(mask2, expected_mask2)

        assert two_masks.shape == expected_two_masks.shape
        self.assert_close(two_masks, expected_two_masks)

        assert batched_masks.shape == expected_batched_masks.shape
        self.assert_close(batched_masks, expected_batched_masks)

    def test_to(self, device, dtype):
        boxes = Boxes3D.from_tensor(torch.as_tensor([[1, 2, 3, 4, 5, 6]], device="cpu", dtype=torch.float32))
        assert boxes.to(device=device).data.device == device
        assert boxes.to(dtype=dtype).data.dtype == dtype

        boxes_moved = boxes.to(device, dtype)
        assert boxes_moved is boxes  # to is an inplace op.
        assert boxes_moved.data.device == device, boxes_moved.data.dtype == dtype

    def test_gradcheck(self, device):
        def apply_boxes_method(tensor: torch.Tensor, method: str, **kwargs):
            boxes = Boxes3D(tensor)
            result = getattr(boxes, method)(**kwargs)
            return result.data if isinstance(result, Boxes3D) else result

        # to_tensor (and get_boxes_shape, which calls it) reduce the 8 vertices with amin/amax, whose
        # backward is exact everywhere except where multiple vertices exactly tie for an axis extremum
        # -- see the Note on Boxes3D.to_tensor. An axis-aligned box has a 4-way tie on every face by
        # construction, so it is the wrong input for gradcheck's central-difference comparison: it
        # probes the reduction exactly at its one genuine kink, not a representative point. Jittering
        # every vertex breaks the ties without changing which corner is the true min/max, so gradcheck
        # verifies the reduction everywhere else, which is everywhere a real (non-degenerate) box lives.
        # The jitter is a fixed pattern, not RNG-derived: it only needs to be small and distinct per
        # component to break the exact ties, and a fixed pattern avoids mutating global RNG state that
        # could leak into other tests.
        t_boxes1 = torch.tensor(
            [
                [
                    [0.0, 1.0, 2.0],
                    [10, 1, 2],
                    [10, 21, 2],
                    [0, 21, 2],
                    [0, 1, 32],
                    [10, 1, 32],
                    [10, 21, 32],
                    [0, 21, 32],
                ]
            ],
            device=device,
            dtype=torch.float64,
        )
        jitter = torch.arange(1, t_boxes1.numel() + 1, dtype=torch.float64, device=device).view_as(t_boxes1) * 1e-4
        t_boxes1 = t_boxes1 + jitter

        t_boxes2 = t_boxes1.detach().clone()
        t_boxes3 = t_boxes1.detach().clone()
        t_boxes4 = t_boxes1.detach().clone()

        self.gradcheck(partial(apply_boxes_method, method="to_tensor"), (t_boxes2,))
        self.gradcheck(partial(apply_boxes_method, method="to_tensor", mode="xyzxyz_plus"), (t_boxes3,))
        self.gradcheck(partial(apply_boxes_method, method="to_tensor", mode="vertices_plus"), (t_boxes4,))
        self.gradcheck(partial(apply_boxes_method, method="get_boxes_shape"), (t_boxes1.detach().clone(),))

        t_boxes_xyzxyz = torch.tensor([[1.0, 3.0, 8.0, 5.0, 6.0, 12.0]], device=device, dtype=torch.float64)
        t_boxes_xyzxyz1 = t_boxes_xyzxyz.detach().clone()
        self.gradcheck(lambda x: Boxes3D.from_tensor(x, mode="xyzxyz_plus").data, (t_boxes_xyzxyz,))
        self.gradcheck(lambda x: Boxes3D.from_tensor(x, mode="xyzwhd").data, (t_boxes_xyzxyz1,))

    def test_convention_to_tensor_gradient_reaches_the_extremal_vertices_1396(self, device):
        # #1396: to_tensor reduces the stored vertices with amin/amax and does not reject an input that
        # requires grad. d(xmin)/d(vertices) is therefore supported on the vertices attaining the minimum, shared
        # equally among them and summing to 1: a single vertex when it is unique, a tie of four on an axis-aligned
        # face (a min(dim=...) reduction would give all of it to one vertex).
        vertices = torch.tensor(
            [
                [
                    [0.0, 1.0, 2.0],
                    [10.0, 1.0, 2.0],
                    [10.0, 21.0, 2.0],
                    [0.0, 21.0, 2.0],
                    [0.0, 1.0, 32.0],
                    [10.0, 1.0, 32.0],
                    [10.0, 21.0, 32.0],
                    [0.0, 21.0, 32.0],
                ]
            ],
            device=device,
            dtype=torch.float32,
        )
        for tied in ((0, 3, 4, 7), (4,)):
            data = vertices.clone()
            if tied == (4,):
                data[0, 4, 0] = -1.0  # vertex 4 alone attains xmin, so a fixed-index reading is caught
            data.requires_grad_()
            Boxes3D(data).to_tensor(mode="xyzxyz")[0, 0].backward()
            outside = torch.ones_like(data, dtype=torch.bool)
            outside[0, list(tied), 0] = False
            assert bool((data.grad[outside] == 0).all())
            self.assert_close(data.grad[0, list(tied), 0].sum(), torch.tensor(1.0, device=device))
            assert data.grad[0, list(tied), 0].unique().numel() == 1

    @staticmethod
    def _asymmetric_xyzxyz(device, dtype) -> torch.Tensor:
        # Exclusive corners: x in 1..5, y in 2..5, z in 3..8, so width 4, height 3, depth 5.
        return torch.tensor([[1.0, 2.0, 3.0, 5.0, 5.0, 8.0]], device=device, dtype=dtype)

    def test_convention_from_tensor_xyzxyz_stores_exclusive_front_then_back_vertices(self, device, dtype):
        # Convention pin: the stored form is exclusive (each max corner is the exclusive input, kornia#6710) in
        # front top-left, top-right, bottom-right, bottom-left order followed by the same four back vertices;
        # get_boxes_shape returns (depths, heights, widths); every export mode derives from that stored form, and
        # the mode string is lowercased.
        xyzxyz = self._asymmetric_xyzxyz(device, dtype)
        boxes = Boxes3D.from_tensor(xyzxyz, mode="XYZXYZ")
        assert boxes.mode == "xyzxyz"
        expected_data = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0],
                    [5.0, 2.0, 3.0],
                    [5.0, 5.0, 3.0],
                    [1.0, 5.0, 3.0],
                    [1.0, 2.0, 8.0],
                    [5.0, 2.0, 8.0],
                    [5.0, 5.0, 8.0],
                    [1.0, 5.0, 8.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(boxes.data, expected_data, atol=0.0, rtol=0.0)
        for extent, expected in zip(boxes.get_boxes_shape(), (5.0, 3.0, 4.0)):
            self.assert_close(extent, torch.tensor([expected], device=device, dtype=dtype), atol=0.0, rtol=0.0)

        self.assert_close(boxes.to_tensor("xyzxyz"), xyzxyz, atol=0.0, rtol=0.0)
        expected_plus = torch.tensor([[1.0, 2.0, 3.0, 4.0, 4.0, 7.0]], device=device, dtype=dtype)
        self.assert_close(boxes.to_tensor("xyzxyz_plus"), expected_plus, atol=0.0, rtol=0.0)
        expected_whd = torch.tensor([[1.0, 2.0, 3.0, 4.0, 3.0, 5.0]], device=device, dtype=dtype)
        self.assert_close(boxes.to_tensor("xyzwhd"), expected_whd, atol=0.0, rtol=0.0)
        self.assert_close(boxes.to_tensor("vertices"), expected_data, atol=0.0, rtol=0.0)
        offsets = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=device)
        offsets = torch.cat([offsets, offsets + torch.tensor([0.0, 0.0, 1.0], device=device)]).to(dtype)
        self.assert_close(boxes.to_tensor("vertices_plus"), expected_data - offsets, atol=0.0, rtol=0.0)
        with pytest.raises(ValueError, match="shape"):
            Boxes3D.from_tensor(expected_data, mode="vertices")

    def test_convention_vertices_export_is_exclusive_for_inclusive_bbox3d_consumers_4009(self, device, dtype):
        # Convention pin (kornia#4009 in 3D, by design in kornia#6710): 'vertices' is an exclusive export, while
        # infer_bbox_shape3d reads pixel-index corners and therefore adds one per axis.
        boxes = Boxes3D.from_tensor(self._asymmetric_xyzxyz(device, dtype), mode="xyzxyz")
        for extent, expected in zip(infer_bbox_shape3d(boxes.to_tensor("vertices")), (6.0, 4.0, 5.0)):
            self.assert_close(extent, torch.tensor([expected], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        for extent, expected in zip(infer_bbox_shape3d(boxes.to_tensor("vertices_plus")), (5.0, 3.0, 4.0)):
            self.assert_close(extent, torch.tensor([expected], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_convention_from_tensor_rejects_non_positive_extents_in_mode_convention(self, device, dtype):
        # Convention pin: validate_boxes=True rejects extents <= 0 measured in the given mode, so a
        # zero-span 'xyzxyz_plus' box (inclusive extent one) passes where the same corners in
        # 'xyzxyz' fail; each axis is checked; validate_boxes=False accepts everything.
        def build(values, mode, validate_boxes=True):
            return Boxes3D.from_tensor(torch.tensor([values], device=device, dtype=dtype), mode, validate_boxes)

        with pytest.raises(ValueError, match="widths"):
            build([1.0, 2.0, 3.0, 1.0, 6.0, 8.0], "xyzxyz")
        assert build([1.0, 2.0, 3.0, 1.0, 6.0, 8.0], "xyzxyz_plus").data.shape == (1, 8, 3)
        with pytest.raises(ValueError, match="widths"):
            build([1.0, 2.0, 3.0, 0.0, 6.0, 8.0], "xyzxyz_plus")
        with pytest.raises(ValueError, match="heights"):
            build([1.0, 2.0, 3.0, 5.0, 2.0, 8.0], "xyzxyz")
        with pytest.raises(ValueError, match="depths"):
            build([1.0, 2.0, 3.0, 5.0, 6.0, 3.0], "xyzxyz")
        with pytest.raises(ValueError, match="widths"):
            build([1.0, 2.0, 3.0, 0.0, 4.0, 5.0], "xyzwhd")
        assert build([1.0, 2.0, 3.0, 0.5, 4.0, 5.0], "xyzwhd").data.shape == (1, 8, 3)
        assert build([1.0, 2.0, 3.0, 1.0, 6.0, 8.0], "xyzxyz", validate_boxes=False).data.shape == (1, 8, 3)

    def test_convention_constructor_rejects_integers_from_tensor_casts_4012(self, device):
        # Convention (kornia#4012), 3D form: the constructor rejects integer coordinates unless
        # raise_if_not_floating_point=False, while from_tensor casts them to the default dtype.
        vertices = torch.tensor([[[1, 2, 3]] * 8], device=device)
        with pytest.raises(ValueError, match="floating point"):
            Boxes3D(vertices)
        assert Boxes3D(vertices, raise_if_not_floating_point=False).dtype == torch.get_default_dtype()
        integer = torch.tensor([[1, 2, 3, 5, 5, 8]], device=device)
        assert Boxes3D.from_tensor(integer, mode="xyzxyz").dtype == torch.get_default_dtype()
        assert Boxes3D.from_tensor(integer.to(torch.float16), mode="xyzxyz").dtype == torch.float16

    def test_wart_to_tensor_default_mode_ignores_the_stored_label_4251(self, device, dtype):
        # Wart pin for kornia#4251: Boxes3D.to_tensor() defaults to 'xyzxyz' whatever mode the object was built in,
        # while Boxes.to_tensor() defaults to the stored mode. The copy path of transform_boxes
        # also resets the label to 'xyzxyz_plus' where the in-place path keeps it.
        xyzwhd = torch.tensor([[1.0, 2.0, 3.0, 4.0, 3.0, 5.0]], device=device, dtype=dtype)
        boxes = Boxes3D.from_tensor(xyzwhd, mode="xyzwhd")
        assert boxes.mode == "xyzwhd"
        self.assert_close(boxes.to_tensor(), self._asymmetric_xyzxyz(device, dtype), atol=0.0, rtol=0.0)
        xywh = torch.tensor([[1.0, 2.0, 4.0, 3.0]], device=device, dtype=dtype)
        self.assert_close(Boxes.from_tensor(xywh, mode="xywh").to_tensor(), xywh, atol=0.0, rtol=0.0)

        identity = torch.eye(4, device=device, dtype=dtype)
        assert boxes.transform_boxes(identity).mode == "xyzxyz_plus"
        assert boxes.transform_boxes_(identity).mode == "xyzwhd"

    @pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="kornia#4251: Boxes3D.to_tensor() ignores the stored mode label"
    )
    def test_convention_to_tensor_default_mode_is_the_stored_label_4251(self, device, dtype):
        xyzwhd = torch.tensor([[1.0, 2.0, 3.0, 4.0, 3.0, 5.0]], device=device, dtype=dtype)
        self.assert_close(Boxes3D.from_tensor(xyzwhd, mode="xyzwhd").to_tensor(), xyzwhd, atol=0.0, rtol=0.0)

    @staticmethod
    def _fractional_cuboid(device, dtype) -> torch.Tensor:
        # x in [1.6, 3.4], y and z in [1.6, 2.4].
        return torch.tensor(
            [
                [
                    [1.6, 1.6, 1.6],
                    [3.4, 1.6, 1.6],
                    [3.4, 2.4, 1.6],
                    [1.6, 2.4, 1.6],
                    [1.6, 1.6, 2.4],
                    [3.4, 1.6, 2.4],
                    [3.4, 2.4, 2.4],
                    [1.6, 2.4, 2.4],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def test_convention_to_mask_takes_depth_height_width_and_matches_the_free_function(self, device, dtype):
        # Convention pin: to_mask(depth, height, width) returns (N, depth, height, width) in the box
        # dtype, equal to bbox_to_mask3d's channel on integer vertices; a box entirely outside the
        # volume fills nothing, and a box that requires grad is rejected.
        cuboid = Boxes3D.from_tensor(
            torch.tensor([[1.0, 1.0, 1.0, 3.0, 3.0, 2.0]], device=device, dtype=dtype), mode="xyzxyz_plus"
        )
        mask = cuboid.to_mask(4, 5, 6)
        assert mask.shape == (1, 4, 5, 6)
        assert mask.dtype == dtype
        inclusive = cuboid.to_tensor("vertices_plus")  # bbox_to_mask3d reads inclusive corners
        self.assert_close(mask, bbox_to_mask3d(inclusive, (4, 5, 6))[:, 0].to(dtype), atol=0.0, rtol=0.0)
        assert mask.sum().item() == 18.0
        assert Boxes3D(cuboid.data[None]).to_mask(4, 5, 6).shape == (1, 1, 4, 5, 6)
        assert Boxes3D(cuboid.data + 10.0).to_mask(4, 5, 6).sum().item() == 0.0
        with pytest.raises(RuntimeError, match="differentiable"):
            Boxes3D(cuboid.data.clone().requires_grad_()).to_mask(4, 5, 6)

    def test_wart_to_mask_rounds_the_exclusive_export_half_open_4015(self, device, dtype):
        # Wart pin for kornia#4015 (3D): the fractional cuboid, read as inclusive corners, exports as xyzxyz
        # [1.6, 1.6, 1.6, 4.4, 3.4, 3.4], rounds to [2, 2, 2, 4, 3, 3], and fills the half-open
        # ranges: two voxels, where bbox_to_mask3d truncates and fills twelve (test_bbox.py).
        boxes = self._fractional_cuboid(device, dtype)
        inclusive = torch.cat([boxes.amin(dim=-2), boxes.amax(dim=-2)], dim=-1)
        expected = torch.zeros(1, 5, 5, 6, device=device, dtype=dtype)
        expected[0, 2, 2, 2:4] = 1.0
        self.assert_close(
            Boxes3D.from_tensor(inclusive, mode="xyzxyz_plus").to_mask(5, 5, 6), expected, atol=0.0, rtol=0.0
        )
        assert bbox_to_mask3d(boxes, (5, 5, 6)).sum().item() == 12.0

    @pytest.mark.parametrize("case", ["fractional", "outside", "negative", "batched"])
    def test_convention_to_mask_export_path_matches_loop_path(self, case, device, dtype, monkeypatch):
        # Convention pin: the loop path and the grid-comparison path taken under graph capture produce
        # the same mask. The capture branch is selected by patching the module's is_compiling predicate.
        fractional = self._fractional_cuboid(device, dtype)
        data = {
            "fractional": fractional,
            "outside": fractional + 10.0,
            "negative": fractional - 2.0,
            "batched": fractional.expand(2, 2, 8, 3).contiguous(),
        }[case]
        loop = Boxes3D(data).to_mask(5, 5, 6)
        monkeypatch.setattr(boxes_module, "is_compiling", lambda: True)
        vectorized = Boxes3D(data).to_mask(5, 5, 6)
        assert loop.shape == vectorized.shape
        self.assert_close(loop, vectorized, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("size", [(0, 5, 6), (4, 0, 6), (4, 5, 0)])
    @pytest.mark.parametrize("batched", [False, True])
    def test_convention_to_mask_zero_size_volume_matches_export_path(self, size, batched, device, dtype, monkeypatch):
        # Convention pin: a volume with a side of 0 gives an empty mask on the loop path as on the grid-comparison
        # path. The loop used to raise in view(-1, depth, height, width), which cannot infer B * N there.
        data = self._fractional_cuboid(device, dtype)
        if batched:
            data = data.expand(2, 2, 8, 3).contiguous()
        loop = Boxes3D(data).to_mask(*size)
        monkeypatch.setattr(boxes_module, "is_compiling", lambda: True)
        vectorized = Boxes3D(data).to_mask(*size)
        assert loop.shape == vectorized.shape == (*data.shape[:-2], *size)
        assert loop.dtype == vectorized.dtype == dtype

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_to_mask_traces_the_grid_comparison_path_5037(self, device, dtype):
        # The loop slices with bounds read from the boxes, host reads that inductor cannot lower in a fullgraph trace;
        # any capture compares a coordinate grid against the bounds instead, not only export (#5037), and it fills the
        # same mask.
        from torch._dynamo.testing import EagerAndRecordGraphs

        def to_mask(data: torch.Tensor) -> torch.Tensor:
            return Boxes3D(data, mode="xyzxyz_plus").to_mask(5, 5, 6)

        data = torch.cat([self._fractional_cuboid(device, dtype), self._fractional_cuboid(device, dtype) - 1.0])
        backend = EagerAndRecordGraphs()
        torch._dynamo.reset()
        traced = torch.compile(to_mask, backend=backend, fullgraph=True)
        self.assert_close(traced(data), to_mask(data), atol=0.0, rtol=0.0)
        assert len(backend.graphs) == 1
        assert ".item()" not in backend.graphs[0].code

    @pytest.mark.device_agnostic
    def test_to_mask_legacy_onnx_export_reads_its_input_6164(self):
        # As for Boxes.to_mask: the legacy exporter traced the loop and exported a constant all-zero mask (#6164).
        class ToMask(torch.nn.Module):
            def forward(self, vertices: torch.Tensor) -> torch.Tensor:
                return Boxes3D(vertices).to_mask(5, 6, 7)

        xyzxyz = [
            [[[1.0, 1.0, 1.0, 4.0, 3.0, 2.0], [0.0, 2.0, 3.0, 6.0, 5.0, 4.0]]],
            [[[3.0, 0.0, 2.0, 5.0, 5.0, 3.0], [-2.0, -1.0, 0.0, 2.0, 1.0, 9.0]]],
            [[[1.4, 1.6, 0.6, 3.5, 4.4, 2.4], [20.0, 20.0, 20.0, 25.0, 25.0, 25.0]]],
        ]
        vertices = [Boxes3D.from_tensor(torch.tensor(boxes), mode="xyzxyz_plus").data for boxes in xyzxyz]
        for actual, expected in _legacy_onnx_to_mask_pairs(ToMask(), vertices):
            assert expected.sum() > 0
            self.assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_convention_transform_boxes_in_place_rebinds_data(self, device, dtype):
        # Convention pin: the copy path leaves the source untouched and returns a new object; the
        # in-place path returns self but rebinds the internal tensor, so an earlier data reference
        # is stale. A (3, 3) matrix is rejected and a (1, 4, 4) matrix applies to unbatched boxes.
        source = Boxes3D.from_tensor(self._asymmetric_xyzxyz(device, dtype), mode="xyzxyz")
        original = source.data
        # The scale is applied to the stored exclusive vertices as given: [1, 5) * 2 = [2, 10), last pixel 9.
        scale = torch.diag(torch.tensor([2.0, 3.0, 4.0, 1.0], device=device, dtype=dtype))
        copied = source.transform_boxes(scale)
        assert copied is not source
        assert source.data is original
        expected = torch.tensor([[2.0, 6.0, 12.0, 9.0, 14.0, 31.0]], device=device, dtype=dtype)
        self.assert_close(copied.to_tensor("xyzxyz_plus"), expected, atol=0.0, rtol=0.0)
        self.assert_close(source.transform_boxes(scale[None]).data, copied.data, atol=0.0, rtol=0.0)

        result = source.transform_boxes_(scale)
        assert result is source
        assert source.data is not original
        self.assert_close(source.data, copied.data, atol=0.0, rtol=0.0)
        untouched = Boxes3D.from_tensor(self._asymmetric_xyzxyz(device, dtype)).data
        self.assert_close(original, untouched, atol=0.0, rtol=0.0)
        with pytest.raises(ValueError, match="4, 4"):
            source.transform_boxes(torch.eye(3, device=device, dtype=dtype))


class TestTransformBoxes3D(BaseTester):
    def test_transform_boxes(self, device, dtype):
        # Define boxes in XYZXYZ format with integer coordinates (TF32-safe on CUDA).
        # The matrix is applied to the stored exclusive vertices as given: x' = 512 - x, z' = 2 z + 1.
        boxes_xyzxyz = torch.tensor([[140, 104, 284, 398, 412, 454]], device=device, dtype=dtype)
        expected_boxes_xyzxyz = torch.tensor([[372, 104, 569, 114, 412, 909]], device=device, dtype=dtype)

        boxes = Boxes3D.from_tensor(boxes_xyzxyz)
        expected_boxes = Boxes3D.from_tensor(expected_boxes_xyzxyz, validate_boxes=False)

        trans_mat = torch.tensor(
            [[[-1.0, 0.0, 0.0, 512.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )

        transformed_boxes = boxes.transform_boxes(trans_mat)
        self.assert_close(transformed_boxes.data, expected_boxes.data, **_coordinate_tolerances(dtype, 909))
        # inplace check
        assert transformed_boxes is not boxes

    def test_transform_boxes_(self, device, dtype):
        # Define boxes in XYZXYZ format with integer coordinates (TF32-safe on CUDA).
        # The matrix is applied to the stored exclusive vertices as given: x' = 512 - x, z' = 2 z + 1.
        boxes_xyzxyz = torch.tensor([[140, 104, 284, 398, 412, 454]], device=device, dtype=dtype)
        expected_boxes_xyzxyz = torch.tensor([[372, 104, 569, 114, 412, 909]], device=device, dtype=dtype)

        boxes = Boxes3D.from_tensor(boxes_xyzxyz)
        expected_boxes = Boxes3D.from_tensor(expected_boxes_xyzxyz, validate_boxes=False)

        trans_mat = torch.tensor(
            [[[-1.0, 0.0, 0.0, 512.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )

        transformed_boxes = boxes.transform_boxes_(trans_mat)
        self.assert_close(transformed_boxes.data, expected_boxes.data, **_coordinate_tolerances(dtype, 909))
        # inplace check
        assert transformed_boxes is boxes

    def test_transform_multiple_boxes(self, device, dtype):
        # Define boxes in XYZXYZ format with integer coordinates (TF32-safe on CUDA).
        boxes_xyzxyz = torch.tensor(
            [
                [140, 104, 284, 398, 412, 454],
                [2, 81, 470, 512, 513, 513],
                [166, 263, 43, 512, 510, 786],
                [120, 145, 235, 258, 412, 387],
            ],
            device=device,
            dtype=dtype,
        ).repeat(2, 1, 1)  # 2 x 4 x 4 two images 4 boxes each

        # The first matrix is applied to the stored exclusive vertices as given: x' = 512 - x, z' = 2 z + 1.
        expected_boxes_xyzxyz = torch.tensor(
            [
                [
                    [372, 104, 569, 114, 412, 909],
                    [510, 81, 941, 0, 513, 1027],
                    [346, 263, 87, 0, 510, 1573],
                    [392, 145, 471, 254, 412, 775],
                ],
                [
                    [140, 104, 284, 398, 412, 454],
                    [2, 81, 470, 512, 513, 513],
                    [166, 263, 43, 512, 510, 786],
                    [120, 145, 235, 258, 412, 387],
                ],
            ],
            device=device,
            dtype=dtype,
        )

        trans_mat = torch.tensor(
            [
                [[-1.0, 0.0, 0.0, 512.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            ],
            device=device,
            dtype=dtype,
        )

        boxes = Boxes3D.from_tensor(boxes_xyzxyz)
        expected_boxes = Boxes3D.from_tensor(expected_boxes_xyzxyz, validate_boxes=False)

        out = boxes.transform_boxes(trans_mat)
        self.assert_close(out.data, expected_boxes.data, **_coordinate_tolerances(dtype, 1573))

    def test_gradcheck(self, device):
        # Define boxes in XYZXYZ format for simplicity.
        boxes_xyzxyz = torch.tensor(
            [
                [139.2640, 103.0150, 283.162, 397.3120, 410.5225, 453.185],
                [1.0240, 80.5547, 469.50, 512.0000, 512.0000, 512.0],
                [165.2053, 262.1440, 42.98, 510.6347, 508.9280, 784.443],
                [119.8080, 144.2067, 234.21, 257.0240, 410.1292, 386.14],
            ],
            device=device,
            dtype=torch.float64,
        )
        boxes = Boxes3D.from_tensor(boxes_xyzxyz)

        trans_mat = torch.tensor(
            [[[-1.0, 0.0, 0.0, 512.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=torch.float64,
        )

        def _wrapper_transform_boxes(hexahedrons, M):
            boxes = Boxes3D(hexahedrons)
            boxes = boxes.transform_boxes(M)
            return boxes.data

        self.gradcheck(_wrapper_transform_boxes, (boxes.data, trans_mat))


class TestVideoBoxes(BaseTester):
    def test_filter_video_copy_index_assignment_4714(self, device, dtype):
        data = torch.tensor([[[1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 2.0, 2.0]]], device=device, dtype=dtype)
        vertices = Boxes.from_tensor(data).data.repeat(4, 1, 1, 1).reshape(2, 2, 2, 4, 2)
        video = VideoBoxes.from_tensor(vertices)
        filtered = video.filter_boxes_by_area(2.0)
        expected = filtered.to_tensor("xyxy")
        assert expected[:, :, 1].count_nonzero() == 0
        for selected in (filtered.clone(), filtered[:], filtered[0]):
            assert selected.to_tensor("xyxy")[..., 1, :].count_nonzero() == 0
        video[0] = filtered[1]
        self.assert_close(video.to_tensor("xyxy")[:1], expected[:1])
        assert video.to_tensor("xyxy")[1, :, 1].count_nonzero() > 0
        assert filtered.to_mask(5, 5)[:, :, 1].count_nonzero() == 0

    @staticmethod
    def _padding_frames(device, dtype):
        # Four frames with one, two, one and one boxes.
        corners = torch.tensor([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]], device=device, dtype=dtype)
        return corners, Boxes([corners[None], torch.stack([corners, corners + 2]), corners[None], corners[None]])

    @pytest.mark.parametrize("inplace", [False, True])
    def test_merge_with_list_boxes_marks_the_padding_invalid_6283(self, inplace, device, dtype):
        # A VideoBoxes has no ragged export: frames with different box counts share one (B, T, N, ...) tensor. The
        # padding of merged list boxes is therefore invalid: exact zero rows in every mode and no mask, also after a
        # transform.
        corners, frames = self._padding_frames(device, dtype)
        video = VideoBoxes.from_tensor(corners.reshape(1, 1, 1, 4, 2).repeat(2, 2, 1, 1, 1))
        merged = video.merge(frames, inplace=inplace)
        assert (merged is video) == inplace
        assert isinstance(merged, VideoBoxes)
        assert merged._N is None
        assert merged.temporal_channel_size == 2

        padding = torch.tensor([[[0, 0, 1], [0, 0, 0]], [[0, 0, 1], [0, 0, 1]]], device=device, dtype=torch.bool)
        rows = torch.stack([corners] * 3).expand(4, 3, 4, 2).clone()
        rows[1, 2] = corners + 2
        dense = Boxes(rows, False)
        transform = torch.eye(3, device=device, dtype=dtype)
        transform[:2, 2] = 1.0
        for boxes, reference in (
            (merged, dense),
            (merged.transform_boxes(transform.expand(4, -1, -1)), dense.transform_boxes(transform.expand(4, -1, -1))),
        ):
            for mode in ("xyxy", "xyxy_plus", "xywh", "cxcywh", "cxcywh_plus", "vertices", "vertices_plus"):
                exported = boxes.to_tensor(mode)
                expected = reference.to_tensor(mode).reshape(exported.shape)
                assert exported.shape[:3] == (2, 2, 3)
                assert exported[padding].count_nonzero() == 0
                self.assert_close(exported[~padding], expected[~padding], atol=0.0, rtol=0.0)
                self.assert_close(boxes[1:].to_tensor(mode), exported[1:], atol=0.0, rtol=0.0)
                self.assert_close(boxes[0].to_tensor(mode), exported[:1], atol=0.0, rtol=0.0)
            masks = boxes.to_mask(8, 8)
            assert masks.shape == (2, 2, 3, 8, 8)
            assert masks[padding].count_nonzero() == 0
            assert masks[~padding].flatten(1).any(dim=1).all()
            expected_masks = reference.to_mask(8, 8).reshape(masks.shape)
            self.assert_close(masks[~padding], expected_masks[~padding], atol=0.0, rtol=0.0)

    def test_list_constructor_keeps_no_padding_6283(self, device, dtype):
        corners, _ = self._padding_frames(device, dtype)
        video = VideoBoxes([corners[None], torch.stack([corners, corners + 2])], False)
        video.temporal_channel_size = 1
        assert video._N is None
        exported = video.to_tensor("xyxy")
        assert exported.shape == (2, 1, 2, 4)
        assert exported[0, 0, 1].count_nonzero() == 0
        assert exported[1, 0, 1].count_nonzero() > 0

    def test_integer_video_selection_shares_nothing_6283(self, device):
        from kornia.augmentation.utils.helpers import _frame_boxes

        boxes = VideoBoxes.from_tensor(torch.ones(2, 3, 1, 4, 2, device=device)).type(torch.long)
        for derived in (boxes[0], _frame_boxes(boxes)):
            assert derived.data.is_floating_point()
            assert not _same_storage(derived.data, boxes.data)
            assert not _same_storage(derived._valid, boxes._valid)

    @pytest.mark.parametrize(
        "rebind",
        [
            pytest.param(lambda b: b.to(dtype=_other_dtype(b.dtype)), id="to_dtype"),
            pytest.param(lambda b: b.type(_other_dtype(b.dtype)), id="type_dtype"),
            pytest.param(lambda b: b.transform_boxes_(_identity(b)), id="transform_boxes_"),
            pytest.param(lambda b: b.transform_boxes(_identity(b), inplace=True), id="transform_boxes"),
            pytest.param(lambda b: b.translate(_bounds(b, 0.0), inplace=True), id="translate"),
        ],
    )
    def test_view_validity_follows_its_coordinates_6283(self, rebind, device, dtype):
        # The validity of a selection stops being shared when its coordinates do, or invalidating its rows, as filtering
        # does, would blank rows of the parent whose coordinates it no longer reaches.
        corners, _ = self._padding_frames(device, dtype)
        video = VideoBoxes.from_tensor(corners.reshape(1, 1, 1, 4, 2).repeat(2, 2, 2, 1, 1))
        before = video.to_tensor("xyxy").clone()
        selected = video[0]
        rebind(selected)
        selected._valid[:] = False
        self.assert_close(video.to_tensor("xyxy"), before, atol=0.0, rtol=0.0)
        assert selected.to_tensor("xyxy").count_nonzero() == 0

    def test_merge_with_list_boxes_keeps_the_batch_check_6283(self, device, dtype):
        corners, frames = self._padding_frames(device, dtype)
        video = VideoBoxes.from_tensor(corners.reshape(1, 1, 1, 4, 2).repeat(1, 2, 1, 1, 1))
        with pytest.raises(ValueError, match="Batch size mismatch"):
            video.merge(frames)

    @pytest.mark.parametrize("write", ["setitem", "index_put"])
    def test_writing_list_boxes_marks_the_padding_invalid_6283(self, write, device, dtype):
        corners, frames = self._padding_frames(device, dtype)
        video = VideoBoxes.from_tensor(corners.reshape(1, 1, 1, 4, 2).repeat(2, 2, 2, 1, 1))
        if write == "setitem":
            video[0] = frames[:2]
        else:
            video.index_put((torch.tensor([0], device=device),), frames[0:1], inplace=True)
        assert video._N is None
        assert video.to_tensor("xyxy")[0, 0, 1].count_nonzero() == 0
        assert video.to_tensor("xyxy")[0, 0, 0].count_nonzero() > 0
        masks = video.to_mask(8, 8)
        assert masks[0, 0, 1].count_nonzero() == 0
        assert masks[0, 0, 0].count_nonzero() > 0
        assert masks[1].flatten(2).any(dim=2).all()

    def test_unpickle_with_padding_counts_6283(self, device, dtype):
        # An earlier kornia could leave counts on a VideoBoxes after a merge; they load as invalid rows, which export.
        corners, _ = self._padding_frames(device, dtype)
        video = VideoBoxes.from_tensor(corners.reshape(1, 1, 1, 4, 2).repeat(1, 2, 2, 1, 1))
        video.__dict__.pop("_padding", None)
        video.__dict__["_N"] = [1, 0]
        restored = pickle.loads(pickle.dumps(video))  # noqa: S301
        assert restored._N is None
        exported = restored.to_tensor("xyxy")
        assert exported.shape == (1, 2, 2, 4)
        assert exported[0, 0, 1].count_nonzero() == 0
        assert exported[0, 1, 1].count_nonzero() > 0

    """Public API and round-trip coverage for :class:`VideoBoxes` (#4016)."""

    @staticmethod
    def _sample_video_boxes(device, dtype, batch: int = 2, time: int = 3, n_boxes: int = 1) -> torch.Tensor:
        # Clockwise vertices_plus corners for a 3x3 box starting at (1, 1).
        frame = torch.tensor(
            [[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]],
            device=device,
            dtype=dtype,
        )  # (1, 4, 2)
        return frame.view(1, 1, 1, 4, 2).expand(batch, time, n_boxes, 4, 2).contiguous().clone()

    def test_smoke(self, device, dtype):
        boxes = self._sample_video_boxes(device, dtype)
        video_boxes = VideoBoxes.from_tensor(boxes)
        assert isinstance(video_boxes, VideoBoxes)
        assert video_boxes.temporal_channel_size == boxes.size(1)

    def test_validate_boxes_preserves_arbitrary_quadrilaterals_4177(self, device, dtype):
        boxes = self._sample_video_boxes(device, dtype)
        boxes[0, 0, 0] = torch.tensor(
            [[0.0, 0.0], [9.0, 0.0], [3.0, 7.0], [0.0, 1.0]],
            device=device,
            dtype=dtype,
        )

        video_boxes = VideoBoxes.from_tensor(boxes, validate_boxes=True)

        self.assert_close(video_boxes.data, boxes.reshape(-1, 1, 4, 2), atol=0.0, rtol=0.0)

    def test_vertex_check_is_skipped_when_checks_are_disabled(self, device, dtype):
        boxes = self._sample_video_boxes(device, dtype)
        boxes[0, 0, 0, 0, 0] = float("nan")
        were_checks_enabled = are_checks_enabled()
        disable_checks()
        try:
            video_boxes = VideoBoxes.from_tensor(boxes, validate_boxes=True)
        finally:
            if were_checks_enabled:
                enable_checks()
        assert video_boxes.data.shape == boxes.reshape(-1, 1, 4, 2).shape

    @pytest.mark.cuda_device_assert
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_validate_boxes_rejects_non_finite_vertices_4177(self, value, device, dtype, capfd):
        if device.type not in ("cpu", "cuda"):
            pytest.skip("the vertex check is torch._assert_async: it raises at the next sync on MPS from torch 2.13")
        boxes = self._sample_video_boxes(device, dtype)
        boxes[0, 0, 0, 0, 0] = value

        with raises_value_check(device, "non-finite coordinates", capfd):
            VideoBoxes.from_tensor(boxes, validate_boxes=True)

    def test_exception(self, device, dtype):
        frame = self._sample_video_boxes(device, dtype, batch=1, time=1)[0]  # (T, N, 4, 2)
        with pytest.raises(ValueError):
            VideoBoxes.from_tensor(frame)
        with pytest.raises(ValueError):
            VideoBoxes.from_tensor([self._sample_video_boxes(device, dtype)])

    def test_cardinality(self, device, dtype):
        boxes = self._sample_video_boxes(device, dtype, batch=2, time=3, n_boxes=2)
        video_boxes = VideoBoxes.from_tensor(boxes)
        assert video_boxes.data.shape == (boxes.size(0) * boxes.size(1), boxes.size(2), 4, 2)
        out = video_boxes.to_tensor()
        assert isinstance(out, torch.Tensor)
        assert out.shape == boxes.shape

    @pytest.mark.parametrize("shape", [(3, 2, 2), (2, 3, 0), (0, 3, 2)])
    def test_noncontiguous_and_empty_roundtrip(self, shape, device, dtype):
        # (3, 2, 2) is built time-major and transposed into a non-contiguous (2, 3, 2, 4, 2) video.
        boxes = self._sample_video_boxes(device, dtype, batch=shape[0], time=shape[1], n_boxes=shape[2])
        if shape == (3, 2, 2):
            boxes = (boxes + torch.arange(6, device=device, dtype=dtype).view(3, 2, 1, 1, 1)).transpose(0, 1)
        video_boxes = VideoBoxes.from_tensor(boxes)
        assert video_boxes.data.shape == (boxes.size(0) * boxes.size(1), boxes.size(2), 4, 2)
        self.assert_close(video_boxes.to_tensor(), boxes, atol=0.0, rtol=0.0)
        assert video_boxes.to_tensor("xyxy").shape == (*boxes.shape[:3], 4)

    def test_roundtrip_and_clone(self, device, dtype):
        boxes = self._sample_video_boxes(device, dtype)
        video_boxes = VideoBoxes.from_tensor(boxes)
        restored = video_boxes.to_tensor()
        assert isinstance(restored, torch.Tensor)
        self.assert_close(restored, boxes)

        cloned = video_boxes.clone()
        assert isinstance(cloned, VideoBoxes)
        assert cloned is not video_boxes
        assert cloned.temporal_channel_size == video_boxes.temporal_channel_size
        self.assert_close(cloned.data, video_boxes.data)
        cloned.data[0, 0, 0, 0] = -1
        assert not torch.equal(cloned.data, video_boxes.data)

    def test_public_api_surface(self):
        # Pin #4016: VideoBoxes is exported and the overrides are documented.
        assert "VideoBoxes" in boxes_module.__all__
        assert VideoBoxes.__doc__ is not None
        for name in ("from_tensor", "to_tensor", "clone", "compute_area", "to_mask"):
            assert getattr(VideoBoxes, name).__doc__ is not None

    def test_gradcheck(self, device):
        boxes = self._sample_video_boxes(device, torch.float64)

        def _wrap(x: torch.Tensor) -> torch.Tensor:
            return VideoBoxes.from_tensor(x).to_tensor()  # type: ignore[return-value]

        self.gradcheck(_wrap, (boxes,))

    def test_convention_from_tensor_stores_vertices_and_restores_the_temporal_axis(self, device, dtype):
        # Convention pin: the (B, T, N, 4, 2) input is stored unchanged as (B * T, N, 4, 2) batched
        # exclusive 'vertices' data; every Boxes export mode is available and comes back with the
        # temporal axis restored; integer input is cast to the default floating dtype; a transformation matrix must
        # carry the flattened batch of B * T matrices.
        boxes = self._sample_video_boxes(device, dtype, batch=2, time=3, n_boxes=1)
        video_boxes = VideoBoxes.from_tensor(boxes)
        assert video_boxes.mode == "vertices"
        assert video_boxes.temporal_channel_size == 3
        self.assert_close(video_boxes.data, boxes.reshape(6, 1, 4, 2), atol=0.0, rtol=0.0)

        xyxy = video_boxes.to_tensor("xyxy")
        assert isinstance(xyxy, torch.Tensor)
        assert xyxy.shape == (2, 3, 1, 4)
        expected_xyxy = torch.tensor([1.0, 1.0, 3.0, 3.0], device=device, dtype=dtype).expand(2, 3, 1, 4)
        self.assert_close(xyxy, expected_xyxy, atol=0.0, rtol=0.0)
        assert VideoBoxes.from_tensor(boxes.to(torch.int64)).dtype == torch.get_default_dtype()
        with pytest.raises(ValueError, match="BxTxNx4x2"):
            VideoBoxes.from_tensor(torch.zeros(2, 3, 1, 4, 3, device=device, dtype=dtype))

        with pytest.raises(ValueError, match="Batch size mismatch"):
            video_boxes.transform_boxes(torch.eye(3, device=device, dtype=dtype))
        transformed = video_boxes.transform_boxes(torch.eye(3, device=device, dtype=dtype).expand(6, 3, 3))
        assert isinstance(transformed, VideoBoxes)
        assert transformed.temporal_channel_size == 3
        self.assert_close(transformed.to_tensor(), boxes, atol=0.0, rtol=0.0)

    def test_getitem_preserves_the_temporal_axis_4249(self, device, dtype):
        boxes = self._sample_video_boxes(device, dtype, batch=2, time=3, n_boxes=1)
        boxes[1] += 1.0
        video_boxes = VideoBoxes.from_tensor(boxes)

        first = video_boxes[0]
        assert isinstance(first, VideoBoxes)
        assert first.temporal_channel_size == 3
        self.assert_close(first.to_tensor(), boxes[:1], atol=0.0, rtol=0.0)

        selected = video_boxes[torch.tensor([1, 0], device=device)]
        assert isinstance(selected, VideoBoxes)
        assert selected.temporal_channel_size == 3
        self.assert_close(selected.to_tensor(), boxes[[1, 0]], atol=0.0, rtol=0.0)

    @staticmethod
    def _numbered_video_boxes(device, dtype, batch: int = 3, time: int = 2) -> torch.Tensor:
        # Every frame is shifted by 10 * its flattened index, so a swapped or flattened frame changes the values.
        offsets = 10.0 * torch.arange(batch * time, device=device, dtype=dtype).view(batch, time, 1, 1, 1)
        return TestVideoBoxes._sample_video_boxes(device, dtype, batch=batch, time=time, n_boxes=2) + offsets

    @staticmethod
    def _video_key(kind: str, device):
        return {
            "int": 1,
            "negative": -1,
            "scalar": torch.tensor(2, device=device),
            "slice": slice(1, None),
            "step": slice(None, None, 2),
            "long": torch.tensor([2, 0], device=device),
            "mask": torch.tensor([True, False, True], device=device),
            "empty": torch.zeros(3, dtype=torch.bool, device=device),
        }[kind]

    @pytest.mark.parametrize("kind", ["int", "negative", "scalar", "slice", "step", "long", "mask", "empty"])
    def test_convention_indexing_selects_whole_videos_4249(self, kind, device, dtype):
        # Convention pin: every key kind selects videos on the B axis and keeps all T frames in order; an integer
        # or 0-d key keeps a batch of one.
        boxes = self._numbered_video_boxes(device, dtype)
        key = self._video_key(kind, device)
        videos = torch.arange(3, device=device)[key].reshape(-1)

        selected = VideoBoxes.from_tensor(boxes)[key]

        assert isinstance(selected, VideoBoxes)
        assert selected.temporal_channel_size == 2
        self.assert_close(selected.to_tensor(), boxes[videos], atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("kind", ["int", "negative", "scalar", "slice", "step", "long", "mask", "empty"])
    def test_convention_index_assignment_writes_whole_videos_4249(self, kind, device, dtype):
        # Convention pin: assignment takes the same key as indexing, so video_boxes[key] = other[key] copies
        # whole videos and leaves the other videos untouched.
        boxes = self._numbered_video_boxes(device, dtype)
        key = self._video_key(kind, device)
        videos = torch.arange(3, device=device)[key].reshape(-1)
        target = VideoBoxes.from_tensor(torch.zeros_like(boxes))

        target[key] = VideoBoxes.from_tensor(boxes)[key]

        expected = torch.zeros_like(boxes)
        expected[videos] = boxes[videos]
        self.assert_close(target.to_tensor(), expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(("target_time", "value_time", "key"), [(4, 2, 0), (2, 4, "mask"), (2, 3, 0)])
    def test_index_assignment_rejects_another_frame_count_6388(self, target_time, value_time, key, device, dtype):
        # A value whose videos have another number of frames used to be regrouped into videos of the target's length:
        # two 2-frame videos were stitched into one 4-frame video, one 4-frame video was split across two, and a
        # frame total that does not divide by the target's length raised a RuntimeError from view.
        target = VideoBoxes.from_tensor(torch.zeros(2, target_time, 1, 4, 2, device=device, dtype=dtype))
        num_videos = 2 if value_time == 2 else 1  # one 3-frame video does not divide into 2-frame videos
        value = VideoBoxes.from_tensor(torch.ones(num_videos, value_time, 1, 4, 2, device=device, dtype=dtype))
        if key == "mask":
            key = torch.tensor([True, True], device=device)
        original = target.to_tensor().clone()
        with pytest.raises(ValueError, match=f"videos of {value_time} frames to videos of {target_time} frames"):
            target[key] = value
        self.assert_close(target.to_tensor(), original, atol=0.0, rtol=0.0)

        # A plain Boxes value is read as frames of the target's length, as before.
        target[0] = Boxes(torch.ones(target_time, 1, 4, 2, device=device, dtype=dtype))
        expected = original.clone()
        expected[0] = 1
        self.assert_close(target.to_tensor(), expected, atol=0.0, rtol=0.0)

    def test_index_assignment_without_boxes_5871(self, device, dtype):
        # A clip with no boxes stores (B * T, 0, 4, 2): the write still lands in place.
        target = VideoBoxes.from_tensor(torch.zeros(3, 2, 0, 4, 2, device=device, dtype=dtype))
        storage = target.data
        target[1] = VideoBoxes.from_tensor(torch.zeros(1, 2, 0, 4, 2, device=device, dtype=dtype))
        assert target.data is storage
        assert target.data.shape == (6, 0, 4, 2)
        assert target._valid.shape == (6, 0)

    def test_convention_inherited_methods_split_copies_from_in_place_updates(self, device, dtype):
        # Convention pin: transform_boxes, translate, clamp, filter_boxes_by_area and merge copy through
        # clone, so they return a new VideoBoxes carrying the temporal size and leave the source
        # untouched; pad, unpad, to and type update self in place and return it.
        video_boxes = VideoBoxes.from_tensor(self._sample_video_boxes(device, dtype, batch=2, time=3, n_boxes=1))
        original = video_boxes.data.clone()
        bounds = torch.zeros(6, 2, device=device, dtype=dtype)
        copies = [
            video_boxes.transform_boxes(torch.eye(3, device=device, dtype=dtype).expand(6, 3, 3)),
            video_boxes.translate(bounds + 1.0),
            video_boxes.clamp(bounds, bounds + 2.0),
            video_boxes.filter_boxes_by_area(1.0),
            video_boxes.merge(video_boxes),
        ]
        for copy in copies:
            assert copy is not video_boxes
            assert isinstance(copy, VideoBoxes)
            assert copy.temporal_channel_size == 3
        self.assert_close(video_boxes.data, original, atol=0.0, rtol=0.0)

        padding = torch.ones(6, 4, device=device, dtype=dtype)
        assert video_boxes.pad(padding) is video_boxes
        self.assert_close(video_boxes.data, original + 1.0, atol=0.0, rtol=0.0)
        assert video_boxes.unpad(padding) is video_boxes
        self.assert_close(video_boxes.data, original, atol=0.0, rtol=0.0)
        other = torch.float16 if dtype == torch.float32 else torch.float32
        assert video_boxes.to(dtype=other) is video_boxes
        assert video_boxes.dtype == other
        assert video_boxes.type(dtype) is video_boxes
        assert video_boxes.dtype == dtype
        assert video_boxes.temporal_channel_size == 3

    def test_convention_inherited_shape_and_mask_work_on_the_temporal_wrapper_4249(self, device, dtype):
        video_boxes = VideoBoxes.from_tensor(self._sample_video_boxes(device, dtype, batch=2, time=3, n_boxes=1))
        try:
            heights, widths = video_boxes.get_boxes_shape()
            mask = video_boxes.to_mask(4, 5)
        except TypeError as error:
            raise AssertionError(str(error)) from error
        # One extent per box, and both compute_area and to_mask restore the temporal axis.
        assert heights.numel() == widths.numel() == 6
        assert heights.shape == (2, 3, 1)
        assert widths.shape == (2, 3, 1)
        assert video_boxes.compute_area().shape == (2, 3, 1)
        assert mask.shape == (2, 3, 1, 4, 5)

    def test_compute_area_and_to_mask_restore_temporal_axis_5614(self, device, dtype):
        # Issue #5614: compute_area and to_mask restore the temporal axis (B, T, N, ...).
        boxes = self._sample_video_boxes(device, dtype, batch=2, time=3, n_boxes=2)
        # A different box in every frame: frame t is t pixels wider, video b sits b pixels lower.
        boxes[..., 1:3, 0] += torch.arange(3, device=device, dtype=dtype).view(1, 3, 1, 1)
        boxes[..., 1] += torch.arange(2, device=device, dtype=dtype).view(2, 1, 1, 1)
        video = VideoBoxes.from_tensor(boxes)
        heights, widths = video.get_boxes_shape()
        area = video.compute_area()
        mask = video.to_mask(6, 8)

        assert area.shape == (2, 3, 2)
        expected_area = torch.tensor([4.0, 6.0, 8.0], device=device, dtype=dtype).view(1, 3, 1).expand(2, 3, 2)
        self.assert_close(area, expected_area, atol=0.0, rtol=0.0)
        assert mask.shape == (2, 3, 2, 6, 8)
        assert mask.dtype == dtype
        expected_mask = torch.zeros_like(mask)
        for b in range(2):
            for t in range(3):
                expected_mask[b, t, :, 1 + b : 3 + b, 1 : 3 + t] = 1
        self.assert_close(mask, expected_mask, atol=0.0, rtol=0.0)

        # Sibling method combination no longer fails with mismatched shapes
        ratio = area / (heights * widths)
        assert ratio.shape == (2, 3, 2)

        # filter_boxes_by_area correctly updates valid flags and zeroed coordinates
        filtered = video.filter_boxes_by_area(min_area=100.0)
        assert isinstance(filtered, VideoBoxes)
        assert filtered.temporal_channel_size == 3
        assert filtered.data.shape == video.data.shape
        assert filtered.compute_area().shape == (2, 3, 2)
        assert filtered.compute_area().count_nonzero() == 0

        # A partial filter zeroes the first frame of every video (area 4) and keeps the others.
        partial = video.filter_boxes_by_area(min_area=5.0)
        assert partial.to_tensor("xyxy")[:, 0].count_nonzero() == 0
        self.assert_close(partial.to_tensor("xyxy")[:, 1:], video.to_tensor("xyxy")[:, 1:], atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("shape", [(0, 3, 2), (2, 3, 0)])
    def test_compute_area_and_to_mask_empty_batches_5614(self, shape, device, dtype):
        boxes = self._sample_video_boxes(device, dtype, batch=shape[0], time=shape[1], n_boxes=shape[2])
        video = VideoBoxes.from_tensor(boxes)
        area = video.compute_area()
        mask = video.to_mask(4, 5)
        assert area.shape == (shape[0], shape[1], shape[2])
        assert mask.shape == (shape[0], shape[1], shape[2], 4, 5)

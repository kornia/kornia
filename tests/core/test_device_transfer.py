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

import kornia.augmentation.utils.helpers as augmentation_helpers
from kornia.core import ops as core_ops
from kornia.core.utils import _to_device_nonblocking, _torch_inverse_cast

from testing.base import DYNAMO_UNAVAILABLE_REASON, BaseTester, dynamo_is_available, requires_torchscript

requires_cuda = pytest.mark.applies_to(devices=("cuda",), reason="needs a CUDA device")

# About 3 ms of queued GPU work on a current GPU, so that a copy which waited for the queue would be visible.
_SLEEP_CYCLES = 5_000_000


def _source(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    # Values that round differently in every narrower dtype, including exact ties of float16 and bfloat16. MPS has no
    # float64, so its tests pass ``dtype=torch.float32`` (the ties are exact in float32 too).
    values = torch.randn(shape, dtype=torch.float64) * 1000.0
    if values.numel():
        values.view(-1)[0] = 1.0 + 2.0**-11  # a float16 tie
        values.view(-1)[-1] = 1.0 + 2.0**-8  # a bfloat16 tie
    return values.to(dtype).to(device)


class TestToDeviceNonblocking(BaseTester):
    @pytest.mark.parametrize("direction", ["host_to_device", "device_to_host", "same_device"])
    @pytest.mark.parametrize("shape", [(4, 5), (0, 3)])
    def test_values_equal_blocking_copy(self, direction, shape, device, dtype) -> None:
        cpu = torch.device("cpu")
        src_device, dst_device = {
            "host_to_device": (cpu, device),
            "device_to_host": (device, cpu),
            "same_device": (device, device),
        }[direction]
        src = _source(shape, src_device, torch.float32 if device.type == "mps" else torch.float64)
        for target_dtype in (dtype, None):
            out = _to_device_nonblocking(src, dst_device, target_dtype)
            expected = src.to(dst_device, target_dtype) if target_dtype is not None else src.to(dst_device)
            assert out.device.type == dst_device.type
            assert out.dtype == expected.dtype
            assert torch.equal(out.cpu(), expected.cpu())

    @pytest.mark.parametrize("shape", [(4, 5), (0, 3)])
    def test_integer_values_equal_blocking_copy(self, shape, device) -> None:
        src = torch.randint(-(2**40), 2**40, shape, dtype=torch.int64)
        out = _to_device_nonblocking(src, device, torch.int64)
        assert torch.equal(out.cpu(), src.to(device, torch.int64).cpu())

    def test_same_device_and_dtype_returns_input(self, device, dtype) -> None:
        src = torch.rand(3, device=device, dtype=dtype)
        assert _to_device_nonblocking(src, device, dtype) is src
        assert _to_device_nonblocking(src, device) is src

    @pytest.mark.applies_to(devices=("mps",), reason="only MPS lacks float64")
    def test_float64_cast_across_mps(self, device) -> None:
        # MPS has no float64. On torch 2.14 a single MPS -> CPU float64 copy, and the backward of a single
        # CPU float64 -> MPS copy, leave the destination unwritten; on 2.15 they raise (pytorch/pytorch#197715).
        out = _to_device_nonblocking(torch.tensor([0.25, 0.5, 0.75], device=device), torch.device("cpu"), torch.float64)
        assert out.dtype == torch.float64
        self.assert_close(out, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
        leaf = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        weights = torch.tensor([2.0, 3.0, 4.0], device=device)
        (_to_device_nonblocking(leaf, device, torch.float32) * weights).sum().backward()
        self.assert_close(leaf.grad, torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64))

    @requires_torchscript
    def test_scriptable(self, device, dtype) -> None:
        scripted = torch.jit.script(_to_device_nonblocking)
        src = torch.rand(3, dtype=torch.float64)
        assert torch.equal(scripted(src, device, dtype).cpu(), src.to(device, dtype).cpu())

    @pytest.mark.uses_accelerator
    @requires_cuda
    def test_cpu_to_cuda_does_not_sync(self) -> None:
        src = torch.rand(8, 3)
        torch.cuda.synchronize()
        try:
            torch.cuda.set_sync_debug_mode("error")
            for dtype in (None, torch.float32, torch.float16, torch.float64):
                _to_device_nonblocking(src, torch.device("cuda"), dtype)
        finally:
            torch.cuda.set_sync_debug_mode(0)

    @pytest.mark.uses_accelerator
    @requires_cuda
    def test_source_mutation_after_copy(self) -> None:
        cuda = torch.device("cuda")
        for dtype in (None, torch.float16):
            for _ in range(50):
                src = torch.rand(64, 3)
                expected = src.to(dtype) if dtype is not None else src.clone()
                torch.cuda._sleep(_SLEEP_CYCLES)
                out = _to_device_nonblocking(src, cuda, dtype)
                src.fill_(-1.0)
                torch.cuda.synchronize()
                assert torch.equal(out.cpu(), expected)

    @pytest.mark.uses_accelerator
    @requires_cuda
    def test_pinned_source_mutation_after_copy(self) -> None:
        # A pinned source is copied asynchronously by a non-blocking copy, so it must be copied blocking: a caller may
        # refill a pinned buffer straight after the call.
        cuda = torch.device("cuda")
        for _ in range(20):
            src = torch.rand(64, 3).pin_memory()
            expected = src.clone()
            torch.cuda._sleep(_SLEEP_CYCLES)
            out = _to_device_nonblocking(src, cuda)
            src.fill_(-1.0)
            torch.cuda.synchronize()
            assert torch.equal(out.cpu(), expected)

    @pytest.mark.uses_accelerator
    @requires_cuda
    @pytest.mark.parametrize("dst_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_cast_bits_equal_blocking_copy_including_nan_payloads(self, dst_dtype) -> None:
        # Signalling and quiet NaNs with payloads, infinities, subnormals and ordinary values in float64 and float32.
        bits64 = torch.tensor(
            [0x7FF0000000000001, 0x7FF8000000001234, -0x7FFFF00000000, 0x7FF0000000000000, 1, 0x3FF0000000000001],
            dtype=torch.int64,
        )
        bits32 = torch.tensor([0x7F800001, 0x7FC01234, -0x3F00001, 0x7F800000, 1, 0x3F800001], dtype=torch.int32)
        for src in (bits64.view(torch.float64), bits32.view(torch.float32)):
            if src.dtype == dst_dtype:
                continue
            out = _to_device_nonblocking(src, torch.device("cuda"), dst_dtype).cpu()
            expected = src.to("cuda", dst_dtype).cpu()
            assert torch.equal(
                out.view(torch.int16 if dst_dtype != torch.float32 else torch.int32),
                expected.view(torch.int16 if dst_dtype != torch.float32 else torch.int32),
            )

    @pytest.mark.uses_accelerator
    @requires_cuda
    def test_cuda_to_cpu_is_blocking(self) -> None:
        x = torch.rand(256, 256)
        x_cuda = x.cuda()
        torch.cuda.synchronize()
        torch.cuda._sleep(_SLEEP_CYCLES)
        y = x_cuda * 2.0  # queued behind the sleep
        out = _to_device_nonblocking(y, torch.device("cpu"))
        # No synchronize: a non-blocking device-to-host copy could be read before it lands.
        assert torch.equal(out, x * 2.0)
        # A non-blocking device-to-host copy does not synchronize, and the host could read it too early.
        try:
            torch.cuda.set_sync_debug_mode("error")
            with pytest.raises(RuntimeError, match="synchronizing"):
                _to_device_nonblocking(y, torch.device("cpu"))
        finally:
            torch.cuda.set_sync_debug_mode(0)


class TestInverseWithoutErrorCheck(BaseTester):
    @pytest.mark.parametrize("n", [3, 4])
    def test_inverse_without_error_check_is_identical(self, n, device, dtype) -> None:
        # Well conditioned: the identity plus a small random perturbation.
        a = torch.eye(n, device=device, dtype=dtype) + 0.1 * torch.randn(8, n, n, device=device, dtype=dtype)
        expected = _torch_inverse_cast(a)
        if device.type == "cuda":
            torch.cuda.synchronize()
            try:
                torch.cuda.set_sync_debug_mode("error")
                actual = _torch_inverse_cast(a, check_errors=False)
            finally:
                torch.cuda.set_sync_debug_mode(0)
        else:
            actual = _torch_inverse_cast(a, check_errors=False)
        assert torch.equal(actual, expected)

    def test_singular_still_raises_with_error_check(self, device, dtype) -> None:
        with pytest.raises(RuntimeError):
            _torch_inverse_cast(torch.zeros(1, 3, 3, device=device, dtype=dtype))


class TestConstantTensorUnderAutocast(BaseTester):
    @pytest.mark.parametrize("autocast_dtype", [torch.float16, torch.bfloat16])
    def test_dtype_and_values_ignore_autocast(self, autocast_dtype, device, dtype) -> None:
        # A literal keeps the requested dtype in an autocast region of another precision, as torch.tensor does.
        data = [[0.299, 0.0, -1.0], [0.0, 0.587, 1.0 / 3.0]]
        expected = torch.tensor(data, device=device, dtype=dtype)
        with torch.autocast(device.type, dtype=autocast_dtype):
            actual = core_ops._constant_tensor(data, device=device, dtype=dtype)
        assert actual.dtype == dtype
        assert torch.equal(actual, expected)


def test_constant_tensor_import_paths() -> None:
    assert augmentation_helpers._constant_tensor is core_ops._constant_tensor
    assert augmentation_helpers._flatten_constant is core_ops._flatten_constant


class TestDeviceLiteral(BaseTester):
    def test_float16_out_of_range_matches_torch_tensor(self, device) -> None:
        # torch.tensor rounds a finite literal beyond the float16 range to 65504 or to inf; torch.full raises on CUDA.
        data = [[65505.0, 70000.0, -1.0e6], [1.0, 0.1, float("inf")]]
        expected = torch.tensor(data, device=device, dtype=torch.float16)
        assert torch.equal(core_ops._device_literal(data, device=device, dtype=torch.float16), expected)
        assert torch.equal(
            core_ops._device_literal(65505.0, device=device, dtype=torch.float16),
            torch.tensor(65505.0, device=device, dtype=torch.float16),
        )


class TestCopiedLiteral(BaseTester):
    # Distinct values that round differently in float16 and bfloat16, as a pyramid's level table has.
    _DATA = [[-1.0 + 1.0 / 97.0, 1.0 / 3.0, 65.0 / 773.0], [0.1, -0.0, 2.0**-11 + 1.0]]

    def test_values_equal_torch_tensor(self, device, dtype) -> None:
        expected = torch.tensor(self._DATA, device=device, dtype=dtype)
        out = core_ops._copied_literal(self._DATA, device=device, dtype=dtype)
        assert out.device == expected.device
        assert out.dtype == dtype
        assert torch.equal(out, expected)

    def test_ignores_the_ambient_default_device(self, device, dtype) -> None:
        # The literal is built on the host. Under a default device it was built there instead: with "cuda" that waits
        # for the queued kernels, and a meta tensor has no data to copy.
        expected = torch.tensor(self._DATA, device=device, dtype=dtype)
        with torch.device("meta"):
            out = core_ops._copied_literal(self._DATA, device=device, dtype=dtype)
        assert out.device == expected.device
        assert torch.equal(out, expected)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_graph_capture_keeps_a_device_literal(self, device, dtype) -> None:
        # Captured, the literal stays torch.tensor(..., device=device): a host tensor moved inside the graph is no graph
        # constant to Inductor, which made compiled CUDA extract_patches_from_pyramid 1.2-1.6x slower.
        graphs = []

        def backend(gm, example_inputs):
            graphs.append(gm.graph)
            return gm.forward

        def fn(x):
            return x + core_ops._copied_literal(self._DATA, device=x.device, dtype=x.dtype)

        x = torch.zeros(2, 3, device=device, dtype=dtype)
        torch._dynamo.reset()
        out = torch.compile(fn, backend=backend, fullgraph=True)(x)
        assert torch.equal(out, torch.tensor(self._DATA, device=device, dtype=dtype))
        (graph,) = graphs
        targets = [node.target for node in graph.nodes if node.op in ("call_function", "call_method")]
        assert torch.tensor in targets
        assert "to" not in targets

    @pytest.mark.uses_accelerator
    @requires_cuda
    @pytest.mark.parametrize("default_device", ["cpu", "cuda"])
    def test_cuda_eager_does_not_sync(self, default_device) -> None:
        torch.cuda.synchronize()
        try:
            torch.cuda.set_sync_debug_mode("error")
            for dtype in (torch.float32, torch.float16, torch.float64):
                with torch.device(default_device):
                    core_ops._copied_literal(self._DATA, device=torch.device("cuda"), dtype=dtype)
        finally:
            torch.cuda.set_sync_debug_mode(0)

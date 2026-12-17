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
import tempfile

import numpy as np
import pytest
import torch

from kornia.augmentation import LongestMaxSize, SmallestMaxSize
from kornia.core._compat import torch_version_lt
from kornia.geometry.transform import Resize

# Every test in this module must stay device-free: the mark deselects the whole file on non-CPU devices.
pytestmark = pytest.mark.device_agnostic

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

if torch_version_lt(2, 5, 0):
    # Same floor as ``tests/onnx/test_export_coverage.py``: ``dynamo=True`` reaches the current
    # exporter from torch 2.5 (no such keyword on 2.1-2.3, the retired ``dynamo_export`` on 2.4).
    # These tests used to carry ``dynamo`` in their names, which the conftest deselects whenever
    # ``KORNIA_TEST_OPTIMIZER`` is unset, so no CI job ever collected them; they are named for
    # what they check instead.
    pytest.skip("the dynamo ONNX exporter needs torch >= 2.5", allow_module_level=True)


def test_resize_export_upscale():
    """Test upscaling with dynamo."""
    model = Resize((128, 128))
    model.eval()
    x = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        torch_out = model(x)

    fd, temp_path = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)

    try:
        torch.onnx.export(model, x, temp_path, dynamo=True, opset_version=18)

        ort_session = ort.InferenceSession(temp_path)
        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name

        binding = ort_session.io_binding()
        binding.bind_cpu_input(input_name, x.numpy())
        binding.bind_output(output_name)
        ort_session.run_with_iobinding(binding)
        ort_out = binding.copy_outputs_to_cpu()[0]

        np.testing.assert_allclose(torch_out.numpy(), ort_out, rtol=1e-4, atol=1e-4)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def test_resize_export_downscale():
    """Test downscaling with dynamo."""
    model = Resize((16, 16))
    model.eval()
    x = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        torch_out = model(x)

    fd, temp_path = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)

    try:
        torch.onnx.export(model, x, temp_path, dynamo=True, opset_version=18)

        ort_session = ort.InferenceSession(temp_path)
        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name

        binding = ort_session.io_binding()
        binding.bind_cpu_input(input_name, x.numpy())
        binding.bind_output(output_name)
        ort_session.run_with_iobinding(binding)
        ort_out = binding.copy_outputs_to_cpu()[0]

        np.testing.assert_allclose(torch_out.numpy(), ort_out, rtol=1e-4, atol=1e-4)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def test_resize_export_nearest():
    """Test nearest neighbor interpolation with dynamo."""
    model = Resize((32, 32), interpolation="nearest")
    model.eval()
    x = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        torch_out = model(x)

    fd, temp_path = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)

    try:
        torch.onnx.export(model, x, temp_path, dynamo=True, opset_version=18)

        ort_session = ort.InferenceSession(temp_path)
        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name

        binding = ort_session.io_binding()
        binding.bind_cpu_input(input_name, x.numpy())
        binding.bind_output(output_name)
        ort_session.run_with_iobinding(binding)
        ort_out = binding.copy_outputs_to_cpu()[0]

        np.testing.assert_allclose(torch_out.numpy(), ort_out, rtol=1e-4, atol=1e-4)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.skipif(torch_version_lt(2, 8, 0), reason="export resolves min/max of symbolic sizes statically before 2.8")
@pytest.mark.parametrize(
    "make",
    [lambda: Resize(16), lambda: Resize(16, side="long"), lambda: SmallestMaxSize(16), lambda: LongestMaxSize(16)],
    ids=["short", "long", "SmallestMaxSize", "LongestMaxSize"],
)
def test_resize_export_integer_size_dynamic_height_width(make):
    """One model sizes every input from its own shape.

    The exporter drops the guards of ``torch.export``, so a size that depended on the example's orientation would give
    a wrong shape for the portrait input and no error.
    """
    model = make().eval()
    dims = {2: torch.export.Dim("h", min=8, max=128), 3: torch.export.Dim("w", min=8, max=128)}
    program = torch.onnx.export(model, (torch.rand(1, 3, 24, 40),), dynamo=True, dynamic_shapes=(dims,), verbose=False)
    session = ort.InferenceSession(program.model_proto.SerializeToString(), providers=["CPUExecutionProvider"])
    for height, width in [(24, 40), (40, 24), (21, 21)]:
        x = torch.rand(1, 3, height, width)
        (out,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
        expected = model(x).numpy()
        assert out.shape == expected.shape
        np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-4)

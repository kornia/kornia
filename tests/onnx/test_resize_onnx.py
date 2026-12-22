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
from kornia.augmentation import Resize as AugmentationResize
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


@pytest.mark.skipif(torch_version_lt(2, 8, 0), reason="dynamic integer resize needs torch >= 2.8")
@pytest.mark.parametrize("example_h,interpolation", [(8, "bilinear"), (8, "nearest-exact"), (24, "bilinear")])
def test_resize_export_empty_and_nonempty_outputs(example_h, interpolation):
    # 4 * 8 // 40 == 0. Capturing only the empty branch expands zeros for later nonempty outputs.
    # Capturing only interpolation with a 24x40 example asks ONNX Resize for a zero extent on 8x40.
    model = Resize(4, side="long", interpolation=interpolation).eval()
    dims = {2: torch.export.Dim("h", min=8, max=128), 3: torch.export.Dim("w", min=8, max=128)}
    example = torch.ones(1, 3, example_h, 40)
    program = torch.onnx.export(model, (example,), dynamo=True, dynamic_shapes=(dims,), verbose=False)
    session = ort.InferenceSession(program.model_proto.SerializeToString(), providers=["CPUExecutionProvider"])
    cases = [(24, 40, (2, 4)), (40, 24, (4, 2)), (10, 32, (1, 4)), (8, 40, (0, 4)), (40, 8, (4, 0))]
    for height, width, expected in cases:
        x = np.ones((1, 3, height, width), dtype=np.float32)
        (out,) = session.run(None, {session.get_inputs()[0].name: x})
        # Both interpolation modes preserve a constant image.
        np.testing.assert_array_equal(out, np.ones((1, 3, *expected), dtype=np.float32))

    # Each output row samples the midpoint of 12 input rows. Check the sampling grid as well as the shape.
    ramp = np.broadcast_to(np.arange(24, dtype=np.float32)[:, None], (1, 3, 24, 40))
    (out,) = session.run(None, {session.get_inputs()[0].name: ramp})
    rows = [5.5, 17.5] if interpolation == "bilinear" else [6, 18]
    np.testing.assert_allclose(out, np.broadcast_to(np.array(rows)[:, None], (1, 3, 2, 4)))


@pytest.mark.skipif(torch_version_lt(2, 8, 0), reason="dynamic integer resize needs torch >= 2.8")
@pytest.mark.parametrize("resize_cls", [Resize, AugmentationResize], ids=["geometry", "augmentation"])
@pytest.mark.parametrize("auto", [False, True], ids=["bounded", "auto"])
def test_resize_export_antialias_rejects_dynamic_spatial_size(resize_cls, auto):
    # Upscaling 10x14 skips the blur. On torch 2.8 and 2.9 the resulting graph also accepted an 80x100
    # checkerboard and returned 0 at the top left instead of the downscaled, blurred value of about 0.5.
    model = resize_cls(16, antialias=True).eval()
    dim = torch.export.Dim
    dims = {2: dim.AUTO, 3: dim.AUTO} if auto else {2: dim("h", min=8, max=128), 3: dim("w", min=8, max=128)}
    with pytest.raises(torch.onnx.OnnxExporterError, match="antialias"):
        torch.onnx.export(model, (torch.zeros(1, 3, 10, 14),), dynamo=True, dynamic_shapes=(dims,), verbose=False)


@pytest.mark.skipif(torch_version_lt(2, 8, 0), reason="dynamic integer resize needs torch >= 2.8")
@pytest.mark.parametrize("resize_cls", [Resize, AugmentationResize], ids=["geometry", "augmentation"])
@pytest.mark.parametrize("height,width", [(10, 14), (80, 100)])
def test_resize_export_antialias_fixed_spatial_size(resize_cls, height, width):
    model = resize_cls(16, antialias=True).eval()
    checkerboard = (torch.arange(height)[:, None] + torch.arange(width)[None, :]) % 2
    x = checkerboard.float()[None, None]
    program = torch.onnx.export(model, (x,), dynamo=True, verbose=False)
    session = ort.InferenceSession(program.model_proto.SerializeToString(), providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    np.testing.assert_allclose(out, model(x).numpy(), rtol=1e-4, atol=1e-4)
    if height == 80:
        # A factor of five samples only black or white without the blur. The Gaussian mixes both equally
        # to within 0.001 (sigma 2, weights exp(-i**2 / 8) for i in -4..4, normalized on each axis).
        np.testing.assert_allclose(out[0, 0, 0, 0], 0.5, atol=1e-3)

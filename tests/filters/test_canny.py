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

import importlib
import io
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from kornia.color import rgb_to_grayscale
from kornia.core._compat import torch_version_ge
from kornia.core.exceptions import ImageError
from kornia.filters import Canny, canny, gaussian_blur2d, sobel, spatial_gradient

from testing.base import BaseTester, dynamo_is_available, supports_reflect_padding, supports_replicate_padding

# Run in a fresh interpreter, since a faulting read kills it. Record the dtypes the compiled branch of canny passes
# to _hysteresis_step. A 32 x 1 x 256 x 256 edge mask of that dtype then starts right after (start) or ends right
# before (end) a PROT_NONE page, and the compiled step must read neither page.
_GUARDED_HYSTERESIS_STEP = """
import ctypes, importlib, mmap, sys, warnings
from unittest.mock import patch
warnings.filterwarnings("ignore")
import torch
module = importlib.import_module("kornia.filters.canny")
step, seen = module._hysteresis_step, set()
module._hysteresis_step = lambda strong, low: seen.add((strong.dtype, low.dtype)) or step(strong, low)
with patch.object(module, "is_compiling", return_value=True):
    module.canny(torch.rand(1, 1, 16, 16, generator=torch.Generator().manual_seed(0)))
module._hysteresis_step = step
((dtype, low_dtype),) = seen
shape, n, page = (32, 1, 256, 256), 32 * 256 * 256, mmap.PAGESIZE
pages = -(-n // page)
buffer = mmap.mmap(-1, page * (pages + 2), prot=mmap.PROT_READ | mmap.PROT_WRITE)
base = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
libc = ctypes.CDLL(None)
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
assert libc.mprotect(base, page, 0) == 0 and libc.mprotect(base + page * (pages + 1), page, 0) == 0
address = base + page if sys.argv[1] == "start" else base + page * (pages + 1) - n
strong = torch.frombuffer((ctypes.c_char * n).from_address(address), dtype=torch.uint8).view(dtype).view(shape)
generator = torch.Generator().manual_seed(0)
low = torch.rand(shape, generator=generator) > 0.5
strong.copy_((torch.rand(shape, generator=generator) > 0.9) & low)
low = low.to(low_dtype)
expected = step(strong.clone(), low)
print("equal" if torch.equal(torch.compile(step)(strong, low), expected) else "differs")
"""


class TestCanny(BaseTester):
    def test_exception(self, device, dtype):
        from kornia.core.exceptions import BaseError, ShapeError, TypeCheckError

        with pytest.raises(BaseError) as errinfo:
            Canny(0.3, 0.2)
        assert "low_threshold should be smaller than or equal to the high_threshold" in str(errinfo.value)

        with pytest.raises(BaseError) as errinfo:
            Canny(-2, 0.3)
        assert "Invalid low threshold." in str(errinfo.value)

        with pytest.raises(BaseError) as errinfo:
            Canny(0, 3)
        assert "Invalid low threshold." in str(errinfo.value)

        with pytest.raises(TypeCheckError) as errinfo:
            canny(1)
        assert "Type mismatch: expected Tensor" in str(errinfo.value)

        inp = torch.zeros(3, 4, 4, device=device, dtype=dtype)
        with pytest.raises(ShapeError) as errinfo:
            canny(inp)
        assert "Shape dimension mismatch" in str(errinfo.value) or "Expected shape" in str(errinfo.value)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_noncontiguous(self, batch_size, device, dtype):
        inp = torch.rand(batch_size, 3, 5, 5, device=device, dtype=dtype).expand(batch_size, -1, -1, -1)

        magnitude, edges = canny(inp)

        assert magnitude.is_contiguous()
        assert edges.is_contiguous()

    def test_magnitude(self, device, dtype):
        inp = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0, 0.0],
                        [0.0, 1.0, 1.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_magnitude = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.2458, 0.9672, 1.2458, 0.0],
                        [0.0, 0.9672, 0.0, 0.9672, 0.0],
                        [0.0, 1.2458, 0.9672, 1.2458, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_edges = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 1.0, 1.0, 0.0],
                        [0.0, 1.0, 0.0, 1.0, 0.0],
                        [0.0, 1.0, 1.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        magnitude, edges = canny(inp)
        if dtype in (torch.float16, torch.bfloat16):
            # Magnitude literals describe unquantized inputs; the edge mask is checked independently below.
            expected_magnitude = canny(inp.to(device="cpu", dtype=torch.float64))[0].to(device=device, dtype=dtype)

        if dtype in (torch.float16, torch.bfloat16):
            self.assert_close(magnitude, expected_magnitude)
        else:
            self.assert_close(magnitude, expected_magnitude, atol=1e-4, rtol=1e-4)
        self.assert_close(edges, expected_edges, atol=1e-4, rtol=1e-4)

    def test_magnitude_hyst(self, device, dtype):
        inp = torch.tensor(
            [
                [
                    [
                        [0.5, 0.4, 0.5, 0.45, 0.1],
                        [0.3, 0.2, 0.3, 0.0, 0.3],
                        [0.5, 1.0, 1.0, 0.6, 0.75],
                        [0.2, 0.4, 0.6, 0.0, 0.5],
                        [0.1, 0.35, 0.35, 0.26, 0.1],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_magnitude = torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.4858, 0.5594, 0.6878, 0.6977, 0.5602],
                        [0.1129, 0.0000, 0.0000, 0.4531, 0.0000],
                        [0.6115, 0.5859, 0.6110, 0.6766, 0.5160],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_edges = torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
                        [1.0000, 0.0000, 0.0000, 1.0000, 0.0000],
                        [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        magnitude, edges = canny(inp, hysteresis=True)
        if dtype in (torch.float16, torch.bfloat16):
            # Magnitude literals describe unquantized inputs; the edge mask is checked independently below.
            expected_magnitude = canny(inp.to(device="cpu", dtype=torch.float64), hysteresis=True)[0].to(
                device=device, dtype=dtype
            )

        if dtype in (torch.float16, torch.bfloat16):
            self.assert_close(magnitude, expected_magnitude)
        else:
            self.assert_close(magnitude, expected_magnitude, atol=1e-4, rtol=1e-4)
        self.assert_close(edges, expected_edges, atol=1e-4, rtol=1e-4)

    def test_magnitude_hyst_false(self, device, dtype):
        inp = torch.tensor(
            [
                [
                    [
                        [0.5, 0.4, 0.5, 0.45, 0.1],
                        [0.3, 0.2, 0.3, 0.0, 0.3],
                        [0.5, 1.0, 1.0, 0.6, 0.75],
                        [0.2, 0.4, 0.6, 0.0, 0.5],
                        [0.1, 0.35, 0.35, 0.26, 0.1],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_magnitude = torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.4858, 0.5594, 0.6878, 0.6977, 0.5602],
                        [0.1129, 0.0000, 0.0000, 0.4531, 0.0000],
                        [0.6115, 0.5859, 0.6110, 0.6766, 0.5160],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_edges = torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
                        [0.5000, 0.0000, 0.0000, 1.0000, 0.0000],
                        [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        magnitude, edges = canny(inp, hysteresis=False)
        if dtype in (torch.float16, torch.bfloat16):
            # Magnitude literals describe unquantized inputs; the edge mask is checked independently below.
            expected_magnitude = canny(inp.to(device="cpu", dtype=torch.float64), hysteresis=False)[0].to(
                device=device, dtype=dtype
            )

        if dtype in (torch.float16, torch.bfloat16):
            self.assert_close(magnitude, expected_magnitude)
        else:
            self.assert_close(magnitude, expected_magnitude, atol=1e-4, rtol=1e-4)
        self.assert_close(edges, expected_edges, atol=1e-4, rtol=1e-4)

    def test_magnitude_threshold(self, device, dtype):
        inp = torch.tensor(
            [
                [
                    [
                        [0.5, 0.4, 0.5, 0.45, 0.1],
                        [0.3, 0.2, 0.3, 0.0, 0.3],
                        [0.5, 1.0, 1.0, 0.6, 0.75],
                        [0.2, 0.4, 0.6, 0.0, 0.5],
                        [0.1, 0.35, 0.35, 0.26, 0.1],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_magnitude = torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.4858, 0.5594, 0.6878, 0.6977, 0.5602],
                        [0.1129, 0.0000, 0.0000, 0.4531, 0.0000],
                        [0.6115, 0.5859, 0.6110, 0.6766, 0.5160],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        expected_edges = torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        magnitude, edges = canny(inp, low_threshold=0.3, high_threshold=0.9)
        if dtype in (torch.float16, torch.bfloat16):
            # Magnitude literals describe unquantized inputs; the edge mask is checked independently below.
            expected_magnitude = canny(
                inp.to(device="cpu", dtype=torch.float64), low_threshold=0.3, high_threshold=0.9
            )[0].to(device=device, dtype=dtype)

        if dtype in (torch.float16, torch.bfloat16):
            self.assert_close(magnitude, expected_magnitude)
        else:
            self.assert_close(magnitude, expected_magnitude, atol=1e-4, rtol=1e-4)
        self.assert_close(edges, expected_edges, atol=1e-4, rtol=1e-4)

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 1, 1, 3, 4
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(canny, img)

    @pytest.mark.parametrize("hysteresis", [False, True])
    def test_module(self, hysteresis, device, dtype):
        # non-default arguments on a random image, so that the module dropping any of them changes the output
        torch.manual_seed(0)
        img = torch.rand(2, 3, 9, 11).to(device=device, dtype=dtype)
        # thresholds between quartiles of this image's magnitudes, which the defaults 0.1 and 0.2 sit below
        params = (0.3, 0.5, (3, 5), (1.5, 0.7), hysteresis)
        expected_magnitude, expected_edges = canny(img, *params)
        actual_magnitude, actual_edges = Canny(*params)(img)
        self.assert_close(actual_magnitude, expected_magnitude)
        self.assert_close(actual_edges, expected_edges)

    @pytest.mark.parametrize("kernel_size", [5, (5, 7)])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_dynamo(self, batch_size, kernel_size, device, dtype, torch_optimizer):
        data = torch.rand(batch_size, 3, 10, 10, device=device, dtype=dtype)
        op = Canny(kernel_size=kernel_size)
        op_optimized = torch_optimizer(op)

        expected_magnitude, expected_edges = op(data)
        actual_magnitude, actual_edges = op_optimized(data)

        self.assert_close(actual_magnitude, expected_magnitude)
        self.assert_close(actual_edges, expected_edges)

    @pytest.mark.applies_to(
        when=lambda p: not (p["dtype_name"] in ("float16", "bfloat16") and p["image"] == "random"),
        reason="the compiled graph computes in float32 and rounds once, so near-ties may resolve differently",
    )
    @pytest.mark.parametrize("hysteresis", [False, True])
    @pytest.mark.parametrize("image", ["random", "rectangle"])
    def test_dynamo_on_edges(self, image, hysteresis, device, dtype, torch_optimizer):
        self._require_padding(device, dtype)
        # test_dynamo's constant image has no edge. A random image, blurred, has no exact tie; a rectangle with an inner
        # step, unblurred, has exact ties that compiled and eager arithmetic resolve alike, in every dtype. Both
        # exercise the suppression and the hysteresis in the compiled graph
        if image == "random":
            generator = torch.Generator().manual_seed(0)
            img = torch.rand(1, 3, 40, 48, generator=generator).to(device=device, dtype=dtype)
            op = Canny(hysteresis=hysteresis)
        else:
            img = torch.zeros(1, 3, 40, 48, device=device, dtype=dtype)
            img[..., 8:32, 10:38] = 1.0
            img[..., 16:24, 18:30] = 0.5
            op = Canny(kernel_size=1, hysteresis=hysteresis)
        expected_magnitude, expected_edges = op(img)
        actual_magnitude, actual_edges = torch_optimizer(op)(img)
        assert expected_edges.sum().item() > 0
        self.assert_close(actual_edges, expected_edges)
        self.assert_close(actual_magnitude, expected_magnitude)

    def test_dynamo_hysteresis_adds_no_graph(self, device, dtype, torch_optimizer):
        # The compiled loop stays inline in canny. Its condition breaks the graph, and a break inside a called
        # helper splits canny's frame once more: a fourth graph, ~15% slower compiled on a 256 x 256 CPU image.
        from torch._dynamo.testing import CompileCounter

        self._require_padding(device, dtype)
        counter = CompileCounter()
        compiled = torch_optimizer(Canny(), backend=counter)
        img = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dtype)
        self.assert_close(compiled(img)[1], Canny()(img)[1])
        assert counter.frame_count <= 3

    def test_dynamo_hysteresis_keeps_the_suppression_compiled(self, device, dtype, torch_optimizer):
        # A graph break inside the body of the hysteresis loop makes Dynamo skip canny's frame and run all of canny
        # eagerly (only its callees compile); a break on the loop condition keeps the suppression in a graph.
        self._require_padding(device, dtype)
        targets = []

        def recording_backend(gm, example_inputs):
            targets.extend(str(node.target) for node in gm.graph.nodes if node.op == "call_function")
            return gm.forward

        compiled = torch_optimizer(Canny(), backend=recording_backend)
        img = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dtype)
        self.assert_close(compiled(img)[1], Canny()(img)[1])
        assert any("atan2" in target for target in targets)

    @pytest.mark.applies_to(
        devices=("cpu",),
        dtypes=("float32",),
        when=lambda p: p["optimizer_backend"] == "inductor",
        reason="Inductor's CPU code reads the boolean edge mask; one fresh-process compile, dtype-independent",
    )
    @pytest.mark.skipif(sys.platform == "win32", reason="places the input against mprotect guard pages (POSIX)")
    @pytest.mark.parametrize("side", ["start", "end"])
    def test_dynamo_hysteresis_reads_inside_the_image(self, side, device, dtype, optimizer_backend):
        # A read past either end of the edge mask faults on the PROT_NONE page beside it, instead of depending on what
        # the allocator placed there. A bool mask fails here (SIGBUS, torch 2.14.0): canny's loop must hand over uint8.
        root = Path(importlib.import_module("kornia.filters.canny").__file__).resolve().parents[2]
        result = subprocess.run(  # noqa: S603 - this interpreter and a literal program; no shell or external input.
            [sys.executable, "-c", _GUARDED_HYSTERESIS_STEP, side],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert result.returncode == 0, f"exit {result.returncode}: {result.stderr[-2000:]}"
        assert result.stdout.strip() == "equal", result.stdout

    @staticmethod
    def _require_padding(device, dtype):
        # gaussian_blur2d pads by reflection and spatial_gradient by replication, even with kernel_size=1
        if not (supports_reflect_padding(device, dtype) and supports_replicate_padding(device, dtype)):
            pytest.skip("torch has no reflect or replicate padding kernel for this device and dtype")

    @staticmethod
    def _ramped_step(device, dtype):
        # 0 | 0.6 | 1 across x = 6..8 of a 9x14 image; with no blur the raw Sobel |gx| is 2.4, 4, 1.6 at x = 6, 7, 8,
        # so the ridge at x = 7 is a strict maximum
        img = torch.zeros(1, 1, 9, 14, device=device, dtype=dtype)
        img[..., 7] = 0.6
        img[..., 8:] = 1.0
        return img

    @staticmethod
    def _diagonal_lines(device):
        # u = x + y on a 12x17 grid: the lines u = const run at 45 degrees and the gradient across them along (1, 1)
        ys, xs = torch.meshgrid(torch.arange(12, device=device), torch.arange(17, device=device), indexing="ij")
        return xs + ys

    def test_square_without_blur_matches_opencv(self, device, dtype):
        self._require_padding(device, dtype)
        # a 10x10 square at rows and columns 10..19 of a 40x40 image, no blur: every side is a two-level step whose
        # tied pair keeps its left or upper pixel, outside the square on the left and top, inside on the right and
        # bottom. The suppression compares magnitudes exactly, so no rounding decides a tie. OpenCV 5.0.0 gives the same
        # map: cv2.Canny((255 * img).astype(np.uint8), 25.5, 51, L2gradient=True)
        img = torch.zeros(1, 1, 40, 40, device=device, dtype=dtype)
        img[..., 10:20, 10:20] = 1.0
        expected = torch.zeros_like(img)
        expected[..., 9, 11:19] = 1.0  # top
        expected[..., 19, 10:20] = 1.0  # bottom
        expected[..., 11:19, 9] = 1.0  # left
        expected[..., 10:19, 19] = 1.0  # right
        expected[..., 10, 10] = 1.0  # top-left corner
        _, edges = canny(img, kernel_size=1)
        self.assert_close(edges, expected)

    def test_square_contour_is_closed(self, device, dtype):
        self._require_padding(device, dtype)
        # a 10x10 square at rows and columns 25..34 of a 100x100 image, default arguments: after the 5x5 blur the two
        # pixels across each side tie in exact arithmetic and rounding decides which one is larger. Exactly one of the
        # pair survives either way, so every row and column along a side holds one edge pixel on each side of the square
        img = torch.zeros(1, 1, 100, 100, device=device, dtype=dtype)
        img[..., 25:35, 25:35] = 1.0
        _, edges = canny(img)
        on = edges[0, 0] > 0
        for k in range(27, 33):
            for line in (on[k], on[:, k]):
                assert line[23:27].sum().item() == 1
                assert line[33:37].sum().item() == 1
                assert line.sum().item() == 2

    @pytest.mark.parametrize("mirror", [False, True])
    def test_two_level_diagonal_step_is_one_pixel_wide_along_the_gradient(self, mirror, device, dtype):
        self._require_padding(device, dtype)
        # guard: holds on main too; fails if the diagonal neighbours are taken along another direction
        # 0 | 1 across x + y = 12.5 of a 12x17 image, no blur: the raw Sobel components are 1, 3, 3, 1 on the lines
        # x + y = 11..14. The tied lines 12 and 13 are 4-neighbours across the gradient, not neighbours along it; along
        # (1, 1) each pixel is compared with the lines two steps away, so both survive, as in OpenCV, and every line
        # along the gradient crosses the edge once. Mirrored in x, the same holds along (-1, 1)
        u = self._diagonal_lines(device)
        img = (u >= 13).to(dtype)[None, None]
        expected = ((u == 12) | (u == 13)).to(dtype)[None, None]
        if mirror:
            img, expected = img.flip(-1), expected.flip(-1)
        _, edges = canny(img, kernel_size=1)
        # rows 1..10: the replicated top and bottom borders change the gradient on rows 0 and 11
        self.assert_close(edges[..., 1:-1, :], expected[..., 1:-1, :])

    @pytest.mark.parametrize("mirror", [False, True])
    def test_diagonal_tie_keeps_the_pixel_between(self, mirror, device, dtype):
        self._require_padding(device, dtype)
        # guard: holds on main too; fails if a diagonal comparison accepts a tie
        # 0 | 0.5 | 1 on x + y < 13, = 13, > 13, no blur: the raw Sobel components are 2, 3, 2 on the lines 12, 13, 14,
        # so the lines 12 and 14 tie as neighbours along the (1, 1) gradient. Along a diagonal both comparisons stay
        # strict, as in OpenCV: the tie keeps neither, and the line 13 between them carries a one-pixel-wide edge
        u = self._diagonal_lines(device)
        img = torch.where(u < 13, 0.0, torch.where(u == 13, 0.5, 1.0)).to(dtype)[None, None]
        expected = (u == 13).to(dtype)[None, None]
        if mirror:
            img, expected = img.flip(-1), expected.flip(-1)
        _, edges = canny(img, kernel_size=1)
        self.assert_close(edges[..., 1:-1, :], expected[..., 1:-1, :])

    @pytest.mark.parametrize("transpose", [False, True])
    def test_ridge_without_tie_keeps_its_maximum(self, transpose, device, dtype):
        self._require_padding(device, dtype)
        # guard: holds on main too; fails if the suppression reads a zero border instead of a flat one
        # the strict maximum at x = 7 is the edge; the flat regions have no gradient and are never edges, also at the
        # image border
        img = self._ramped_step(device, dtype)
        expected = torch.zeros_like(img)
        expected[..., 7] = 1.0
        if transpose:
            img, expected = img.transpose(-1, -2), expected.transpose(-1, -2)
        magnitude, edges = canny(img, kernel_size=1)
        self.assert_close(edges, expected)
        self.assert_close(magnitude, 4.0 * expected)

    def test_flat_image_has_no_edges_at_any_threshold(self, device, dtype):
        self._require_padding(device, dtype)
        # guard: holds on main too; fails if the suppression reads a zero border instead of a flat one
        # a flat region has magnitude sqrt(eps) = 1e-3, above a threshold of 1e-4, but it ties with its neighbours and
        # with the image border, which has no gradient either, so no pixel of it is a maximum
        img = torch.full((1, 1, 9, 14), 0.3, device=device, dtype=dtype)
        magnitude, edges = canny(img, 1e-4, 2e-4, kernel_size=1)
        self.assert_close(magnitude, torch.zeros_like(img))
        self.assert_close(edges, torch.zeros_like(img))

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    def test_onnx_export_legacy_matches_eager(self, dtype):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        # the legacy exporter's atan2 is NaN at (0, 0); cast to an index, NaN gives 0 on arm64 but an out-of-range
        # value on x86-64, where GatherElements raises. The flat image and the step's flat columns have zero gradient,
        # and they must run and not be maxima, while the step keeps its left pixel
        step = torch.zeros(1, 1, 9, 14, dtype=dtype)
        step[..., 7:] = 1.0
        flat = torch.full_like(step, 0.3)
        model = Canny(kernel_size=1, hysteresis=False)
        buffer = io.BytesIO()
        export_kwargs: dict[str, Any] = {"input_names": ["input"], "opset_version": 17}
        if torch_version_ge(2, 5, 0):
            export_kwargs["dynamo"] = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, step, buffer, **export_kwargs)
        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        for img in (step, flat):
            magnitude, edges = (torch.from_numpy(out) for out in session.run(None, {"input": img.numpy()}))
            expected_magnitude, expected_edges = model(img)
            self.assert_close(magnitude, expected_magnitude)
            self.assert_close(edges, expected_edges)

    @staticmethod
    def _long_weak_chain(dtype):
        # A ramped step 0 | 0.6 h | h across x = 6..8, so the ridge is x = 7 alone with no tie, whose height h is
        # strong in the top three rows and weak below. The weak pixels join one per round: with kernel_size=1 and
        # thresholds 0.2 and 1.0 hysteresis needs 62 rounds and keeps the whole column x = 7 and nothing else. The
        # taper is geometric, not linear, so no two neighbours tie either, and noise of 1e-4 changes no edge.
        height = torch.full((64,), 0.1, dtype=dtype)
        height[:5] = torch.tensor([0.5, 0.36, 0.26, 0.19, 0.14], dtype=dtype)
        img = torch.zeros(1, 1, 64, 16, dtype=dtype)
        img[..., 7] = 0.6 * height
        img[..., 8:] = height[:, None]
        return img

    def test_long_weak_chains_in_a_batch(self, device, dtype):
        self._require_padding(device, dtype)
        # A seed at either end keeps the entire ridge. Repeating the last (weak) row gives the same
        # ridge without a seed, so the middle image must stay empty.
        chain = self._long_weak_chain(dtype).to(device)
        unseeded = chain[..., -1:, :].expand_as(chain)
        batch = torch.cat([chain, unseeded, chain.flip((-2, -1))])
        expected = torch.zeros_like(batch)
        expected[0, 0, :, 7] = 1
        expected[2, 0, :, 8] = 1
        _, edges = canny(batch, 0.2, 1.0, kernel_size=1)
        self.assert_close(edges, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("dense", [False, True])
    def test_hysteresis_connects_diagonals_without_wrapping(self, device, dense):
        # The diagonals meet in the centre. Neither the next image's top row nor the opposite
        # border of the last image is adjacent, even though their flattened indices touch.
        low = torch.zeros(3, 1, 65, 65, device=device, dtype=torch.uint8)
        diagonal = torch.eye(65, dtype=torch.uint8).to(device)
        low[0, 0] = diagonal | diagonal.flip(1)
        # A dense unseeded image exercises the longer local propagation budget.
        low[1, 0, : (65 if dense else 1)] = 1
        low[2, 0, :, 0] = low[2, 0, :, -1] = 1
        seeds = torch.zeros_like(low)
        seeds[0, 0, 0, 0] = seeds[2, 0, -1, 0] = 1
        expected = torch.zeros_like(low)
        expected[0] = low[0]
        expected[2, 0, :, 0] = 1
        module = importlib.import_module("kornia.filters.canny")
        self.assert_close(module._hysteresis_components(seeds, low), expected)

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    @pytest.mark.skipif(not dynamo_is_available(), reason="torch.export needs Dynamo on this torch/python pair")
    def test_torch_export_iterates_hysteresis_per_input(self, dtype):
        # Graph capture cannot branch on the data, so the hysteresis loop is a while_loop: a graph traced on one image
        # repeats until nothing changes on another. On a random image the loop stops after a few rounds; the chain
        # needs 62.
        model = Canny(0.2, 1.0, kernel_size=1).eval()
        chain = self._long_weak_chain(dtype)
        traced_on = torch.rand(chain.shape, dtype=dtype, generator=torch.Generator().manual_seed(0))
        exported = torch.export.export(model, (traced_on,)).module()
        for img in (chain, traced_on):
            magnitude, edges = exported(img)
            expected_magnitude, expected_edges = model(img)
            self.assert_close(magnitude, expected_magnitude)
            self.assert_close(edges, expected_edges, rtol=0, atol=0)
        edges = exported(chain)[1]
        assert edges[0, 0, :, 7].all()
        assert int(edges.sum()) == 64

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    @pytest.mark.skipif(not dynamo_is_available(), reason="torch.export needs Dynamo on this torch/python pair")
    @pytest.mark.skipif(not torch_version_ge(2, 11), reason="the dynamo exporter writes while_loop from torch 2.11")
    def test_onnx_export_iterates_hysteresis_per_input(self, dtype):
        pytest.importorskip("onnx")
        pytest.importorskip("onnxscript")
        ort = pytest.importorskip("onnxruntime")
        # The while_loop becomes an ONNX Loop, which runs until nothing changes for each input.
        model = Canny(0.2, 1.0, kernel_size=1).eval()
        chain = self._long_weak_chain(dtype)
        traced_on = torch.rand(chain.shape, dtype=dtype, generator=torch.Generator().manual_seed(0))
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, (traced_on,), dynamo=True, opset_version=18, verbose=False).save(buffer)
        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        for img in (chain, traced_on):
            magnitude, edges = (torch.from_numpy(out) for out in session.run(None, {name: img.numpy()}))
            expected_magnitude, expected_edges = model(img)
            self.assert_close(magnitude, expected_magnitude)
            self.assert_close(edges, expected_edges, rtol=0, atol=0)
        edges = torch.from_numpy(session.run(None, {name: chain.numpy()})[1])
        assert edges[0, 0, :, 7].all()
        assert int(edges.sum()) == 64

    @pytest.mark.applies_to(dtypes=("float32",), reason="the traced graph is checked once, in float32")
    @pytest.mark.device_agnostic
    @pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="PyTorch removed torch.jit.trace in 2.16")
    def test_jit_trace_iterates_hysteresis_per_input(self, dtype):
        model = Canny(0.2, 1.0, kernel_size=1).eval()
        chain = self._long_weak_chain(dtype)
        traced_on = torch.rand(chain.shape, dtype=dtype, generator=torch.Generator().manual_seed(0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            traced = torch.jit.trace(model, (traced_on,), check_trace=False)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning) and "hysteresis" in str(w.message)]
        assert "prim::Loop" in str(traced.inlined_graph)
        for img in (chain, traced_on):
            magnitude, edges = traced(img)
            expected_magnitude, expected_edges = model(img)
            self.assert_close(magnitude, expected_magnitude)
            self.assert_close(edges, expected_edges, rtol=0, atol=0)
        edges = traced(chain)[1]
        assert edges[0, 0, :, 7].all()
        assert int(edges.sum()) == 64
        buffer = io.BytesIO()  # the loop survives serialization
        torch.jit.save(traced, buffer)
        buffer.seek(0)
        assert int(torch.jit.load(buffer)(chain)[1].sum()) == 64

    @pytest.mark.device_agnostic
    def test_hysteresis_rejects_disabled_torchscript(self, monkeypatch):
        module = importlib.import_module("kornia.filters.canny")
        # PYTORCH_JIT=0 makes script return its input. Bypass the cached result of earlier traces.
        monkeypatch.setattr(torch.jit, "script", lambda fn: fn, raising=False)
        with pytest.raises(RuntimeError, match="TorchScript is disabled"):
            module._scripted_hysteresis_loop.__wrapped__()

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    def test_onnx_export_legacy_rejects_unscriptable_hysteresis(self, dtype, monkeypatch):
        pytest.importorskip("onnx")
        module = importlib.import_module("kornia.filters.canny")

        def cannot_script():
            raise RuntimeError("no TorchScript here")

        monkeypatch.setattr(module, "_scripted_hysteresis_loop", cannot_script)
        model = Canny(0.2, 1.0, kernel_size=1).eval()
        example = torch.rand(1, 1, 64, 16, dtype=dtype, generator=torch.Generator().manual_seed(0))
        buffer = io.BytesIO()
        with pytest.raises(RuntimeError, match=r"hysteresis.*dynamo=True"):
            torch.onnx.export(model, (example,), buffer, dynamo=False, opset_version=17)
        assert not buffer.getvalue()

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    def test_onnx_export_legacy_iterates_hysteresis_per_input(self, dtype):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        model = Canny(0.2, 1.0, kernel_size=1).eval()
        chain = self._long_weak_chain(dtype)
        traced_on = torch.rand(chain.shape, dtype=dtype, generator=torch.Generator().manual_seed(0))
        export_kwargs: dict[str, Any] = {"input_names": ["input"], "opset_version": 17}
        if torch_version_ge(2, 5, 0):
            export_kwargs["dynamo"] = False
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not hasattr(torch.jit, "script"):
                with pytest.raises(RuntimeError, match=r"hysteresis.*dynamo=True"):
                    torch.onnx.export(model, (traced_on,), buffer, **export_kwargs)
                return
            torch.onnx.export(model, (traced_on,), buffer, **export_kwargs)
        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        for img in (chain, traced_on):
            magnitude, edges = (torch.from_numpy(out) for out in session.run(None, {"input": img.numpy()}))
            expected_magnitude, expected_edges = model(img)
            self.assert_close(magnitude, expected_magnitude)
            self.assert_close(edges, expected_edges, rtol=0, atol=0)
        edges = torch.from_numpy(session.run(None, {"input": chain.numpy()})[1])
        assert edges[0, 0, :, 7].all()
        assert int(edges.sum()) == 64

    @pytest.mark.applies_to(dtypes=("float32",), reason="the traced graph is checked once, in float32")
    @pytest.mark.device_agnostic
    @pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="PyTorch removed torch.jit.trace in 2.16")
    def test_jit_trace_warns_when_the_loop_cannot_be_scripted(self, dtype, monkeypatch):
        canny_module = importlib.import_module("kornia.filters.canny")  # kornia.filters.canny is the function

        def cannot_script():
            raise RuntimeError("no TorchScript here")

        monkeypatch.setattr(canny_module, "_scripted_hysteresis_loop", cannot_script)
        model = Canny(0.2, 1.0, kernel_size=1).eval()
        chain = self._long_weak_chain(dtype)
        traced_on = torch.rand(chain.shape, dtype=dtype, generator=torch.Generator().manual_seed(0))
        with pytest.warns(RuntimeWarning, match="could not compile its hysteresis loop.*no TorchScript here"):
            traced = torch.jit.trace(model, (traced_on,), check_trace=False)
        assert int(traced(chain)[1].sum()) < 64  # cut short, as the warning says
        with warnings.catch_warnings():  # outside a trace the loop is never scripted
            warnings.simplefilter("error")
            assert int(model(chain)[1].sum()) == 64


class TestConventionsCanny(BaseTester):
    @staticmethod
    def _require_padding(device, dtype):
        # the Gaussian blur pads by reflection, the Sobel gradient by replication
        if not (supports_reflect_padding(device, dtype) and supports_replicate_padding(device, dtype)):
            pytest.skip("torch has no reflect or replicate padding kernel for this device and dtype")

    @staticmethod
    def _ramped_step(height, device, dtype):
        # 0 | 0.6 * height | height across x = 6..8 of a 9x14 image; with kernel_size=1 (no blur) the raw Sobel |gx|
        # is 2.4h, 4h and 1.6h at x = 6, 7, 8, so the ridge at x = 7 has no tie
        img = torch.zeros(1, 1, 9, 14, device=device, dtype=dtype)
        img[..., 7] = 0.6 * height
        img[..., 8:] = height
        return img

    def test_convention_canny_magnitude_is_unnormalized_sobel_after_nms(self, device, dtype):
        self._require_padding(device, dtype)
        img = self._ramped_step(0.125, device, dtype)
        magnitude, edges = canny(img, 0.4, 0.49, kernel_size=1, eps=0.0)
        assert magnitude.dtype == edges.dtype == dtype
        # the thresholds compare against the unnormalized Sobel magnitude 4h = 0.5, eight times sobel()'s default
        self.assert_close(sobel(img, eps=0.0)[..., 7], torch.full((1, 1, 9), 0.0625, device=device, dtype=dtype))
        expected = torch.zeros_like(img)
        expected[..., 7] = 0.5  # returned after non-maximum suppression: zero off the ridge
        self.assert_close(magnitude, expected)
        self.assert_close(edges, expected * 2)
        # relabel: the transposed step gives the transposed result
        magnitude_t, edges_t = canny(img.transpose(-1, -2), 0.4, 0.49, kernel_size=1, eps=0.0)
        self.assert_close(magnitude_t, magnitude.transpose(-1, -2))
        self.assert_close(edges_t, edges.transpose(-1, -2))
        # with the default 5x5, sigma=1 blur: the Sobel of gaussian_blur2d(img), unnormalized, eps inside the root
        grad = spatial_gradient(gaussian_blur2d(img, (5, 5), (1.0, 1.0)), normalized=False)
        reference = torch.sqrt(grad[:, :, 0] ** 2 + grad[:, :, 1] ** 2 + 1e-6)
        magnitude, _ = canny(img)
        kept = magnitude > 0.1  # the ridge (about 0.32), not the sqrt(eps) floor of the flat regions
        assert kept.sum() == 9  # one ridge pixel per row
        self.assert_close(magnitude[kept], reference[kept])

    def test_convention_canny_thresholds_are_strict(self, device, dtype):
        self._require_padding(device, dtype)
        # the ridge magnitude is exactly 0.5 (eps=0); hysteresis=False keeps the weak (0.5) / strong (1) labels
        img = self._ramped_step(0.125, device, dtype)
        ridge = (0, 0, 4, 7)
        _, edges = canny(img, 0.4, 0.5, kernel_size=1, eps=0.0, hysteresis=False)
        assert edges[ridge].item() == 0.5  # equal to high_threshold: weak, not strong
        _, edges = canny(img, 0.5, 0.5, kernel_size=1, eps=0.0, hysteresis=False)  # low == high is accepted
        assert edges.sum().item() == 0  # equal to low_threshold: dropped
        _, edges = canny(img, 0.4, 0.49, kernel_size=1, eps=0.0, hysteresis=False)
        assert edges[ridge].item() == 1.0

    def test_convention_canny_converts_rgb_to_grayscale(self, device, dtype):
        self._require_padding(device, dtype)
        generator = torch.Generator().manual_seed(0)
        rgb = torch.rand(2, 3, 11, 13, generator=generator).to(device=device, dtype=dtype)
        magnitude, edges = canny(rgb)
        assert magnitude.shape == edges.shape == (2, 1, 11, 13)
        # Canny promotes before grayscale conversion; rounding grayscale first can change suppression ties.
        working_rgb = rgb.float() if dtype in (torch.float16, torch.bfloat16) else rgb
        magnitude_grey, edges_grey = canny(rgb_to_grayscale(working_rgb))
        self.assert_close(magnitude, magnitude_grey.to(dtype))
        self.assert_close(edges, edges_grey.to(dtype))
        # channel 0 is read as red: the same data in BGR order gives other edges
        _, edges_bgr = canny(rgb.flip(1))
        assert not torch.equal(edges_bgr, edges)

    def test_convention_canny_opencv_correspondence_requires_grayscale(self, device, dtype):
        self._require_padding(device, dtype)
        # OpenCV 5.0.0 gives this ridge for both grayscale and channel-2-only color uint8 images:
        # u8 = np.zeros((9, 14), np.uint8); u8[:, 7] = 153; u8[:, 8:] = 255
        # cv2.Canny(u8, 200, 300, L2gradient=True)
        # cv2.Canny(np.stack([np.zeros_like(u8), np.zeros_like(u8), u8], -1), 200, 300, L2gradient=True)
        # The raw gradient neighborhood is [612, 1020, 408], so the ridge has no NMS tie.
        gray = self._ramped_step(1.0, device, dtype)
        expected = torch.zeros_like(gray)
        expected[..., 7] = 1.0
        _, edges = canny(gray, 200 / 255, 300 / 255, kernel_size=1, eps=0.0)
        self.assert_close(edges, expected)
        # Kornia converts RGB to grayscale: channel 2's blue coefficient reduces the ridge below the low threshold.
        rgb = torch.cat([torch.zeros_like(gray), torch.zeros_like(gray), gray], dim=1)
        _, edges_rgb = canny(rgb, 200 / 255, 300 / 255, kernel_size=1, eps=0.0)
        self.assert_close(edges_rgb, torch.zeros_like(gray))

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="the near-threshold gap must be representable in the test dtype"
    )
    def test_convention_canny_eps_can_promote_a_near_threshold_ridge(self, device, dtype):
        self._require_padding(device, dtype)
        # The untied raw ridge magnitude is 0.5; the high threshold is slightly above it, not equal to it.
        # Default eps raises the magnitude to about 0.500001, producing a strong edge instead of an isolated weak one.
        img = self._ramped_step(0.125, device, dtype)
        _, raw_edges = canny(img, 0.4, 0.5000005, kernel_size=1, eps=0.0)
        self.assert_close(raw_edges, torch.zeros_like(img))
        _, regularized_edges = canny(img, 0.4, 0.5000005, kernel_size=1)
        expected = torch.zeros_like(img)
        expected[..., 7] = 1.0
        self.assert_close(regularized_edges, expected)

    def test_convention_canny_hysteresis_is_8_connected(self, device, dtype):
        self._require_padding(device, dtype)
        # hysteresis keeps a weak pixel connected to a strong one through any of its 8 neighbours, iterated to
        # convergence; the reference grows the strong set from canny's own weak / strong labels
        generator = torch.Generator().manual_seed(2)
        img = torch.rand(1, 1, 12, 17, generator=generator).to(device=device, dtype=dtype)
        _, labels = canny(img, 0.3, 0.6, hysteresis=False)
        _, edges = canny(img, 0.3, 0.6, hysteresis=True)
        weak, strong = (labels == 0.5).float(), (labels == 1).float()
        cross = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]]], device=device)

        def grow(dilate):
            kept, steps = strong, 0
            while True:
                grown = torch.maximum(strong, weak * (dilate(kept) > 0).float())
                if torch.equal(grown, kept):
                    return kept, steps
                kept, steps = grown, steps + 1

        kept_8, steps_8 = grow(lambda k: F.max_pool2d(k, 3, 1, 1))
        kept_4, _ = grow(lambda k: F.conv2d(k, cross, padding=1))
        assert steps_8 > 1  # the fixture needs more than one pass
        assert not torch.equal(kept_8, kept_4)  # and separates the two connectivities
        self.assert_close(edges, kept_8.to(dtype))

    def test_convention_canny_blur_pairs_are_rows_first(self, device, dtype):
        self._require_padding(device, dtype)
        # kernel_size and sigma reach gaussian_blur2d unchanged, as (rows, columns) and (sigma_y, sigma_x); the step
        # varies along x only, so the column entries decide the ridge and the swapped pairs give another magnitude
        img = self._ramped_step(0.125, device, dtype)
        ridge = {}
        for kernel_size, sigma in (((5, 3), (1.5, 0.7)), ((3, 5), (0.7, 1.5))):
            grad = spatial_gradient(gaussian_blur2d(img, kernel_size, sigma), normalized=False)
            reference = torch.sqrt(grad[:, :, 0] ** 2 + grad[:, :, 1] ** 2 + 1e-6)
            magnitude, _ = canny(img, kernel_size=kernel_size, sigma=sigma)
            kept = magnitude > 0.1  # the ridge, not the sqrt(eps) floor of the flat regions
            assert kept[0, 0].nonzero()[:, 1].tolist() == [7] * 9
            self.assert_close(magnitude[kept], reference[kept])
            ridge[kernel_size] = magnitude[0, 0, 4, 7].item()
        assert abs(ridge[(5, 3)] - ridge[(3, 5)]) > 0.1  # about 0.395 against 0.263

    def test_convention_canny_nms_follows_the_diagonal_gradient(self, device, dtype):
        self._require_padding(device, dtype)
        # a three-level step across x + y (0 | 0.3 on x + y = 13 | 1) in a 12x17 image, no blur: the gradient points
        # along (1, 1) and its raw Sobel components are 0.3, 1.6, 3, 2.4, 0.7 on the lines x + y = 11..15. Suppression
        # compares each line with the lines two steps away along the gradient, so 13 (3 against 0.3, 0.7) and 14
        # (2.4 against 1.6, 0) survive; comparing along the edge, or along x or y only, gives another set
        ys, xs = torch.meshgrid(torch.arange(12, device=device), torch.arange(17, device=device), indexing="ij")
        u = xs + ys
        img = torch.where(u < 13, 0.0, torch.where(u == 13, 0.3, 1.0)).to(dtype)[None, None]
        # relabel: mirrored in x, the step runs along x - y and the lines move with it
        for image, mirrored in ((img, False), (img.flip(-1), True)):
            _, edges = canny(image, 0.1, 0.2, kernel_size=1)
            on = edges[0, 0].nonzero()
            x = 16 - on[:, 1] if mirrored else on[:, 1]
            assert set((on[:, 0] + x).tolist()) == {13, 14}

    @pytest.mark.applies_to(
        devices=("cpu",), dtypes=("float32",), reason="This underflow regression requires CPU float32"
    )
    def test_convention_canny_gradient_sign_without_multiplication_underflow(self, device, dtype):
        """Direction selection does not multiply gradients that underflow in float32."""
        self._require_padding(device, dtype)
        x = torch.rand((1, 1, 8, 8), generator=torch.Generator().manual_seed(0), device=device) * 2e-23
        _, edges = canny(x, kernel_size=1, eps=0, low_threshold=1e-24, high_threshold=2e-24, hysteresis=False)
        assert edges[0, 0, 5, 4].item() == 1.0

    @pytest.mark.applies_to(
        devices=("cpu",), dtypes=("float32", "float64"), reason="Pinned legacy CPU float32/float64 boundary outputs"
    )
    @pytest.mark.parametrize("transpose,flip", [(False, False), (False, True), (True, False), (True, True)])
    def test_convention_canny_nms_sector_boundary_adjacent_floats(self, transpose, flip, device, dtype):
        """Exercise Canny itself on both sides of its legacy rounded-angle sector boundaries."""
        # Source: Canny at 13c49f6d1, CPU, kernel_size=1, hysteresis=False, on this literal image.
        # Generate the three inputs with nextafter(0.6035533905932737, -inf), the value itself,
        # and nextafter(value, +inf). Transposition swaps 67.5/22.5 degrees; flipping changes signs.
        # These are compatibility expectations, including atan2 rounding, rather than an exact-angle rule.
        expected_edges = {
            torch.float32: {
                (False, False): [1, 1, 1],
                (False, True): [1, 1, 1],
                (True, False): [1, 1, 1],
                (True, True): [0, 0, 1],
            },
            torch.float64: {
                (False, False): [1, 1, 1],
                (False, True): [0, 1, 1],
                (True, False): [0, 0, 1],
                (True, True): [1, 1, 1],
            },
        }[dtype][transpose, flip]
        value = torch.tensor(0.6035533905932737, device=device, dtype=dtype)
        values = (
            value.nextafter(torch.full_like(value, -torch.inf)),
            value,
            value.nextafter(torch.full_like(value, torch.inf)),
        )
        for pixel, expected_edge in zip(values, expected_edges):
            image = torch.zeros(1, 1, 5, 5, device=device, dtype=dtype)
            image[0, 0, 2, 3] = 0.25
            image[0, 0, 3, 2] = pixel
            if transpose:
                image = image.transpose(-1, -2)
            if flip:
                image = image.flip(-1)
            magnitude, edges = canny(image, kernel_size=1, hysteresis=False)
            self.assert_close(edges[0, 0, 2, 2], image.new_tensor(expected_edge))
            # sqrt((2 * .25)**2 + (2 * .6035533905932737)**2 + 1e-6)
            self.assert_close(magnitude[0, 0, 2, 2], image.new_tensor(1.306563347559753 * expected_edge))

    def test_convention_canny_tied_step_keeps_its_left_or_upper_pixel_5170(self, device, dtype):
        """Of the two equal-magnitude pixels across a two-level step, the left (upper) one is the edge."""
        self._require_padding(device, dtype)
        # 0 | 1 between x = 6 and x = 7 of a 9x14 image, no blur: the raw Sobel magnitudes of x = 6 and x = 7 tie at 4
        step = torch.zeros(1, 1, 9, 14, device=device, dtype=dtype)
        step[..., 7:] = 1.0
        expected = torch.zeros_like(step)
        expected[..., 6] = 1.0
        # the rule is positional: the dark-to-bright and the bright-to-dark step keep the same pixel
        for img in (step, 1.0 - step):
            magnitude, edges = canny(img, kernel_size=1)
            self.assert_close(edges, expected)
            self.assert_close(magnitude, 4.0 * expected)
            # relabel: transposed, the upper pixel of the tie is kept
            _, edges_t = canny(img.transpose(-1, -2), kernel_size=1)
            self.assert_close(edges_t, expected.transpose(-1, -2))

    def test_convention_canny_thresholds_have_no_upper_bound_5171(self, device, dtype):
        """The thresholds are in unnormalized Sobel units, which reach 4 on a [0, 1] image, and are not capped at 1."""
        self._require_padding(device, dtype)
        img = self._ramped_step(1.0, device, dtype)  # the ridge at x = 7 has magnitude 4
        ridge = torch.zeros_like(img)
        ridge[..., 7] = 1.0
        for low, high, expected in ((2.0, 3.0, ridge), (2.0, 4.5, 0.5 * ridge), (4.5, 5.0, 0.0 * ridge)):
            _, edges = canny(img, low, high, kernel_size=1, hysteresis=False)
            self.assert_close(edges, expected)
            _, edges = Canny(low, high, kernel_size=1, hysteresis=False)(img)
            self.assert_close(edges, expected)

    def test_convention_canny_rejects_channel_counts_other_than_1_and_3_5171(self, device, dtype):
        """Only C = 1 and C = 3 (read as RGB) are accepted; any other channel count raises a kornia ImageError."""
        for channels in (2, 4):
            with pytest.raises(ImageError, match="1 or 3 channels"):
                canny(torch.rand(1, channels, 12, 13, device=device, dtype=dtype))
            with pytest.raises(ImageError, match="1 or 3 channels"):
                Canny()(torch.rand(1, channels, 12, 13, device=device, dtype=dtype))

    def test_convention_canny_integer_input_finds_the_float_edge_5155(self, device, dtype):
        """#5155: an integer image is blurred in float32, so it finds the edge of the same image in floating point."""
        self._require_padding(device, dtype)
        # the ramped step 0 | 6 | 10: in a floating dtype its blurred ridge, about 26, gives one edge pixel per row
        img = self._ramped_step(10.0, device, torch.float32)
        _, edges = canny(img.to(dtype), 5.0, 10.0)
        assert edges[0, 0].nonzero()[:, 1].tolist() == [7] * 9
        for int_dtype in (torch.int16, torch.int32, torch.int64):
            _, edges = canny(img.to(int_dtype), 5.0, 10.0)
            assert edges[0, 0].nonzero()[:, 1].tolist() == [7] * 9

    def test_convention_canny_integer_rgb_is_promoted_before_grayscale_5155(self, device, dtype):
        """#5155: an integer RGB image is converted to grey in float32, so a faint red step is not rounded away."""
        self._require_padding(device, dtype)
        # a red-only step of 1 is a grey step of 0.299; a uint8 grey conversion rounds it to 0 and finds no edge
        rgb = torch.zeros(1, 3, 9, 14, device=device, dtype=torch.uint8)
        rgb[:, 0, :, 7:] = 1
        for int_dtype in (torch.uint8, torch.int16, torch.int32):
            magnitude, edges = canny(rgb.to(int_dtype))
            assert magnitude.dtype == edges.dtype == torch.float32
            expected_magnitude, expected_edges = canny(rgb.float())
            assert edges.count_nonzero().item() > 0
            self.assert_close(magnitude, expected_magnitude)
            self.assert_close(edges, expected_edges)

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

import dis
import inspect
import io
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache, partial
from types import TracebackType

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import kornia
from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SHAPE, are_checks_enabled, disable_checks, enable_checks
from kornia.core.exceptions import BaseError, ShapeError, TypeCheckError
from kornia.core.ops import eye_like
from kornia.geometry.conversions import (
    ARKitQTVecs_to_ColmapQTVecs,
    ColmapQTVecs_to_ARKitQTVecs,
    Rt_to_matrix4x4,
    axis_angle_to_rotation_matrix,
    camtoworld_graphics_to_vision_4x4,
    camtoworld_graphics_to_vision_Rt,
    camtoworld_to_worldtocam_Rt,
    camtoworld_vision_to_graphics_4x4,
    camtoworld_vision_to_graphics_Rt,
    denormalize_homography,
    denormalize_homography3d,
    euler_from_quaternion,
    matrix4x4_to_Rt,
    normalize_homography,
    normalize_homography3d,
    quaternion_from_euler,
    worldtocam_to_camtoworld_Rt,
)
from kornia.geometry.quaternion import Quaternion

from testing.base import (
    DYNAMIC_EXPORT_UNAVAILABLE_REASON,
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    assert_close,
    dynamic_export_is_available,
    dynamo_is_available,
    requires_torchscript,
    skip_unsupported_autocast,
)


@pytest.fixture(autouse=True)
def seed_rng() -> None:
    torch.manual_seed(0)


@pytest.fixture
def atol(device, dtype):
    """One eps of a half dtype, whose rounding alone moves the O(1) values of these tests that far; 1e-4 otherwise.

    The rotation conversions compute float16 and bfloat16 in float32 and round once, so a half-precision result is
    within rounding of the exact one for its rounded input; the input, the expected literal and each intermediate
    conversion of a round trip round once more. A wrong sign or a factor of 2 misses by a sizeable fraction of 1.
    """
    if dtype in (torch.float16, torch.bfloat16):
        return torch.finfo(dtype).eps
    return 1.0e-4


@pytest.fixture
def rtol(device, dtype):
    """One eps of a half dtype, relative, as for ``atol``; 1e-4 otherwise."""
    if dtype in (torch.float16, torch.bfloat16):
        return torch.finfo(dtype).eps
    return 1.0e-4


def _issue_msg(text: str):
    # torch.testing.assert_close accepts msg as a callable that receives its own diff report; this
    # wrapper prefixes the issue number so that the assert_close-based bug pins below name their
    # issue in the failure text, the way their bare-assert siblings do. The test names carry the
    # number too, but the failure text is what a future XPASS or wart flip is read from.
    # The pins using it call the module-level assert_close rather than BaseTester.assert_close,
    # which does not forward msg; the two apply the same dtype-aware default tolerances.
    return lambda default_message: f"{text}\n{default_message}"


def _innermost_frame(err: BaseException) -> TracebackType | None:
    # The frame an exception actually died in: the last link of its traceback chain, read by the
    # guard classifier below for the bytecode instruction that raised.
    frame = err.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    return frame


@cache
def _dtype_allocation_error(device: torch.device, dtype: torch.dtype) -> str | None:
    # "Can this backend hold this dtype at all?", as ONE probe with ONE exception set, for
    # _skip_if_dtype_unavailable below. Cached because the answer is a property of the build, not
    # of the caller, and the pins below ask it once per test; the message is returned rather than
    # the exception so no traceback is kept alive between tests.
    try:
        torch.zeros(1, device=device, dtype=dtype)
    except (TypeError, RuntimeError, NotImplementedError) as err:
        return str(err)
    return None


def _skip_if_dtype_unavailable(device: torch.device, dtype: torch.dtype) -> None:
    # Visible skip (never a silent guard) for the pins below, in both directions. The
    # dtype-hardcoded pins drop the dtype fixture on purpose so they run in every test
    # configuration, which means they would otherwise also run on a device that cannot represent
    # the dtype at all -- MPS has no float64 -- and the resulting TypeError would satisfy a
    # raises=AssertionError xfail mark instead of the assertion the pin documents. The
    # fixture-parametrized pins call it for the same reason read the other way round: a
    # --device=mps --dtype=all run would otherwise report them as failures indistinguishable from
    # a real one, when the only fact being reported is that MPS has no float64. Probed at runtime
    # rather than hardcoded per backend so the skip retires itself once a backend gains the
    # dtype.
    allocation_error = _dtype_allocation_error(device, dtype)
    if allocation_error is not None:
        pytest.skip(f"{dtype} is unavailable on device {device}: {allocation_error}")


def _matmul_input_eps(device: torch.device, dtype: torch.dtype) -> float:
    # eps of the precision a matmul rounds its INPUTS to: TF32 (10 mantissa bits) for a cuda
    # float32 matmul under --tf32, otherwise the working dtype's.
    if device.type == "cuda" and dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
        return 2.0**-10
    return torch.finfo(dtype).eps


# The four deprecated aliases of this module, as (deprecated name, replacement name, call input),
# shared by the alias-forwarding pin in TestAngleAxisToQuaternion and the two module-level
# kornia#3956 pins at the end of this file.
_DEPRECATED_ALIASES = [
    ("angle_axis_to_rotation_matrix", "axis_angle_to_rotation_matrix", [[0.1, 0.2, 0.3]]),
    (
        "rotation_matrix_to_angle_axis",
        "rotation_matrix_to_axis_angle",
        [
            [0.5357142857142858, -0.6229365034008422, 0.5700529070291328],
            [0.765793646257985, 0.6428571428571429, -0.01716931065742361],
            [-0.3557671927434186, 0.4457407392288521, 0.8214285714285714],
        ],
    ),
    ("quaternion_to_angle_axis", "quaternion_to_axis_angle", [1.0, 2.0, 3.0, 4.0]),
    ("angle_axis_to_quaternion", "axis_angle_to_quaternion", [0.1, 0.2, 0.3]),
]

_DEPRECATED_ALIAS_NAMES_AND_ARGS = [(alias_name, arg) for alias_name, _, arg in _DEPRECATED_ALIASES]
_DEPRECATED_ALIAS_IDS = [row[0] for row in _DEPRECATED_ALIASES]


# Exception types that mean "kornia's OWN guard rejected the input", for the kornia#3959 and
# kornia#3960 pins below: kornia's guards raise BaseError subclasses (KORNIA_CHECK_SHAPE's ShapeError, plain
# KORNIA_CHECK's bare BaseError, TypeCheckError -- BaseError is not a ValueError subclass, so both
# entries are needed) or the hand-rolled ValueError the three homography functions raise today,
# while every torch shape failure in these call chains (matmul, linalg.inv) raises RuntimeError.
# Deliberately type-only -- no message text, which may be reworded on either side. This tuple is
# one input to _raised_by_a_kornia_guard below, which every #3959/#3960 pin classifies through, so
# the strict xfail and its companion warts cannot drift apart.
_KORNIA_GUARD_EXCEPTIONS = (BaseError, ValueError)


def _raised_by_a_kornia_guard(err: BaseException) -> bool:
    # "Did kornia reject this input itself, or did it reach downstream arithmetic and die there?"
    # -- the question every wart pin below has to answer, and the reason a type test alone is not
    # enough: a guard written as a literal `raise RuntimeError(...)` is indistinguishable BY TYPE
    # from the torch matmul/linalg failures these warts pin, so such a fix would land with the
    # strict xfail still XFAIL and the companion warts still green.
    # The discriminator is the BYTECODE INSTRUCTION the innermost traceback frame died on, read
    # through tb_lasti. A Python `raise` statement compiles to RAISE_VARARGS (RERAISE when an
    # exception is re-raised) whatever its source formatting -- `raise X`, `raise(X)`, a raise
    # split across lines, or a KORNIA_CHECK* helper raising inside kornia/core/check.py -- while
    # an exception surfacing out of a C call lands on the call site itself: BINARY_OP for
    # `... @ ...` and `H[..., -1, -1] += 1.0`, CALL for `torch.linalg.inv(...)`. Matching the
    # source line for "raise " instead of the bytecode would be formatting-sensitive rather than
    # semantic -- it would miss `raise(RuntimeError(...))`, whose missing space before the
    # parenthesis is not a semantic difference.
    # Both directions are exercised: test_guard_classifier_reads_the_raising_instruction below
    # covers the classifier itself, the #3960 convention pin and the Rt side of the int64 Rt wart
    # (#3959) assert this is True (in any guard style), and every other #3959 wart asserts it is False.
    # The instruction DECIDES; the type tuple is only the fallback for a frame whose instruction
    # cannot be read. ORing the two instead of falling back would make the instruction check
    # unreachable for exactly the types kornia's guards raise, so it would score any downstream
    # ValueError as a guard -- `normalize_homography(eye(3)[None], (4, 5, 6), (8, 9))` dies at the
    # UNPACK_SEQUENCE of `src_h, src_w = dsize_src` with `too many values to unpack`, which is
    # torch-free but is not a guard either. ANDing them instead would be worse, not better: it
    # would reject the literal `raise RuntimeError(...)` guard that is the whole reason this
    # function exists (executed -- three of the six positives below are RuntimeError raised
    # through `raise`).
    innermost = _innermost_frame(err)
    if innermost is None:
        return isinstance(err, _KORNIA_GUARD_EXCEPTIONS)
    raising_opname = next(
        (
            instruction.opname
            for instruction in dis.get_instructions(innermost.tb_frame.f_code)
            if instruction.offset == innermost.tb_lasti
        ),
        None,
    )
    if raising_opname is None:
        return isinstance(err, _KORNIA_GUARD_EXCEPTIONS)
    return raising_opname in ("RAISE_VARARGS", "RERAISE")


def test_guard_classifier_reads_the_raising_instruction():
    # Direct pin for _raised_by_a_kornia_guard above. Every #3959/#3960 pin's "a guard fix cannot
    # land unnoticed" guarantee rests on that one function, and nothing else in this file would
    # notice it regressing -- the pins would simply go quiet, which is the failure mode the
    # guarantee exists to prevent. `raise (X)` is in the positive set because it is semantically
    # identical to `raise X` -- only the formatting differs, and a classifier keyed on source text
    # rather than bytecode would not see that.
    # The negative set is the two shapes of downstream failure the warts actually pin, a mixed
    # matmul and a singular inverse, plus a ValueError raised at a non-`raise` instruction: those
    # two are RuntimeError and so can never reach the type tuple, which would leave the ONE
    # combination that breaks -- a guard TYPE at a downstream instruction -- uncovered. It is not
    # hypothetical for these functions: normalize_homography opens with `src_h, src_w = dsize_src`,
    # so a 3-tuple dsize raises ValueError from UNPACK_SEQUENCE inside kornia and must still
    # classify as NOT a guard. Device-independent by construction: default-device tensors, no
    # fixture, and only the raising instruction is read.
    def spaced_raise():
        raise RuntimeError("guard")

    def parenthesised_raise():
        raise (RuntimeError("guard"))

    def raise_a_bound_name():
        error = RuntimeError("guard")
        raise error

    def kornia_shape_check():
        KORNIA_CHECK_SHAPE(torch.eye(4)[None], ["B", "3", "3"])

    def kornia_value_check():
        KORNIA_CHECK(False, "guard")

    def hand_rolled_value_error():
        raise ValueError("Input dst_pix_trans_src_pix must be a Bx3x3 tensor")

    def mixed_matmul_failure():
        return torch.eye(3, dtype=torch.int64)[None] @ torch.eye(3, dtype=torch.float32)[None]

    def singular_inverse_failure():
        return torch.linalg.inv(torch.zeros(1, 3, 3))

    def downstream_value_error():
        # ValueError, but raised by UNPACK_SEQUENCE rather than by a `raise`.
        first, second, third = [1, 2]  # noqa: F841

    for guard, error_type in (
        (spaced_raise, RuntimeError),
        (parenthesised_raise, RuntimeError),
        (raise_a_bound_name, RuntimeError),
        (kornia_shape_check, ShapeError),
        (kornia_value_check, BaseError),
        (hand_rolled_value_error, ValueError),
    ):
        with pytest.raises(error_type) as excinfo:
            guard()
        assert _raised_by_a_kornia_guard(excinfo.value), (
            f"{guard.__name__} rejects the input on kornia's side and must classify as a guard"
        )

    for downstream in (mixed_matmul_failure, singular_inverse_failure, downstream_value_error):
        with pytest.raises((RuntimeError, ValueError)) as excinfo:
            downstream()
        assert not _raised_by_a_kornia_guard(excinfo.value), (
            f"{downstream.__name__} does not reject the input at a kornia guard and must not classify as one"
        )


# The kornia#3960 shape-guard cells: (op name, wrong square size).
_WRONG_SIZE_CASES = [
    ("normalize_homography", 4),
    ("denormalize_homography", 4),
    ("normalize_homography3d", 3),
    ("denormalize_homography3d", 3),
]
_WRONG_SIZE_IDS = [op_name.replace("_homography", "") for op_name, _ in _WRONG_SIZE_CASES]


def _homography_sizes(op_name: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # (dsize_src, dsize_dst) for the kornia#3960 cells: 3-D ops take (depth, height, width).
    return ((2, 4, 5), (3, 8, 9)) if op_name.endswith("3d") else ((4, 5), (8, 9))


# The asymmetric camera pose shared by the camera-frame pins: a proper rotation (det = +1) that is
# the 120-degree turn about (1, 1, 1), so it is NOT equal to its own transpose and NOT symmetric --
# an identity or symmetric pose is invariant under the very flips and transposes these pins exist to
# catch. Every entry is 0 or 1 and the translation is small integers, so every product below is
# exact at float16, bfloat16, float32 and float64 alike, which is what lets those pins compare at
# atol=rtol=0 under the dtype fixture. Materialised per test through _asymmetric_pose below, which
# builds FRESH tensors on every call so no tensor is shared between tests; the values are kept as
# plain nested lists for the same reason. Used by TestRt2Extrinsics, TestCamtoworldGraphicsToVision
# and TestCamtoworldRtToPoseRt -- one definition and one materialisation site instead of nine
# copies that would have to be edited in lockstep, and it is what makes those classes'
# "same asymmetric pose as TestRt2Extrinsics" cross-references true by construction.
# The unchecked-default pin (kornia#3961) deliberately uses a DIFFERENT, non-orthogonal rotation.
_ASYMMETRIC_R = [[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
_ASYMMETRIC_T = [[[1.0], [2.0], [3.0]]]


def _asymmetric_pose(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    # (rotation, translation) of the asymmetric pose above, as fresh tensors on every call.
    return (
        torch.tensor(_ASYMMETRIC_R, device=device, dtype=dtype),
        torch.tensor(_ASYMMETRIC_T, device=device, dtype=dtype),
    )


_MATMUL_OPS = frozenset({"mm", "bmm", "baddbmm", "addmm", "addbmm", "matmul", "mv", "dot"})


class _RecordMatmulOps(TorchDispatchMode):
    # Records the matmul-family aten ops dispatched under it. CUDA has no integer kernel for any of them, so an
    # integer pose that reaches one raises there; recording the dispatch lets a CPU run, which has the kernels and
    # returns the right values regardless, see the same defect.
    def __init__(self) -> None:
        super().__init__()
        self.matmul_ops: set[str] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if name in _MATMUL_OPS:
            self.matmul_ops.add(name)
        return func(*args, **(kwargs or {}))


# Shared inputs for the same reason as _ASYMMETRIC_R above: pins cross-reference each other as
# using "the same input", and a shared definition makes that true by construction instead of by
# inspection of copied literals. Plain nested lists, materialised per test, no tensor shared.
# _DIRECTION_H feeds TestNormalizeHomography's composition/direction/per-sample pins (affine, zero
# projective row, asymmetric); _ROUND_TRIP_H feeds its round-trip and per-sample pins (projective,
# chosen so that at dyadic sizes every intermediate of the round trip is exactly representable);
# _ARKIT_WORKED_QVEC and _ARKIT_WORKED_TVEC are the ARKit worked-example (q, t) pair that three
# TestCARKitToColmap pins anchor to one another -- both halves are shared so that a change to the
# worked example cannot leave one pin silently testing a different pose.
_DIRECTION_H = [[[2.0, 0.5, 2.0], [-0.25, 1.0, 1.0], [0.0, 0.0, 1.0]]]
_ROUND_TRIP_H = [[[1.25, 0.25, 4.0], [-0.5, 0.75, 2.0], [0.0625, 0.125, 1.0]]]
_DIRECTION_H3D = [[[2.0, 0.5, 0.25, 2.0], [-0.25, 1.0, 0.5, 1.0], [0.125, -0.5, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]]]
_ROUND_TRIP_H3D = [
    [[1.25, 0.25, 0.5, 4.0], [-0.5, 0.75, 0.25, 2.0], [0.25, -0.125, 1.5, 1.0], [0.0625, 0.125, 0.03125, 1.0]]
]
_ARKIT_WORKED_QVEC = [[0.0, 1.0, 0.0, 1.0]]
_ARKIT_WORKED_TVEC = [[[1.0], [1.0], [1.0]]]


@contextmanager
def _ambient_default_dtype(dtype: torch.dtype) -> Iterator[None]:
    # Swap the PROCESS-WIDE torch default dtype for the duration of a with-block, restoring it even
    # if the body raises. The finally-restore is the safety-critical part -- a leaked float64
    # default would silently change every later test's tolerances across the whole suite -- so it
    # lives in one place instead of being hand-rolled at each ambient-default pin.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _assert_proper_rotation(rotation: torch.Tensor) -> None:
    # det(R) == +1 backs the handedness-is-preserved Convention bullets, so it is asserted even
    # where an earlier bitwise pin on a 0/+-1 literal already implies it -- the det claim is
    # documented on its own and deserves its own loud flip. Computed after upcasting to float32:
    # torch.linalg.det is not implemented for float16/bfloat16 on all backends, and the upcast of
    # an exactly-representable matrix is lossless. atol=1e-5 covers float32 det round-off on
    # near-0/+-1 entries while a reflection (det = -1) misses by 2.
    assert_close(
        torch.linalg.det(rotation.to(torch.float32)),
        torch.ones(rotation.shape[0], device=rotation.device, dtype=torch.float32),
        atol=1e-5,
        rtol=0.0,
    )


def _assert_strictly_batched(op_name: str, shapes: tuple[tuple[int, ...], ...], device: torch.device) -> None:
    # Shared body for the three test_convention_shapes_are_strictly_batched pins (TestRt2Extrinsics,
    # TestCamtoworldGraphicsToVision, TestCamtoworldRtToPoseRt), whose executable bodies were
    # line-for-line identical -- only their parametrize tables differ. One definition means a change
    # to the assertion policy is one edit, not three synchronized ones; each class keeps its own
    # parametrized test, so collect IDs and per-class failure reporting are unchanged.
    # ShapeError (kornia's own) is asserted rather than the message text: within the call chains
    # these three pins exercise, KORNIA_CHECK_SHAPE is the only thing that raises it (kornia
    # raises ShapeError elsewhere too, e.g. directly in kornia/color/yuv.py, so this is a scoped
    # claim, not a global one -- re-scope it before copying this helper to a new surface), so the
    # type is the evidence that kornia's guard fired and not some downstream arithmetic, and the
    # wording stays free to change.
    # float32 is hardcoded and the dtype fixture dropped: a shape guard runs before any arithmetic,
    # so which shapes are rejected cannot depend on the dtype and the fixture only multiplied cells.
    # TestCARKitToColmap's variant is deliberately NOT routed through here: it is unparametrized and
    # classifies a ValueError branch as well, so it is a different assertion, not a copy of this one.
    op = getattr(kornia.geometry.conversions, op_name)
    args = [torch.zeros(shape, device=device, dtype=torch.float32) for shape in shapes]

    with pytest.raises(ShapeError):
        op(*args)


class TestAngleAxisToQuaternion(BaseTester):
    # based on:
    # https://github.com/ceres-solver/ceres-solver/blob/master/internal/ceres/rotation_test.cc#L271

    def test_smoke(self, device, dtype):
        axis_angle = torch.zeros(3, dtype=dtype, device=device)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        assert quaternion.shape == (4,)

    @pytest.mark.parametrize("batch_size", [1, 3, 8])
    def test_smoke_batch(self, batch_size, device, dtype):
        axis_angle = torch.zeros(batch_size, 3, device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        assert quaternion.shape == (batch_size, 4)

    def test_zero_angle(self, device, dtype, atol, rtol):
        axis_angle = torch.tensor((0.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_small_angle_x(self, device, dtype, atol, rtol):
        theta = 1.0e-2
        axis_angle = torch.tensor((theta, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((np.cos(theta / 2.0), np.sin(theta / 2.0), 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_small_angle_y(self, device, dtype, atol, rtol):
        theta = 1.0e-2
        axis_angle = torch.tensor((0.0, theta, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((np.cos(theta / 2.0), 0.0, np.sin(theta / 2.0), 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_small_angle_z(self, device, dtype, atol, rtol):
        theta = 1.0e-2
        axis_angle = torch.tensor((0.0, 0.0, theta), device=device, dtype=dtype)
        expected = torch.tensor((np.cos(theta / 2.0), 0.0, 0.0, np.sin(theta / 2.0)), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_x_rotation(self, device, dtype, atol, rtol):
        half_sqrt2 = 0.5 * np.sqrt(2.0)
        axis_angle = torch.tensor((kornia.pi / 2.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((half_sqrt2, half_sqrt2, 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_y_rotation(self, device, dtype, atol, rtol):
        half_sqrt2 = 0.5 * np.sqrt(2.0)
        axis_angle = torch.tensor((0.0, kornia.pi / 2.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((half_sqrt2, 0.0, half_sqrt2, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_z_rotation(self, device, dtype, atol, rtol):
        half_sqrt2 = 0.5 * np.sqrt(2.0)
        axis_angle = torch.tensor((0.0, 0.0, kornia.pi / 2.0), device=device, dtype=dtype)
        expected = torch.tensor((half_sqrt2, 0.0, 0.0, half_sqrt2), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("input_dtype", [torch.int16, torch.int32, torch.int64, torch.uint8])
    def test_convention_integer_input_is_promoted_to_float_3948(self, input_dtype, device):
        # Convention, and the answer kornia#3948 settled: an integer axis-angle is PROMOTED, not
        # rejected. The output buffer used to be allocated with dtype=axis_angle.dtype, so an
        # integer input got an integer buffer and every component was truncated on the way in --
        # the function returned tensor([0, 0, 0, 0]), not merely a wrong quaternion but a zero-norm
        # one, with no error and no warning. The buffer now takes its dtype from the computed
        # values (sqrt already promotes them), so the result is the float quaternion below.
        # The wart this replaces said the intended behavior was undecided -- promote, or raise a
        # TypeError the way a dtype guard would. Promotion is the choice here. The same family of
        # defect in normal_transform_pixel went the OTHER way and now REJECTS the dtype -- see
        # TestNormalTransformPixel.test_convention_integer_dtype_is_rejected_3959, which records
        # why the precedent was not followed there -- so kornia#3959 is deliberately no longer
        # uniform, and neither cell is the precedent for the rest of it.
        # Four cells because the promotion happens through torch's own type rules rather than an
        # explicit .float(): a signed/unsigned or narrow/wide difference would show up here.
        # The dtype fixture is dropped because the claim is about the input dtype itself.
        # Snippet used to generate expected (torch + stdlib, executed on cpu):
        #   axis_angle_to_quaternion(torch.tensor([1., 0., 0.])) ->
        #     [0.8775825500488281, 0.4794255495071411, 0.0, 0.0]      (float32 reference)
        #   math.cos(0.5), math.sin(0.5) -> (0.8775825618903728, 0.479425538604203)
        axis_angle = torch.tensor((1, 0, 0), device=device, dtype=input_dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        assert quaternion.is_floating_point()
        expected = torch.tensor((np.cos(0.5), np.sin(0.5), 0.0, 0.0), device=device, dtype=quaternion.dtype)
        self.assert_close(quaternion, expected, atol=1.0e-4, rtol=1.0e-4)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["input_dtype"] == torch.float64),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_convention_float_input_keeps_its_dtype_3948(self, input_dtype, device):
        # The other side of the #3948 buffer change, and the regression it could have introduced:
        # taking the buffer dtype from the computed values must NOT widen a float input. float16
        # and bfloat16 are the cells that matter -- a fix written as `.float()` or as an explicit
        # torch.float32 buffer would silently upcast them, which is exactly the half-precision
        # surface kornia treats as its own. The tolerance is set for float16, the widest of the
        # four; the float32/float64 values are pinned exactly by the numerical tests above.
        axis_angle = torch.tensor((1.0, 0.0, 0.0), device=device, dtype=input_dtype)
        quaternion = kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        assert quaternion.dtype == input_dtype
        expected = torch.tensor((np.cos(0.5), np.sin(0.5), 0.0, 0.0), device=device, dtype=input_dtype)
        self.assert_close(quaternion, expected, atol=1.0e-2, rtol=1.0e-2)

    @pytest.mark.parametrize("op_name", ["axis_angle_to_quaternion", "quaternion_to_axis_angle"])
    def test_convention_the_guarded_sqrt_moves_no_forward_value_3949(self, device, dtype, op_name):
        # The #3949 guard is backward-only: away from the zero rotation both directions return the
        # same bits as the unguarded formula, so torch.equal rather than a tolerance. The last row
        # is near-singular; finfo(dtype).eps keeps it on the unguarded side at every dtype, where a
        # fixed 1e-9 would underflow to 0 in float16. The zero rotation itself is pinned by
        # test_convention_gradients_at_the_identity_are_finite_3949.
        eps = torch.finfo(dtype).eps
        # float16 and bfloat16 run in float32 and round once, so the unguarded formula does too
        work = torch.promote_types(dtype, torch.float32)
        if op_name == "axis_angle_to_quaternion":
            x = torch.tensor(
                ((0.1, 0.2, 0.3), (1.0, 0.0, 0.0), (3.0, -2.0, 0.5), (eps, 0.0, 0.0)), device=device, dtype=dtype
            )
            a0, a1, a2 = x[..., 0:1].to(work), x[..., 1:2].to(work), x[..., 2:3].to(work)
            theta = torch.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
            half_theta = theta * 0.5
            k = torch.sin(half_theta) / theta
            expected = torch.cat((torch.cos(half_theta), a0 * k, a1 * k, a2 * k), dim=-1).to(dtype)
        else:
            x = torch.tensor(
                ((0.9, 0.1, 0.2, 0.3), (0.0, 1.0, 0.0, 0.0), (0.5, 3.0, -2.0, 0.5), (1.0, eps, 0.0, 0.0)),
                device=device,
                dtype=dtype,
            )
            cos_theta = x[..., 0].to(work)
            q1, q2, q3 = x[..., 1].to(work), x[..., 2].to(work), x[..., 3].to(work)
            sin_theta = torch.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
            two_theta = 2.0 * torch.where(
                cos_theta < 0.0, torch.atan2(-sin_theta, -cos_theta), torch.atan2(sin_theta, cos_theta)
            )
            k = two_theta / sin_theta
            expected = torch.stack((q1 * k, q2 * k, q3 * k), dim=-1).to(dtype)

        assert torch.equal(getattr(kornia.geometry.conversions, op_name)(x), expected)

    def test_gradcheck(self, device):
        dtype = torch.float64
        eps = torch.finfo(dtype).eps
        axis_angle = torch.tensor((0.0, 0.0, 0.0), device=device, dtype=dtype) + eps
        # evaluate function gradient
        self.gradcheck(partial(kornia.geometry.conversions.axis_angle_to_quaternion), (axis_angle,))

    def test_convention_theta_beyond_pi_returns_the_w_negative_half(self, device, dtype):
        # Convention pin: axis_angle_to_quaternion applies w = cos(theta/2) and
        # (x, y, z) = sin(theta/2) * axis verbatim, with NO canonicalisation to w >= 0, so any
        # theta > pi comes back in the w < 0 half of the double cover. A full turn about +x gives
        # (-1, 0, 0, 0) -- the same rotation as the identity quaternion (1, 0, 0, 0) that a
        # canonicalising implementation would return, but not the same four numbers. The second
        # case is off-axis (theta = 4 rad about (1, 2, 3)/sqrt(14)) so that a sign flip on any
        # single component is caught as well.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   math.cos(math.pi), math.sin(math.pi) -> (-1.0, 1.2246467991473532e-16)
        #   n = math.sqrt(14.0); axis = (1 / n, 2 / n, 3 / n); theta = 4.0
        #   [theta * a for a in axis]
        #     -> [1.0690449676496976, 2.138089935299395, 3.2071349029490928]
        #   [math.cos(theta / 2)] + [math.sin(theta / 2) * a for a in axis]
        #     -> [-0.4161468365471424, 0.24301995956120354, 0.48603991912240707, 0.7290598786836107]
        full_turn = kornia.geometry.conversions.axis_angle_to_quaternion(
            torch.tensor([6.283185307179586, 0.0, 0.0], device=device, dtype=dtype)
        )
        # Asserted structurally rather than through assert_close against [-1, 0, 0, 0]: the vector
        # part is sin(theta/2) at theta = 2*pi, whose error is ~1 ulp of the dtype, and at float16
        # that is 9.675e-04 against the shared float16 atol of 1e-3 -- 96.75% of the budget, so one
        # extra ulp (a backend doing native half-precision sin rather than upcasting, e.g. CUDA)
        # turns this green cell red. Default CI runs float32/float64 only, so it is unexercised
        # today. What the pin is actually about is the *convention* -- w = cos(theta/2) with no
        # canonicalisation to w >= 0 -- and that part is exact at every dtype, so w is compared
        # exactly and the vector part is bounded by a few ulp instead.
        assert full_turn[0].item() == -1.0, (
            f"axis_angle_to_quaternion no longer returns the w < 0 half at theta = 2*pi "
            f"(got w = {full_turn[0].item()!r}); a canonicalising implementation would give +1"
        )
        vector_tol = 4 * torch.finfo(dtype).eps
        assert full_turn[1:].abs().max().item() <= vector_tol, (
            f"axis_angle_to_quaternion vector part at theta = 2*pi is no longer zero to a few ulp "
            f"(got {full_turn[1:].tolist()}, tolerance {vector_tol})"
        )

        off_axis = kornia.geometry.conversions.axis_angle_to_quaternion(
            torch.tensor([1.0690449676496976, 2.138089935299395, 3.2071349029490928], device=device, dtype=dtype)
        )
        self.assert_close(
            off_axis,
            torch.tensor(
                [-0.4161468365471424, 0.24301995956120354, 0.48603991912240707, 0.7290598786836107],
                device=device,
                dtype=dtype,
            ),
        )

    def test_convention_axis_angle_quaternion_roundtrip_is_exact_in_float64(self, device):
        # axis_angle_to_quaternion and quaternion_to_axis_angle are inverses to roundoff in float64
        # over [0, pi], including the singular points theta = 0 and theta = pi. Measured max error
        # at these four rows: 2.2e-19 (torch, cpu float64); 1e-12 leaves margin for other backends.
        # Snippet used to generate the inputs (stdlib only):
        #   n = math.sqrt(14.0); axis = (1 / n, 2 / n, 3 / n)
        #   [[theta * a for a in axis] for theta in (0.0, 1e-3, 0.7, math.pi)]
        _skip_if_dtype_unavailable(device, torch.float64)

        axis_angle = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0002672612419124244, 0.0005345224838248488, 0.0008017837257372733],
                [0.18708286933869706, 0.3741657386773941, 0.5612486080160912],
                [0.839625954181357, 1.679251908362714, 2.518877862544071],
            ],
            device=device,
            dtype=torch.float64,
        )

        roundtrip = kornia.geometry.conversions.quaternion_to_axis_angle(
            kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle)
        )

        self.assert_close(roundtrip, axis_angle, atol=1e-12, rtol=0.0)

    # Convention pin for the four deprecated aliases: each emits a DeprecationWarning naming the
    # old and the new symbol and returns exactly the replacement's output, at every dtype.
    # catch_warnings + simplefilter("always") makes the warning observable regardless of the
    # suite's filters; NaN is rejected outright so two NaN outputs cannot count as a match.
    @pytest.mark.parametrize(("deprecated_name", "replacement_name", "arg"), _DEPRECATED_ALIASES)
    def test_convention_deprecated_alias_warns_and_matches_replacement(
        self, device, dtype, deprecated_name, replacement_name, arg
    ):
        deprecated = getattr(kornia.geometry.conversions, deprecated_name)
        replacement = getattr(kornia.geometry.conversions, replacement_name)
        tensor = torch.tensor(arg, device=device, dtype=dtype)

        expected = replacement(tensor)

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            with pytest.warns(
                DeprecationWarning, match=f"`{deprecated_name}` is deprecated in favor of `{replacement_name}`"
            ):
                actual = deprecated(tensor)

        assert not actual.isnan().any(), (
            f"`{deprecated_name}` returned NaN; an exact comparison of two NaNs is not a match this pin should accept"
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # (op name, input at the identity rotation, expected gradient of the output sum) for the #3949
    # pin below. The gradients are analytic, not measured: around theta == 0 axis_angle_to_quaternion
    # is v -> (1, v/2) so d(sum)/dv = (0.5, 0.5, 0.5), and around the identity quaternion_to_axis_angle
    # is q -> 2*(x, y, z) so d(sum)/dq = (0, 2, 2, 2) -- the w component does not reach the output.
    # Pinning the VALUES and not just finiteness is what separates "the NaN is gone" from "the NaN
    # was replaced by the right number": a guard that clamped the radicand to 1e-12 the way
    # axis_angle_to_rotation_matrix does would also be finite here, and wrong by a factor of the
    # clamp.
    #
    # The three quaternion_to_axis_angle rows below w=1 are #4237, not #3949: the #3949 fix's
    # zero-vector-part branch used the constant 2.0, which is only the w=1 case of the true limit
    # 2/w (w = cos_theta). w=1 alone could not have caught this -- it is the one point where the
    # wrong constant and the right formula agree. (-1,0,0,0) is the same rotation as (1,0,0,0) (the
    # double cover) and used to get the wrong SIGN; w=2 and w=-2 are non-unit "identities", which
    # this function explicitly permits, and used to get the wrong MAGNITUDE.
    _IDENTITY_GRADIENT_CASES = [
        ("quaternion_to_axis_angle", [1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 2.0, 2.0]),
        ("quaternion_to_axis_angle", [-1.0, 0.0, 0.0, 0.0], [0.0, -2.0, -2.0, -2.0]),
        ("quaternion_to_axis_angle", [2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]),
        ("quaternion_to_axis_angle", [-2.0, 0.0, 0.0, 0.0], [0.0, -1.0, -1.0, -1.0]),
        ("axis_angle_to_quaternion", [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]),
    ]

    @pytest.mark.parametrize(("op_name", "arg", "expected_grad"), _IDENTITY_GRADIENT_CASES)
    def test_convention_gradients_at_the_identity_are_finite_3949(self, device, op_name, arg, expected_grad):
        # Convention: both directions of the axis-angle/quaternion pair are differentiable at the
        # identity rotation -- the point every optimiser initialises at and converges to. Until
        # kornia#3949 was fixed they were not: each took an unguarded sqrt of a quantity that is
        # exactly 0 there, so the backward pass divided by 0 and the gradient was NaN for the whole
        # input (quaternion_to_axis_angle at q = (1,0,0,0), axis_angle_to_quaternion at aa = (0,0,0)).
        # The fix keeps the singular point away from the sqrt with a `where` on the radicand rather
        # than clamping it, so the forward value at the identity is unchanged -- pinned separately
        # by test_convention_the_guarded_sqrt_moves_no_forward_value_3949.
        # Three claims per cell, in order:
        #   (1) the gradient is finite -- the #3949 headline;
        #   (2) it equals the analytic value from _IDENTITY_GRADIENT_CASES, so a merely-finite
        #       wrong number (a clamped radicand) does not pass;
        #   (3) the guard is ELEMENTWISE: in a batch holding an identity row and an ordinary one,
        #       the identity row gets the identity gradient AND the ordinary row gets exactly the
        #       gradient it gets on its own. Not a NaN-containment claim -- NaN never crossed rows,
        #       measured on the unfixed code, since the ops are elementwise and .sum() sends an
        #       independent gradient to each. What it rules out is a guard written as a PYTHON
        #       branch (`if theta_squared > 0: ...`), which takes one branch for the whole tensor:
        #       that is the shape a naive fix takes, it passes both scalar cells, and it is wrong
        #       for every mixed batch. The ordinary row's own gradient is measured in the test
        #       rather than pinned as a literal, so this cell stays a statement about
        #       batched-vs-unbatched agreement and not a second copy of the numerical pins.
        # Both legs live in this class so the pair stays one edit even though quaternion_to_axis_angle
        # is exercised by TestQuaternionToAngleAxis. float64 is hardcoded and the dtype fixture
        # dropped because gradient claims in this file are float64 claims (see test_rad2deg_gradcheck);
        # the NaN was not float64-specific -- float32 gave NaN too.
        _skip_if_dtype_unavailable(device, torch.float64)

        op = getattr(kornia.geometry.conversions, op_name)
        x = torch.tensor(arg, device=device, dtype=torch.float64, requires_grad=True)

        op(x).sum().backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all(), f"kornia#3949: {op_name} has a non-finite gradient at the identity"
        self.assert_close(x.grad, torch.tensor(expected_grad, device=device, dtype=torch.float64))

        # The batch leg: the identity row first, an ordinary rotation second.
        regular = [0.9, 0.1, 0.2, 0.3] if op_name == "quaternion_to_axis_angle" else [0.1, 0.2, 0.3]

        alone = torch.tensor(regular, device=device, dtype=torch.float64, requires_grad=True)
        op(alone).sum().backward()

        batch = torch.tensor([arg, regular], device=device, dtype=torch.float64, requires_grad=True)
        op(batch).sum().backward()

        assert batch.grad is not None
        assert torch.isfinite(batch.grad).all(), f"kornia#3949: {op_name} has a non-finite gradient in a batch"
        self.assert_close(batch.grad[0], torch.tensor(expected_grad, device=device, dtype=torch.float64))
        self.assert_close(batch.grad[1], alone.grad, atol=0.0, rtol=0.0)

    def test_convention_quaternion_to_axis_angle_zero_quaternion_gradient_is_finite_4237(self, device):
        # #4237's fix replaced the constant k=2.0 at the zero-vector-part branch with the analytic
        # limit 2/w (w = cos_theta), which introduces a real division that a genuinely-degenerate
        # all-zero quaternion (0,0,0,0) -- not a valid rotation, w=0 too -- would divide by zero
        # through. That division is guarded the same way the sin_theta one already is, and `atan2`
        # is shielded at the same input (atan2(0, 0) has a `nan` backward on torch <= 2.9.1), so
        # this input keeps returning the same harmless (0,0,0) value and now has a finite gradient
        # on every supported torch version. The gradient value itself (all-zero) is not claimed to be the
        # unique "correct" one -- the function has no limit at this point, approached along
        # different paths -- only that it stays finite and does not regress from before this fix.
        _skip_if_dtype_unavailable(device, torch.float64)
        q = torch.tensor([0.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float64, requires_grad=True)

        out = kornia.geometry.conversions.quaternion_to_axis_angle(q)
        self.assert_close(out, torch.zeros(3, device=device, dtype=torch.float64))

        out.sum().backward()
        assert q.grad is not None
        assert torch.isfinite(q.grad).all(), f"kornia#4237: zero quaternion has a non-finite gradient: {q.grad}"

    @pytest.mark.parametrize("grad_dtype_name", ["float16", "float32", "float64"])
    def test_convention_quaternion_to_axis_angle_near_half_turn_gradient_is_finite_4237(self, device, grad_dtype_name):
        # The 2/w limit introduced for #4237 is only ever selected on the zero-vector-part branch,
        # but the division was evaluated for every element, and `2.0 / t` lowers to
        # `t.reciprocal() * 2`, whose backward is `-grad * result**2`. For a rotation just short of
        # a half turn `w` is small and non-zero, so `(1/w)**2` overflows to `inf`, and the exact
        # 0.0 that the unselected branch receives from `torch.where` meets it as `0 * inf` -> nan.
        # In float16 that is every rotation within ~0.45 degrees of 180 -- ordinary inputs, not
        # degenerate ones -- so the division is gated on `~pos`, the mask that actually selects it.
        # The mirror case is a zero vector part with a small `w`, where the branch *is* selected
        # and `d(2/w)/dw` overflows against an exactly-zero vector component; `2 / w` is detached
        # for that reason. Both directions are swept here.
        dtype = getattr(torch, grad_dtype_name)
        _skip_if_dtype_unavailable(device, dtype)
        ws = [0.5, 0.05, 3e-3, 1e-4, 0.0]
        quaternions = [[w, 1.0, 0.0, 0.0] for w in ws] + [[w, 0.0, 0.0, 0.0] for w in ws]
        quaternions += [[-w, 1.0, 0.0, 0.0] for w in ws] + [[-w, 0.0, 0.0, 0.0] for w in ws]

        q = torch.tensor(quaternions, device=device, dtype=dtype, requires_grad=True)
        kornia.geometry.conversions.quaternion_to_axis_angle(q).sum().backward()

        assert q.grad is not None
        finite = torch.isfinite(q.grad).all(dim=-1)
        assert finite.all(), (
            f"kornia#4237: non-finite gradient at {[quaternions[i] for i in (~finite).nonzero().flatten().tolist()]}"
            f" in {grad_dtype_name}: {q.grad[~finite]}"
        )


class TestQuaternionToAngleAxis(BaseTester):
    def test_smoke(self, device, dtype):
        quaternion = torch.zeros(4, device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        assert axis_angle.shape == (3,)

    @pytest.mark.parametrize("batch_size", [1, 3, 8])
    def test_smoke_batch(self, batch_size, device, dtype):
        quaternion = torch.zeros(batch_size, 4, device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        assert axis_angle.shape == (batch_size, 3)

    def test_unit_quaternion(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 0.0, 0.0), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_x_rotation(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((0.0, 1.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((kornia.pi, 0.0, 0.0), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_y_rotation(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((0.0, kornia.pi, 0.0), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_z_rotation(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((np.sqrt(3.0) / 2.0, 0.0, 0.0, 0.5), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 0.0, kornia.pi / 3.0), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_small_angle_x(self, device, dtype, atol, rtol):
        theta = 1.0e-2
        quaternion = torch.tensor((np.cos(theta / 2.0), np.sin(theta / 2.0), 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((theta, 0.0, 0.0), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_small_angle_y(self, device, dtype, atol, rtol):
        theta = 1.0e-2
        quaternion = torch.tensor((np.cos(theta / 2), 0.0, np.sin(theta / 2), 0.0), device=device, dtype=dtype)
        expected = torch.tensor((0.0, theta, 0.0), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_small_angle_z(self, device, dtype, atol, rtol):
        theta = 1.0e-2
        quaternion = torch.tensor((np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 0.0, theta), device=device, dtype=dtype)
        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)
        self.assert_close(axis_angle, expected, atol=atol, rtol=rtol)

    def test_gradcheck(self, device):
        dtype = torch.float64
        eps = torch.finfo(dtype).eps
        quaternion = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype) + eps
        # evaluate function gradient
        self.gradcheck(partial(kornia.geometry.conversions.quaternion_to_axis_angle), (quaternion,))

    def test_convention_double_cover_q_and_minus_q_give_the_same_axis_angle(self, device, dtype):
        # Convention pin: q and -q are the same rotation (the unit quaternions double-cover SO(3)),
        # and quaternion_to_axis_angle collapses the two onto one bit-identical vector -- it picks
        # the representative with |theta| <= pi rather than propagating the input's sign. torch.equal
        # rather than assert_close because the agreement is exact, not approximate: measured max
        # difference is 0.0 over 500 random float64 quaternions (seeded torch.Generator(6)),
        # bit-identical in 500/500 of them, and at float32/float16/bfloat16 for the pinned input.
        # Pinned on a non-unit, non-axis-aligned quaternion so no symmetry can carry the assertion.
        # Snippet used to generate expected (stdlib only, q = (1, 2, 3, 4) normalised):
        #   import math
        #   u = [v / math.sqrt(30.0) for v in (1.0, 2.0, 3.0, 4.0)]
        #   nv = math.sqrt(u[1] ** 2 + u[2] ** 2 + u[3] ** 2)
        #   theta = 2 * math.atan2(nv, u[0])
        #   [theta * u[i + 1] / nv for i in range(3)]
        #     -> [1.03038058532817, 1.5455708779922552, 2.06076117065634]
        quaternion = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype)

        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)

        self.assert_close(
            axis_angle,
            torch.tensor([1.03038058532817, 1.5455708779922552, 2.06076117065634], device=device, dtype=dtype),
        )
        assert torch.equal(kornia.geometry.conversions.quaternion_to_axis_angle(-quaternion), axis_angle)

        # Second cell: at exactly w = 0 the collapse does NOT happen, so the docstring's "w != 0"
        # qualifier is falsifiable here rather than merely asserted. The branch test is
        # `cos_theta < 0.0` and `-0.0 < 0.0` is False, so q and -q take the same branch and the
        # sign of the vector part passes straight through, making the two outputs exact negations.
        # The first cell cannot catch this: its input has w > 0, and no random sweep can sample
        # w = 0. Both outputs describe the same rotation (a half turn about +x and about -x):
        # axis_angle_to_rotation_matrix of [pi, 0, 0] and of [-pi, 0, 0] differ by 2.45e-16 in
        # float64. The exact negation holds at every dtype: over 400000 random quaternions with the
        # real part zeroed, cast to float64/float32/float16/bfloat16 and restricted to inputs and
        # outputs that are finite in that dtype, there are 0 mismatches each.
        # Snippet used to generate expected (stdlib only, v = (0.6, 0.8, 0.0), |v| = 1, w = 0):
        #   import math
        #   theta = 2 * math.atan2(1.0, 0.0)   # pi
        #   [theta * a for a in (0.6, 0.8, 0.0)]
        #     -> [1.8849555921538759, 2.5132741228718345, 0.0]
        half_turn = torch.tensor([0.0, 0.6, 0.8, 0.0], device=device, dtype=dtype)

        half_turn_axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(half_turn)

        self.assert_close(
            half_turn_axis_angle,
            torch.tensor([1.8849555921538759, 2.5132741228718345, 0.0], device=device, dtype=dtype),
        )
        assert torch.equal(kornia.geometry.conversions.quaternion_to_axis_angle(-half_turn), -half_turn_axis_angle), (
            "quaternion_to_axis_angle no longer returns exact negations at w = 0"
        )

    def test_convention_quaternion_to_axis_angle_is_scale_invariant(self, device, dtype):
        # Convention pin (quaternion_to_axis_angle has no test class under its own name; this class
        # is the one that exercises it): the function does not require -- and does not check -- a
        # unit quaternion. It is homogeneous in its input, so scaling the whole quaternion leaves
        # the axis-angle vector bit-identical. The scale factors are powers of two so that the
        # scaling itself is exact in binary floating point at every dtype; the invariance is a
        # property of atan2 plus the 2*theta/||v|| factor, not of the particular numbers (verified
        # bit-identical in 500/500 random float64 quaternions, seeded torch.Generator(7), for both
        # factors -- a non-power-of-two factor such as 3 is invariant to rounding only, 82/500).
        # quaternion_exp_to_log does not normalise and is invariant to a positive scale (for ||u|| >= eps), for the
        # same reason: atan2(||u||, w) and u / ||u|| do not depend on the scale (q = (1, 2, 3, 4) scaled by 3, 1e-3
        # or 1e3 stays within 2.2e-16 of the unscaled log in float64).
        quaternion = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype)

        axis_angle = kornia.geometry.conversions.quaternion_to_axis_angle(quaternion)

        assert torch.equal(kornia.geometry.conversions.quaternion_to_axis_angle(2.0 * quaternion), axis_angle)
        assert torch.equal(kornia.geometry.conversions.quaternion_to_axis_angle(0.5 * quaternion), axis_angle)


class TestRotationMatrixToQuaternion(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 3, 8])
    def test_smoke_batch(self, batch_size, device, dtype):
        matrix = torch.zeros(batch_size, 3, 3, device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix)
        assert quaternion.shape == (batch_size, 4)

    def test_identity(self, device, dtype, atol, rtol):
        matrix = torch.tensor(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), device=device, dtype=dtype)
        expected = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_rot_x_45(self, device, dtype, atol, rtol):
        matrix = torch.tensor(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)), device=device, dtype=dtype)
        pi_half2 = torch.cos(kornia.pi / 4.0).to(device=device, dtype=dtype)
        expected = torch.tensor((pi_half2, pi_half2, 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix)
        self.assert_close(quaternion, expected, atol=atol, rtol=rtol)

    def test_back_and_forth(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        matrix = torch.tensor(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix, eps=eps)
        matrix_hat = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(matrix, matrix_hat, atol=atol, rtol=rtol)

    def test_corner_case(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        matrix = torch.tensor(
            (
                (-0.7799533010, -0.5432914495, 0.3106555045),
                (0.0492402576, -0.5481169224, -0.8349509239),
                (0.6238971353, -0.6359263659, 0.4542570710),
            ),
            device=device,
            dtype=dtype,
        )
        quaternion_true = torch.tensor(
            (0.177614107728004, 0.280136495828629, -0.440902262926102, 0.834015488624573), device=device, dtype=dtype
        )
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix, eps=eps)
        self.assert_close(quaternion_true, quaternion, atol=atol, rtol=rtol)

    def test_cond1_180_rot_x(self, device, dtype, atol, rtol):
        # 180° rotation around X: trace < 0, m00 > m11 and m00 > m22 → activates cond_1 branch.
        # R_x(π) = diag(1, -1, -1); expected quaternion (w,x,y,z) = (0, 1, 0, 0).
        eps = torch.finfo(dtype).eps
        matrix = torch.tensor(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 1.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix, eps=eps)
        self.assert_close(quaternion.abs(), expected.abs(), atol=atol, rtol=rtol)
        # Round-trip: convert back and verify the rotation matrix is recovered.
        mat_back = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(mat_back, matrix, atol=atol, rtol=rtol)

    def test_cond2_180_rot_y(self, device, dtype, atol, rtol):
        # 180° rotation around Y: trace < 0, m11 > m22 and m00 not dominant → activates cond_2 branch.
        # R_y(π) = diag(-1, 1, -1); expected quaternion (w,x,y,z) = (0, 0, 1, 0).
        eps = torch.finfo(dtype).eps
        matrix = torch.tensor(((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix, eps=eps)
        self.assert_close(quaternion.abs(), expected.abs(), atol=atol, rtol=rtol)
        mat_back = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(mat_back, matrix, atol=atol, rtol=rtol)

    def test_all_four_branches_in_batch(self, device, dtype, atol, rtol):
        # Batch of 4 rotation matrices that each activate a different internal branch.
        # Verify consistency via round-trip: R → q → R must recover the original rotation.
        eps = torch.finfo(dtype).eps
        identity = torch.eye(3, device=device, dtype=dtype)  # trace > 0 → trace_positive_cond
        rot_x_180 = torch.tensor(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), device=device, dtype=dtype)
        rot_y_180 = torch.tensor(((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)), device=device, dtype=dtype)
        rot_z_180 = torch.tensor(((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)), device=device, dtype=dtype)
        batch = torch.stack([identity, rot_x_180, rot_y_180, rot_z_180])  # (4, 3, 3)
        quaternions = kornia.geometry.conversions.rotation_matrix_to_quaternion(batch, eps=eps)
        mats_back = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternions)
        self.assert_close(mats_back, batch, atol=atol, rtol=rtol)

    def test_identity_default_eps(self, device, dtype):
        # The default eps used to be added under the square root, so the identity came out as
        # (1.0000000012499999, 0, 0, 0) in float64. eps must only floor the radicand, never shift it.
        matrix = torch.eye(3, device=device, dtype=dtype)
        expected = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix)
        tol = torch.finfo(dtype).eps
        self.assert_close(quaternion, expected, atol=tol, rtol=tol)

    def test_unit_norm_default_eps(self, device, dtype):
        # Oracle: the quaternion of a rotation matrix has unit norm. The matrices are built with
        # quaternion_to_rotation_matrix from unit quaternions so the inputs are exact rotations.
        # The local generator keeps the global RNG untouched for the other tests in this file.
        generator = torch.Generator().manual_seed(0)
        quaternion_in = torch.randn(64, 4, generator=generator, dtype=torch.float64)
        quaternion_in = (quaternion_in / quaternion_in.norm(dim=-1, keepdim=True)).to(device=device, dtype=dtype)
        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion_in)
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix)
        norm = quaternion.norm(dim=-1)
        tol = 100.0 * torch.finfo(dtype).eps
        self.assert_close(norm, torch.ones_like(norm), atol=tol, rtol=tol)

    def test_gradient_no_nan_near_identity(self, device):
        # torch.where runs every branch, so a slightly non-orthogonal input drove a discarded
        # branch's radicand negative and leaked NaN out of its backward. The radicand floor, applied
        # by safe-argument substitution rather than a clamp, stops that.
        # float64 is hardcoded (the NaN is invisible at lower precision) and the dtype fixture
        # dropped, so this runs in every configuration -- including --device=mps, which has no
        # float64 at all and would report a TypeError indistinguishable from a real failure.
        _skip_if_dtype_unavailable(device, torch.float64)
        dtype = torch.float64
        matrix = torch.eye(3, device=device, dtype=dtype)
        matrix[0, 0] -= 1e-6
        matrix.requires_grad_(True)
        kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix).sum().backward()
        assert matrix.grad is not None
        assert not matrix.grad.isnan().any()

    def test_float16_gradient_finite_at_a_zero_discarded_radicand(self, device):
        # The 90-degree turn about x selects the trace > 0 branch, but the discarded cond_2 and
        # cond_3 radicands are exactly 0. torch.where differentiates every branch, so the radicand
        # floor must keep sqrt's derivative away from 0 by substitution: a clamp(min=eps) does not,
        # because the default eps = 1e-8 is 0 in float16 and clamp's derivative AT the bound passes
        # the gradient through on torch 2.5.1 and 2.9.1 (it is 0 on 2.14), so inf reaches the where.
        # Expected gradient of the output sum is analytic, not measured: on this branch it is
        # +-sqrt(2)/4 = +-0.35355339 at the off-diagonal entries and 0 on the diagonal (checked
        # against float64 central differences, h = 1e-6).
        r = 2.0**0.5 / 4.0
        expected_grad = torch.tensor([0.0, -r, r, r, 0.0, -r, -r, r, 0.0], device=device, dtype=torch.float16).reshape(
            3, 3
        )
        matrix = torch.tensor(
            ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)), device=device, dtype=torch.float16
        ).requires_grad_(True)
        kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix).sum().backward()
        assert torch.isfinite(matrix.grad).all()
        self.assert_close(matrix.grad, expected_grad, atol=1e-3, rtol=1e-3)

    def test_gradcheck(self, device):
        dtype = torch.float64
        eps = torch.finfo(dtype).eps
        matrix = torch.eye(3, device=device, dtype=dtype)
        # evaluate function gradient
        self.gradcheck(partial(kornia.geometry.conversions.rotation_matrix_to_quaternion, eps=eps), (matrix,))

    def test_dynamo(self, device, dtype, torch_optimizer, optimizer_backend):
        if optimizer_backend == "jit":
            pytest.skip("rotation_matrix_to_quaternion defines a nested helper, which TorchScript rejects")
        # Identity and half turns exercise all four matrix-to-quaternion branches.
        matrix = torch.diag_embed(
            torch.tensor(
                [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
                device=device,
                dtype=dtype,
            )
        )
        op = kornia.geometry.conversions.rotation_matrix_to_quaternion
        op_optimized = torch_optimizer(op)
        self.assert_close(op_optimized(matrix), op(matrix))

    def test_float16_gradient_eye3_4623(self, device):
        # Issue #4623: float16 gradient of rotation_matrix_to_quaternion at eye(3) must be finite and value-correct.
        expected_grad = torch.tensor(
            [0.125, -0.25, 0.25, 0.25, 0.125, -0.25, -0.25, 0.25, 0.125], device=device, dtype=torch.float16
        ).reshape(3, 3)
        matrix_f16 = torch.eye(3, device=device, dtype=torch.float16, requires_grad=True)
        kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix_f16).sum().backward()
        assert torch.isfinite(matrix_f16.grad).all()
        self.assert_close(matrix_f16.grad, expected_grad, atol=1e-3, rtol=1e-3)

    def test_float16_gradient_diag180_4623(self, device):
        # Issue #4623: float16 gradient of rotation_matrix_to_quaternion at 180° rot (diag(1,-1,-1)) must be finite.
        expected_grad = torch.tensor(
            [0.125, 0.25, 0.25, 0.25, -0.125, -0.25, 0.25, 0.25, -0.125], device=device, dtype=torch.float16
        ).reshape(3, 3)
        diag_val = torch.tensor([1.0, -1.0, -1.0], device=device, dtype=torch.float16)
        matrix_f16 = torch.diag(diag_val).requires_grad_(True)
        kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix_f16).sum().backward()
        assert torch.isfinite(matrix_f16.grad).all()
        self.assert_close(matrix_f16.grad, expected_grad, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("index", [0, 1, 2])
    @pytest.mark.parametrize("diagonal", [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0)])
    def test_nan_matrix_propagates_nan_4623(self, device, dtype, index, diagonal):
        # A NaN radicand must not be treated as the non-positive safe arm of the #4623 sqrt guard:
        # an invalid (NaN) matrix returns NaN, never a finite, valid-looking quaternion.
        matrix = torch.diag(torch.tensor(diagonal, device=device, dtype=dtype))
        matrix[index, index] = float("nan")
        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(matrix)
        assert torch.isnan(quaternion).all()

    def test_convention_w_is_not_canonicalised_to_non_negative(self, device, dtype):
        # Convention pin: rotation_matrix_to_quaternion picks ONE of the two quaternions that
        # represent the input rotation, and the rule is NOT "return w >= 0". The branch is selected
        # by the sign of the trace:
        #   trace > 0  -> the returned w is >= 0 (0/325 negative over random rotations);
        #   trace <= 0 -> the *dominant* of x, y, z is forced >= 0 and w may come back NEGATIVE
        #                 (6042 of the 12158 such cases in a sweep of 20000 random float64
        #                 rotations -- about half of them, not all).
        # trace = 1 + 2 * cos(theta), so trace <= 0 is exactly theta >= 120 degrees: a caller that
        # assumes a non-negative real part is safe below 120 degrees and wrong for about half of the
        # rotations above it. Both branches are pinned here, each with a rotation whose "natural"
        # quaternion has the opposite sign of w, which is exactly what a canonicalising
        # implementation would not reproduce.
        # Expected values are the true unit quaternions (computed with stdlib below), not the
        # function's own output (which, before #3951 was fixed, carried an extra ~1e-9 from the
        # default eps added inside the sqrt).
        # Snippet used to generate the matrices and the expected quaternions (stdlib only):
        #   import math
        #   n = math.sqrt(14.0)
        #   R = I + sin(theta) * K + (1 - cos(theta)) * K @ K   # Rodrigues, K = skew(axis)
        #   axis, theta = (1 / n, 2 / n, -3 / n), math.radians(170.0)   # trace -0.9696155060244165
        #     R -> [[-0.8430357706541933,  0.4227722475733091, -0.3324970918358584],
        #           [ 0.14431568185875046, -0.4177198235801487, -0.8970413217671823],
        #           [-0.5181348023122309, -0.8042224665289962,  0.29114008820992554]]
        #     the two representatives are +-[0.08715574274765814, 0.2662442321985726,
        #       0.5324884643971451, -0.7987326965957178]; |z| dominates, so the one with z >= 0
        #       is returned and its w is negative
        #   axis, theta = (1 / n, 2 / n, 3 / n), math.radians(60.0)     # trace 2.0
        #     R -> [[ 0.5357142857142858, -0.6229365034008422,  0.5700529070291328],
        #           [ 0.765793646257985,   0.6428571428571429, -0.01716931065742361],
        #           [-0.3557671927434186,  0.4457407392288521,  0.8214285714285714]]
        #     representatives +-[0.8660254037844387, 0.13363062095621217, 0.26726124191242434,
        #       0.40089186286863654]; the w >= 0 one is returned
        rot_trace_negative = torch.tensor(
            [
                [-0.8430357706541933, 0.4227722475733091, -0.3324970918358584],
                [0.14431568185875046, -0.4177198235801487, -0.8970413217671823],
                [-0.5181348023122309, -0.8042224665289962, 0.29114008820992554],
            ],
            device=device,
            dtype=dtype,
        )
        quaternion_trace_negative = kornia.geometry.conversions.rotation_matrix_to_quaternion(rot_trace_negative)
        self.assert_close(
            quaternion_trace_negative,
            torch.tensor(
                [-0.08715574274765814, -0.2662442321985726, -0.5324884643971451, 0.7987326965957178],
                device=device,
                dtype=dtype,
            ),
        )
        assert quaternion_trace_negative[0] < 0.0
        assert quaternion_trace_negative[3] > 0.0

        rot_trace_positive = torch.tensor(
            [
                [0.5357142857142858, -0.6229365034008422, 0.5700529070291328],
                [0.765793646257985, 0.6428571428571429, -0.01716931065742361],
                [-0.3557671927434186, 0.4457407392288521, 0.8214285714285714],
            ],
            device=device,
            dtype=dtype,
        )
        quaternion_trace_positive = kornia.geometry.conversions.rotation_matrix_to_quaternion(rot_trace_positive)
        self.assert_close(
            quaternion_trace_positive,
            torch.tensor(
                [0.8660254037844387, 0.13363062095621217, 0.26726124191242434, 0.40089186286863654],
                device=device,
                dtype=dtype,
            ),
        )
        assert quaternion_trace_positive[0] > 0.0

    def test_convention_returns_a_unit_quaternion_3951(self, device):
        # Contract: the quaternion returned for an exact rotation matrix is a unit quaternion to
        # the precision of the input dtype. Before #3951 was fixed this never held in float64 --
        # the default eps = 1e-8 was added *inside* the sqrt that builds the components, inflating
        # every result. eps now only floors the radicand, so it cannot reach a valid value:
        #   rotation_matrix_to_quaternion(eye(3))  -> [1.0, 0.0, 0.0, 0.0]  (exactly unit)
        # and the worst |‖q‖ - 1| over 20000 random float64 rotations is 6.661338e-16, three ulp.
        # atol 1e-12 sits four orders above that noise floor and three below the 1.25e-09 inflation
        # this used to exhibit, so it still discriminates a regression to the old formula.
        # float64 is hardcoded and the dtype fixture dropped because the inflation was invisible at
        # every other dtype -- float32, float16 and bfloat16 already returned exactly [1, 0, 0, 0]
        # for the identity, and remain bitwise unchanged by the fix. MPS is skipped visibly since
        # it has no float64 at all.
        _skip_if_dtype_unavailable(device, torch.float64)

        quaternion = kornia.geometry.conversions.rotation_matrix_to_quaternion(
            torch.eye(3, device=device, dtype=torch.float64)
        )

        assert abs(quaternion.norm().item() - 1.0) < 1e-12, (
            "kornia#3951: rotation_matrix_to_quaternion did not return a unit quaternion"
        )


class TestQuaternionToRotationMatrix(BaseTester):
    @pytest.mark.parametrize("batch_dims", [(), (1,), (3,), (8,), (1, 1), (5, 6)])
    def test_smoke_batch(self, batch_dims, device, dtype):
        quaternion = torch.zeros(*batch_dims, 4, device=device, dtype=dtype)
        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        assert matrix.shape == (*batch_dims, 3, 3)

    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_convention_output_dtype_equals_input_dtype_3954(self, device, half_dtype):
        # Convention: the output dtype follows the input at every shape, like the rest of the
        # rotation-representation family. Until kornia#3954 was fixed that held for batched input
        # only. The function built its matrix around `one = torch.tensor(1.0)`, a 0-dim float32
        # tensor, and type promotion ranks a dimensioned tensor above a 0-dim one: the components
        # of a batched input therefore outranked the literal and kept their dtype, while the 0-dim
        # components of an unbatched (4,) input tied with it and float32 won the category. The fix
        # makes `one` a Python float, which is a wrapped scalar and does not participate in
        # promotion at all. That mechanism is why this pin is UNBATCHED -- the batched shape passed
        # both before and after and cannot detect the defect. It is carried here as the third
        # assertion anyway, so a fix that special-cased one shape would not satisfy this pin.
        # Two dtype cells because a fix could plausibly handle float16, the common half dtype, and
        # leave bfloat16 upcast. The dtypes are hardcoded and the dtype fixture dropped so both
        # cells run in every test configuration; the skip is explicit so a backend without the
        # dtype reports as skipped rather than failing on a RuntimeError.
        _skip_if_dtype_unavailable(device, half_dtype)

        quaternion = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=half_dtype)

        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)

        assert matrix.dtype == half_dtype, f"kornia#3954: quaternion_to_rotation_matrix returned {matrix.dtype}"
        # torch.eye has no CPU bfloat16 kernel before PyTorch 2.3, while direct tensor construction does (#4051).
        expected = torch.tensor(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), device=device, dtype=half_dtype)
        self.assert_close(matrix, expected)
        assert kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion[None]).dtype == half_dtype

    def test_unit_quaternion(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), device=device, dtype=dtype)
        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(matrix, expected, atol=atol, rtol=rtol)

    def test_x_rotation(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((0.0, 1.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), device=device, dtype=dtype)
        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(matrix, expected, atol=atol, rtol=rtol)

    def test_y_rotation(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor(((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)), device=device, dtype=dtype)
        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(matrix, expected, atol=atol, rtol=rtol)

    def test_z_rotation(self, device, dtype, atol, rtol):
        quaternion = torch.tensor((0.0, 0.0, 0.0, 1.0), device=device, dtype=dtype)
        expected = torch.tensor(((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)), device=device, dtype=dtype)
        matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)
        self.assert_close(matrix, expected, atol=atol, rtol=rtol)

    def test_gradcheck(self, device):
        quaternion = torch.tensor((0.0, 0.0, 0.0, 1.0), device=device, dtype=torch.float64)
        # evaluate function gradient
        self.gradcheck(partial(kornia.geometry.conversions.quaternion_to_rotation_matrix), (quaternion,))

    def test_dynamo(self, device, dtype, torch_optimizer):
        quaternion = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        op = kornia.geometry.conversions.quaternion_to_rotation_matrix
        op_optimized = torch_optimizer(op)

        actual = op_optimized(quaternion)
        expected = op(quaternion)

        self.assert_close(actual, expected)

    def test_convention_quaternion_component_order_is_w_x_y_z(self, device, dtype):
        # Convention pin -- THE trap of this module: quaternions are (w, x, y, z), real part FIRST.
        # (1, 0, 0, 0) is the identity. The (x, y, z, w) misreading of the same four numbers,
        # (0, 0, 0, 1), does not raise and does not return anything obviously wrong -- it returns
        # diag(-1, -1, 1), a perfectly valid 180-degree rotation about z. That is why the
        # counter-literal is pinned alongside the identity: an order swap is silent, and only the
        # second assertion catches it.
        # Snippet used to generate expected (stdlib only, R = I + 2*w*K + 2*K@K with K = skew(v)):
        #   q = (1, 0, 0, 0) -> v = 0, K = 0 -> R = I
        #   q = (0, 0, 0, 1) -> w = 0, v = (0, 0, 1)
        #     K @ K = diag(-1, -1, 0) -> R = I + 2 * diag(-1, -1, 0) = diag(-1, -1, 1)
        real_part_first = kornia.geometry.conversions.quaternion_to_rotation_matrix(
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        )
        self.assert_close(real_part_first, torch.eye(3, device=device, dtype=dtype))

        read_as_xyzw = kornia.geometry.conversions.quaternion_to_rotation_matrix(
            torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtype)
        )
        self.assert_close(read_as_xyzw, torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device, dtype=dtype)))

    def test_convention_double_cover_q_and_minus_q_give_identical_matrices(self, device, dtype):
        # Convention pin: the unit quaternions double-cover SO(3), and every term of the rotation
        # matrix is a product of two quaternion components, so negating the whole quaternion leaves
        # the matrix BIT-identical -- not merely close. torch.equal, not assert_close: the measured
        # max difference is exactly 0.0, and the identity held in 500/500 random float64 draws
        # (seeded torch.Generator(6)) as well as at float32/float16/bfloat16 for the pinned input.
        # The input is non-unit and non-axis-aligned so the pin cannot pass by symmetry.
        quaternion = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype)

        rot = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)

        assert torch.equal(kornia.geometry.conversions.quaternion_to_rotation_matrix(-quaternion), rot)

    def test_convention_non_unit_quaternion_is_normalized_internally(self, device, dtype):
        # Convention pin: quaternion_to_rotation_matrix calls normalize_quaternion on its input
        # first, so a non-unit quaternion is accepted silently and yields the same rotation as its
        # normalised form -- the docstring never says so. Pinned two ways: the returned matrix
        # equals the one built from the unit quaternion (stdlib literal below), and rescaling the
        # input leaves the output bit-identical. The scale factors are powers of two so that the
        # scaling is exact in binary floating point at every dtype (0.001 is not: at bfloat16
        # 0.001 * q rounds differently and the matrices then differ by 1.6e-2).
        # Snippet used to generate expected (stdlib only, q = (1, 2, 3, 4) normalised):
        #   import math
        #   u = [v / math.sqrt(30.0) for v in (1.0, 2.0, 3.0, 4.0)]
        #   nv = math.sqrt(u[1] ** 2 + u[2] ** 2 + u[3] ** 2); theta = 2 * math.atan2(nv, u[0])
        #   Rodrigues([u[i + 1] / nv for i in range(3)], theta) ->
        #     [[-0.666666666666667,   0.13333333333333341, 0.7333333333333334],
        #      [ 0.6666666666666667, -0.3333333333333337,  0.6666666666666669],
        #      [ 0.3333333333333335,  0.9333333333333335,  0.1333333333333333]]
        quaternion = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype)

        rot = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion)

        expected = torch.tensor(
            [
                [-0.666666666666667, 0.13333333333333341, 0.7333333333333334],
                [0.6666666666666667, -0.3333333333333337, 0.6666666666666669],
                [0.3333333333333335, 0.9333333333333335, 0.1333333333333333],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(rot, expected)

        assert torch.equal(kornia.geometry.conversions.quaternion_to_rotation_matrix(2.0 * quaternion), rot)
        assert torch.equal(kornia.geometry.conversions.quaternion_to_rotation_matrix(0.0009765625 * quaternion), rot)

    def test_convention_normalize_quaternion_is_l2_over_the_last_axis(self, device, dtype):
        # Convention pin (normalize_quaternion has no test class of its own; this is its nearest
        # sibling -- quaternion_to_rotation_matrix calls it on every input): it is a plain L2
        # normalisation of the last axis and nothing more. It does NOT reorder, and it does NOT
        # canonicalise the sign, so the whole vector keeps its sign. That makes it the one symbol
        # in this file whose "(x, y, z, w) or (w, x, y, z)" docstring phrasing is actually true:
        # the same four numbers in the other order come back scaled by the same factor, which the
        # third assertion pins.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   [v / math.sqrt(30.0) for v in (1.0, 2.0, 3.0, 4.0)]
        #     -> [0.18257418583505536, 0.3651483716701107, 0.5477225575051661, 0.7302967433402214]
        expected = torch.tensor(
            [0.18257418583505536, 0.3651483716701107, 0.5477225575051661, 0.7302967433402214],
            device=device,
            dtype=dtype,
        )

        out = kornia.geometry.conversions.normalize_quaternion(
            torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype)
        )
        self.assert_close(out, expected)

        out_negated = kornia.geometry.conversions.normalize_quaternion(
            torch.tensor([-1.0, -2.0, -3.0, -4.0], device=device, dtype=dtype)
        )
        self.assert_close(out_negated, -expected)

        out_reversed = kornia.geometry.conversions.normalize_quaternion(
            torch.tensor([4.0, 3.0, 2.0, 1.0], device=device, dtype=dtype)
        )
        self.assert_close(out_reversed, expected.flip(0))

    def test_convention_normalize_quaternion_preserves_float16_subnormal_4021(self, device):
        _skip_if_dtype_unavailable(device, torch.float16)
        quaternion = torch.tensor([5.960464477539063e-08, 0.0, 0.0, 0.0], device=device, dtype=torch.float16)

        out = kornia.geometry.conversions.normalize_quaternion(quaternion)

        assert_close(out, torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float16))

    @pytest.mark.parametrize("quaternion_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_convention_normalize_quaternion_floors_the_norm_at_eps_3952(self, device, quaternion_dtype):
        # Convention (kornia#3952, kept by maintainer decision): the divisor is the norm floored at
        # eps, so a quaternion below eps comes back as q / eps rather than a unit quaternion, and the
        # zero quaternion comes back as zeros. Two cells:
        #   (1) ||q|| = 1e-13 with eps = 1e-12 comes back as [0.1, 0, 0, 0] (not float16, which
        #       cannot represent the input);
        #   (2) the zero quaternion comes back as zeros.
        # The dtypes are hardcoded so the float16 cell runs in every test configuration.
        # Snippet used to generate expected (torch, cpu, float64):
        #   normalize_quaternion(torch.tensor([1e-13, 0., 0., 0.], dtype=torch.float64), eps=1e-12)
        #     -> [0.1, 0.0, 0.0, 0.0]
        _skip_if_dtype_unavailable(device, quaternion_dtype)
        normalize_quaternion = kornia.geometry.conversions.normalize_quaternion

        if quaternion_dtype != torch.float16:
            sub_eps = normalize_quaternion(
                torch.tensor([1e-13, 0.0, 0.0, 0.0], device=device, dtype=quaternion_dtype), eps=1e-12
            )
            assert_close(
                sub_eps,
                torch.tensor([0.1, 0.0, 0.0, 0.0], device=device, dtype=quaternion_dtype),
                msg=_issue_msg("kornia#3952 convention: a sub-eps quaternion must come back as q / eps"),
            )
        zero = torch.zeros(4, device=device, dtype=quaternion_dtype)
        assert_close(
            normalize_quaternion(zero),
            zero,
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the zero quaternion must pass through unchanged"),
        )

    @pytest.mark.parametrize("quaternion_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_convention_normalize_quaternion_eps_zero_gives_nan_at_zero(self, device, quaternion_dtype):
        # eps=0.0 disables the guard: the zero quaternion is divided by its zero norm and returns
        # NaN at every dtype, float16 included.
        _skip_if_dtype_unavailable(device, quaternion_dtype)

        out = kornia.geometry.conversions.normalize_quaternion(
            torch.zeros(4, device=device, dtype=quaternion_dtype), eps=0.0
        )

        assert torch.isnan(out).all()

    def test_float16_gradient_normalize_quaternion_zeros4_4623(self, device):
        # Issue #4623: float16 gradient of normalize_quaternion at zeros(4) must be finite and zero.
        q_f16 = torch.zeros(4, device=device, dtype=torch.float16, requires_grad=True)
        kornia.geometry.conversions.normalize_quaternion(q_f16).sum().backward()
        assert torch.isfinite(q_f16.grad).all()
        self.assert_close(q_f16.grad, torch.zeros(4, device=device, dtype=torch.float16), atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("eps", [1e-12, 1e-3])
    def test_normalize_quaternion_zero_gradient_is_one_over_eps(self, device, dtype, eps):
        # Below eps normalize_quaternion is q / eps, so its derivative at q = 0 is I / eps, as on main (F.normalize).
        # Only float16 with an eps whose reciprocal overflows (the #4623 case) substitutes a zero gradient.
        q = torch.zeros(4, device=device, dtype=dtype, requires_grad=True)
        kornia.geometry.conversions.normalize_quaternion(q, eps=eps).sum().backward()
        if dtype == torch.float16 and eps * 65504.0 < 1.0:
            expected = torch.zeros(4, device=device, dtype=dtype)
        else:
            expected = torch.full((4,), 1.0 / eps, device=device, dtype=dtype)
        self.assert_close(q.grad, expected)

    def test_normalize_quaternion_eps_zero_gradient_4623(self, device, dtype):
        # Issue #4623: normalize_quaternion(q, eps=0.0) on non-zero q must give finite, correct gradients across dtypes.
        q = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, dtype=dtype, requires_grad=True)
        out = kornia.geometry.conversions.normalize_quaternion(q, eps=0.0)
        out.sum().backward()
        expected = torch.tensor(
            [0.12171695447104882, 0.06085847723552441, -2.7755575615628914e-17, -0.06085847723552441],
            device=device,
            dtype=dtype,
        )
        assert torch.isfinite(q.grad).all()
        self.assert_close(q.grad, expected, atol=1e-3, rtol=1e-3)

        # Confirm zeros(4) with eps=0.0 still returns all-NaN on the forward pass (the documented eps=0.0 behavior).
        zero_out = kornia.geometry.conversions.normalize_quaternion(torch.zeros(4, device=device, dtype=dtype), eps=0.0)
        assert torch.isnan(zero_out).all()

    @pytest.mark.parametrize("eps", [1e-12, 0.0])
    def test_normalize_quaternion_nan_propagates_4623(self, device, dtype, eps):
        # A NaN norm is not a zero norm: NaN in gives NaN out, and the downstream rotation
        # matrix stays NaN instead of becoming the identity.
        q = torch.tensor([float("nan"), 1.0, 2.0, 3.0], device=device, dtype=dtype)
        assert torch.isnan(kornia.geometry.conversions.normalize_quaternion(q, eps=eps)).all()
        assert torch.isnan(kornia.geometry.conversions.quaternion_to_rotation_matrix(q)).all()

    def test_convention_zero_quaternion_gives_the_identity_matrix_3952(self, device, dtype):
        # Convention (kornia#3952, kept by maintainer decision): normalize_quaternion returns the zero
        # vector unchanged for a zero input (cell 2 of the convention above), so
        # quaternion_to_rotation_matrix(zeros(4)) evaluates 1 - 0 on the diagonal and returns the
        # identity rather than raising. Pinned separately from the normalize_quaternion cells because
        # quaternion_to_rotation_matrix could also change it with a guard of its own.
        # Snippet used to generate expected (torch only, executed on cpu at every floating dtype):
        #   quaternion_to_rotation_matrix(torch.zeros(4, dtype=torch.float64))
        #     -> [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        out = kornia.geometry.conversions.quaternion_to_rotation_matrix(torch.zeros(4, device=device, dtype=dtype))

        assert_close(
            out,
            torch.eye(3, device=device, dtype=dtype),
            msg=_issue_msg("kornia#3952 convention: the zero quaternion must map to the identity matrix"),
        )


class TestQuaternionLogToExp(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 3, 8])
    def test_smoke_batch(self, batch_size, device, dtype):
        quaternion_log = torch.zeros(batch_size, 3, device=device, dtype=dtype)
        quaternion_exp = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log)
        assert quaternion_exp.shape == (batch_size, 4)

    def test_unit_quaternion(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_log = torch.tensor((0.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion_exp = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log, eps=eps)
        self.assert_close(quaternion_exp, expected, atol=atol, rtol=rtol)

    def test_pi_quaternion_x(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        one = torch.tensor(1.0, device=device, dtype=dtype)
        quaternion_log = torch.tensor((1.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((torch.cos(one), torch.sin(one), 0.0, 0.0), device=device, dtype=dtype)
        quaternion_exp = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log, eps=eps)
        self.assert_close(quaternion_exp, expected, atol=atol, rtol=rtol)

    def test_pi_quaternion_y(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        one = torch.tensor(1.0, device=device, dtype=dtype)
        quaternion_log = torch.tensor((0.0, 1.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((torch.cos(one), 0.0, torch.sin(one), 0.0), device=device, dtype=dtype)
        quaternion_exp = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log, eps=eps)
        self.assert_close(quaternion_exp, expected, atol=atol, rtol=rtol)

    def test_pi_quaternion_z(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        one = torch.tensor(1.0, device=device, dtype=dtype)
        quaternion_log = torch.tensor((0.0, 0.0, 1.0), device=device, dtype=dtype)
        expected = torch.tensor((torch.cos(one), 0.0, 0.0, torch.sin(one)), device=device, dtype=dtype)
        quaternion_exp = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log, eps=eps)
        self.assert_close(quaternion_exp, expected, atol=atol, rtol=rtol)

    def test_back_and_forth(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_log = torch.tensor((1.0, 0.0, 0.0), device=device, dtype=dtype)

        quaternion_exp = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log, eps=eps)
        quaternion_log_hat = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        self.assert_close(quaternion_log, quaternion_log_hat, atol=atol, rtol=rtol)

    def test_gradcheck(self, device):
        dtype = torch.float64
        eps = torch.finfo(dtype).eps
        quaternion = torch.tensor((0.0, 0.0, 1.0), device=device, dtype=dtype)
        # evaluate function gradient
        self.gradcheck(partial(kornia.geometry.conversions.quaternion_log_to_exp, eps=eps), (quaternion,))

    def test_dynamo(self, device, dtype, torch_optimizer):
        quaternion = torch.tensor((0.0, 0.0, 1.0), device=device, dtype=dtype)
        op = kornia.geometry.conversions.quaternion_log_to_exp
        op_optimized = torch_optimizer(op)

        actual = op_optimized(quaternion)
        expected = op(quaternion)

        self.assert_close(actual, expected)

    def test_convention_exp_of_v_equals_axis_angle_to_quaternion_of_twice_v(self, device, dtype):
        # Convention pin: the log quaternion is (theta / 2) * axis, NOT the axis-angle vector, so
        # the exponential map is exactly axis_angle_to_quaternion applied to 2 * v. A caller that
        # feeds an axis-angle vector straight into quaternion_log_to_exp gets a rotation of half
        # the intended angle, silently. The size contract of the pair is pinned alongside:
        # (*, 3) -> (*, 4) here, (*, 4) -> (*, 3) in quaternion_exp_to_log.
        # Snippet used to generate expected (stdlib only, v = (0.15, 0.2, 0.25), theta = 2 * |v|):
        #   import math
        #   th = math.sqrt(0.15 ** 2 + 0.2 ** 2 + 0.25 ** 2) * 2   # 0.7071067811865476
        #   ax = [x / (th / 2) for x in (0.15, 0.2, 0.25)]
        #   [math.cos(th / 2)] + [math.sin(th / 2) * a for a in ax]
        #     -> [0.9381483350397287, 0.14689447322208307, 0.19585929762944412, 0.24482412203680515]
        # assert_close and not torch.equal: the two routes agree bit-for-bit at float64, float32
        # and float16 for this input, but that is an accident of the input -- over 500 random
        # float64 vectors (seeded torch.Generator(4)) only 142/500 are bit-identical (worst
        # difference 4.440892098500626e-16), and at bfloat16 the pinned input already differs by
        # 9.765625e-04 because ||2v|| / 2 and ||v|| round apart.
        log_quaternion = torch.tensor([0.15, 0.2, 0.25], device=device, dtype=dtype)

        out = kornia.geometry.conversions.quaternion_log_to_exp(log_quaternion)

        self.assert_close(
            out,
            torch.tensor(
                [0.9381483350397287, 0.14689447322208307, 0.19585929762944412, 0.24482412203680515],
                device=device,
                dtype=dtype,
            ),
        )
        self.assert_close(out, kornia.geometry.conversions.axis_angle_to_quaternion(2.0 * log_quaternion))

        assert kornia.geometry.conversions.quaternion_log_to_exp(
            torch.zeros(2, 5, 3, device=device, dtype=dtype)
        ).shape == (2, 5, 4)

    def test_convention_exp_real_part_is_cosine_of_the_norm(self, device, dtype):
        # Convention pin: the exponential map returns w = cos(||v||) and (x, y, z) = sin(||v||) * v
        # / ||v||, so it is NOT restricted to the w >= 0 half of the double cover: any ||v|| > pi/2
        # (i.e. any rotation past 180 degrees, since theta = 2 * ||v||) lands in the w < 0 half.
        # Pinned at ||v|| = 2 rad, where w is clearly negative; the output is still a unit
        # quaternion, which the norm assertion states.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   math.cos(2.0), math.sin(2.0) -> (-0.4161468365471424, 0.9092974268256817)
        out = kornia.geometry.conversions.quaternion_log_to_exp(
            torch.tensor([0.0, 0.0, 2.0], device=device, dtype=dtype)
        )

        self.assert_close(
            out,
            torch.tensor([-0.4161468365471424, 0.0, 0.0, 0.9092974268256817], device=device, dtype=dtype),
        )
        self.assert_close(out.norm(), torch.tensor(1.0, device=device, dtype=dtype))

    def test_convention_exp_of_log_is_the_identity_except_at_minus_one(self, device, dtype):
        # Convention pin (domain fact of the map, not a defect): quaternion_log_to_exp composed
        # with quaternion_exp_to_log is the identity, with exactly one exception -- the pure-real
        # quaternion (-1, 0, 0, 0), whose log is genuinely the origin in this parametrisation, so
        # the round-trip returns the OTHER half of the double cover, (1, 0, 0, 0). The sign of a
        # non-zero vector part is preserved, which is what the third case pins: (-1, 0, 0, -1)/
        # sqrt(2) comes back as itself and is not flipped to its positive-w twin.
        # Snippet used to generate expected (stdlib only):
        #   exp(log(q)) = q for every unit q except q = (-1, 0, 0, 0)
        #   1 / math.sqrt(2.0) -> 0.7071067811865476
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        exp_to_log = kornia.geometry.conversions.quaternion_exp_to_log
        log_to_exp = kornia.geometry.conversions.quaternion_log_to_exp

        self.assert_close(log_to_exp(exp_to_log(identity)), identity)
        self.assert_close(log_to_exp(exp_to_log(-identity)), identity)

        half_turn = torch.tensor([-0.7071067811865476, 0.0, 0.0, -0.7071067811865476], device=device, dtype=dtype)
        self.assert_close(log_to_exp(exp_to_log(half_turn)), half_turn)

    def test_convention_log_to_exp_of_the_origin_is_the_identity_in_float16_3966(self, device):
        # The exponential map of the zero vector is the identity quaternion in float16 too: the
        # computation runs in float32, where the default eps = 1e-8 is representable (in float16 it
        # underflows to 0 and the vector part would be 0 / 0). float16 is hardcoded so the pin runs
        # in every test configuration.
        _skip_if_dtype_unavailable(device, torch.float16)

        out = kornia.geometry.conversions.quaternion_log_to_exp(torch.zeros(3, device=device, dtype=torch.float16))

        assert_close(
            out,
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float16),
            msg=_issue_msg("kornia#3966: quaternion_log_to_exp of the float16 origin is not the identity"),
        )


class TestQuaternionExpToLog(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 3, 8])
    def test_smoke_batch(self, batch_size, device, dtype):
        eps = torch.finfo(dtype).eps
        quaternion_exp = torch.zeros(batch_size, 4, device=device, dtype=dtype)
        quaternion_log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        assert quaternion_log.shape == (batch_size, 3)

    def test_unit_quaternion(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_exp = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion_log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        self.assert_close(quaternion_log, expected, atol=atol, rtol=rtol)

    def test_pi_quaternion_x(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_exp = torch.tensor((0.0, 1.0, 0.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((kornia.pi / 2.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion_log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        self.assert_close(quaternion_log, expected, atol=atol, rtol=rtol)

    def test_pi_quaternion_y(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_exp = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        expected = torch.tensor((0.0, kornia.pi / 2.0, 0.0), device=device, dtype=dtype)
        quaternion_log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        self.assert_close(quaternion_log, expected, atol=atol, rtol=rtol)

    def test_pi_quaternion_z(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_exp = torch.tensor((0.0, 0.0, 0.0, 1.0), device=device, dtype=dtype)
        expected = torch.tensor((0.0, 0.0, kornia.pi / 2.0), device=device, dtype=dtype)
        quaternion_log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        self.assert_close(quaternion_log, expected, atol=atol, rtol=rtol)

    def test_back_and_forth(self, device, dtype, atol, rtol):
        eps = torch.finfo(dtype).eps
        quaternion_exp = torch.tensor((0.0, 1.0, 0.0, 0.0), device=device, dtype=dtype)
        quaternion_log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion_exp, eps=eps)
        quaternion_exp_hat = kornia.geometry.conversions.quaternion_log_to_exp(quaternion_log, eps=eps)
        self.assert_close(quaternion_exp, quaternion_exp_hat, atol=atol, rtol=rtol)

    def test_gradcheck(self, device):
        dtype = torch.float64
        eps = torch.finfo(dtype).eps
        quaternion = torch.tensor((0.0, 1.0, 0.0, 0.0), device=device, dtype=dtype)
        # evaluate function gradient
        self.gradcheck(partial(kornia.geometry.conversions.quaternion_exp_to_log, eps=eps), (quaternion,))

    def test_convention_gradient_is_finite_at_the_acos_boundary_4007(self, device, dtype):
        # #4007: d(acos)/dw = -1/sqrt(1-w^2) is unbounded at w = +-1, which the identity
        # quaternion (1,0,0,0) hits exactly; multiplied by its exactly-zero vector part, that
        # used to give 0 * inf = nan on every backward pass through the single most common
        # optimization starting point. acos returns -inf at the boundary on every supported torch
        # version; what differs is clamp's backward -- pass-through on <= 2.9.1, zero on 2.14 --
        # so it is the torch 2.5.1 leg of the CI matrix that discriminates. Run on base, this
        # fails under 2.5.1 and passes under 2.14, where clamp already zeroes the -inf before it
        # reaches the multiply.
        eps = torch.finfo(dtype).eps
        fn = partial(kornia.geometry.conversions.quaternion_exp_to_log, eps=eps)

        identity = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype, requires_grad=True)
        fn(identity).sum().backward()
        assert bool(torch.isfinite(identity.grad).all()), identity.grad

        antipode = torch.tensor((-1.0, 0.0, 0.0, 0.0), device=device, dtype=dtype, requires_grad=True)
        fn(antipode).sum().backward()
        assert bool(torch.isfinite(antipode.grad).all()), antipode.grad

        # non-unit input at the same boundary, with a nonzero vector part: not a rotation, so no
        # limit argument makes its gradient meaningful, but it must still not be nan/inf.
        non_unit = torch.tensor((1.0, 0.1, 0.0, 0.0), device=device, dtype=dtype, requires_grad=True)
        fn(non_unit).sum().backward()
        assert bool(torch.isfinite(non_unit.grad).all()), non_unit.grad

        # the zero quaternion: atan2's derivative is 0/0 at (0, 0) -- nan on torch 2.5.1, 0 on
        # 2.14 -- so this cell, too, discriminates on the 2.5.1 leg (kornia#3953 switched to atan2).
        origin = torch.zeros(4, device=device, dtype=dtype, requires_grad=True)
        origin_log = fn(origin)
        origin_log.sum().backward()
        self.assert_close(origin_log.detach(), torch.zeros(3, device=device, dtype=dtype))
        assert bool(torch.isfinite(origin.grad).all()), origin.grad

        # atan2(||v||, w) changes no forward value on unit input: the identity's log is all zeros,
        # and off the boundary it equals the acos(w) expression the function used before
        # kornia#3953.
        expected_identity = torch.tensor((0.0, 0.0, 0.0), device=device, dtype=dtype)
        self.assert_close(fn(identity.detach()), expected_identity)

        near_boundary = kornia.geometry.conversions.normalize_quaternion(
            torch.tensor((1.0 - eps, 0.1, 0.0, 0.0), device=device, dtype=dtype)
        )
        work_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        work = kornia.geometry.conversions.normalize_quaternion(near_boundary.to(work_dtype))
        unguarded = (
            work[1:4]
            * work[0:1].clamp(min=-1.0, max=1.0).acos()
            / work[1:4].norm(p=2, dim=-1, keepdim=True).clamp(min=eps)
        ).to(dtype)
        self.assert_close(fn(near_boundary), unguarded)

    @pytest.mark.parametrize("w", [1.0, 2.0, 0.5])
    def test_gradient_at_a_zero_vector_part_is_the_limit_6207(self, device, w):
        # At v = 0 the log was v * 0 / eps, so its gradient with respect to v was 0 instead of the limit I / w of the
        # map log(q) ~ v / w: a rotation fitted through the log map from the identity never moved.
        _skip_if_dtype_unavailable(device, torch.float64)
        quaternion = torch.tensor([w, 0.0, 0.0, 0.0], device=device, dtype=torch.float64)
        jac = torch.autograd.functional.jacobian(kornia.geometry.conversions.quaternion_exp_to_log, quaternion)
        expected = torch.cat([torch.zeros(3, 1, dtype=torch.float64), torch.eye(3, dtype=torch.float64) / w], dim=1)
        self.assert_close(jac, expected.to(device), atol=0, rtol=0)

    @pytest.mark.parametrize("x", [1e-12, 1e-9, 9.9e-9])
    def test_eps_band_keeps_value_and_gradient_6207(self, device, x):
        # Below eps the clamp returned v * theta / eps, so (1, 1e-9, 0, 0) gave 1e-10 with d log_x / dx = 0.2. For
        # w = 1 the log of (1, x, 0, 0) is atan(x) along x, which is x to float64 precision here, with derivative 1.
        _skip_if_dtype_unavailable(device, torch.float64)
        quaternion = torch.tensor([1.0, x, 0.0, 0.0], device=device, dtype=torch.float64)
        log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion)
        self.assert_close(log, torch.tensor([x, 0.0, 0.0], device=device, dtype=torch.float64), atol=0, rtol=1e-12)
        jac = torch.autograd.functional.jacobian(kornia.geometry.conversions.quaternion_exp_to_log, quaternion)
        self.assert_close(jac[:, 1:], torch.eye(3, device=device, dtype=torch.float64), atol=1e-12, rtol=0)
        self.gradcheck(kornia.geometry.conversions.quaternion_exp_to_log, (quaternion[None],))

    def test_eps_still_clamps_for_non_positive_w_6207(self, device, dtype):
        # The clamp is kept for w <= 0: the antipode of the identity still comes back as the identity's log.
        _skip_if_dtype_unavailable(device, dtype)
        quaternion = torch.tensor([-1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        log = kornia.geometry.conversions.quaternion_exp_to_log(quaternion)
        self.assert_close(log, torch.zeros(3, device=device, dtype=dtype))

    def test_gradcheck_at_the_identity_6207(self, device):
        quaternion = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float64)
        self.gradcheck(kornia.geometry.conversions.quaternion_exp_to_log, (quaternion,))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="the fit needs float32 or float64 steps")
    def test_fit_from_the_identity_moves_6207(self, device, dtype):
        _skip_if_dtype_unavailable(device, dtype)
        target = torch.tensor([0.1, -0.2, 0.3], device=device, dtype=dtype)
        quaternion = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype, requires_grad=True)
        optimizer = torch.optim.SGD([quaternion], lr=0.5)
        for _ in range(50):
            optimizer.zero_grad()
            ((kornia.geometry.conversions.quaternion_exp_to_log(quaternion) - target) ** 2).sum().backward()
            optimizer.step()
        self.assert_close(
            kornia.geometry.conversions.quaternion_exp_to_log(quaternion.detach()), target, atol=1e-4, rtol=0
        )

    def test_dynamo(self, device, dtype, torch_optimizer):
        quaternion = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        op = kornia.geometry.conversions.quaternion_exp_to_log
        op_optimized = torch_optimizer(op)

        actual = op_optimized(quaternion)
        expected = op(quaternion)

        self.assert_close(actual, expected)

    def test_convention_log_is_half_the_axis_angle_on_the_w_positive_half(self, device, dtype):
        # Convention pin: the log quaternion is (theta / 2) * axis, i.e. exactly half the
        # axis-angle vector -- so quaternion_exp_to_log(q) == quaternion_to_axis_angle(q) / 2, but
        # ONLY on the w >= 0 half. The two functions treat the double cover differently:
        # quaternion_to_axis_angle collapses q and -q onto the same |theta| <= pi vector, while
        # quaternion_exp_to_log takes the angle atan2(||u||, w) of the quaternion as given (acos(w) for
        # a unit one, u the vector part) and returns (pi - theta/2) along the negated axis for w < 0.
        # The second half of this pin states that divergence explicitly,
        # because "log is half the axis-angle" is false without the restriction: over 500 random
        # float64 unit quaternions (seeded torch.Generator(3)) the two agree to 4.44e-16 on the
        # 243 with w >= 0 and disagree by up to 3.1367975802888637 on the 257 with w < 0.
        # The size contract (*, 4) -> (*, 3) is pinned alongside.
        # Snippet used to generate expected (stdlib only, axis_angle = (0.3, 0.4, 0.5)):
        #   import math
        #   v = [0.15, 0.2, 0.25]                       # = axis_angle / 2, the expected log
        #   nv = math.sqrt(sum(x * x for x in v))       # 0.3535533905932738
        #   q = [math.cos(nv)] + [math.sin(nv) * x / nv for x in v]
        #     -> [0.9381483350397287, 0.14689447322208307, 0.19585929762944412, 0.24482412203680515]
        #   for -q the log is (nv - pi) * axis:
        #   [-(math.pi - nv) * (x / nv) for x in v]
        #     -> [-1.1828648814475096, -1.5771531752633463, -1.9714414690791828]
        quaternion = torch.tensor(
            [0.9381483350397287, 0.14689447322208307, 0.19585929762944412, 0.24482412203680515],
            device=device,
            dtype=dtype,
        )

        out = kornia.geometry.conversions.quaternion_exp_to_log(quaternion)

        self.assert_close(out, torch.tensor([0.15, 0.2, 0.25], device=device, dtype=dtype))
        self.assert_close(out, kornia.geometry.conversions.quaternion_to_axis_angle(quaternion) / 2.0)

        out_negated = kornia.geometry.conversions.quaternion_exp_to_log(-quaternion)
        self.assert_close(
            out_negated,
            torch.tensor([-1.1828648814475096, -1.5771531752633463, -1.9714414690791828], device=device, dtype=dtype),
        )

        assert kornia.geometry.conversions.quaternion_exp_to_log(
            torch.zeros(2, 5, 4, device=device, dtype=dtype)
        ).shape == (2, 5, 3)

    def test_convention_log_of_exp_is_exact_below_pi_and_wraps_above(self, device, dtype):
        # Convention pin (domain fact of the map, not a defect): quaternion_exp_to_log composed
        # with quaternion_log_to_exp reproduces its input only for 0 < ||v|| < pi. Above pi the
        # rotation has passed a full turn (theta = 2 * ||v||) and the result wraps into
        # ||v|| - 2*pi, i.e. it comes back with the OPPOSITE sign, which the second case pins:
        # a caller doing exp/log arithmetic on large vectors must reduce the norm itself.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   the round-trip is the identity for ||v|| < pi -> [0.0, 0.0, 1.0]
        #   math.pi + 0.5 - 2 * math.pi -> -2.641592653589793
        exp_to_log = kornia.geometry.conversions.quaternion_exp_to_log
        log_to_exp = kornia.geometry.conversions.quaternion_log_to_exp

        below_pi = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
        self.assert_close(exp_to_log(log_to_exp(below_pi)), below_pi)

        above_pi = torch.tensor([0.0, 0.0, 3.641592653589793], device=device, dtype=dtype)
        self.assert_close(
            exp_to_log(log_to_exp(above_pi)),
            torch.tensor([0.0, 0.0, -2.641592653589793], device=device, dtype=dtype),
        )

    def test_convention_log_of_exp_collapses_to_zero_at_pi_in_float64(self, device):
        # Convention pin (domain fact of the map): at exactly ||v|| = pi the exponential map lands
        # on (-1, 0, 0, 0), whose log genuinely IS the origin in this parametrisation, so the
        # round-trip collapses to ~0 instead of returning pi -- the one interior point where the
        # log/exp pair is not invertible. float64 is hardcoded and the dtype fixture dropped
        # because the collapse needs cos(||v||) to round to exactly -1 and the vector part to fall
        # below the eps clamp, which only happens at float64.
        # Snippet used to generate expected (stdlib only):
        #   math.cos(math.pi), math.sin(math.pi) -> (-1.0, 1.2246467991473532e-16)
        # atol 1e-7 pins the collapse (an error of pi against the input) without pinning the
        # residue itself.
        _skip_if_dtype_unavailable(device, torch.float64)

        at_pi = torch.tensor([0.0, 0.0, 3.141592653589793], device=device, dtype=torch.float64)

        out = kornia.geometry.conversions.quaternion_exp_to_log(
            kornia.geometry.conversions.quaternion_log_to_exp(at_pi)
        )

        self.assert_close(out, torch.zeros(3, device=device, dtype=torch.float64), atol=1e-7, rtol=0.0)

    def test_convention_exp_to_log_normalizes_its_input_3953(self, device, dtype):
        # Intended behavior: the log of a quaternion depends only on the rotation it represents, so
        # a rescaled quaternion gives the same answer -- which is what its scale-safe siblings do
        # (quaternion_to_rotation_matrix normalises internally, quaternion_to_axis_angle is
        # homogeneous by construction; both are pinned above).
        quaternion = torch.tensor([0.5, 0.5, 0.0, 0.0], device=device, dtype=dtype)

        out = kornia.geometry.conversions.quaternion_exp_to_log(quaternion, eps=1e-8)

        assert_close(
            out,
            torch.tensor([0.7853981633974484, 0.0, 0.0], device=device, dtype=dtype),
            msg=_issue_msg("kornia#3953: quaternion_exp_to_log did not normalise its input"),
        )

    def test_convention_exp_to_log_of_rescaled_quaternions_3953(self, device, dtype):
        # Convention pin for kornia#3953: a non-unit input gives the log of its normalisation.
        # Two cells:
        #   (1) q = (0.5, 0.5, 0, 0) returns acos(1/sqrt(2)) = 0.7853981633974484;
        #   (2) q = (2, 0, 0, 0) returns the origin under normalisation (the normalised input
        #       is the identity, whose log is the origin).
        # eps is passed explicitly so the literals do not silently track a later change of the default.
        exp_to_log = kornia.geometry.conversions.quaternion_exp_to_log

        scaled_down = exp_to_log(torch.tensor([0.5, 0.5, 0.0, 0.0], device=device, dtype=dtype), eps=1e-8)
        scaled_up = exp_to_log(torch.tensor([2.0, 0.0, 0.0, 0.0], device=device, dtype=dtype), eps=1e-8)

        assert_close(
            scaled_down,
            torch.tensor([0.7853981633974484, 0.0, 0.0], device=device, dtype=dtype),
            msg=_issue_msg("kornia#3953: quaternion_exp_to_log normalises its input"),
        )
        assert_close(
            scaled_up,
            torch.zeros(3, device=device, dtype=dtype),
            msg=_issue_msg("kornia#3953: quaternion_exp_to_log of over-scaled identity is the origin"),
        )

    def test_convention_exp_to_log_of_the_identity_is_the_origin_in_float16_3966(self, device):
        # The log of the identity quaternion is the origin in float16 too: the computation runs in
        # float32, where the default eps = 1e-8 is representable (in float16 it underflows to 0 and
        # the log would be acos(1) * 0 / 0). float16 is hardcoded so the pin runs in every test
        # configuration.
        _skip_if_dtype_unavailable(device, torch.float16)

        identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float16)

        out = kornia.geometry.conversions.quaternion_exp_to_log(identity)

        assert_close(
            out,
            torch.zeros(3, device=device, dtype=torch.float16),
            msg=_issue_msg("kornia#3966: quaternion_exp_to_log of the float16 identity is not the origin"),
        )


class TestAngleAxisToRotationMatrix(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_rand_axis_angle_gradcheck(self, batch_size, device, atol, rtol):
        dtype = torch.float64
        # generate input data
        axis_angle = torch.rand(batch_size, 3, device=device, dtype=dtype)
        eye_batch = eye_like(3, axis_angle)

        # apply transform
        rotation_matrix = kornia.geometry.conversions.axis_angle_to_rotation_matrix(axis_angle)

        rotation_matrix_eye = torch.matmul(rotation_matrix, rotation_matrix.transpose(-2, -1))
        self.assert_close(rotation_matrix_eye, eye_batch, atol=atol, rtol=rtol)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.axis_angle_to_rotation_matrix, (axis_angle,))

    def test_convention_gradient_is_finite_near_the_identity(self, device, dtype):
        # Small angles take the Taylor branch, but torch.where still backpropagates through the discarded
        # Rodrigues branch, whose sqrt(theta2) had a `clamp(min=1e-12)` floor. In float16 that floor is 0, so
        # the gradient was nan wherever theta2 reached 0 there: the identity, and [1e-4, 0, 0] whose theta2 of
        # 1e-8 underflows. The third row's theta2 of 2.9e-07 is a float16 subnormal, so it was already finite.
        # At the identity d(sum R)/dv is the sum of the skew matrix [v]x, which is 0; the other two rows are a
        # float64 torch.matrix_exp reference, and pinning them keeps this from passing on any finite gradient.
        axis_angle = torch.tensor(
            [[0.0, 0.0, 0.0], [1e-4, 0.0, 0.0], [0.0, 5e-4, 2e-4]], device=device, dtype=dtype, requires_grad=True
        )
        kornia.geometry.conversions.axis_angle_to_rotation_matrix(axis_angle).sum().backward()
        assert bool(torch.isfinite(axis_angle.grad).all()), axis_angle.grad
        self.assert_close(axis_angle.grad[0], torch.zeros(3, device=device, dtype=dtype))
        self.assert_close(
            axis_angle.grad[1:],
            torch.tensor([[-2e-4, 1e-4, 1e-4], [7e-4, -8e-4, 1e-4]], device=device, dtype=dtype),
            rtol=1e-2,
            atol=1e-6,
        )

    def test_axis_angle_to_rotation_matrix(self, device, dtype, atol, rtol):
        rmat_1 = torch.tensor(
            (
                (-0.30382753, -0.95095137, -0.05814062),
                (-0.71581715, 0.26812278, -0.64476041),
                (0.62872461, -0.15427791, -0.76217038),
            ),
            device=device,
            dtype=dtype,
        )
        rvec_1 = torch.tensor((1.50485376, -2.10737739, 0.7214174), device=device, dtype=dtype)

        rmat_2 = torch.tensor(
            (
                (0.6027768, -0.79275544, -0.09054801),
                (-0.67915707, -0.56931658, 0.46327563),
                (-0.41881476, -0.21775548, -0.88157628),
            ),
            device=device,
            dtype=dtype,
        )
        rvec_2 = torch.tensor((-2.44916812, 1.18053411, 0.4085298), device=device, dtype=dtype)
        rmat = torch.stack((rmat_2, rmat_1), dim=0)
        rvec = torch.stack((rvec_2, rvec_1), dim=0)

        self.assert_close(kornia.geometry.conversions.axis_angle_to_rotation_matrix(rvec), rmat, atol=atol, rtol=rtol)

    def test_convention_positive_angle_about_z_maps_x_to_y(self, device, dtype):
        # Convention pin (covers quaternion_to_rotation_matrix too -- both routes to a rotation
        # matrix in this module must agree): rotations follow the right-hand rule, so a positive
        # angle about +z takes x_hat to y_hat and the matrix is
        # [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]], NOT its transpose. Pinned at theta = 0.6 rad
        # rather than a quarter turn so that a transposed or sign-flipped implementation cannot
        # slip through on symmetry, and the mapped basis vector is asserted as well as the matrix
        # so the claim is stated the way a reader will use it.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   math.cos(0.6), math.sin(0.6) -> (0.8253356149096783, 0.5646424733950354)
        #   the same rotation as a quaternion, (cos(0.3), 0, 0, sin(0.3))
        #     -> (0.955336489125606, 0.0, 0.0, 0.29552020666133955)
        expected = torch.tensor(
            [
                [0.8253356149096783, -0.5646424733950354, 0.0],
                [0.5646424733950354, 0.8253356149096783, 0.0],
                [0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        expected_x_maps_to = torch.tensor([0.8253356149096783, 0.5646424733950354, 0.0], device=device, dtype=dtype)
        x_hat = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)

        rot_from_axis_angle = kornia.geometry.conversions.axis_angle_to_rotation_matrix(
            torch.tensor([[0.0, 0.0, 0.6]], device=device, dtype=dtype)
        )[0]
        self.assert_close(rot_from_axis_angle, expected)
        self.assert_close(rot_from_axis_angle @ x_hat, expected_x_maps_to)

        rot_from_quaternion = kornia.geometry.conversions.quaternion_to_rotation_matrix(
            torch.tensor([0.955336489125606, 0.0, 0.0, 0.29552020666133955], device=device, dtype=dtype)
        )
        self.assert_close(rot_from_quaternion, expected)
        self.assert_close(rot_from_quaternion @ x_hat, expected_x_maps_to)

    def test_convention_axis_angle_is_in_radians(self, device, dtype):
        # Convention pin: the axis-angle vector's magnitude is an angle in RADIANS. This is the
        # trap that separates this family from angle_to_rotation_matrix in the same module, which
        # reads DEGREES (see TestRadDegConversions.test_convention_angle_to_rotation_matrix_takes_
        # degrees) -- the two live a few hundred lines apart and neither says so in its signature.
        # pi/2 gives the quarter turn; feeding 90 in the belief that it is degrees gives cos/sin of
        # 90 radians instead, a rotation of roughly 152 degrees that is nowhere near a quarter turn.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   math.cos(math.pi / 2), math.sin(math.pi / 2) -> (6.123233995736766e-17, 1.0)
        #   math.cos(90.0), math.sin(90.0) -> (-0.4480736161291702, 0.8939966636005579)
        quarter_turn = kornia.geometry.conversions.axis_angle_to_rotation_matrix(
            torch.tensor([[0.0, 0.0, torch.pi / 2]], device=device, dtype=dtype)
        )[0]
        self.assert_close(
            quarter_turn,
            torch.tensor(
                [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                device=device,
                dtype=dtype,
            ),
        )

        read_as_degrees = kornia.geometry.conversions.axis_angle_to_rotation_matrix(
            torch.tensor([[0.0, 0.0, 90.0]], device=device, dtype=dtype)
        )[0]
        self.assert_close(
            read_as_degrees,
            torch.tensor(
                [
                    [-0.4480736161291702, -0.8939966636005579, 0.0],
                    [0.8939966636005579, -0.4480736161291702, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                device=device,
                dtype=dtype,
            ),
        )

    def test_convention_returns_an_orthogonal_matrix_3947(self, device):
        # Regression test for kornia#3947. The function used to normalise the axis by
        # (theta + eps) with eps = 1e-6 hardcoded inside _compute_rotation_matrix, so the axis
        # was shrunk by eps/theta and what came back was a slightly scaled rotation. Measured at
        # theta = pi/2 about +z in float64 (torch 2.9.1, cpu) before the fix:
        #   det(R)           = 0.9999974535249636       (should be 1.0)
        #   max|R @ R.T - I| = 2.5464750363912714e-06   (should be ~1e-16)
        # and the error did not shrink with dtype -- float32 gave 2.5033950805664062e-06.
        # kornia's own quaternion route is the independent reference for the intended value:
        # quaternion_to_rotation_matrix(axis_angle_to_quaternion(v)) has det exactly 1.0 and
        # max|R @ R.T - I| exactly 0.0 on this input -- so the defect was in this function,
        # not in the angle.
        # float64 is hardcoded and the dtype fixture dropped so the literals mean one thing;
        # the skip is visible so that on MPS, which has no float64, a raw TypeError cannot
        # satisfy the assertions this test documents.
        _skip_if_dtype_unavailable(device, torch.float64)

        axis_angle = torch.tensor([[0.0, 0.0, torch.pi / 2]], device=device, dtype=torch.float64)

        rot = kornia.geometry.conversions.axis_angle_to_rotation_matrix(axis_angle)[0]

        identity = torch.eye(3, device=device, dtype=torch.float64)
        assert (rot @ rot.T - identity).abs().max().item() < 1e-12, (
            "kornia#3947: axis_angle_to_rotation_matrix did not return an orthogonal matrix"
        )
        assert abs(torch.linalg.det(rot).item() - 1.0) < 1e-12, (
            "kornia#3947: axis_angle_to_rotation_matrix returned a matrix whose determinant is not 1"
        )

    def test_convention_both_branches_are_orthogonal_3947(self, device):
        # Regression test for kornia#3947 covering BOTH branches of the function, which switch at
        # theta**2 > 1e-6 and were each broken for its own reason before the fix:
        #   (1) theta = pi/2 takes the general branch and the eps in the axis normalisation gave
        #       det = 0.9999974535249636 and max|R @ R.T - I| = 2.5464750363912714e-06;
        #   (2) theta = 1e-3 takes the low-angle branch, which returned the first-order Taylor
        #       matrix [[1, -rz, ry], [rz, 1, -rx], [-ry, rx, 1]] with det = 1 + theta**2 = 1.000001.
        # The low-angle branch now evaluates Rodrigues' formula with the theta**2 terms of its two
        # coefficient series kept (kornia#4838), a rotation to float64 rounding, so both branches
        # must now pass the same orthogonality checks.
        # The general branch must also agree with the quaternion route on a generic (non-axis
        # aligned) rotation, which is where the eps defect showed up as an axis-dependent error.
        # float64 is hardcoded and the dtype fixture dropped because both cells are float64 facts:
        # at float32 the same theta = 1e-3 input has theta**2 = 1.0000001111620804e-06 and
        # falls into the *other* branch, so cell (2) would be exercising a different code path.
        # Snippet used to generate expected (torch only, executed on cpu float64):
        #   v = torch.tensor([[0., 0., math.pi / 2]], dtype=torch.float64)
        #   R = axis_angle_to_rotation_matrix(v)[0]
        #   torch.linalg.det(R).item()                                  -> 1.0
        #   (R @ R.T - torch.eye(3, dtype=torch.float64)).abs().max()   -> 0.0
        #   t = torch.tensor([[0., 0., 1e-3]], dtype=torch.float64)   # theta**2 == 1e-06 exactly
        #   axis_angle_to_rotation_matrix(t)[0].tolist()
        #     -> [[0.9999995000000417, -0.0009999998333333332, 0.0],
        #         [0.0009999998333333332, 0.9999995000000417, 0.0], [0.0, 0.0, 1.0]]
        #   torch.linalg.det(that).item()                               -> 1.0
        #   g = torch.tensor([[1., 2., 3.]], dtype=torch.float64) * 0.6 / math.sqrt(14.0)  # generic axis
        #   Rg = axis_angle_to_rotation_matrix(g)[0]
        #   torch.linalg.det(Rg).item()                                 -> 1.0
        #   Rq = quaternion_to_rotation_matrix(axis_angle_to_quaternion(g))[0]
        #   (Rg - Rq).abs().max().item()                                -> 4.440892098500626e-16
        _skip_if_dtype_unavailable(device, torch.float64)

        identity = torch.eye(3, device=device, dtype=torch.float64)

        general = axis_angle_to_rotation_matrix(
            torch.tensor([[0.0, 0.0, torch.pi / 2]], device=device, dtype=torch.float64)
        )[0]
        taylor = axis_angle_to_rotation_matrix(torch.tensor([[0.0, 0.0, 1e-3]], device=device, dtype=torch.float64))[0]
        generic = axis_angle_to_rotation_matrix(
            torch.tensor([[1.0, 2.0, 3.0]], device=device, dtype=torch.float64) * 0.6 / 14.0**0.5
        )[0]

        for rot in (general, taylor, generic):
            assert (rot @ rot.T - identity).abs().max().item() < 1e-12, (
                "kornia#3947: axis_angle_to_rotation_matrix did not return an orthogonal matrix"
            )
            assert abs(torch.linalg.det(rot).item() - 1.0) < 1e-12, (
                "kornia#3947: axis_angle_to_rotation_matrix returned a matrix whose determinant is not 1"
            )

        # the general branch must agree with the independent quaternion route (machine precision)
        quat_route = kornia.geometry.conversions.quaternion_to_rotation_matrix(
            kornia.geometry.conversions.axis_angle_to_quaternion(
                torch.tensor([[1.0, 2.0, 3.0]], device=device, dtype=torch.float64) * 0.6 / 14.0**0.5
            )
        )[0]
        assert (generic - quat_route).abs().max().item() < 1e-12, (
            "kornia#3947: axis_angle_to_rotation_matrix disagrees with the quaternion route"
        )

    def test_convention_low_angle_branch_matches_quaternion_route_4838(self, device):
        # Regression test for kornia#4838. Below theta**2 = 1e-6 the function switches to a
        # series form of Rodrigues' formula. That branch used to stop at sin(theta)/theta = 1 and
        # (1 - cos(theta))/theta**2 = 1/2, an error of theta**3 / 6 per entry: 1.3e-10 at
        # theta = 9.99e-4 in float64, next to 1.1e-16 on the general branch just above the switch,
        # and 130 times the 1e-12 the general branch is held to against the quaternion route in
        # test_convention_both_branches_are_orthogonal_3947. Keeping the theta**2 terms of both
        # series puts the error below float64 rounding across the branch.
        # float64 is hardcoded because in float32 the old truncation error (1.7e-10) is below
        # rounding (3e-8 at these angles), so only float64 can tell the two apart.
        # Snippet used to generate the old values (torch only, cpu float64, before the fix):
        #   axis = torch.tensor([1., 2., 3.], dtype=torch.float64) / 14.0**0.5
        #   v = (9.99e-4 * axis)[None]
        #   (axis_angle_to_rotation_matrix(v)
        #    - quaternion_to_rotation_matrix(axis_angle_to_quaternion(v))).abs().max()  -> 1.3e-10
        _skip_if_dtype_unavailable(device, torch.float64)

        axis = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float64) / 14.0**0.5
        zero = torch.zeros((), device=device, dtype=torch.float64)
        skew = torch.stack(
            [
                torch.stack([zero, -axis[2], axis[1]]),
                torch.stack([axis[2], zero, -axis[0]]),
                torch.stack([-axis[1], axis[0], zero]),
            ]
        )
        for theta in (1.1e-3, 9.99e-4, 5e-4, 1e-4, 1e-5):
            v = (theta * axis)[None]
            direct = axis_angle_to_rotation_matrix(v)
            quat_route = kornia.geometry.conversions.quaternion_to_rotation_matrix(
                kornia.geometry.conversions.axis_angle_to_quaternion(v)
            )
            assert (direct - quat_route).abs().max().item() < 1e-12, (
                f"kornia#4838: the low-angle branch disagrees with the quaternion route at theta={theta}"
            )
            round_trip = kornia.geometry.conversions.rotation_matrix_to_axis_angle(direct)
            assert (round_trip - v).abs().max().item() < 1e-15, (
                f"kornia#4838: the axis-angle round trip drifted at theta={theta}"
            )
            # Rodrigues' formula from sin and cos, 1 - cos(theta) written as 2 sin(theta / 2)**2 so it does not
            # cancel. The (1 - cos(theta)) / theta**2 coefficient only shows at theta**4 / 24 (4e-14 at 1e-3), below
            # the quaternion-route bound above, so this is the check that pins its theta**2 term.
            expected = (
                torch.eye(3, device=device, dtype=torch.float64)
                + math.sin(theta) * skew
                + 2.0 * math.sin(0.5 * theta) ** 2 * (skew @ skew)
            )
            assert (direct[0] - expected).abs().max().item() < 1e-15, (
                f"kornia#4838: the low-angle branch is not the rotation of its input at theta={theta}"
            )

    def test_convention_accepts_any_leading_batch_dimensions_3955(self, device):
        # Convention: axis_angle_to_rotation_matrix accepts (*, 3) and returns (*, 3, 3) -- what its
        # own shape guard promises in the message it raises ("Input size must be a (*, 3) tensor")
        # and what every sibling in this module does, including rotation_matrix_to_axis_angle
        # (pinned by TestRotationMatrixToAngleAxis.test_convention_accepts_any_leading_batch_dimensions).
        # Until kornia#3955 was fixed the body did wxyz.unbind(dim=1) and .view(-1, 3, 3), so an
        # unbatched (3,) raised IndexError and any extra batch dimension raised ValueError out of
        # the unbind; the asymmetry broke composition, since aa2R(R2aa(R)) worked for an (N, 3, 3)
        # input and for nothing else. The last two assertions are that composition.
        # A shape assertion alone would not catch a fix that flattens the leading dimensions and
        # reshapes at the end but unbinds the wrong axis, so each rank is also compared against the
        # same data run through the rank-2 path, which is the shape that always worked.
        # float32 is hardcoded and the dtype fixture dropped: the ranks a shape-driven unbind
        # accepts cannot depend on the dtype, so the fixture only multiplied the cell count.
        axis_angle_to_rotation_matrix = kornia.geometry.conversions.axis_angle_to_rotation_matrix
        rotation_matrix_to_axis_angle = kornia.geometry.conversions.rotation_matrix_to_axis_angle

        unbatched = torch.tensor([0.0, 0.0, 0.6], device=device, dtype=torch.float32)
        flat = axis_angle_to_rotation_matrix(unbatched.reshape(1, 3))
        rot = flat[0]

        assert axis_angle_to_rotation_matrix(unbatched).shape == (3, 3)
        assert torch.equal(axis_angle_to_rotation_matrix(unbatched), rot)

        stacked = unbatched.expand(2, 5, 3)
        assert axis_angle_to_rotation_matrix(stacked).shape == (2, 5, 3, 3)
        assert torch.equal(
            axis_angle_to_rotation_matrix(stacked),
            axis_angle_to_rotation_matrix(stacked.reshape(-1, 3)).reshape(2, 5, 3, 3),
        )

        # aa2R(R2aa(R)) now composes at every rank
        assert axis_angle_to_rotation_matrix(rotation_matrix_to_axis_angle(rot)).shape == (3, 3)
        assert axis_angle_to_rotation_matrix(rotation_matrix_to_axis_angle(rot.expand(2, 5, 3, 3))).shape == (
            2,
            5,
            3,
            3,
        )

    def test_convention_low_angle_taylor_branch_is_rank_agnostic_3955(self, device, dtype):
        # The two branches of axis_angle_to_rotation_matrix are selected by a mask built from
        # theta2, and the Taylor branch reshapes separately from the general one, so a rank fix has
        # to hold on both sides of the theta2 > 1e-6 boundary and on a batch that straddles it.
        # The dtype fixture is taken rather than hardcoding float64, which MPS cannot represent.
        # 1e-9 keeps theta2 (~3e-18) under the 1e-6 boundary in every supported dtype, so the
        # Taylor branch is the one exercised at each of them.
        aa2R = kornia.geometry.conversions.axis_angle_to_rotation_matrix

        for value in (1e-9, 1.0):  # Taylor branch, then the general branch
            nested = torch.full((2, 5, 3), value, device=device, dtype=dtype)
            assert torch.equal(aa2R(nested), aa2R(nested.reshape(-1, 3)).reshape(2, 5, 3, 3))

        straddling = torch.cat(
            [
                torch.full((5, 3), 1e-9, device=device, dtype=dtype),
                torch.full((5, 3), 1.0, device=device, dtype=dtype),
            ]
        ).reshape(2, 5, 3)
        assert torch.equal(aa2R(straddling), aa2R(straddling.reshape(-1, 3)).reshape(2, 5, 3, 3))

    def test_dynamo(self, device, dtype, torch_optimizer):
        # Compile coverage for the rank path specifically: the body now reshapes the Taylor branch
        # with reshape(list(axis_angle.shape[:-1]) + [3, 3]) and broadcasts the branch mask with
        # [..., None, None], both of which read the input's own rank. The input straddles the
        # theta2 > 1e-6 boundary so both branches are traced.
        axis_angle = torch.cat(
            [
                torch.full((5, 3), 1e-9, device=device, dtype=dtype),
                torch.full((5, 3), 1.0, device=device, dtype=dtype),
            ]
        ).reshape(2, 5, 3)
        op = kornia.geometry.conversions.axis_angle_to_rotation_matrix
        op_optimized = torch_optimizer(op)

        actual = op_optimized(axis_angle)
        expected = op(axis_angle)

        self.assert_close(actual, expected)


class TestRotationMatrixToAngleAxis(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_rand_quaternion_gradcheck(self, batch_size, device, dtype, atol, rtol):
        # generate input data
        quaternion = torch.rand(batch_size, 4, device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.normalize_quaternion(quaternion + 1e-6)
        rotation_matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion=quaternion)

        eye_batch = eye_like(3, rotation_matrix)
        rotation_matrix_eye = torch.matmul(rotation_matrix, rotation_matrix.transpose(-2, -1))
        # This didn't pass with atol=0.001, rtol=0.001 for float16 Cuda 11.2 GeForce 1080 Ti
        self.assert_close(rotation_matrix_eye, eye_batch, atol=atol * 10.0, rtol=rtol * 10.0)

    @pytest.mark.parametrize("batch_size", [4])
    def test_gradcheck(self, batch_size, device):
        dtype = torch.float64
        quaternion = torch.rand(batch_size, 4, device=device, dtype=dtype)
        quaternion = kornia.geometry.conversions.normalize_quaternion(quaternion + 1e-6)
        rotation_matrix = kornia.geometry.conversions.quaternion_to_rotation_matrix(quaternion=quaternion)
        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.rotation_matrix_to_axis_angle, (rotation_matrix,))

    def test_float16_gradient_eye3_4623(self, device):
        # Issue #4623: rotation_matrix_to_axis_angle inherits finite float16 gradient at eye(3).
        expected_grad = torch.tensor(
            [0.0, -0.5, 0.5, 0.5, 0.0, -0.5, -0.5, 0.5, 0.0], device=device, dtype=torch.float16
        ).reshape(3, 3)
        matrix_f16 = torch.eye(3, device=device, dtype=torch.float16, requires_grad=True)
        kornia.geometry.conversions.rotation_matrix_to_axis_angle(matrix_f16).sum().backward()
        assert torch.isfinite(matrix_f16.grad).all()
        self.assert_close(matrix_f16.grad, expected_grad, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("index", [0, 1, 2])
    @pytest.mark.parametrize("diagonal", [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0)])
    def test_nan_matrix_propagates_nan_4623(self, device, dtype, index, diagonal):
        # An invalid (NaN) matrix returns a NaN axis-angle, never the zero rotation.
        matrix = torch.diag(torch.tensor(diagonal, device=device, dtype=dtype))
        matrix[index, index] = float("nan")
        axis_angle = kornia.geometry.conversions.rotation_matrix_to_axis_angle(matrix)
        assert torch.isnan(axis_angle).all()

    def test_rotation_matrix_to_axis_angle(self, device, dtype, atol, rtol):
        rmat_1 = torch.tensor(
            (
                (-0.30382753, -0.95095137, -0.05814062),
                (-0.71581715, 0.26812278, -0.64476041),
                (0.62872461, -0.15427791, -0.76217038),
            ),
            device=device,
            dtype=dtype,
        )
        rvec_1 = torch.tensor((1.50485376, -2.10737739, 0.7214174), device=device, dtype=dtype)

        rmat_2 = torch.tensor(
            (
                (0.6027768, -0.79275544, -0.09054801),
                (-0.67915707, -0.56931658, 0.46327563),
                (-0.41881476, -0.21775548, -0.88157628),
            ),
            device=device,
            dtype=dtype,
        )
        rvec_2 = torch.tensor((-2.44916812, 1.18053411, 0.4085298), device=device, dtype=dtype)
        rmat = torch.stack((rmat_2, rmat_1), dim=0)
        rvec = torch.stack((rvec_2, rvec_1), dim=0)

        self.assert_close(kornia.geometry.conversions.rotation_matrix_to_axis_angle(rmat), rvec, atol=atol, rtol=rtol)

    def test_convention_accepts_any_leading_batch_dimensions(self, device, dtype):
        # Convention pin (rotation_matrix_to_axis_angle has no test class under its own name; this
        # class is the one that exercises it): the shape contract is the full (*, 3, 3) -> (*, 3),
        # not the (N, 3, 3) -> (N, 3) its docstring states. An unbatched (3, 3) works -- that is
        # what its own doctest passes -- and so does any number of leading batch dimensions.
        # Expected is the true axis-angle vector computed with stdlib, not the function's output.
        # Snippet used to generate the matrix and expected (stdlib only):
        #   import math
        #   n = math.sqrt(14.0); axis = (1 / n, 2 / n, -3 / n); theta = math.radians(170.0)
        #   R = I + sin(theta) * K + (1 - cos(theta)) * K @ K    # Rodrigues, K = skew(axis)
        #   [theta * a for a in axis]
        #     -> [0.7929800678379483, 1.5859601356758966, -2.378940203513845]
        rot = torch.tensor(
            [
                [-0.8430357706541933, 0.4227722475733091, -0.3324970918358584],
                [0.14431568185875046, -0.4177198235801487, -0.8970413217671823],
                [-0.5181348023122309, -0.8042224665289962, 0.29114008820992554],
            ],
            device=device,
            dtype=dtype,
        )
        expected = torch.tensor(
            [0.7929800678379483, 1.5859601356758966, -2.378940203513845], device=device, dtype=dtype
        )

        unbatched = kornia.geometry.conversions.rotation_matrix_to_axis_angle(rot)
        assert unbatched.shape == (3,)
        self.assert_close(unbatched, expected)

        multi_batched = kornia.geometry.conversions.rotation_matrix_to_axis_angle(rot.expand(2, 5, 3, 3))
        assert multi_batched.shape == (2, 5, 3)
        self.assert_close(multi_batched[1, 4], expected)

    def test_convention_reflection_is_returned_as_the_identity_by_default(self, device, dtype):
        # kornia#4773: with the default check_rotation=False an improper matrix
        # (det = -1) is still not rejected, and the reflection diag(-1, 1, 1) comes back as the
        # zero vector -- "no rotation". The call below deliberately omits the argument; passing
        # check_rotation=True raises instead, which TestRotationMatrixToAxisAngleCheckRotation
        # covers. Flips when the default raises or returns anything else for it.
        reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=dtype))

        out = kornia.geometry.conversions.rotation_matrix_to_axis_angle(reflection)

        assert_close(
            out,
            torch.zeros(3, device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#4773: the default no longer returns a reflection as the identity rotation"),
        )

    def test_convention_axis_angle_matrix_roundtrip_is_accurate_in_float64(self, device):
        # rotation_matrix_to_axis_angle(axis_angle_to_rotation_matrix(v)) returns v to roundoff, the
        # low-angle Taylor branch (theta**2 <= 1e-6) included: that branch keeps the theta**2 terms of
        # both series (kornia#4838), so its truncation is theta**5 / 120, below float64 rounding (the
        # second-order branch it replaced left theta**3 / 6, 1.2e-10 at the 9e-4 row, which
        # test_convention_low_angle_branch_matches_quaternion_route_4838 pins). 1e-9 catches a
        # first-order branch (theta**2 / 2 = 4e-7). Measured over 2e5 float64 axis-angles drawn in
        # float64 (uniform, log-spaced small and near-pi angles): 7.9e-18 max on the Taylor branch, at
        # theta just under 1e-3; 1.6e-15 max, for theta near pi.
        # Snippet used to generate the inputs (stdlib only):
        #   n = math.sqrt(14.0); axis = (1 / n, 2 / n, 3 / n)
        #   [[theta * a for a in axis] for theta in (9e-4, 1e-3, 0.7, 2.0, math.pi)]
        _skip_if_dtype_unavailable(device, torch.float64)

        axis_angle = torch.tensor(
            [
                [0.00024053511772118195, 0.0004810702354423639, 0.0007216053531635459],
                [0.0002672612419124244, 0.0005345224838248488, 0.0008017837257372733],
                [0.18708286933869706, 0.3741657386773941, 0.5612486080160912],
                [0.5345224838248488, 1.0690449676496976, 1.6035674514745464],
                [0.839625954181357, 1.679251908362714, 2.518877862544071],
            ],
            device=device,
            dtype=torch.float64,
        )

        roundtrip = kornia.geometry.conversions.rotation_matrix_to_axis_angle(
            kornia.geometry.conversions.axis_angle_to_rotation_matrix(axis_angle)
        )

        self.assert_close(roundtrip, axis_angle, atol=1e-9, rtol=0.0)


class TestRadDegConversions(BaseTester):
    def test_pi(self):
        self.assert_close(kornia.constants.pi.item(), 3.141592)

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_rad2deg(self, batch_shape, device, dtype):
        # generate input data
        x_rad = kornia.constants.pi * torch.rand(batch_shape, device=device, dtype=dtype)

        # convert radians/degrees
        x_deg = kornia.geometry.conversions.rad2deg(x_rad)
        x_deg_to_rad = kornia.geometry.conversions.deg2rad(x_deg)

        # compute error
        self.assert_close(x_rad, x_deg_to_rad)

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_rad2deg_gradcheck(self, batch_shape, device):
        dtype = torch.float64
        x_rad = torch.rand(batch_shape, device=device, dtype=dtype)
        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.rad2deg, (x_rad,))

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_deg2rad(self, batch_shape, device, dtype, atol, rtol):
        # generate input data
        x_deg = 180.0 * torch.rand(batch_shape, device=device, dtype=dtype)

        # convert radians/degrees
        x_rad = kornia.geometry.conversions.deg2rad(x_deg)
        x_rad_to_deg = kornia.geometry.conversions.rad2deg(x_rad)

        self.assert_close(x_deg, x_rad_to_deg, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_deg2rad_gradcheck(self, batch_shape, device):
        x_deg = 180.0 * torch.rand(batch_shape, device=device, dtype=torch.float64)
        self.gradcheck(kornia.geometry.conversions.deg2rad, (x_deg,))

    @pytest.mark.applies_to(
        when=lambda p: p["device_name"] != "mps",
        reason="MPS has no float64, and this pin is float64-only by construction",
    )
    @pytest.mark.parametrize(
        ("op_name", "arg", "expected"),
        [
            ("rad2deg", torch.pi, 180.0),
            ("deg2rad", 180.0, torch.pi),
            ("angle_to_rotation_matrix", 90.0, [[0.0, 1.0], [-1.0, 0.0]]),
        ],
    )
    def test_convention_float64_results_are_exact_3937(self, device, op_name, arg, expected):
        # Regression for #3937: rad2deg and deg2rad must preserve float64 precision.
        # angle_to_rotation_matrix inherits the corrected conversion through deg2rad,
        # so a 90-degree input should produce the expected quarter-turn matrix without
        # the previous float32 pi bias.
        # float64 is hardcoded because this regression specifically checks double precision.

        op = getattr(kornia.geometry.conversions, op_name)

        out = op(torch.tensor(arg, device=device, dtype=torch.float64))

        self.assert_close(out, torch.tensor(expected, device=device, dtype=torch.float64), atol=1e-12, rtol=1e-12)

    def test_convention_angle_to_rotation_matrix_takes_degrees(self, device, dtype):
        # Convention pin: angle_to_rotation_matrix reads its argument in DEGREES (not radians)
        # and returns [[cos, sin], [-sin, cos]] -- the transpose of the textbook math-frame CCW
        # matrix. Pinned on a small non-symmetric angle so a sign flip on the off-diagonal is
        # caught.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        #   [[c, s], [-s, c]] -> [[0.8660254037844387, 0.49999999999999994],
        #                         [-0.49999999999999994, 0.8660254037844387]]
        out = kornia.geometry.conversions.angle_to_rotation_matrix(torch.tensor(30.0, device=device, dtype=dtype))
        expected = torch.tensor([[0.8660254, 0.5], [-0.5, 0.8660254]], device=device, dtype=dtype)
        self.assert_close(out, expected)

        # A radian-reading implementation would turn pi/2 into the quarter turn [[0, 1], [-1, 0]];
        # this one reads pi/2 as 1.5708 *degrees* and returns a near-identity matrix instead.
        # Snippet used to generate expected:
        #   c, s = math.cos(math.radians(math.pi / 2)), math.sin(math.radians(math.pi / 2))
        #   [[c, s], [-s, c]] -> [[0.9996242168385687, 0.027412134354665284], ...]
        out_rad = kornia.geometry.conversions.angle_to_rotation_matrix(
            torch.tensor(torch.pi / 2, device=device, dtype=dtype)
        )
        expected_rad = torch.tensor([[0.99962422, 0.02741213], [-0.02741213, 0.99962422]], device=device, dtype=dtype)
        self.assert_close(out_rad, expected_rad)

    @pytest.mark.parametrize(
        ("op_name", "arg", "expected"),
        [
            ("rad2deg", [1, 2, 3], [57.29577951308232, 114.59155902616465, 171.88733853924697]),
            ("deg2rad", [180, 90], [3.141592653589793, 1.5707963267948966]),
            ("angle_to_rotation_matrix", [90], [[[0.0, 1.0], [-1.0, 0.0]]]),
        ],
    )
    def test_integer_input_promotes_to_float_3937(self, device, op_name, arg, expected):
        op = getattr(kornia.geometry.conversions, op_name)
        out = op(torch.tensor(arg, device=device))

        assert out.dtype == torch.float32
        self.assert_close(
            out,
            torch.tensor(expected, device=device, dtype=torch.float32),
            atol=1e-6,
            rtol=1e-6,
        )


class TestPolCartConversions(BaseTester):
    def test_smoke(self, device, dtype):
        x = torch.ones(1, 1, 1, 1, device=device, dtype=dtype)
        assert kornia.geometry.conversions.pol2cart(x, x) is not None
        assert kornia.geometry.conversions.cart2pol(x, x) is not None

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_pol2cart(self, batch_shape, device, dtype):
        # generate input data
        rho = torch.rand(batch_shape, dtype=dtype)
        phi = kornia.constants.pi * torch.rand(batch_shape, dtype=dtype)
        rho = rho.to(device)
        phi = phi.to(device)

        # convert pol/cart
        x_pol2cart, y_pol2cart = kornia.geometry.conversions.pol2cart(rho, phi)
        rho_pol2cart, phi_pol2cart = kornia.geometry.conversions.cart2pol(x_pol2cart, y_pol2cart, 0)

        self.assert_close(rho, rho_pol2cart)
        self.assert_close(phi, phi_pol2cart)

    @pytest.mark.parametrize("batch_shape", [(2, 3)])
    def test_gradcheck(self, batch_shape, device):
        rho = torch.rand(batch_shape, dtype=torch.float64, device=device)
        phi = kornia.constants.pi * torch.rand(batch_shape, dtype=torch.float64, device=device)
        self.gradcheck(kornia.geometry.conversions.pol2cart, (rho, phi))
        self.gradcheck(kornia.geometry.conversions.cart2pol, (rho, phi))

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_cart2pol(self, batch_shape, device, dtype):
        # generate input data
        x = torch.rand(batch_shape, dtype=dtype)
        y = torch.rand(batch_shape, dtype=dtype)
        x = x.to(device)
        y = y.to(device)

        # convert cart/pol
        rho_cart2pol, phi_cart2pol = kornia.geometry.conversions.cart2pol(x, y, 0)
        x_cart2pol, y_cart2pol = kornia.geometry.conversions.pol2cart(rho_cart2pol, phi_cart2pol)

        self.assert_close(x, x_cart2pol)
        self.assert_close(y, y_cart2pol)

    def test_convention_pol2cart_takes_rho_phi_returns_x_y(self, device, dtype):
        # Convention pin: pol2cart's argument order is (rho, phi) and its return order is
        # (x, y), with phi in RADIANS measured from the +x axis: x = rho*cos(phi),
        # y = rho*sin(phi). The literal is deliberately off-axis (3 != 4) so that swapping
        # either the arguments or the returns is caught.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   phi = math.atan2(4.0, 3.0)  # 0.9272952180016122 rad
        #   5.0 * math.cos(phi), 5.0 * math.sin(phi) -> (3.0000000000000004, 4.0)
        rho = torch.tensor(5.0, device=device, dtype=dtype)
        phi = torch.tensor(0.9272952180016122, device=device, dtype=dtype)

        x, y = kornia.geometry.conversions.pol2cart(rho, phi)

        self.assert_close(x, torch.tensor(3.0, device=device, dtype=dtype))
        self.assert_close(y, torch.tensor(4.0, device=device, dtype=dtype))

    def test_convention_cart2pol_takes_x_y_and_phi_is_atan2_y_x(self, device, dtype):
        # Convention pin: cart2pol's argument order is (x, y) and its return order is
        # (rho, phi), with phi = atan2(y, x) in radians -- zero on the +x axis and increasing
        # toward +y (which is clockwise *as displayed* under kornia's y-down image axes).
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   math.hypot(3.0, 4.0), math.atan2(4.0, 3.0) -> (5.0, 0.9272952180016122)
        #   math.atan2(1.0, 0.0) -> 1.5707963267948966  (atan2(x, y) would give 0.0 here)
        rho, phi = kornia.geometry.conversions.cart2pol(
            torch.tensor(3.0, device=device, dtype=dtype), torch.tensor(4.0, device=device, dtype=dtype)
        )
        self.assert_close(rho, torch.tensor(5.0, device=device, dtype=dtype))
        self.assert_close(phi, torch.tensor(0.9272952180016122, device=device, dtype=dtype))

        phi_y_axis = kornia.geometry.conversions.cart2pol(
            torch.tensor(0.0, device=device, dtype=dtype), torch.tensor(1.0, device=device, dtype=dtype)
        )[1]
        self.assert_close(phi_y_axis, torch.tensor(1.5707963267948966, device=device, dtype=dtype))

    def test_convention_cart2pol_rho_is_the_exact_radius(self, device, dtype):
        # The radius is the Euclidean distance. The gradient-safe implementation must not
        # perturb the forward value at the origin or elsewhere (#3939).
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        rho_origin = kornia.geometry.conversions.cart2pol(zero, zero)[0]
        self.assert_close(rho_origin, zero, atol=0.0, rtol=0.0)

        # inside the eps neighbourhood and at its edge the radius is |x| exactly, in the test dtype; it used to be
        # (rho + 1) - 1, which this test tolerated with float64 and rtol=2e-3 (#6440)
        x = torch.tensor([5.0e-5, 1.0e-4], device=device, dtype=dtype)
        rho_sub_eps = kornia.geometry.conversions.cart2pol(x, torch.zeros_like(x))[0]
        self.assert_close(rho_sub_eps, x, atol=0.0, rtol=0.0)

        x = torch.tensor(3.0, device=device, dtype=dtype)
        y = torch.tensor(4.0, device=device, dtype=dtype)
        rho = kornia.geometry.conversions.cart2pol(x, y)[0]
        self.assert_close(rho, torch.tensor(5.0, device=device, dtype=dtype))

    def test_convention_cart2pol_rho_has_finite_origin_gradient(self, device):
        xy = torch.zeros(2, device=device, dtype=torch.float32, requires_grad=True)
        rho = kornia.geometry.conversions.cart2pol(xy[0], xy[1])[0]
        rho.backward()

        self.assert_close(rho, torch.tensor(0.0, device=device, dtype=torch.float32))
        self.assert_close(xy.grad, torch.zeros_like(xy))

    @pytest.mark.parametrize(
        "rho_dtype, x, y",
        [
            # a float16 x**2 + y**2 overflows from a radius of about 256 (#6414); float32 holds it
            (torch.float16, 300.0, 150.0),
            (torch.float16, 60000.0, 30000.0),
            # a float16 x**2 + y**2 underflows: the radius came back inexact
            (torch.float16, 2e-4, 0.0),
        ],
    )
    def test_cart2pol_rho_is_correctly_rounded_when_square_sum_is_not_representable(self, rho_dtype, x, y, device):
        # Expected: the float64 hypot of the dtype-rounded inputs, rounded once to the dtype.
        xt = torch.tensor(x, device=device, dtype=rho_dtype)
        yt = torch.tensor(y, device=device, dtype=rho_dtype)
        # rounded to rho_dtype on the CPU before it moves, so no float64 tensor reaches the device (MPS has none)
        expected = torch.tensor(math.hypot(xt.item(), yt.item()), dtype=torch.float64).to(rho_dtype).to(device)

        rho = kornia.geometry.conversions.cart2pol(xt, yt)[0]

        self.assert_close(rho, expected, atol=0.0, rtol=0.0)

    def test_cart2pol_float16_rho_with_a_0d_float32_operand_is_formed_in_float32(self, device):
        # rho is float16 under torch's rank-aware promotion, so its square sum must still be formed in float32 (#6414):
        # promote_types(float16, float32) would say float32 and skip that
        x = torch.tensor([300.0], device=device, dtype=torch.float16)
        y = torch.tensor(150.0, device=device, dtype=torch.float32)

        rho = kornia.geometry.conversions.cart2pol(x, y)[0]

        assert rho.dtype == torch.float16
        self.assert_close(rho, torch.tensor([335.5], device=device, dtype=torch.float16), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("radius", [1e-4, 5e-5, 1e-5, 1e-6, 5e-8])
    def test_cart2pol_rho_is_exact_inside_eps_6440(self, radius, device, dtype):
        # Inside the eps neighbourhood rho was computed as (rho + 1) - 1, which rounded it to a multiple of the
        # spacing at 1 (#6440); it is now the exact square root, sqrt(x ** 2) = |x|.
        x = torch.tensor([radius, -radius], device=device, dtype=dtype)

        rho = kornia.geometry.conversions.cart2pol(x, torch.zeros_like(x))[0]

        self.assert_close(rho, x.abs(), atol=0.0, rtol=0.0)

    def test_cart2pol_rho_gradient_is_finite_for_a_large_radius(self, device):
        # d rho / d (x, y) = (x, y) / rho = (2, 1) / sqrt(5), also where the float16 x**2 + y**2 overflows.
        rho_dtype = torch.float16
        xy = torch.tensor([300.0, 150.0], device=device, dtype=rho_dtype, requires_grad=True)

        kornia.geometry.conversions.cart2pol(xy[0], xy[1])[0].backward()

        expected = torch.tensor([2.0, 1.0], device=device, dtype=torch.float32) / math.sqrt(5.0)
        self.assert_close(xy.grad.float(), expected, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("rho_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_cart2pol_rho_gradient_does_not_overflow_for_a_large_upstream_gradient(self, rho_dtype, device):
        # The backward pass must not form upstream * x before dividing by rho: in float16 a 30000 upstream
        # gradient times x = 3 overflows although the result, 30000 * (0.6, 0.8), is representable.
        xy = torch.tensor([3.0, 4.0], device=device, dtype=rho_dtype, requires_grad=True)

        rho = kornia.geometry.conversions.cart2pol(xy[0], xy[1])[0]
        rho.backward(torch.tensor(30000.0, device=device, dtype=rho_dtype))

        expected = torch.tensor([18000.0, 24000.0], device=device, dtype=torch.float32)
        self.assert_close(xy.grad.float(), expected, atol=0.0, rtol=1e-2)

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and torch.float64 in (p["x_dtype"], p["y_dtype"])),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize(
        "x_dtype, x_shape, y_dtype, y_shape, expected",
        [
            (torch.float32, (3,), torch.float64, (), torch.float32),
            (torch.float16, (3,), torch.float32, (), torch.float16),
            (torch.float64, (), torch.float32, (3,), torch.float32),
            (torch.int64, (3,), torch.int64, (3,), None),  # None: the default float dtype
        ],
    )
    def test_cart2pol_rho_dtype_follows_torch_promotion_like_phi(
        self, x_dtype, x_shape, y_dtype, y_shape, expected, device
    ):
        # rho has the dtype of sqrt(x**2 + y**2) under torch's rank-aware promotion, as phi = atan2(y, x) does: a 0-d
        # operand does not decide it, and integer input gives the default float dtype.
        expected = torch.get_default_dtype() if expected is None else expected
        x = torch.full(x_shape, 3, device=device, dtype=x_dtype)
        y = torch.full(y_shape, 4, device=device, dtype=y_dtype)

        rho, phi = kornia.geometry.conversions.cart2pol(x, y)

        assert rho.dtype == phi.dtype == expected
        self.assert_close(rho, torch.full_like(rho, 5.0))

    @requires_torchscript
    def test_cart2pol_torchscript_matches_eager(self, device, dtype):
        # cart2pol is reached from scripted code (kornia.feature.mkd), so it must stay scriptable. (300, 150) and
        # (1e4, 5e3) overflow a float16 square sum, 5e-5 lies inside eps, and (0, 0) is the origin.
        x = torch.tensor([3.0, 0.0, 300.0, 1e4, 5e-5], device=device, dtype=dtype)
        y = torch.tensor([4.0, 0.0, 150.0, 5e3, 0.0], device=device, dtype=dtype)
        scripted = torch.jit.script(kornia.geometry.conversions.cart2pol)

        rho, phi = scripted(x, y)

        expected_rho, expected_phi = kornia.geometry.conversions.cart2pol(x, y)
        self.assert_close(rho, expected_rho, atol=0.0, rtol=0.0)
        self.assert_close(phi, expected_phi, atol=0.0, rtol=0.0)

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    def test_cart2pol_onnx_export_legacy_matches_eager(self, dtype):
        # cart2pol must stay exportable: 5e-5 takes the inside-eps branch and (0, 0) is the origin, the rest the
        # outside one.
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        class Cart2Pol(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return torch.stack(kornia.geometry.conversions.cart2pol(x, y), -1)

        x = torch.tensor([3.0, 0.0, 300.0, 5e-5, -2.0], dtype=dtype)
        y = torch.tensor([4.0, 0.0, 150.0, 0.0, -1.0], dtype=dtype)
        model = Cart2Pol()
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, (x, y), buffer, input_names=["x", "y"], opset_version=17, dynamo=False)
        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        exported = torch.from_numpy(session.run(None, {"x": x.numpy(), "y": y.numpy()})[0])
        eager = model(x, y)
        self.assert_close(exported[:, 0], eager[:, 0])
        # phi is compared off the origin only: the exported atan2(0, 0) is nan, independently of the radius
        off_origin = (x != 0) | (y != 0)
        self.assert_close(exported[off_origin, 1], eager[off_origin, 1])

    def test_convention_positive_rotation_decreases_cart2pol_phi(self, device, dtype):
        # Cross-symbol convention pin: enforces the opposite-sense relation between
        # angle_to_rotation_matrix and cart2pol stated canonically in cart2pol's Convention
        # block (phi decreases by theta modulo 2*pi).
        # First case: no branch-cut crossing, so the raw difference is -theta itself.
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   -math.radians(30.0) -> -0.5235987755982988
        v = torch.tensor([3.0, 4.0], device=device, dtype=dtype)
        phi0 = kornia.geometry.conversions.cart2pol(v[0], v[1])[1]

        rot = kornia.geometry.conversions.angle_to_rotation_matrix(torch.tensor(30.0, device=device, dtype=dtype))
        v_rot = rot @ v
        phi1 = kornia.geometry.conversions.cart2pol(v_rot[0], v_rot[1])[1]

        expected_delta = torch.tensor(-0.5235987755982988, device=device, dtype=dtype)
        self.assert_close(phi1 - phi0, expected_delta)

        # Second case: crossing the -x branch cut, where the returned phi is re-wrapped into
        # [-pi, pi] and only the difference modulo 2*pi is -theta (the worked -170 + 30 example
        # lives in cart2pol's Convention block).
        # Snippet used to generate expected (stdlib only):
        #   import math
        #   5 * math.cos(math.radians(-170.0)), 5 * math.sin(math.radians(-170.0))
        #     -> (-4.92403876506104, -0.8682408883346514)
        #   math.radians(160.0) -> 2.792526803190927
        w = torch.tensor([-4.9240388, -0.8682409], device=device, dtype=dtype)
        phi0_cut = kornia.geometry.conversions.cart2pol(w[0], w[1])[1]

        w_rot = rot @ w
        phi1_cut = kornia.geometry.conversions.cart2pol(w_rot[0], w_rot[1])[1]

        self.assert_close(phi1_cut, torch.tensor(2.7925268, device=device, dtype=dtype))

        raw_delta = phi1_cut - phi0_cut
        wrapped_delta = torch.atan2(torch.sin(raw_delta), torch.cos(raw_delta))
        # The re-wrap atan2(sin, cos) adds two more transcendental roundings on top of the two
        # atan2 outputs it differences, overshooting the central per-dtype tolerances in the half
        # dtypes. Measured against the dtype-cast expected tensor the assert compares with
        # (-0.5234375 in both halves): |err| is 1.953125e-3 in float16 (wrapped -0.525390625;
        # central allowance atol 1e-3 + rtol 1e-3 * 0.52 = 1.52e-3) and 1.171875e-2 in bfloat16
        # (wrapped -0.53515625; allowance 1.19e-2 -- a 1.4 % margin that torch rounding drift
        # could erase). atol 2.4e-2 is ~2x the bfloat16 error; a sign-flipped or unwrapped delta
        # would still be off by >= 1.0.
        wrap_tol = {"atol": 2.4e-2, "rtol": 0.0} if dtype in (torch.float16, torch.bfloat16) else {}
        self.assert_close(wrapped_delta, expected_delta, **wrap_tol)


class TestConvertPointsToHomogeneous(BaseTester):
    def test_convert_points(self, device, dtype):
        # Convention pin: the homogeneous 1.0 is appended as the *last* component (the
        # non-symmetric rows catch a prepend or a component reversal).
        points_h = torch.tensor(
            [[1.0, 2.0, 1.0], [0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [-1.0, -2.0, -1.0], [0.0, 1.0, -2.0]],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [
                [1.0, 2.0, 1.0, 1.0],
                [0.0, 1.0, 2.0, 1.0],
                [2.0, 1.0, 0.0, 1.0],
                [-1.0, -2.0, -1.0, 1.0],
                [0.0, 1.0, -2.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )

        # to euclidean
        points = kornia.geometry.conversions.convert_points_to_homogeneous(points_h)
        self.assert_close(points, expected, atol=1e-4, rtol=1e-4)

    def test_convert_points_batch(self, device, dtype):
        # generate input data
        points_h = torch.tensor([[[2.0, 1.0, 0.0]], [[0.0, 1.0, 2.0]], [[0.0, 1.0, -2.0]]], device=device, dtype=dtype)

        expected = torch.tensor(
            [[[2.0, 1.0, 0.0, 1.0]], [[0.0, 1.0, 2.0, 1.0]], [[0.0, 1.0, -2.0, 1.0]]], device=device, dtype=dtype
        )

        # to euclidean
        points = kornia.geometry.conversions.convert_points_to_homogeneous(points_h)
        self.assert_close(points, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_gradcheck(self, batch_shape, device):
        points_h = torch.rand(batch_shape, device=device, dtype=torch.float64)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.convert_points_to_homogeneous, (points_h,))

    def test_dynamo(self, device, dtype, torch_optimizer):
        points_h = torch.zeros(1, 2, 3, device=device, dtype=dtype)

        op = kornia.geometry.conversions.convert_points_to_homogeneous
        op_optimized = torch_optimizer(op)

        actual = op_optimized(points_h)
        expected = op(points_h)

        self.assert_close(actual, expected)

    def test_third_from_last_dim_of_2_pow_16(self, device, dtype):
        # On MPS (torch 2.5.1 and 2.14) a constant F.pad with a non-zero value returns garbage once dim -3 reaches
        # 2**16: RANSAC scored (B, N, 1, 2) segment endpoints with B * N >= 2**16 through it (#5443).
        points = (torch.arange(2**17, device=device) % 7).reshape(2**16, 1, 2).to(dtype)
        out = kornia.geometry.conversions.convert_points_to_homogeneous(points)
        assert out.shape == (2**16, 1, 3)
        assert torch.equal(out[..., :2], points)
        assert bool((out[..., 2] == 1).all())


class TestConvertAtoH(BaseTester):
    def test_convert_points(self, device, dtype):
        # Convention pin and its enforcement point: the (B, 2, 3) affine block is copied
        # verbatim into the top of the (B, 3, 3) result (no transpose, no reordering) and the
        # row [0, 0, 1] is appended at the *bottom*. The literal is non-symmetric so a
        # transpose is caught.
        # Snippet used to generate expected (torch only):
        #   convert_affinematrix_to_homography(torch.tensor([[[1., 2., 3.], [4., 5., 6.]]]))
        #     -> [[[1., 2., 3.], [4., 5., 6.], [0., 0., 1.]]]
        A = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], device=device, dtype=dtype)

        expected = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)

        H = kornia.geometry.conversions.convert_affinematrix_to_homography(A)
        self.assert_close(H, expected)

    @pytest.mark.parametrize("batch_shape", [(10, 2, 3), (16, 2, 3)])
    def test_gradcheck(self, batch_shape, device):
        points_h = torch.rand(batch_shape, device=device, dtype=torch.float64)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.convert_affinematrix_to_homography, (points_h,))

    def test_dynamo(self, device, dtype, torch_optimizer):
        points_h = torch.zeros(1, 2, 3, device=device, dtype=dtype)

        op = kornia.geometry.conversions.convert_affinematrix_to_homography
        op_optimized = torch_optimizer(op)

        actual = op_optimized(points_h)
        expected = op(points_h)

        self.assert_close(actual, expected)

    def test_convention_homography3d_appends_bottom_row_0_0_0_1(self, device, dtype):
        # Convention pin (3-D sibling, which has no test class of its own): the (B, 3, 4) affine
        # block is copied verbatim and the row [0, 0, 0, 1] is appended at the bottom.
        # Snippet used to generate expected (by hand):
        #   [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]] gains [0, 0, 0, 1]
        A = torch.tensor(
            [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]], device=device, dtype=dtype
        )

        out = kornia.geometry.conversions.convert_affinematrix_to_homography3d(A)

        expected = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [5.0, 6.0, 7.0, 8.0],
                    [9.0, 10.0, 11.0, 12.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(out, expected)

    @pytest.mark.parametrize(
        "op,shape",
        [
            (kornia.geometry.conversions.convert_affinematrix_to_homography, (1, 2, 3)),
            (kornia.geometry.conversions.convert_affinematrix_to_homography3d, (1, 3, 4)),
        ],
    )
    @pytest.mark.parametrize("int_dtype", [torch.int64, torch.int32, torch.bool])
    def test_exception_rejects_non_floating_input(self, op, shape, int_dtype, device):
        # Integer or bool input used to surface as a bare torch RuntimeError from the in-place
        # "+= 1.0" on the padded homography ("result type Float can't be cast to the desired
        # output type Long"), naming no kornia argument. Now rejected up front by name.
        # Snippet used to generate the old behaviour (torch only):
        #   convert_affinematrix_to_homography(torch.ones(1, 2, 3, dtype=torch.int64))
        #     -> RuntimeError: result type Float can't be cast to the desired output type Long
        A = torch.ones(shape, device=device, dtype=int_dtype)
        with pytest.raises(ValueError, match=rf"floating point or complex.*{int_dtype}"):
            op(A)


class TestConvertPointsFromHomogeneous(BaseTester):
    @pytest.mark.parametrize("batch_shape", [(2, 3), (1, 2, 3), (2, 3, 3), (5, 5, 3)])
    def test_cardinality(self, device, dtype, batch_shape):
        points_h = torch.rand(batch_shape, device=device, dtype=dtype)
        points = kornia.geometry.conversions.convert_points_from_homogeneous(points_h)
        assert points.shape == points.shape[:-1] + (2,)

    def test_points(self, device, dtype):
        # Convention pins: the [2., 1., 0.] row is the |w| <= eps case (default eps 1e-8) --
        # returned *unchanged*, not zeros, not inf, no exception. The negative-w rows pin that
        # the sign of w is preserved (no abs): [0., 1., -2.] -> [0., -0.5].
        points_h = torch.tensor(
            [[1.0, 2.0, 1.0], [0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [-1.0, -2.0, -1.0], [0.0, 1.0, -2.0]],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [[1.0, 2.0], [0.0, 0.5], [2.0, 1.0], [1.0, 2.0], [0.0, -0.5]], device=device, dtype=dtype
        )

        # to euclidean
        points = kornia.geometry.conversions.convert_points_from_homogeneous(points_h)
        self.assert_close(points, expected, atol=1e-4, rtol=1e-4)

    def test_points_batch(self, device, dtype):
        # generate input data
        points_h = torch.tensor([[[2.0, 1.0, 0.0]], [[0.0, 1.0, 2.0]], [[0.0, 1.0, -2.0]]], device=device, dtype=dtype)

        expected = torch.tensor([[[2.0, 1.0]], [[0.0, 0.5]], [[0.0, -0.5]]], device=device, dtype=dtype)

        # to euclidean
        points = kornia.geometry.conversions.convert_points_from_homogeneous(points_h)
        self.assert_close(points, expected, atol=1e-4, rtol=1e-4)

    def test_gradcheck(self, device):
        points_h = torch.ones(1, 10, 3, device=device, dtype=torch.float64)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.convert_points_from_homogeneous, (points_h,))

    def test_gradcheck_zvec_zeros(self, device):
        # generate input data
        points_h = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 0.1], [2.0, 1.0, 0.1]], device=device, dtype=torch.float64)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.convert_points_from_homogeneous, (points_h,), eps=1e-8)

    def test_dynamo(self, device, dtype, torch_optimizer):
        points_h = torch.zeros(1, 2, 3, device=device, dtype=dtype)

        op = kornia.geometry.conversions.convert_points_from_homogeneous
        op_optimized = torch_optimizer(op)

        actual = op_optimized(points_h)
        expected = op(points_h)

        self.assert_close(actual, expected)

    @pytest.mark.applies_to(
        dtypes=("bfloat16", "float32", "float64"),
        reason="float16 underflows w=2e-8 to 0, which takes the |w| <= eps passthrough branch instead",
    )
    def test_convention_divides_by_exactly_w(self, device, dtype):
        # For |w| > eps the point is divided by exactly w, matching OpenCV's
        # convertPointsFromHomogeneous (scale = fabs(w) > FLT_EPSILON ? 1./w : 1.), see
        # https://github.com/opencv/opencv/pull/14411/files. This used to divide by w + eps,
        # which made the result 33 % low here (#3938).
        # Snippet used to generate expected (by hand):
        #   2 / 2e-8, 4 / 2e-8 -> [1e8, 2e8]

        points = torch.tensor([[2.0, 4.0, 2e-8]], device=device, dtype=dtype)

        out = kornia.geometry.conversions.convert_points_from_homogeneous(points)

        expected = torch.tensor([[1e8, 2e8]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    @pytest.mark.applies_to(
        dtypes=("bfloat16", "float32", "float64"),
        reason="float16 underflows w=2**-26 to 0 (the |w| <= eps passthrough branch) and overflows 2**27",
    )
    def test_division_is_exact_for_both_signs_of_w(self, device, dtype):
        # Companion to the test above: the same small |w| in both signs. The division used to
        # be by w + eps, which is not sign-aware, so it grew a small positive denominator and
        # shrank a small negative one -- 33 % low at w = +2e-8 and 100 % high at w = -2e-8,
        # errors in opposite directions for inputs that differ only in the sign of w (#3938).
        # w is a power of two just above the default eps (2 ** -26 = 1.4901161e-8 > 1e-8), so
        # the quotients are powers of two too and are exact in every dtype that can hold them.
        # That is what lets this assert with zero tolerance. eps is passed explicitly so the
        # literals do not silently track a later change to the default.
        # Snippet used to generate expected (by hand, all values exact in binary):
        #   2 / 2 ** -26 -> 2 ** 27 = 134217728.0,  4 / 2 ** -26 -> 2 ** 28 = 268435456.0

        cpfh = kornia.geometry.conversions.convert_points_from_homogeneous
        w = 2.0**-26

        out_pos = cpfh(torch.tensor([[2.0, 4.0, w]], device=device, dtype=dtype), eps=1e-8)
        out_neg = cpfh(torch.tensor([[2.0, 4.0, -w]], device=device, dtype=dtype), eps=1e-8)

        expected_pos = torch.tensor([[2.0**27, 2.0**28]], device=device, dtype=dtype)
        self.assert_close(out_pos, expected_pos, atol=0.0, rtol=0.0)
        self.assert_close(out_neg, -expected_pos, atol=0.0, rtol=0.0)

    def test_roundtrip_from_to_homogeneous_is_identity(self, device, dtype):
        # Oracle-free invariant: convert_points_to_homogeneous appends w = 1, so dividing by
        # exactly w must return the input untouched in any dtype. Dividing by w + eps instead
        # made this an identity only to ~1e-8 relative, worse than float32 even in float64 (#3938).
        points = torch.tensor([[1.5, -2.5], [0.0, 3.25], [-4.75, 0.125]], device=device, dtype=dtype)

        cpth = kornia.geometry.conversions.convert_points_to_homogeneous
        cpfh = kornia.geometry.conversions.convert_points_from_homogeneous

        self.assert_close(cpfh(cpth(points)), points, atol=0.0, rtol=0.0)

    def test_convention_the_masked_division_keeps_the_gradient_finite(self, device):
        # Companion to the forward pins above, for the half of the fix they cannot see. The old
        # `1.0 / (z_vec + eps)` is evaluated for EVERY point, including the ones the mask discards.
        # At w == -eps that denominator is exactly zero, so the reciprocal is inf; torch.where drops
        # that lane from the forward value but the backward pass still multiplies it by the zero
        # cotangent and 0 * inf is NaN. Measured on the unfixed code the gradient at this input is
        # [1., 1., nan]; the double-`where` makes it [1., 1., 0.].
        # w is the exact pole rather than merely a small value: a nearby w only makes the reciprocal
        # large, which no assertion on finiteness would catch. eps is passed explicitly so the input
        # tracks the guard rather than the default. float32 and float64 both represent -eps and eps
        # identically enough for their sum to hit exactly zero; float32 keeps the pin active on MPS,
        # which cannot represent float64.
        eps = 1e-8
        regression_dtype = torch.float32 if device.type == "mps" else torch.float64
        points = torch.tensor([[2.0, 4.0, -eps]], device=device, dtype=regression_dtype, requires_grad=True)

        kornia.geometry.conversions.convert_points_from_homogeneous(points, eps=eps).sum().backward()

        assert torch.isfinite(points.grad).all(), (
            "kornia#3938: convert_points_from_homogeneous divides by exactly zero at w == -eps, so "
            f"the discarded branch poisons the gradient: {points.grad.tolist()}"
        )


class TestNormalizePixelCoordinates(BaseTester):
    def test_tensor_bhw2(self, device, dtype, atol, rtol):
        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(
            dtype=dtype
        )

        expected = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=True, device=device).to(
            dtype=dtype
        )

        grid_norm = kornia.geometry.conversions.normalize_pixel_coordinates(grid, height, width)

        self.assert_close(grid_norm, expected, atol=atol, rtol=rtol)

    def test_list(self, device, dtype, atol, rtol):
        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(
            dtype=dtype
        )
        grid = grid.contiguous().view(-1, 2)

        expected = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=True, device=device).to(
            dtype=dtype
        )
        expected = expected.contiguous().view(-1, 2)

        grid_norm = kornia.geometry.conversions.normalize_pixel_coordinates(grid, height, width)

        self.assert_close(grid_norm, expected, atol=atol, rtol=rtol)

    def test_dynamo(self, device, dtype, torch_optimizer):
        if device == torch.device("cpu"):
            pytest.skip("NormalizePixelCoordinates not working on CPU with dynamo!")

        op = kornia.geometry.conversions.normalize_pixel_coordinates
        op_optimized = torch_optimizer(op)

        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=True, device=device).to(
            dtype=dtype
        )

        actual = op_optimized(grid, height, width)
        expected = op(grid, height, width)

        self.assert_close(actual, expected)

    def test_convention_corner_aligned_formula(self, device, dtype):
        # Convention pin: normalize_pixel_coordinates maps x -> 2*x/(W - 1) - 1 (corner-aligned,
        # i.e. the align_corners=True convention). grid_sample's *default* align_corners=False
        # convention, (2*x + 1)/W - 1, would give [-0.75, -0.25, 0.75] for the same input.
        # Snippet used to generate expected (stdlib only, W = 4):
        #   [2 * x / (4 - 1) - 1 for x in (0.0, 1.0, 3.0)] -> [-1.0, -0.3333333333333333, 1.0]
        pts = torch.tensor([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]], device=device, dtype=dtype)

        out = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 4, 4)

        expected = torch.tensor([[-1.0, -1.0], [-0.33333333, -0.33333333], [1.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    def test_convention_half_pixel_formula(self, device, dtype):
        # Convention pin: align_corners=False maps x -> (2*x + 1)/W - 1, the convention of grid_sample's own
        # default, which then reads the first and last pixel centres back at those pixels.
        # Snippet used to generate expected (stdlib only):
        #   H = 3, W = 5: (2 * 0 + 1) / 5 - 1, (2 * 0 + 1) / 3 - 1, (2 * 4 + 1) / 5 - 1, (2 * 2 + 1) / 3 - 1
        #   -> -0.8, -0.6666666666666667, 0.8, 0.6666666666666667
        #   H = 2, W = 4, img = arange(1, 9).view(2, 4): img[0, 0], img[1, 3] -> 1.0, 8.0
        # The read-back uses H = 2, W = 4, whose corners (+-0.75, +-0.5) are exact in every dtype: float16 rounds
        # -0.8 to -0.7998, and on MPS grid_sample then reads pixel (0, 0) of a 3 x 5 ramp 0.0017 off.
        pts = torch.tensor([[0.0, 0.0], [4.0, 2.0]], device=device, dtype=dtype)

        out = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 3, 5, align_corners=False)

        expected = torch.tensor([[-0.8, -2.0 / 3.0], [0.8, 2.0 / 3.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)
        corners = torch.tensor([[0.0, 0.0], [3.0, 1.0]], device=device, dtype=dtype)
        grid = kornia.geometry.conversions.normalize_pixel_coordinates(corners, 2, 4, align_corners=False)
        img = torch.arange(1.0, 9.0, device=device, dtype=dtype).view(1, 1, 2, 4)
        sampled = torch.nn.functional.grid_sample(img, grid.view(1, 1, 2, 2), align_corners=False).flatten()
        self.assert_close(sampled, torch.tensor([1.0, 8.0], device=device, dtype=dtype), atol=0.0, rtol=0.0)

    def test_convention_positional_order_is_height_then_width(self, device, dtype):
        # Convention pin: the positional signature is (pixel_coordinates, height, width), which is
        # the reverse of the per-point (x, y) -> (width, height) scaling order: slot 0 is scaled by
        # width and slot 1 by height. Calling with H and W swapped would give [[5.0, -0.3333]].
        # Snippet used to generate expected (stdlib only, H = 2, W = 4):
        #   2 * 3.0 / (4 - 1) - 1, 2 * 1.0 / (2 - 1) - 1 -> (1.0, 1.0)
        pts = torch.tensor([[3.0, 1.0]], device=device, dtype=dtype)

        out = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 2, 4)

        expected = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    def test_convention_output_is_not_clamped(self, device, dtype):
        # Convention pin: nothing is clamped to [-1, 1] -- out-of-image coordinates extrapolate
        # linearly past it.
        # Snippet used to generate expected (stdlib only, H = W = 4):
        #   2 * 10.0 / (4 - 1) - 1, 2 * 0.0 / (4 - 1) - 1 -> (5.666666666666666, -1.0)
        pts = torch.tensor([[10.0, 0.0]], device=device, dtype=dtype)

        out = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 4, 4)

        expected = torch.tensor([[5.6666667, -1.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    def test_convention_grid_sample_needs_align_corners_true(self, device, dtype):
        # Convention pin: feeding normalized coordinates to torch.nn.functional.grid_sample
        # requires align_corners=True to be passed explicitly. With it, the three normalized
        # pixel centres sample back the exact pixel values; grid_sample's own default
        # (align_corners=None -> False) instead places u = -1, -1/3, 1 at pixels
        # ((u + 1) * 4 - 1) / 2 = -0.5, 0.8333, 3.5, i.e. half a pixel outside the image at
        # both ends, so every sampled value would be wrong.
        # Snippet used to generate expected (stdlib only, W = 4, img = arange(16).view(4, 4)):
        #   img[0, 0], img[1, 1], img[3, 3] -> 0.0, 5.0, 15.0
        img = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        pts = torch.tensor([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]], device=device, dtype=dtype)
        grid = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 4, 4).view(1, 1, 3, 2)

        sampled_aligned = torch.nn.functional.grid_sample(img, grid, align_corners=True).flatten()

        self.assert_close(sampled_aligned, torch.tensor([0.0, 5.0, 15.0], device=device, dtype=dtype))

    def test_convention_3d_component_order_is_depth_x_y(self, device, dtype):
        # Convention pin (normalize_pixel_coordinates3d has no test class of its own): the
        # component order is (d, x, y) -- depth first, then x scaled by width, then y scaled by
        # height. It is NOT (x, y, z): reading the same three numbers that way sends the point
        # out of range instead of to the far corner.
        # Snippet used to generate expected (stdlib only, D = 3, H = 5, W = 9):
        #   2 * 2 / (3 - 1) - 1, 2 * 8 / (9 - 1) - 1, 2 * 4 / (5 - 1) - 1 -> (1.0, 1.0, 1.0)
        #   the (x, y, z) reading [2, 4, 8] gives 2 * 2 / 2 - 1, 2 * 4 / 8 - 1, 2 * 8 / 4 - 1
        #                                      -> (1.0, 0.0, 3.0)
        far_corner = torch.tensor([[2.0, 8.0, 4.0]], device=device, dtype=dtype)
        out = kornia.geometry.conversions.normalize_pixel_coordinates3d(far_corner, 3, 5, 9)
        self.assert_close(out, torch.tensor([[1.0, 1.0, 1.0]], device=device, dtype=dtype))

        swapped = torch.tensor([[2.0, 4.0, 8.0]], device=device, dtype=dtype)
        out_swapped = kornia.geometry.conversions.normalize_pixel_coordinates3d(swapped, 3, 5, 9)
        self.assert_close(out_swapped, torch.tensor([[1.0, 0.0, 3.0]], device=device, dtype=dtype))

    def test_singleton_axes_map_to_center_and_keep_unit_extension(self, device, dtype):
        pts = torch.tensor([[0.0, 0.0], [0.25, -0.5]], device=device, dtype=dtype)
        out = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 1, 1)
        self.assert_close(out, pts, atol=0.0, rtol=0.0)

        pts3d = torch.tensor([[0.0, 0.0, 0.0], [0.25, -0.5, 0.75]], device=device, dtype=dtype)
        out3d = kornia.geometry.conversions.normalize_pixel_coordinates3d(pts3d, 1, 1, 1)
        self.assert_close(out3d, pts3d, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("bad_size", [0, -3], ids=["zero", "negative"])
    @pytest.mark.parametrize(
        ("op_name", "sizes"),
        [
            ("normalize_pixel_coordinates", (5, 7)),
            ("normalize_pixel_coordinates3d", (5, 7, 9)),
        ],
    )
    def test_non_positive_sizes_raise(self, op_name, sizes, bad_size, device, dtype):
        op = getattr(kornia.geometry.conversions, op_name)
        for index in range(len(sizes)):
            bad_sizes = list(sizes)
            bad_sizes[index] = bad_size
            coords = torch.zeros(1, len(sizes), device=device, dtype=dtype)
            with pytest.raises(ValueError, match="must be positive"):
                op(coords, *bad_sizes)

    @requires_torchscript
    def test_normalize_and_denormalize_trace_cross_singleton_boundary(self, device, dtype):
        class Convert(torch.nn.Module):
            def forward(self, image, coords):
                height, width = image.shape[-2], image.shape[-1]
                return (
                    kornia.geometry.conversions.normalize_pixel_coordinates(coords, height, width),
                    kornia.geometry.conversions.denormalize_pixel_coordinates(coords, height, width),
                )

        coords = torch.tensor([[0.0, 0.0], [0.5, 0.5]], device=device, dtype=dtype)
        for trace_height, runtime_height in ((2, 1), (1, 2)):
            example = torch.zeros(1, 1, trace_height, 4, device=device, dtype=dtype)
            runtime = torch.zeros(1, 1, runtime_height, 4, device=device, dtype=dtype)
            convert = Convert()
            traced = torch.jit.trace(convert, (example, coords))
            # TorchScript's CUDA fuser keeps a half chain in float32 and rounds once, one ulp from eager; the
            # comparison is about the traced shape, so it runs unfused.
            with torch.jit.fuser("none"):
                actual = traced(runtime, coords)
            expected = convert(runtime, coords)
            self.assert_close(actual[0], expected[0], atol=0.0, rtol=0.0)
            self.assert_close(actual[1], expected[1], atol=0.0, rtol=0.0)

        class Convert3d(torch.nn.Module):
            def forward(self, volume, coords):
                depth, height, width = volume.shape[-3], volume.shape[-2], volume.shape[-1]
                return (
                    kornia.geometry.conversions.normalize_pixel_coordinates3d(coords, depth, height, width),
                    kornia.geometry.conversions.denormalize_pixel_coordinates3d(coords, depth, height, width),
                )

        coords3d = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], device=device, dtype=dtype)
        for trace_depth, runtime_depth in ((2, 1), (1, 2)):
            example = torch.zeros(1, 1, trace_depth, 3, 4, device=device, dtype=dtype)
            runtime = torch.zeros(1, 1, runtime_depth, 3, 4, device=device, dtype=dtype)
            convert = Convert3d()
            traced = torch.jit.trace(convert, (example, coords3d))
            with torch.jit.fuser("none"):
                actual = traced(runtime, coords3d)
            expected = convert(runtime, coords3d)
            self.assert_close(actual[0], expected[0], atol=0.0, rtol=0.0)
            self.assert_close(actual[1], expected[1], atol=0.0, rtol=0.0)


def test_convention_default_eps_is_1e_8():
    # cart2pol and convert_points_from_homogeneous document outputs at their default eps.
    for op_name in ("cart2pol", "convert_points_from_homogeneous"):
        op = getattr(kornia.geometry.conversions, op_name)
        assert inspect.signature(op).parameters["eps"].default == 1e-8, op_name


class TestDenormalizePixelCoordinates(BaseTester):
    def test_tensor_bhw2(self, device, dtype):
        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=True, device=device).to(
            dtype=dtype
        )

        expected = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(
            dtype=dtype
        )

        grid_norm = kornia.geometry.conversions.denormalize_pixel_coordinates(grid, height, width)

        self.assert_close(grid_norm, expected, atol=1e-4, rtol=1e-4)

    def test_list(self, device, dtype):
        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=True, device=device).to(
            dtype=dtype
        )
        grid = grid.contiguous().view(-1, 2)

        expected = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(
            dtype=dtype
        )
        expected = expected.contiguous().view(-1, 2)

        grid_norm = kornia.geometry.conversions.denormalize_pixel_coordinates(grid, height, width)

        self.assert_close(grid_norm, expected, atol=1e-4, rtol=1e-4)

    def test_dynamo(self, device, dtype, torch_optimizer):
        if device == torch.device("cpu"):
            pytest.xfail("DenormalizePixelCoordinates not working on CPU with dynamo!")

        op = kornia.geometry.conversions.denormalize_pixel_coordinates
        op_optimized = torch_optimizer(op)

        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=True, device=device).to(
            dtype=dtype
        )

        actual = op_optimized(grid, height, width)
        expected = op(grid, height, width)

        self.assert_close(actual, expected)

    def test_convention_corner_aligned_inverse(self, device, dtype):
        # Convention pin: denormalize_pixel_coordinates is the corner-aligned inverse,
        # x = (W - 1) * (x_norm + 1) / 2, taken positionally as (coords, height, width) with
        # (x, y) points. grid_sample's align_corners=False convention, ((x_norm + 1) * W - 1)/2,
        # would give [[3.5, -0.5]] for the same input.
        # Snippet used to generate expected (stdlib only, H = 2, W = 4):
        #   (4 - 1) * (1.0 + 1) / 2, (2 - 1) * (-1.0 + 1) / 2 -> (3.0, 0.0)
        pts_norm = torch.tensor([[1.0, -1.0]], device=device, dtype=dtype)

        out = kornia.geometry.conversions.denormalize_pixel_coordinates(pts_norm, 2, 4)

        expected = torch.tensor([[3.0, 0.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    def test_convention_roundtrip_denormalize_of_normalize(self, device, dtype):
        # Convention pin: denormalize(normalize(p)) == p on a non-degenerate, non-square,
        # non-identity image size, so the two formulas are exact mutual inverses.
        # Snippet used to generate expected (by hand): the input itself.
        pts = torch.tensor([[1.0, 2.0], [3.0, 0.0]], device=device, dtype=dtype)

        norm = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 5, 7)
        out = kornia.geometry.conversions.denormalize_pixel_coordinates(norm, 5, 7)

        self.assert_close(out, pts)

    def test_convention_3d_component_order_and_roundtrip(self, device, dtype):
        # Convention pin (denormalize_pixel_coordinates3d has no test class of its own): same
        # (d, x, y) order as the 3-D normalizer, so the normalized origin maps to the per-axis
        # centres ((D - 1)/2, (W - 1)/2, (H - 1)/2), and the pair round-trips exactly.
        # Snippet used to generate expected (stdlib only, D = 3, H = 5, W = 9):
        #   (3 - 1) / 2, (9 - 1) / 2, (5 - 1) / 2 -> (1.0, 4.0, 2.0)
        centre = kornia.geometry.conversions.denormalize_pixel_coordinates3d(
            torch.tensor([[0.0, 0.0, 0.0]], device=device, dtype=dtype), 3, 5, 9
        )
        self.assert_close(centre, torch.tensor([[1.0, 4.0, 2.0]], device=device, dtype=dtype))

        pts = torch.tensor([[1.0, 2.0, 3.0]], device=device, dtype=dtype)
        norm = kornia.geometry.conversions.normalize_pixel_coordinates3d(pts, 3, 5, 9)
        out = kornia.geometry.conversions.denormalize_pixel_coordinates3d(norm, 3, 5, 9)
        self.assert_close(out, pts)

    def test_singleton_axes_are_exact_inverses(self, device, dtype):
        pts = torch.tensor([[0.0, 0.0], [0.25, -0.5]], device=device, dtype=dtype)
        norm = kornia.geometry.conversions.normalize_pixel_coordinates(pts, 1, 1)
        out = kornia.geometry.conversions.denormalize_pixel_coordinates(norm, 1, 1)
        self.assert_close(out, pts, atol=0.0, rtol=0.0)

        pts3d = torch.tensor([[0.0, 0.0, 0.0], [0.25, -0.5, 0.75]], device=device, dtype=dtype)
        norm3d = kornia.geometry.conversions.normalize_pixel_coordinates3d(pts3d, 1, 1, 1)
        out3d = kornia.geometry.conversions.denormalize_pixel_coordinates3d(norm3d, 1, 1, 1)
        self.assert_close(out3d, pts3d, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("bad_size", [0, -3], ids=["zero", "negative"])
    @pytest.mark.parametrize(
        ("op_name", "sizes"),
        [
            ("denormalize_pixel_coordinates", (5, 7)),
            ("denormalize_pixel_coordinates3d", (5, 7, 9)),
        ],
    )
    def test_non_positive_sizes_raise(self, op_name, sizes, bad_size, device, dtype):
        op = getattr(kornia.geometry.conversions, op_name)
        for index in range(len(sizes)):
            bad_sizes = list(sizes)
            bad_sizes[index] = bad_size
            coords = torch.zeros(1, len(sizes), device=device, dtype=dtype)
            with pytest.raises(ValueError, match="must be positive"):
                op(coords, *bad_sizes)

    @pytest.mark.parametrize(
        "op_name",
        [
            "normalize_pixel_coordinates",
            "denormalize_pixel_coordinates",
            "normalize_pixel_coordinates3d",
            "denormalize_pixel_coordinates3d",
        ],
    )
    def test_non_default_eps_warns_and_is_ignored(self, op_name, device, dtype):
        op = getattr(kornia.geometry.conversions, op_name)
        ndim = 3 if op_name.endswith("3d") else 2
        coords = torch.zeros(1, ndim, device=device, dtype=dtype)
        sizes = (1, 1, 1) if ndim == 3 else (1, 1)
        expected = op(coords, *sizes)
        with pytest.warns(FutureWarning, match="deprecated and ignored"):
            actual = op(coords, *sizes, eps=1.0)
        self.assert_close(actual, expected, atol=0.0, rtol=0.0)


@requires_torchscript
@pytest.mark.parametrize(
    ("op_name", "args"),
    [
        ("normalize_pixel_coordinates", (1, 1)),
        ("denormalize_pixel_coordinates", (1, 1)),
        ("normalize_pixel_coordinates3d", (1, 1, 1)),
        ("denormalize_pixel_coordinates3d", (1, 1, 1)),
    ],
)
def test_pixel_coordinate_singleton_policy_scripts(op_name, args, device, dtype):
    op = getattr(kornia.geometry.conversions, op_name)
    coords = torch.zeros(1, len(args), device=device, dtype=dtype)
    scripted = torch.jit.script(op)
    assert_close(scripted(coords, *args), op(coords, *args), atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("op_name", "ndim"),
    [
        ("normalize_pixel_coordinates", 2),
        ("denormalize_pixel_coordinates", 2),
        ("normalize_pixel_coordinates3d", 3),
        ("denormalize_pixel_coordinates3d", 3),
    ],
)
@pytest.mark.skipif(not dynamic_export_is_available(), reason=DYNAMIC_EXPORT_UNAVAILABLE_REASON)
def test_pixel_coordinate_export_crosses_singleton_boundary(op_name, ndim):
    op = getattr(kornia.geometry.conversions, op_name)

    class ExportCoordinates(torch.nn.Module):
        def forward(self, image, coords):
            if ndim == 2:
                return op(coords, image.shape[-2], image.shape[-1])
            return op(coords, image.shape[-3], image.shape[-2], image.shape[-1])

    image_shape = (1, 1, 2, 4) if ndim == 2 else (1, 1, 2, 3, 4)
    example = torch.zeros(image_shape)
    coords = torch.tensor([[0.0] * ndim, [0.5] * ndim])
    exported = torch.export.export(
        ExportCoordinates(),
        (example, coords),
        dynamic_shapes=({2: torch.export.Dim("singleton_axis", min=1, max=8)}, None),
    ).module()

    for runtime_size in (1, 5):
        runtime = torch.zeros(*image_shape[:2], runtime_size, *image_shape[3:])
        assert_close(exported(runtime, coords), ExportCoordinates()(runtime, coords), atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("op_name", "sizes"),
    [
        ("normalize_pixel_coordinates", (4, 5)),
        ("denormalize_pixel_coordinates", (4, 5)),
        ("normalize_pixel_coordinates3d", (4, 5, 6)),
        ("denormalize_pixel_coordinates3d", (4, 5, 6)),
        ("normal_transform_pixel", (4, 5)),
        ("normal_transform_pixel3d", (4, 5, 6)),
    ],
)
@pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
def test_non_default_eps_does_not_break_fullgraph_compile(op_name, sizes):
    op = getattr(kornia.geometry, op_name)
    value = torch.zeros(1, len(sizes))
    if op_name.startswith("normal_transform"):

        def captured(tensor):
            return op(*sizes, eps=1e-6, device=tensor.device, dtype=tensor.dtype)

        expected = op(*sizes, device=value.device, dtype=value.dtype)
    else:

        def captured(tensor):
            return op(tensor, *sizes, eps=1e-6)

        expected = op(value, *sizes)

    actual = torch.compile(captured, fullgraph=True)(value)
    assert_close(actual, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("is_3d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize(
    ("dtype", "runtime_sizes"),
    [
        (torch.float32, (1, 5)),
        (torch.bfloat16, (1, 257)),
        (torch.float16, (1, 2049)),
    ],
    ids=["float32", "bfloat16-rounding-boundary", "float16-rounding-boundary"],
)
@pytest.mark.skipif(not dynamic_export_is_available(), reason=DYNAMIC_EXPORT_UNAVAILABLE_REASON)
def test_normal_transform_export_crosses_singleton_boundary(is_3d, dtype, runtime_sizes):
    class ExportTransform(torch.nn.Module):
        def forward(self, image):
            if is_3d:
                return kornia.geometry.normal_transform_pixel3d(
                    image.shape[-3],
                    image.shape[-2],
                    image.shape[-1],
                    device=image.device,
                    dtype=image.dtype,
                )
            return kornia.geometry.normal_transform_pixel(
                image.shape[-2], image.shape[-1], device=image.device, dtype=image.dtype
            )

    image_shape = (1, 1, 2, 3, 4) if is_3d else (1, 1, 2, 4)
    example = torch.zeros(image_shape, dtype=dtype)
    exported = torch.export.export(
        ExportTransform(),
        (example,),
        dynamic_shapes=({2: torch.export.Dim("singleton_axis", min=1, max=max(runtime_sizes) + 1)},),
    ).module()

    for runtime_size in runtime_sizes:
        runtime = torch.zeros(*image_shape[:2], runtime_size, *image_shape[3:], dtype=dtype)
        assert_close(exported(runtime), ExportTransform()(runtime), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("size", [3, 11, 31, 251, 4051])
@pytest.mark.skipif(not dynamic_export_is_available(), reason=DYNAMIC_EXPORT_UNAVAILABLE_REASON)
def test_normal_transform_capture_matches_eager_bitwise(align_corners, size):
    """Graph capture must reproduce eager's normalization matrix exactly, under either convention.

    Eager evaluates the offset in Python doubles and rounds once on store, while the capture branch
    evaluates it in float32 so a symbolic size stays dynamic. Writing the ``align_corners=False``
    offset as ``1 / size - 1`` therefore rounded twice under capture and landed one float32 step
    away from eager. The five sizes here are exactly those below 5000 where the two forms disagree;
    writing the offset as the single division ``(1 - size) / size`` makes both paths round once.
    ``align_corners=True`` never had the defect and is parametrized to keep it that way.
    """

    class ExportTransform(torch.nn.Module):
        def forward(self, image):
            return kornia.geometry.normal_transform_pixel(
                image.shape[-2], image.shape[-1], device=image.device, align_corners=align_corners
            )

    example = torch.zeros(1, 1, 4, 2)
    exported = torch.export.export(
        ExportTransform(),
        (example,),
        dynamic_shapes=({3: torch.export.Dim("width", min=1, max=size + 1)},),
    ).module()

    runtime = torch.zeros(1, 1, 4, size)
    assert_close(exported(runtime), ExportTransform()(runtime), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("size", [3, 11, 31, 251, 4051])
@pytest.mark.skipif(not dynamic_export_is_available(), reason=DYNAMIC_EXPORT_UNAVAILABLE_REASON)
def test_normal_transform3d_capture_matches_eager_bitwise(align_corners, size):
    """The 3-D twin of the test above (#4503): the same single-division offset, the same sizes.

    All three spatial dims are dynamic, so the depth and height offsets round under capture as well;
    with only the width symbolic, a two-step ``ty``/``tz`` offset passes every size here.
    """

    class ExportTransform(torch.nn.Module):
        def forward(self, volume):
            return kornia.geometry.normal_transform_pixel3d(
                volume.shape[-3], volume.shape[-2], volume.shape[-1], device=volume.device, align_corners=align_corners
            )

    example = torch.zeros(1, 1, 2, 4, 2)
    exported = torch.export.export(
        ExportTransform(),
        (example,),
        dynamic_shapes=(
            {
                2: torch.export.Dim("depth", min=1, max=size + 1),
                3: torch.export.Dim("height", min=1, max=size + 1),
                4: torch.export.Dim("width", min=1, max=size + 1),
            },
        ),
    ).module()

    # Each axis takes the probed size in turn while the other two stay at a mixed static-looking
    # shape, so every offset is exercised at the size where the two-step form diverged, and the
    # 4051 row stays cheap (no size**3 volume is ever allocated).
    for shape in [(size, 4, 2), (2, size, 4), (4, 2, size), (size, size, 3), (3, size, size)]:
        runtime = torch.zeros(1, 1, *shape)
        assert_close(exported(runtime), ExportTransform()(runtime), atol=0.0, rtol=0.0)


class TestNormalTransformPixel(BaseTester):
    # normal_transform_pixel and normal_transform_pixel3d have no test class of their own in this
    # file -- their existing coverage lives in tests/geometry/transform/test_homography_warper.py.
    # The convention pins live here, next to the pixel-coordinate family whose [-1, 1] convention
    # they share. Every literal is the default align_corners=True mapping.

    def test_convention_returns_one_unbatched_matrix_in_the_ambient_default_dtype(self, device):
        # Convention pin: both helpers return exactly one matrix behind a leading axis of 1 --
        # (1, 3, 3) and (1, 4, 4) -- for every size; there is no batched form, and the sizes are
        # Python ints rather than tensors. With dtype=None the matrix is built by torch.tensor()
        # from Python floats, so its dtype is torch's AMBIENT default rather than float32
        # unconditionally: changing the process default changes the result. That is the mechanism
        # behind the former float32 constants in float64 homography pipelines: the public
        # homography functions now pass a floating or complex input dtype through explicitly
        # (an integer input still passes None and is cast afterwards, see kornia#3959).
        # The dtype fixture is dropped because the claim is about the *absence* of a dtype
        # argument, and the default is read back through torch.get_default_dtype() rather than
        # hardcoded, so the pin says "follows the ambient default" and not "is always float32".
        # The ambient-default leg runs on cpu whatever the device fixture says: the claim is about
        # which dtype is selected, not about placement, and MPS cannot represent float64 at all.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   normal_transform_pixel(4, 5).shape, .dtype      -> (1, 3, 3), torch.float32
        #   normal_transform_pixel3d(3, 5, 9).shape, .dtype -> (1, 4, 4), torch.float32
        #   torch.set_default_dtype(torch.float64)
        #   normal_transform_pixel(4, 5).dtype              -> torch.float64
        normal_transform_pixel = kornia.geometry.conversions.normal_transform_pixel
        normal_transform_pixel3d = kornia.geometry.conversions.normal_transform_pixel3d

        assert normal_transform_pixel(4, 5, device=device).shape == (1, 3, 3)
        assert normal_transform_pixel3d(3, 5, 9, device=device).shape == (1, 4, 4)
        assert normal_transform_pixel(4, 5, device=device).dtype == torch.get_default_dtype()
        assert normal_transform_pixel3d(3, 5, 9, device=device).dtype == torch.get_default_dtype()
        assert normal_transform_pixel(4, 5, device=device, dtype=torch.float16).dtype == torch.float16

        with _ambient_default_dtype(torch.float64):
            ambient_dtype = normal_transform_pixel(4, 5).dtype

        assert ambient_dtype == torch.float64, "normal_transform_pixel no longer follows the ambient default dtype"

    def test_convention_corner_aligned_scale_is_two_over_size_minus_one(self, device):
        # Convention pin: by default the matrix is diag(2/(width - 1), 2/(height - 1), 1) with a -1
        # offset, so pixel CENTRES 0 and size - 1 land exactly on -1 and +1 (corner-aligned);
        # grid_sample's half-pixel mapping (2*x + 1)/width - 1 would send columns 0, 4, 2 to
        # -0.8, 0.8, 0.0 instead of -1.0, 1.0, 0.0. Sizes 3 and 5 keep both scales exact, so the
        # comparison runs at atol=rtol=0.
        # Snippet used to generate expected (stdlib only, height = 3, width = 5):
        #   2 / (5 - 1), 2 / (3 - 1)               -> 0.5, 1.0
        matrix = kornia.geometry.conversions.normal_transform_pixel(3, 5, device=device, dtype=torch.float32)

        expected = torch.tensor(
            [[[0.5, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]], device=device, dtype=torch.float32
        )
        self.assert_close(matrix, expected, atol=0.0, rtol=0.0)

    def test_convention_agrees_with_normalize_pixel_coordinates(self, device, dtype):
        # Convention pin: the matrix is the homogeneous form of normalize_pixel_coordinates.
        # At sizes (3, 5) both scales are exact, so both routes hit the same literal at
        # atol=rtol=0 on five points, including a half-pixel and an out-of-image one. At (2, 28),
        # where 2/27 is inexact, the routes round in different places (the helper elementwise in
        # the working dtype, the matrix through a matmul) and are held to 2 * eps of the format
        # the matmul rounds its inputs to (see _matmul_input_eps).
        # Snippet used to generate expected (stdlib only, height = 3, width = 5):
        #   x -> 2 * x / 4 - 1 for x in (0, 4, 2, 1, 6) -> -1.0, 1.0, 0.0, -0.5, 2.0
        #   y -> 2 * y / 2 - 1 for y in (0, 2, 1, 0.5, 0) -> -1.0, 1.0, 0.0, -0.5, -1.0
        _skip_if_dtype_unavailable(device, dtype)
        conversions = kornia.geometry.conversions

        def both_routes(pixels, height, width):
            via_helper = conversions.normalize_pixel_coordinates(pixels, height, width)
            matrix = conversions.normal_transform_pixel(height, width, device=device, dtype=dtype)[0]
            homogeneous = torch.cat([pixels, torch.ones_like(pixels[:, :1])], dim=-1)
            return via_helper, (matrix @ homogeneous.transpose(0, 1)).transpose(0, 1)[:, :2]

        pixels = torch.tensor([[0.0, 0.0], [4.0, 2.0], [2.0, 1.0], [1.0, 0.5], [6.0, 0.0]], device=device, dtype=dtype)
        expected = torch.tensor(
            [[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0], [-0.5, -0.5], [2.0, -1.0]], device=device, dtype=dtype
        )
        via_helper, via_matrix = both_routes(pixels, 3, 5)
        self.assert_close(via_helper, expected, atol=0.0, rtol=0.0)
        self.assert_close(via_matrix, expected, atol=0.0, rtol=0.0)

        # The grid is built from an int64 arange cast afterwards: some MPS builds have no bfloat16 arange.
        y_grid, x_grid = torch.meshgrid(
            torch.arange(2, device=device).to(dtype), torch.arange(28, device=device).to(dtype), indexing="ij"
        )
        via_helper, via_matrix = both_routes(torch.stack([x_grid.reshape(-1), y_grid.reshape(-1)], dim=-1), 2, 28)
        # .float() because the difference of two bfloat16 values is not representable in bfloat16.
        largest_gap = (via_helper.float() - via_matrix.float()).abs().max().item()
        assert largest_gap <= 2 * _matmul_input_eps(device, dtype), (
            f"the two routes differ by {largest_gap!r} at (2, 28) in {dtype}"
        )

    def test_convention_3d_matrix_acts_on_x_y_z_one(self, device):
        # Convention pin: normal_transform_pixel3d(depth, height, width) returns a 4x4 whose
        # diagonal is (2/(width - 1), 2/(height - 1), 2/(depth - 1), 1) -- the matrix acts on
        # homogeneous (x, y, z, 1) with x scaled by WIDTH, y by HEIGHT and z by DEPTH, i.e. the
        # reverse of its own argument order -- and is corner-aligned like the 2-D form, so
        # (0, 0, 0) maps to (-1, -1, -1) and (width - 1, height - 1, depth - 1) to (1, 1, 1).
        # (depth, height, width) = (3, 5, 9) keeps 2/8, 2/4 and 2/2 exact, so the comparison runs
        # at atol=rtol=0.
        # Snippet used to generate expected (stdlib only):
        #   2 / (9 - 1), 2 / (5 - 1), 2 / (3 - 1) -> 0.25, 0.5, 1.0
        #   matrix @ (0, 0, 0, 1) -> (-1, -1, -1, 1);  matrix @ (8, 4, 2, 1) -> (1, 1, 1, 1)
        matrix = kornia.geometry.conversions.normal_transform_pixel3d(3, 5, 9, device=device, dtype=torch.float32)

        expected = torch.tensor(
            [[[0.25, 0.0, 0.0, -1.0], [0.0, 0.5, 0.0, -1.0], [0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=torch.float32,
        )
        self.assert_close(matrix, expected, atol=0.0, rtol=0.0)

    def test_convention_3d_component_order_permutes_normalize_pixel_coordinates3d(self, device, dtype):
        # Convention pin: normal_transform_pixel3d and normalize_pixel_coordinates3d order their
        # components differently, so a 3-D grid built for one is silently permuted by the other.
        # The matrix consumes (x, y, z); the helper consumes (d, x, y) (pinned in
        # TestNormalizePixelCoordinates.test_convention_3d_component_order_is_depth_x_y). The same
        # voxel therefore produces the same three numbers in two different slot orders --
        # helper[(1, 2, 0)] == matrix route -- which is what this pin asserts, at atol=rtol=0.
        # (depth, height, width) = (9, 5, 3) keeps every scale exact in every dtype.
        # Snippet used to generate expected (stdlib only, depth = 9, height = 5, width = 3):
        #   helper (d, x, y) = (7, 2, 1) -> 2*7/8 - 1, 2*2/2 - 1, 2*1/4 - 1 -> [0.75, 1.0, -0.5]
        #   matrix (x, y, z) = (2, 1, 7) -> 2*2/2 - 1, 2*1/4 - 1, 2*7/8 - 1 -> [1.0, -0.5, 0.75]
        _skip_if_dtype_unavailable(device, dtype)
        voxel_for_helper = torch.tensor([[[7.0, 2.0, 1.0]]], device=device, dtype=dtype)
        voxel_for_matrix = torch.tensor([[2.0], [1.0], [7.0], [1.0]], device=device, dtype=dtype)

        via_helper = kornia.geometry.conversions.normalize_pixel_coordinates3d(voxel_for_helper, 9, 5, 3)[0, 0]
        matrix = kornia.geometry.conversions.normal_transform_pixel3d(9, 5, 3, device=device, dtype=dtype)
        via_matrix = (matrix[0] @ voxel_for_matrix)[:3, 0]

        self.assert_close(via_helper, torch.tensor([0.75, 1.0, -0.5], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(via_matrix, torch.tensor([1.0, -0.5, 0.75], device=device, dtype=dtype), atol=0.0, rtol=0.0)
        self.assert_close(via_helper[[1, 2, 0]], via_matrix, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("ndim", "arg_name", "diagonal"),
        [
            ("2d", "height", [0.5, None]),
            ("2d", "width", [None, 1.0]),
            ("3d", "depth", [0.25, 0.5, None]),
            ("3d", "height", [0.25, None, 1.0]),
            ("3d", "width", [None, 0.5, 1.0]),
        ],
        ids=["2d-height", "2d-width", "3d-depth", "3d-height", "3d-width"],
    )
    def test_singleton_axis_maps_to_center(self, ndim, arg_name, diagonal, device):
        expected = list(diagonal)
        axis = diagonal.index(None)
        expected[axis] = 1.0

        if ndim == "2d":
            sizes = {"height": 3, "width": 5}
            sizes[arg_name] = 1
            matrix = kornia.geometry.conversions.normal_transform_pixel(
                sizes["height"], sizes["width"], device=device, dtype=torch.float32
            )
        else:
            sizes = {"depth": 3, "height": 5, "width": 9}
            sizes[arg_name] = 1
            matrix = kornia.geometry.conversions.normal_transform_pixel3d(
                sizes["depth"], sizes["height"], sizes["width"], device=device, dtype=torch.float32
            )

        scales = torch.stack([matrix[0, i, i] for i in range(len(expected))])

        self.assert_close(scales, torch.tensor(expected, device=device, dtype=torch.float32), atol=0.0, rtol=0.0)
        self.assert_close(matrix[0, axis, -1], torch.tensor(0.0, device=device), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("op_name", "sizes"), [("normal_transform_pixel", (3, 1)), ("normal_transform_pixel3d", (3, 1, 5))]
    )
    def test_non_default_eps_warns_and_is_ignored(self, op_name, sizes, device):
        op = getattr(kornia.geometry.conversions, op_name)
        default = op(*sizes, device=device, dtype=torch.float32)
        with pytest.warns(FutureWarning, match="deprecated and ignored"):
            overridden = op(*sizes, eps=1.0, device=device, dtype=torch.float32)
        self.assert_close(default, overridden, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("invalid_size", [0, -3], ids=["zero", "negative"])
    @pytest.mark.parametrize(
        ("ndim", "arg_name"),
        [("2d", "height"), ("2d", "width"), ("3d", "depth"), ("3d", "height"), ("3d", "width")],
    )
    def test_non_positive_size_raises(self, ndim, arg_name, invalid_size, device):
        if ndim == "2d":
            sizes = {"height": 3, "width": 5}
            sizes[arg_name] = invalid_size
            with pytest.raises(ValueError, match="Input image size must be positive"):
                kornia.geometry.conversions.normal_transform_pixel(sizes["height"], sizes["width"], device=device)
        else:
            sizes = {"depth": 3, "height": 5, "width": 9}
            sizes[arg_name] = invalid_size
            with pytest.raises(ValueError, match="Input image size must be positive"):
                kornia.geometry.conversions.normal_transform_pixel3d(
                    sizes["depth"], sizes["height"], sizes["width"], device=device
                )

    @requires_torchscript
    @pytest.mark.parametrize("ndim", ["2d", "3d"])
    @pytest.mark.parametrize(
        ("default_dtype", "size"), [(torch.float16, 2049), (torch.bfloat16, 257)], ids=["float16", "bfloat16"]
    )
    def test_half_default_dtype_does_not_round_the_size_under_tracing(self, ndim, default_dtype, size, device):
        # The graph-capture branch keeps the size arithmetic in at least float32 because a half
        # type cannot hold every practical image size. That promotion has to key off the dtype the
        # matrix is actually built in, not off the ``dtype`` ARGUMENT: with ``dtype=None`` the
        # matrix inherits torch.get_default_dtype(), which may itself be a half type, and reading
        # the argument alone leaves the size rounded in exactly the case the promotion exists for.
        # The coordinate helpers resolve the output dtype first and were always right here; these
        # two did not, so nothing else in this file covers the ``dtype=None`` + half-default cell.
        # Sizes are picked so the size ITSELF is unrepresentable in the default dtype AND the
        # rounding survives into the scale: float16 holds 2049 only as 2048, bfloat16 holds 257
        # only as 256. Merely-unrepresentable is not enough -- at float16 and size 3001 the two
        # paths compute 2/3000 and 2/2999, which round to the SAME float16, so that cell would
        # pass whether or not the promotion happens. 2049 and 257 are the smallest sizes at which
        # each dtype actually disagrees under torch.jit.trace.
        class NormalTransformPixel(torch.nn.Module):
            def forward(self, image):
                if ndim == "3d":
                    return kornia.geometry.conversions.normal_transform_pixel3d(
                        image.shape[-3], image.shape[-2], image.shape[-1], device=image.device
                    )
                return kornia.geometry.conversions.normal_transform_pixel(
                    image.shape[-2], image.shape[-1], device=image.device
                )

        previous = torch.get_default_dtype()
        torch.set_default_dtype(default_dtype)
        try:
            shape = (1, 1, 3, size, 5) if ndim == "3d" else (1, 1, size, 5)
            image = torch.zeros(*shape, device=device)
            traced = torch.jit.trace(NormalTransformPixel(), image)
            self.assert_close(traced(image), NormalTransformPixel()(image), atol=0.0, rtol=0.0)
        finally:
            torch.set_default_dtype(previous)

    @pytest.mark.parametrize(
        ("requested_dtype", "accepted"),
        [
            (torch.int64, False),
            (torch.int32, False),
            (torch.uint8, False),
            (torch.bool, False),
            (torch.float16, True),
            (torch.bfloat16, True),
            (torch.complex64, True),
            (torch.float8_e4m3fn, True),
        ],
    )
    def test_convention_integer_dtype_is_rejected_3959(self, device, requested_dtype, accepted):
        # Both helpers accept every floating and complex dtype and reject integer and bool dtypes
        # with kornia's own ValueError, which would otherwise truncate the fractional scales to 0
        # and map every pixel to (-1, -1). The rejection is uniform over sizes (a 3-pixel axis,
        # whose scale 2/(3 - 1) is integral, is rejected too) and unconditional: it is not a
        # KORNIA_CHECK, so disable_checks() leaves it on. The accepted cells assert the values
        # too, since an all-zero matrix would satisfy a dtype/shape check; the comparison is widened
        # to complex128 on cpu (mps has neither), with a tolerance sized for float8_e4m3fn.
        conversions = kornia.geometry.conversions
        calls = [
            (lambda: conversions.normal_transform_pixel(4, 5, device=device, dtype=requested_dtype), (1, 3, 3)),
            (lambda: conversions.normal_transform_pixel3d(2, 4, 5, device=device, dtype=requested_dtype), (1, 4, 4)),
        ]
        if not accepted:
            calls.append((lambda: conversions.normal_transform_pixel(3, 3, device=device, dtype=requested_dtype), None))
            checks_were_enabled = are_checks_enabled()
            disable_checks()
            try:
                for call, _ in calls:
                    with pytest.raises(ValueError, match="floating point or complex"):
                        call()
            finally:
                if checks_were_enabled:
                    enable_checks()
            return

        expected = {
            (1, 3, 3): [[[0.5, 0.0, -1.0], [0.0, 2.0 / 3.0, -1.0], [0.0, 0.0, 1.0]]],
            (1, 4, 4): [
                [[0.5, 0.0, 0.0, -1.0], [0.0, 2.0 / 3.0, 0.0, -1.0], [0.0, 0.0, 2.0, -1.0], [0.0, 0.0, 0.0, 1.0]]
            ],
        }
        for call, shape in calls:
            matrix = call()
            assert matrix.dtype == requested_dtype
            assert matrix.shape == shape
            assert matrix.device.type == torch.device(device).type
            self.assert_close(
                matrix.cpu().to(torch.complex128),
                torch.tensor(expected[shape], dtype=torch.complex128),
                atol=0.05,
                rtol=0.05,
            )


class TestNormalizeHomography(BaseTester):
    # normalize_homography, denormalize_homography, normalize_homography3d and
    # denormalize_homography3d have no test class of their own in this file -- their existing
    # coverage lives in tests/geometry/transform/test_homography_warper.py. The convention pins live
    # here, next to normal_transform_pixel, whose corner-aligned convention all four inherit.
    # The CONVENTION pins below (composition, direction, round-trip, batching, 3-D) use sizes of
    # the form 2**k + 1 (3, 5, 9, 17) so that every 2/(size - 1) is exact in every dtype and those
    # pins compare at atol=rtol=0. The exactness invariant is theirs alone -- the numerical pins below
    # deliberately step outside it (the round-trip pin's non-dyadic (4, 5)/(8, 9) legs at
    # atol=32*eps, the #3960 shape-guard cells), so a new atol=0 pin belongs here
    # only at these sizes AND with a literal whose intermediates are exact. The invariant also
    # leans on the SHAPE of the normalization matrices -- upper-triangular with power-of-two
    # pivots -- surviving BOTH inverse routes actually in play (the functions do NOT share one):
    # normalize_homography inverts through _inverse_3x3_closed_form (cofactor arithmetic, in
    # float32 for half dtypes -- products and sums of dyadic values, then division by a
    # power-of-two determinant, all exact), while denormalize_homography and both 3-D functions
    # go through _torch_inverse_cast (torch.linalg.inv in eager mode,
    # rounding-free on such triangular matrices, with a float32 upcast for half dtypes and a
    # closed-form 3x3 fallback under tracing -- each exactness-preserving on these values). A
    # future non-triangular normalization (a #3904 align_corners variant, say) voids the atol=0
    # claim on EVERY route and needs a tolerance instead.
    # NOTE: kornia#3904 landed and moved none of these. normalize_homography and
    # denormalize_homography now take an align_corners argument and forward it to
    # normal_transform_pixel, but it defaults to True, so the composition, direction, round-trip,
    # batching and 3-D pins here -- and the #3957 singleton pin -- still see the
    # corner-aligned 2/(size - 1) constants they were written against. normalize_homography3d and
    # denormalize_homography3d take the same argument with the same default since #4503. A change to
    # that default, not the parameter, is what would flip them.
    # They record current default behavior; none of them ratifies that choice as contract.

    def test_gradcheck(self, device):
        # The four functions are on the warp paths and are differentiable in their
        # homography argument, and nothing in the suite checked that: neither this file nor
        # test_homography_warper.py had a gradcheck for any of them before this pin
        # (`grep -rn "normalize_homography" tests/ | grep gradcheck` was empty). Each is linear in
        # the homography -- a fixed matrix on each side -- so the gradient is the composition of
        # the two normalization matrices and any evaluation point checks the same thing; a
        # non-identity one is used anyway so that a route which silently ignored its input would
        # not still agree numerically. The dsize arguments are Python ints, so they are bound
        # through partial rather than passed as gradcheck inputs.
        # normal_transform_pixel and normal_transform_pixel3d get no gradcheck on purpose: they
        # take ints and return a constant matrix, so there is no input to differentiate.
        dtype = torch.float64
        homography = torch.tensor([[[1.0, 0.2, 3.0], [0.1, 1.0, -2.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        homography3d = torch.eye(4, device=device, dtype=dtype)[None] + 0.1

        self.gradcheck(
            partial(kornia.geometry.conversions.normalize_homography, dsize_src=(4, 5), dsize_dst=(8, 9)),
            (homography,),
        )
        self.gradcheck(
            partial(kornia.geometry.conversions.denormalize_homography, dsize_src=(4, 5), dsize_dst=(8, 9)),
            (homography,),
        )
        self.gradcheck(
            partial(kornia.geometry.conversions.normalize_homography3d, dsize_src=(2, 4, 5), dsize_dst=(3, 8, 9)),
            (homography3d,),
        )
        self.gradcheck(
            partial(kornia.geometry.conversions.denormalize_homography3d, dsize_src=(2, 4, 5), dsize_dst=(3, 8, 9)),
            (homography3d,),
        )

    @pytest.mark.parametrize("int_dtype", [torch.int64, torch.int32, torch.uint8, torch.bool])
    @pytest.mark.parametrize("dsize_dst", [(2, 2, 2), (2, 2, 5)])
    def test_exception_denormalize_homography3d_rejects_integer_homography(self, device, int_dtype, dsize_dst):
        # An integer homography used to cast the normalization matrices back to integers:
        # torch.eye(4, dtype=int64) with sizes (2, 2, 2) returned diag(0, 0, 0, 1) and with
        # dst (2, 2, 5) raised a singular-matrix error from the integer-truncated inverse.
        # The function rejects the dtype up front; the caller casts (see #3959 for the siblings).
        # Snippet used to generate the old behaviour (torch only):
        #   denormalize_homography3d(torch.eye(4, dtype=torch.int64), (2, 2, 2), (2, 2, 2)) -> diag(0, 0, 0, 1)
        #   denormalize_homography3d(torch.eye(4, dtype=torch.int64), (2, 2, 2), (2, 2, 5)) -> _LinAlgError
        homography = torch.eye(4, device=device).to(int_dtype)
        with pytest.raises(TypeCheckError, match=r"dst_pix_trans_src_pix.*floating point.*" + str(int_dtype)):
            kornia.geometry.conversions.denormalize_homography3d(homography, (2, 2, 2), dsize_dst)
        with pytest.raises(TypeError):
            kornia.geometry.conversions.denormalize_homography3d(homography[None], (2, 2, 2), dsize_dst)

    @pytest.mark.parametrize("complex_dtype", [torch.complex64, torch.complex128])
    def test_exception_denormalize_homography3d_rejects_complex_homography(self, complex_dtype):
        # CPU tensors: the guard runs before any arithmetic and MPS has no complex128.
        # _torch_inverse_cast inverts complex matrices in float32, so complex128 lost ~7e-8 on an
        # identity transform (equal sizes, (8, 8, 8)). Only real floating point is accepted.
        # Snippet used to generate the old behaviour (torch only):
        #   H = torch.eye(4, dtype=torch.complex128)
        #   (denormalize_homography3d(H, (8, 8, 8), (8, 8, 8)) - H).abs().max() -> 6.8e-08
        homography = torch.eye(4, dtype=complex_dtype)
        with pytest.raises(TypeCheckError, match=r"dst_pix_trans_src_pix.*real floating point.*" + str(complex_dtype)):
            kornia.geometry.conversions.denormalize_homography3d(homography, (8, 8, 8), (8, 8, 8))

    def test_dynamo_denormalize_homography3d(self, device, dtype, torch_optimizer):
        homography = torch.eye(4, device=device, dtype=dtype)[None] + 0.125
        op = partial(kornia.geometry.conversions.denormalize_homography3d, dsize_src=(3, 5, 9), dsize_dst=(5, 9, 17))
        actual = torch_optimizer(op)(homography)
        expected = op(homography)

        self.assert_close(actual, expected)

    def test_convention_maps_normalized_src_to_normalized_dst(self, device, dtype):
        # Convention pin: the returned matrix has the SAME src -> dst direction as its input,
        # re-expressed in the two [-1, 1] frames -- it maps normalized src coordinates to
        # normalized dst coordinates, and it is size-aware: a +2 px shift in a 5-wide image becomes
        # a +1.0 shift in normalized units (2 px * 2/(5 - 1)).
        # Only the matrix is asserted: the pixel-level reading in the snippet -- src (1, 1)
        # normalized, pushed through the result, landing on the normalization of the dst pixel
        # (3, 1) -- is pure arithmetic on the bitwise-pinned matrix and this test's constants.
        # NOTE: covered by this class's kornia#3904 note above; recorded, not a ratified contract.
        # Snippet used to generate expected (stdlib only, height = 3, width = 5 on both sides):
        #   2 / (5 - 1) = 0.5, so the +2 px translation becomes 2 * 0.5 = 1.0
        #   src (1, 1) -> (2*1/4 - 1, 2*1/2 - 1) = (-0.5, 0.0)
        #   dst (3, 1) -> (2*3/4 - 1, 2*1/2 - 1) = ( 0.5, 0.0)
        _skip_if_dtype_unavailable(device, dtype)
        translate_two_px = torch.tensor(
            [[[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )

        normalized = kornia.geometry.conversions.normalize_homography(translate_two_px, (3, 5), (3, 5))

        expected = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        self.assert_close(normalized, expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("size", [3, 4, 7, 16])
    def test_convention_identity_at_equal_sizes_is_the_identity_to_one_float32_step(self, device, size):
        # For equal source and destination sizes the identity homography normalizes back to the
        # identity to within one float32 rounding step (2**-24); which sizes land on exactly 0 is a
        # property of the inverse-and-matmul chain and is not pinned.
        _skip_if_dtype_unavailable(device, torch.float32)
        identity = torch.eye(3, device=device, dtype=torch.float32)[None]

        normalized = kornia.geometry.conversions.normalize_homography(identity, (size, size), (size, size))

        assert (normalized - identity).abs().max().item() <= 2.0**-24

    def test_convention_dsize_src_is_the_right_factor_and_dsize_dst_the_left(self, device, dtype):
        # Convention pin: normalize_homography(H, dsize_src, dsize_dst) composes
        # N(dsize_dst) @ H @ N(dsize_src)^-1 -- the source size drives the RIGHT (input) factor and
        # the destination size the LEFT (output) factor. Both sizes are asymmetric here ((3, 5) and
        # (5, 9)) and the same call with the two size arguments exchanged is pinned to its own,
        # different literal: that second literal is what makes this a direction pin rather than a
        # value pin, since the reversed composition is exactly the mistake a caller makes.
        # Snippet used to generate expected (torch only, executed on cpu float64 and float32):
        #   H = [[2, 0.5, 2], [-0.25, 1, 1], [0, 0, 1]]
        #   normalize_homography(H, (3, 5), (5, 9))
        #     -> [[1.0, 0.125, 0.625], [-0.25, 0.5, -0.25], [0.0, 0.0, 1.0]]
        #   normalize_homography(H, (5, 9), (3, 5))
        #     -> [[4.0, 0.5, 4.5], [-1.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
        _skip_if_dtype_unavailable(device, dtype)
        homography = torch.tensor(_DIRECTION_H, device=device, dtype=dtype)

        normalized = kornia.geometry.conversions.normalize_homography(homography, (3, 5), (5, 9))
        swapped = kornia.geometry.conversions.normalize_homography(homography, (5, 9), (3, 5))

        self.assert_close(
            normalized,
            torch.tensor([[[1.0, 0.125, 0.625], [-0.25, 0.5, -0.25], [0.0, 0.0, 1.0]]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
        )
        self.assert_close(
            swapped,
            torch.tensor([[[4.0, 0.5, 4.5], [-1.0, 2.0, 1.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_denormalize_is_the_mirror_composition(self, device, dtype):
        # Convention pin: denormalize_homography(H, dsize_src, dsize_dst) composes
        # N(dsize_dst)^-1 @ H @ N(dsize_src) -- the exact mirror of normalize_homography, with the
        # same argument roles (source size on the right, destination size on the left) and the two
        # normalization matrices exchanged. Pinned on the same asymmetric input and sizes as the
        # normalize pin above, so the two literals can be read side by side; they differ, which is
        # what rules out the two functions being the same map.
        # Snippet used to generate expected (torch only, executed on cpu float64 and float32):
        #   H = [[2, 0.5, 2], [-0.25, 1, 1], [0, 0, 1]]
        #   denormalize_homography(H, (3, 5), (5, 9))
        #     -> [[4.0, 2.0, 2.0], [-0.25, 2.0, 2.5], [0.0, 0.0, 1.0]]
        _skip_if_dtype_unavailable(device, dtype)
        homography = torch.tensor(_DIRECTION_H, device=device, dtype=dtype)

        denormalized = kornia.geometry.conversions.denormalize_homography(homography, (3, 5), (5, 9))

        self.assert_close(
            denormalized,
            torch.tensor([[[4.0, 2.0, 2.0], [-0.25, 2.0, 2.5], [0.0, 0.0, 1.0]]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_normalize_and_denormalize_round_trip(self, device, dtype):
        # Convention pin: the two functions are mutual inverses, in BOTH compositions -- each is
        # executed on its own here rather than one being inferred from the other -- on a general
        # projective homography whose bottom row is non-zero.
        # Two legs. With dyadic sizes ((3, 5) and (5, 9)) every normalization constant is exact,
        # and THIS literal is chosen so that every intermediate product and sum is exactly
        # representable too (exact constants alone do not make the round trip bitwise -- that is a
        # property of the whole computation, not of the sizes or of the entries; the
        # triangular-inverse mechanism in the class header is part of it), so the round trip
        # returns the input bit for bit and that leg runs at atol=rtol=0. Cross-file:
        # TestHomographyWarper::test_consistency in
        # tests/geometry/transform/test_homography_warper.py (back-pointer there) exercises the
        # same high-level mutual-inverse invariant, on its own literal, sizes and tolerances. With
        # non-dyadic sizes ((4, 5) and (8, 9)) the constants are rounded and the round trip is only
        # approximate; its tolerance is sized from the mechanism rather than from a measurement --
        # each entry passes through four matrix products and TWO 3x3 inverses, one per function and
        # by different routines (normalize_homography inverts N_src with _inverse_3x3_closed_form,
        # denormalize_homography inverts N_dst with _torch_inverse_cast), so the error is a small
        # multiple of eps times the largest entry (max |H| = 4) -- giving atol = 32 * eps and
        # rtol = 8 * eps. Both compositions are asserted at those sizes, not just one: they do not
        # land on the same figure, and quoting one of them for the other is the mistake a
        # single-leg pin invites. Measured float32 deviations, sample points against a bound of
        # 3.8e-06: 1.19e-07 for denormalize(normalize(H)) and 2.38e-07 for the reverse.
        # Snippet used to generate expected (torch only, executed on cpu at every dtype):
        #   H = [[1.25, 0.25, 4], [-0.5, 0.75, 2], [0.0625, 0.125, 1]]
        #   denormalize_homography(normalize_homography(H, (3, 5), (5, 9)), (3, 5), (5, 9)) == H  (bitwise)
        #   normalize_homography(denormalize_homography(H, (3, 5), (5, 9)), (3, 5), (5, 9)) == H  (bitwise)
        _skip_if_dtype_unavailable(device, dtype)
        normalize_homography = kornia.geometry.conversions.normalize_homography
        denormalize_homography = kornia.geometry.conversions.denormalize_homography
        homography = torch.tensor(_ROUND_TRIP_H, device=device, dtype=dtype)

        denorm_of_norm = denormalize_homography(normalize_homography(homography, (3, 5), (5, 9)), (3, 5), (5, 9))
        norm_of_denorm = normalize_homography(denormalize_homography(homography, (3, 5), (5, 9)), (3, 5), (5, 9))

        self.assert_close(denorm_of_norm, homography, atol=0.0, rtol=0.0)
        self.assert_close(norm_of_denorm, homography, atol=0.0, rtol=0.0)

        eps = torch.finfo(dtype).eps
        non_dyadic = denormalize_homography(normalize_homography(homography, (4, 5), (8, 9)), (4, 5), (8, 9))
        non_dyadic_reverse = normalize_homography(denormalize_homography(homography, (4, 5), (8, 9)), (4, 5), (8, 9))

        self.assert_close(non_dyadic, homography, atol=32.0 * eps, rtol=8.0 * eps)
        self.assert_close(non_dyadic_reverse, homography, atol=32.0 * eps, rtol=8.0 * eps)

    def test_convention_batch_is_per_sample(self, device, dtype):
        # Convention pin: both functions are per-sample -- the result for one batch element does not
        # depend on the others, bit for bit -- and the leading batch dimension is preserved. Pinned
        # on a batch of two different homographies, comparing element 1 of the batched call against
        # the single-element call.
        _skip_if_dtype_unavailable(device, dtype)
        normalize_homography = kornia.geometry.conversions.normalize_homography
        denormalize_homography = kornia.geometry.conversions.denormalize_homography
        batch = torch.tensor([_DIRECTION_H[0], _ROUND_TRIP_H[0]], device=device, dtype=dtype)

        normalized = normalize_homography(batch, (3, 5), (5, 9))
        denormalized = denormalize_homography(batch, (3, 5), (5, 9))

        assert normalized.shape == (2, 3, 3)
        self.assert_close(normalized[1], normalize_homography(batch[1:], (3, 5), (5, 9))[0], atol=0.0, rtol=0.0)
        self.assert_close(denormalized[1], denormalize_homography(batch[1:], (3, 5), (5, 9))[0], atol=0.0, rtol=0.0)

    def test_convention_3d_dsize_is_depth_height_width(self, device, dtype):
        # Convention pin: normalize_homography3d takes (depth, height, width) size tuples, composes
        # them the same way as the 2-D function (source size on the right, destination size on the
        # left) and returns a 4x4 acting on homogeneous (x, y, z, 1). Both the call and the call
        # with the two size arguments exchanged are pinned, so the pin is about direction and not
        # only about values; the sizes are asymmetric in all three axes ((3, 5, 9) and (5, 9, 17)),
        # so a (width, height, depth) reading of either tuple would give a different matrix.
        # Snippet used to generate expected (torch only, executed on cpu float64 and float32):
        #   H = [[2, 0.5, 0.25, 2], [-0.25, 1, 0.5, 1], [0.125, -0.5, 2, 3], [0, 0, 0, 1]]
        #   normalize_homography3d(H, (3, 5, 9), (5, 9, 17))
        #     -> [[1.0, 0.125, 0.03125, 0.40625], [-0.25, 0.5, 0.125, -0.375],
        #         [0.25, -0.5, 1.0, 1.25], [0.0, 0.0, 0.0, 1.0]]
        #   normalize_homography3d(H, (5, 9, 17), (3, 5, 9))
        #     -> [[4.0, 0.5, 0.125, 4.125], [-1.0, 2.0, 0.5, 1.0],
        #         [1.0, -2.0, 4.0, 5.0], [0.0, 0.0, 0.0, 1.0]]
        _skip_if_dtype_unavailable(device, dtype)
        homography = torch.tensor(_DIRECTION_H3D, device=device, dtype=dtype)

        normalized = kornia.geometry.conversions.normalize_homography3d(homography, (3, 5, 9), (5, 9, 17))
        swapped = kornia.geometry.conversions.normalize_homography3d(homography, (5, 9, 17), (3, 5, 9))

        self.assert_close(
            normalized,
            torch.tensor(
                [
                    [
                        [1.0, 0.125, 0.03125, 0.40625],
                        [-0.25, 0.5, 0.125, -0.375],
                        [0.25, -0.5, 1.0, 1.25],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ],
                device=device,
                dtype=dtype,
            ),
            atol=0.0,
            rtol=0.0,
        )
        self.assert_close(
            swapped,
            torch.tensor(
                [
                    [
                        [4.0, 0.5, 0.125, 4.125],
                        [-1.0, 2.0, 0.5, 1.0],
                        [1.0, -2.0, 4.0, 5.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ],
                device=device,
                dtype=dtype,
            ),
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_3d_denormalize_is_the_mirror_composition(self, device, dtype):
        # Convention pin: denormalize_homography3d(H, dsize_src, dsize_dst) composes
        # N(dsize_dst)^-1 @ H @ N(dsize_src) -- the mirror of normalize_homography3d, with the same
        # (depth, height, width) argument roles. Pinned on the same input and sizes as the 3-D
        # normalize pin above, and with the size arguments exchanged, so the pin is about direction
        # as well as values.
        # Snippet used to generate expected (torch only, executed on cpu float64; the closed form
        # inv(N_dst) @ H @ N_src with N = normal_transform_pixel3d matches it to 0.0):
        #   H = [[2, 0.5, 0.25, 2], [-0.25, 1, 0.5, 1], [0.125, -0.5, 2, 3], [0, 0, 0, 1]]
        #   denormalize_homography3d(H, (3, 5, 9), (5, 9, 17))
        #     -> [[4.0, 2.0, 2.0, 2.0], [-0.25, 2.0, 2.0, 3.0],
        #         [0.0625, -0.5, 4.0, 4.75], [0.0, 0.0, 0.0, 1.0]]
        #   denormalize_homography3d(H, (5, 9, 17), (3, 5, 9))
        #     -> [[1.0, 0.5, 0.5, 1.0], [-0.0625, 0.5, 0.5, 1.5],
        #         [0.015625, -0.125, 1.0, 2.375], [0.0, 0.0, 0.0, 1.0]]
        _skip_if_dtype_unavailable(device, dtype)
        homography = torch.tensor(_DIRECTION_H3D, device=device, dtype=dtype)

        denormalized = kornia.geometry.conversions.denormalize_homography3d(homography, (3, 5, 9), (5, 9, 17))
        swapped = kornia.geometry.conversions.denormalize_homography3d(homography, (5, 9, 17), (3, 5, 9))

        self.assert_close(
            denormalized,
            torch.tensor(
                [[[4.0, 2.0, 2.0, 2.0], [-0.25, 2.0, 2.0, 3.0], [0.0625, -0.5, 4.0, 4.75], [0.0, 0.0, 0.0, 1.0]]],
                device=device,
                dtype=dtype,
            ),
            atol=0.0,
            rtol=0.0,
        )
        self.assert_close(
            swapped,
            torch.tensor(
                [
                    [
                        [1.0, 0.5, 0.5, 1.0],
                        [-0.0625, 0.5, 0.5, 1.5],
                        [0.015625, -0.125, 1.0, 2.375],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ],
                device=device,
                dtype=dtype,
            ),
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_3d_normalize_and_denormalize_round_trip(self, device, dtype):
        # Convention pin: the 3-D leg of test_convention_normalize_and_denormalize_round_trip, with
        # the same two-leg structure and the same tolerance reasoning -- both compositions, bitwise
        # at dyadic sizes on a literal whose intermediates are exact, and within atol = 32 * eps,
        # rtol = 8 * eps at non-dyadic sizes, where each entry passes through four matrix products
        # and two 4x4 inverses (both through _torch_inverse_cast here). Measured float32 deviations
        # against a bound of 3.8e-06: 4.77e-07 for denormalize(normalize(H)) and 2.38e-07 for the
        # reverse.
        # Snippet used to generate expected (torch only, executed on cpu at every dtype):
        #   H = [[1.25, 0.25, 0.5, 4], [-0.5, 0.75, 0.25, 2], [0.25, -0.125, 1.5, 1],
        #        [0.0625, 0.125, 0.03125, 1]]
        #   denormalize_homography3d(normalize_homography3d(H, s, d), s, d) == H  (bitwise)
        #   normalize_homography3d(denormalize_homography3d(H, s, d), s, d) == H  (bitwise)
        #   with s = (3, 5, 9), d = (5, 9, 17)
        _skip_if_dtype_unavailable(device, dtype)
        normalize_homography3d = kornia.geometry.conversions.normalize_homography3d
        denormalize_homography3d = kornia.geometry.conversions.denormalize_homography3d
        homography = torch.tensor(_ROUND_TRIP_H3D, device=device, dtype=dtype)

        for src, dst, atol, rtol in (
            ((3, 5, 9), (5, 9, 17), 0.0, 0.0),
            ((4, 5, 7), (6, 8, 11), 32.0 * torch.finfo(dtype).eps, 8.0 * torch.finfo(dtype).eps),
        ):
            denorm_of_norm = denormalize_homography3d(normalize_homography3d(homography, src, dst), src, dst)
            norm_of_denorm = normalize_homography3d(denormalize_homography3d(homography, src, dst), src, dst)

            self.assert_close(denorm_of_norm, homography, atol=atol, rtol=rtol)
            self.assert_close(norm_of_denorm, homography, atol=atol, rtol=rtol)

    def test_convention_float64_input_gets_float64_normalization_constants(self, device):
        # A float64 homography is normalized with float64 constants, so the entries carry float64
        # accuracy. For sizes (4, 4) -> (6, 6) the (0, 0) entry is mathematically
        # 2/(6 - 1) * (4 - 1)/2 = 0.6 exactly, and any float64-native evaluation lands within an ulp
        # of it; the tolerance 1e-12 sits four orders above float64 noise and nearly four below the
        # 8.9e-9 deviation that float32-rounded constants gave. Non-dyadic sizes are required here: with 2**k + 1
        # sizes the constants are exact. float64 is hardcoded and the dtype fixture dropped because
        # the claim is a float64 claim.
        _skip_if_dtype_unavailable(device, torch.float64)

        identity = torch.eye(3, device=device, dtype=torch.float64)[None]

        normalized = kornia.geometry.conversions.normalize_homography(identity, (4, 4), (6, 6))

        assert abs(normalized[0, 0, 0].item() - 0.6) < 1e-12, (
            "normalize_homography did not use float64 normalization constants"
        )

    @requires_torchscript
    @pytest.mark.parametrize(
        ("op_name", "src", "dst"),
        [
            ("normalize_homography", (4, 4), (6, 6)),
            ("denormalize_homography", (4, 4), (6, 6)),
            ("normalize_homography3d", (4, 4, 7), (6, 6, 9)),
            ("denormalize_homography3d", (4, 4, 7), (6, 6, 9)),
        ],
    )
    def test_scripted_normalization_constants_match_eager(self, device, dtype, op_name, src, dst):
        # TorchScript builds torch.tensor from a float list in float32 even for dtype=float64, so
        # the scripted path must not use it: under float64 the scripted result drifted from eager
        # by the same ~1e-8 as the old float32 constants. Non-dyadic sizes keep that drift visible.
        _skip_if_dtype_unavailable(device, dtype)
        op = getattr(kornia.geometry.conversions, op_name)
        size = 4 if op_name.endswith("3d") else 3
        homography = torch.eye(size, device=device, dtype=dtype)[None]

        self.assert_close(torch.jit.script(op)(homography, src, dst), op(homography, src, dst), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(("op_name", "ndim"), [("denormalize_homography", 2), ("normalize_homography3d", 3)])
    @pytest.mark.parametrize("matrix_dtype", [torch.int64, torch.bool])
    def test_integer_normalization_inverse_is_rejected(self, device, op_name, ndim, matrix_dtype):
        # For a 2-pixel axis the normalization scale is 2. Casting its inverse 1/2 to int
        # silently changed even the identity with equal source and destination sizes.
        identity = torch.eye(ndim + 1, device=device).to(matrix_dtype)[None]
        size = (2,) * ndim
        with pytest.raises(TypeCheckError, match=str(matrix_dtype)):
            getattr(kornia.geometry.conversions, op_name)(identity, size, size)

    def test_wart_integer_input_raises_or_nans_by_backend_3959(self, device):
        # Wart pin for kornia#3959: an int64 homography is not rejected by a kornia guard. The
        # normalization matrices are cast to int64 with .to(input), truncating their scales to 0,
        # and the call then fails inside torch arithmetic or returns an all-NaN matrix, depending
        # on the backend. Flips when a guard lands (the failure is classified by
        # _raised_by_a_kornia_guard, not by its type or message) or when integers are promoted
        # (the result would be finite).
        identity = torch.eye(3, device=device, dtype=torch.int64)[None]

        # Both a torch error and an all-NaN result are valid backend outcomes. Keep
        # both branches, but check a caught error after the except block for PT017.
        error: Exception | None = None
        try:
            out = kornia.geometry.conversions.normalize_homography(identity, (4, 5), (8, 9))
        except Exception as err:
            error = err
        if error is not None:
            assert not _raised_by_a_kornia_guard(error), (
                "kornia#3959: normalize_homography now rejects integer input itself, update the warning"
            )
        else:
            assert out.isnan().all(), "kornia#3959: normalize_homography now returns a finite result for integer input"

    @pytest.mark.parametrize(("op_name", "wrong_size"), _WRONG_SIZE_CASES, ids=_WRONG_SIZE_IDS)
    def test_convention_the_shape_guard_accepts_rank_2_and_3_only_3960(self, op_name, wrong_size, device):
        # Each of the four functions carries its own copy of the shape guard. It accepts an
        # unbatched (N, N) or a batched (B, N, N) matrix -- both come back as (1, N, N) here -- and
        # rejects a wrong-sized matrix and a rank-4 one itself, with a ValueError naming the
        # argument and the expected BxNxN shape. _raised_by_a_kornia_guard tells that apart from a
        # failure inside the matmul, which is what a wrong-sized matrix reached before #3960.
        op = getattr(kornia.geometry.conversions, op_name)
        size = 4 if op_name.endswith("3d") else 3
        sizes = _homography_sizes(op_name)
        eye = torch.eye(size, device=device, dtype=torch.float32)

        assert op(eye, *sizes).shape == (1, size, size)
        assert op(eye[None], *sizes).shape == (1, size, size)

        wrong_sized = torch.eye(wrong_size, device=device, dtype=torch.float32)[None]
        for rejected in (wrong_sized, eye.expand(2, 1, size, size)):
            with pytest.raises(ValueError) as excinfo:
                op(rejected, *sizes)
            assert _raised_by_a_kornia_guard(excinfo.value), (
                f"kornia#3960: {op_name} did not reject a {tuple(rejected.shape)} matrix in its guard"
            )
            assert f"dst_pix_trans_src_pix must be a Bx{size}x{size} tensor" in str(excinfo.value)

    def test_singleton_dsize_produces_finite_homographies(self, device):
        identity = torch.eye(3, device=device, dtype=torch.float32)[None]
        identity3d = torch.eye(4, device=device, dtype=torch.float32)[None]

        outputs = [
            kornia.geometry.conversions.normalize_homography(identity, (4, 1), (4, 5)),
            kornia.geometry.conversions.normalize_homography(identity, (4, 5), (4, 1)),
            kornia.geometry.conversions.denormalize_homography(identity, (4, 1), (4, 5)),
            kornia.geometry.conversions.denormalize_homography(identity, (4, 5), (4, 1)),
            kornia.geometry.conversions.normalize_homography3d(identity3d, (1, 4, 5), (3, 8, 9)),
            kornia.geometry.conversions.normalize_homography3d(identity3d, (3, 8, 9), (1, 4, 5)),
            kornia.geometry.conversions.denormalize_homography3d(identity3d, (1, 4, 5), (3, 8, 9)),
            kornia.geometry.conversions.denormalize_homography3d(identity3d, (3, 8, 9), (1, 4, 5)),
        ]
        assert all(torch.isfinite(output).all() for output in outputs)

    def test_one_pixel_output_is_finite_3957(self, device):
        image = torch.arange(25.0, device=device, dtype=torch.float32).view(1, 1, 5, 5)
        identity = torch.eye(3, device=device, dtype=torch.float32)[None]

        warped = kornia.geometry.transform.warp_perspective(image, identity, (1, 4), align_corners=True)
        cropped = kornia.geometry.transform.crop_by_transform_mat(image, identity, (1, 4), align_corners=True)
        control = kornia.geometry.transform.warp_perspective(image, identity, (2, 4), align_corners=True)

        assert torch.isfinite(warped).all()
        assert torch.isfinite(cropped).all()
        self.assert_close(warped[0, 0, 0], control[0, 0, 0], atol=0.0, rtol=0.0)
        self.assert_close(cropped[0, 0, 0], control[0, 0, 0], atol=0.0, rtol=0.0)

    @requires_torchscript
    @pytest.mark.parametrize(("trace_height", "runtime_height"), [(5, 1), (1, 5)])
    def test_one_pixel_output_trace_crosses_singleton_source_boundary(self, trace_height, runtime_height, device):
        class WarpPerspective(torch.nn.Module):
            def forward(self, image, transform):
                return kornia.geometry.transform.warp_perspective(image, transform, (1, 4), align_corners=True)

        identity = torch.eye(3, device=device, dtype=torch.float32)[None]
        example = torch.arange(float(trace_height * 5), device=device).view(1, 1, trace_height, 5)
        runtime = torch.arange(float(runtime_height * 5), device=device).view(1, 1, runtime_height, 5)
        traced = torch.jit.trace(WarpPerspective(), (example, identity))
        self.assert_close(traced(runtime, identity), WarpPerspective()(runtime, identity), atol=0.0, rtol=0.0)


class TestDenormalizePointsWithIntrinsics(BaseTester):
    def test_smoke(self, device, dtype):
        points_2d = torch.zeros(1, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(1, -1, -1)
        points_norm = kornia.geometry.conversions.denormalize_points_with_intrinsics(points_2d, camera_matrix)
        assert points_norm.shape == (1, 2)

    def test_smoke_batch(self, device, dtype):
        points_2d = torch.zeros(2, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(2, -1, -1)
        points_norm = kornia.geometry.conversions.denormalize_points_with_intrinsics(points_2d, camera_matrix)
        assert points_norm.shape == (2, 2)

    def test_smoke_batch_n(self, device, dtype):
        points_2d = torch.zeros(2, 9, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(2, -1, -1)
        points_norm = kornia.geometry.conversions.denormalize_points_with_intrinsics(points_2d, camera_matrix)
        assert points_norm.shape == (2, 9, 2)

    def test_toy(self, device, dtype):
        point_2d = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        camera_matrix = torch.tensor(
            [[64.0, 0.0, 128.0], [0.0, 64.0, 128.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype
        )
        op = kornia.geometry.conversions.denormalize_points_with_intrinsics
        expected = torch.tensor([[192.0, 192.0]], device=device, dtype=dtype)
        self.assert_close(op(point_2d, camera_matrix), expected, atol=1e-4, rtol=1e-4)

    def test_gradcheck(self, device):
        points_2d = torch.zeros(1, 2, device=device, dtype=torch.float64)
        camera_matrix = torch.eye(3, device=device, dtype=torch.float64).expand(1, -1, -1)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.denormalize_points_with_intrinsics, (points_2d, camera_matrix))

    def test_dynamo(self, device, dtype, torch_optimizer):
        points_2d = torch.zeros(1, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(1, -1, -1)
        op = kornia.geometry.conversions.denormalize_points_with_intrinsics
        op_optimized = torch_optimizer(op)

        actual = op_optimized(points_2d, camera_matrix)
        expected = op(points_2d, camera_matrix)

        self.assert_close(actual, expected)

    def test_convention_maps_normalized_camera_points_to_pixels(self, device, dtype):
        # Convention pin: the input is in *normalized camera* coordinates and the output is in
        # *pixel* coordinates, using the pinhole layout u = x * fx + cx, v = y * fy + cy.
        # fx != fy and cx != cy so a transposed or swapped read of K is caught.
        # Snippet used to generate expected (stdlib only, fx=100, fy=200, cx=320, cy=240):
        #   1.0 * 100 + 320, 1.0 * 200 + 240 -> (420.0, 440.0)
        points_norm = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        camera_matrix = torch.tensor(
            [[[100.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )

        out = kornia.geometry.conversions.denormalize_points_with_intrinsics(points_norm, camera_matrix)

        expected = torch.tensor([[420.0, 440.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)


class TestNormalizePointsWithIntrinsics(BaseTester):
    def test_smoke(self, device, dtype):
        points_2d = torch.zeros(1, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(1, -1, -1)
        points_norm = kornia.geometry.conversions.normalize_points_with_intrinsics(points_2d, camera_matrix)
        assert points_norm.shape == (1, 2)

    def test_smoke_batch(self, device, dtype):
        points_2d = torch.zeros(2, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(2, -1, -1)
        points_norm = kornia.geometry.conversions.normalize_points_with_intrinsics(points_2d, camera_matrix)
        assert points_norm.shape == (2, 2)

    def test_smoke_batch_n(self, device, dtype):
        points_2d = torch.zeros(2, 10, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(2, -1, -1)
        points_norm = kornia.geometry.conversions.normalize_points_with_intrinsics(points_2d, camera_matrix)
        assert points_norm.shape == (2, 10, 2)

    def test_norm_unnorm(self, device, dtype):
        point_2d = torch.tensor([[128.0, 128.0]], device=device, dtype=dtype)
        camera_matrix = torch.tensor(
            [[64.0, 0.0, 128.0], [0.0, 64.0, 128.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype
        )
        op = kornia.geometry.conversions.normalize_points_with_intrinsics
        back = kornia.geometry.conversions.denormalize_points_with_intrinsics
        point_2d_norm = op(point_2d, camera_matrix)
        point_2d_hat = back(point_2d_norm, camera_matrix)
        self.assert_close(point_2d, point_2d_hat, atol=1e-4, rtol=1e-4)

    def test_toy(self, device, dtype):
        point_2d = torch.tensor([[192.0, 192.0]], device=device, dtype=dtype)
        camera_matrix = torch.tensor(
            [[64.0, 0.0, 128.0], [0.0, 64.0, 128.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype
        )
        op = kornia.geometry.conversions.normalize_points_with_intrinsics
        out = op(point_2d, camera_matrix)
        expected = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    def test_gradcheck(self, device):
        points_2d = torch.zeros(1, 2, device=device, dtype=torch.float64)
        camera_matrix = torch.eye(3, device=device, dtype=torch.float64).expand(1, -1, -1)

        # evaluate function gradient
        self.gradcheck(kornia.geometry.conversions.normalize_points_with_intrinsics, (points_2d, camera_matrix))

    def test_dynamo(self, device, dtype, torch_optimizer):
        points_2d = torch.zeros(1, 2, device=device, dtype=dtype)
        camera_matrix = torch.eye(3, device=device, dtype=dtype).expand(1, -1, -1)
        op = kornia.geometry.conversions.normalize_points_with_intrinsics
        op_optimized = torch_optimizer(op)

        actual = op_optimized(points_2d, camera_matrix)
        expected = op(points_2d, camera_matrix)

        self.assert_close(actual, expected)

    def test_convention_intrinsics_layout_fx_fy_cx_cy(self, device, dtype):
        # Convention pin: K is the standard row-major pinhole matrix, fx = K[..., 0, 0],
        # fy = K[..., 1, 1], cx = K[..., 0, 2], cy = K[..., 1, 2], and the point is (u, v) in
        # pixels, so x = (u - cx)/fx, y = (v - cy)/fy. fx != fy and cx != cy, so swapping the
        # two focal lengths would give [[0.5, 2.0]] and a transposed K would not divide at all.
        # Snippet used to generate expected (stdlib only, fx=100, fy=200, cx=320, cy=240):
        #   (420.0 - 320) / 100, (440.0 - 240) / 200 -> (1.0, 1.0)
        points_2d = torch.tensor([[420.0, 440.0]], device=device, dtype=dtype)
        camera_matrix = torch.tensor(
            [[[100.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )

        out = kornia.geometry.conversions.normalize_points_with_intrinsics(points_2d, camera_matrix)

        expected = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)

    def test_convention_skew_term_is_ignored(self, device, dtype):
        # Convention pin: only the diagonal fx, fy and the [:2, 2] column of K are read -- the
        # skew entry K[..., 0, 1] is silently ignored, so a skewed K gives the same answer as
        # the skew-free one. A skew-aware implementation would return (1.0 - 7/100, 1.0).
        # Snippet used to generate expected (stdlib only): identical to the skew-free result,
        #   (420.0 - 320) / 100, (440.0 - 240) / 200 -> (1.0, 1.0)
        points_2d = torch.tensor([[420.0, 440.0]], device=device, dtype=dtype)
        camera_matrix = torch.tensor(
            [[[100.0, 7.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )

        out = kornia.geometry.conversions.normalize_points_with_intrinsics(points_2d, camera_matrix)

        expected = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        self.assert_close(out, expected)


class TestRt2Extrinsics(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    def test_everything(self, batch_size, device, dtype):
        # generate input data
        R = torch.rand(batch_size, 3, 3, dtype=dtype, device=device)
        t = torch.rand(batch_size, 3, 1, dtype=dtype, device=device)

        Rt = Rt_to_matrix4x4(R, t)
        assert Rt.shape == (batch_size, 4, 4)

        R2, t2 = matrix4x4_to_Rt(Rt)
        assert R2.shape == (batch_size, 3, 3)
        assert t2.shape == (batch_size, 3, 1)

        self.assert_close(R, R2, rtol=1e-4, atol=1e-5)
        self.assert_close(t, t2, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("batch_size", [5])
    def test_gradcheck(self, batch_size, device):
        R = torch.rand(batch_size, 3, 3, dtype=torch.float64, device=device)
        t = torch.rand(batch_size, 3, 1, dtype=torch.float64, device=device)
        self.gradcheck(kornia.geometry.conversions.Rt_to_matrix4x4, (R, t))

    # Every literal in the convention pins below uses the same asymmetric rotation
    # R = [[0, 0, 1], [1, 0, 0], [0, 1, 0]] -- the 120-degree turn about (1, 1, 1), a proper
    # rotation (det = +1) that differs from its own transpose -- with t = (1, 2, 3). Its entries are
    # 0 and 1, so every product below is exact in every dtype and the pins compare at atol=rtol=0;
    # an identity or a symmetric rotation would make the direction and transpose claims unfalsifiable.

    def test_convention_translation_is_the_last_column_under_a_0_0_0_1_row(self, device):
        # Convention pin: Rt_to_matrix4x4 places R in the top-left 3x3 block, t in the LAST COLUMN
        # (not the bottom row, which is the other packing convention in use), and appends
        # [0, 0, 0, 1]. Pinned as one hardcoded 4x4 so that a transposed or bottom-row packing
        # cannot satisfy it. float32 is hardcoded and the dtype fixture dropped for the same reason
        # as the split-back pin below: packing is pure concatenation of exactly representable
        # values -- no arithmetic touches any element -- so no other-dtype leg can fail where
        # float32 passes.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   Rt_to_matrix4x4([[0,0,1],[1,0,0],[0,1,0]], [1,2,3])
        #     -> [[0, 0, 1, 1], [1, 0, 0, 2], [0, 1, 0, 3], [0, 0, 0, 1]]
        rotation, translation = _asymmetric_pose(device, torch.float32)

        extrinsics = Rt_to_matrix4x4(rotation, translation)

        expected = torch.tensor(
            [[[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 3.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=torch.float32,
        )
        self.assert_close(extrinsics, expected, atol=0.0, rtol=0.0)

    def test_convention_matrix_maps_x_to_r_x_plus_t(self, device):
        # Convention pin: the packed matrix computes x_out = R @ x_in + t, established by applying
        # it to points rather than by reading the argument names. The origin maps to t itself, so
        # under the camtoworld reading the rest of this family uses (pinned in
        # TestCamtoworldRtToPoseRt.test_convention_camtoworld_t_is_the_camera_centre) t is the
        # camera centre in world coordinates -- Rt_to_matrix4x4 itself is frame-agnostic and packs
        # whatever (R, t) it is given; what it is NOT is a world-to-camera packing, which would
        # send the origin to -R.T @ t.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   M @ (0, 0, 0, 1) -> [1, 2, 3, 1]           == t
        #   M @ (1, 0, 0, 1) -> [1, 3, 3, 1]           == R[:, 0] + t = (0, 1, 0) + (1, 2, 3)
        # float32 is hardcoded and the dtype fixture dropped: Rt_to_matrix4x4 is pure
        # concatenation, so only the test-side matmul would run per-dtype -- torch's arithmetic,
        # not kornia's.
        rotation, translation = _asymmetric_pose(device, torch.float32)

        extrinsics = Rt_to_matrix4x4(rotation, translation)[0]

        origin = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        unit_x = torch.tensor([1.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float32)

        self.assert_close(
            extrinsics @ origin,
            torch.tensor([1.0, 2.0, 3.0, 1.0], device=device, dtype=torch.float32),
            atol=0.0,
            rtol=0.0,
        )
        self.assert_close(
            extrinsics @ unit_x,
            torch.tensor([1.0, 3.0, 3.0, 1.0], device=device, dtype=torch.float32),
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_matrix4x4_to_Rt_splits_back_and_ignores_the_bottom_row(self, device):
        # Convention pin: matrix4x4_to_Rt returns (R (B, 3, 3), t (B, 3, 1)) sliced out of the same
        # positions Rt_to_matrix4x4 wrote them to. Rt -> 4x4 -> Rt is therefore bitwise for any
        # (R, t); the OTHER direction is bitwise only for a CANONICAL extrinsics matrix, one whose
        # bottom row is already [0, 0, 0, 1]. It reads only the top three rows: a projective
        # (non-affine) bottom row is silently dropped, and packing the pieces back re-imposes the
        # canonical [0, 0, 0, 1], so a matrix carrying [9, 9, 9, 9] does not survive the trip
        # (executed below). That makes the pair lossy for anything but a rigid transform, which is
        # the claim this pin fixes. float32 is hardcoded and the dtype fixture dropped: the round
        # trip is pure slicing and concatenation of exactly representable values -- no arithmetic
        # touches any element -- so no other-dtype leg can fail where float32 passes and the
        # fixture only multiplied cells.
        # Not asserted, per this file's rule that a comparison which could only flip together with
        # one already made is left out: the two recovered shapes (assert_close checks shape itself,
        # and the two calls below run against the (1, 3, 3)/(1, 3, 1) tensors _asymmetric_pose
        # returns) and the canonical re-pack
        # Rt_to_matrix4x4(recovered_R, recovered_t) == extrinsics (pure cat/pad over tensors the
        # two lines above already pin bitwise to what extrinsics was built from). The PROJECTIVE
        # re-pack at the end IS asserted -- the rebuilt [0, 0, 0, 1] bottom row is what nothing
        # else here constrains.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   matrix4x4_to_Rt(M) -> (R, t) equal to the inputs of Rt_to_matrix4x4, bitwise
        #   matrix4x4_to_Rt(M with bottom row [9, 9, 9, 9]) -> the same (R, t)
        #   Rt_to_matrix4x4(that R, t)[0, 3] -> [0, 0, 0, 1]
        rotation, translation = _asymmetric_pose(device, torch.float32)
        extrinsics = Rt_to_matrix4x4(rotation, translation)

        recovered_R, recovered_t = matrix4x4_to_Rt(extrinsics)

        self.assert_close(recovered_R, rotation, atol=0.0, rtol=0.0)
        self.assert_close(recovered_t, translation, atol=0.0, rtol=0.0)

        projective = extrinsics.clone()
        projective[0, 3] = torch.tensor([9.0, 9.0, 9.0, 9.0], device=device, dtype=torch.float32)
        projective_R, projective_t = matrix4x4_to_Rt(projective)

        self.assert_close(projective_R, rotation, atol=0.0, rtol=0.0)
        self.assert_close(projective_t, translation, atol=0.0, rtol=0.0)
        self.assert_close(
            Rt_to_matrix4x4(projective_R, projective_t)[0, 3],
            torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float32),
            atol=0.0,
            rtol=0.0,
        )

    def test_convention_matrix4x4_to_Rt_returns_views_of_its_input(self, device):
        # Convention pin: the two returned tensors are VIEWS of the input extrinsics, not copies --
        # writing into the returned R in place rewrites the caller's matrix. Pinned by observing the
        # mutation rather than by comparing data_ptr(), so the pin stays true to what a caller can
        # actually notice. float32 is hardcoded and the dtype fixture dropped: whether the returned
        # tensors alias the input is a property of the slicing, not of the element type, so no
        # other-dtype leg can fail where float32 passes and the fixture only multiplied cells.
        # What this pin does NOT decide: whether the views are contiguous (they are not, today),
        # whether any particular later kornia version must keep aliasing, or what a copy-returning
        # implementation should do; it records the aliasing so the Convention block that documents
        # it stays honest. The t leg is asserted separately because R and t are two independent
        # slices and a fix could copy one and not the other.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   R, t = matrix4x4_to_Rt(M); R.mul_(0.) -> M[:, :3, :3] becomes all zeros
        #   t.mul_(0.)                            -> M[:, :3, 3] becomes all zeros
        rotation, translation = _asymmetric_pose(device, torch.float32)
        extrinsics = Rt_to_matrix4x4(rotation, translation)

        aliased_R, aliased_t = matrix4x4_to_Rt(extrinsics)
        aliased_R.mul_(0.0)

        self.assert_close(
            extrinsics[0, :3, :3], torch.zeros(3, 3, device=device, dtype=torch.float32), atol=0.0, rtol=0.0
        )
        self.assert_close(
            extrinsics[0, :3, 3], torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float32), atol=0.0, rtol=0.0
        )

        aliased_t.mul_(0.0)

        self.assert_close(extrinsics[0, :3, 3], torch.zeros(3, device=device, dtype=torch.float32), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        "requested_dtype", [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]
    )
    def test_Rt_rejects_nonfloating_dtype_3959(self, device, requested_dtype):
        _skip_if_dtype_unavailable(device, requested_dtype)
        rotation = torch.eye(3, device=device).to(requested_dtype)[None]
        translation = torch.ones(1, 3, 1, device=device, dtype=requested_dtype)
        with pytest.raises(ValueError, match="R and t must promote to a floating point or complex dtype") as excinfo:
            Rt_to_matrix4x4(rotation, translation)
        assert str(excinfo.value).endswith(f"Got {requested_dtype}.")

    def test_Rt_names_the_promoted_dtype_3959(self, device):
        # uint8 and int8 promote to int16, the dtype of neither input, so the message must name the promoted dtype.
        rotation = torch.eye(3, device=device).to(torch.uint8)[None]
        translation = torch.ones(1, 3, 1, device=device, dtype=torch.int8)
        with pytest.raises(ValueError, match=r"Got torch\.int16\.$"):
            Rt_to_matrix4x4(rotation, translation)

    @pytest.mark.parametrize(
        "rotation_dtype,translation_dtype",
        [
            (torch.int64, torch.float32),
            (torch.bool, torch.float32),
            (torch.float32, torch.int64),
            (torch.float32, torch.float64),
            (torch.complex64, torch.float32),
            (torch.float32, torch.complex64),
        ],
    )
    def test_Rt_preserves_promoted_dtype_3959(self, device, rotation_dtype, translation_dtype):
        _skip_if_dtype_unavailable(device, rotation_dtype)
        _skip_if_dtype_unavailable(device, translation_dtype)
        try:  # MPS (torch 2.14, macOS 26.5) has no kernel to cat complex with real tensors
            torch.cat([torch.zeros(1, device=device, dtype=d) for d in (rotation_dtype, translation_dtype)])
        except RuntimeError as err:
            pytest.skip(f"torch.cat cannot mix {rotation_dtype} and {translation_dtype} on {device}: {err}")
        rotation = torch.eye(3, device=device, dtype=rotation_dtype)[None]
        translation = torch.ones(1, 3, 1, device=device, dtype=translation_dtype)
        expected_dtype = torch.promote_types(rotation_dtype, translation_dtype)
        expected = torch.eye(4, device=device, dtype=expected_dtype)[None]
        expected[:, :3, 3:] = translation.to(expected_dtype)
        self.assert_close(Rt_to_matrix4x4(rotation, translation), expected, atol=0.0, rtol=0.0)

    def test_wart_int64_Rt_raises_while_4x4_and_pose_forms_accept_3959(self, device):
        _skip_if_dtype_unavailable(device, torch.int64)
        # Wart pin for kornia#3959: Rt_to_matrix4x4 and the two frame functions built on it reject an int64
        # pose in a kornia guard, while the _4x4 forms of the same map and the pose pair return int64 on every
        # backend, CUDA (no integer matmul kernels) included. The pin flips when the _4x4 side gains a guard
        # (classified by _raised_by_a_kornia_guard), fails inside torch, or promotes integers.
        rotation = torch.eye(3, device=device, dtype=torch.int64)[None]
        translation = torch.ones(1, 3, 1, device=device, dtype=torch.int64)
        extrinsics = torch.eye(4, device=device, dtype=torch.int64)[None]

        for op in (Rt_to_matrix4x4, camtoworld_graphics_to_vision_Rt, camtoworld_vision_to_graphics_Rt):
            with pytest.raises(
                ValueError, match="R and t must promote to a floating point or complex dtype"
            ) as excinfo:
                op(rotation, translation)
            assert _raised_by_a_kornia_guard(excinfo.value)

        accepting = [
            (camtoworld_graphics_to_vision_4x4, (extrinsics,)),
            (camtoworld_vision_to_graphics_4x4, (extrinsics,)),
            (camtoworld_to_worldtocam_Rt, (rotation, translation)),
            (worldtocam_to_camtoworld_Rt, (rotation, translation)),
        ]
        # Any raise fails the pin; a kornia guard fails it with the message naming the warning to update.
        for op, args in accepting:
            error: Exception | None = None
            try:
                out = op(*args)
            except Exception as err:
                error = err
            if error is not None:
                assert not _raised_by_a_kornia_guard(error), (
                    f"kornia#3959: {op.__name__} now rejects int64 input in a guard of its own -- update the warning"
                )
                raise AssertionError(f"{op.__name__} no longer accepts int64 input on {device}") from error
            outputs = out if isinstance(out, tuple) else (out,)
            assert all(o.dtype == torch.int64 for o in outputs), (
                f"kornia#3959: {op.__name__} no longer returns int64 for int64 input"
            )

    @pytest.mark.parametrize(
        ("op_name", "shapes"),
        [
            ("Rt_to_matrix4x4", ((3, 3), (1, 3, 1))),
            ("Rt_to_matrix4x4", ((1, 3, 3), (1, 3))),
            ("Rt_to_matrix4x4", ((1, 3, 3), (1, 1, 3))),
            ("Rt_to_matrix4x4", ((1, 4, 4), (1, 3, 1))),
            ("Rt_to_matrix4x4", ((2, 1, 3, 3), (1, 3, 1))),
            ("matrix4x4_to_Rt", ((4, 4),)),
            ("matrix4x4_to_Rt", ((2, 1, 4, 4),)),
            ("matrix4x4_to_Rt", ((1, 3, 3),)),
        ],
        ids=[
            "pack-unbatched-R",
            "pack-flat-t",
            "pack-transposed-t",
            "pack-4x4-R",
            "pack-extra-batch-dim",
            "split-unbatched",
            "split-extra-batch-dim",
            "split-3x3",
        ],
    )
    def test_convention_shapes_are_strictly_batched(self, op_name, shapes, device):
        # Convention pin: both functions go through KORNIA_CHECK_SHAPE and accept exactly
        # (B, 3, 3) + (B, 3, 1) and (B, 4, 4) -- no unbatched form, no (B, 3) translation, no
        # transposed (B, 1, 3) translation, no extra leading batch dimensions. The same-batch
        # rule for (R, t) pairs is pinned by test_convention_batch_size_mismatch_raises_4774
        # below. Assertion policy and the float32 hardcoding are documented once on the shared
        # _assert_strictly_batched helper.
        _assert_strictly_batched(op_name, shapes, device)

    @pytest.mark.parametrize(
        "op_name",
        [
            "Rt_to_matrix4x4",
            "camtoworld_graphics_to_vision_Rt",
            "camtoworld_vision_to_graphics_Rt",
            "camtoworld_to_worldtocam_Rt",
            "worldtocam_to_camtoworld_Rt",
        ],
    )
    @pytest.mark.parametrize("batch_pair", [(2, 1), (1, 2)], ids=["R2-t1", "R1-t2"])
    def test_convention_batch_size_mismatch_raises_4774(self, op_name, batch_pair, device):
        # Convention pin: every (R, t) function in the family rejects a batch-size mismatch in a
        # guard of its own -- a ShapeError naming the function and both shapes -- before torch.cat
        # can fail or the matmul can broadcast. The graphics/vision pair calls Rt_to_matrix4x4,
        # whose guard would raise too; matching the name pins each function's own guard.
        ops = {
            "Rt_to_matrix4x4": Rt_to_matrix4x4,
            "camtoworld_graphics_to_vision_Rt": camtoworld_graphics_to_vision_Rt,
            "camtoworld_vision_to_graphics_Rt": camtoworld_vision_to_graphics_Rt,
            "camtoworld_to_worldtocam_Rt": camtoworld_to_worldtocam_Rt,
            "worldtocam_to_camtoworld_Rt": worldtocam_to_camtoworld_Rt,
        }
        r_batch, t_batch = batch_pair
        R = torch.eye(3, device=device, dtype=torch.float32).expand(r_batch, 3, 3)
        t = torch.ones(t_batch, 3, 1, device=device, dtype=torch.float32)

        with pytest.raises(ShapeError, match=f"^{op_name}: R and t must have the same batch size") as excinfo:
            ops[op_name](R, t)
        assert excinfo.value.actual_shape == [t_batch, 3, 1]
        assert excinfo.value.expected_shape == [str(r_batch), "3", "1"]

    def test_convention_batch_size_guard_follows_disable_checks_4774(self, device):
        # Convention pin: the same-batch guard is a kornia check, so disable_checks() turns it off
        # together with the KORNIA_CHECK_SHAPE calls before it, and the pair reaches torch.cat.
        R = torch.eye(3, device=device, dtype=torch.float32).expand(2, 3, 3)
        t = torch.ones(1, 3, 1, device=device, dtype=torch.float32)
        checks_were_enabled = are_checks_enabled()
        disable_checks()
        try:
            with pytest.raises(RuntimeError) as excinfo:
                Rt_to_matrix4x4(R, t)
        finally:
            if checks_were_enabled:
                enable_checks()
        assert not _raised_by_a_kornia_guard(excinfo.value)


class TestCamtoworldGraphicsToVision(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    def test_everything(self, batch_size, device, dtype):
        # generate input data
        t_vis = torch.tensor([2, 3, 4], device=device, dtype=dtype).view(1, 3, 1).repeat(batch_size, 1, 1)
        angles = torch.tensor([0, kornia.pi / 2.0, 0.0], device=device, dtype=dtype)[None]
        # pi / 2 rounds to 1.5703125 in float16 and bfloat16, 4.8e-4 short, so the zero entries of R are 4.8e-4: one eps
        # of either dtype holds that and the rounding of the unit entries
        rtol, atol = (torch.finfo(dtype).eps,) * 2 if dtype in (torch.float16, torch.bfloat16) else (1e-4, 1e-5)
        R_vis = kornia.geometry.axis_angle_to_rotation_matrix(angles).repeat(batch_size, 1, 1)
        K_vis = Rt_to_matrix4x4(R_vis, t_vis)
        K_graf = camtoworld_vision_to_graphics_4x4(K_vis)

        expected = torch.tensor(
            [[0, 0, -1, 2], [0, -1, 0, 3], [-1, 0, 0, 4], [0, 0, 0, 1]], device=device, dtype=dtype
        )[None].repeat(batch_size, 1, 1)

        self.assert_close(K_graf, expected, rtol=rtol, atol=atol)
        R_graf, t_graf = camtoworld_vision_to_graphics_Rt(R_vis, t_vis)
        expected_R = torch.tensor([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], device=device, dtype=dtype)[None].repeat(
            batch_size, 1, 1
        )
        expected_t = torch.tensor([2, 3, 4], device=device, dtype=dtype).reshape(1, 3, 1).repeat(batch_size, 1, 1)

        self.assert_close(t_graf, expected_t, rtol=rtol, atol=atol)
        self.assert_close(R_graf, expected_R, rtol=rtol, atol=atol)

        Kvis_back = camtoworld_graphics_to_vision_4x4(K_graf)
        self.assert_close(Kvis_back, K_vis, rtol=rtol, atol=atol)

        R_vis_back, t_vis_back = camtoworld_graphics_to_vision_Rt(R_graf, t_graf)
        self.assert_close(R_vis_back, R_vis, rtol=rtol, atol=atol)
        self.assert_close(t_vis_back, t_vis, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("batch_size", [4])
    def test_gradcheck(self, batch_size, device):
        t_vis = torch.tensor([2, 3, 4], device=device, dtype=torch.float64).view(1, 3, 1).repeat(batch_size, 1, 1)
        angles = torch.tensor([0, kornia.pi / 2.0, 0.0], device=device, dtype=torch.float64)[None]
        R_vis = kornia.geometry.axis_angle_to_rotation_matrix(angles).repeat(batch_size, 1, 1)
        K_vis = Rt_to_matrix4x4(R_vis, t_vis)
        self.gradcheck(camtoworld_graphics_to_vision_4x4, (K_vis,))
        self.gradcheck(camtoworld_vision_to_graphics_4x4, (K_vis,))

    # The convention pins below use the same asymmetric pose as TestRt2Extrinsics --
    # R = [[0, 0, 1], [1, 0, 0], [0, 1, 0]] (a proper rotation that is not its own transpose) with
    # t = (1, 2, 3) -- because an identity or a symmetric pose is invariant under the very flip
    # being pinned. All entries are 0, 1 or small integers, so every literal is exact in every dtype.

    def test_convention_flip_right_multiplies_by_diag_1_minus1_minus1_1(self, device, dtype):
        # Convention pin: the conversion is extrinsics @ diag(1, -1, -1, 1) -- a RIGHT
        # multiplication, i.e. a change of the CAMERA-side basis. Two consequences are pinned
        # because both are what a caller gets wrong: columns 1 and 2 of the rotation flip sign while
        # column 0 is untouched, and the translation column is left ALONE. The left-multiplied
        # alternative, diag(1, -1, -1, 1) @ extrinsics, negates the translation instead -- exactly
        # what happens when a *worldtocam* matrix is passed to these functions, a silent error
        # since the shapes match. That contrast is recorded in the snippet below rather than
        # asserted: it is test-side arithmetic on an already-pinned matrix with no kornia call on
        # its path, so per this file's rule it could only flip on a torch matmul regression.
        # The determinant of the rotation block stays +1: two axes flip, not one, so handedness is
        # preserved and this is a rotation rather than a reflection.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   M = [[0, 0, 1, 1], [1, 0, 0, 2], [0, 1, 0, 3], [0, 0, 0, 1]]
        #   camtoworld_graphics_to_vision_4x4(M)
        #     -> [[0, 0, -1, 1], [1, 0, 0, 2], [0, -1, 0, 3], [0, 0, 0, 1]]
        #   diag(1, -1, -1, 1) @ M
        #     -> [[0, 0, 1, 1], [-1, 0, 0, -2], [0, -1, 0, -3], [0, 0, 0, 1]]
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)
        extrinsics = Rt_to_matrix4x4(rotation, translation)

        flipped = camtoworld_graphics_to_vision_4x4(extrinsics)

        expected = torch.tensor(
            [[[0.0, 0.0, -1.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, -1.0, 0.0, 3.0], [0.0, 0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(flipped, expected, atol=0.0, rtol=0.0)

        flipped_R, flipped_t = camtoworld_graphics_to_vision_Rt(rotation, translation)

        self.assert_close(flipped_t, translation, atol=0.0, rtol=0.0)
        self.assert_close(flipped_R, flipped[:, :3, :3], atol=0.0, rtol=0.0)
        _assert_proper_rotation(flipped_R)

    @pytest.mark.parametrize(
        ("op_name", "shapes"),
        [
            ("camtoworld_graphics_to_vision_4x4", ((4, 4),)),
            ("camtoworld_graphics_to_vision_4x4", ((2, 1, 4, 4),)),
            ("camtoworld_graphics_to_vision_4x4", ((1, 3, 3),)),
            ("camtoworld_vision_to_graphics_4x4", ((4, 4),)),
            ("camtoworld_graphics_to_vision_Rt", ((3, 3), (1, 3, 1))),
            ("camtoworld_graphics_to_vision_Rt", ((1, 3, 3), (1, 3))),
            ("camtoworld_vision_to_graphics_Rt", ((1, 4, 4), (1, 3, 1))),
        ],
        ids=[
            "g2v-4x4-unbatched",
            "g2v-4x4-extra-batch-dim",
            "g2v-4x4-3x3",
            "v2g-4x4-unbatched",
            "g2v-Rt-unbatched-R",
            "g2v-Rt-flat-t",
            "v2g-Rt-4x4-R",
        ],
    )
    def test_convention_shapes_are_strictly_batched(self, op_name, shapes, device):
        # Convention pin: the four conversions accept exactly (B, 4, 4) and (B, 3, 3) + (B, 3, 1) --
        # no unbatched form and no extra leading batch dimensions, the same strictness as
        # Rt_to_matrix4x4, which the Rt variants call. Assertion policy and the float32 hardcoding
        # are documented once on the shared _assert_strictly_batched helper.
        _assert_strictly_batched(op_name, shapes, device)

    def test_convention_graphics_is_y_up_and_vision_is_y_down(self, device, dtype):
        # Convention pin: the two frames the docstrings name, read off the columns of the converted
        # identity pose. For a camtoworld matrix, column i is the world direction of camera axis i,
        # so converting the identity graphics pose gives the vision axes in graphics coordinates:
        # +x is shared, +y is negated (up -> down) and +z is negated (backwards -> forwards).
        # Graphics (OpenGL): [+x, +y, +z] == [right, up, backwards], the camera looks down -z.
        # Vision (OpenCV):   [+x, +y, +z] == [right, down, forwards], the camera looks down +z.
        # Asserted as the full diag(1, -1, -1, 1) matrix rather than per-column reads -- strictly
        # stronger: the translation column and the bottom row are covered too.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   camtoworld_graphics_to_vision_4x4(torch.eye(4)[None]) -> diag(1, -1, -1, 1)
        _skip_if_dtype_unavailable(device, dtype)
        identity = torch.eye(4, device=device, dtype=dtype)[None]

        vision_axes = camtoworld_graphics_to_vision_4x4(identity)[0]

        self.assert_close(
            vision_axes,
            torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], device=device, dtype=dtype)),
            atol=0.0,
            rtol=0.0,
        )

    @pytest.mark.parametrize("op_name", ["camtoworld_graphics_to_vision_4x4", "camtoworld_vision_to_graphics_4x4"])
    @pytest.mark.parametrize("int_dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
    def test_integer_input_keeps_its_dtype(self, op_name, int_dtype, device):
        # An integer matrix is flipped in its own dtype on every device. CUDA has no integer matmul kernels, so
        # extrinsics @ diag(1, -1, -1, 1) used to raise there ("baddbmm_cuda" not implemented for 'Long') while
        # CPU returned this result. uint8 wraps the negated entries (-2 -> 254, -1 -> 255), like the
        # int64 -> uint8 cast of the literal below. No matmul kernel may be dispatched, so CPU, which has
        # integer matmul, fails where CUDA would.
        # Snippet used to generate expected (torch only, executed on cpu, int64 matmul):
        #   M = [[1, 2, 0, 1], [0, 1, 1, 2], [3, 0, 1, 3], [0, 0, 0, 1]]
        #   M @ diag(1, -1, -1, 1) -> [[1, -2, 0, 1], [0, -1, -1, 2], [3, 0, -1, 3], [0, 0, 0, 1]]
        op = getattr(kornia.geometry.conversions, op_name)
        extrinsics = torch.tensor([[[1, 2, 0, 1], [0, 1, 1, 2], [3, 0, 1, 3], [0, 0, 0, 1]]], device=device)

        recorder, float_recorder = _RecordMatmulOps(), _RecordMatmulOps()
        with recorder:
            flipped = op(extrinsics.to(int_dtype))
        with float_recorder:  # the recorder sees the matmul that floating point input keeps
            op(extrinsics.to(torch.float32))

        expected = torch.tensor([[[1, -2, 0, 1], [0, -1, -1, 2], [3, 0, -1, 3], [0, 0, 0, 1]]], device=device)
        assert recorder.matmul_ops == set()
        assert float_recorder.matmul_ops != set()
        assert flipped.dtype == int_dtype
        assert torch.equal(flipped, expected.to(int_dtype))

    @pytest.mark.parametrize(
        ("forward_name", "backward_name"),
        [
            ("camtoworld_graphics_to_vision_4x4", "camtoworld_vision_to_graphics_4x4"),
            ("camtoworld_graphics_to_vision_Rt", "camtoworld_vision_to_graphics_Rt"),
            ("camtoworld_to_worldtocam_Rt", "worldtocam_to_camtoworld_Rt"),
        ],
        ids=["graphics-vision-4x4", "graphics-vision-Rt", "camtoworld-worldtocam"],
    )
    def test_convention_both_directions_are_the_same_involution(self, device, dtype, forward_name, backward_name):
        # Convention pin: each pair is one map under two names -- the direction in the name is
        # documentation -- and applying it twice, or once in each direction, returns the input
        # (value-exactly for this pose, whose entries keep every product exact). So nothing can
        # detect that a pose was already converted. The pose pair holds because R is a rotation;
        # test_convention_unchecked_default_transposes_non_orthogonal_rotation_3961 pins the other case.
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)
        pose = (Rt_to_matrix4x4(rotation, translation),) if forward_name.endswith("4x4") else (rotation, translation)
        forward = getattr(kornia.geometry.conversions, forward_name)
        backward = getattr(kornia.geometry.conversions, backward_name)

        def call(op, args):
            out = op(*args)
            return out if isinstance(out, tuple) else (out,)

        converted = call(forward, pose)
        for actual, expected in zip(call(backward, pose), converted):
            self.assert_close(actual, expected, atol=0.0, rtol=0.0)
        for round_trip in (call(forward, converted), call(backward, converted)):
            for actual, expected in zip(round_trip, pose):
                self.assert_close(actual, expected, atol=0.0, rtol=0.0)


class TestCamtoworldRtToPoseRt(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    def test_everything(self, batch_size, device, dtype):
        # generate input data
        t = torch.tensor([2, 3, 4], device=device, dtype=dtype).view(1, 3, 1).repeat(batch_size, 1, 1)
        angles = torch.tensor([0, kornia.pi / 2.0, 0.0], device=device, dtype=dtype)[None]
        # pi / 2 rounds to 1.5703125 in float16 and bfloat16, 4.8e-4 short, so the zero entries of R are 4.8e-4: one eps
        # of either dtype holds that and the rounding of the unit entries
        rtol, atol = (torch.finfo(dtype).eps,) * 2 if dtype in (torch.float16, torch.bfloat16) else (1e-4, 1e-5)
        R = kornia.geometry.axis_angle_to_rotation_matrix(angles).repeat(batch_size, 1, 1)

        Rp, tp = camtoworld_to_worldtocam_Rt(R, t)

        expected_Rp = torch.tensor([[0, 0, -1], [0, 1, 0], [1, 0, 0]], device=device, dtype=dtype)[None].repeat(
            batch_size, 1, 1
        )
        expected_tp = torch.tensor([4, -3, -2], device=device, dtype=dtype).view(1, 3, 1).repeat(batch_size, 1, 1)
        self.assert_close(Rp, expected_Rp, rtol=rtol, atol=atol)
        self.assert_close(tp, expected_tp, rtol=rtol, atol=atol)

        Rback, tback = worldtocam_to_camtoworld_Rt(Rp, tp)
        self.assert_close(Rback, R, rtol=rtol, atol=atol)
        self.assert_close(tback, t, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("batch_size", [4])
    def test_gradcheck(self, batch_size, device):
        t = torch.tensor([2, 3, 4], device=device, dtype=torch.float64).view(1, 3, 1).repeat(batch_size, 1, 1)
        angles = torch.tensor([0, kornia.pi / 2.0, 0.0], device=device, dtype=torch.float64)[None]
        R = kornia.geometry.axis_angle_to_rotation_matrix(angles).repeat(batch_size, 1, 1)
        self.gradcheck(camtoworld_to_worldtocam_Rt, (R, t))
        self.gradcheck(worldtocam_to_camtoworld_Rt, (R, t))

    # The convention pins below reuse the asymmetric pose of TestRt2Extrinsics --
    # R = [[0, 0, 1], [1, 0, 0], [0, 1, 0]], t = (1, 2, 3) -- so that R.T differs from R and the
    # transpose claim is falsifiable; every literal is exact in every dtype.

    def test_convention_is_the_rigid_inverse_r_transposed_and_minus_r_transposed_t(self, device, dtype):
        # Convention pin: both functions compute exactly (R.T, -R.T @ t) -- the RIGID inverse, built
        # from a transpose, with no matrix inverse anywhere. Checked against a literal computed by
        # hand rather than against torch.inverse, so the pin does not assume the very property it
        # is asserting: for this R, R.T @ t permutes (1, 2, 3) to (2, 3, 1) and the result is its
        # negation. One assert per output: the hand literal IS R.T of _ASYMMETRIC_R, so a second
        # comparison against rotation.transpose(1, 2) could only ever flip together with it and is
        # not made. Same for t's shape -- the assert_close against a (1, 3, 1) literal checks it.
        # Snippet used to generate expected (stdlib only):
        #   R.T          = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        #   R.T @ t      = (2, 3, 1)
        #   -R.T @ t     = (-2, -3, -1)
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)

        inverted_R, inverted_t = camtoworld_to_worldtocam_Rt(rotation, translation)

        self.assert_close(
            inverted_R,
            torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
        )
        self.assert_close(
            inverted_t, torch.tensor([[[-2.0], [-3.0], [-1.0]]], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )

    def test_convention_camtoworld_t_is_the_camera_centre(self, device, dtype):
        # Convention pin: what t MEANS on each side, established by applying the packed 4x4 matrices
        # to points. On the camtoworld side the camera origin maps to t, so t is the camera centre
        # in world coordinates; on the worldtocam (Colmap) side the same centre maps to the origin,
        # so the returned t' = -R.T @ t is the world-to-camera translation and not a second camera
        # centre. The composition of the two matrices is the identity.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   M  @ (0, 0, 0, 1) -> [1, 2, 3, 1]      (the camera centre)
        #   Mi @ (1, 2, 3, 1) -> [0, 0, 0, 1]
        #   Mi @ M            -> the identity
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)

        camtoworld = Rt_to_matrix4x4(rotation, translation)[0]
        worldtocam = Rt_to_matrix4x4(*camtoworld_to_worldtocam_Rt(rotation, translation))[0]

        origin = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtype)
        centre = torch.tensor([1.0, 2.0, 3.0, 1.0], device=device, dtype=dtype)

        self.assert_close(camtoworld @ origin, centre, atol=0.0, rtol=0.0)
        self.assert_close(worldtocam @ centre, origin, atol=0.0, rtol=0.0)
        self.assert_close(worldtocam @ camtoworld, torch.eye(4, device=device, dtype=dtype), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        ("op_name", "shapes"),
        [
            ("camtoworld_to_worldtocam_Rt", ((3, 3), (1, 3, 1))),
            ("camtoworld_to_worldtocam_Rt", ((1, 3, 3), (1, 3))),
            ("camtoworld_to_worldtocam_Rt", ((2, 1, 3, 3), (1, 3, 1))),
            ("worldtocam_to_camtoworld_Rt", ((3, 3), (1, 3, 1))),
            ("worldtocam_to_camtoworld_Rt", ((1, 3, 3), (1, 3))),
        ],
        ids=["c2w-unbatched-R", "c2w-flat-t", "c2w-extra-batch-dim", "w2c-unbatched-R", "w2c-flat-t"],
    )
    def test_convention_shapes_are_strictly_batched(self, op_name, shapes, device):
        # Convention pin: both functions accept exactly (B, 3, 3) + (B, 3, 1) -- no unbatched form,
        # no (B, 3) translation, no extra leading batch dimensions. A mismatched batch size between
        # R and t raises ShapeError (kornia#4774, pinned in TestRt2Extrinsics).
        # Assertion policy and the float32 hardcoding are documented once on the shared
        # _assert_strictly_batched helper.
        _assert_strictly_batched(op_name, shapes, device)

    def test_convention_unchecked_default_transposes_non_orthogonal_rotation_3961(self, device, dtype):
        # Convention pin (kornia#3961): R is ASSUMED to be a rotation and, with the default
        # check_rotation=False, this is not checked, so for any other matrix the result is a transpose
        # that is not an inverse -- silently. The call below deliberately omits the argument; the
        # opt-in validation is covered by the test_check_rotation_* tests. Three observables:
        #   (1) the returned rotation is exactly R.T even though R.T is not R^-1 here;
        #   (2) composing the two 4x4 matrices misses the identity by 3.0, not by a rounding amount;
        #   (3) the round trip returns the translation 9.0 away from the input.
        # R = [[1, 0.5, 0], [0, 1, 0], [0, 0, 2]] has det = 2 and dyadic entries, so every literal
        # below is exact in every dtype.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   camtoworld_to_worldtocam_Rt(R, (1, 2, 3))
        #     -> R' = [[1, 0, 0], [0.5, 1, 0], [0, 0, 2]] (= R.T), t' = (-1, -2.5, -6)
        #   max|Rt_to_matrix4x4(R', t') @ Rt_to_matrix4x4(R, t) - I| -> 3.0
        #   worldtocam_to_camtoworld_Rt(R', t')[1] -> (2.25, 2.5, 12.0), i.e. 9.0 from (1, 2, 3)
        _skip_if_dtype_unavailable(device, dtype)
        rotation = torch.tensor([[[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]], device=device, dtype=dtype)
        translation = torch.tensor([[[1.0], [2.0], [3.0]]], device=device, dtype=dtype)

        inverted_R, inverted_t = camtoworld_to_worldtocam_Rt(rotation, translation)
        composed = Rt_to_matrix4x4(inverted_R, inverted_t)[0] @ Rt_to_matrix4x4(rotation, translation)[0]
        _, round_trip_t = worldtocam_to_camtoworld_Rt(inverted_R, inverted_t)

        self.assert_close(inverted_R, rotation.transpose(1, 2), atol=0.0, rtol=0.0)
        self.assert_close(
            inverted_t, torch.tensor([[[-1.0], [-2.5], [-6.0]]], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )
        assert (composed - torch.eye(4, device=device, dtype=dtype)).abs().max().item() == 3.0, (
            "kornia#3961: the unchecked default no longer misses the identity by 3.0"
        )
        self.assert_close(
            round_trip_t, torch.tensor([[[2.25], [2.5], [12.0]]], device=device, dtype=dtype), atol=0.0, rtol=0.0
        )

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_accepts_rotation_unchanged(self, fn, device, dtype):
        # kornia#3961: with check_rotation=True a genuine rotation passes, and the result is
        # bitwise the unchecked one -- the flag only validates, it never changes the output.
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)
        expected_R, expected_t = fn(rotation, translation)
        out_R, out_t = fn(rotation, translation, check_rotation=True)
        self.assert_close(out_R, expected_R, atol=0.0, rtol=0.0)
        self.assert_close(out_t, expected_t, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_accepts_rounding_error(self, fn, device, dtype):
        # Rotations carrying only their dtype's rounding must pass. Over 10,000 random rotations the
        # worst max|R @ R^T - I| measured 8 eps (float32), 9 eps (float64) and 0.8 eps
        # (float16/bfloat16, built in float32 and cast), against a tolerance of 100 eps (16 eps for
        # float16/bfloat16).
        _skip_if_dtype_unavailable(device, dtype)
        build_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32
        generator = torch.Generator().manual_seed(0)
        axis_angle = torch.randn(64, 3, generator=generator, dtype=build_dtype) * 3
        rotation = axis_angle_to_rotation_matrix(axis_angle.to(device)).to(dtype)
        translation = torch.zeros(64, 3, 1, device=device, dtype=dtype)
        fn(rotation, translation, check_rotation=True)  # must not raise

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_rejects_non_orthogonal(self, fn, device, dtype):
        # The issue's matrix (det = 2), exact in every dtype.
        _skip_if_dtype_unavailable(device, dtype)
        rotation = torch.tensor([[[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]], device=device, dtype=dtype)
        translation = torch.tensor([[[1.0], [2.0], [3.0]]], device=device, dtype=dtype)
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(rotation, translation, check_rotation=True)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_rejects_reflection(self, fn, device, dtype):
        # A mirror is orthogonal (R @ R^T = I) but det = -1, so only the determinant test catches it.
        _skip_if_dtype_unavailable(device, dtype)
        rotation = torch.tensor([[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        translation = torch.zeros(1, 3, 1, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="reflection"):
            fn(rotation, translation, check_rotation=True)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_rejects_one_bad_matrix_in_batch(self, fn, device, dtype):
        # One bad matrix among good ones is enough to raise.
        _skip_if_dtype_unavailable(device, dtype)
        good, _ = _asymmetric_pose(device, dtype)
        bad = torch.tensor([[[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]], device=device, dtype=dtype)
        rotation = torch.cat([good, bad, good])
        translation = torch.zeros(3, 3, 1, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(rotation, translation, check_rotation=True)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_integer_input(self, fn, device):
        # Integer R is accepted by these functions; the check converts it to float32 instead of crashing
        # (torch.finfo and det have no integer support). A permutation is an exact integer rotation
        # and passes unchanged; 2 * I is exact there and is not a rotation.
        permutation = torch.tensor(_ASYMMETRIC_R, device=device).to(torch.int64)
        translation = torch.tensor(_ASYMMETRIC_T, device=device).to(torch.int64)
        out_R, out_t = fn(permutation, translation, check_rotation=True)
        expected_R, expected_t = fn(permutation, translation)
        assert out_R.dtype == torch.int64
        assert torch.equal(out_R, expected_R)
        assert torch.equal(out_t, expected_t)
        rotation = 2 * torch.eye(3, device=device, dtype=torch.int64)[None]
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(rotation, translation, check_rotation=True)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    @pytest.mark.parametrize("int_dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
    def test_integer_input_keeps_its_dtype(self, fn, int_dtype, device):
        # An integer pose is computed in its own dtype on every device. CUDA has no integer matmul kernels, so
        # -R^T @ t used to raise there ("baddbmm_cuda" not implemented for 'Long') while CPU returned this
        # result. R is not a permutation, so every row of -R^T @ t sums several products; all values fit int8,
        # and uint8 wraps -(10, 4, 5) to (246, 252, 251), like the int64 -> uint8 cast of the literal below.
        # No matmul kernel may be dispatched, so CPU, which has integer matmul, fails where CUDA would.
        # Snippet used to generate expected (torch only, executed on cpu, int64 matmul):
        #   R = [[1, 2, 0], [0, 1, 1], [3, 0, 1]], t = (1, 2, 3)
        #   -R.transpose(1, 2) @ t -> (-10, -4, -5)
        rotation = torch.tensor([[[1, 2, 0], [0, 1, 1], [3, 0, 1]]], device=device).to(int_dtype)
        translation = torch.tensor([[[1], [2], [3]]], device=device).to(int_dtype)
        recorder, float_recorder = _RecordMatmulOps(), _RecordMatmulOps()
        with recorder:
            out_R, out_t = fn(rotation, translation)
        with float_recorder:  # the recorder sees the matmul that floating point input keeps
            fn(rotation.to(torch.float32), translation.to(torch.float32))
        assert recorder.matmul_ops == set()
        assert float_recorder.matmul_ops != set()
        assert out_R.dtype == int_dtype
        assert out_t.dtype == int_dtype
        assert torch.equal(out_R, rotation.transpose(1, 2))
        assert torch.equal(out_t, torch.tensor([[[-10], [-4], [-5]]], device=device).to(int_dtype))

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    @pytest.mark.parametrize(("r_dtype", "t_dtype"), [(torch.int64, torch.float32), (torch.int32, torch.int64)])
    def test_mixed_dtype_pair_keeps_the_matmul_error(self, fn, r_dtype, t_dtype, device):
        # Only a pair of one integer dtype is summed in that dtype. A mixed pair keeps -R^T @ t and the error torch
        # raises for it, rather than an int64 R truncating a float32 t.
        rotation = torch.tensor(_ASYMMETRIC_R, device=device).to(r_dtype)
        translation = torch.tensor(_ASYMMETRIC_T, device=device).to(t_dtype)
        with pytest.raises(RuntimeError) as excinfo:
            fn(rotation, translation)
        assert not _raised_by_a_kornia_guard(excinfo.value)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    @pytest.mark.parametrize("pair_dtype", [torch.int64, torch.float32])
    def test_row_translation_raises_with_checks_disabled(self, fn, pair_dtype, device):
        # disable_checks() turns the shape guards off, so a (1, 1, 3) row translation reaches -R^T @ t, whose inner
        # sizes (3 and 1) do not match. Integer input must raise there like float input does, instead of
        # broadcasting the size-1 dimension into a (1, 3, 3) "translation".
        rotation = torch.tensor(_ASYMMETRIC_R, device=device).to(pair_dtype)
        translation = torch.tensor(_ASYMMETRIC_T, device=device).to(pair_dtype).transpose(1, 2)
        checks_were_enabled = are_checks_enabled()
        disable_checks()
        try:
            with pytest.raises(RuntimeError) as excinfo:
                fn(rotation, translation)
        finally:
            if checks_were_enabled:
                enable_checks()
        assert not _raised_by_a_kornia_guard(excinfo.value)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    @pytest.mark.parametrize(
        "matrix",
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],  # scale: R @ R^T - I is NEGATIVE (-0.75)
            [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # shear with det = 1
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.125]],  # det = 0.125 > 0
        ],
        ids=["scale", "shear", "near-singular"],
    )
    def test_check_rotation_rejects_non_rotation_with_positive_det(self, fn, matrix, device, dtype):
        # Non-rotations whose determinant is positive, so only the orthogonality test can reject them.
        # Every entry is dyadic, so the matrices are exact in every dtype.
        _skip_if_dtype_unavailable(device, dtype)
        rotation = torch.tensor([matrix], device=device, dtype=dtype)
        translation = torch.zeros(1, 3, 1, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(rotation, translation, check_rotation=True)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_tolerance_bracket(self, fn, device, dtype):
        # diag(1, 1, 1 + k * eps) deviates from a rotation by max|R @ R^T - I| = 2k eps + (k eps)^2, exact
        # in every dtype. The tolerance is 100 eps (16 eps for float16/bfloat16): a deviation of about
        # half of it passes, one of about 1.5 times it raises.
        _skip_if_dtype_unavailable(device, dtype)
        eps = torch.finfo(dtype).eps
        k_pass, k_fail = (4, 12) if dtype in (torch.float16, torch.bfloat16) else (25, 80)
        translation = torch.zeros(1, 3, 1, device=device, dtype=dtype)
        passing = torch.diag(torch.tensor([1.0, 1.0, 1.0 + k_pass * eps], device=device, dtype=dtype))[None]
        failing = torch.diag(torch.tensor([1.0, 1.0, 1.0 + k_fail * eps], device=device, dtype=dtype))[None]
        fn(passing, translation, check_rotation=True)  # must not raise
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(failing, translation, check_rotation=True)

    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_rejects_nan(self, fn, device, dtype):
        # A NaN entry is not a rotation: the check must raise rather than let it through.
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)
        rotation[0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(rotation, translation, check_rotation=True)

    @requires_torchscript
    @pytest.mark.parametrize("fn", [camtoworld_to_worldtocam_Rt, worldtocam_to_camtoworld_Rt])
    def test_check_rotation_scripts(self, fn, device, dtype):
        # Both functions stay scriptable with the new argument, checked path included.
        _skip_if_dtype_unavailable(device, dtype)
        rotation, translation = _asymmetric_pose(device, dtype)
        scripted = torch.jit.script(fn)
        for actual, expected in zip(scripted(rotation, translation, True), fn(rotation, translation)):
            self.assert_close(actual, expected, atol=0.0, rtol=0.0)


class TestCARKitToColmap(BaseTester):
    def test_everything(self, device, dtype):
        # generate input data
        t = torch.tensor([1, 0, 0], device=device, dtype=dtype).view(1, 3, 1)
        ang_deg = torch.tensor([45, 60.0, 0.0], device=device, dtype=dtype)[None]
        ang_rad = kornia.geometry.conversions.deg2rad(ang_deg)
        qvec = kornia.geometry.axis_angle_to_quaternion(ang_rad)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(qvec, t)

        angles_colmap = kornia.geometry.conversions.quaternion_to_axis_angle(q_colmap)
        angles_colmap = kornia.geometry.conversions.rad2deg(angles_colmap)
        expected_angles = torch.tensor([[116.8870620728, 0.0, -71.7524719238]], device=device, dtype=dtype)
        expected_t = torch.tensor([[[-0.5256], [0.3558], [0.7727]]], device=device, dtype=dtype)

        if dtype in (torch.float16, torch.bfloat16):
            # Four conversions each round once: the quaternions carry eps / 2 into the angles, and the 117 degree angle
            # rounds by up to half an ULP of 64-128 on top, 0.03 in float16 and 0.25 in bfloat16: 2 eps relative.
            eps = torch.finfo(dtype).eps
            self.assert_close(angles_colmap, expected_angles, rtol=2 * eps, atol=eps)
            self.assert_close(t_colmap, expected_t, rtol=eps, atol=eps)
        else:
            self.assert_close(angles_colmap, expected_angles, rtol=1e-4, atol=1e-5)
            self.assert_close(t_colmap, expected_t, rtol=1e-4, atol=1e-5)

    def test_convention_quaternion_order_is_w_x_y_z_on_both_sides(self, device, dtype):
        # Convention pin: the real part comes FIRST on both sides of this function -- the input
        # qvec is read as (w, x, y, z), and the returned q_colmap is (w, x, y, z) too, which is
        # Colmap's images.txt order (QW QX QY QZ).
        # Two legs, one per side, because the two are independent claims:
        #   (in)  [1, 0, 0, 0] is the identity rotation, so the result is the pure frame flip. The
        #         (x, y, z, w) impostor of the same rotation, [0, 0, 0, 1], is passed as the
        #         contrast: kornia reads it as a 180-degree turn about z and returns a different
        #         quaternion AND a different translation, so a caller who forgets to reorder is not
        #         merely off by a sign.
        #   (out) the returned quaternion is fed back through quaternion_to_rotation_matrix and
        #         compared against the hand-computed R_colmap = (I @ diag(1, -1, -1)).T =
        #         diag(1, -1, -1); reading the output as (x, y, z, w) would make it the identity
        #         instead.
        # Caller obligation this pin CANNOT check, because Apple's types are not importable here:
        # ARKit's simd_quatf.vector is (ix, iy, iz, r) = xyzw, so a pose read straight from ARKit
        # must be reordered to wxyz before it is passed in.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   ARKitQTVecs_to_ColmapQTVecs([1, 0, 0, 0], [1, 2, 3]) -> [0, 1, 0, 0], [-1, 2, 3]
        #   ARKitQTVecs_to_ColmapQTVecs([0, 0, 0, 1], [1, 2, 3]) -> [0, 0, 1, 0], [1, -2, 3]
        #   quaternion_to_rotation_matrix([0, 1, 0, 0])          -> diag(1, -1, -1)
        _skip_if_dtype_unavailable(device, dtype)
        identity_wxyz = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype)
        identity_xyzw_impostor = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device, dtype=dtype)
        translation = torch.tensor([[[1.0], [2.0], [3.0]]], device=device, dtype=dtype)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(identity_wxyz, translation)
        q_impostor, t_impostor = ARKitQTVecs_to_ColmapQTVecs(identity_xyzw_impostor, translation)

        self.assert_close(q_colmap, torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device, dtype=dtype))
        self.assert_close(t_colmap, torch.tensor([[[-1.0], [2.0], [3.0]]], device=device, dtype=dtype))
        self.assert_close(q_impostor, torch.tensor([[0.0, 0.0, 1.0, 0.0]], device=device, dtype=dtype))
        self.assert_close(t_impostor, torch.tensor([[[1.0], [-2.0], [3.0]]], device=device, dtype=dtype))

        rotation_from_output = kornia.geometry.conversions.quaternion_to_rotation_matrix(q_colmap)

        self.assert_close(
            rotation_from_output,
            torch.tensor([[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]], device=device, dtype=dtype),
        )

    def test_convention_worked_literal_matches_the_hand_computation(self, device, dtype):
        # Convention pin: the docstring's own example, reproduced against a hand computation done
        # outside kornia (wxyz -> R by the standard formula, right-multiply by diag(1, -1, -1),
        # transpose, then negate-and-rotate the translation). The rotation is pinned as a matrix
        # rather than only as a quaternion because the quaternion sign is not part of the contract
        # (see the trace-zero pin below), and det(R_colmap) = +1 is asserted: the flip negates two
        # axes, not one, so handedness is PRESERVED despite the graphics/vision framing.
        # Snippet used to generate expected (stdlib only, q = [0, 1, 0, 1] wxyz, t = (1, 1, 1)):
        #   R_cg      = [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
        #   R_colmap  = (R_cg @ diag(1, -1, -1)).T = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        #   t_colmap  = -R_colmap @ (1, 1, 1) = (-1, -1, 1)
        #   q_colmap  = [0.7071067811865476, 0.0, 0.7071067811865475, 0.0]
        #   det(R_colmap) = 1.0
        _skip_if_dtype_unavailable(device, dtype)
        qvec = torch.tensor(_ARKIT_WORKED_QVEC, device=device, dtype=dtype)
        tvec = torch.tensor(_ARKIT_WORKED_TVEC, device=device, dtype=dtype)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)
        rotation = kornia.geometry.conversions.quaternion_to_rotation_matrix(q_colmap)

        self.assert_close(q_colmap, torch.tensor([[0.70710678, 0.0, 0.70710678, 0.0]], device=device, dtype=dtype))
        self.assert_close(t_colmap, torch.tensor([[[-1.0], [-1.0], [1.0]]], device=device, dtype=dtype))
        self.assert_close(
            rotation,
            torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]], device=device, dtype=dtype),
        )
        _assert_proper_rotation(rotation)

    def test_convention_output_quaternion_sign_is_not_canonical(self, device, dtype):
        # Convention pin: compare ROTATIONS, never raw quaternion components. At trace = 0 the
        # final rotation_matrix_to_quaternion step takes a branch that returns the negative-w half
        # of the double cover, so a perfectly ordinary input comes back with w < 0. Both halves
        # encode the same rotation; the sign is an implementation artefact, not information.
        # Same claim, one function further down the pipeline, as
        # TestRotationMatrixToQuaternion.test_convention_w_is_not_canonicalised_to_non_negative.
        # The second, fully asymmetric hand-computed literal of this function lives here: the input
        # q = [0.5, 0.5, 0.5, 0.5] with t = (1, 2, 3) is exact in every dtype and its R_colmap has
        # trace 0, so it exercises the branch the docstring example does not.
        # Snippet used to generate expected (stdlib only, q = [0.5]*4 wxyz, t = (1, 2, 3)):
        #   R_colmap = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]   (trace 0)
        #   t_colmap = -R_colmap @ (1, 2, 3) = (-2, 3, 1)
        #   kornia returns q = [-0.5, -0.5, -0.5, 0.5], i.e. the negative-w representative
        _skip_if_dtype_unavailable(device, dtype)
        qvec = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype)
        tvec = torch.tensor([[[1.0], [2.0], [3.0]]], device=device, dtype=dtype)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)
        rotation = kornia.geometry.conversions.quaternion_to_rotation_matrix(q_colmap)

        self.assert_close(
            rotation,
            torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]], device=device, dtype=dtype),
        )
        self.assert_close(t_colmap, torch.tensor([[[-2.0], [3.0], [1.0]]], device=device, dtype=dtype))
        # The [-0.5, ...] literal itself carries the sign claim -- w within tolerance of -0.5 is
        # necessarily negative, so a separate sign assert could never fail on its own. The point
        # stands: the sign is an artefact either way; compare rotations, never raw components.
        self.assert_close(q_colmap, torch.tensor([[-0.5, -0.5, -0.5, 0.5]], device=device, dtype=dtype))

    def test_convention_input_quaternion_is_normalized_and_double_covered(self, device, dtype):
        # Convention pin: the input quaternion does not have to be unit -- the pipeline normalizes
        # it -- and q and -q describe the same rotation, so both give the same pose. Two legs
        # because they are independent: scaling exercises the normalizer, negating exercises the
        # double cover. The zero quaternion, which the normalizer's eps floor absorbs into the
        # identity's pose, has its own convention pin below (kornia#3952).
        # Snippet used to generate expected (torch only, executed on cpu float32):
        #   ARKitQTVecs_to_ColmapQTVecs(q * 1000, t) == ARKitQTVecs_to_ColmapQTVecs(q, t)  (0.0 diff)
        #   ARKitQTVecs_to_ColmapQTVecs(-q, t)       == ARKitQTVecs_to_ColmapQTVecs(q, t)  (0.0 diff)
        _skip_if_dtype_unavailable(device, dtype)
        qvec = torch.tensor(_ARKIT_WORKED_QVEC, device=device, dtype=dtype)
        tvec = torch.tensor(_ARKIT_WORKED_TVEC, device=device, dtype=dtype)

        q_reference, t_reference = ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)
        q_scaled, t_scaled = ARKitQTVecs_to_ColmapQTVecs(qvec * 1000.0, tvec)
        q_negated, t_negated = ARKitQTVecs_to_ColmapQTVecs(-qvec, tvec)

        self.assert_close(q_scaled, q_reference)
        self.assert_close(t_scaled, t_reference)
        self.assert_close(q_negated, q_reference)
        self.assert_close(t_negated, t_reference)

    def test_convention_zero_quaternion_is_absorbed_3952(self, device, dtype):
        # Convention pin (kornia#3952, kept by maintainer decision), companion to the docstring's
        # zero-quaternion bullet: the all-zero input is not rejected. normalize_quaternion's eps
        # floor keeps the zero at every dtype, the internal rotation comes back as the identity,
        # and the call returns exactly what the IDENTITY quaternion returns.
        # The first two legs assert against the IDENTITY input's own output rather than against a
        # literal, so the claim the docstring makes -- "the same answer as the identity input" --
        # is what runs, at every dtype and on every backend, with no constant to re-measure per
        # build. The third leg pins the one value the docstring quotes outright, t = (-1, 1, 1),
        # which is exact in every dtype here; without it the first two would still pass if BOTH
        # routes moved together.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   ARKitQTVecs_to_ColmapQTVecs(torch.zeros(1, 4), torch.ones(1, 3, 1))
        #     -> q [0., 1., 0., 0.], t [-1., 1., 1.]         (float64 q_x: 1.0000000012499999)
        _skip_if_dtype_unavailable(device, dtype)
        zeros = torch.zeros(1, 4, device=device, dtype=dtype)
        identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype)
        tvec = torch.tensor(_ARKIT_WORKED_TVEC, device=device, dtype=dtype)

        q_zero, t_zero = ARKitQTVecs_to_ColmapQTVecs(zeros, tvec)

        q_identity, t_identity = ARKitQTVecs_to_ColmapQTVecs(identity, tvec)

        assert_close(
            q_zero,
            q_identity,
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the zero quaternion must give the identity input's rotation"),
        )
        assert_close(
            t_zero,
            t_identity,
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the zero quaternion must give the identity input's translation"),
        )
        assert_close(
            t_zero,
            torch.tensor([[[-1.0], [1.0], [1.0]]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the absorbed zero quaternion must produce the documented pose"),
        )

    def test_convention_input_is_camtoworld_graphics_and_output_is_worldtocam_vision(self, device, dtype):
        # Convention pin: the frames, which the docstring never states -- it calls the output "the
        # camera-to-world transformation, expected by Colmap", and the output is world-to-camera.
        # Executed as an equality against the composition of the two conversions this function is
        # built from, each of them pinned separately in this file: the input is a CAMTOWORLD pose in
        # the GRAPHICS frame (y up, -z forward), and the output is a WORLDTOCAM pose in the VISION
        # frame (y down, +z forward), i.e. Colmap's images.txt convention.
        # The two-step reference is written out here rather than compared against a single literal
        # so that the pin names the frames it is asserting; the literals themselves are pinned by
        # test_convention_worked_literal_matches_the_hand_computation.
        _skip_if_dtype_unavailable(device, dtype)
        qvec = torch.tensor(_ARKIT_WORKED_QVEC, device=device, dtype=dtype)
        tvec = torch.tensor(_ARKIT_WORKED_TVEC, device=device, dtype=dtype)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)

        camtoworld_graphics_R = kornia.geometry.conversions.quaternion_to_rotation_matrix(qvec)
        camtoworld_vision_R, camtoworld_vision_t = camtoworld_graphics_to_vision_Rt(camtoworld_graphics_R, tvec)
        worldtocam_vision_R, worldtocam_vision_t = camtoworld_to_worldtocam_Rt(camtoworld_vision_R, camtoworld_vision_t)

        self.assert_close(
            kornia.geometry.conversions.quaternion_to_rotation_matrix(q_colmap),
            worldtocam_vision_R,
            atol=1e-5,
            rtol=0.0,
        )
        self.assert_close(t_colmap, worldtocam_vision_t, atol=0.0, rtol=0.0)

    def test_convention_output_shapes_and_per_sample_batching(self, device, dtype):
        # Convention pin: the outputs are q (B, 4) and t (B, 3, 1) -- the translation keeps its
        # trailing singleton axis, guaranteed by an explicit reshape -- and the conversion is
        # per-sample: element 1 of a batched call equals the single-element call, bitwise. The
        # two shape asserts are dtype-invariant, but the bitwise per-sample comparison runs the
        # whole quaternion pipeline on a batched and an unbatched path, so the dtype fixture
        # stays: each dtype's arithmetic could break the equality on its own.
        _skip_if_dtype_unavailable(device, dtype)
        batch_q = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype)
        batch_t = torch.tensor([[[1.0], [1.0], [1.0]], [[1.0], [2.0], [3.0]]], device=device, dtype=dtype)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(batch_q, batch_t)
        single_q, single_t = ARKitQTVecs_to_ColmapQTVecs(batch_q[1:], batch_t[1:])

        assert q_colmap.shape == (2, 4)
        assert t_colmap.shape == (2, 3, 1)
        self.assert_close(q_colmap[1:], single_q, atol=0.0, rtol=0.0)
        self.assert_close(t_colmap[1:], single_t, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("op", [ARKitQTVecs_to_ColmapQTVecs, ColmapQTVecs_to_ARKitQTVecs])
    def test_convention_shapes_are_strictly_batched(self, op, device):
        # Convention pin: the inputs are strictly qvec (B, 4) and tvec (B, 3, 1) -- an unbatched
        # (4,) quaternion is rejected, and so is a flat (B, 3) translation. The two rejections come
        # from different guards, which the pin keeps visible: both ShapeErrors are raised by the
        # first Rt conversion's OWN KORNIA_CHECK_SHAPE guards (traceback-verified:
        # ARKitQTVecs_to_ColmapQTVecs -> camtoworld_graphics_to_vision_Rt -> KORNIA_CHECK_SHAPE, and
        # ColmapQTVecs_to_ARKitQTVecs -> worldtocam_to_camtoworld_Rt -> KORNIA_CHECK_SHAPE;
        # Rt_to_matrix4x4 is never reached -- its guards do not back these rejections and cannot be
        # deduplicated on the strength of this pin), while a (B, 3) quaternion is caught even
        # earlier by quaternion_to_rotation_matrix's own "(*, 4)" ValueError.
        # float32 is hardcoded and the dtype fixture dropped because these guards run before any
        # arithmetic and cannot depend on the dtype.
        # Snippet used to generate expected (torch only, executed on cpu float32), for either op:
        #   op(torch.zeros(4), torch.ones(1, 3, 1))   -> ShapeError
        #   op(torch.zeros(1, 4), torch.ones(1, 3))   -> ShapeError
        #   op(torch.zeros(1, 3), torch.ones(1, 3, 1))
        #     -> ValueError: Input must be a tensor of shape (*, 4). Got torch.Size([1, 3])
        quaternion = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        translation = torch.ones(1, 3, 1, device=device, dtype=torch.float32)

        with pytest.raises(ShapeError):
            op(quaternion[0], translation)
        with pytest.raises(ShapeError):
            op(quaternion, translation[..., 0])
        with pytest.raises(ValueError, match=r"shape \(\*, 4\)"):
            op(quaternion[:, :3], translation)

    @pytest.mark.parametrize("int_dtype", [torch.int64, torch.int32, torch.bool])
    @pytest.mark.parametrize("which", ["qvec", "tvec"])
    def test_exception_colmap_to_arkit_rejects_non_floating_inputs(self, device, int_dtype, which):
        # Integer or bool inputs used to surface as a bare torch RuntimeError from linalg.vector_norm
        # ("Expected a floating point or complex tensor") or from the matmul dtype mismatch, naming
        # no kornia argument. Both arguments are now rejected up front by name.
        # Snippet used to generate the old behaviour (torch only):
        #   ColmapQTVecs_to_ARKitQTVecs(torch.tensor([[1, 0, 0, 0]]), torch.ones(1, 3, 1)) -> RuntimeError
        #   ColmapQTVecs_to_ARKitQTVecs(torch.tensor([[1., 0, 0, 0]]), torch.ones(1, 3, 1, dtype=torch.int64))
        #     -> RuntimeError: expected scalar type Float but found Long
        qvec = torch.tensor([[1, 0, 0, 0]], device=device).to(torch.float32)
        tvec = torch.ones(1, 3, 1, device=device, dtype=torch.float32)
        if which == "qvec":
            qvec = qvec.to(int_dtype)
        else:
            tvec = tvec.to(int_dtype)
        with pytest.raises(TypeCheckError, match=rf"{which}.*floating point.*{int_dtype}"):
            ColmapQTVecs_to_ARKitQTVecs(qvec, tvec)

    @pytest.mark.parametrize("complex_dtype", [torch.complex64, torch.complex128])
    @pytest.mark.parametrize("which", ["qvec", "tvec"])
    def test_exception_colmap_to_arkit_rejects_complex_inputs(self, complex_dtype, which):
        # CPU tensors: the guard runs before any arithmetic and MPS has no complex128.
        qvec = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        tvec = torch.ones(1, 3, 1)
        if which == "qvec":
            qvec = qvec.to(complex_dtype)
        else:
            tvec = tvec.to(complex_dtype)
        with pytest.raises(TypeCheckError, match=rf"{which}.*real floating point.*{complex_dtype}"):
            ColmapQTVecs_to_ARKitQTVecs(qvec, tvec)

    @pytest.mark.parametrize("int_dtype", [torch.int64, torch.int32, torch.bool])
    def test_exception_arkit_to_colmap_rejects_non_floating_qvec(self, device, int_dtype):
        # The forward conversion had no dtype guard and an integer qvec surfaced a bare torch
        # RuntimeError from linalg.vector_norm instead of naming the argument.
        # Snippet used to generate the old behaviour (torch only):
        #   ARKitQTVecs_to_ColmapQTVecs(torch.tensor([[0, 1, 0, 1]]), torch.ones(1, 3, 1, dtype=torch.int64))
        #     -> RuntimeError: linalg.vector_norm: Expected a floating point or complex tensor as input. Got Long
        qvec = torch.tensor([[1, 0, 0, 0]], device=device, dtype=int_dtype)
        tvec = torch.ones(1, 3, 1, device=device, dtype=torch.float32)
        with pytest.raises(TypeCheckError, match=rf"qvec.*floating point.*{int_dtype}"):
            ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)

    @pytest.mark.parametrize("int_dtype", [torch.int64, torch.int32, torch.bool])
    def test_arkit_to_colmap_integer_tvec_promotes(self, device, dtype, int_dtype):
        # An integer tvec with a floating qvec has always promoted to qvec's dtype and given the
        # float result; the qvec guard must not reject it.
        qvec = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.0, 1.0, 0.0, 1.0]], device=device, dtype=dtype)
        tvec = torch.tensor([[[1], [0], [3]], [[0], [1], [1]]], device=device, dtype=int_dtype)
        q_int, t_int = ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)
        q_ref, t_ref = ARKitQTVecs_to_ColmapQTVecs(qvec, tvec.to(dtype))
        assert t_int.dtype == dtype
        self.assert_close(q_int, q_ref, atol=0.0, rtol=0.0)
        self.assert_close(t_int, t_ref, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("complex_dtype", [torch.complex64, torch.complex128])
    @pytest.mark.parametrize("which", ["qvec", "tvec"])
    def test_exception_arkit_to_colmap_rejects_complex_inputs(self, complex_dtype, which):
        # CPU tensors: the guard runs before any arithmetic and MPS has no complex128.
        qvec = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        tvec = torch.ones(1, 3, 1)
        if which == "qvec":
            qvec = qvec.to(complex_dtype)
        else:
            tvec = tvec.to(complex_dtype)
        with pytest.raises(TypeCheckError, match=rf"{which}.*real.*{complex_dtype}"):
            ARKitQTVecs_to_ColmapQTVecs(qvec, tvec)

    def test_dynamo_colmap_to_arkit(self, device, dtype, torch_optimizer):
        qvec = torch.tensor([[0.7071, 0.0, 0.7071, 0.0], [1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype)
        tvec = torch.tensor([[[1.0], [2.0], [3.0]], [[-1.0], [0.5], [2.0]]], device=device, dtype=dtype)
        actual = torch_optimizer(ColmapQTVecs_to_ARKitQTVecs)(qvec, tvec)
        expected = ColmapQTVecs_to_ARKitQTVecs(qvec, tvec)

        self.assert_close(actual[0], expected[0])
        self.assert_close(actual[1], expected[1])

    def test_convention_reverse_input_is_worldtocam_vision_and_output_is_camtoworld_graphics(self, device, dtype):
        # Convention pin for ColmapQTVecs_to_ARKitQTVecs: the frames are the forward's, exchanged.
        # The input is a WORLDTOCAM pose in the VISION frame and the output a CAMTOWORLD pose in
        # the GRAPHICS frame, so the output translation is the camera centre -R^T @ t and the
        # output rotation is R^T @ diag(1, -1, -1). The input rotation is the 120-degree turn about
        # (1, 1, 1) -- q = [0.5, 0.5, 0.5, 0.5], exact in every dtype and NOT symmetric, so a
        # missing transpose or a flip on the wrong side gives a different matrix -- and the
        # translation is asymmetric. The output quaternion is not asserted: its sign is not part of
        # the contract (see test_convention_output_quaternion_sign_is_not_canonical).
        # Snippet used to generate expected (stdlib only, q = [0.5]*4 wxyz, t = (1, 2, 3)):
        #   R_colmap = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        #   R_arkit  = R_colmap.T @ diag(1, -1, -1) = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
        #   t_arkit  = -R_colmap.T @ (1, 2, 3) = (-2, -3, -1)
        _skip_if_dtype_unavailable(device, dtype)
        qvec = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype)
        tvec = torch.tensor([[[1.0], [2.0], [3.0]]], device=device, dtype=dtype)

        q_arkit, t_arkit = ColmapQTVecs_to_ARKitQTVecs(qvec, tvec)
        rotation = kornia.geometry.conversions.quaternion_to_rotation_matrix(q_arkit)

        self.assert_close(
            rotation,
            torch.tensor([[[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]], device=device, dtype=dtype),
        )
        self.assert_close(t_arkit, torch.tensor([[[-2.0], [-3.0], [-1.0]]], device=device, dtype=dtype))
        _assert_proper_rotation(rotation)

    @pytest.mark.parametrize("batch_size", [1, 3])
    def test_round_trip(self, batch_size, device, dtype):
        # The two conversions invert each other in both orders. Rotations are compared, not raw
        # quaternions: the output sign is not canonical, and a random pose comes back with the
        # opposite sign about half the time (35 of 64 at float64).
        _skip_if_dtype_unavailable(device, dtype)
        q_arkit = kornia.geometry.axis_angle_to_quaternion(
            torch.tensor([[0.4, -0.6, 0.8]], device=device, dtype=dtype).repeat(batch_size, 1)
        )
        t_arkit = torch.tensor([[[1.0], [-2.0], [3.0]]], device=device, dtype=dtype).repeat(batch_size, 1, 1)

        q_colmap, t_colmap = ARKitQTVecs_to_ColmapQTVecs(q_arkit, t_arkit)
        q_arkit_back, t_arkit_back = ColmapQTVecs_to_ARKitQTVecs(q_colmap, t_colmap)

        assert q_arkit_back.shape == (batch_size, 4)
        assert t_arkit_back.shape == (batch_size, 3, 1)
        self.assert_close(
            kornia.geometry.quaternion_to_rotation_matrix(q_arkit_back),
            kornia.geometry.quaternion_to_rotation_matrix(q_arkit),
        )
        self.assert_close(t_arkit_back, t_arkit)

        q_colmap_back, t_colmap_back = ARKitQTVecs_to_ColmapQTVecs(q_arkit_back, t_arkit_back)
        self.assert_close(
            kornia.geometry.quaternion_to_rotation_matrix(q_colmap_back),
            kornia.geometry.quaternion_to_rotation_matrix(q_colmap),
        )
        self.assert_close(t_colmap_back, t_colmap)

    def test_convention_reverse_zero_quaternion_is_absorbed_3952(self, device, dtype):
        # Convention pin (kornia#3952, kept by maintainer decision) for ColmapQTVecs_to_ARKitQTVecs,
        # companion to its zero-quaternion docstring bullet; same mechanism and same structure as
        # test_convention_zero_quaternion_is_absorbed_3952 above. The documented pose
        # t = (-1, -1, -1) is exact in every dtype.
        # Snippet used to generate expected (torch only, executed on cpu):
        #   ColmapQTVecs_to_ARKitQTVecs(torch.zeros(1, 4), torch.ones(1, 3, 1))
        #     -> q [0., 1., 0., 0.], t [-1., -1., -1.]
        _skip_if_dtype_unavailable(device, dtype)
        zeros = torch.zeros(1, 4, device=device, dtype=dtype)
        identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype)
        tvec = torch.tensor(_ARKIT_WORKED_TVEC, device=device, dtype=dtype)

        q_zero, t_zero = ColmapQTVecs_to_ARKitQTVecs(zeros, tvec)
        q_identity, t_identity = ColmapQTVecs_to_ARKitQTVecs(identity, tvec)

        assert_close(
            q_zero,
            q_identity,
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the zero quaternion must give the identity input's rotation"),
        )
        assert_close(
            t_zero,
            t_identity,
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the zero quaternion must give the identity input's translation"),
        )
        assert_close(
            t_zero,
            torch.tensor([[[-1.0], [-1.0], [-1.0]]], device=device, dtype=dtype),
            atol=0.0,
            rtol=0.0,
            msg=_issue_msg("kornia#3952 convention: the absorbed zero quaternion must produce the documented pose"),
        )

    @pytest.mark.parametrize("op", [ARKitQTVecs_to_ColmapQTVecs, ColmapQTVecs_to_ARKitQTVecs])
    def test_gradcheck(self, op, device):
        # Both conversions are differentiable in the quaternion and the translation; the pose is
        # the generic axis-angle one of test_round_trip.
        _skip_if_dtype_unavailable(device, torch.float64)
        qvec = kornia.geometry.axis_angle_to_quaternion(
            torch.tensor([[0.4, -0.6, 0.8]], device=device, dtype=torch.float64)
        )
        tvec = torch.tensor([[[1.0], [-2.0], [3.0]]], device=device, dtype=torch.float64)

        self.gradcheck(op, (qvec, tvec))


def _euler_roundtrip_rotation_error(quaternion, euler) -> torch.Tensor:
    """Per-sample max |R(q) - R(q_back)| for a batch, with both rotations built in float64 on the CPU.

    ``q_back`` is ``quaternion_from_euler(*euler)``. The comparison is of rotation matrices, not angles, so any
    triple that is a correct decomposition passes. float64 and the CPU keep the metric itself exact and let it
    run on MPS, which has no float64.
    """
    rot_in = kornia.geometry.conversions.quaternion_to_rotation_matrix(
        torch.stack([c.detach().cpu().double() for c in quaternion], dim=-1)
    )
    back = quaternion_from_euler(*[a.detach().cpu().double() for a in euler])
    rot_back = kornia.geometry.conversions.quaternion_to_rotation_matrix(torch.stack(back, dim=-1))
    return (rot_in - rot_back).abs().flatten(1).amax(1)


class TestEulerFromQuaternion(BaseTester):
    def test_smoke(self, device, dtype):
        q = Quaternion.random(batch_size=1)
        q = q.to(device, dtype)
        roll, pitch, yaw = euler_from_quaternion(q.w, q.x, q.y, q.z)
        assert roll.shape == pitch.shape
        assert pitch.shape == yaw.shape

    @pytest.mark.parametrize("batch_size", ([1, 3, 4]))
    def test_cardinality(self, device, dtype, batch_size):
        q = Quaternion.random(batch_size=batch_size)
        q = q.to(device, dtype)
        roll, pitch, yaw = euler_from_quaternion(q.w, q.x, q.y, q.z)
        assert roll.shape[0] == batch_size
        assert pitch.shape[0] == batch_size
        assert yaw.shape[0] == batch_size

    def test_exception(self, device, dtype):
        q = Quaternion.random(batch_size=2)
        q = q.to(device, dtype)
        with pytest.raises(
            BaseError, match=r"w, x, y and z must have the same shape, got \[2\], \[1\], \[2\] and \[2\]"
        ):
            euler_from_quaternion(q.w, torch.rand(1), q.y, q.z)

    def test_gradcheck(self, device):
        q = Quaternion.random(batch_size=1).to(device, torch.float64)
        self.gradcheck(euler_from_quaternion, (q.w, q.x, q.y, q.z))

    def test_convention_pitch_gradient_is_finite_at_gimbal_lock_4007(self, device, dtype):
        # #4007: d(asin)/dx = 1/sqrt(1-x^2) is unbounded at x = +-1, which sinp hits exactly at
        # gimbal lock (pitch = +-pi/2); the guard mirrors quaternion_exp_to_log's own acos
        # boundary fix. As there, asin's boundary derivative is inf on every supported torch
        # version and it is clamp's backward that differs, so the torch 2.5.1 leg is the one that
        # fails on base. w=y=1/sqrt(2), x=z=0 gives sinp = 2*(w*y - z*x) = 1.0 exactly.
        val = torch.tensor(0.5**0.5, device=device, dtype=dtype)
        w = val.clone().detach().requires_grad_(True)
        x = torch.tensor(0.0, device=device, dtype=dtype, requires_grad=True)
        y = val.clone().detach().requires_grad_(True)
        z = torch.tensor(0.0, device=device, dtype=dtype, requires_grad=True)

        _, pitch, _ = euler_from_quaternion(w, x, y, z)
        self.assert_close(pitch, (kornia.pi / 2.0).to(device=device, dtype=dtype))

        pitch.backward()
        for name, t in (("w", w), ("x", x), ("y", y), ("z", z)):
            assert bool(torch.isfinite(t.grad)), f"pitch grad wrt {name} is not finite: {t.grad}"

    def test_dynamo(self, device, dtype, torch_optimizer):
        q = Quaternion.random(batch_size=1)
        q = q.to(device, dtype)
        op = euler_from_quaternion
        op_optimized = torch_optimizer(op)
        self.assert_close(op(q.w, q.x, q.y, q.z), op_optimized(q.w, q.x, q.y, q.z))

    def test_forth_and_back(self, device, dtype):
        q = Quaternion.random(batch_size=2)
        q = q.to(device, dtype)
        roll, pitch, yaw = euler_from_quaternion(q.w, q.x, q.y, q.z)
        qw, qx, qy, qz = quaternion_from_euler(roll, pitch, yaw)
        # TODO: check hwo to prevent getting inverted angles sometimes
        self.assert_close(q.w.abs(), qw.abs())
        self.assert_close(q.x.abs(), qx.abs())
        self.assert_close(q.y.abs(), qy.abs())
        self.assert_close(q.z.abs(), qz.abs())

    def test_convention_roll_is_x_pitch_is_y_yaw_is_z(self, device, dtype):
        # Convention pin: the three returned angles are (roll, pitch, yaw) in that order, and they
        # are rotations about x, y and z respectively -- a rotation about a single axis puts its
        # angle in exactly one slot and leaves the other two at zero, which no permutation of the
        # naming could reproduce. The return is a TUPLE of three separate tensors, not a stacked
        # (*, 3) tensor, so it cannot be indexed or sliced like one; that is pinned first.
        # The angle is 0.6 rad rather than a quarter turn so the pin stays far from the pitch =
        # +-pi/2 gimbal lock, where roll and yaw cannot be recovered individually.
        # Snippet used to generate the inputs (stdlib only):
        #   import math
        #   for each axis: q = (cos(0.3), sin(0.3) * axis) with 0.3 = theta / 2
        #     cos(0.3), sin(0.3) -> (0.955336489125606, 0.29552020666133955)
        w = torch.tensor(0.955336489125606, device=device, dtype=dtype)
        s = torch.tensor(0.29552020666133955, device=device, dtype=dtype)
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        expected_angle = torch.tensor(0.6, device=device, dtype=dtype)

        about_x = euler_from_quaternion(w, s, zero, zero)
        assert isinstance(about_x, tuple)
        assert len(about_x) == 3
        self.assert_close(about_x[0], expected_angle)
        self.assert_close(about_x[1], zero)
        self.assert_close(about_x[2], zero)

        about_y = euler_from_quaternion(w, zero, s, zero)
        self.assert_close(about_y[0], zero)
        self.assert_close(about_y[1], expected_angle)
        self.assert_close(about_y[2], zero)

        about_z = euler_from_quaternion(w, zero, zero, s)
        self.assert_close(about_z[0], zero)
        self.assert_close(about_z[1], zero)
        self.assert_close(about_z[2], expected_angle)

    def test_convention_euler_and_quaternion_are_mutual_inverses(self, device, dtype):
        # Convention pin: away from gimbal lock, euler_from_quaternion and quaternion_from_euler
        # invert each other exactly -- the same three angles come back, with their signs, and so
        # do the same four quaternion coefficients. Pinned at |pitch| = 0.7 < pi/4-ish and three
        # distinct non-symmetric angles so neither a permutation nor a sign flip survives. (At
        # pitch = +-pi/2 only the rotation round-trips, not the triple; see
        # test_convention_roundtrip_holds_at_gimbal_lock_3950.)
        # Snippet used to generate expected (stdlib only):
        #   the round-trip is the identity on (roll, pitch, yaw) = (0.3, 0.7, 1.1)
        #   quaternion_from_euler(0.3, 0.7, 1.1) at float64 ->
        #     [0.8186292656554958, -0.057539988180335386, 0.3624200943552256, 0.44179967222724353]
        #   which is qz (x) qy (x) qx with qa = (cos(a/2), sin(a/2) * axis) -- see
        #   TestQuaternionFromEuler.test_convention_composition_is_rz_ry_rx
        roll = torch.tensor(0.3, device=device, dtype=dtype)
        pitch = torch.tensor(0.7, device=device, dtype=dtype)
        yaw = torch.tensor(1.1, device=device, dtype=dtype)

        quaternion = quaternion_from_euler(roll, pitch, yaw)
        roll_back, pitch_back, yaw_back = euler_from_quaternion(*quaternion)

        self.assert_close(roll_back, roll)
        self.assert_close(pitch_back, pitch)
        self.assert_close(yaw_back, yaw)

        quaternion_back = quaternion_from_euler(roll_back, pitch_back, yaw_back)
        for component, component_back in zip(quaternion, quaternion_back):
            self.assert_close(component_back, component)

    @pytest.mark.parametrize(
        ("zero_sign", "expected_roll"),
        [(-0.0, -torch.pi), (0.0, torch.pi)],
        ids=["negative_zero_gives_minus_pi", "positive_zero_gives_plus_pi"],
    )
    def test_convention_roll_range_is_closed_with_signed_zero_endpoint(self, device, zero_sign, expected_roll):
        # Convention pin for the CLOSED [-pi, pi] range documented on euler_from_quaternion: roll
        # comes from atan2, which returns the +-pi endpoint EXACTLY, its sign taken from the
        # signed zero of the first argument. The input is the half-turn about x, where that
        # argument is 2 * (w*x + y*z) = +-0.0 tracking the sign of w, and the second argument is
        # 1 - 2 * (x**2 + y**2) = -1 exactly, so IEEE 754 atan2(+-0.0, -1.0) mandates the result:
        # a bitwise fact, not a rounding accident. A range check written from the half-open
        # (-pi, pi] form (roll > -pi) fails on the negative-zero input. float64 is hardcoded and
        # the dtype fixture dropped because the docstring quotes the float64 endpoints; the
        # signed-zero sign rule itself is dtype-independent.
        # Snippet used to generate expected (torch only, executed on cpu float64):
        #   euler_from_quaternion(w=-0.0, x=1.0, y=0.0, z=-0.0)[0] -> -3.141592653589793 == -pi
        #   euler_from_quaternion(w=0.0,  x=1.0, y=0.0, z=0.0)[0]  ->  3.141592653589793 == +pi
        _skip_if_dtype_unavailable(device, torch.float64)

        w = torch.tensor([zero_sign], device=device, dtype=torch.float64)
        x = torch.tensor([1.0], device=device, dtype=torch.float64)
        y = torch.tensor([0.0], device=device, dtype=torch.float64)
        z = torch.tensor([zero_sign], device=device, dtype=torch.float64)

        roll, _, _ = euler_from_quaternion(w, x, y, z)

        assert roll.item() == expected_roll, (
            f"roll for the w = {zero_sign} half-turn is {roll.item()}, not the exact {expected_roll} endpoint"
        )

    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["pitch_plus_pi_over_2", "pitch_minus_pi_over_2"])
    def test_convention_roundtrip_holds_at_gimbal_lock_3950(self, device, dtype, sign):
        # Convention pin for kornia#3950. At pitch = +-pi/2 (gimbal lock) roll and yaw are individually
        # undetermined -- only yaw - roll (at +pi/2) or yaw + roll (at -pi/2) is -- so no function can return the
        # input triple. A correct one still returns a triple whose rotation is the input's, so the pin compares
        # rotation matrices, never angles. One fixed probe per sign and dtype; the randomized sweep below covers
        # other (roll, yaw), because a fixed probe can pass while a detector misses poles elsewhere.
        # The tolerance scales with the dtype (16 eps): the measured worst case over 10000 random poles per dtype
        # and sign is 1.2 to 4.5 eps, while the defect is O(1) (2.0 at worst).
        _skip_if_dtype_unavailable(device, dtype)

        roll = torch.tensor([0.1], device=device, dtype=dtype)
        pitch = torch.tensor([sign * math.pi / 2], device=device, dtype=dtype)
        yaw = torch.tensor([0.2], device=device, dtype=dtype)
        quaternion = quaternion_from_euler(roll, pitch, yaw)

        error = _euler_roundtrip_rotation_error(quaternion, euler_from_quaternion(*quaternion))

        assert error.item() < 16 * torch.finfo(dtype).eps, (
            f"kornia#3950: the euler triple returned at pitch = {sign}*pi/2 does not represent the input rotation "
            f"(max |R_in - R_back| = {error.item()})"
        )

    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["pitch_plus_pi_over_2", "pitch_minus_pi_over_2"])
    def test_convention_gimbal_lock_triple_is_roll_zero_and_the_determined_yaw_3950(self, device, dtype, sign):
        # Convention pin for what euler_from_quaternion returns at gimbal lock, over 2000 random (roll, yaw) per
        # sign: pitch is exactly +-pi/2, roll is exactly 0, and yaw carries the one determined combination --
        # yaw - roll at +pi/2, yaw + roll at -pi/2, from Ry(+-pi/2) Rx(r) = Rz(-+r) Ry(+-pi/2) -- wrapped into
        # [-pi, pi]. The rotation reconstructs to the dtype's rounding, and q and -q return the identical triple.
        # A sweep and not one probe on purpose, and over RESCALED quaternions (the function normalises its input,
        # kornia#3953): a detector that reads cos(pitch) as sqrt(1 - sinp**2) cancels an already-rounded sinp
        # against itself, so at a true pole it lands within a few ulps of its threshold and misses ~0.3% of
        # randomly rescaled poles in both dtypes (and, before the input was normalised, 2-4% of unscaled ones)
        # while a single fixed (roll, yaw) passes. hypot(sinr_cosp, cosr_cosp) has no cancellation and misses none.
        # Snippet used to generate the expected yaw (stdlib only):
        #   wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        #   expected_yaw = wrap(yaw - roll) at +pi/2, wrap(yaw + roll) at -pi/2
        _skip_if_dtype_unavailable(device, dtype)

        generator = torch.Generator().manual_seed(3950)
        roll_in = (torch.rand(2000, generator=generator, dtype=torch.float64) * 2 - 1) * math.pi
        yaw_in = (torch.rand(2000, generator=generator, dtype=torch.float64) * 2 - 1) * math.pi
        pitch_in = torch.full((2000,), sign * math.pi / 2, dtype=torch.float64)
        scale = (torch.rand(2000, generator=generator, dtype=torch.float64) * 19.95 + 0.05).to(device, dtype)
        quaternion = [
            component * scale
            for component in quaternion_from_euler(
                roll_in.to(device, dtype), pitch_in.to(device, dtype), yaw_in.to(device, dtype)
            )
        ]
        tolerance = 16 * torch.finfo(dtype).eps

        roll, pitch, yaw = euler_from_quaternion(*quaternion)

        assert bool((roll == 0).all()), "kornia#3950: roll is not pinned to 0 at gimbal lock"
        assert bool((pitch == sign * math.pi / 2).all()), "kornia#3950: pitch is not exactly +-pi/2 at gimbal lock"
        assert bool((yaw.abs() <= math.pi).all()), "kornia#3950: yaw left [-pi, pi] at gimbal lock"

        wrapped = torch.remainder((yaw_in - sign * roll_in) + math.pi, 2 * math.pi) - math.pi
        gap = (yaw.cpu().double() - wrapped).abs()
        assert torch.minimum(gap, 2 * math.pi - gap).max().item() < tolerance, (
            "kornia#3950: yaw is not wrap(yaw -+ roll) at gimbal lock"
        )

        error = _euler_roundtrip_rotation_error(quaternion, (roll, pitch, yaw))
        assert error.max().item() < tolerance, f"kornia#3950: round trip off by {error.max().item()}"

        negated = euler_from_quaternion(*[-component for component in quaternion])
        for got, expected in zip(negated, (roll, pitch, yaw)):
            assert torch.equal(got, expected), "kornia#3950: q and -q return different triples at gimbal lock"

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="the snap band is only characterised for float32 and float64"
    )
    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["pitch_plus_pi_over_2", "pitch_minus_pi_over_2"])
    def test_convention_gimbal_lock_snap_band_is_narrow_3950(self, device, dtype, sign):
        # Convention pin for the width of the gimbal-lock band, which is cos(pitch) < 2 * sqrt(eps). A pitch inside
        # it is snapped to the pole and so is off by exactly its distance d to it; a pitch outside it keeps the
        # plain formulas, whose float rounding is smaller than d there. Two cells per dtype, 200 random
        # (roll, yaw) each, bounded by what moving the band changes:
        #   inside:  d = 1e-4 (float32) / 1e-8 (float64): snapped, error d. Without the branch the error is
        #            2e-3 / 4e-8 or worse, so a detector that is too narrow fails here.
        #   outside: d = 1e-3 (float32) / 5e-8 (float64): not snapped, error 3.4e-4 / 1.3e-8 at the worst of 30
        #            seeds. A band widened to 4 * sqrt(eps) or more snaps it and the error becomes d, so a detector
        #            that is too wide fails here -- the widening kornia#3993's first review measured as 6.5x worse
        #            than no fix at float32 d = 1e-3.
        # Only float32 and float64 are characterised: the band is a few ulps wide in the half dtypes.
        _skip_if_dtype_unavailable(device, dtype)
        inside, tol_inside, outside, tol_outside = (
            (1e-4, 4e-4, 1e-3, 6e-4) if dtype == torch.float32 else (1e-8, 2e-8, 5e-8, 3e-8)
        )

        generator = torch.Generator().manual_seed(3950)
        for distance, tolerance, region in ((inside, tol_inside, "inside"), (outside, tol_outside, "outside")):
            roll_in = (torch.rand(200, generator=generator, dtype=torch.float64) * 2 - 1) * math.pi
            yaw_in = (torch.rand(200, generator=generator, dtype=torch.float64) * 2 - 1) * math.pi
            pitch_in = torch.full((200,), sign * (math.pi / 2 - distance), dtype=torch.float64)
            quaternion = quaternion_from_euler(
                roll_in.to(device, dtype), pitch_in.to(device, dtype), yaw_in.to(device, dtype)
            )

            error = _euler_roundtrip_rotation_error(quaternion, euler_from_quaternion(*quaternion))

            assert error.max().item() < tolerance, (
                f"kornia#3950: at {distance} from +-pi/2 ({region} the gimbal band) the round trip is off by "
                f"{error.max().item()}, expected below {tolerance}"
            )

    def test_convention_gradient_is_finite_at_gimbal_lock_and_half_turns_3950(self, device, dtype):
        # Convention pin: d(roll + pitch + yaw)/d(w, x, y, z) is finite on every probe below. Two families.
        # (1) The gimbal-lock quaternions, where roll and yaw used to come from atan2(0, 0).
        # (2) Rotations with w = x = 0 -- every half-turn about an axis in the y-z plane -- which are NOT
        # singular: the gimbal branch's yaw is built from atan2(2*x*w, w*w - x*x), and a torch.where around it
        # would still differentiate atan2(0, 0) there. That derivative is nan on torch < 2.14 even under a zero
        # cotangent (AGENTS.md, safe arguments), so (2) only discriminates on that older half of the supported
        # range; on 2.14 it passes either way, as does the rest of this pin.
        # Inside the branch pitch and roll are constants, so their gradient is exactly 0 and all of it is in yaw.
        _skip_if_dtype_unavailable(device, dtype)

        def pole(pitch):
            return quaternion_from_euler(
                torch.tensor(0.1, dtype=dtype), torch.tensor(pitch, dtype=dtype), torch.tensor(0.2, dtype=dtype)
            )

        probes = {
            "pole +pi/2": tuple(float(c) for c in pole(math.pi / 2)),
            "pole -pi/2": tuple(float(c) for c in pole(-math.pi / 2)),
            "pole, exact atan2(0, 0) quaternion": (0.5, 0.5, 0.5, -0.5),
            "yaw = pi": (0.0, 0.0, 0.0, 1.0),
            "half-turn about (0, .6, .8)": (0.0, 0.0, 0.6, 0.8),
            "half-turn about (0, -.6, .8)": (0.0, 0.0, -0.6, 0.8),
        }
        for name, values in probes.items():
            leaves = [torch.tensor(v, device=device, dtype=dtype, requires_grad=True) for v in values]
            roll, pitch, yaw = euler_from_quaternion(*leaves)
            (roll + pitch + yaw).backward()
            for coefficient, leaf in zip("wxyz", leaves):
                assert bool(torch.isfinite(leaf.grad)), (
                    f"kornia#3950: gradient wrt {coefficient} is {leaf.grad} at {name}"
                )

        leaves = [torch.tensor(v, device=device, dtype=dtype, requires_grad=True) for v in probes["pole +pi/2"]]
        roll, pitch, yaw = euler_from_quaternion(*leaves)
        for angle, name, expected_zero in ((roll, "roll", True), (pitch, "pitch", True), (yaw, "yaw", False)):
            grads = torch.autograd.grad(angle, leaves, retain_graph=True, allow_unused=True)
            all_zero = all(g is None or bool((g == 0).all()) for g in grads)
            assert all_zero == expected_zero, f"kornia#3950: unexpected gradient of {name} at gimbal lock: {grads}"

    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["pitch_plus_pi_over_2", "pitch_minus_pi_over_2"])
    def test_gradcheck_at_gimbal_lock_3950(self, device, sign):
        # The analytic gradient inside the gimbal branch is the derivative of the branch. The finite-difference
        # step is eps = 1e-9, well inside the branch (cos(pitch) < 2*sqrt(eps_f64) = 3e-8): at the default
        # eps = 1e-6 the step leaves the branch, where roll and yaw jump discontinuously across the pole, and
        # gradcheck fails by construction there -- on main as well as with this fix.
        roll = torch.tensor([0.1], device=device, dtype=torch.float64)
        pitch = torch.tensor([sign * math.pi / 2], device=device, dtype=torch.float64)
        yaw = torch.tensor([0.2], device=device, dtype=torch.float64)
        w, x, y, z = quaternion_from_euler(roll, pitch, yaw)

        self.gradcheck(euler_from_quaternion, (w, x, y, z), eps=1e-9, atol=1e-5, rtol=1e-4)

    @pytest.mark.applies_to(dtypes=("float32",), reason="the exported graph is checked once, in float32")
    @pytest.mark.device_agnostic
    def test_onnx_export_legacy_matches_eager_at_gimbal_lock_3950(self, dtype):
        # The gimbal check must stay exportable: neither ONNX exporter supports torch.hypot, which an earlier
        # version of this fix used (kornia#3993).
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        class Euler(torch.nn.Module):
            def forward(self, q: torch.Tensor) -> torch.Tensor:
                return torch.stack(euler_from_quaternion(q[..., 0], q[..., 1], q[..., 2], q[..., 3]), -1)

        half = math.sqrt(0.5)
        q = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, -0.3, 0.2],
                [0.0, 0.0, 0.0, 1.0],  # half-turn about z
                [half, 0.0, half, 0.0],  # pitch +pi/2
                [-0.5, 0.5, -0.5, -0.5],  # pitch +pi/2, negative w
                [half, 0.0, -half, 0.0],  # pitch -pi/2
            ],
            dtype=dtype,
        )
        model = Euler()
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, (q,), buffer, input_names=["q"], opset_version=17, dynamo=False)
        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        exported = torch.from_numpy(session.run(None, {"q": q.numpy()})[0])
        # compare modulo 2*pi: at the half-turn eager returns yaw = pi and the exported atan2 -pi, as on main
        difference = torch.remainder(exported - model(q) + math.pi, 2 * math.pi) - math.pi
        self.assert_close(difference, torch.zeros_like(difference))

    def test_convention_euler_from_quaternion_normalizes_its_input_3953(self, device, dtype):
        # Intended behavior: the euler angles of a quaternion depend only on the rotation it
        # represents, so rescaling the quaternion must not change them -- which is what the
        # scale-safe siblings do (quaternion_to_rotation_matrix normalises internally and returns a
        # bit-identical matrix for 2q; quaternion_to_axis_angle is homogeneous by construction).
        roll = torch.tensor(0.3, device=device, dtype=dtype)
        pitch = torch.tensor(0.7, device=device, dtype=dtype)
        yaw = torch.tensor(1.1, device=device, dtype=dtype)
        quaternion = quaternion_from_euler(roll, pitch, yaw)

        out = torch.stack(euler_from_quaternion(*[2.0 * component for component in quaternion]))

        assert_close(
            out,
            torch.stack((roll, pitch, yaw)),
            msg=_issue_msg("kornia#3953: euler_from_quaternion did not normalise its input"),
        )

    def test_convention_euler_from_quaternion_of_a_rescaled_quaternion_3953(self, device, dtype):
        # Convention pin for kornia#3953: the triple for 2q is the triple of the unit q; before the
        # fix it was [1.6560585860248003, 1.5707963267948966, 2.1048169977173687].
        quaternion = quaternion_from_euler(
            torch.tensor(0.3, device=device, dtype=dtype),
            torch.tensor(0.7, device=device, dtype=dtype),
            torch.tensor(1.1, device=device, dtype=dtype),
        )

        out = torch.stack(euler_from_quaternion(*[2.0 * component for component in quaternion]))

        assert_close(
            out,
            torch.tensor([0.3, 0.7, 1.1], device=device, dtype=dtype),
            msg=_issue_msg("kornia#3953: euler_from_quaternion normalises its input"),
        )


class TestQuaternionFromEuler(BaseTester):
    def test_smoke(self, device, dtype):
        roll, pitch, yaw = torch.rand(3, device=device, dtype=dtype)
        qw, qx, qy, qz = quaternion_from_euler(roll, pitch, yaw)
        assert qw.shape == qx.shape
        assert qx.shape == qy.shape
        assert qy.shape == qz.shape

    @pytest.mark.parametrize("batch_size", ([1, 3, 4]))
    def test_cardinality(self, device, dtype, batch_size):
        roll, pitch, yaw = torch.rand(3, batch_size, device=device, dtype=dtype)
        qw, qx, qy, qz = quaternion_from_euler(roll, pitch, yaw)
        assert qw.shape[0] == batch_size
        assert qx.shape[0] == batch_size
        assert qy.shape[0] == batch_size
        assert qz.shape[0] == batch_size

    def test_exception(self, device, dtype):
        _, pitch, yaw = torch.rand(3, 2, device=device, dtype=dtype)
        with pytest.raises(
            BaseError, match=r"roll, pitch and yaw must have the same shape, got \[1\], \[2\] and \[2\]"
        ):
            quaternion_from_euler(torch.rand(1), pitch, yaw)

    def test_gradcheck(self, device):
        roll, pitch, yaw = torch.rand(3, 2, device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(quaternion_from_euler, (roll, pitch, yaw))

    def test_dynamo(self, device, dtype, torch_optimizer):
        roll, pitch, yaw = torch.rand(3, 2, device=device, dtype=dtype)

        op = quaternion_from_euler
        op_optimized = torch_optimizer(op)

        actual = op_optimized(roll, pitch, yaw)
        expected = op(roll, pitch, yaw)

        self.assert_close(actual[0], expected[0])
        self.assert_close(actual[1], expected[1])
        self.assert_close(actual[2], expected[2])

    def test_forth_and_back(self, device, dtype):
        roll, pitch, yaw = torch.rand(3, 2, device=device, dtype=dtype)
        qw, qx, qy, qz = quaternion_from_euler(roll, pitch, yaw)
        roll_new, pitch_new, yaw_new = euler_from_quaternion(qw, qx, qy, qz)
        self.assert_close(roll, roll_new)
        self.assert_close(pitch, pitch_new)
        self.assert_close(yaw, yaw_new)

    def test_values(self, device, dtype):
        # num_samples = 5
        # data = 2 * torch.rand(3, num_samples, device=device, dtype=dtype) - 1
        # roll, pitch, yaw = torch.pi * data
        roll = torch.tensor(
            [2.6518599987, 0.0612506270, 1.2417907715, 2.8829660416, -1.9961174726], device=device, dtype=dtype
        )

        pitch = torch.tensor(
            [2.3267219067, -2.7309591770, -1.4011553526, -2.1962766647, 2.1454355717], device=device, dtype=dtype
        )

        yaw = torch.tensor(
            [-0.8856627345, 0.2605336905, 0.4579202533, -1.3095731735, 0.6096843481], device=device, dtype=dtype
        )

        euler_expected = torch.tensor(
            [
                [-0.4897327125, 0.8148705959, 2.2559301853],
                [-3.0803420544, -0.4106334746, -2.8810589314],
                [1.2417914867, -1.4011553526, 0.4579201937],
                [-0.2586266696, -0.9453159571, 1.8320195675],
                [1.1454752684, 0.9961569905, -2.5319085121],
            ],
            device=device,
            dtype=dtype,
        )

        qw, qx, qy, qz = quaternion_from_euler(roll, pitch, yaw)
        euler = euler_from_quaternion(qw, qx, qy, qz)
        euler = torch.stack(euler, -1)

        if dtype in (torch.float16, torch.bfloat16):
            # Once the angles and the quaternion round to the dtype, each row is within about eps of its triple, except
            # that roll and yaw of the third row, at cos(pitch) = 0.17, amplify the eps / 2 rounding of the quaternion
            # about 6x. In bfloat16 that row is inside the gimbal-lock snap of euler_from_quaternion,
            # cos(pitch) < 2 * sqrt(eps) = 0.177, which returns roll 0 and pitch -pi / 2 instead of the triple.
            eps = torch.finfo(dtype).eps
            near_pole = 2
            if dtype == torch.bfloat16:
                snapped = torch.tensor([0.0, -math.pi / 2], device=device, dtype=dtype)
                self.assert_close(euler[near_pole, :2], snapped, rtol=0.0, atol=0.0)
                keep = [i for i in range(euler.shape[0]) if i != near_pole]
                euler, euler_expected = euler[keep], euler_expected[keep]
            self.assert_close(euler, euler_expected, rtol=0.0, atol=3 * eps)
        else:
            self.assert_close(euler, euler_expected, 1e-4, 1e-4)

        # this test is passing: pip install transforms3d
        # import transforms3d as tf3
        # out = [tf3.euler.euler2quat(roll[i], pitch[i], yaw[i]) for i in range(num_samples)]
        # out = torch.tensor(out, device=device, dtype=dtype)
        # self.assert_close(torch.stack((qw, qx, qy, qz), -1), out)

        # out = [tf3.euler.quat2euler((qw[i], qx[i], qy[i], qz[i])) for i in range(num_samples)]
        # out = torch.tensor(out, device=device, dtype=dtype)

    def test_convention_composition_is_rz_ry_rx(self, device, dtype):
        # Convention pin: "XYZ convention" in the docstring does not say whether the three
        # rotations are applied about the fixed axes or about the axes carried along by the body,
        # and the four candidate products differ enormously. The actual composition is
        #   R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        # i.e. extrinsic X -> Y -> Z about the FIXED axes (equivalently intrinsic Z-Y'-X''), with
        # roll about x, pitch about y and yaw about z. Three distinct non-symmetric angles are
        # required: a symmetric or single-axis input cannot separate the four candidates. Measured
        # max |R - candidate| at (0.3, 0.7, 1.1) in float64:
        #   Rz@Ry@Rx 0.0 (1.11e-16 when the product is built from math.cos/math.sin literals),
        #   Rx@Ry@Rz 0.6404683155788216, Ry@Rz@Rx 0.5484888138736672, Rx@Rz@Ry 0.2503184512807922.
        # The three rejected products are asserted to stay above 0.2 so the discrimination itself
        # is executable rather than a claim in a comment; at bfloat16, the coarsest dtype run, the
        # accepted product is still within 3.90625e-03 and the nearest rejected one at 0.25.
        # The return is a TUPLE of four separate tensors, not a stacked (*, 4) tensor; pinned first.
        # Snippet used to generate the elementary matrices (stdlib only):
        #   import math
        #   math.cos(0.3), math.sin(0.3) -> (0.955336489125606, 0.29552020666133955)
        #   math.cos(0.7), math.sin(0.7) -> (0.7648421872844885, 0.644217687237691)
        #   math.cos(1.1), math.sin(1.1) -> (0.4535961214255773, 0.8912073600614354)
        rot_x = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.955336489125606, -0.29552020666133955],
                [0.0, 0.29552020666133955, 0.955336489125606],
            ],
            device=device,
            dtype=dtype,
        )
        rot_y = torch.tensor(
            [
                [0.7648421872844885, 0.0, 0.644217687237691],
                [0.0, 1.0, 0.0],
                [-0.644217687237691, 0.0, 0.7648421872844885],
            ],
            device=device,
            dtype=dtype,
        )
        rot_z = torch.tensor(
            [
                [0.4535961214255773, -0.8912073600614354, 0.0],
                [0.8912073600614354, 0.4535961214255773, 0.0],
                [0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )

        quaternion = quaternion_from_euler(
            torch.tensor(0.3, device=device, dtype=dtype),
            torch.tensor(0.7, device=device, dtype=dtype),
            torch.tensor(1.1, device=device, dtype=dtype),
        )
        assert isinstance(quaternion, tuple)
        assert len(quaternion) == 4

        rot = kornia.geometry.conversions.quaternion_to_rotation_matrix(torch.stack(quaternion))

        self.assert_close(rot, rot_z @ rot_y @ rot_x)

        assert (rot - rot_x @ rot_y @ rot_z).abs().max() > 0.2
        assert (rot - rot_y @ rot_z @ rot_x).abs().max() > 0.2
        assert (rot - rot_x @ rot_z @ rot_y).abs().max() > 0.2


@pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
def test_vector_to_skew_symmetric_matrix(batch_size, device, dtype):
    if batch_size is None:
        vector = torch.rand(3, device=device, dtype=dtype)
    else:
        vector = torch.rand((batch_size, 3), device=device, dtype=dtype)
    skew_symmetric_matrix = kornia.geometry.conversions.vector_to_skew_symmetric_matrix(vector)
    assert skew_symmetric_matrix.shape[-1] == 3
    assert skew_symmetric_matrix.shape[-2] == 3
    z = torch.zeros_like(vector[..., 0])
    assert_close(skew_symmetric_matrix[..., 0, 0], z)
    assert_close(skew_symmetric_matrix[..., 1, 1], z)
    assert_close(skew_symmetric_matrix[..., 2, 2], z)
    assert_close(skew_symmetric_matrix[..., 0, 1], -vector[..., 2])
    assert_close(skew_symmetric_matrix[..., 1, 0], vector[..., 2])
    assert_close(skew_symmetric_matrix[..., 0, 2], vector[..., 1])
    assert_close(skew_symmetric_matrix[..., 2, 0], -vector[..., 1])
    assert_close(skew_symmetric_matrix[..., 1, 2], -vector[..., 0])
    assert_close(skew_symmetric_matrix[..., 2, 1], vector[..., 0])

    # Convention's enforcement point: [v]x @ x == cross(v, x) -- the vector is the LEFT factor
    # of the cross product, NOT cross(x, v), which is the negation.
    # Snippet used to generate expected (stdlib only):
    #   v, x = (1, 2, 3), (4, 5, 6)
    #   cross(v, x) = (2*6 - 3*5, 3*4 - 1*6, 1*5 - 2*4) -> (-3, 6, -3)
    v = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=dtype)
    x = torch.tensor([4.0, 5.0, 6.0], device=device, dtype=dtype)
    skew = kornia.geometry.conversions.vector_to_skew_symmetric_matrix(v)
    expected_cross = torch.tensor([-3.0, 6.0, -3.0], device=device, dtype=dtype)
    assert_close(skew @ x, expected_cross)


class TestHalfPrecisionRotationConversions(BaseTester):
    @pytest.mark.applies_to(
        dtypes=("float16", "bfloat16"), reason="only float16 and bfloat16 inputs are computed in float32"
    )
    @pytest.mark.parametrize(
        "op_name, input_name",
        [
            ("axis_angle_to_rotation_matrix", "axis_angle"),
            ("rotation_matrix_to_quaternion", "rotation_matrix"),
            ("rotation_matrix_to_axis_angle", "rotation_matrix"),
            ("quaternion_to_rotation_matrix", "quaternion"),
        ],
    )
    def test_half_precision_is_within_half_an_ulp_of_float64(self, op_name, input_name, device, dtype):
        # A float16 or bfloat16 input is converted in float32 and rounded once, so the result is within half an ulp of
        # the float64 map of the same rounded input. The reference is not rounded: a float32 result that lies on a
        # half-precision rounding tie (one axis_angle_to_rotation_matrix entry in float16 on x86) rounds the other way
        # than the rounded float64 value would. On this seeded set the fix is at most 0.497 eps (relative to the
        # reference) off on CPU and CUDA, while half-precision arithmetic is 1.2 to 1024 eps off (closest:
        # rotation_matrix_to_axis_angle, 1.78), so half an eps tells them apart. 2**-24 absolute covers entries near 0.
        generator = torch.Generator().manual_seed(0)
        axis_angle = torch.randn(512, 3, generator=generator, dtype=torch.float64)
        inputs = {
            "axis_angle": axis_angle,
            "rotation_matrix": kornia.geometry.conversions.axis_angle_to_rotation_matrix(axis_angle),
            "quaternion": kornia.geometry.conversions.axis_angle_to_quaternion(axis_angle),
        }
        x = inputs[input_name].to(device=device, dtype=dtype)
        op = getattr(kornia.geometry.conversions, op_name)
        # the reference runs on the CPU, since MPS has no float64
        expected = op(x.cpu().double())
        actual = op(x)
        assert actual.dtype == dtype
        err = (actual.cpu().double() - expected).abs()
        bound = 0.5 * torch.finfo(dtype).eps * expected.abs() * (1 + 2**-10) + 2**-24
        assert (err <= bound).all(), f"max error / bound: {(err / bound).max().item():.3f}"


class TestAxisAngleToRotationMatrix:
    def test_identity_rotation(self):
        aa = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
        R = axis_angle_to_rotation_matrix(aa)
        Id = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        assert torch.allclose(R, Id, atol=1e-6)

    def test_90deg_x_axis(self):
        aa = torch.tensor([[torch.pi / 2, 0.0, 0.0]], dtype=torch.float64)
        R = axis_angle_to_rotation_matrix(aa).squeeze(0)
        expected = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=torch.float64,
        )
        assert torch.allclose(R, expected, atol=1e-6)

    def test_180deg_y_axis(self):
        aa = torch.tensor([[0.0, torch.pi, 0.0]], dtype=torch.float64)
        R = axis_angle_to_rotation_matrix(aa).squeeze(0)
        expected = torch.tensor(
            [
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=torch.float64,
        )
        assert torch.allclose(R, expected, atol=1e-6)

    def test_batched_input(self):
        aa = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [torch.pi / 2, 0.0, 0.0],
                [0.0, torch.pi, 0.0],
            ],
            dtype=torch.float64,
        )
        R = axis_angle_to_rotation_matrix(aa)
        assert R.shape == (3, 3, 3)

    @pytest.mark.parametrize("angle", [0.0, 5e-4, 9.9e-4, 1.1e-3, 0.5, 3.0, 6.0])
    def test_matches_matrix_exponential(self, device, dtype, angle):
        # The rotation is exp([v]x), so matrix_exp is a reference that shares no code with Rodrigues' formula. The
        # angles cover the series branch, the closed form, and both sides of the switch at theta = 1e-3.
        axis = torch.tensor([[2.0, -1.0, 2.0], [-1.0, 2.0, 2.0], [0.0, 0.0, 3.0]], dtype=torch.float64) / 3.0
        axis_angle = (axis * angle).to(device, dtype)
        x, y, z = axis_angle.cpu().double().unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(-1, 3, 3)
        expected = torch.linalg.matrix_exp(skew)

        actual = axis_angle_to_rotation_matrix(axis_angle)

        assert actual.dtype == dtype
        atol = 8 * torch.finfo(dtype).eps
        torch.testing.assert_close(actual.cpu().double(), expected, atol=atol, rtol=0.0)

    @pytest.mark.parametrize("angle", [0.0, 5e-4, 0.5, 3.0])
    def test_gradcheck_on_both_branches(self, device, angle):
        axis = torch.tensor([[2.0, -1.0, 2.0], [-1.0, 2.0, 2.0]], device=device, dtype=torch.float64) / 3.0
        axis_angle = (axis * angle).requires_grad_()
        assert torch.autograd.gradcheck(axis_angle_to_rotation_matrix, (axis_angle,), fast_mode=False)


# Module-level regression pins for kornia#3956: a kornia DeprecationWarning obeys the caller's
# warning filters and leaves them unchanged. The emitter itself is pinned in
# tests/utils/test_deprecated.py; these cells keep the property attached to this module's aliases.
# Both run inside warnings.catch_warnings() so a regression cannot leak filter state into the suite.


@pytest.mark.parametrize(("alias_name", "arg"), _DEPRECATED_ALIAS_NAMES_AND_ARGS, ids=_DEPRECATED_ALIAS_IDS)
def test_convention_deprecated_alias_warning_can_be_escalated_to_an_error_3956(alias_name, arg):
    # Under -W error::DeprecationWarning the alias call must raise. DeprecationWarning is caught
    # by type so an unrelated exception is reported as an error, not as a successful escalation.
    alias = getattr(kornia.geometry.conversions, alias_name)
    tensor = torch.tensor(arg)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            alias(tensor)
        except DeprecationWarning:
            escalated = True
        else:
            escalated = False

    assert escalated, f"kornia#3956: {alias_name} did not raise under simplefilter('error', DeprecationWarning)"


@pytest.mark.parametrize(("alias_name", "arg"), _DEPRECATED_ALIAS_NAMES_AND_ARGS, ids=_DEPRECATED_ALIAS_IDS)
def test_convention_deprecated_alias_leaves_the_global_warning_filters_alone_3956(alias_name, arg):
    # A call leaves warnings.filters exactly as it found it; starting from an empty list makes the
    # comparison exact.
    alias = getattr(kornia.geometry.conversions, alias_name)
    tensor = torch.tensor(arg)

    with warnings.catch_warnings():
        warnings.resetwarnings()
        assert warnings.filters == [], "the filter list was not empty before the call, so the pin below is not clean"

        alias(tensor)

        after = list(warnings.filters)

    assert after == [], f"kornia#3956: {alias_name} mutated the global DeprecationWarning filters; got {after}"


class TestRotationMatrixToAxisAngleCheckRotation:
    # kornia#4773: by default an improper matrix is reported as a rotation, and check_rotation=True
    # rejects it, following the opt-in introduced in kornia#3961 for camtoworld/worldtocam Rt.
    fns = [
        kornia.geometry.conversions.rotation_matrix_to_axis_angle,
        kornia.geometry.conversions.rotation_matrix_to_quaternion,
    ]

    @pytest.mark.parametrize("fn", fns)
    def test_default_is_unchanged(self, fn, device, dtype):
        # The default path still accepts the reflection, so the flag is opt-in only.
        _skip_if_dtype_unavailable(device, dtype)
        reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=dtype))
        fn(reflection)  # must not raise

    @pytest.mark.parametrize("fn", fns)
    def test_check_rotation_accepts_rotation_unchanged(self, fn, device, dtype):
        # A genuine rotation passes and the result is bitwise the unchecked one.
        _skip_if_dtype_unavailable(device, dtype)
        rotation = torch.tensor(_ASYMMETRIC_R, device=device, dtype=dtype)
        assert_close(fn(rotation, check_rotation=True), fn(rotation), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("fn", fns)
    def test_check_rotation_accepts_rounding_error(self, fn, device, dtype):
        # Rotations carrying only their dtype's rounding must pass.
        _skip_if_dtype_unavailable(device, dtype)
        build_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32
        generator = torch.Generator().manual_seed(0)
        axis_angle = torch.randn(64, 3, generator=generator, dtype=build_dtype) * 3
        rotation = axis_angle_to_rotation_matrix(axis_angle.to(device)).to(dtype)
        fn(rotation, check_rotation=True)  # must not raise

    @pytest.mark.parametrize("fn", fns)
    def test_check_rotation_rejects_reflection(self, fn, device, dtype):
        # A mirror is orthogonal (R @ R^T = I) but det = -1, so only the determinant test catches it.
        _skip_if_dtype_unavailable(device, dtype)
        reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=dtype))
        with pytest.raises(ValueError, match="reflection"):
            fn(reflection, check_rotation=True)

    @pytest.mark.parametrize("fn", fns)
    def test_check_rotation_rejects_non_orthogonal(self, fn, device, dtype):
        # 2 * I is exact in every dtype and has det = 8, so it fails the orthogonality test first.
        _skip_if_dtype_unavailable(device, dtype)
        scaled = 2.0 * torch.eye(3, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="not a rotation matrix"):
            fn(scaled, check_rotation=True)

    @pytest.mark.parametrize("fn", fns)
    def test_check_rotation_rejects_one_bad_matrix_in_batch(self, fn, device, dtype):
        # One improper matrix among good ones is enough to raise, at any batch rank.
        _skip_if_dtype_unavailable(device, dtype)
        good = torch.tensor(_ASYMMETRIC_R, device=device, dtype=dtype)
        bad = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=dtype))[None]
        batch = torch.cat([good, bad, good]).reshape(3, 1, 3, 3)
        with pytest.raises(ValueError, match="reflection"):
            fn(batch, check_rotation=True)


class TestHomographyNormalizationAutocast(BaseTester):
    """A caller's autocast region does not reach the chained products of the (de)normalization (#6601)."""

    # Exact: in and out of the region run the same arithmetic on one device.

    @staticmethod
    def _cases(device, dtype):
        theta = torch.tensor(0.4363)
        planar = torch.tensor([[theta.cos(), -theta.sin(), 50.0], [theta.sin(), theta.cos(), 20.0], [1e-3, 2e-3, 1.0]])
        spatial = torch.eye(4)
        spatial[:2, :2] = planar[:2, :2]
        spatial[:3, 3] = torch.tensor([3.3, -2.7, 5.1])
        planar, spatial = planar[None].to(device=device, dtype=dtype), spatial[None].to(device=device, dtype=dtype)
        size, size3d = (256, 256), (32, 32, 32)
        return {
            "normalize_homography": (normalize_homography, (planar, size, size)),
            "denormalize_homography": (denormalize_homography, (planar, size, size)),
            "normalize_homography3d": (normalize_homography3d, (spatial, size3d, size3d)),
            "denormalize_homography3d": (denormalize_homography3d, (spatial, size3d, size3d)),
        }

    _names = ("normalize_homography", "denormalize_homography", "normalize_homography3d", "denormalize_homography3d")

    @pytest.mark.parametrize("name", _names)
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_matrix_6601(self, name, autocast_dtype, device):
        # denormalize_homography of a float32 matrix was up to 0.63 off in bfloat16, and returned bfloat16.
        skip_unsupported_autocast(device, autocast_dtype)
        op, args = self._cases(device, torch.float32)[name]
        expected = op(*args)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = op(*args)
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=0, atol=0)

    @requires_torchscript
    @pytest.mark.parametrize("name", _names)
    def test_still_scriptable_6601(self, name, device, dtype):
        # TorchScript has no context managers, so a scripted call skips the autocast guard; it must keep scripting.
        op, args = self._cases(device, dtype)[name]
        self.assert_close(torch.jit.script(op)(*args), op(*args))

    @pytest.mark.applies_to(
        when=lambda p: p["optimizer_backend"] != "jit",
        reason="a scripted call keeps the caller's precision; test_still_scriptable_6601 covers TorchScript",
    )
    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("name", _names)
    def test_dynamo_in_a_region_6601(self, name, device, torch_optimizer, optimizer_backend):
        skip_unsupported_autocast(device, "bfloat16")
        if device.type == "mps":
            pytest.skip("under torch.compile on MPS, a nested autocast(enabled=False) has no effect (#6601)")
        op, args = self._cases(device, torch.float32)[name]
        compiled = torch_optimizer(lambda matrix: op(matrix, *args[1:]))
        expected = op(*args)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = compiled(args[0])
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

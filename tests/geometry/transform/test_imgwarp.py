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


import warnings

import pytest
import torch

import kornia
from kornia.core._compat import torch_version_lt
from kornia.core.exceptions import BaseError, ShapeError
from kornia.core.utils import _torch_inverse_cast

from testing.base import (
    DYNAMIC_EXPORT_UNAVAILABLE_REASON,
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamic_export_is_available,
    dynamo_is_available,
    requires_torchscript,
    torchscript_is_available,
)


def _skip_if_mps_lacks_grid_sample_backward(device):
    """Skip a warp gradient check that MPS cannot run before torch 2.14.

    ``aten::grid_sampler_2d_backward`` is unimplemented on MPS until torch 2.14, so no warp can run
    its backward pass there, empty destination or not. The forward half of the empty-warp contract
    runs on every backend in ``test_empty_destination_forward_runs_on_every_backend``.
    """
    if device.type == "mps" and torch_version_lt(2, 14, 0):
        pytest.skip("MPS lacks aten::grid_sampler_2d_backward before torch 2.14")


class DummyNNModule(torch.nn.Module):
    def __init__(self, h: int, w: int, align_corners: bool, padding_mode: str):
        super().__init__()
        self.h = h
        self.w = w

    def forward(self, x, y):
        return kornia.geometry.transform.warp_affine(x, y, dsize=(self.h, self.w), align_corners=False)


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
@pytest.mark.parametrize("dsize", [(0, 4), (3, 0), (0, 0)])
@pytest.mark.parametrize("batch", [0, 1, 2])
def test_empty_destination_forward_runs_on_every_backend(op_name, dsize, batch, device, dtype):
    """An empty destination must not hand ``grid_sample`` a zero-element operand.

    MPS asserts internally (``[srcBuf length] > 0 ... Placeholder tensor is empty!``) on any
    zero-element ``grid_sample`` argument before torch 2.14, so the empty destination is built from
    1x1 stand-ins instead. Forward-only, so it also covers MPS on older torch, where the backward
    kernel is missing for unrelated reasons.
    """
    src = torch.rand(batch, 3, 3, 4, device=device, dtype=dtype)
    rows = 2 if op_name == "warp_affine" else 3
    transform = torch.eye(3, device=device, dtype=dtype)[:rows].expand(batch, rows, 3)

    out = getattr(kornia.geometry.transform, op_name)(src, transform, dsize)

    assert out.shape == (batch, 3, *dsize)
    assert out.numel() == 0
    assert out.device.type == device.type
    assert out.dtype == dtype


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective", "remap"])
@pytest.mark.parametrize(("src_batch", "transform_batch"), [(0, 1), (1, 0), (0, 0), (2, 1), (1, 2), (2, 2)])
def test_empty_destination_matches_nonempty_batch_semantics(op_name, src_batch, transform_batch, device, dtype):
    """An empty destination broadcasts and rejects batch pairings exactly as the non-empty path.

    The three operations disagree on purpose -- ``warp_perspective`` requires equal batches,
    ``warp_affine`` expands a singleton matrix only to a non-empty source batch, and ``remap``
    expands a singleton map batch to the image batch unconditionally -- so the empty path is
    pinned against whatever the non-empty call does rather than against a hardcoded expectation.
    """
    if device.type == "mps" and 0 in (src_batch, transform_batch) and torch_version_lt(2, 14, 0):
        pytest.skip("MPS grid_sample asserts on a zero-element batch before torch 2.14")

    def run(empty: bool) -> torch.Tensor:
        src = torch.rand(src_batch, 2, 3, 4, device=device, dtype=dtype)
        if op_name == "remap":
            maps = torch.zeros(transform_batch, 0 if empty else 3, 4, device=device, dtype=dtype)
            return kornia.geometry.remap(src, maps, maps)
        rows = 2 if op_name == "warp_affine" else 3
        transform = torch.eye(3, device=device, dtype=dtype)[:rows].expand(transform_batch, rows, 3)
        return getattr(kornia.geometry.transform, op_name)(src, transform, (0, 4) if empty else (3, 4))

    try:
        expected_batch = run(empty=False).shape[0]
    except RuntimeError:
        with pytest.raises(RuntimeError):
            run(empty=True)
        return

    assert run(empty=True).shape[0] == expected_batch


def test_empty_destination_samples_a_constant_1x1_stand_in(device, dtype, monkeypatch):
    """The sampled stand-in stays 1x1 however large the non-zero side of the destination is.

    The empty result discards whatever was sampled, so materializing ``dsize``-many samples would
    make an empty warp cost more than a real one -- unbounded, for a result with no elements.
    """
    sampled_grids = []
    real_grid_sample = torch.nn.functional.grid_sample

    def spy(input, grid, **kwargs):
        sampled_grids.append(tuple(grid.shape))
        return real_grid_sample(input, grid, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "grid_sample", spy)
    src = torch.rand(1, 3, 8, 8, device=device, dtype=dtype)
    transform = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0)

    out = kornia.geometry.transform.warp_affine(src, transform, (0, 2_000_000))

    assert out.shape == (1, 3, 0, 2_000_000)
    assert sampled_grids
    assert all(shape == (1, 1, 1, 2) for shape in sampled_grids)


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
@pytest.mark.parametrize("dsize", [(0, 4), (3, 0)])
@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("padding_mode", ["zeros", "fill"])
def test_empty_destination_is_autograd_connected(op_name, dsize, align_corners, padding_mode, device, dtype):
    _skip_if_mps_lacks_grid_sample_backward(device)
    src = torch.rand(1, 3, 3, 4, device=device, dtype=dtype, requires_grad=True)
    if op_name == "warp_affine":
        transform = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).requires_grad_()
    else:
        transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).requires_grad_()
    op = getattr(kornia.geometry.transform, op_name)

    out = op(
        src,
        transform,
        dsize,
        padding_mode=padding_mode,
        align_corners=align_corners,
        fill_value=torch.tensor([0.1, 0.2, 0.3], device=device, dtype=dtype),
    )

    assert out.shape == (1, 3, *dsize)
    assert out.numel() == 0
    out.sum().backward()
    assert src.grad is not None
    assert torch.count_nonzero(src.grad) == 0
    assert transform.grad is not None
    assert torch.count_nonzero(transform.grad) == 0


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
def test_empty_source_policy(op_name, device, dtype):
    _skip_if_mps_lacks_grid_sample_backward(device)
    src = torch.empty(1, 3, 0, 4, device=device, dtype=dtype, requires_grad=True)
    if op_name == "warp_affine":
        transform = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).requires_grad_()
    else:
        transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).requires_grad_()
    op = getattr(kornia.geometry.transform, op_name)

    empty = op(src, transform, (0, 4))
    assert empty.shape == (1, 3, 0, 4)
    empty.sum().backward()
    assert src.grad is not None
    assert transform.grad is not None

    with pytest.raises(ValueError, match="must be positive"):
        op(src, transform, (3, 4))


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
def test_empty_destination_zero_channel_default_fill(op_name, device, dtype):
    # An empty destination samples a one-channel stand-in, so the default fill must be built for the stand-in,
    # not as one zero per source channel (#6021).
    src = torch.rand(2, 0, 3, 4, device=device, dtype=dtype)
    rows = 2 if op_name == "warp_affine" else 3
    transform = torch.eye(rows, 3, device=device, dtype=dtype).expand(2, -1, -1)

    out = getattr(kornia.geometry.transform, op_name)(src, transform, (0, 4), padding_mode="fill")

    assert out.shape == (2, 0, 0, 4)


def _output_dtype_or_none(call):
    """Return the output dtype of ``call``, or ``None`` when it rejects its inputs."""
    try:
        return call().dtype
    except Exception:
        return None


@pytest.mark.applies_to(devices=("cpu", "cuda"), reason="MPS does not support float64")
@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
@pytest.mark.parametrize("src_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("matrix_dtype", [torch.float32, torch.float64, torch.int64])
def test_empty_destination_follows_nonempty_dtype_policy(op_name, src_dtype, matrix_dtype, device):
    op = getattr(kornia.geometry.transform, op_name)
    rows = 2 if op_name == "warp_affine" else 3
    src = torch.zeros(1, 3, 3, 4, device=device, dtype=src_dtype)
    matrix = torch.eye(3, device=device)[:rows].to(matrix_dtype).unsqueeze(0)

    # An empty ``dsize`` must accept exactly the matrix dtypes the non-empty pipeline accepts:
    # a matrix that promotes into ``src.dtype`` samples fine, one that narrows it or is integral
    # (``normalize_homography`` scales it by floating factors) fails on both paths.
    empty_dtype = _output_dtype_or_none(lambda: op(src, matrix, (0, 4)))
    assert empty_dtype == _output_dtype_or_none(lambda: op(src, matrix, (1, 4)))
    if src_dtype == matrix_dtype:
        # Guards the paired assertion above against passing vacuously on two failures.
        assert empty_dtype == src_dtype
        assert op(src, matrix, (0, 4)).shape == (1, 3, 0, 4)


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
def test_empty_destination_blames_an_integral_src_by_name(op_name, device):
    """``grid_sample`` rejects an integral image on both paths; the message must name ``src``.

    Scoped away from MPS, whose ``grid_sample`` accepts an integral image and samples it back into
    ``int64`` instead of rejecting it, so the non-empty half of the pairing does not hold there.
    """
    if device.type == "mps":
        pytest.skip("MPS grid_sample accepts an integral image instead of rejecting it")
    op = getattr(kornia.geometry.transform, op_name)
    rows = 2 if op_name == "warp_affine" else 3
    src = torch.zeros(1, 3, 3, 4, device=device, dtype=torch.int64)
    matrix = torch.eye(3, device=device)[:rows].unsqueeze(0)

    # Both paths must reject it with the same exception type. ``grid_sample`` raises
    # ``NotImplementedError`` on newer torch and ``RuntimeError`` on older ones, so pin the
    # parity rather than a fixed class: catch whatever the full path raises, then require the
    # empty path to raise something the same ``except`` clause would catch.
    with pytest.raises(RuntimeError) as full:
        op(src, matrix, (1, 4))
    with pytest.raises(type(full.value), match="floating point src"):
        op(src, matrix, (0, 4))


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
def test_negative_destination_raises(op_name, device, dtype):
    src = torch.rand(1, 3, 3, 4, device=device, dtype=dtype)
    transform = (
        torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0)
        if op_name == "warp_affine"
        else torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    )
    with pytest.raises(ValueError, match="must be non-negative"):
        getattr(kornia.geometry.transform, op_name)(src, transform, (-1, 4))


@pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
def test_empty_destination_keeps_grid_sample_validation(op_name, device, dtype):
    src = torch.rand(2, 3, 3, 4, device=device, dtype=dtype)
    matrix_size = (2, 3) if op_name == "warp_affine" else (3, 3)
    transform = torch.eye(*matrix_size, device=device, dtype=dtype).repeat(3, 1, 1)
    op = getattr(kornia.geometry.transform, op_name)

    with pytest.raises(RuntimeError, match="same batch size"):
        op(src, transform, (0, 4))
    with pytest.raises(ValueError, match="expected mode"):
        op(src[:1], transform[:1], (0, 4), mode="invalid")
    with pytest.raises(ValueError, match="expected padding_mode"):
        op(src[:1], transform[:1], (0, 4), padding_mode="invalid")
    if device.type == "cpu":
        # The dtype policy mirrors the non-empty path: a transform that promotes into
        # ``src.dtype`` is accepted, one that would narrow it is not.
        narrow_src, wide_transform = src[:1].to(torch.float32), transform[:1].to(torch.float64)
        with pytest.raises(RuntimeError):
            op(narrow_src, wide_transform, (0, 4))
        with pytest.raises(RuntimeError):
            op(narrow_src, wide_transform, (1, 4))

        wide_src, narrow_transform = src[:1].to(torch.float64), transform[:1].to(torch.float32)
        empty_out = op(wide_src, narrow_transform, (0, 4))
        assert empty_out.shape == (1, 3, 0, 4)
        assert empty_out.dtype == op(wide_src, narrow_transform, (1, 4)).dtype == torch.float64

    if op_name == "warp_affine":
        with pytest.raises(ValueError, match="Bx2x3"):
            op(src[:1], torch.eye(4, device=device, dtype=dtype).unsqueeze(0), (0, 4))


@pytest.mark.parametrize("normalized_homography", [True, False])
def test_homography_warp_negative_destination_raises(normalized_homography, device, dtype):
    src = torch.rand(1, 3, 3, 4, device=device, dtype=dtype)
    transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    with pytest.raises(ValueError, match="must be non-negative"):
        kornia.geometry.transform.homography_warp(src, transform, (-1, 4), normalized_homography=normalized_homography)


class TestGetPerspectiveTransform(BaseTester):
    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_smoke(self, device, dtype, batch_size):
        points_src = torch.rand(batch_size, 4, 2, device=device, dtype=dtype)
        points_dst = torch.rand(batch_size, 4, 2, device=device, dtype=dtype)

        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        assert dst_trans_src.shape == (batch_size, 3, 3)

    def test_crop_src_dst_type_mismatch(self, device, dtype):
        # generate input data
        src_h, src_w = 3, 3
        dst_h, dst_w = 3, 3

        # [x, y] origin
        # top-left, top-right, bottom-right, bottom-left
        points_src = torch.tensor(
            [[[0, 0], [0, src_w - 1], [src_h - 1, src_w - 1], [src_h - 1, 0]]], device=device, dtype=torch.int64
        )

        # [x, y] destination
        # top-left, top-right, bottom-right, bottom-left
        points_dst = torch.tensor(
            [[[0, 0], [0, dst_w - 1], [dst_h - 1, dst_w - 1], [dst_h - 1, 0]]], device=device, dtype=dtype
        )

        # compute transformation between points
        with pytest.raises(BaseError):
            _ = kornia.geometry.get_perspective_transform(points_src, points_dst)

    def test_back_and_forth(self, device, dtype):
        # generate input data
        h_max, w_max = 64, 32  # height, width
        h = h_max * torch.rand(1, device=device, dtype=dtype)
        w = w_max * torch.rand(1, device=device, dtype=dtype)

        norm = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points_src = torch.zeros_like(norm, device=device, dtype=dtype)
        points_src[:, 1, 0] = h
        points_src[:, 2, 1] = w
        points_src[:, 3, 0] = h
        points_src[:, 3, 1] = w
        points_dst = points_src + norm

        # compute transform from source to target
        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)
        points_dst_hat = kornia.geometry.transform_points(dst_trans_src, points_src)
        if dtype in (torch.float16, torch.bfloat16):
            # The solved matrix comes back rounded to the half dtype (eps / 2 per entry), and mapping a point sums three
            # such products and divides: about 2 eps of the coordinate, which reaches 64 px, i.e. 1 ULP of 64 = 0.5 px
            # in bfloat16. A wrong homography misses by whole pixels.
            self.assert_close(points_dst, points_dst_hat, rtol=2 * torch.finfo(dtype).eps, atol=torch.finfo(dtype).eps)
        else:
            self.assert_close(points_dst, points_dst_hat)

    def test_hflip(self, device, dtype):
        points_src = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)

        points_dst = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], device=device, dtype=dtype)

        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        point_left = torch.tensor([[[0.0, 0.0]]], device=device, dtype=dtype)
        point_right = torch.tensor([[[1.0, 0.0]]], device=device, dtype=dtype)

        self.assert_close(kornia.geometry.transform_points(dst_trans_src, point_left), point_right)

    def test_integer_points_6396(self, device):
        points_src = torch.tensor([[[0, 0], [10, 0], [10, 10], [0, 10]]], device=device)
        points_dst = torch.tensor([[[1, 2], [12, 1], [11, 13], [0, 9]]], device=device)

        out = kornia.geometry.get_perspective_transform(points_src, points_dst)
        expected = kornia.geometry.get_perspective_transform(points_src.to(out.dtype), points_dst.to(out.dtype))

        assert out.dtype == torch.get_default_dtype()
        self.assert_close(out, expected)

    def test_dynamo(self, device, dtype, torch_optimizer):
        points_src = torch.rand(1, 4, 2, device=device, dtype=dtype)
        points_dst = torch.rand(1, 4, 2, device=device, dtype=dtype)

        op = kornia.geometry.get_perspective_transform
        op_optimized = torch_optimizer(op)

        self.assert_close(op(points_src, points_dst), op_optimized(points_src, points_dst))

    @pytest.mark.skipif(torch_version_lt(1, 11, 0), reason="backward for LSTSQ not supported in pytorch < 1.11.0")
    def test_gradcheck(self, device):
        # compute gradient check
        points_src = torch.rand(1, 4, 2, device=device, dtype=torch.float64, requires_grad=True)
        points_dst = torch.rand(1, 4, 2, device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(kornia.geometry.get_perspective_transform, (points_src, points_dst))

    # The first pair's homography is [[0, 0, 3], [0, 3, 0], [3, 0, 0]] / 8: it sends the source origin to infinity, so
    # its bottom-right entry is zero. The second pair is an ordinary homography, scaled to M[2, 2] = 1 as before.
    _zero_h22_src = [[[1.0, 0.0], [2.0, 0.0], [2.0, 2.0], [1.0, 2.0]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]
    _zero_h22_dst = [[[1.0, 0.0], [0.5, 0.0], [0.5, 1.0], [1.0, 2.0]], [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 2.0]]]

    def test_zero_bottom_right_entry_6435(self, device, dtype):
        points_src = torch.tensor(self._zero_h22_src, device=device, dtype=dtype)
        points_dst = torch.tensor(self._zero_h22_dst, device=device, dtype=dtype)

        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        assert dst_trans_src.isfinite().all()
        expected = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], device=device, dtype=dtype)
        self.assert_close(dst_trans_src[0], expected)
        self.assert_close(dst_trans_src[1, 2, 2], torch.tensor(1.0, device=device, dtype=dtype))
        self.assert_close(kornia.geometry.transform_points(dst_trans_src, points_src), points_dst)

    @pytest.mark.parametrize("shift", [2**-16, 2**-20])
    def test_near_zero_bottom_right_entry_fits_the_dtype_6435(self, device, dtype, shift):
        # Moving one destination point of the zero-entry pair by `shift` makes M[2, 2] tiny but not zero. Its
        # M[2, 2] = 1 form has entries of about 1 / shift, beyond float16's 65504, so float16 falls back to the
        # geometric-mean scale; every dtype returns a finite matrix that maps the points.
        points_src = torch.tensor(self._zero_h22_src[:1], device=device, dtype=dtype)
        points_dst = torch.tensor(self._zero_h22_dst[:1], device=device, dtype=dtype)
        points_dst[0, 0, 1] = shift

        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        assert dst_trans_src.isfinite().all()
        mapped = kornia.geometry.transform_points(dst_trans_src.cpu().double(), points_src.cpu().double())
        self.assert_close(mapped.to(dtype), points_dst.cpu())

    def test_zero_bottom_right_entry_rounding_residue_6435(self, device, dtype):
        # The same homography as the first zero-entry pair, from another source quadrilateral: rounding leaves a small
        # residue in the computed M[2, 2] instead of an exact zero. The M[2, 2] = 1 form of that residue is finite, so
        # it is kept, with large entries, and it still maps the points.
        points_src = torch.tensor([[[1.0, 0.5], [2.0, 0.25], [2.5, 2.0], [1.0, 2.0]]], device=device, dtype=dtype)
        points_dst = torch.tensor([[[1.0, 0.5], [0.5, 0.125], [0.4, 0.8], [1.0, 2.0]]], device=device, dtype=dtype)

        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        assert dst_trans_src.isfinite().all()
        self.assert_close(dst_trans_src[0, 2, 2], torch.tensor(1.0, device=device, dtype=dtype))
        mapped = kornia.geometry.transform_points(dst_trans_src.cpu().double(), points_src.cpu().double())
        self.assert_close(mapped.to(dtype), points_dst.cpu())

    @pytest.mark.parametrize("ratio", [1e5, 1e8, 1e9])
    def test_overflowing_form_keeps_small_coefficients_6435(self, device, dtype, ratio):
        # A rectangle stretched along x by `ratio` has M = diag(ratio, 1, 1). In float16 that M[2, 2] = 1 form
        # overflows, and scaling its largest entry to 1 would flush the 1s to zero, leaving a matrix that maps nothing.
        width = ratio**0.5
        points_src = torch.tensor(
            [[[0.0, 0.0], [1 / width, 0.0], [1 / width, 1.0], [0.0, 1.0]]], device=device, dtype=dtype
        )
        points_dst = torch.tensor([[[0.0, 0.0], [width, 0.0], [width, 1.0], [0.0, 1.0]]], device=device, dtype=dtype)

        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        assert dst_trans_src.isfinite().all()
        mapped = kornia.geometry.transform_points(dst_trans_src.cpu().double(), points_src.cpu().double())
        self.assert_close(mapped.to(dtype), points_dst.cpu())

    def test_zero_bottom_right_entry_grad_6435(self, device, dtype):
        # Scaling jumps from the geometric mean to M[2, 2] as soon as M[2, 2] leaves zero, so the gradient is one-sided
        # and gradcheck does not apply here; it must be finite, where dividing by zero made it NaN.
        points_src = torch.tensor(self._zero_h22_src, device=device, dtype=dtype, requires_grad=True)
        points_dst = torch.tensor(self._zero_h22_dst, device=device, dtype=dtype, requires_grad=True)

        kornia.geometry.get_perspective_transform(points_src, points_dst).sum().backward()

        assert points_src.grad.isfinite().all()
        assert points_dst.grad.isfinite().all()

    @pytest.mark.parametrize("shift", [0.0, 2**-16])
    def test_zero_bottom_right_entry_dynamo_6435(self, device, dtype, torch_optimizer, shift):
        # A compiled call must take the same fallback as eager; inductor keeps a fused cast to float16 in float32, so a
        # finiteness test that casts the M[2, 2] = 1 form to the output dtype would not see its overflow there.
        points_src = torch.tensor(self._zero_h22_src, device=device, dtype=dtype)
        points_dst = torch.tensor(self._zero_h22_dst, device=device, dtype=dtype)
        points_dst[0, 0, 1] = shift

        op = kornia.geometry.get_perspective_transform
        op_optimized = torch_optimizer(op)

        expected = op(points_src, points_dst)
        assert expected.isfinite().all()
        self.assert_close(op_optimized(points_src, points_dst), expected)

    @requires_torchscript
    def test_zero_bottom_right_entry_jit_6435(self, device, dtype):
        points_src = torch.tensor(self._zero_h22_src, device=device, dtype=dtype)
        points_dst = torch.tensor(self._zero_h22_dst, device=device, dtype=dtype)

        op = kornia.geometry.get_perspective_transform
        op_script = torch.jit.script(op)

        self.assert_close(op_script(points_src, points_dst), op(points_src, points_dst))


class TestRotationMatrix2d(BaseTester):
    @pytest.mark.applies_to(
        when=lambda p: not ((p["device_name"] == "mps") and (p["dtype_name"] == "float64")),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("argument", ["center", "angle", "scale"])
    def test_dtype_mismatch_message_5662(self, argument, device, dtype):
        inputs = {
            "center": torch.zeros(1, 2, device=device, dtype=dtype),
            "angle": torch.zeros(1, device=device, dtype=dtype),
            "scale": torch.ones(1, 2, device=device, dtype=dtype),
        }
        other_dtype = torch.float32 if dtype != torch.float32 else torch.float16
        inputs[argument] = inputs[argument].to(dtype=other_dtype)

        with pytest.raises(ValueError, match="Inputs must have same dtype") as exc:
            kornia.geometry.get_rotation_matrix2d(**inputs)
        for name, value in inputs.items():
            assert f"{name} {value.dtype}" in str(exc.value)

    @pytest.mark.applies_to(
        when=lambda p: not ((p["device_name"] == "mps") and (p["dtype_name"] == "float64")),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("argument", ["center", "angle", "scale"])
    def test_device_mismatch_message_5662(self, argument, device, dtype):
        inputs = {
            "center": torch.zeros(1, 2, device=device, dtype=dtype),
            "angle": torch.zeros(1, device=device, dtype=dtype),
            "scale": torch.ones(1, 2, device=device, dtype=dtype),
        }
        # Meta tensors exercise the CPU device guard without requiring an accelerator.
        other_device = torch.device("meta") if device.type == "cpu" else torch.device("cpu")
        inputs[argument] = inputs[argument].to(device=other_device)

        with pytest.raises(ValueError, match="Inputs must have same device") as exc:
            kornia.geometry.get_rotation_matrix2d(**inputs)
        for name, value in inputs.items():
            assert f"{name} {value.device}" in str(exc.value)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_90deg_rotation(self, batch_size, device, dtype):
        # generate input data
        center_base = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        angle_base = torch.ones(batch_size, device=device, dtype=dtype)
        scale_base = torch.ones(batch_size, 2, device=device, dtype=dtype)

        # 90 deg rotation
        center = center_base
        angle = 90.0 * angle_base
        scale = scale_base
        M = kornia.geometry.get_rotation_matrix2d(center, angle, scale)

        for i in range(batch_size):
            self.assert_close(M[i, 0, 0].item(), 0.0, rtol=1e-4, atol=1e-4)
            self.assert_close(M[i, 0, 1].item(), 1.0, rtol=1e-4, atol=1e-4)
            self.assert_close(M[i, 1, 0].item(), -1.0, rtol=1e-4, atol=1e-4)
            self.assert_close(M[i, 1, 1].item(), 0.0, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_rotation_90deg_and_scale(self, batch_size, device, dtype):
        # generate input data
        center_base = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        angle_base = torch.ones(batch_size, device=device, dtype=dtype)
        scale_base = torch.ones(batch_size, 2, device=device, dtype=dtype)

        # 90 deg rotation + 2x scale
        center = center_base
        angle = 90.0 * angle_base
        scale = 2.0 * scale_base
        M = kornia.geometry.get_rotation_matrix2d(center, angle, scale)

        for i in range(batch_size):
            self.assert_close(M[i, 0, 0].item(), 0.0, rtol=1e-4, atol=1e-4)
            self.assert_close(M[i, 0, 1].item(), 2.0, rtol=1e-4, atol=1e-4)
            self.assert_close(M[i, 1, 0].item(), -2.0, rtol=1e-4, atol=1e-4)
            self.assert_close(M[i, 1, 1].item(), 0.0, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_rotation_45deg(self, batch_size, device, dtype):
        # generate input data
        center_base = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        angle_base = torch.ones(batch_size, device=device, dtype=dtype)
        scale_base = torch.ones(batch_size, 2, device=device, dtype=dtype)

        # 45 deg rotation
        center = center_base
        angle = 45.0 * angle_base
        scale = scale_base

        M = kornia.geometry.get_rotation_matrix2d(center, angle, scale)

        for i in range(batch_size):
            self.assert_close(M[i, 0, 0].item(), 0.7071)
            self.assert_close(M[i, 0, 1].item(), 0.7071)
            self.assert_close(M[i, 1, 0].item(), -0.7071)
            self.assert_close(M[i, 1, 1].item(), 0.7071)

    @pytest.mark.parametrize("batch_size", [1])
    def test_gradcheck(self, batch_size, device):
        dtype = torch.float64
        # generate input data
        center_base = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        angle_base = torch.ones(batch_size, device=device, dtype=dtype)
        scale_base = torch.ones(batch_size, 2, device=device, dtype=dtype)

        # 45 deg rotation
        center = center_base
        angle = 45.0 * angle_base
        scale = scale_base

        # evaluate function gradient
        self.gradcheck(kornia.geometry.get_rotation_matrix2d, (center, angle, scale))

    def test_convention_center_xy_order(self, device, dtype):
        # get_rotation_matrix2d's center is (x, y): using an asymmetric center (cx=3, cy=1) with 90deg
        # rotation and unit scale numerically distinguishes x-first from y-first ordering, since
        # swapping cx/cy would flip the sign/magnitude of M[..., 0, 2] and M[..., 1, 2]. Every entry is exact in
        # float16 and bfloat16 too, whose rotation is computed in float32 and rounded once.
        # Snippet used to generate expected:
        # center = torch.tensor([[3.0, 1.0]])
        # angle = torch.tensor([90.0])
        # scale = torch.tensor([[1.0, 1.0]])
        # expected = kornia.geometry.get_rotation_matrix2d(center, angle, scale)
        center = torch.tensor([[3.0, 1.0]], device=device, dtype=dtype)
        angle = torch.tensor([90.0], device=device, dtype=dtype)
        scale = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        M = kornia.geometry.get_rotation_matrix2d(center, angle, scale)
        expected = torch.tensor([[[0.0, 1.0, 2.0], [-1.0, 0.0, 4.0]]], device=device, dtype=dtype)
        self.assert_close(M, expected, atol=1e-4, rtol=1e-4)


class TestWarpAffine(BaseTester):
    def test_onnx_dynamic_batches(self, tmp_path):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        class Wrapper(torch.nn.Module):
            def forward(self, image, matrix):
                return kornia.geometry.warp_affine(image, matrix, (5, 7))

        model = Wrapper().eval()
        image = torch.rand(1, 2, 5, 7)
        matrix = torch.eye(2, 3)[None]
        path = tmp_path / "warp_affine.onnx"
        torch.onnx.export(
            model,
            (image, matrix),
            path,
            input_names=["image", "matrix"],
            output_names=["warped"],
            dynamic_axes={"image": {0: "batch"}, "matrix": {0: "transforms"}, "warped": {0: "batch"}},
            opset_version=20,
            dynamo=False,
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for src_batch, transform_batch in [(1, 1), (4, 1), (4, 4)]:
            batch_image = image.expand(src_batch, -1, -1, -1)
            batch_matrix = matrix.expand(transform_batch, -1, -1)
            actual = session.run(None, {"image": batch_image.numpy(), "matrix": batch_matrix.numpy()})[0]
            self.assert_close(torch.from_numpy(actual), model(batch_image, batch_matrix))

    @pytest.mark.parametrize("src_batch,transform_batch", [(0, 1), (1, 0), (0, 0), (1, 1), (4, 1), (4, 4), (1, 4)])
    def test_trace_preserves_batch_semantics(self, src_batch, transform_batch, device, dtype):
        if device.type == "mps" and 0 in (src_batch, transform_batch) and torch_version_lt(2, 14, 0):
            pytest.skip("MPS grid_sample asserts on a zero-element batch before torch 2.14")

        def warp(image, matrix):
            return kornia.geometry.warp_affine(image, matrix, (5, 7))

        image = torch.rand(1, 2, 5, 7, device=device, dtype=dtype)
        matrix = torch.eye(2, 3, device=device, dtype=dtype)[None]
        traced = torch.jit.trace(warp, (image, matrix), check_trace=False) if torchscript_is_available() else None
        image = image.expand(src_batch, -1, -1, -1)
        matrix = matrix.expand(transform_batch, -1, -1)
        if src_batch == transform_batch or (src_batch > 0 and transform_batch == 1):
            expected = warp(image, matrix)
            self.assert_close(expected, image)  # an identity warp, one output per image
            if traced is not None:
                self.assert_close(traced(image, matrix), expected)
        else:
            with pytest.raises(RuntimeError):
                warp(image, matrix)
            if traced is not None:
                with pytest.raises(RuntimeError):
                    traced(image, matrix)

    def test_smoke(self, device, dtype):
        batch_size, channels, height, width = 1, 2, 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]  # 1x2x3
        img_b = torch.rand(batch_size, channels, height, width, device=device, dtype=dtype)
        img_a = kornia.geometry.warp_affine(img_b, aff_ab, (height, width))
        self.assert_close(img_b, img_a)

    @pytest.mark.parametrize("dsize", [(1, 4), (3, 1)])
    def test_singleton_identity_agrees_with_perspective(self, dsize, device, dtype):
        src = torch.arange(12.0, device=device, dtype=dtype).reshape(1, 1, 3, 4)
        affine = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0)
        perspective = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)

        actual = kornia.geometry.warp_affine(src, affine, dsize, align_corners=True)
        expected = kornia.geometry.warp_perspective(src, perspective, dsize, align_corners=True)
        literal = (
            torch.tensor([[[[0.0, 1.0, 2.0, 3.0]]]], device=device, dtype=dtype)
            if dsize[0] == 1
            else torch.tensor([[[[0.0], [4.0], [8.0]]]], device=device, dtype=dtype)
        )

        self.assert_close(actual, expected)
        self.assert_close(actual, literal)

    @requires_torchscript
    @pytest.mark.parametrize("dsize", [(1, 4), (3, 1)])
    def test_singleton_identity_survives_tracing(self, dsize, device, dtype):
        src = torch.arange(12.0, device=device, dtype=dtype).reshape(1, 1, 3, 4)
        affine = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0)
        expected = kornia.geometry.warp_affine(src, affine, dsize, align_corners=True)

        class SingletonWarp(torch.nn.Module):
            def forward(self, image, transform):
                return kornia.geometry.warp_affine(image, transform, dsize, align_corners=True)

        with pytest.warns(UserWarning, match="unit-size grids"):
            traced = torch.jit.trace(SingletonWarp(), (src, affine), check_trace=False)
        self.assert_close(traced(src, affine), expected)

    @pytest.mark.parametrize("batch_shape", [[1, 3, 2, 5], [2, 4, 3, 4], [3, 5, 6, 2]])
    @pytest.mark.parametrize("out_shape", [[2, 5], [3, 4], [6, 2]])
    def test_cardinality(self, device, dtype, batch_shape, out_shape):
        batch_size, channels, height, width = batch_shape
        h_out, w_out = out_shape
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype).repeat(batch_size, 1, 1)  # Bx2x3
        img_b = torch.rand(batch_size, channels, height, width, device=device, dtype=dtype)
        img_a = kornia.geometry.warp_affine(img_b, aff_ab, (h_out, w_out))
        assert img_a.shape == (batch_size, channels, h_out, w_out)

    def test_exception(self, device, dtype):
        img = torch.rand(1, 2, 3, 4, device=device, dtype=dtype)
        aff = torch.eye(2, 3, device=device, dtype=dtype)[None]
        size = (4, 5)

        with pytest.raises(TypeError):
            assert kornia.geometry.warp_affine(0.0, aff, size)

        with pytest.raises(TypeError):
            assert kornia.geometry.warp_affine(img, 0.0, size)

        img = torch.rand(2, 3, 4, device=device, dtype=dtype)
        with pytest.raises(ValueError):
            assert kornia.geometry.warp_affine(img, aff, size)

        # Keep the image valid so this case reaches the matrix-shape guard.
        img = torch.rand(1, 2, 3, 4, device=device, dtype=dtype)
        aff = torch.eye(2, 2, device=device, dtype=dtype)[None]
        with pytest.raises(ValueError, match="Input M"):
            assert kornia.geometry.warp_affine(img, aff, size)

    def test_translation(self, device, dtype):
        offset = 1.0
        h, w = 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]
        aff_ab[..., -1] += offset

        img_b = torch.arange(float(h * w), device=device, dtype=dtype).view(1, 1, h, w)

        expected = torch.zeros_like(img_b)
        expected[..., 1:, 1:] = img_b[..., :2, :3]

        # Same as opencv: cv2.warpAffine(kornia.tensor_to_image(img_b), aff_ab[0].numpy(), (w, h))
        img_a = kornia.geometry.warp_affine(img_b, aff_ab, (h, w))
        self.assert_close(img_a, expected)

    @pytest.mark.parametrize("align_corners", [True, False])
    def test_translation_align_corners(self, align_corners, device, dtype):
        # A whole-pixel translation must shift by exactly that many pixels under either
        # align_corners convention: M is a pixel-space transform, so align_corners selects only
        # how the sampling grid is normalized for grid_sample, never the geometry (#3904).
        offset = 1.0
        h, w = 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]
        aff_ab[..., -1] += offset

        img_b = torch.arange(float(h * w), device=device, dtype=dtype).view(1, 1, h, w)

        expected = torch.zeros_like(img_b)
        expected[..., 1:, 1:] = img_b[..., :2, :3]

        img_a = kornia.geometry.warp_affine(img_b, aff_ab, (h, w), align_corners=align_corners)
        # No explicit tolerance: BaseTester's dtype-aware defaults are what makes this run at
        # float16/bfloat16. Normalizing pixel coordinates into [-1, 1] only lands on pixel centres
        # exactly when the scale is a power of two, so at half precision one convention or the other
        # drifts depending on the size, and the sibling True-only pins are already half-precision
        # manifest entries for that reason.
        self.assert_close(img_a, expected)

    def test_rotation_inverse(self, device, dtype):
        h, w = 4, 4
        img_b = torch.rand(1, 1, h, w, device=device, dtype=dtype)

        # create rotation matrix of 90deg (anti-clockwise)
        center = torch.tensor([[w - 1, h - 1]], device=device, dtype=dtype) / 2
        scale = torch.ones((1, 2), device=device, dtype=dtype)
        angle = 90.0 * torch.ones(1, device=device, dtype=dtype)
        aff_ab_2x3 = kornia.geometry.get_rotation_matrix2d(center, angle, scale)
        # Same as opencv: cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2), 90., 1.)

        # warp the tensor
        # Same as opencv: cv2.warpAffine(kornia.tensor_to_image(img_b), aff_ab[0].numpy(), (w, h))
        img_a = kornia.geometry.warp_affine(img_b, aff_ab_2x3, (h, w))

        # invert the transform
        aff_ab_3x3 = kornia.geometry.conversions.convert_affinematrix_to_homography(aff_ab_2x3)
        aff_ba_2x3 = _torch_inverse_cast(aff_ab_3x3)[..., :2, :]
        img_b_hat = kornia.geometry.warp_affine(img_a, aff_ba_2x3, (h, w))
        self.assert_close(img_b_hat, img_b, atol=1e-3, rtol=1e-3)

    def test_dynamo(self, device, dtype, torch_optimizer):
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]
        img = torch.rand(1, 2, 3, 4, device=device, dtype=dtype)
        args = (img, aff_ab, (4, 5))
        op = kornia.geometry.warp_affine
        op_optimized = torch_optimizer(op)
        self.assert_close(op(*args), op_optimized(*args))

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 1, 2, 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=torch.float64)[None] + 1e-6  # 1x2x3
        img_b = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        self.gradcheck(kornia.geometry.warp_affine, (img_b, aff_ab, (height, width)))

    def test_fill_padding_translation(self, device, dtype):
        offset = 1.0
        h, w = 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]
        aff_ab[..., -1] += offset

        img_b = torch.arange(float(3 * h * w), device=device, dtype=dtype).view(1, 3, h, w)

        # normally fill_value will also be converted to the right device and type in warp_affine
        fill_value = torch.tensor([0.5, 0.2, 0.1], device=device, dtype=dtype)

        img_a = kornia.geometry.warp_affine(img_b, aff_ab, (h, w), padding_mode="fill", fill_value=fill_value)
        top_row_mean = img_a[..., :1, :].mean(dim=[0, 2, 3])
        first_col_mean = img_a[..., :1].mean(dim=[0, 2, 3])
        self.assert_close(top_row_mean, fill_value)
        self.assert_close(first_col_mean, fill_value)

    @pytest.mark.parametrize("num_channels", [1, 3, 5])
    def test_fill_padding_channels(self, device, dtype, num_channels):
        offset = 1.0
        h, w = 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]
        aff_ab[..., -1] += offset

        img_b = torch.arange(float(num_channels * h * w), device=device, dtype=dtype).view(1, num_channels, h, w)

        fill_value = torch.zeros(num_channels, device=device, dtype=dtype)

        img_a = kornia.geometry.warp_affine(img_b, aff_ab, (h, w), padding_mode="fill", fill_value=fill_value)

        self.assert_close(img_a[:, :, :1, :1].squeeze(), fill_value.squeeze())

    @requires_torchscript
    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize("padding_mode", ["zeros", "fill"])
    def test_jit_script(self, device, dtype, align_corners, padding_mode):
        offset = 1.0
        h, w = 3, 4
        aff_ab = torch.eye(2, 3, device=device, dtype=dtype)[None]
        aff_ab[..., -1] += offset

        img_b = torch.arange(float(3 * h * w), device=device, dtype=dtype).view(1, 3, h, w)
        net = DummyNNModule(3, 4, align_corners, padding_mode)
        script_net = torch.jit.script(net)

        assert isinstance(script_net, torch.jit.ScriptModule)
        self.assert_close(script_net(img_b, aff_ab), net(img_b, aff_ab))


class TestWarpPerspective(BaseTester):
    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="these scales test the float32/float64 arithmetic range"
    )
    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("scale", [1e-15, -1e-15, 1e15, -1e15])
    def test_projective_scale_invariance(self, device, dtype, align_corners, scale):
        _skip_if_mps_lacks_grid_sample_backward(device)
        if dtype == torch.float64:
            scale = (1e-110 if abs(scale) < 1 else 1e110) * (1 if scale > 0 else -1)
        image = torch.arange(36, device=device, dtype=dtype).reshape(1, 1, 6, 6) / 36
        matrix = torch.tensor([[[1.0, 0.1, 0.3], [0.05, 1.0, 0.2], [0.01, 0.02, 1.0]]], device=device, dtype=dtype)
        reference_matrix = matrix.clone().requires_grad_()
        scaled_matrix = (matrix * scale).requires_grad_()

        reference = kornia.geometry.warp_perspective(image, reference_matrix, (5, 7), align_corners=align_corners)
        actual = kornia.geometry.warp_perspective(image, scaled_matrix, (5, 7), align_corners=align_corners)
        reference_grad = torch.autograd.grad(reference.square().sum(), reference_matrix)[0]
        actual_grad = torch.autograd.grad(actual.square().sum(), scaled_matrix)[0]

        assert torch.isfinite(actual).all()
        assert torch.isfinite(actual_grad).all()
        self.assert_close(actual, reference)
        # H and s*H describe the same projective map: dL/d(s*H) = (dL/dH)/s.
        self.assert_close(actual_grad * scale, reference_grad)

    @requires_torchscript
    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="these scales test the float32/float64 arithmetic range"
    )
    @pytest.mark.parametrize("align_corners", [False, True])
    def test_projective_scale_invariance_under_trace(self, device, dtype, align_corners):
        image = torch.arange(36, device=device, dtype=dtype).reshape(1, 1, 6, 6) / 36
        # A zero bottom-right entry is valid: scale normalization must use the whole matrix.
        matrix = torch.tensor([[[1.0, 0.1, 0.3], [0.05, 1.0, 0.2], [0.3, 0.2, 0.0]]], device=device, dtype=dtype)

        def warp(image, matrix):
            return kornia.geometry.warp_perspective(image, matrix, (5, 7), align_corners=align_corners)

        traced = torch.jit.trace(warp, (image, matrix))
        expected = warp(image, matrix)
        assert expected.count_nonzero() > 0  # samples inside the image, not only padding
        # The traced grid goes through transform_points, so it exercises direct division for every nonzero w.
        scales = [1.0, 1e8, 1e-15, -1e15] if dtype == torch.float32 else [1.0, 1e8, 1e-110, -1e110]
        batched_matrix = matrix * torch.tensor(scales, device=device, dtype=dtype).reshape(-1, 1, 1)
        actual = traced(image.expand(len(scales), -1, -1, -1), batched_matrix)
        assert torch.isfinite(actual).all()
        self.assert_close(actual, expected.expand_as(actual))

    def test_homography_gradcheck(self, device):
        _skip_if_mps_lacks_grid_sample_backward(device)
        image = torch.arange(36, device=device, dtype=torch.float64).reshape(1, 1, 6, 6) / 36
        matrix = torch.tensor(
            [[[1.0, 0.1, 0.37], [0.05, 1.0, 0.23], [0.01, 0.02, 1.0]]], device=device, dtype=torch.float64
        )
        self.gradcheck(kornia.geometry.warp_perspective, (image, matrix, (5, 7)), requires_grad=(False, True, False))

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="this translation tests the float32/float64 arithmetic range"
    )
    def test_large_translation_preserves_unit_diagonal(self, device, dtype):
        image = torch.ones(1, 1, 3, 3, device=device, dtype=dtype)
        matrix = torch.eye(3, device=device, dtype=dtype)[None]
        matrix[..., 0, 2] = 1e20
        # Dividing by the maximum entry makes the determinant underflow in float32.
        # These output pixels all sample outside the image and should contain zero padding.
        actual = kornia.geometry.warp_perspective(image, matrix, (3, 3))
        self.assert_close(actual, torch.zeros_like(image), atol=0.0, rtol=0.0)

    def test_smoke(self, device, dtype):
        batch_size, channels, height, width = 1, 2, 3, 4
        img_b = torch.rand(batch_size, channels, height, width, device=device, dtype=dtype)
        H_ab = kornia.core.ops.eye_like(3, img_b)
        img_a = kornia.geometry.warp_perspective(img_b, H_ab, (height, width))
        self.assert_close(img_b, img_a)

    @pytest.mark.parametrize("batch_shape", [[1, 3, 2, 5], [2, 4, 3, 4], [3, 5, 6, 2]])
    @pytest.mark.parametrize("out_shape", [[2, 5], [3, 4], [6, 2]])
    def test_cardinality(self, device, dtype, batch_shape, out_shape):
        batch_size, channels, height, width = batch_shape
        h_out, w_out = out_shape
        img_b = torch.rand(batch_size, channels, height, width, device=device, dtype=dtype)
        H_ab = kornia.core.ops.eye_like(3, img_b)
        img_a = kornia.geometry.warp_perspective(img_b, H_ab, (h_out, w_out))
        assert img_a.shape == (batch_size, channels, h_out, w_out)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="MPS does not support float64")
    @pytest.mark.parametrize("size", [8, 64])
    def test_identity_float64_precision(self, device, size):
        # the sampling grid is built in the input dtype, so a float64 identity warp is exact to
        # float64 roundoff like warp_affine, not to float32 grid precision
        img = torch.rand(1, 1, size, size, device=device, dtype=torch.float64)
        homo = torch.eye(3, device=device, dtype=torch.float64)[None]
        out = kornia.geometry.warp_perspective(img, homo, (size, size), align_corners=True)
        assert out.dtype == torch.float64
        self.assert_close(out, img, rtol=0.0, atol=1e-12)

    def test_exception(self, device, dtype):
        img = torch.rand(1, 2, 3, 4, device=device, dtype=dtype)
        homo = torch.eye(3, device=device, dtype=dtype)[None]
        size = (4, 5)

        with pytest.raises(TypeError):
            assert kornia.geometry.warp_perspective(0.0, homo, size)

        with pytest.raises(TypeError):
            assert kornia.geometry.warp_perspective(img, 0.0, size)

        img = torch.rand(2, 3, 4, device=device, dtype=dtype)
        with pytest.raises(ValueError):
            assert kornia.geometry.warp_perspective(img, homo, size)

        # Keep the image valid so this case reaches the matrix-shape guard.
        img = torch.rand(1, 2, 3, 4, device=device, dtype=dtype)
        homo = torch.eye(2, 2, device=device, dtype=dtype)[None]
        with pytest.raises(ValueError, match="Input M"):
            assert kornia.geometry.warp_perspective(img, homo, size)

    def test_translation(self, device, dtype):
        offset = 1.0
        h, w = 3, 4

        img_b = torch.arange(float(h * w), device=device, dtype=dtype).view(1, 1, h, w)
        homo_ab = kornia.core.ops.eye_like(3, img_b)
        homo_ab[..., :2, -1] += offset

        expected = torch.zeros_like(img_b)
        expected[..., 1:, 1:] = img_b[..., :2, :3]

        # Same as opencv: cv2.warpPerspective(kornia.tensor_to_image(img_b), homo_ab[0].numpy(), (w, h))
        img_a = kornia.geometry.warp_perspective(img_b, homo_ab, (h, w))
        self.assert_close(img_a, expected, atol=1e-4, rtol=1e-4)

    def test_translation_normalized(self, device, dtype):
        offset = 1.0
        h, w = 3, 4

        img_b = torch.arange(float(h * w), device=device, dtype=dtype).view(1, 1, h, w)
        homo_ab = kornia.core.ops.eye_like(3, img_b)
        homo_ab[..., :2, -1] += offset

        expected = torch.zeros_like(img_b)
        expected[..., 1:, 1:] = img_b[..., :2, :3]

        # Same as opencv: cv2.warpPerspective(kornia.tensor_to_image(img_b), homo_ab[0].numpy(), (w, h))
        img_a = kornia.geometry.transform.homography_warp(img_b, homo_ab, (h, w), normalized_homography=False)
        self.assert_close(img_a, expected, atol=1e-4, rtol=1e-4)

    def test_convention_normalize_invert_equivalence(self, device, dtype):
        # homography_warp's default normalized_homography=True path (normalize the pixel homography,
        # invert it, then warp with normalized coordinates) is equivalent to warp_perspective's raw
        # pixel-homography path, given matching align_corners. Input size and dsize are deliberately
        # asymmetric: with equal square sizes normalize and invert commute, so the operation ORDER
        # (the conventions-page pitfall) would be invisible; at 4x6 -> (3, 5) the inverted order
        # diverges from this literal by 15.0.
        # Snippet used to generate expected:
        # x = torch.arange(24.0).view(1, 1, 4, 6)
        # H = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
        # expected = kornia.geometry.transform.warp_perspective(x, H, (3, 5), align_corners=True)
        x = torch.arange(24.0, device=device, dtype=dtype).view(1, 1, 4, 6)
        H = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        expected = torch.tensor(
            [[[[0.0, 0.0, 1.0, 2.0, 3.0], [0.0, 6.0, 7.0, 8.0, 9.0], [0.0, 12.0, 13.0, 14.0, 15.0]]]],
            device=device,
            dtype=dtype,
        )

        wp = kornia.geometry.transform.warp_perspective(x, H, (3, 5), align_corners=True)
        self.assert_close(wp, expected, atol=1e-4, rtol=1e-4)

        Hn = kornia.geometry.conversions.normalize_homography(H, (4, 6), (3, 5))
        hw = kornia.geometry.transform.homography_warp(x, _torch_inverse_cast(Hn), (3, 5), align_corners=True)
        # A half warp samples in float32 on the normalized inverse the caller rounded, so it inherits that rounding:
        # a float64 warp of the same rounded inverse is off from these literals by 0.0029 in float16, 0.053 in bfloat16.
        atol = {torch.float16: 4e-3, torch.bfloat16: 7e-2}.get(dtype, 1e-4)
        self.assert_close(hw, expected, atol=atol, rtol=1e-4)

    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("align_corners", [True, False])
    def test_homography_warp_pixel_path_respects_mode_and_align_corners_4772(self, device, dtype, mode, align_corners):
        # Reflection padding exposes align_corners; a 1.5-pixel shift distinguishes nearest from bilinear.
        img = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        H = torch.tensor([[[1.0, 0.0, 1.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        actual = kornia.geometry.transform.homography_warp(
            img,
            H,
            (4, 4),
            mode=mode,
            padding_mode="reflection",
            align_corners=align_corners,
            normalized_homography=False,
        )
        expected = kornia.geometry.transform.warp_perspective(
            img, H, (4, 4), mode=mode, padding_mode="reflection", align_corners=align_corners
        )
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("align_corners", [True, False])
    def test_convention_identity_agrees_with_warp_affine(self, align_corners, device, dtype):
        # An identity homography reproduces the input under either align_corners convention, and
        # agrees with warp_affine fed the same identity. warp_perspective used to normalize with
        # the align_corners=True mapping unconditionally while calling grid_sample with the
        # requested flag, so at align_corners=False this drifted by half a pixel (#3904).
        img = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        pts = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]], device=device, dtype=dtype)
        H = kornia.geometry.transform.get_perspective_transform(pts, pts)

        out_perspective = kornia.geometry.transform.warp_perspective(img, H, (4, 4), align_corners=align_corners)
        out_affine = kornia.geometry.transform.warp_affine(img, H[:, :2, :], (4, 4), align_corners=align_corners)

        # the two warps must agree exactly; the identity-reproduces-input half needs the dtype-aware
        # default, since align_corners=True normalizes by 2 / (size - 1), which no half dtype can hold
        # exactly for size 4
        self.assert_close(out_perspective, out_affine, atol=1e-4, rtol=1e-4)
        self.assert_close(out_perspective, img)

    @pytest.mark.parametrize("align_corners", [True, False])
    def test_translation_align_corners(self, align_corners, device, dtype):
        # Companion to TestWarpAffine::test_translation_align_corners: a whole-pixel translation
        # must shift by exactly that many pixels under either convention.
        offset = 1.0
        h, w = 3, 4

        img_b = torch.arange(float(h * w), device=device, dtype=dtype).view(1, 1, h, w)
        homo_ab = kornia.core.ops.eye_like(3, img_b)
        homo_ab[..., :2, -1] += offset

        expected = torch.zeros_like(img_b)
        expected[..., 1:, 1:] = img_b[..., :2, :3]

        img_a = kornia.geometry.warp_perspective(img_b, homo_ab, (h, w), align_corners=align_corners)
        # No explicit tolerance: BaseTester's dtype-aware defaults are what makes this run at
        # float16/bfloat16. Normalizing pixel coordinates into [-1, 1] only lands on pixel centres
        # exactly when the scale is a power of two, so at half precision one convention or the other
        # drifts depending on the size, and the sibling True-only pins are already half-precision
        # manifest entries for that reason.
        self.assert_close(img_a, expected)

    def test_rotation_inverse(self, device, dtype):
        h, w = 4, 4
        img_b = torch.rand(1, 1, h, w, device=device, dtype=dtype)

        # create rotation matrix of 90deg (anti-clockwise)
        center = torch.tensor([[w - 1, h - 1]], device=device, dtype=dtype) / 2
        scale = torch.ones((1, 2), device=device, dtype=dtype)
        angle = 90.0 * torch.ones(1, device=device, dtype=dtype)
        aff_ab = kornia.geometry.get_rotation_matrix2d(center, angle, scale)
        # Same as opencv: cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2), 90., 1.)

        H_ab = kornia.geometry.convert_affinematrix_to_homography(aff_ab)  # Bx3x3

        # warp the tensor
        # Same as opencv: cv2.warpPerspecive(kornia.tensor_to_image(img_b), H_ab[0].numpy(), (w, h))
        img_a = kornia.geometry.warp_perspective(img_b, H_ab, (h, w))

        # invert the transform
        H_ba = _torch_inverse_cast(H_ab)
        img_b_hat = kornia.geometry.warp_perspective(img_a, H_ba, (h, w))
        self.assert_close(img_b_hat, img_b, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 5])
    @pytest.mark.parametrize("channels", [1, 5])
    def test_crop(self, batch_size, channels, device, dtype):
        # generate input data
        src_h, src_w = 3, 3
        dst_h, dst_w = 3, 3

        # [x, y] origin
        # top-left, top-right, bottom-right, bottom-left
        points_src = torch.tensor(
            [[[0, 0], [0, src_w - 1], [src_h - 1, src_w - 1], [src_h - 1, 0]]], device=device, dtype=dtype
        )

        # [x, y] destination
        # top-left, top-right, bottom-right, bottom-left
        points_dst = torch.tensor(
            [[[0, 0], [0, dst_w - 1], [dst_h - 1, dst_w - 1], [dst_h - 1, 0]]], device=device, dtype=dtype
        )

        # compute transformation between points
        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst).expand(batch_size, -1, -1)

        # warp tensor
        patch = torch.tensor(
            [[[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]]], device=device, dtype=dtype
        ).expand(batch_size, channels, -1, -1)

        expected = patch[..., :3, :3]

        # warp and assert
        patch_warped = kornia.geometry.warp_perspective(patch, dst_trans_src, (dst_h, dst_w))
        self.assert_close(patch_warped, expected)

    def test_crop_center_resize(self, device, dtype):
        # generate input data
        dst_h, dst_w = 4, 4

        # [x, y] origin
        # top-left, top-right, bottom-right, bottom-left
        points_src = torch.tensor([[[1, 1], [1, 2], [2, 2], [2, 1]]], device=device, dtype=dtype)

        # [x, y] destination
        # top-left, top-right, bottom-right, bottom-left
        points_dst = torch.tensor(
            [[[0, 0], [0, dst_w - 1], [dst_h - 1, dst_w - 1], [dst_h - 1, 0]]], device=device, dtype=dtype
        )

        # compute transformation between points
        dst_trans_src = kornia.geometry.get_perspective_transform(points_src, points_dst)

        # warp tensor
        patch = torch.tensor(
            [[[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]]], device=device, dtype=dtype
        )

        expected = torch.tensor(
            [
                [
                    [
                        [6.0000, 6.3333, 6.6667, 7.0000],
                        [7.3333, 7.6667, 8.0000, 8.3333],
                        [8.6667, 9.0000, 9.3333, 9.6667],
                        [10.0000, 10.3333, 10.6667, 11.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        # warp and assert
        patch_warped = kornia.geometry.warp_perspective(patch, dst_trans_src, (dst_h, dst_w))
        self.assert_close(patch_warped, expected)

    def test_dynamo(self, device, dtype, torch_optimizer):
        img = torch.rand(1, 2, 3, 4, device=device, dtype=dtype)
        H_ab = kornia.core.ops.eye_like(3, img)
        args = (img, H_ab, (4, 5))
        op = kornia.geometry.warp_perspective
        op_optimized = torch_optimizer(op)
        self.assert_close(op(*args), op_optimized(*args))

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 1, 2, 3, 4
        img_b = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)
        H_ab = kornia.core.ops.eye_like(3, img_b)
        # TODO(dmytro/edgar): firgure out why gradient don't propagate for the tranaform
        self.gradcheck(
            kornia.geometry.warp_perspective, (img_b, H_ab, (height, width)), requires_grad=(True, False, False)
        )

    def test_fill_padding_translation(self, device, dtype):
        offset = 1.0
        h, w = 3, 4

        img_b = torch.arange(float(3 * h * w), device=device, dtype=dtype).view(1, 3, h, w)
        homo_ab = kornia.core.ops.eye_like(3, img_b)
        homo_ab[..., :2, -1] += offset

        # normally fill_value will also be converted to the right device and type in warp_perspective
        fill_value = torch.tensor([0.5, 0.2, 0.1], device=device, dtype=dtype)

        img_a = kornia.geometry.warp_perspective(img_b, homo_ab, (h, w), padding_mode="fill", fill_value=fill_value)
        top_row_mean = img_a[..., :1, :].mean(dim=[0, 2, 3])
        first_col_mean = img_a[..., :1].mean(dim=[0, 2, 3])
        self.assert_close(top_row_mean, fill_value)
        self.assert_close(first_col_mean, fill_value)

    @pytest.mark.parametrize("channels", [1, 3, 4])
    @pytest.mark.parametrize("fill_shape", ["default", "scalar", "one", "per_channel"])
    def test_fill_keeps_channel_count_6021(self, channels, fill_shape, device, dtype):
        # The default fill used to be zeros(3), which turned a one-channel image into three channels and failed
        # on four; (C) and (1) fills are now accepted, as in warp_affine.
        image = torch.rand(2, channels, 4, 5, device=device, dtype=dtype)
        homography = kornia.core.ops.eye_like(3, image)
        homography[..., 0, -1] += 2.0
        fills = {
            "default": None,
            "scalar": torch.tensor(0.25, device=device, dtype=dtype),
            "one": torch.tensor([0.25], device=device, dtype=dtype),
            "per_channel": torch.linspace(0.1, 0.9, channels, device=device, dtype=dtype),
        }
        fill = fills[fill_shape]

        out = kornia.geometry.warp_perspective(image, homography, (4, 5), padding_mode="fill", fill_value=fill)

        assert out.shape == image.shape
        expected = (
            torch.zeros(channels, device=device, dtype=dtype) if fill is None else fill.reshape(-1).expand(channels)
        )
        self.assert_close(out[..., :2].mean(dim=(0, 2, 3)), expected)


class TestFillValueChannels6021(BaseTester):
    # A fill_value that does not broadcast to the warped image unchanged used to change it: a one-channel image came
    # back with three channels, and other mismatches raised a raw broadcasting error.
    @pytest.mark.parametrize(("channels", "fill_len"), [(1, 3), (4, 3), (3, 2)])
    @pytest.mark.parametrize("op", ["warp_affine", "warp_perspective"])
    def test_mismatched_fill_raises(self, channels, fill_len, op, device, dtype):
        image = torch.rand(2, channels, 4, 5, device=device, dtype=dtype)
        affine = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        fill = torch.full((fill_len,), 0.5, device=device, dtype=dtype)
        last_row = torch.tensor([[[0.0, 0.0, 1.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        warp, transform = (
            (kornia.geometry.warp_affine, affine)
            if op == "warp_affine"
            else (kornia.geometry.warp_perspective, torch.cat([affine, last_row], 1))
        )

        with pytest.raises(
            ValueError, match=rf"shape \[{fill_len}\] does not broadcast .* one per channel \({channels}\)"
        ):
            warp(image, transform, (4, 5), padding_mode="fill", fill_value=fill)

    @pytest.mark.parametrize("shape", [(2, 3, 1, 1), (2, 1, 1, 1), (2, 3, 4, 3), (1, 1, 4, 3), (3, 1, 1), (1, 3, 1, 1)])
    @pytest.mark.parametrize("op", ["warp_affine", "warp_perspective"])
    def test_broadcastable_fill(self, shape, op, device, dtype):
        # Per-sample and per-pixel fills broadcast to the output without changing it, so they fill as given.
        image = torch.rand(2, 3, 4, 3, device=device, dtype=dtype)
        fill = torch.rand(shape, device=device, dtype=dtype)
        affine = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        last_row = torch.tensor([[[0.0, 0.0, 1.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        warp, transform = (
            (kornia.geometry.warp_affine, affine)
            if op == "warp_affine"
            else (kornia.geometry.warp_perspective, torch.cat([affine, last_row], 1))
        )

        out = warp(image, transform, (4, 3), padding_mode="fill", fill_value=fill)

        assert out.shape == image.shape
        self.assert_close(out[..., :2], fill.expand(2, 3, 4, 3)[..., :2])

    @pytest.mark.parametrize("op", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("fill_kind", ["scalar", "per_channel", "per_batch", "per_pixel"])
    def test_fill_matches_independent_channel_warps(self, op, mode, align_corners, fill_kind, device, dtype):
        _skip_if_mps_lacks_grid_sample_backward(device)
        image = torch.rand(2, 4, 3, 5, device=device, dtype=dtype, requires_grad=True)
        matrix = torch.tensor(
            [[[1.0, 0.02, 0.3], [-0.03, 0.95, -0.2], [0.02, -0.01, 1.0]]], device=device, dtype=dtype
        ).repeat(2, 1, 1)
        matrix[1, 0, 2] = -0.4
        matrix[1, 1, 2] = 0.25
        if op == "warp_affine":
            matrix = matrix[:, :2].clone()
        matrix.requires_grad_()
        shape = {"scalar": (), "per_channel": (4,), "per_batch": (2, 1, 1, 1), "per_pixel": image.shape}[fill_kind]
        fill = torch.rand(shape, device=device, dtype=dtype, requires_grad=True)
        warp = getattr(kornia.geometry, op)

        def apply(source, transform, value):
            return warp(
                source, transform, (3, 5), mode=mode, padding_mode="fill", align_corners=align_corners, fill_value=value
            )

        actual = apply(image, matrix, fill)
        # Image channels are independent. Warping them separately also tests how shared fill and matrix
        # derivatives accumulate across channels, without reproducing the mask implementation.
        # Half warps compute in float32. Accumulate the reference derivatives there before rounding once:
        # separate half leaves would round each channel's matrix derivative before adding the channels.
        reference_dtype = torch.promote_types(dtype, torch.float32)
        reference_image, reference_matrix, reference_fill = (
            tensor.detach().to(reference_dtype).requires_grad_() for tensor in (image, matrix, fill)
        )
        expected_channels = []
        for channel in range(image.shape[1]):
            value = reference_fill
            if fill_kind == "per_channel":
                value = reference_fill[channel : channel + 1]
            elif fill_kind == "per_pixel":
                value = reference_fill[:, channel : channel + 1]
            expected_channels.append(apply(reference_image[:, channel : channel + 1], reference_matrix, value))
        expected = torch.cat(expected_channels, dim=1)
        self.assert_close(actual, expected.to(dtype))
        actual_grads = torch.autograd.grad(actual.sum(), (image, matrix, fill))
        expected_grads = torch.autograd.grad(expected.sum(), (reference_image, reference_matrix, reference_fill))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assert_close(actual_grad, expected_grad.to(dtype))

    @pytest.mark.parametrize("op", ["warp_affine", "warp_perspective"])
    def test_fill_joint_gradcheck(self, op, device):
        _skip_if_mps_lacks_grid_sample_backward(device)
        image = torch.rand(1, 2, 2, 3, device=device, dtype=torch.float64)
        matrix = torch.tensor(
            [[[1.0, 0.02, 0.3], [-0.03, 0.95, -0.2], [0.02, -0.01, 1.0]]], device=device, dtype=torch.float64
        )
        if op == "warp_affine":
            matrix = matrix[:, :2].clone()
        fill = torch.tensor([0.2, 0.7], device=device, dtype=torch.float64)
        warp = getattr(kornia.geometry, op)

        def apply(source, transform, value):
            return warp(source, transform, (2, 3), padding_mode="fill", fill_value=value)

        self.gradcheck(apply, (image, matrix, fill))

    @pytest.mark.parametrize("shape", [(3, 1), (1, 2), (3, 3, 1, 1), (1, 1, 2, 2), (1, 2, 3, 1, 1)])
    @pytest.mark.parametrize("op", ["warp_affine", "warp_perspective"])
    def test_unbroadcastable_fill_raises(self, shape, op, device, dtype):
        # (3, 1) and (1, 2) meet the spatial axes of a (4, 3) output; the others mismatch batch, size or rank.
        image = torch.rand(2, 3, 4, 3, device=device, dtype=dtype)
        affine = torch.tensor([[[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        last_row = torch.tensor([[[0.0, 0.0, 1.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        warp, transform = (
            (kornia.geometry.warp_affine, affine)
            if op == "warp_affine"
            else (kornia.geometry.warp_perspective, torch.cat([affine, last_row], 1))
        )

        with pytest.raises(ValueError, match="does not broadcast to the warped image"):
            warp(
                image, transform, (4, 3), padding_mode="fill", fill_value=torch.rand(shape, device=device, dtype=dtype)
            )

    @pytest.mark.parametrize("op", ["warp_affine", "warp_perspective"])
    def test_per_pixel_fill_with_empty_destination(self, op, device, dtype):
        # The empty-destination path samples 1x1 stand-ins, so it checks the fill against the real output shape.
        image = torch.rand(2, 3, 4, 3, device=device, dtype=dtype)
        affine = torch.eye(2, 3, device=device, dtype=dtype).repeat(2, 1, 1)
        last_row = torch.tensor([[[0.0, 0.0, 1.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        warp, transform = (
            (kornia.geometry.warp_affine, affine)
            if op == "warp_affine"
            else (kornia.geometry.warp_perspective, torch.cat([affine, last_row], 1))
        )

        fill = torch.rand(2, 3, 0, 5, device=device, dtype=dtype)
        assert warp(image, transform, (0, 5), padding_mode="fill", fill_value=fill).shape == (2, 3, 0, 5)
        # A per-column fill must not broadcast the 1x1 stand-ins up to (B, C, 1, W); the gradient still reaches it.
        fill = torch.rand(1, 1, 1, 5, device=device, dtype=dtype, requires_grad=True)
        out = warp(image, transform, (0, 5), padding_mode="fill", fill_value=fill)
        assert out.shape == (2, 3, 0, 5)
        out.sum().backward()
        assert fill.grad is not None
        assert fill.grad.shape == fill.shape
        with pytest.raises(ValueError, match="does not broadcast to the warped image"):
            warp(image, transform, (0, 5), padding_mode="fill", fill_value=torch.rand(2, 3, 1, 4, device=device))

    def test_random_affine_mismatched_fill_raises(self, device, dtype):
        aug = kornia.augmentation.RandomAffine(
            30.0, padding_mode="fill", fill_value=torch.tensor([0.2, 0.5, 0.9], device=device, dtype=dtype), p=1.0
        )
        with pytest.raises(ValueError, match=r"shape \[3\] does not broadcast .* one per channel \(1\)"):
            aug(torch.rand(2, 1, 8, 10, device=device, dtype=dtype))


class TestRemap(BaseTester):
    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
    def test_convention_fractional_pixels_at_boundaries(self, padding_mode, align_corners, device, dtype):
        # Bilinear weights are (1-dx)(1-dy), dx(1-dy), (1-dx)dy and dx*dy on the four neighbours.
        # For example, (0.25, 0.5) gives 0*0.375 + 2*0.125 + 10*0.375 + 14*0.125 = 5.75.
        # Zero padding drops outside neighbours; border clamps coordinates to [0, size-1]. Reflection folds
        # coordinates repeatedly into [0, size-1] (align_corners=True) or [-0.5, size-0.5] (False), then clamps.
        # A scalar reference can fold v with t=(v-lo) % (2*(hi-lo)), v=lo+min(t, 2*(hi-lo)-t), and apply
        # the weights above. The last two points cross multiple reflection boundaries on both axes.
        image = torch.tensor([[0, 2, 5, 9], [10, 14, 19, 25], [30, 36, 43, 51]], device=device, dtype=dtype)
        image = image.view(1, 1, 3, 4)
        map_x = torch.tensor([[0.25, -0.75, 3.75, 1.25], [2.5, -0.75, 7.25, -6.25]], device=device, dtype=dtype)
        map_y = torch.tensor([[0.5, 0.5, 1.25, -0.75], [2.75, -0.75, 5.25, -4.25]], device=device, dtype=dtype)
        expected_values = {
            "zeros": [5.75, 1.25, 7.875, 0.6875, 11.75, 0, 0, 0],
            "border": [5.75, 5, 31.5, 2.75, 47, 0, 51, 0],
            "reflection": (
                [5.75, 7.25, 26.625, 12.125, 28.25, 10.125, 20.875, 3.125]
                if align_corners
                else [5.75, 5, 31.5, 2.75, 47, 0, 0, 35.375]
            ),
        }[padding_mode]
        expected = torch.tensor(expected_values, device=device, dtype=dtype).view(1, 1, 2, 4)

        actual = kornia.geometry.remap(
            image, map_x.unsqueeze(0), map_y.unsqueeze(0), padding_mode=padding_mode, align_corners=align_corners
        )

        self.assert_close(actual, expected)

    @pytest.mark.parametrize("align_corners", [None, True, False])
    def test_identity_reproduces_input(self, align_corners, device, dtype):
        # A pixel map is normalized with the align_corners that reaches grid_sample, so the identity map returns
        # the input under the default (None, resolved to False) and under either explicit setting.
        height, width = 4, 4
        image = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, height, width)

        pixel_grid = kornia.geometry.create_meshgrid(
            height,
            width,
            normalized_coordinates=False,
            device=device,
            dtype=dtype,
        )

        actual = kornia.geometry.remap(
            image,
            pixel_grid[..., 0],
            pixel_grid[..., 1],
            align_corners=align_corners,
        )

        self.assert_close(actual, image)

    @pytest.mark.parametrize("align_corners", [None, True, False])
    def test_convention_one_pixel_shift_moves_one_pixel(self, align_corners, device, dtype):
        # A pixel map offset by +1 in x reads the next column under every align_corners; the last column falls
        # outside the image and reads the zero padding. Expected: arange(16).view(4, 4) shifted left by one column.
        image = torch.arange(16.0, device=device, dtype=dtype).view(1, 1, 4, 4)
        grid = kornia.geometry.create_meshgrid(4, 4, normalized_coordinates=False, device=device, dtype=dtype)

        actual = kornia.geometry.remap(image, grid[..., 0] + 1.0, grid[..., 1], align_corners=align_corners)

        expected = torch.tensor(
            [[[[1.0, 2.0, 3.0, 0.0], [5.0, 6.0, 7.0, 0.0], [9.0, 10.0, 11.0, 0.0], [13.0, 14.0, 15.0, 0.0]]]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(actual, expected)

    def test_smoke(self, device, dtype):
        height, width = 3, 4
        input_org = torch.ones(1, 1, height, width, device=device, dtype=dtype)
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device, dtype=dtype)
        input_warped = kornia.geometry.remap(
            input_org, grid[..., 0], grid[..., 1], normalized_coordinates=False, align_corners=True
        )
        self.assert_close(input_org, input_warped, rtol=1e-4, atol=1e-4)

    def test_singleton_identity_with_default_align_corners(self, device, dtype):
        image = torch.tensor([[[[4.0]]]], device=device, dtype=dtype)
        pixel_grid = kornia.geometry.create_meshgrid(1, 1, normalized_coordinates=False, device=device, dtype=dtype)

        actual = kornia.geometry.remap(image, pixel_grid[..., 0], pixel_grid[..., 1])

        self.assert_close(actual, image, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("source_empty", [False, True])
    def test_empty_maps_return_autograd_connected_output(self, source_empty, device, dtype):
        _skip_if_mps_lacks_grid_sample_backward(device)
        source_height = 0 if source_empty else 3
        image = torch.empty(1, 2, source_height, 5, device=device, dtype=dtype, requires_grad=True)
        map_x = torch.empty(1, 0, 5, device=device, dtype=dtype, requires_grad=True)
        map_y = torch.empty(1, 0, 5, device=device, dtype=dtype, requires_grad=True)

        output = kornia.geometry.remap(image, map_x, map_y)

        assert output.shape == (1, 2, 0, 5)
        output.sum().backward()
        assert image.grad is not None
        assert map_x.grad is not None
        assert map_y.grad is not None

    @pytest.mark.parametrize("map_shape", [(1, 0, 5), (1, 3, 0)])
    def test_empty_maps_forward_runs_on_every_backend(self, map_shape, device, dtype):
        """Empty maps must not hand ``grid_sample`` a zero-element grid."""
        image = torch.rand(1, 2, 4, 5, device=device, dtype=dtype)
        map_x = torch.zeros(*map_shape, device=device, dtype=dtype)
        map_y = torch.zeros(*map_shape, device=device, dtype=dtype)

        output = kornia.geometry.remap(image, map_x, map_y)

        assert output.shape == (1, 2, map_shape[-2], map_shape[-1])
        assert output.numel() == 0

    def test_empty_maps_keep_grid_sample_validation(self, device, dtype):
        image = torch.empty(1, 2, 0, 5, device=device, dtype=dtype)
        map_x = torch.empty(1, 0, 5, device=device, dtype=dtype)
        map_y = torch.empty(1, 0, 5, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="expected mode"):
            kornia.geometry.remap(image, map_x, map_y, mode="invalid")
        with pytest.raises(ValueError, match="expected padding_mode"):
            kornia.geometry.remap(image, map_x, map_y, padding_mode="fill")

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="MPS does not support float64")
    @pytest.mark.parametrize("image_dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("map_dtype", [torch.float32, torch.float64, torch.int64])
    @pytest.mark.parametrize("normalized_coordinates", [False, True])
    def test_empty_maps_follow_nonempty_dtype_policy(self, image_dtype, map_dtype, normalized_coordinates, device):
        image = torch.zeros(1, 2, 4, 5, device=device, dtype=image_dtype)

        def call(map_):
            return kornia.geometry.remap(image, map_, map_, normalized_coordinates=normalized_coordinates)

        empty_map = torch.zeros(1, 0, 5, device=device, dtype=map_dtype)
        nonempty_map = torch.zeros(1, 1, 5, device=device, dtype=map_dtype)

        # Empty maps must accept exactly what the non-empty pipeline accepts. Pixel maps are
        # normalized first, so an integer map lifts into the default floating dtype (matching a
        # float32 image, not a float64 one); already-normalized maps reach ``grid_sample``
        # unchanged and must match the image dtype exactly.
        empty_dtype = _output_dtype_or_none(lambda: call(empty_map))
        assert empty_dtype == _output_dtype_or_none(lambda: call(nonempty_map))
        if image_dtype == map_dtype:
            # Guards the paired assertion above against passing vacuously on two failures.
            assert empty_dtype == image_dtype
            assert call(empty_map).shape == (1, 2, 0, 5)

    def test_empty_source_with_nonempty_maps_raises(self, device, dtype):
        image = torch.empty(1, 2, 0, 5, device=device, dtype=dtype)
        map_x = torch.empty(1, 2, 5, device=device, dtype=dtype)
        map_y = torch.empty(1, 2, 5, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="must be positive"):
            kornia.geometry.remap(image, map_x, map_y)

    def test_different_size(self, device, dtype):
        height, width = 3, 4
        grid = kornia.geometry.create_meshgrid(height, width, device=device, dtype=dtype)

        img = torch.rand(1, 2, 6, 5, device=device, dtype=dtype)
        img_warped = kornia.geometry.remap(img, grid[..., 0], grid[..., 1])
        assert img_warped.shape == (1, 2, height, width)

    def test_shift(self, device, dtype):
        height, width = 3, 4
        inp = torch.tensor(
            [[[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]]], device=device, dtype=dtype
        )
        expected = torch.tensor(
            [[[[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]], device=device, dtype=dtype
        )

        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(dtype)
        grid += 1.0  # apply shift in both x/y direction

        input_warped = kornia.geometry.remap(inp, grid[..., 0], grid[..., 1], align_corners=True)
        self.assert_close(input_warped, expected, rtol=1e-4, atol=1e-4)

    def test_shift_batch(self, device, dtype):
        height, width = 3, 4
        inp = torch.tensor(
            [[[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]]], device=device, dtype=dtype
        ).repeat(2, 1, 1, 1)

        expected = torch.tensor(
            [
                [[[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]]],
                [[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )

        # generate a batch of grids
        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(dtype)
        grid = grid.repeat(2, 1, 1, 1)
        grid[0, ..., 0] += 1.0  # apply shift in the x direction
        grid[1, ..., 1] += 1.0  # apply shift in the y direction

        input_warped = kornia.geometry.remap(inp, grid[..., 0], grid[..., 1], align_corners=True)
        self.assert_close(input_warped, expected, rtol=1e-4, atol=1e-4)

    def test_shift_batch_broadcast(self, device, dtype):
        height, width = 3, 4
        inp = torch.tensor(
            [[[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]]], device=device, dtype=dtype
        ).repeat(2, 1, 1, 1)
        expected = torch.tensor(
            [[[[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]], device=device, dtype=dtype
        ).repeat(2, 1, 1, 1)

        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(dtype)
        grid += 1.0  # apply shift in both x/y direction

        input_warped = kornia.geometry.remap(inp, grid[..., 0], grid[..., 1], align_corners=True)
        self.assert_close(input_warped, expected, rtol=1e-4, atol=1e-4)

    def test_normalized_coordinates(self, device, dtype):
        height, width = 3, 4
        normalized_coordinates = True
        inp = torch.tensor(
            [[[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]]], device=device, dtype=dtype
        ).repeat(2, 1, 1, 1)
        expected = torch.tensor(
            [[[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]]], device=device, dtype=dtype
        ).repeat(2, 1, 1, 1)

        grid = kornia.geometry.create_meshgrid(
            height, width, normalized_coordinates=normalized_coordinates, device=device
        ).to(dtype)

        # Normalized input coordinates
        input_warped = kornia.geometry.remap(
            inp, grid[..., 0], grid[..., 1], align_corners=True, normalized_coordinates=normalized_coordinates
        )
        self.assert_close(input_warped, expected, rtol=1e-4, atol=1e-4)

    def test_gradcheck(self, device):
        batch_size, channels, height, width = 1, 2, 3, 4
        img = torch.rand(batch_size, channels, height, width, device=device, dtype=torch.float64)

        grid = kornia.geometry.create_meshgrid(
            height, width, normalized_coordinates=False, device=device, dtype=torch.float64
        )

        self.gradcheck(
            kornia.geometry.remap,
            (img, grid[..., 0], grid[..., 1], "bilinear", "zeros", True),
            requires_grad=(True, False, False, False, False, False),
        )

    def test_dynamo(self, device, dtype, torch_optimizer):
        batch_size, channels, height, width = 1, 1, 3, 4
        img = torch.ones(batch_size, channels, height, width, device=device, dtype=dtype)

        grid = kornia.geometry.create_meshgrid(height, width, normalized_coordinates=False, device=device).to(dtype)
        grid += 1.0  # apply some shift

        op = kornia.geometry.remap
        op_script = torch_optimizer(op)

        inputs = (img, grid[..., 0], grid[..., 1], "bilinear", "zeros", True)
        actual = op_script(*inputs)
        expected = op(*inputs)
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


class TestInvertAffineTransform(BaseTester):
    def test_smoke(self, device, dtype):
        matrix = torch.eye(2, 3, device=device, dtype=dtype)[None]
        matrix_inv = kornia.geometry.invert_affine_transform(matrix)
        self.assert_close(matrix, matrix_inv, rtol=1e-4, atol=1e-4)

    def test_rot90(self, device, dtype):
        angle = torch.tensor([90.0], device=device, dtype=dtype)
        scale = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        center = torch.tensor([[0.0, 0.0]], device=device, dtype=dtype)
        expected = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]], device=device, dtype=dtype)
        matrix = kornia.geometry.get_rotation_matrix2d(center, angle, scale)
        matrix_inv = kornia.geometry.invert_affine_transform(matrix)
        self.assert_close(matrix_inv, expected, rtol=1e-4, atol=1e-4)

    def test_rot90_batch(self, device, dtype):
        angle = torch.tensor([90.0], device=device, dtype=dtype)
        scale = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)
        center = torch.tensor([[0.0, 0.0]], device=device, dtype=dtype)
        expected = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]], device=device, dtype=dtype).repeat(2, 1, 1)
        matrix = kornia.geometry.get_rotation_matrix2d(center, angle, scale).repeat(2, 1, 1)
        matrix_inv = kornia.geometry.invert_affine_transform(matrix)
        self.assert_close(matrix_inv, expected, rtol=1e-4, atol=1e-4)

    def test_gradcheck(self, device):
        matrix = torch.eye(2, 3, device=device, dtype=torch.float64)[None]
        self.gradcheck(kornia.geometry.invert_affine_transform, (matrix,))

    def test_dynamo(self, device, dtype, torch_optimizer):
        op = kornia.geometry.invert_affine_transform
        op_script = torch_optimizer(op)

        matrix = torch.eye(2, 3, device=device, dtype=dtype)[None]
        actual = op_script(matrix)
        expected = op(matrix)
        self.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


class TestGetPerspectiveTransformAutocast(BaseTester):
    """A caller's autocast region does not reach get_perspective_transform (#6168)."""

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="CPU and CUDA autocast")
    def test_autocast_does_not_change_the_result_6168(self, device):
        # Under bfloat16 autocast the closed form ran its products in bfloat16: the homography between the corners of
        # a 640 x 480 image and four targets mapped those corners about 1.4 px off.
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            pytest.skip("this CUDA device does not support bfloat16")
        src = torch.tensor([[[0.0, 0.0], [639.0, 0.0], [639.0, 479.0], [0.0, 479.0]]], device=device)
        dst = torch.tensor([[[12.0, 7.0], [630.0, 15.0], [610.0, 470.0], [-5.0, 460.0]]], device=device)
        expected = kornia.geometry.transform.get_perspective_transform(src, dst)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = kornia.geometry.transform.get_perspective_transform(src, dst)
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, atol=0, rtol=0)
        mapped = kornia.geometry.linalg.transform_points(actual, src)
        self.assert_close(mapped, dst, atol=1e-3, rtol=0)

    @requires_torchscript
    def test_still_scriptable_6168(self, device, dtype):
        # TorchScript has no context managers, so a scripted call skips the autocast guard; it must keep scripting.
        src = torch.tensor([[[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]]], device=device, dtype=dtype)
        dst = torch.tensor([[[1.0, 0.5], [11.0, 1.0], [9.5, 8.5], [-0.5, 7.5]]], device=device, dtype=dtype)
        scripted = torch.jit.script(kornia.geometry.transform.get_perspective_transform)
        self.assert_close(scripted(src, dst), kornia.geometry.transform.get_perspective_transform(src, dst))


class TestWarpAutocast(BaseTester):
    """A caller's autocast region does not reach the sampling grid of warp_affine and warp_perspective (#6573)."""

    # Exact: in and out of the region run the same arithmetic on one device.

    @staticmethod
    def _skip_unsupported(device, autocast_dtype):
        if device.type not in ("cpu", "cuda", "mps"):
            pytest.skip("CPU, CUDA and MPS autocast")
        if device.type == "cuda" and autocast_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            pytest.skip("this CUDA device does not support bfloat16")

    @staticmethod
    def _warp_inputs(op_name, device, dtype):
        # A 25-degree rotation of a 256 px image: the normalized matrix needs more digits than half precision keeps.
        image = torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(0))
        center, angle, scale = torch.tensor([[127.5, 127.5]]), torch.tensor([25.0]), torch.ones(1, 2)
        matrix = kornia.geometry.transform.get_rotation_matrix2d(center, angle, scale)
        if op_name == "warp_perspective":
            matrix = torch.cat([matrix, torch.tensor([[[1e-4, 0.0, 1.0]]])], dim=1)
        return image.to(device=device, dtype=dtype), matrix.to(device=device, dtype=dtype)

    @staticmethod
    def _warp(op_name, image, matrix):
        return getattr(kornia.geometry.transform, op_name)(image, matrix, (256, 256), align_corners=False)

    @pytest.mark.applies_to(
        when=lambda p: not ((p["device_name"] == "mps") and (p["src_dtype"] == torch.float64)),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("src_dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_warp_6573(self, op_name, src_dtype, autocast_dtype, device):
        # normalize_homography's matrix products ran in the autocast dtype: 0.55 off in bfloat16 for a float32 image of
        # [0, 1] values, without a sign of it, as the output is still float32. A half image runs in float32 and got the
        # same matrix. Autocast does not cast a float64 one, so its result never changed.
        self._skip_unsupported(device, autocast_dtype)
        image, matrix = self._warp_inputs(op_name, device, src_dtype)
        expected = self._warp(op_name, image, matrix)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = self._warp(op_name, image, matrix)
        assert actual.dtype == src_dtype
        self.assert_close(actual, expected, rtol=0, atol=0)

    _mixed_dtypes = (
        (torch.float32, "bfloat16"),
        (torch.float32, "float16"),
        (torch.bfloat16, "float32"),
        (torch.float16, "float32"),
        (torch.bfloat16, "float16"),
        (torch.float16, "bfloat16"),
    )

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("src_dtype,matrix_dtype", _mixed_dtypes)
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_mixed_dtypes_run_in_float32_in_a_region_6573(
        self, op_name, src_dtype, matrix_dtype, autocast_dtype, device
    ):
        # A half matrix from a model under AMP with a float32 image is a normal training setup. It ran its products in
        # the autocast dtype, 0.38 off in bfloat16; autocast reconciled the operands, so leaving the region must too.
        self._skip_unsupported(device, autocast_dtype)
        image, matrix = self._warp_inputs(op_name, device, torch.float32)
        image, matrix = image.to(src_dtype), matrix.to(getattr(torch, matrix_dtype))
        expected = self._warp(op_name, image.float(), matrix.float()).to(src_dtype)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = self._warp(op_name, image, matrix)
        assert actual.dtype == src_dtype
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    def test_region_does_not_change_the_gradient_6573(self, op_name, device):
        self._skip_unsupported(device, "bfloat16")
        image, matrix = self._warp_inputs(op_name, device, torch.float32)
        matrix.requires_grad_()
        expected = torch.autograd.grad(self._warp(op_name, image, matrix).sum(), matrix)[0]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out = self._warp(op_name, image, matrix)
        actual = torch.autograd.grad(out.sum(), matrix)[0]
        self.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    @requires_torchscript
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    def test_trace_in_a_region_6573(self, op_name, device):
        # Tracing takes the other grid path, F.affine_grid or transform_points, both matrix products. A trace taken in
        # the region recorded their half-precision casts, which stayed in the graph after the region.
        self._skip_unsupported(device, "bfloat16")
        image, matrix = self._warp_inputs(op_name, device, torch.float32)
        expected = self._warp(op_name, image, matrix)
        with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
            traced = torch.jit.trace(lambda x, m: self._warp(op_name, x, m), (image, matrix), check_trace=False)
        # A compiled or traced graph differs from eager by up to 4.1e-05, over the float32 default.
        self.assert_close(traced(image, matrix), expected, rtol=1e-3, atol=1e-3)

    @requires_torchscript
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    def test_still_scriptable_6573(self, op_name, device, dtype):
        # TorchScript has no context managers, so a scripted call skips the autocast guard; it must keep scripting.
        image = torch.rand(1, 2, 5, 6, device=device, dtype=dtype)
        rows = 2 if op_name == "warp_affine" else 3
        matrix = torch.eye(3, device=device, dtype=dtype)[None, :rows]
        op = getattr(kornia.geometry.transform, op_name)
        scripted = torch.jit.script(op)
        self.assert_close(scripted(image, matrix, (4, 3)), op(image, matrix, (4, 3)))

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_dynamo_mixed_dtypes_in_a_region_6573(self, op_name, autocast_dtype, device, torch_optimizer):
        self._skip_unsupported(device, autocast_dtype)
        if device.type == "mps":
            pytest.skip("under torch.compile on MPS, a nested autocast(enabled=False) has no effect (#6601)")
        image, matrix = self._warp_inputs(op_name, device, torch.float32)
        half_matrix = matrix.to(getattr(torch, autocast_dtype))
        op = torch_optimizer(lambda x, m: self._warp(op_name, x, m))
        expected = self._warp(op_name, image, half_matrix.float())
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = op(image, half_matrix)
        assert actual.dtype == torch.float32
        # A compiled or traced graph differs from eager by up to 4.1e-05, over the float32 default.
        self.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_dynamo_in_a_region_6573(self, op_name, autocast_dtype, device, torch_optimizer):
        self._skip_unsupported(device, autocast_dtype)
        if device.type == "mps":
            pytest.skip("under torch.compile on MPS, a nested autocast(enabled=False) has no effect (#6601)")
        image, matrix = self._warp_inputs(op_name, device, torch.float32)
        op = torch_optimizer(lambda x, m: self._warp(op_name, x, m))
        expected = self._warp(op_name, image, matrix)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = op(image, matrix)
        assert actual.dtype == torch.float32
        # A compiled or traced graph differs from eager by up to 4.1e-05, over the float32 default.
        self.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        self.assert_close(op(image, matrix), expected, rtol=1e-3, atol=1e-3)


class TestMatrixBuildersAutocast(BaseTester):
    """A caller's autocast region does not reach the products of the affine matrix builders (#6573)."""

    # Exact: in and out of the region run the same arithmetic on one device.

    @staticmethod
    def _skip_unsupported(device, autocast_dtype):
        if device.type not in ("cpu", "cuda", "mps"):
            pytest.skip("CPU, CUDA and MPS autocast")
        if device.type == "cuda" and autocast_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            pytest.skip("this CUDA device does not support bfloat16")

    @staticmethod
    def _builder(op_name, device, dtype):
        # A centre far from the origin gives translation entries that need more digits than half precision keeps.
        def tensor(*values):
            return torch.tensor(values, device=device, dtype=dtype)

        shear_a, shear_b = tensor(0.13), tensor(0.07)
        center2, center3 = tensor([319.5, 239.5]), tensor([319.5, 239.5, 15.5])
        angle2, angle3 = tensor(25.0), tensor([10.0, 20.0, 25.0])
        scale2, scale3 = tensor([1.13, 0.87]), tensor([1.13, 0.87, 1.05])
        move2, move3 = tensor([3.3, 1.7]), tensor([3.3, 1.7, 0.9])
        transform = kornia.geometry.transform
        builders = {
            "get_rotation_matrix2d": lambda: transform.get_rotation_matrix2d(center2, angle2, scale2),
            "get_affine_matrix2d": lambda: transform.get_affine_matrix2d(move2, center2, scale2, angle2),
            "get_affine_matrix2d_shear": lambda: transform.get_affine_matrix2d(
                move2, center2, scale2, angle2, shear_a, shear_b
            ),
            "get_projective_transform": lambda: transform.get_projective_transform(center3, angle3, scale3),
            "get_affine_matrix3d": lambda: transform.get_affine_matrix3d(move3, center3, scale3, angle3),
            "get_affine_matrix3d_shear": lambda: transform.get_affine_matrix3d(
                move3, center3, scale3, angle3, shear_a, shear_b, shear_a, shear_b, shear_a, shear_b
            ),
        }
        return builders[op_name], angle2 if "2d" in op_name else angle3

    @staticmethod
    def _shear_builder(op_name, device):
        def build(dtype, shear_dtype, promote=False):
            def tensor(values, value_dtype=dtype):
                return torch.tensor([values], device=device, dtype=torch.float32).to(value_dtype)

            first, second = tensor(0.13, shear_dtype), tensor(0.07, shear_dtype)
            if promote:
                first, second = first.float(), second.float()
            transform = kornia.geometry.transform
            if op_name == "get_affine_matrix2d":
                center, scale, angle = tensor([319.5, 239.5]), tensor([1.13, 0.87]), tensor(25.0)
                return transform.get_affine_matrix2d(tensor([3.3, 1.7]), center, scale, angle, first, second)
            center, scale, angle = tensor([319.5, 239.5, 15.5]), tensor([1.13, 0.87, 1.05]), tensor([10.0, 20.0, 25.0])
            shears = (first, second, first, second, first, second)
            return transform.get_affine_matrix3d(tensor([3.3, 1.7, 0.9]), center, scale, angle, *shears)

        return build

    _builders = (
        "get_rotation_matrix2d",
        "get_affine_matrix2d",
        "get_affine_matrix2d_shear",
        "get_projective_transform",
        "get_affine_matrix3d",
        "get_affine_matrix3d_shear",
    )

    @pytest.mark.applies_to(
        when=lambda p: not ((p["device_name"] == "mps") and (p["src_dtype"] == torch.float64)),
        reason="MPS does not support float64",
    )
    @pytest.mark.applies_to(
        when=lambda p: (
            not (
                p["device_name"] == "cpu"
                and p["src_dtype"] in (torch.float16, torch.bfloat16)
                and p["src_dtype"] != getattr(torch, p["autocast_dtype"])
            )
        ),
        reason="CPU autocast rejects a half tensor of the other half dtype in torch.stack",
    )
    @pytest.mark.parametrize("op_name", _builders)
    @pytest.mark.parametrize("src_dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_matrix_6573(self, op_name, src_dtype, autocast_dtype, device):
        # The matrix products ran in the autocast dtype and the matrix came back in it: in bfloat16, a rotation about
        # the center of a 640 x 480 image moved its corner by about 1 px, and rotate, scale and the affine
        # augmentations warped by that matrix.
        self._skip_unsupported(device, autocast_dtype)
        build, _ = self._builder(op_name, device, src_dtype)
        expected = build()
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = build()
        assert actual.dtype == src_dtype
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("op_name", ["get_affine_matrix2d", "get_affine_matrix3d"])
    @pytest.mark.parametrize("shear_dtype", ["bfloat16", "float16"])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_half_shear_with_float32_center_in_a_region_6573(self, op_name, shear_dtype, autocast_dtype, device):
        # Autocast cast both sides of the shear product, so half shears with a float32 center ran; they meet in float32.
        self._skip_unsupported(device, autocast_dtype)
        shear_dtype = getattr(torch, shear_dtype)
        build = self._shear_builder(op_name, device)
        expected = build(torch.float32, shear_dtype, promote=True)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = build(torch.float32, shear_dtype)
        assert actual.dtype == torch.float32
        self.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="the reference is in float64, which MPS does not support")
    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "cpu" and p["center_dtype"] != getattr(torch, p["autocast_dtype"])),
        reason="CPU autocast rejects a half tensor of the other half dtype in torch.stack",
    )
    @pytest.mark.parametrize("op_name", ["get_affine_matrix2d", "get_affine_matrix3d"])
    @pytest.mark.parametrize("center_dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_float32_shear_with_half_center_in_a_region_6573(self, op_name, center_dtype, autocast_dtype, device):
        # The reverse mismatch raised under the guard, while the base ran it in the autocast dtype.
        self._skip_unsupported(device, autocast_dtype)
        build = self._shear_builder(op_name, device)
        expected = build(torch.float64, torch.float64)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = build(center_dtype, torch.float32)
        assert actual.dtype == torch.float32
        # The rotation part is still built in the half dtype of its inputs, as outside autocast.
        self.assert_close(actual.double(), expected, rtol=0, atol=2.0)

    @pytest.mark.parametrize("op_name", _builders)
    def test_region_does_not_change_the_gradient_6573(self, op_name, device):
        self._skip_unsupported(device, "bfloat16")
        build, angle = self._builder(op_name, device, torch.float32)
        angle.requires_grad_()
        expected = torch.autograd.grad(build().sum(), angle)[0]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out = build()
        actual = torch.autograd.grad(out.sum(), angle)[0]
        self.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("op_name", ["get_rotation_matrix2d", "get_affine_matrix2d_shear"])
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_dynamo_in_a_region_6573(self, op_name, autocast_dtype, device, torch_optimizer):
        self._skip_unsupported(device, autocast_dtype)
        if device.type == "mps":
            pytest.skip("under torch.compile on MPS, a nested autocast(enabled=False) has no effect (#6601)")
        build, _ = self._builder(op_name, device, torch.float32)
        expected = build()
        op = torch_optimizer(build)
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = op()
        assert actual.dtype == torch.float32
        # A compiled graph differs from eager by up to 6.1e-05 on entries near 200, inside the float32 default's
        # relative tolerance; this keeps the tolerance of the 2D warps, which need it.
        self.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


class TestGetTranslationMatrix2d(BaseTester):
    @pytest.mark.parametrize("shape", [(2,), (1,), (3,), (1, 1, 2), (2, 3), (2, 2, 2), ()])
    def test_rejects_unsupported_shape(self, shape, device, dtype):
        # (2,) used to give two matrices, one per component, and (1,) one matrix with dx = dy.
        with pytest.raises(ShapeError):
            kornia.geometry.transform.get_translation_matrix2d(torch.ones(shape, device=device, dtype=dtype))

    def test_unbatched_translation_is_not_read_as_two_matrices(self, device, dtype):
        with pytest.raises(ShapeError, match="batch dimension"):
            kornia.geometry.transform.get_translation_matrix2d(torch.tensor([1.0, 2.0], device=device, dtype=dtype))

    @pytest.mark.parametrize("batch", [1, 2, 3, 5])
    def test_batch(self, batch, device, dtype):
        translations = torch.stack(
            (
                torch.arange(batch, device=device, dtype=dtype) + 1.0,
                -2.0 * torch.arange(batch, device=device, dtype=dtype),
            ),
            dim=-1,
        )  # (B, 2)
        matrix = kornia.geometry.transform.get_translation_matrix2d(translations)
        assert matrix.shape == (batch, 3, 3)

        expected = torch.eye(3, device=device, dtype=dtype).repeat(batch, 1, 1)
        expected[:, :2, 2] = translations
        self.assert_close(matrix, expected)


class TestWarpOnePixelSourceAxis6433(BaseTester):
    """A one-pixel source axis is sampled like a longer one, under ``align_corners=True`` too (#6433)."""

    ROW = (1.0, 2.0, 3.0, 4.0)

    @staticmethod
    def _matrix(op_name, shift_x, shift_y, device, dtype):
        matrix = torch.eye(3, device=device, dtype=dtype)[None].repeat(len(shift_y), 1, 1)
        matrix[:, 0, 2] = torch.tensor(shift_x, device=device, dtype=dtype)
        matrix[:, 1, 2] = torch.tensor(shift_y, device=device, dtype=dtype)
        return matrix[:, :2] if op_name == "warp_affine" else matrix

    def _row(self, device, dtype):
        return torch.tensor(self.ROW, device=device, dtype=dtype).reshape(1, 1, 1, 4)

    # Expected rows by hand. A shift of s samples the source at y = -s: bilinear weighs the only row by 1 - |s| and the
    # padding by |s|, zeros and fill add that padding, border and reflection read the only row again.
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize(
        ("padding_mode", "shift", "expected"),
        [
            ("zeros", 0.0, [1.0, 2.0, 3.0, 4.0]),
            ("zeros", 1.0, [0.0, 0.0, 0.0, 0.0]),
            ("zeros", -1.0, [0.0, 0.0, 0.0, 0.0]),
            ("zeros", 0.5, [0.5, 1.0, 1.5, 2.0]),
            ("zeros", -0.5, [0.5, 1.0, 1.5, 2.0]),
            ("fill", 1.0, [9.0, 9.0, 9.0, 9.0]),
            ("fill", -1.0, [9.0, 9.0, 9.0, 9.0]),
            ("fill", 0.5, [5.0, 5.5, 6.0, 6.5]),
            ("border", 1.0, [1.0, 2.0, 3.0, 4.0]),
            ("border", -0.5, [1.0, 2.0, 3.0, 4.0]),
            ("reflection", 1.0, [1.0, 2.0, 3.0, 4.0]),
            ("reflection", -0.5, [1.0, 2.0, 3.0, 4.0]),
        ],
    )
    def test_convention_padding_along_the_axis(self, op_name, padding_mode, shift, expected, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        fill = torch.tensor([9.0], device=device, dtype=dtype) if padding_mode == "fill" else None
        matrix = self._matrix(op_name, [0.0], [shift], device, dtype)
        out = warp(self._row(device, dtype), matrix, (1, 4), padding_mode=padding_mode, fill_value=fill)
        self.assert_close(out, torch.tensor(expected, device=device, dtype=dtype).reshape(1, 1, 1, 4))
        assert out.dtype == dtype

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize(("shift", "expected"), [(0.25, 1.0), (-0.25, 1.0), (0.75, 0.0), (-0.75, 0.0), (1.0, 0.0)])
    def test_convention_nearest_along_the_axis(self, op_name, shift, expected, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.0], [shift], device, dtype)
        out = warp(self._row(device, dtype), matrix, (1, 4), mode="nearest")
        self.assert_close(out, expected * self._row(device, dtype))

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    def test_convention_one_pixel_column(self, op_name, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        column = self._row(device, dtype).transpose(-1, -2)
        shifted = warp(column, self._matrix(op_name, [1.0], [0.0], device, dtype), (4, 1))
        self.assert_close(shifted, torch.zeros_like(column))
        half = warp(column, self._matrix(op_name, [0.5], [0.0], device, dtype), (4, 1))
        self.assert_close(half, 0.5 * column)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    def test_convention_output_larger_than_the_axis(self, op_name, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, dtype)
        zero = torch.zeros_like(row)
        out = warp(row, self._matrix(op_name, [0.0], [1.0], device, dtype), (3, 4))
        self.assert_close(out, torch.cat((zero, row, zero), dim=-2))
        border = warp(row, self._matrix(op_name, [0.0], [1.0], device, dtype), (3, 4), padding_mode="border")
        self.assert_close(border, torch.cat((row, row, row), dim=-2))

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize(
        ("shift", "expected"), [((0.0, 0.0), 5.0), ((1.0, 0.0), 0.0), ((0.0, 1.0), 0.0), ((0.5, 0.5), 1.25)]
    )
    def test_convention_one_pixel_in_both_axes(self, op_name, shift, expected, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        pixel = torch.full((1, 1, 1, 1), 5.0, device=device, dtype=dtype)
        out = warp(pixel, self._matrix(op_name, [shift[0]], [shift[1]], device, dtype), (1, 1))
        self.assert_close(out, torch.full_like(pixel, expected))

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    def test_convention_batch_of_different_matrices(self, op_name, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, dtype)
        matrix = self._matrix(op_name, [0.0, 0.0, 0.0], [0.0, 1.0, 0.5], device, dtype)
        out = warp(row.repeat(3, 1, 1, 1), matrix, (1, 4))
        self.assert_close(out, torch.cat((row, 0 * row, 0.5 * row)))

    def test_convention_shared_affine_serves_the_batch(self, device, dtype):
        rows = torch.cat((self._row(device, dtype), 2 * self._row(device, dtype)))
        matrix = self._matrix("warp_affine", [0.0], [0.5], device, dtype)
        out = kornia.geometry.transform.warp_affine(rows, matrix, (1, 4))
        self.assert_close(out, 0.5 * rows)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize(
        ("padding_mode", "second_row"), [("zeros", "zeros"), ("border", "same"), ("reflection", "same")]
    )
    def test_matches_a_two_row_image(self, op_name, mode, padding_mode, second_row, device, dtype):
        # The only row is the first of two: one whose second row holds the padding of the axis. It samples at the same
        # pixel positions, including those above the first row, so it is the same warp, not one that merely looks close.
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, dtype)
        two_rows = torch.cat((row, torch.zeros_like(row) if second_row == "zeros" else row), dim=-2)
        matrix = torch.tensor(
            [
                [[0.9, 0.2, 0.3], [0.1, 1.1, 0.4], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, -0.3], [-0.2, 0.8, -0.6], [0.0, 0.0, 1.0]],
            ],
            device=device,
            dtype=dtype,
        )
        matrix = matrix[:, :2] if op_name == "warp_affine" else matrix
        kwargs = {"mode": mode, "padding_mode": padding_mode}
        actual = warp(row.repeat(2, 1, 1, 1), matrix, (3, 5), **kwargs)
        expected = warp(two_rows.repeat(2, 1, 1, 1), matrix, (3, 5), **kwargs)
        # Border and reflection keep the single row, so they agree up to the rounding of interpolating two equal rows.
        tolerance = {"atol": 0.0, "rtol": 0.0} if padding_mode == "zeros" else {}
        self.assert_close(actual, expected, **tolerance)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "fill"])
    def test_matches_align_corners_false(self, op_name, padding_mode, device, dtype):
        # The setting the issue names as the expected result. Reflection along the longer axis mirrors differently by
        # design, and only a tie differs in nearest mode, so this compares bilinear under the other modes.
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, dtype)
        matrix = self._matrix(op_name, [0.3], [0.4], device, dtype)
        fill = torch.tensor([9.0], device=device, dtype=dtype) if padding_mode == "fill" else None
        kwargs = {"padding_mode": padding_mode, "fill_value": fill}
        actual = warp(row, matrix, (3, 5), align_corners=True, **kwargs)
        self.assert_close(actual, warp(row, matrix, (3, 5), align_corners=False, **kwargs), low_tolerance=True)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize(
        ("padding_mode", "shift", "expected"),
        [("zeros", 1.0, 0.0), ("zeros", 0.5, 0.5), ("border", 1.0, 1.0), ("fill", 1.0, 0.0)],
    )
    def test_align_corners_false_is_unchanged(self, op_name, padding_mode, shift, expected, device, dtype):
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, dtype)
        matrix = self._matrix(op_name, [0.0], [shift], device, dtype)
        out = warp(row, matrix, (1, 4), padding_mode=padding_mode, align_corners=False)
        self.assert_close(out, expected * row)

    @pytest.mark.parametrize("padding_mode", ["border", "reflection"])
    def test_border_and_reflection_leave_the_source_alone(self, padding_mode, device, dtype):
        # Outside the axis they read the pixel every sample lands on, so they need no pad, nor its kernels.
        row = self._row(device, dtype)
        assert kornia.geometry.transform.imgwarp._pad_one_pixel_axes(row, padding_mode) is row

    @pytest.mark.applies_to(devices=("cpu",), reason="the missing kernel is on the CPU")
    @pytest.mark.parametrize("padding_mode", ["border", "reflection"])
    @pytest.mark.parametrize("cached", [False, True])
    def test_cpu_float16_pixel_homography(self, padding_mode, cached, device):
        # torch 2.5.1 has no float16 CPU replication_pad2d, and the half image reaches the padding here: a hardcoded
        # float16, because no CI job runs that torch at that dtype.
        row = self._row(device, torch.float16)
        homography = torch.eye(3, device=device, dtype=torch.float16)[None]
        homography[0, 1, 2] = 0.5
        warper = kornia.geometry.transform.HomographyWarper(
            1, 4, padding_mode=padding_mode, normalized_coordinates=False, align_corners=True
        )
        if cached:
            warper.precompute_warp_grid(homography)
        self.assert_close(warper(row) if cached else warper(row, homography), row)

    @requires_torchscript
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection", "fill"])
    @pytest.mark.parametrize("shape", [(1, 2, 0, 4), (1, 2, 4, 0), (1, 2, 0, 0), (1, 2, 0, 1), (1, 2, 1, 0)])
    def test_trace_of_an_ordinary_image_rejects_an_empty_axis(self, op_name, padding_mode, shape, device):
        # The pad must keep the axis empty: a pad of 2 there made a nonempty source and returned the padding.
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.2], [0.6], device, torch.float32)

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return warp(image, transform, (3, 4), padding_mode=padding_mode)

        traced = torch.jit.trace(Warp(), (torch.rand(1, 2, 5, 6, device=device), matrix), check_trace=False)
        with pytest.raises(RuntimeError):
            traced(torch.zeros(shape, device=device), matrix)

    @pytest.mark.skipif(not dynamic_export_is_available(), reason=DYNAMIC_EXPORT_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    # "fill" pads its source as "zeros" does, and its mask too: the strict tracer runs it alone.
    @pytest.mark.parametrize(("padding_mode", "strict"), [("zeros", False), ("fill", False), ("fill", True)])
    def test_dynamic_export_rejects_an_empty_axis(self, op_name, padding_mode, strict, device):
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.2], [0.6], device, torch.float32)

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return warp(image, transform, (3, 4), padding_mode=padding_mode)

        dims = {2: torch.export.Dim("H", min=0, max=64), 3: torch.export.Dim("W", min=0, max=64)}
        program = torch.export.export(
            Warp(),
            (torch.rand(1, 2, 5, 6, device=device), matrix),
            dynamic_shapes={"image": dims, "transform": {}},
            strict=strict,
        ).module()
        with pytest.raises(RuntimeError):
            program(torch.zeros(1, 2, 0, 4, device=device), matrix)

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
    def test_capture_keeps_a_zero_channel_source(self, op_name, padding_mode, device):
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.2, 0.2], [0.6, 0.6], device, torch.float32)
        source = torch.zeros(2, 0, 1, 4, device=device)

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return warp(image, transform, (3, 4), padding_mode=padding_mode)

        if torchscript_is_available():
            traced = torch.jit.trace(Warp(), (torch.rand(2, 2, 5, 6, device=device), matrix), check_trace=False)
            assert traced(source, matrix).shape == (2, 0, 3, 4)
        if dynamic_export_is_available():
            dim = torch.export.Dim
            dims = {1: dim("C", min=0, max=8), 2: dim("H", min=1, max=64), 3: dim("W", min=1, max=64)}
            program = torch.export.export(
                Warp(), (torch.rand(2, 2, 5, 6, device=device), matrix), dynamic_shapes={"image": dims, "transform": {}}
            ).module()
            assert program(source, matrix).shape == (2, 0, 3, 4)

    def test_error_about_an_empty_source_names_its_size(self, device, dtype):
        matrix = self._matrix("warp_perspective", [0.0], [0.0], device, dtype)
        source = torch.zeros(1, 2, 0, 1, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="height=0, width=1"):
            kornia.geometry.transform.warp_perspective(source, matrix, (3, 4))

    @pytest.mark.parametrize("shape", [(0, 1, 1, 4), (2, 0, 1, 4)])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection", "fill"])
    def test_empty_source_keeps_its_shape(self, shape, padding_mode, device, dtype):
        # grid_sample accepts an empty batch and a zero channel axis, so the warp does too.
        src = torch.zeros(shape, device=device, dtype=dtype)
        matrix = torch.eye(3, device=device, dtype=dtype)[None].repeat(shape[0], 1, 1)
        fill = torch.zeros(shape[1], device=device, dtype=dtype) if padding_mode == "fill" else None
        out = kornia.geometry.transform.warp_perspective(
            src, matrix, (3, 4), padding_mode=padding_mode, fill_value=fill
        )
        assert out.shape == (shape[0], shape[1], 3, 4)

    @pytest.mark.parametrize("wrt", ["src", "matrix"])
    def test_gradcheck(self, wrt, device):
        row = self._row(device, torch.float64)
        matrix = self._matrix("warp_affine", [0.1], [0.3], device, torch.float64)
        row.requires_grad_(wrt == "src")
        matrix.requires_grad_(wrt == "matrix")
        self.gradcheck(kornia.geometry.transform.warp_affine, (row, matrix, (2, 3)))

    def test_gradient_reaches_the_matrix_along_the_axis(self, device, dtype):
        # The old repetition left the shift along the axis without any gradient.
        row = self._row(device, dtype)
        matrix = self._matrix("warp_affine", [0.0], [0.3], device, dtype).requires_grad_()
        kornia.geometry.transform.warp_affine(row, matrix, (1, 4)).sum().backward()
        assert matrix.grad[0, 1, 2].abs() > 0

    def test_longer_axes_are_not_copied(self, device, dtype):
        # The hot path: no pad, not even an empty one, which would copy the image.
        src = torch.zeros(1, 1, 2, 3, device=device, dtype=dtype)
        assert kornia.geometry.transform.imgwarp._pad_one_pixel_axes(src, "zeros") is src
        volume = torch.zeros(1, 1, 2, 3, 2, device=device, dtype=dtype)
        assert kornia.geometry.transform.imgwarp._pad_one_pixel_axes(volume, "border") is volume

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective", "warp_affine3d", "warp_perspective3d"])
    def test_align_corners_false_leaves_the_source_alone(self, op_name, monkeypatch, device, dtype):
        def unexpected(*_):
            raise AssertionError("align_corners=False must not pad")

        monkeypatch.setattr("kornia.geometry.transform.imgwarp._pad_one_pixel_axes", unexpected)
        warp = getattr(kornia.geometry.transform, op_name)
        volume = op_name.endswith("3d")
        src = torch.ones(1, 1, 1, 1, 1, device=device, dtype=dtype) if volume else self._row(device, dtype)
        rows = 3 if op_name == "warp_affine3d" else 4 if volume else 2 if op_name == "warp_affine" else 3
        matrix = torch.eye(4 if volume else 3, device=device, dtype=dtype)[None][:, :rows]
        warp(src, matrix, (1, 1, 1) if volume else (1, 4), align_corners=False)

    @requires_torchscript
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection", "fill"])
    def test_script(self, op_name, padding_mode, device):
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, torch.float32)
        matrix = self._matrix(op_name, [0.0], [0.5], device, torch.float32)
        scripted = torch.jit.script(warp)
        out = scripted(row, matrix, (1, 4), padding_mode=padding_mode)
        self.assert_close(out, warp(row, matrix, (1, 4), padding_mode=padding_mode), atol=0.0, rtol=0.0)

    @requires_torchscript
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection", "fill"])
    @pytest.mark.parametrize(
        ("trace_shape", "runtime_shape"), [((5, 6), (1, 6)), ((1, 6), (5, 6)), ((5, 1), (5, 6)), ((5, 6), (1, 1))]
    )
    def test_trace_keeps_the_decision(self, op_name, padding_mode, trace_shape, runtime_shape, device):
        # A traced graph holds the size test, so it warps a size the trace did not see as eager does.
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.2], [0.6], device, torch.float32)
        example = torch.rand(1, 2, *trace_shape, device=device)
        runtime = torch.rand(1, 2, *runtime_shape, device=device)
        kwargs = {"padding_mode": padding_mode}

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return warp(image, transform, (3, 4), **kwargs)

        traced = torch.jit.trace(Warp(), (example, matrix), check_trace=False)
        self.assert_close(traced(runtime, matrix), warp(runtime, matrix, (3, 4), **kwargs), low_tolerance=True)

    @pytest.mark.skipif(not dynamic_export_is_available(), reason=DYNAMIC_EXPORT_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    # The strict tracer runs once per path of _pad_one_pixel_axes: "fill" pads its source as "zeros" does, and its mask
    # too, and "border" returns the source as "reflection" does.
    @pytest.mark.parametrize(
        ("padding_mode", "strict"),
        [
            ("zeros", False),
            ("border", False),
            ("reflection", False),
            ("fill", False),
            ("fill", True),
            ("border", True),
        ],
    )
    def test_dynamic_export_has_no_guard_on_the_size(self, op_name, padding_mode, strict, device):
        # A Python test of the size would be a guard of the exported program, which would reject the other side of it.
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.2], [0.6], device, torch.float32)

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return warp(image, transform, (3, 4), padding_mode=padding_mode)

        dims = {2: torch.export.Dim("H", min=1, max=64), 3: torch.export.Dim("W", min=1, max=64)}
        program = torch.export.export(
            Warp(),
            (torch.rand(1, 2, 5, 6, device=device), matrix),
            dynamic_shapes={"image": dims, "transform": {}},
            strict=strict,
        ).module()
        for shape in [(1, 6), (5, 1), (1, 1), (5, 6), (7, 9)]:
            runtime = torch.rand(1, 2, *shape, device=device)
            expected = warp(runtime, matrix, (3, 4), padding_mode=padding_mode)
            self.assert_close(program(runtime, matrix), expected, low_tolerance=True)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("strict", [False, True])
    def test_static_export_of_a_one_pixel_source(self, op_name, strict, device):
        warp = getattr(kornia.geometry.transform, op_name)
        row = self._row(device, torch.float32)
        matrix = self._matrix(op_name, [0.0], [1.0], device, torch.float32)

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return warp(image, transform, (1, 4))

        program = torch.export.export(Warp(), (row, matrix), strict=strict).module()
        self.assert_close(program(row, matrix), torch.zeros_like(row))

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_static_export_of_longer_axes_holds_no_pad_of_the_image(self, device):
        image = torch.rand(1, 2, 3, 4, device=device)
        matrix = self._matrix("warp_affine", [0.0], [1.0], device, torch.float32)

        class Warp(torch.nn.Module):
            def forward(self, image, transform):
                return kornia.geometry.transform.warp_affine(image, transform, (3, 4))

        program = torch.export.export(Warp(), (image, matrix), strict=False)
        image_node = program.graph_signature.input_specs[0].arg.name
        pads = [node for node in program.graph.nodes if "pad" in node.name and node.args[0].name == image_node]
        assert not pads

    @pytest.mark.parametrize("op_name", ["warp_affine", "warp_perspective"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection", "fill"])
    def test_dynamo(self, op_name, padding_mode, device, dtype, torch_optimizer, optimizer_backend):
        if optimizer_backend == "jit":
            pytest.skip("TorchScript cannot compile this closure")
        warp = getattr(kornia.geometry.transform, op_name)
        matrix = self._matrix(op_name, [0.2], [0.6], device, dtype)

        def op(image, transform):
            return warp(image, transform, (3, 4), padding_mode=padding_mode)

        compiled = torch_optimizer(op)
        for shape in [(1, 4), (4, 1), (1, 1), (5, 6)]:
            image = torch.rand(1, 2, *shape, device=device, dtype=dtype)
            self.assert_close(compiled(image, matrix), op(image, matrix))


class TestAffineRotationSignWarning4408(BaseTester):
    """Direct affine-composer calls with non-zero angles warn ahead of the sign flip (#4408)."""

    @staticmethod
    def _composer_inputs(dim, device, dtype):
        fn = getattr(kornia.geometry.transform, f"get_affine_matrix{dim}d")
        center = torch.zeros(1, dim, device=device, dtype=dtype)
        angle = torch.tensor([30.0] if dim == 2 else [[0.0, 0.0, 30.0]], device=device, dtype=dtype)
        return fn, (torch.zeros_like(center), center, torch.ones_like(center), angle)

    @pytest.mark.applies_to(devices=("cpu",), reason="FX capture needs no accelerator")
    @pytest.mark.parametrize("dim", [2, 3])
    @pytest.mark.parametrize("mode", ["real", "fake", "symbolic"])
    def test_fx_capture(self, device, dtype, dim, mode):
        from torch.fx.experimental.proxy_tensor import make_fx

        fn, args = self._composer_inputs(dim, device, dtype)
        with pytest.warns(FutureWarning, match="4408"):
            expected = fn(*args)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", ".*4408", FutureWarning)

            # Give FX exactly the four inputs being traced, omitting the optional shear arguments.
            def compose(translations, center, scale, angles):
                return fn(translations, center, scale, angles)

            traced = make_fx(compose, tracing_mode=mode)(*args)
        self.assert_close(traced(*args), expected)

    @pytest.mark.applies_to(devices=("cpu",), reason="FakeTensorMode simulates CPU tensors")
    @pytest.mark.parametrize("dim", [2, 3])
    def test_fake_tensor_without_tracer(self, device, dtype, dim):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), warnings.catch_warnings():
            warnings.filterwarnings("error", ".*4408", FutureWarning)
            fn, args = self._composer_inputs(dim, device, dtype)
            assert fn(*args).shape == (1, dim + 1, dim + 1)

    def test_vmap_over_3d_angles(self, device, dtype):
        # Try different rotations about the same center without batching the other parameters.
        center = torch.zeros(1, 3, device=device, dtype=dtype)
        translations = torch.zeros_like(center)
        scale = torch.ones_like(center)
        angles = torch.tensor([[[10.0, 0.0, 0.0]], [[0.0, 0.0, -30.0]]], device=device, dtype=dtype)

        def compose(angle):
            return kornia.geometry.transform.get_affine_matrix3d(translations, center, scale, angle)

        with pytest.warns(FutureWarning, match="4408"):
            expected = torch.stack([compose(angle) for angle in angles])
        with warnings.catch_warnings():
            warnings.filterwarnings("error", ".*4408", FutureWarning)
            actual = torch.vmap(compose)(angles)
        self.assert_close(actual, expected)

    @pytest.mark.applies_to(devices=("cuda",), reason="CUDA graphs need a CUDA device")
    @pytest.mark.parametrize("dim", [2, 3])
    def test_cuda_graph_capture(self, device, dtype, dim):
        fn, args = self._composer_inputs(dim, device, dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), pytest.warns(FutureWarning, match="4408"):
            expected = fn(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = fn(*args)
        graph.replay()
        self.assert_close(captured, expected)

    def test_get_affine_matrix2d_warns_only_for_nonzero_angle(self, device, dtype):
        translations = torch.zeros(2, 2, device=device, dtype=dtype)
        center = torch.zeros(2, 2, device=device, dtype=dtype)
        scale = torch.ones(2, 2, device=device, dtype=dtype)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            zero_mat = kornia.geometry.transform.get_affine_matrix2d(
                translations, center, scale, torch.tensor([0.0, -0.0], device=device, dtype=dtype)
            )
            empty_mat = kornia.geometry.transform.get_affine_matrix2d(
                translations[:0], center[:0], scale[:0], torch.empty(0, device=device, dtype=dtype)
            )
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]
        self.assert_close(zero_mat, torch.eye(3, device=device, dtype=dtype).expand(2, 3, 3))
        assert empty_mat.shape == (0, 3, 3)

        with pytest.warns(FutureWarning, match=r"get_affine_matrix2d.*kornia#4408"):
            mixed = kornia.geometry.transform.get_affine_matrix2d(
                translations, center, scale, torch.tensor([0.0, 30.0], device=device, dtype=dtype)
            )

        # Independent reference vectors for +30 deg (current clockwise) vs -30 deg (future counter-clockwise).
        # cos(30 deg) = sqrt(3)/2 = 0.8660254037844386, sin(30 deg) = 0.5.
        expected_cw = torch.tensor(
            [[0.8660254037844386, -0.5, 0.0], [0.5, 0.8660254037844386, 0.0], [0.0, 0.0, 1.0]],
            device=device,
            dtype=dtype,
        )
        expected_ccw = torch.tensor(
            [[0.8660254037844386, 0.5, 0.0], [-0.5, 0.8660254037844386, 0.0], [0.0, 0.0, 1.0]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(mixed[0], torch.eye(3, device=device, dtype=dtype))
        self.assert_close(mixed[1], expected_cw)

        with pytest.warns(FutureWarning, match=r"get_affine_matrix2d.*positive angles clockwise.*kornia#4408"):
            negated = kornia.geometry.transform.get_affine_matrix2d(
                translations[:1], center[:1], scale[:1], torch.tensor([-30.0], device=device, dtype=dtype)
            )
        self.assert_close(negated[0], expected_ccw)
        rot = kornia.geometry.transform.get_rotation_matrix2d(
            center[:1], torch.tensor([30.0], device=device, dtype=dtype), scale[:1]
        )
        self.assert_close(negated[0, :2], rot[0])

    def test_get_affine_matrix3d_warns_only_for_nonzero_angles(self, device, dtype):
        translations = torch.zeros(2, 3, device=device, dtype=dtype)
        center = torch.zeros(2, 3, device=device, dtype=dtype)
        scale = torch.ones(2, 3, device=device, dtype=dtype)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            zero_mat = kornia.geometry.transform.get_affine_matrix3d(
                translations, center, scale, torch.zeros(2, 3, device=device, dtype=dtype)
            )
            empty_mat = kornia.geometry.transform.get_affine_matrix3d(
                translations[:0], center[:0], scale[:0], torch.empty(0, 3, device=device, dtype=dtype)
            )
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]
        self.assert_close(zero_mat, torch.eye(4, device=device, dtype=dtype).expand(2, 4, 4))
        assert empty_mat.shape == (0, 4, 4)

        angles = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 30.0]], device=device, dtype=dtype)
        with pytest.warns(FutureWarning, match=r"get_affine_matrix3d.*kornia#4408"):
            mixed = kornia.geometry.transform.get_affine_matrix3d(translations, center, scale, angles)

        # Independent reference vectors for Rz(-30 deg) (current) vs right-handed Rz(+30 deg) (future).
        expected_current = torch.tensor(
            [
                [0.8660254037844386, 0.5, 0.0, 0.0],
                [-0.5, 0.8660254037844386, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        expected_future = torch.tensor(
            [
                [0.8660254037844386, -0.5, 0.0, 0.0],
                [0.5, 0.8660254037844386, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(mixed[0], torch.eye(4, device=device, dtype=dtype))
        self.assert_close(mixed[1], expected_current)

        with pytest.warns(FutureWarning, match=r"get_affine_matrix3d.*kornia#4408"):
            negated = kornia.geometry.transform.get_affine_matrix3d(
                translations[:1],
                center[:1],
                scale[:1],
                torch.tensor([[0.0, 0.0, -30.0]], device=device, dtype=dtype),
            )
        self.assert_close(negated[0], expected_future)
        proj = kornia.geometry.transform.get_projective_transform(
            center[:1], torch.tensor([[0.0, 0.0, 30.0]], device=device, dtype=dtype), scale[:1]
        )
        self.assert_close(negated[0, :3], proj[0])

    def test_affine_module_and_rotate_do_not_warn(self, device, dtype):
        img = torch.zeros(1, 1, 7, 7, device=device, dtype=dtype)
        img[..., 1, 4] = 1.0
        angle = torch.tensor([90.0], device=device, dtype=dtype)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            out_affine = kornia.geometry.transform.Affine(angle=angle)(img)
            out_rotate = kornia.geometry.transform.rotate(img, angle)
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]
        # Both stay counter-clockwise: (row 1, col 4) -> (row 2, col 1).
        assert out_affine[0, 0].argmax().item() == 2 * 7 + 1
        assert out_rotate[0, 0].argmax().item() == 2 * 7 + 1

    def test_invalid_inputs_raise_without_warning(self, device, dtype):
        bad = torch.zeros(2, 2, device=device, dtype=dtype)
        angle2 = torch.tensor([30.0, 30.0], device=device, dtype=dtype)
        angles3 = torch.tensor([[0.0, 0.0, 30.0]], device=device, dtype=dtype)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            with pytest.raises((ValueError, ShapeError)):
                kornia.geometry.transform.get_affine_matrix2d(bad, bad[:1], bad, angle2)
            with pytest.raises((ValueError, ShapeError)):
                kornia.geometry.transform.get_affine_matrix3d(
                    torch.zeros(1, 3, device=device, dtype=dtype),
                    torch.zeros(1, 3, device=device, dtype=dtype),
                    torch.ones(2, 2, device=device, dtype=dtype),
                    angles3,
                )
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]

    @pytest.mark.device_agnostic
    def test_meta_tensors_do_not_warn_or_fail(self):
        translations2 = torch.empty(1, 2, device="meta")
        center2 = torch.empty(1, 2, device="meta")
        scale2 = torch.empty(1, 2, device="meta")
        angle2 = torch.empty(1, device="meta")
        translations3 = torch.empty(1, 3, device="meta")
        center3 = torch.empty(1, 3, device="meta")
        scale3 = torch.empty(1, 3, device="meta")
        angles3 = torch.empty(1, 3, device="meta")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            m2 = kornia.geometry.transform.get_affine_matrix2d(translations2, center2, scale2, angle2)
            m3 = kornia.geometry.transform.get_affine_matrix3d(translations3, center3, scale3, angles3)
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]
        assert m2.shape == (1, 3, 3)
        assert m3.shape == (1, 4, 4)

    @pytest.mark.parametrize("dim", [2, 3])
    def test_dynamo(self, device, dtype, torch_optimizer, optimizer_backend, dim):
        if optimizer_backend == "jit":
            pytest.skip("TorchScript does not compile get_affine_matrix2d / angle_to_rotation_matrix")
        fn, args = self._composer_inputs(dim, device, dtype)
        with pytest.warns(FutureWarning, match="4408"):
            expected = fn(*args)

        op = torch_optimizer(fn)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            actual = op(*args)
        self.assert_close(actual, expected)
        # --optimizer=all includes "" and None, which leave the composer in eager mode.
        sign_warnings = [w for w in caught if issubclass(w.category, FutureWarning) and "4408" in str(w.message)]
        assert len(sign_warnings) == (0 if optimizer_backend else 1)


class TestProjectionFromRt(BaseTester):
    @pytest.mark.parametrize("leading_dims", [(), (2,), (2, 2)])
    def test_convention_last_column_is_the_translation(self, leading_dims, device, dtype):
        # Two different rotations and translations, so a batch that repeats one sample cannot pass.
        rmat = torch.tensor(
            [
                [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            ],
            device=device,
            dtype=dtype,
        )
        tvec = torch.tensor([[[1.0], [2.0], [3.0]], [[-1.0], [0.0], [2.0]]], device=device, dtype=dtype)
        expected = torch.tensor(
            [
                [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0]],
                [[1.0, 0.0, 0.0, -1.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 2.0]],
            ],
            device=device,
            dtype=dtype,
        )
        if not leading_dims:
            rmat, tvec, expected = rmat[0], tvec[0], expected[0]
        elif len(leading_dims) == 2:
            rmat = rmat.expand(*leading_dims, 3, 3)
            tvec = tvec.expand(*leading_dims, 3, 1)
            expected = expected.expand(*leading_dims, 3, 4)
        proj = kornia.geometry.projection_from_Rt(rmat, tvec)
        assert proj.shape == expected.shape
        self.assert_close(proj, expected)

    def test_convention_rotates_then_translates_a_point(self, device, dtype):
        # [R | t] applied to a homogeneous point is R @ p + t: the translation comes after the rotation.
        rmat = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
        tvec = torch.tensor([[1.0], [2.0], [3.0]], device=device, dtype=dtype)
        points = torch.tensor([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0], [0.0, 0.0, 0.0]], device=device, dtype=dtype)
        homogeneous = torch.cat([points, torch.ones(3, 1, device=device, dtype=dtype)], -1)
        expected = torch.tensor([[-1.0, 3.0, 6.0], [-4.0, -2.0, -3.0], [1.0, 2.0, 3.0]], device=device, dtype=dtype)
        proj = kornia.geometry.projection_from_Rt(rmat, tvec)
        self.assert_close((proj @ homogeneous.transpose(-2, -1)).transpose(-2, -1), expected)

    def test_two_leading_dimensions_keep_each_translation(self, device, dtype):
        rmat = torch.eye(3, device=device, dtype=dtype).expand(2, 2, 3, 3)
        tvec = torch.arange(12.0, device=device, dtype=dtype).reshape(2, 2, 3, 1)
        expected_last_column = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]],
            device=device,
            dtype=dtype,
        )

        proj = kornia.geometry.projection_from_Rt(rmat, tvec)

        assert proj.shape == (2, 2, 3, 4)
        self.assert_close(proj[..., :3], rmat)
        self.assert_close(proj[..., 3], expected_last_column)

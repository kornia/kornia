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

import contextlib

import pytest
import torch
from torch.autograd import forward_ad

from kornia.core.exceptions import ShapeError, TypeCheckError
from kornia.geometry import solvers
from kornia.geometry.solvers.homogeneous import _null_space_lu

from testing.base import BaseTester

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rank3_matrix(null_vec: torch.Tensor, device, dtype) -> torch.Tensor:
    """Build a 3x4 matrix whose null space is spanned by *null_vec*.

    Strategy: start from the 4x4 identity, set the last row to *null_vec* so
    it becomes linearly dependent, then take the first three rows scaled by
    small random factors.  The result has rank 3 and its null vector is
    proportional to *null_vec*.
    """
    # Build the 4x4 matrix whose columns span the orthogonal complement of null_vec.
    # We use a Gram-Schmidt orthonormalisation relative to null_vec.
    # move, then cast: a single .to("cpu", torch.float64) from MPS returns zeros on torch 2.14
    n = null_vec.cpu().double()
    n = n / n.norm()

    # Start from the standard basis and remove the component along n.
    basis = torch.eye(4, dtype=torch.float64)
    vecs = []
    for i in range(4):
        v = basis[i] - (basis[i] @ n) * n
        if v.norm() > 1e-6:
            # Orthogonalise against already accepted vectors.
            for u in vecs:
                v = v - (v @ u) * u
            if v.norm() > 1e-6:
                vecs.append(v / v.norm())
        if len(vecs) == 3:
            break

    A = torch.stack(vecs, dim=0).to(device=device, dtype=dtype)  # (3, 4)
    return A.unsqueeze(0)  # (1, 3, 4)


class TestNullVector3x4(BaseTester):
    # ------------------------------------------------------------------
    # Smoke
    # ------------------------------------------------------------------

    def test_smoke(self, device, dtype):
        A = torch.rand(1, 3, 4, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A)
        assert v.shape == (1, 4)

    # ------------------------------------------------------------------
    # Cardinality / shape
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("batch", [1, 2, 4, 8])
    def test_cardinality_batch(self, batch, device, dtype):
        A = torch.rand(batch, 3, 4, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A)
        assert v.shape == (batch, 4)

    @pytest.mark.parametrize("extra", [(2, 3), (5,)])
    def test_cardinality_leading_dims(self, extra, device, dtype):
        A = torch.rand(*extra, 3, 4, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A)
        assert v.shape == (*extra, 4)

    def test_cardinality_unbatched(self, device, dtype):
        A = torch.rand(3, 4, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A)
        assert v.shape == (4,)

    # ------------------------------------------------------------------
    # Exception / input validation
    # ------------------------------------------------------------------

    def test_exception_wrong_rows(self, device, dtype):
        with pytest.raises(ShapeError):
            solvers.null_vector_3x4(torch.rand(1, 4, 4, device=device, dtype=dtype))

    def test_exception_wrong_cols(self, device, dtype):
        with pytest.raises(ShapeError):
            solvers.null_vector_3x4(torch.rand(1, 3, 3, device=device, dtype=dtype))

    def test_exception_1d(self, device, dtype):
        with pytest.raises(ShapeError):
            solvers.null_vector_3x4(torch.rand(4, device=device, dtype=dtype))

    def test_exception_not_tensor(self):
        with pytest.raises(TypeCheckError):
            solvers.null_vector_3x4([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    # ------------------------------------------------------------------
    # Known null vectors (hand-computed)
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "A_data, expected_null",
        [
            # Standard basis: last column is free → null vector is e4 = [0,0,0,1].
            (
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                [0.0, 0.0, 0.0, -1.0],  # sign comes from cofactor; direction only
            ),
            # A = [[1,0,0,1],[0,1,0,1],[0,0,1,1]] → null = [1,1,1,-1].
            (
                [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
                [1.0, 1.0, 1.0, -1.0],
            ),
            # A = [[2,0,0,0],[0,3,0,0],[0,0,5,0]] → null = [0,0,0,1] (up to sign/scale).
            (
                [[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]],
                [0.0, 0.0, 0.0, -30.0],
            ),
        ],
    )
    def test_known_null_vectors(self, A_data, expected_null, device, dtype):
        A = torch.tensor([A_data], device=device, dtype=dtype)  # (1, 3, 4)
        expected = torch.tensor([expected_null], device=device, dtype=dtype)  # (1, 4)
        v = solvers.null_vector_3x4(A)
        # Compare direction (ratio of corresponding components, ignoring global sign).
        # Normalise both and check |cos θ| ≈ 1.
        v_n = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        e_n = expected / expected.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        cos_theta = (v_n * e_n).sum(dim=-1).abs()
        self.assert_close(cos_theta, torch.ones_like(cos_theta), atol=1e-4, rtol=1e-4)

    # ------------------------------------------------------------------
    # Residual: A @ v must be (close to) zero
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "null_vec",
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -2.0, 3.0, -4.0],
            [0.5, 0.5, -0.5, 0.5],
        ],
    )
    def test_residual_near_zero(self, null_vec, device, dtype):
        """A @ null_vector_3x4(A) must be (close to) zero for any rank-3 A."""
        nv = torch.tensor(null_vec, dtype=torch.float64)
        A = _make_rank3_matrix(nv, device=device, dtype=dtype)  # (1, 3, 4)
        v = solvers.null_vector_3x4(A)  # (1, 4)
        residual = (A @ v.unsqueeze(-1)).squeeze(-1)  # (1, 3)
        atol = {torch.float16: 1e-1, torch.bfloat16: 1e-1, torch.float32: 1e-4}.get(dtype, 1e-8)
        self.assert_close(residual, torch.zeros_like(residual), atol=atol, rtol=0.0)

    def test_residual_random_batch(self, device, dtype):
        """Batch of random rank-3 matrices: residual should vanish."""
        torch.manual_seed(42)
        B = 16
        null_vecs = torch.randn(B, 4)
        As = torch.cat([_make_rank3_matrix(null_vecs[i], device=device, dtype=dtype) for i in range(B)], dim=0)
        vs = solvers.null_vector_3x4(As)
        residuals = (As @ vs.unsqueeze(-1)).squeeze(-1)  # (B, 3)
        atol = {torch.float16: 5e-1, torch.bfloat16: 5e-1, torch.float32: 1e-3}.get(dtype, 1e-7)
        self.assert_close(residuals, torch.zeros_like(residuals), atol=atol, rtol=0.0)

    # ------------------------------------------------------------------
    # Direction recovery: null vector matches the known one up to scale
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("seed", [0, 7, 42])
    def test_direction_recovery(self, seed, device, dtype):
        """The returned vector must be collinear with the true null vector."""
        torch.manual_seed(seed)
        null_vec = torch.randn(4)
        A = _make_rank3_matrix(null_vec, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A).squeeze(0)  # (4,)

        v_n = v / v.norm().clamp(min=1e-8)
        nv_t = null_vec.to(device=device, dtype=dtype)
        nv_n = nv_t / nv_t.norm().clamp(min=1e-8)

        cos_theta = (v_n * nv_n).sum().abs()
        atol = {torch.float16: 1e-1, torch.bfloat16: 1e-1, torch.float32: 5e-4}.get(dtype, 1e-8)
        self.assert_close(cos_theta, cos_theta.new_ones(()), atol=atol, rtol=0.0)

    # ------------------------------------------------------------------
    # Dtype and device consistency
    # ------------------------------------------------------------------

    def test_output_dtype_matches_input(self, device, dtype):
        A = torch.rand(2, 3, 4, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A)
        assert v.dtype == dtype

    def test_output_device_matches_input(self, device, dtype):
        A = torch.rand(2, 3, 4, device=device, dtype=dtype)
        v = solvers.null_vector_3x4(A)
        assert v.device == A.device

    # ------------------------------------------------------------------
    # Gradcheck
    # ------------------------------------------------------------------

    def test_gradcheck(self, device):
        # Use a well-conditioned rank-3 matrix to keep gradients stable.
        nv = torch.tensor([1.0, -2.0, 3.0, -4.0])
        A = _make_rank3_matrix(nv, device=device, dtype=torch.float64)
        A = A.detach().requires_grad_(True)
        self.gradcheck(solvers.null_vector_3x4, (A,), raise_exception=True, fast_mode=True)

    # ------------------------------------------------------------------
    # Dynamo / torch.compile
    # ------------------------------------------------------------------

    def test_dynamo(self, device, dtype, torch_optimizer):
        A = torch.rand(4, 3, 4, device=device, dtype=dtype)
        op = solvers.null_vector_3x4
        op_compiled = torch_optimizer(op)
        self.assert_close(op_compiled(A), op(A), atol=1e-5, rtol=1e-5)

    # ------------------------------------------------------------------
    # Module (no nn.Module wrapper — use function call form)
    # ------------------------------------------------------------------

    def test_module(self, device, dtype):
        # null_vector_3x4 is a plain function; verify it is importable from the
        # top-level kornia.geometry.solvers namespace.
        import kornia.geometry.solvers as s

        assert hasattr(s, "null_vector_3x4")
        A = torch.rand(1, 3, 4, device=device, dtype=dtype)
        v = s.null_vector_3x4(A)
        assert v.shape == (1, 4)


class TestConventionNullVector3x4(BaseTester):
    def test_convention_null_vector_3x4_cofactor_sign(self, device, dtype):
        def null(rows):
            return solvers.null_vector_3x4(torch.tensor(rows, device=device, dtype=dtype))

        def expect(values):
            return torch.tensor(values, device=device, dtype=dtype)

        identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        # v_j = (-1)^j det(A without column j): [I | 0] gives [0, 0, 0, -1], not the unit vector +e4, and the vector
        # is not normalised (2 [I | 0] gives -8 e4).
        self.assert_close(null(identity), expect([0.0, 0.0, 0.0, -1.0]))
        self.assert_close(null([[2.0 * x for x in row] for row in identity]), expect([0.0, 0.0, 0.0, -8.0]))
        # A generic integer matrix: the cofactors are exact in every dtype. |v| = sqrt(2896), where an SVD's null
        # vector has unit norm and an arbitrary sign.
        A = [[2.0, -1.0, 0.0, 3.0], [1.0, 3.0, -2.0, 0.0], [0.0, 1.0, 4.0, -1.0]]
        self.assert_close(null(A), expect([40.0, -16.0, -4.0, -32.0]))
        # Swapping two rows flips the sign; a rank-2 matrix gives the zero vector.
        self.assert_close(null([A[1], A[0], A[2]]), expect([-40.0, 16.0, 4.0, 32.0]))
        rank2 = [A[0], A[1], [a + 2.0 * b for a, b in zip(A[0], A[1])]]
        self.assert_close(null(rank2), expect([0.0, 0.0, 0.0, 0.0]))


class TestNullSpaceLU(BaseTester):
    """``_null_space_lu``, the batched null space behind the seven-, eight- and four-point minimal solvers."""

    @staticmethod
    def _assert_null_vectors(A, basis):
        # Finite, linearly independent columns that A annihilates. The residual alone would accept a zero or a
        # duplicated column.
        assert basis.shape == (A.shape[0], A.shape[2], A.shape[2] - A.shape[1])
        assert torch.isfinite(basis).all()
        tolerance = 10 * torch.finfo(basis.dtype).eps
        A, basis = A.detach().cpu().double(), basis.detach().cpu().double()
        norm = basis.norm(dim=1, keepdim=True)
        assert (norm > 0).all()
        basis = basis / norm
        assert torch.linalg.svdvals(basis).amin() > 1e-2
        residual = (A @ basis).norm(dim=1) / torch.linalg.matrix_norm(A)[:, None].clamp_min(torch.finfo(A.dtype).tiny)
        assert residual.amax() < tolerance

    @pytest.mark.applies_to(devices=("mps",), dtypes=("float32",), reason="MPS float32 regression")
    @pytest.mark.parametrize("rows", [7, 8])
    @pytest.mark.parametrize("batch_size", [1, 32])
    def test_mps_matches_cpu(self, device, dtype, rows, batch_size, monkeypatch):
        generator = torch.Generator().manual_seed(0)
        A = torch.randn(batch_size, rows, 9, generator=generator, dtype=dtype)
        expected = _null_space_lu(A)
        solve_triangular = torch.linalg.solve_triangular
        calls = []

        def check_layout(square, rhs, **kwargs):
            assert square.device == rhs.device == device
            assert square.is_contiguous()
            assert rhs.is_contiguous()
            calls.append(True)
            return solve_triangular(square, rhs, **kwargs)

        # Newer MPS kernels handle strides, so also guard the layout needed by older releases.
        monkeypatch.setattr(torch.linalg, "solve_triangular", check_layout)
        actual = _null_space_lu(A.to(device))
        assert calls == [True]
        assert actual.device == device
        assert actual.dtype == dtype
        actual = actual.cpu()
        actual = actual / actual.norm(dim=1, keepdim=True)
        expected = expected / expected.norm(dim=1, keepdim=True)
        self.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        self.assert_close(A @ actual, torch.zeros(batch_size, rows, 9 - rows, dtype=dtype), atol=1e-5, rtol=0)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="no backend factorizes half precision; callers promote to float32"
    )
    @pytest.mark.parametrize("rows", [7, 8])
    def test_matches_svd_subspace(self, device, dtype, rows):
        A = torch.randn(64, rows, 9, device=device, dtype=dtype)
        basis = _null_space_lu(A)
        assert basis.shape == (64, 9, 9 - rows)
        basis = basis / basis.norm(dim=1, keepdim=True)
        self.assert_close((A @ basis).abs().amax(), torch.zeros((), device=device, dtype=dtype), atol=1e-5, rtol=0)
        # The same subspace as the SVD's null space: projecting onto it keeps the basis.
        null = torch.linalg.svd(A.cpu().double(), full_matrices=True)[2][:, rows:].mT
        projected = null @ (null.mT @ basis.cpu().double())
        self.assert_close(projected, basis.cpu().double(), atol=1e-5, rtol=0)

    def test_rank_deficient_stays_in_null_space(self, device):
        # Zero rows, as a zero-weight correspondence gives the DLT design matrix: the unit triangular factor the
        # basis is solved from stays regular, so the vectors are finite and still annihilated by A.
        A = torch.randn(3, 8, 9, device=device, dtype=torch.float32)
        A[0, 6:] = 0
        A[1, 4:] = 0
        A[2] = 0
        basis = _null_space_lu(A, rank_deficient_basis=True)
        assert torch.isfinite(basis).all()
        basis = basis / basis.norm(dim=1, keepdim=True)
        assert (A @ basis).abs().amax() < 1e-5

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="no backend factorizes half precision; callers promote to float32"
    )
    @pytest.mark.parametrize("rows", [7, 8])
    def test_square_cuda_factorization_matches_non_square(self, device, dtype, rows):
        # Without a gradient, CUDA factorizes A^T padded with zero columns to a square matrix in one batched kernel
        # instead of the non-square one, which rank_deficient_basis keeps. On full-rank matrices, including badly
        # scaled columns, the two give the same basis to rounding. A repeated row leaves a larger null space, from
        # which rounding picks the basis, so each one is checked on its own.
        generator = torch.Generator().manual_seed(rows)
        A = torch.randn(256, rows, 9, generator=generator, dtype=torch.float64)
        A[64:128] *= torch.logspace(-6, 6, 9, dtype=torch.float64)
        A[128:192, 3] = A[128:192, 1]
        A = A.to(device, dtype)
        expected = _null_space_lu(A, rank_deficient_basis=True)
        actual = _null_space_lu(A)
        full_rank = torch.ones(256, dtype=torch.bool, device=device)
        full_rank[128:192] = False
        self.assert_close(actual[full_rank], expected[full_rank])
        self._assert_null_vectors(A, actual)
        self._assert_null_vectors(A, expected)
        # A gradient keeps the non-square factorization: the padded square matrix is singular.
        assert torch.equal(_null_space_lu(A.requires_grad_()).detach(), expected)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="no backend factorizes half precision; callers promote to float32"
    )
    def test_square_cuda_factorization_under_function_transforms(self, device, dtype, monkeypatch):
        # torch.func.vmap takes the square factorization, as the plain call does; torch.func.grad, whose inputs
        # require a gradient, and every forward-mode tangent keep the non-square one, since the padded square
        # matrix is singular and its derivatives are not finite.
        generator = torch.Generator().manual_seed(1)
        A = torch.randn(6, 8, 9, generator=generator, dtype=torch.float64).to(device, dtype)
        tangent = torch.randn(6, 8, 9, generator=generator, dtype=torch.float64).to(device, dtype)
        expected = _null_space_lu(A)
        self.assert_close(expected, _null_space_lu(A, rank_deficient_basis=True))
        assert torch.equal(torch.func.vmap(_null_space_lu)(A[:, None]), expected[:, None])
        grad = torch.func.grad(lambda a: _null_space_lu(a).sum())(A)
        self.assert_close(grad, torch.func.grad(lambda a: _null_space_lu(a, rank_deficient_basis=True).sum())(A))
        assert torch.isfinite(grad).all()
        # vmap's batching wrapper hides requires_grad: the vmapped call still has to keep the non-square call.
        leaf = A.clone().requires_grad_()
        (vmapped_grad,) = torch.autograd.grad(torch.func.vmap(_null_space_lu)(leaf[:, None]).sum(), leaf)
        self.assert_close(vmapped_grad, grad)

        factorized = []
        lu_factor_ex = torch.linalg.lu_factor_ex

        def record_shape(matrix, *args, **kwargs):
            factorized.append(tuple(matrix.shape[-2:]))
            return lu_factor_ex(matrix, *args, **kwargs)

        monkeypatch.setattr(torch.linalg, "lu_factor_ex", record_shape)
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(A, tangent)
            # torch.lu_unpack has no working forward derivative on torch 2.15; only the factorization is pinned.
            with contextlib.suppress(RuntimeError):
                _null_space_lu(dual)
        with contextlib.suppress(RuntimeError):
            torch.func.jvp(_null_space_lu, (A,), (tangent,))
        assert factorized == [(9, 8), (9, 8)]

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"), reason="no backend factorizes half precision; callers promote to float32"
    )
    def test_square_cuda_factorization_rank_deficient(self, device, dtype):
        # The batched square kernel stops at the first exactly zero pivot, where the non-square factorization skips
        # the column: a zero pivot before the last column (zero rows above the last) reports the matrix as NaN on
        # CUDA without a gradient, and a zero last row, the last pivot, still gives a null vector.
        generator = torch.Generator().manual_seed(0)
        A = torch.randn(5, 8, 9, generator=generator, dtype=torch.float64).to(device, dtype)
        A[0, 0] = 0
        A[1, 3] = 0
        A[2] = 0
        A[3, 7] = 0
        expected = _null_space_lu(A, rank_deficient_basis=True)
        self._assert_null_vectors(A, expected)
        actual = _null_space_lu(A)
        if device.type == "cuda":
            assert torch.isnan(actual[:3]).all()
            self._assert_null_vectors(A[3:], actual[3:])
            self.assert_close(actual[4:], expected[4:])
        else:
            assert torch.equal(actual, expected)
        assert torch.equal(_null_space_lu(A.requires_grad_()).detach(), expected)

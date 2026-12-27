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

"""Essential matrices: estimate them, convert from and to other models, recover the pose."""

from typing import Any, Optional, Tuple, Union

import torch

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SAME_SHAPE, KORNIA_CHECK_SHAPE
from kornia.core.ops import eye_like, vec_like
from kornia.core.utils import (
    _at_least_float32,
    _autocast_disabled,
    _caller_autocast_on,
    _det_perm_closed_form,
    _needs_derivatives,
    _reconcile_under_autocast,
    _right_singular_vector,
    _torch_svd_cast,
    _torch_svd_in_work_dtype,
    _torch_svd_right,
)
from kornia.geometry.solvers.homogeneous import _null_space_householder
from kornia.geometry.solvers.polynomial_solver import T_deg1, T_deg2

from .fundamental import _epipolar_design_rows, _hat_basis, _sampson_cost, _sampson_normal_equations, _solve_dtype
from .numeric import cross_product_matrix, matrix_cofactor_tensor
from .projection import depth_from_point, projection_from_KRt
from .triangulation import triangulate_points

__all__ = [
    "decompose_essential_matrix",
    "decompose_essential_matrix_no_svd",
    "essential_from_Rt",
    "essential_from_fundamental",
    "find_essential",
    "motion_from_essential",
    "motion_from_essential_choose_solution",
    "project_to_essential",
    "relative_camera_motion",
]


def run_5point(points1: torch.Tensor, points2: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    r"""Compute the essential matrix using the 5-point algorithm from Nister.

    The linear system is solved by Nister's 5-point algorithm [@nister2004efficient],
    and the solver implemented referred to [@barath2020magsac++][@wei2023generalized][@wang2023vggsfm].

    Args:
        points1: A set of calibrated points in the first image with a tensor shape ``(B, N, 2)``, ``N >= 5``.
        points2: A set of points in the second image with a tensor shape ``(B, N, 2)``, ``N >= 5``.
        weights: Not used, kept for compatibility, including for :math:`N > 5`. Positive weights leave the null
          space of an exact five-point sample unchanged; for larger sets they can affect the least-squares fit.

    Returns:
        the computed essential matrix with shape ``(B, 10, 3, 3)``.

    """
    KORNIA_CHECK_SHAPE(points1, ["B", "N", "2"])
    KORNIA_CHECK_SAME_SHAPE(points1, points2)
    KORNIA_CHECK(points1.shape[1] >= 5, "Number of points should be >=5")
    # Rows vec(x2 x1^T), so that a null vector reshapes row-major to E.
    design = _epipolar_design_rows(points1, points2)
    # A sample without a real root keeps ten NaN slots, like the complex slots of any other sample.
    if design.shape[1] == 5:
        candidates, _ = _five_point_candidates(design)
    else:
        candidates = _least_squares_candidates(design)
    return candidates


def _polynomial_product_table(m: int, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """``T[i, j, i + j] = 1``: the coefficients of a product of polynomials with ``m`` and ``n`` coefficients."""
    i, j = torch.meshgrid(torch.arange(m, device=device), torch.arange(n, device=device), indexing="ij")
    table = torch.zeros(m, n, m + n - 1, dtype=dtype, device=device)
    table[i, j, i + j] = 1.0
    return table


def _determinant_to_polynomial_jit(A: torch.Tensor) -> torch.Tensor:
    """Coefficients ``(B, 11)``, of ``z^0`` first, of the determinant of Nister's hidden-variable matrix ``(B, 3, 13)``.

    Each row of ``A`` holds three polynomials in ``z``, highest degree first: two cubics (columns 0-3 and 4-7) and a
    quartic (8-12). The determinant is the sum over the six permutations of the rows of signed products of one
    polynomial of each kind, expanded with polynomial product tables: a few matrix products, deterministic on every
    backend, where the explicit expansion into 486 triple products cost five times as much.
    """
    device, dtype = A.device, A.dtype
    levi_civita = torch.zeros(3, 3, 3, dtype=dtype, device=device)
    for (a, b, c), sign in (
        ((0, 1, 2), 1.0),
        ((1, 2, 0), 1.0),
        ((2, 0, 1), 1.0),
        ((0, 2, 1), -1.0),
        ((2, 1, 0), -1.0),
        ((1, 0, 2), -1.0),
    ):
        levi_civita[a, b, c] = sign
    cubic1, cubic2, quartic = A[..., 0:4].flip(-1), A[..., 4:8].flip(-1), A[..., 8:13].flip(-1)
    sextics = torch.einsum("xai,xbj,ijm->xabm", cubic1, cubic2, _polynomial_product_table(4, 4, dtype, device))
    signed = torch.einsum("xabm,abc->xcm", sextics, levi_civita)
    return torch.einsum("xcm,xck,mkn->xn", signed, quartic, _polynomial_product_table(7, 5, dtype, device))


def _solve_2x2_tikhonov_safe(A: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Solve (A)x=b for A (...,2,2), b (...,2,1) using Tikhonov regularization.

    Uses the following methods:
      - direct inverse when det is OK
      - otherwise solve normal equations (A^T A + λI)x = A^T b  (λ from trace scale)
    Never throws. Returns (x, bad) where bad marks ill-conditioned A.
    """
    a = A[..., 0, 0]
    bb = A[..., 0, 1]
    c = A[..., 1, 0]
    d = A[..., 1, 1]

    det = a * d - bb * c
    det_abs = det.abs()
    bad = (det_abs <= eps) | torch.isnan(det_abs) | torch.isinf(det_abs)

    # ---- direct inverse branch (but branchless via where) ----
    det_safe = torch.where(det_abs > eps, det, torch.ones_like(det) * eps)
    inv_det = 1.0 / det_safe

    inv00 = d * inv_det
    inv01 = (-bb) * inv_det
    inv10 = (-c) * inv_det
    inv11 = a * inv_det

    x0_dir = inv00 * b[..., 0, 0] + inv01 * b[..., 1, 0]
    x1_dir = inv10 * b[..., 0, 0] + inv11 * b[..., 1, 0]
    x_dir = torch.stack((x0_dir, x1_dir), dim=-1).unsqueeze(-1)  # (...,2,1)

    # ---- fallback: normal equations with λI (always SPD if λ>0) ----
    # ATA = A^T A, ATb = A^T b
    # ATA = [[a^2 + c^2, a*bb + c*d],
    #        [a*bb + c*d, bb^2 + d^2]]
    ata00 = a * a + c * c
    ata01 = a * bb + c * d
    ata11 = bb * bb + d * d

    atb0 = a * b[..., 0, 0] + c * b[..., 1, 0]
    atb1 = bb * b[..., 0, 0] + d * b[..., 1, 0]

    # λ from trace scale; ensure strictly positive even if A is zero
    tr = ata00 + ata11
    lam = (tr * 1e-8).clamp_min(eps)

    m00 = ata00 + lam
    m01 = ata01
    m10 = ata01
    m11 = ata11 + lam

    det_m = m00 * m11 - m01 * m10
    det_m_safe = det_m.abs().clamp_min(eps)
    inv_det_m = 1.0 / det_m_safe

    invm00 = m11 * inv_det_m
    invm01 = (-m01) * inv_det_m
    invm10 = (-m10) * inv_det_m
    invm11 = m00 * inv_det_m

    x0_fb = invm00 * atb0 + invm01 * atb1
    x1_fb = invm10 * atb0 + invm11 * atb1
    x_fb = torch.stack((x0_fb, x1_fb), dim=-1).unsqueeze(-1)  # (...,2,1)

    # choose fallback only when bad; else direct
    x = torch.where(bad.unsqueeze(-1).unsqueeze(-1), x_fb, x_dir)

    # if still non-finite, mark bad and zero it
    nonfinite = torch.isnan(x).flatten(-2).any(-1) | torch.isinf(x).flatten(-2).any(-1)
    bad = bad | nonfinite
    x = torch.where(bad.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(x), x)

    return x, bad


class _NullSpaceBasis(torch.autograd.Function):
    r"""The four right singular vectors of ``X`` with the smallest singular values, differentiably.

    ``torch.linalg.svd`` leaves the right singular vectors past ``min(N, 9)`` without a gradient, and
    for fewer than 9 points some or all of the four the 5-point solver uses are exactly those, so the
    backward pass silently dropped their gradient (all of it for ``N = 5``). This is used for
    ``N < 9`` only.

    The candidates depend only on the subspace the four vectors span, not on the basis chosen within
    it, so the backward differentiates the subspace. With
    :math:`X^\top X = \sum_j \lambda_j v_j v_j^\top`, each basis vector :math:`v_i` moves only out of
    the subspace :math:`S`, by
    :math:`dv_i = \sum_{j \notin S} v_j \, v_j^\top d(X^\top X) \, v_i / (\lambda_i - \lambda_j)`.
    That needs a gap between the fourth and fifth smallest singular values. Without one the subspace
    itself is not unique, and a nonzero incoming gradient gives no usable gradient, as for
    ``torch.linalg.svd``: one that is not finite where the SVD returns the missing gap as exactly zero,
    as LAPACK does, and a finite one many orders of magnitude past ``1 / eps`` where it leaves the gap at
    rounding level, as cuSOLVER's Jacobi SVD, torch's default on CUDA, does. A zero incoming gradient, as
    from a sample whose candidates were discarded, gives zero. The forward pass is the same
    ``_torch_svd_cast`` call as before, so its result is unchanged.
    """

    # forward and setup_context are separate, so torch.func transforms (grad, vjp, jacrev) accept it
    @staticmethod
    def forward(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, S, V = _torch_svd_cast(X)  # V: (B, 9, 9)
        return V[:, :, -4:].contiguous(), S, V  # (B, 9, 4); S and V are returned only to be saved

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[torch.Tensor], output: Tuple[torch.Tensor, ...]) -> None:
        (X,) = inputs
        _, S, V = output
        ctx.mark_non_differentiable(S, V)
        ctx.save_for_backward(X, S, V)

    @staticmethod
    def backward(ctx: Any, grad_basis: torch.Tensor, _grad_S: Any, _grad_V: Any) -> torch.Tensor:
        X, S, V = ctx.saved_tensors
        work = torch.float64 if X.dtype == torch.float32 and X.device.type != "mps" else X.dtype
        X_, S_, V_, g = X.to(work), S.to(work), V.to(work), grad_basis.to(work)
        # eigenvalues of X^T X in the order of V's columns; the columns past min(N, 9) have eigenvalue 0
        lam = torch.cat((S_ * S_, S_.new_zeros(S_.shape[0], V_.shape[-1] - S_.shape[-1])), dim=-1)
        V_out, V_in = V_[:, :, :-4], V_[:, :, -4:]
        gap = lam[:, -4:].unsqueeze(-2) - lam[:, :-4].unsqueeze(-1)  # (B, 5, 4): lambda_i - lambda_j
        num = V_out.transpose(-1, -2) @ g
        # A zero incoming gradient contributes nothing, also where there is no gap: a sample whose
        # candidates were discarded then gets a zero gradient instead of 0 / 0.
        K = torch.where(num == 0, torch.zeros_like(num), num / gap)
        M = V_out @ K @ V_in.transpose(-1, -2)  # dL = <dG, M>
        return (X_ @ (M + M.transpose(-1, -2))).to(X.dtype)


def _least_squares_basis(design: torch.Tensor) -> torch.Tensor:
    """Least-squares null space ``(B, 9, 4)`` of design rows ``(B, N, 9)`` with ``N > 5``.

    The four right singular vectors with the smallest singular values, in
    :func:`~kornia.geometry.epipolar.fundamental._solve_dtype`.
    """
    design = design.to(_solve_dtype(design.device))
    if design.shape[-2] < 9:
        return _NullSpaceBasis.apply(design)[0]
    # every right singular vector has a gradient in torch.linalg.svd itself
    # N >= 9 here, so reduced SVD still returns all 9 right singular vectors. The full U is unused.
    _, V = _torch_svd_right(design)
    return V[:, :, -4:]


def _least_squares_candidates(design: torch.Tensor) -> torch.Tensor:
    """Nister's candidates ``(B, 10, 3, 3)`` of design rows ``(B, N, 9)`` with ``N > 5``, on the design's device.

    MPS inputs are solved on the host, as in :func:`_five_point_candidates`.
    """
    if design.device.type == "mps":
        return _least_squares_candidates(design.cpu()).to(design.device)
    return _nister_candidates(_least_squares_basis(design), design.dtype)[0]


def _five_point_candidates(design: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nister's five-point solver on the epipolar design rows ``(B, 5, 9)`` of minimal samples.

    The four-dimensional null space comes from batched Householder reflections,
    :func:`~kornia.geometry.solvers.homogeneous._null_space_householder`, and everything up to the roots is computed
    in float64, so a float32 sample does not lose its true solution to rounding.

    A sample whose design rows are rank deficient, such as one with a repeated correspondence or points collinear in
    both images, has a null space of more than four dimensions and no unique solution: all ten of its slots are NaN.
    It is found by a partial-pivoted LU factorization of the detached rows. Rounding rarely leaves an exactly zero
    pivot, so rank deficiency is a pivot below ``1e3`` epsilons of the largest one: repeated correspondences measure
    at most about 1e-16 relative, regular samples above 1e-8 even with all five points in a patch 1e-4 wide.
    Collinear points rounded to float32 are no longer collinear, and are solved like any other sample. A rank-deficient
    sample is swapped for a constant full-rank design before the null space is taken, whose normalizations would
    otherwise divide by a vanishing norm, so that its gradient is zero.

    Note:
        MPS has no float64, so an MPS sample is solved on the host and its candidates are copied back; autograd
        follows both copies. Solved in float32 on the device instead, an exact sample could miss its true solution
        by more than 1e-3, and on an Apple M1 (torch 2.14) the host solve was also faster: 8 ms against 37 ms for 256
        samples, 45 ms against 75 ms for 2048, and about the same at 8192.

    Returns:
        Candidates ``(B, 10, 3, 3)`` of unit Frobenius norm in the design's dtype, NaN where the slot holds no
        real root, and the ``(B, 10)`` mask of the real ones.
    """
    if design.device.type == "mps":
        candidates, valid = _five_point_candidates(design.cpu())
        return candidates.to(design.device), valid.to(design.device)
    A = design.to(_solve_dtype(design.device))
    lu, _, info = torch.linalg.lu_factor_ex(A.detach().mT)
    pivots = lu.diagonal(dim1=-2, dim2=-1).abs()
    rank_deficient = (info > 0) | (pivots.amin(-1) <= 1e3 * torch.finfo(A.dtype).eps * pivots.amax(-1))
    A = torch.where(rank_deficient[:, None, None], torch.eye(5, 9, device=A.device, dtype=A.dtype), A)
    # For sideways translation and roll a, y2 = sin(a) x1 + cos(a) y1. The corresponding E has five leading
    # zeros, so every Householder reflector fixes it. Its coordinates in the null basis are (1, -sin(a), -cos(a), 0)
    # up to scale, outside Nister's parametrization x X + y Y + z Z + W (#7091). An unconditional rotation
    # loses accuracy on general motions. Rotate X and W only for nearly dependent columns (y2, x1, y1).
    # The Gram determinant is quadratic in the residual. A relative cutoff of sqrt(eps) covers residuals of
    # order 1e-4, including float32 rounding and small perturbations where the unrotated solve still loses E.
    # The columns are also dependent for other motions, such as R = I and t = (tx, 0, tz) with a fronto-parallel
    # plane, where y2 = c y1 with c != 1, and there the rotation can move W's component of the true E to zero.
    # So it applies only when the dependence n (n5 y2 + n6 x1 + n7 y1 = 0) is nearly an essential matrix: with
    # n5, n6, n7 at (1, 2), (2, 0), (2, 1) its two singular values are equal only for n5^2 = n6^2 + n7^2. On 20,000
    # such plane scenes the rotated basis lost E less often below a relative defect of 1e-3, and about as often above.
    # For dependent columns the adjugate of the Gram matrix is a multiple of n n^T, so its diagonal, the principal
    # 2x2 minors, is n^2 up to scale.
    # One solve per batch. For 256 float64 samples, CPU time was 6.2 ms against 6.0 ms without this check and mix.
    columns = A.detach()[..., 5:8]
    gram = columns.mT @ columns
    det, scale = _det_perm_closed_form(gram)
    n5_sq = gram[..., 1, 1] * gram[..., 2, 2] - gram[..., 1, 2] ** 2
    n6_sq = gram[..., 0, 0] * gram[..., 2, 2] - gram[..., 0, 2] ** 2
    n7_sq = gram[..., 0, 0] * gram[..., 1, 1] - gram[..., 0, 1] ** 2
    defect = (n5_sq - n6_sq - n7_sq).abs() / (n5_sq + n6_sq + n7_sq)
    dependent = (det.abs() <= torch.finfo(A.dtype).eps ** 0.5 * scale) & (defect <= 1e-3)
    basis = _null_space_householder(A)
    mix = A.new_tensor([[0.8, 0.0, 0.0, 0.6], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-0.6, 0.0, 0.0, 0.8]])
    basis = torch.where(dependent[:, None, None], basis @ mix, basis)
    candidates, valid = _nister_candidates(basis, design.dtype)
    valid = valid & ~rank_deficient[:, None]
    return torch.where(valid[..., None, None], candidates, torch.full_like(candidates, float("nan"))), valid


# Monomial product tables of Nister's constraints: linear x linear -> quadratic (x^2, xy, xz, x, y^2, yz, y, z^2, z,
# 1), and quadratic x linear -> the twenty cubic monomials, in the order the elimination below expects.
_LINEAR_PRODUCTS = T_deg1.view(4, 4, 10)
_CUBIC_PRODUCTS = T_deg2.view(10, 4, 20)


def _scaled_polynomial_powers(roots: torch.Tensor) -> torch.Tensor:
    """Return ``z**d / max(1, abs(z))**10`` for ``d = 0, ..., 10`` without large powers.

    For ``abs(z) > 1`` these are the powers of ``1/z`` in reverse order (the degree ten is even).
    Every multiplication therefore has magnitude at most one. Cumulative products avoid the two general
    tensor exponentiations in the Newton correction, which dominate its CPU cost.
    """
    large = roots.abs() > 1.0
    bounded = torch.where(large, torch.where(large, roots, 1.0).reciprocal(), roots)
    powers = bounded[..., None].expand(*bounded.shape, 10).cumprod(-1)
    powers = torch.cat((torch.ones_like(bounded[..., None]), powers), -1)
    return torch.where(large[..., None], powers.flip(-1), powers)


def _nister_candidates(basis: torch.Tensor, out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Essential matrices ``E = x X + y Y + z Z + W`` in the span of ``basis`` ``(B, 9, 4)`` (columns X, Y, Z, W).

    Nister's method: the cubic constraints ``det E = 0`` and ``2 E E^T E - tr(E E^T) E = 0`` as a ``(10, 20)``
    coefficient matrix, Gauss-Jordan elimination of its first ten monomials, a degree-ten polynomial in ``z`` from
    the determinant of the ``(3, 13)`` hidden-variable matrix, its real roots, and ``x``, ``y`` by
    back-substitution.

    The roots are the eigenvalues of the polynomial's companion matrix, from LAPACK on the host in float64 for every
    device: ``torch.linalg.eigvals`` has no batched CUDA kernel and none at all on MPS, and it is faster in
    float64 than in float32. They carry no gradient themselves: one Newton step on the differentiable polynomial
    polishes each root and supplies its derivative by the implicit function theorem, and is skipped at a multiple
    root, where the derivative does not exist.
    """
    B = basis.shape[0]
    device, dtype = basis.device, basis.dtype
    linear = _LINEAR_PRODUCTS.to(device, dtype)
    cubic = _CUBIC_PRODUCTS.to(device, dtype)
    N = basis.reshape(B, 3, 3, 4)  # entries of E as linear forms in (x, y, z, 1)

    # ---- constraints ----
    # det E, expanded along the third row: its cofactors are the cross product of the first two.
    rows01 = torch.einsum("bja,bkc,acm->bjkm", N[:, 0], N[:, 1], linear)
    cofactors = torch.stack(
        [rows01[:, 1, 2] - rows01[:, 2, 1], rows01[:, 2, 0] - rows01[:, 0, 2], rows01[:, 0, 1] - rows01[:, 1, 0]], 1
    )
    determinant = torch.einsum("bjm,bjc,mcn->bn", cofactors, N[:, 2], cubic)
    # 2 E E^T E - tr(E E^T) E = 2 (E E^T - tr(E E^T) I / 2) E
    EEt = torch.einsum("bika,bjkc,acm->bijm", N, N, linear)
    half_trace = 0.5 * EEt.diagonal(dim1=1, dim2=2).sum(-1)
    EEt = EEt - torch.eye(3, device=device, dtype=dtype)[None, :, :, None] * half_trace[:, None, None, :]
    trace_constraints = torch.einsum("bikm,bkjc,mcn->bijn", EEt, N, cubic).reshape(B, 9, 20)
    coeffs = torch.cat([trace_constraints, determinant[:, None]], 1)  # (B, 10, 20)

    # ---- elimination ----
    # An exactly singular elimination matrix means the sample has no solution. Its elements are factorized against
    # the identity instead, so that nothing below overflows or raises in the forward pass or gives a NaN gradient
    # in the backward, and all ten of their slots are NaN.
    A10, b10 = coeffs[..., :10], coeffs[..., 10:]
    eye10 = torch.eye(10, device=device, dtype=dtype)
    lu, pivots, info = torch.linalg.lu_factor_ex(A10.detach() if A10.requires_grad else A10)
    singular = info > 0
    if A10.requires_grad:
        # The backward of a singular factorization is 0 * inf even in the rows whose result is replaced (x86 LAPACK):
        # differentiate the factorization of the substituted matrix instead.
        lu, pivots, _ = torch.linalg.lu_factor_ex(torch.where(singular[:, None, None], eye10, A10))
    else:
        # The factorization of the identity is the identity without row exchanges: substituting it costs no second
        # factorization, and no host synchronization, which would split a compiled graph.
        lu = torch.where(singular[:, None, None], eye10, lu)
        pivots = torch.where(singular[:, None], torch.arange(1, 11, device=device, dtype=pivots.dtype), pivots)
    eliminated = torch.linalg.lu_solve(lu, pivots, b10)  # (B, 10, 10)

    # ---- hidden-variable matrix (B, 3, 13) and its determinant, a polynomial of degree ten in z ----
    top, bottom = eliminated[:, [4, 6, 8]], eliminated[:, [5, 7, 9]]
    A = torch.zeros(B, 3, 13, device=device, dtype=dtype)
    A[:, :, 1:4] = top[..., 0:3]
    A[:, :, 0:3] = A[:, :, 0:3] - bottom[..., 0:3]
    A[:, :, 5:8] = top[..., 3:6]
    A[:, :, 4:7] = A[:, :, 4:7] - bottom[..., 3:6]
    A[:, :, 9:13] = top[..., 6:10]
    A[:, :, 8:12] = A[:, :, 8:12] - bottom[..., 6:10]
    cs = _determinant_to_polynomial_jit(A)  # (B, 11), z^0 first

    # ---- real roots ----
    # A polynomial that is not finite, or whose leading coefficient is exactly zero (its degree is below ten, #4831),
    # has no usable companion matrix: its sample gets the identity instead and NaN slots.
    lead = cs[:, -1]
    usable = ~singular & torch.isfinite(cs).all(1) & (lead != 0)
    detached = cs.detach().cpu().double()
    companion = torch.zeros(B, 10, 10, device="cpu", dtype=torch.float64)
    companion[:, :9, 1:] = torch.eye(9, device="cpu", dtype=torch.float64)
    companion[:, 9] = -detached[:, :10] / torch.where(detached[:, 10:] == 0, 1.0, detached[:, 10:])
    host_usable = usable.cpu() & torch.isfinite(companion).flatten(1).all(1)
    companion = torch.where(host_usable[:, None, None], companion, torch.eye(10, device="cpu", dtype=torch.float64))
    eigenvalues = torch.linalg.eigvals(companion)
    real = eigenvalues.imag.abs() <= 1e-10 * eigenvalues.abs().clamp(min=1.0)
    # A root beyond the fifth root of the dtype's largest number could overflow the z^4 terms of the back-substitution,
    # and a masked infinity still turns the backward into 0 * inf = NaN: its slot is dropped, and a zero stands in for
    # it. That only binds for a float32 solve, at |z| > 5.5e7, where the basis matrix W no longer shows in E.
    in_range = eigenvalues.real.abs() < torch.finfo(dtype).max ** 0.2
    valid = (real & in_range & host_usable[:, None]).to(device)
    root0 = torch.where(real & in_range, eigenvalues.real, 0.0).to(device, dtype)

    # ---- Newton step: the root's polish and its gradient ----
    # The polynomial and its slope are evaluated divided by s^10 with s = max(1, |z|): the same step, without the
    # overflow of z^10 for large roots in float32.
    degrees = torch.arange(11, device=device, dtype=dtype)
    powers = _scaled_polynomial_powers(root0)  # (B, 10, 11); root0 carries no gradient
    value = (powers * cs[:, None]).sum(-1)
    slope_terms = powers[..., :10] * (degrees[1:] * cs[:, 1:])[:, None]
    slope = slope_terms.sum(-1)
    # At a multiple root rounding leaves a tiny slope: dividing two rounding errors would move an accurate root.
    simple = valid & (slope.abs() > 8 * torch.finfo(dtype).eps * slope_terms.abs().sum(-1))
    simple = simple & torch.isfinite(value) & torch.isfinite(slope)
    step = value / torch.where(simple, slope, torch.ones_like(slope))
    z = root0 - torch.where(simple, step, torch.zeros_like(step))

    # ---- back-substitution for x and y ----
    zz = z[:, None]  # (B, 1, 10)
    Bs = torch.stack(
        (
            A[:, :3, :1] * zz**3 + A[:, :3, 1:2] * zz.square() + A[:, :3, 2:3] * zz + A[:, :3, 3:4],
            A[:, :3, 4:5] * zz**3 + A[:, :3, 5:6] * zz.square() + A[:, :3, 6:7] * zz + A[:, :3, 7:8],
        ),
        dim=1,
    ).transpose(1, -1)  # (B, 10, 3, 2)
    bs = (
        (A[:, :3, 8:9] * zz**4 + A[:, :3, 9:10] * zz**3 + A[:, :3, 10:11] * zz.square() + A[:, :3, 11:12] * zz)
        + A[:, :3, 12:13]
    ).transpose(1, 2)[..., None]  # (B, 10, 3, 1)
    # Each 2x2 system is divided by its largest entry, which leaves its solution unchanged: entries of size A z^3 would
    # otherwise overflow the squares of the regularized fallback in float32, and a masked infinity still gives a NaN
    # gradient. The scale is detached; the solution does not depend on it.
    system = torch.cat([Bs[:, :, :2, :2].flatten(2), bs[:, :, :2, 0]], -1)
    system_scale = system.detach().abs().amax(-1).clamp(min=torch.finfo(dtype).tiny)[..., None, None]
    xy, bad2 = _solve_2x2_tikhonov_safe(Bs[:, :, :2, :2] / system_scale, bs[:, :, :2] / system_scale, 1e-12)
    coefficients = torch.stack([-xy[..., 0, 0], -xy[..., 1, 0], z, torch.ones_like(z)], -1)  # (B, 10, 4)
    Es = torch.einsum("bijk,brk->brij", N, coefficients)
    norm = Es.flatten(2).norm(dim=-1)[..., None, None]
    Es = Es / torch.where(norm > 0, norm, torch.ones_like(norm))
    valid = valid & ~bad2 & torch.isfinite(Es).flatten(2).all(-1)
    Es = torch.where(valid[..., None, None], Es, torch.full_like(Es, float("nan")))
    return Es.to(out_dtype), valid


def fun_select(null_mat: torch.Tensor, i: int, j: int, ratio: int = 3) -> torch.Tensor:
    return null_mat[:, ratio * j + i]


# vec(x1 x2^T) -> vec(x2 x1^T): the column order of the historical design rows in terms of _epipolar_design_rows'.
_TRANSPOSED_ROWS = [0, 3, 6, 1, 4, 7, 2, 5, 8]


def null_to_Nister_solution(X: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Candidates ``(B, 10, 3, 3)`` of design rows ``X`` ``(B, N, 9)`` in the column order ``vec(x1 x2^T)``."""
    design = X[..., _TRANSPOSED_ROWS]
    if design.shape[1] == 5:
        return _five_point_candidates(design)[0]
    return _least_squares_candidates(design)


def essential_from_fundamental(F_mat: torch.Tensor, K1: torch.Tensor, K2: torch.Tensor) -> torch.Tensor:
    r"""Convert a fundamental matrix and the intrinsics of its two cameras to their essential matrix.

    ``E = essential_from_fundamental(F_mat, K1, K2)`` takes a fundamental matrix ``(*, 3, 3)`` in the
    :math:`x_2^\top F x_1 = 0` order of :func:`find_fundamental` and the pixel intrinsics ``(*, 3, 3)`` of the
    first and the second camera, and returns :math:`E = K_2^\top F K_1`, ``(*, 3, 3)`` with the leading dimensions
    broadcast, for which :math:`x_2^\top E x_1 = 0` in normalized camera coordinates (Hartley and Zisserman, 9.6,
    p. 257, eq. 9.12). It keeps the scale of ``F_mat`` and does not enforce the constraints of an essential matrix:
    pass an estimated one through :func:`project_to_essential` before decomposing it with
    :func:`decompose_essential_matrix_no_svd`; :func:`decompose_essential_matrix` does not need it. For the reverse, use
    :func:`fundamental_from_essential`.

    Convention:
        - ``K1`` is the camera of the first image, so ``E`` follows the :math:`x_2^\top E x_1 = 0` order of
          :func:`find_essential`.

    Args:
        F_mat: The fundamental matrix with shape of ``(*, 3, 3)``.
        K1: The camera matrix from first camera with shape ``(*, 3, 3)``.
        K2: The camera matrix from second camera with shape ``(*, 3, 3)``.

    Returns:
        The essential matrix with shape ``(*, 3, 3)``.

    See Also:
        - :func:`fundamental_from_essential`: the reverse conversion, :math:`F = K_2^{-\top} E K_1^{-1}`.
        - :func:`project_to_essential`: the nearest matrix that satisfies the essential constraints.
        - :func:`find_essential`: an essential matrix fitted to calibrated correspondences directly.

    """
    KORNIA_CHECK_SHAPE(F_mat, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(K1, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(K2, ["*", "3", "3"])
    # Outside an autocast region, half-precision matrices are multiplied in float32 and the product is rounded once.
    # Only a half-precision result is cast back, so a float32 input keeps the dtype that autocast gives it.
    E_mat = _at_least_float32(K2).transpose(-2, -1) @ _at_least_float32(F_mat) @ _at_least_float32(K1)
    return E_mat.to(F_mat.dtype) if F_mat.dtype in (torch.float16, torch.bfloat16) else E_mat


def project_to_essential(E_mat: torch.Tensor) -> torch.Tensor:
    r"""Project 3x3 matrices onto the nearest essential matrices in Frobenius norm.

    ``E = project_to_essential(E_mat)`` takes matrices ``(*, 3, 3)`` and returns the closest matrices ``(*, 3, 3)``
    of the essential form :math:`U \text{diag}(s, s, 0) V^T`: the two largest singular values of ``E_mat`` averaged
    and the smallest one set to zero. Matrices estimated by other means, such as an 8-point fit of
    :func:`find_fundamental` on normalized camera coordinates or :func:`essential_from_fundamental` of an estimated
    ``F``, generally violate this constraint. :func:`decompose_essential_matrix_no_svd` then returns matrices that are
    not rotations, while :func:`decompose_essential_matrix` and :func:`motion_from_essential` return the same
    candidates for a matrix and for its projection, because the projection keeps its singular vectors. Their order can
    differ, though: on about half of noisy inputs the projection swaps the two rotations and flips the translation,
    so pick a candidate by its triangulated points, as :func:`motion_from_essential_choose_solution` does, not by its
    index. The candidates of :func:`find_essential` have this form only up to rounding, which on unlucky samples
    leaves a relative gap of order ``1e-4`` between their two largest singular values;
    :class:`~kornia.geometry.ransac.RANSAC` projects its essential matrix for that reason
    (`#3874 <https://github.com/kornia/kornia/issues/3874>`_).

    Convention:
        - The result is not normalised to unit Frobenius norm, unlike the candidates of :func:`find_essential`.
        - A caller's autocast region does not change the result, outside TorchScript.
        - First and second derivatives at an exact essential matrix are finite and correct, also where its two largest
          singular values are equal and the backward of :func:`torch.linalg.svd` divides by zero; a third derivative
          is not correct. They need the smallest singular value to differ from the other two; without that, as for a
          matrix of rank 1, there is no derivative and the gradient is finite but not meaningful. A scripted call
          differentiates through the SVD instead.

    Args:
        E_mat: The matrices to project with shape ``(*, 3, 3)``.

    Returns:
        The closest matrices (in Frobenius norm) satisfying the essential-matrix constraint,
        with shape ``(*, 3, 3)``.

    See Also:
        - :func:`decompose_essential_matrix_no_svd`: the closed-form decomposition, which needs this projection of
          an estimate.
        - :func:`decompose_essential_matrix`: the SVD decomposition, which gives the same candidates with or without
          it.
        - :func:`essential_from_fundamental`: an essential matrix that usually needs this projection.

    """
    KORNIA_CHECK_SHAPE(E_mat, ["*", "3", "3"])
    # A caller's autocast region would run the products below in half precision and return a half-precision matrix.
    # TorchScript has no context managers; a scripted call keeps the products in the caller's precision.
    if torch.jit.is_scripting():
        return _project_to_essential(E_mat)
    with _autocast_disabled(E_mat.device.type):
        # The SVD backward is NaN or wrong where the two largest singular values are equal, so a call that records a
        # derivative takes it from _pair_invariant_terms: about 3x, forward and backward (batch 64, x86 CPU and CUDA). A
        # call that records none skips those terms, which would cost it 1.8x (x86 CPU), and RANSAC polishing runs here.
        if _needs_derivatives(E_mat):
            return _project_to_essential_differentiable(E_mat)
        return _project_to_essential(E_mat)


def _project_to_essential(E_mat: torch.Tensor) -> torch.Tensor:
    U, S, V = _torch_svd_cast(E_mat)
    return _projection_from_svd(U, S, V)


def _projection_from_svd(U: torch.Tensor, S: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    S_new = torch.zeros_like(S)
    mean_sv = 0.5 * (S[..., 0] + S[..., 1])
    S_new[..., 0] = mean_sv
    S_new[..., 1] = mean_sv
    return U @ torch.diag_embed(S_new) @ V.mH


def _project_to_essential_differentiable(E_mat: torch.Tensor) -> torch.Tensor:
    """The value of :func:`_project_to_essential`, with the derivatives of :func:`_pair_invariant_terms`."""
    U, S, V = _torch_svd_in_work_dtype(E_mat.detach())
    value = _projection_from_svd(U.to(E_mat.dtype), S.to(E_mat.dtype), V.to(E_mat.dtype))
    _, _, projection = _pair_invariant_terms(E_mat, U, S, V)
    return _with_derivatives_of(value, projection)


def _with_derivatives_of(value: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    """Return ``value`` with the derivatives of ``smooth``, another expression of the same quantity.

    This is the detached-value pattern of #4229. For a finite ``smooth``, ``smooth.detach() - smooth`` is ``+0.0``;
    subtracting it, unlike adding it, also leaves a ``-0.0`` of ``value`` as it is, so that ``value`` stays bitwise
    unchanged.
    """
    return value - (smooth.detach() - smooth).to(value.dtype)


def _pair_invariant_terms(
    E_mat: torch.Tensor, U: torch.Tensor, S: torch.Tensor, V: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Express the SVD decompositions without the basis chosen for the two largest singular values.

    Take :math:`E = \sum_i s_i u_i v_i^\top` with right-handed singular vectors, so that
    :math:`[u_3]_\times (u_1, u_2) = (u_2, -u_1)`, and likewise for :math:`v`. Then

    .. math::
        M = E - (u_3^\top E v_3)\, u_3 v_3^\top - [u_3]_\times E [v_3]_\times
          = (s_1 + s_2)(u_1 v_1^\top + u_2 v_2^\top).

    The projection onto essential matrices is :math:`P = M / 2`, the rotations are
    :math:`u_3 v_3^\top \pm [u_3]_\times P / m` with :math:`m = (s_1 + s_2) / 2 = \|P\|_F / \sqrt{2}`, and the
    translation is :math:`u_3`. :math:`P` is built from :math:`E / 2`, so it stays in range while the singular values
    of :math:`E` do, where :math:`M` can overflow. All of this holds for any :math:`E`, so these expressions have the
    derivatives of the SVD wherever the backward of :func:`torch.linalg.svd` is correct, but they never divide by the
    difference of the two largest singular values, which that backward does. Only the derivatives of :math:`u_3` and
    :math:`v_3` divide, by the gaps to :math:`s_3`: :func:`~kornia.core.utils._symmetric_eigenvector` gives them to
    second order, and leaves out a gap that is exactly zero.

    Args:
        E_mat: the matrices ``(*, 3, 3)``.
        U: the left singular vectors ``(*, 3, 3)`` of the detached ``E_mat``, in its work dtype.
        S: the singular values ``(*, 3)``, in that dtype.
        V: the right singular vectors ``(*, 3, 3)``, in that dtype.

    Returns:
        :math:`u_3` and :math:`v_3`, ``(*, 3)``, right-handed whatever the signs of ``U`` and ``V``, and :math:`P`,
        ``(*, 3, 3)``, in that dtype.
    """
    E = E_mat.to(V.dtype)
    u = _right_singular_vector(E.mT, S, U, 2) * _handedness(U)
    v = _right_singular_vector(E, S, V, 2) * _handedness(V)
    uv = u[..., :, None] @ v[..., None, :]
    half = 0.5 * E
    return (
        u,
        v,
        half - (uv * half).sum((-2, -1), keepdim=True) * uv - cross_product_matrix(u) @ half @ cross_product_matrix(v),
    )


def _handedness(frame: torch.Tensor) -> torch.Tensor:
    """The sign ``(*, 1)`` of the determinant of orthogonal matrices ``(*, 3, 3)``, without a factorization."""
    return (torch.linalg.cross(frame[..., 0], frame[..., 1], dim=-1) * frame[..., 2]).sum(-1, keepdim=True).sign()


def decompose_essential_matrix(E_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Decompose an essential matrix into its two candidate rotations and its translation direction by SVD.

    ``R1, R2, t = decompose_essential_matrix(E_mat)`` takes essential matrices ``(*, 3, 3)`` and returns the two
    rotations ``(*, 3, 3)`` and the unit translation ``(*, 3, 1)`` of their SVD factorization (Hartley and
    Zisserman, section 9.6.2): the relative motion of camera 2 to camera 1, :math:`X_2 = R X_1 + t` as in
    :func:`relative_camera_motion`, is one of :math:`(R_1, \pm t)` and :math:`(R_2, \pm t)`, with the translation
    known only up to scale. It does not tell which; :func:`motion_from_essential` stacks the four candidates and
    :func:`motion_from_essential_choose_solution` picks the one that puts the points in front of both cameras. For
    the same candidates in closed form, without an SVD, use :func:`decompose_essential_matrix_no_svd`.

    Convention:
        - :math:`(R_1, -t)` and :math:`(R_2, t)` give :math:`[t]_\times R` with the sign
          of ``E_mat``, :math:`(R_1, t)` and :math:`(R_2, -t)` the opposite sign. Which of the four is the true
          pose is not fixed: it can change when ``E_mat`` is negated or rescaled. Select by cheirality with
          :func:`motion_from_essential_choose_solution`; :ref:`two-view geometry <two-view-conventions>`
          compares OpenCV's labels.
        - A caller's autocast region does not change the result, outside TorchScript: a float32 ``E_mat`` gives
          float32 rotations.
        - A float16 or bfloat16 ``E_mat`` is decomposed in float32, and the rotations and the translation are
          returned in its dtype.
        - First and second derivatives at an exact essential matrix are finite and correct, also where its two largest
          singular values are equal and the backward of :func:`torch.linalg.svd` divides by zero; a third derivative
          is not correct. They are those of the labeling the call returned. They need the smallest singular value to
          differ from the other two; without that, as for a matrix of rank 1, there is no derivative and the gradient
          is finite but not meaningful. A scripted call differentiates through the SVD instead.

    Args:
       E_mat: The essential matrix in the form of ``(*, 3, 3)``.

    Returns:
       A tuple containing the first and second possible rotation matrices and the translation vector,
       with shapes ``(*, 3, 3)``, ``(*, 3, 3)`` and ``(*, 3, 1)``: the same leading dims as the input.

    See Also:
        - :func:`decompose_essential_matrix_no_svd`: the same candidates in closed form, exact essential
          matrices only, with the leading dims flattened.
        - :func:`motion_from_essential`: the four candidate poses stacked on one axis.
        - :func:`motion_from_essential_choose_solution`: the one candidate with the points in front of both
          cameras.

    """
    KORNIA_CHECK_SHAPE(E_mat, ["*", "3", "3"])
    # A half-precision input is decomposed in float32 and the factors are rounded once at the end: torch.det has no
    # half-precision CPU kernel, and the products below would round the rotations again. float32 and float64 inputs
    # take the cast as a no-op.
    dtype = E_mat.dtype
    E_work = _at_least_float32(E_mat)
    # A caller's autocast region would run the products below in half precision: half-precision rotations, no longer
    # orthogonal, next to a translation in the input dtype. TorchScript has no context managers.
    if torch.jit.is_scripting():
        R1, R2, t = _decompose_essential_matrix(E_work)
    else:
        with _autocast_disabled(E_mat.device.type):
            # The SVD backward is NaN or wrong where the two largest singular values are equal, so a call that records
            # a derivative takes it from _pair_invariant_terms: about 3x, forward and backward (batch 64, x86 CPU and
            # CUDA). A call that records none skips those terms, which would cost it 1.8x (x86 CPU), and RANSAC
            # polishing runs here.
            if _needs_derivatives(E_work):
                R1, R2, t = _decompose_essential_matrix_differentiable(E_work)
            else:
                R1, R2, t = _decompose_essential_matrix(E_work)
    return R1.to(dtype), R2.to(dtype), t.to(dtype)


def _decompose_essential_matrix(E_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # decompose matrix by its singular values
    U, _, V = _torch_svd_cast(E_mat)
    return _candidates_from_svd(U, V)


def _decompose_essential_matrix_differentiable(E_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The value of :func:`_decompose_essential_matrix`, with the derivatives of :func:`_pair_invariant_terms`."""
    U, S, V = _torch_svd_in_work_dtype(E_mat.detach())
    R1, R2, T = _candidates_from_svd(U.to(E_mat.dtype), V.to(E_mat.dtype))
    u, v, projection = _pair_invariant_terms(E_mat, U, S, V)
    # Divided by its largest magnitude, held constant, to keep the squares in range. A zero matrix has no rotations to
    # differentiate, and a division by its zero norm would still reach its gradient.
    scale = projection.detach().abs().amax(dim=(-2, -1), keepdim=True)
    projection = projection / torch.where(scale > 0, scale, torch.ones_like(scale))
    norm_squared = 0.5 * (projection * projection).sum((-2, -1), keepdim=True)
    norm = torch.where(norm_squared > 0, norm_squared, torch.ones_like(norm_squared)).sqrt()
    rotated = cross_product_matrix(u) @ (projection / norm)
    uv = u[..., :, None] @ v[..., None, :]
    return (
        _with_derivatives_of(R1, uv + rotated),
        _with_derivatives_of(R2, uv - rotated),
        _with_derivatives_of(T, u[..., None]),
    )


def _candidates_from_svd(U: torch.Tensor, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Vt = V.transpose(-2, -1)

    mask = torch.ones_like(U)
    mask[..., -1:] *= -1.0  # fill last column with negative values

    maskt = mask.transpose(-2, -1)

    # avoid singularities
    U = torch.where((torch.det(U) < 0.0)[..., None, None], U * mask, U)
    Vt = torch.where((torch.det(Vt) < 0.0)[..., None, None], Vt * maskt, Vt)

    # W = [e_z]_x + diag(0, 0, 1), built unbatched so that it does not add a batch dim to an unbatched U.
    W = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=U.device, dtype=U.dtype)

    # reconstruct rotations and retrieve translation vector
    U_W_Vt = U @ W @ Vt
    U_Wt_Vt = U @ W.transpose(-2, -1) @ Vt

    # return values
    R1 = U_W_Vt
    R2 = U_Wt_Vt
    T = U[..., -1:]
    return (R1, R2, T)


def decompose_essential_matrix_no_svd(E_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Decompose an essential matrix into candidate rotations and translation in closed form.

    ``R1, R2, t = decompose_essential_matrix_no_svd(E_mat)`` takes essential matrices ``(*, 3, 3)`` and returns the
    candidates of :func:`decompose_essential_matrix`, two rotations and a unit translation, from cross products of
    the columns of ``E_mat`` and its cofactor matrix (Horn, Recovering baseline and orientation from essential
    matrix, J. Opt. Soc. Am., 1990). Every leading dimension is flattened into one batch dimension ``B``, so a
    ``(3, 3)`` input returns a batch of one. The closed form holds only for an exact essential matrix: for one off
    the essential manifold, such as an estimate, the returned matrices are in general not rotations, so pass it
    through :func:`project_to_essential` first or use :func:`decompose_essential_matrix`, whose rotations are
    orthogonal for any input.

    Convention:
        - For an exact essential matrix, the same candidate set as :func:`decompose_essential_matrix`, with ``t``
          of unit norm.
        - A caller's autocast region does not change the result, outside TorchScript.

    Args:
       E_mat: The essential matrix in the form of ``(*, 3, 3)``.

    Returns:
       A tuple containing the first and second possible rotation matrices and the translation vector, with
       shapes ``(B, 3, 3)``, ``(B, 3, 3)`` and ``(B, 3, 1)``: all leading dims are flattened into one batch dim.

    See Also:
        - :func:`decompose_essential_matrix`: the same candidates by SVD, with orthogonal rotations for any input
          and the leading dims kept.
        - :func:`motion_from_essential`: the four candidate poses stacked on one axis.
        - :func:`project_to_essential`: the nearest exact essential matrix, to decompose an estimate.

    """
    KORNIA_CHECK_SHAPE(E_mat, ["*", "3", "3"])
    # A caller's autocast region would run the products below in half precision. TorchScript has no context managers.
    if torch.jit.is_scripting():
        return _decompose_essential_matrix_no_svd(E_mat)
    with _autocast_disabled(E_mat.device.type):
        return _decompose_essential_matrix_no_svd(E_mat)


def _decompose_essential_matrix_no_svd(E_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(E_mat.shape) != 3:
        E_mat = E_mat.reshape(-1, 3, 3)

    B = E_mat.shape[0]

    # Eq.18, choose the largest of the three possible pairwise cross-products
    e1, e2, e3 = E_mat[..., 0], E_mat[..., 1], E_mat[..., 2]

    # sqrt(1/2 trace(EE^T)), B
    scale_factor = torch.sqrt(0.5 * torch.diagonal(E_mat @ E_mat.transpose(-1, -2), dim1=-1, dim2=-2).sum(-1))

    # B, 3, 3
    cross_products = torch.stack(
        [torch.linalg.cross(e1, e2, dim=-1), torch.linalg.cross(e2, e3, dim=-1), torch.linalg.cross(e3, e1, dim=-1)],
        dim=1,
    )

    # B, 3, 1
    norms = torch.norm(cross_products, dim=-1, keepdim=True)

    # B, to select which b1
    largest = torch.argmax(norms, dim=-2)

    # broadcast the index
    index_expanded = largest.unsqueeze(-1).expand(-1, -1, cross_products.size(-1))

    # Select before dividing: unused zero cross products would give 0/0 and NaN gradients.
    b1 = torch.gather(cross_products, dim=1, index=index_expanded).squeeze(1)
    selected_norm = torch.gather(norms, dim=1, index=largest.unsqueeze(-1)).squeeze(1)
    b1 = scale_factor[:, None] * b1 / selected_norm
    # normalization
    b1_ = b1 / torch.norm(b1, dim=-1, keepdim=True)

    # skew-symmetric matrix
    B1 = torch.zeros((B, 3, 3), device=E_mat.device, dtype=E_mat.dtype)
    t0, t1, t2 = b1[:, 0], b1[:, 1], b1[:, 2]
    B1[:, 0, 1], B1[:, 1, 0] = -t2, t2
    B1[:, 0, 2], B1[:, 2, 0] = t1, -t1
    B1[:, 1, 2], B1[:, 2, 1] = -t0, t0

    # the second translation and rotation
    B2 = -B1
    b2 = -b1

    # Eq.24, recover R
    # (bb)R = Cofactors(E)^T - BE
    R1 = (matrix_cofactor_tensor(E_mat) - B1 @ E_mat) / (b1 * b1).sum(-1)[:, None, None]
    R2 = (matrix_cofactor_tensor(E_mat) - B2 @ E_mat) / (b2 * b2).sum(-1)[:, None, None]

    return (R1, R2, b1_.unsqueeze(-1))


def essential_from_Rt(R1: torch.Tensor, t1: torch.Tensor, R2: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    r"""Build the essential matrix of two cameras from their world-to-camera rotations and translations.

    ``E = essential_from_Rt(R1, t1, R2, t2)`` takes the world-to-camera extrinsics of the first and the second
    camera, :math:`X_{cam} = R X + t`, as rotations ``(*, 3, 3)`` and translations ``(*, 3, 1)``, and returns
    :math:`E = [t]_\times R`, ``(*, 3, 3)``, for their relative motion ``(R, t)`` from :func:`relative_camera_motion`,
    so that :math:`x_2^\top E x_1 = 0` in normalized camera coordinates (Hartley and Zisserman, 9.6, p. 257,
    eq. 9.12). It is not normalized: :math:`\|E\|_F = \sqrt{2} \|t\|`, unlike the unit-norm candidates of
    :func:`find_essential`. For the fundamental matrix of two projection matrices, use
    :func:`fundamental_from_projections`.

    Convention:
        - Outside TorchScript, a caller's autocast region does not narrow the pose products or the resulting matrix.
          See :func:`relative_camera_motion` for mixed inputs.

    Args:
        R1: The first camera rotation matrix with shape ``(*, 3, 3)``.
        t1: The first camera translation vector with shape ``(*, 3, 1)``.
        R2: The second camera rotation matrix with shape ``(*, 3, 3)``.
        t2: The second camera translation vector with shape ``(*, 3, 1)``.

    Returns:
        The Essential matrix with the shape ``(*, 3, 3)``.

    See Also:
        - :func:`relative_camera_motion`: the relative motion ``(R, t)`` that this matrix encodes.
        - :func:`fundamental_from_projections`: the uncalibrated counterpart, from two projection matrices.
        - :func:`decompose_essential_matrix`: the reverse, the motion candidates of an essential matrix.

    """
    KORNIA_CHECK_SHAPE(R1, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(R2, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(t1, ["*", "3", "1"])
    KORNIA_CHECK_SHAPE(t2, ["*", "3", "1"])

    # first compute the camera relative motion
    R, t = relative_camera_motion(R1, t1, R2, t2)

    if torch.jit.is_scripting():
        return cross_product_matrix(t[..., 0]) @ R
    # The skew matrix uses stack, whose CPU autocast policy can reject a different half dtype.
    with _autocast_disabled(R.device.type):
        return cross_product_matrix(t[..., 0]) @ R


def motion_from_essential(E_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""List the four candidate relative poses of an essential matrix, stacked on one axis.

    ``Rs, ts = motion_from_essential(E_mat)`` takes essential matrices ``(*, 3, 3)`` and returns the four candidate
    motions of camera 2 relative to camera 1 that the matrix allows, rotations ``(*, 4, 3, 3)`` and unit translations
    ``(*, 4, 3, 1)``, in the order :math:`(R_1, t), (R_1, -t), (R_2, t), (R_2, -t)` of the candidates of
    :func:`decompose_essential_matrix`. Only one of them puts the scene in front of both cameras; to select it from
    point correspondences, use :func:`motion_from_essential_choose_solution`.

    Convention:
        - The candidates are stacked on dim ``-3``; which index is the true pose is not fixed.
        - A caller's autocast region does not change the result, and the derivatives at an exact essential matrix are
          finite and correct, as for :func:`decompose_essential_matrix`.
        - A float16 or bfloat16 ``E_mat`` is decomposed in float32, and the candidates are returned in its dtype.

    Args:
        E_mat: The essential matrix in the form of ``(*, 3, 3)``.

    Returns:
        The rotation and translation containing the four possible combination for the retrieved motion,
        with shapes ``(*, 4, 3, 3)`` and ``(*, 4, 3, 1)``.

    See Also:
        - :func:`motion_from_essential_choose_solution`: the one candidate that passes the cheirality test.
        - :func:`decompose_essential_matrix`: the two rotations and the translation the candidates combine.
        - :func:`decompose_essential_matrix_no_svd`: the same rotations and translation without an SVD.

    """
    KORNIA_CHECK_SHAPE(E_mat, ["*", "3", "3"])

    # decompose the essential matrix by its possible poses
    R1, R2, t = decompose_essential_matrix(E_mat)

    # compbine and returns the four possible solutions
    Rs = torch.stack([R1, R1, R2, R2], dim=-3)
    Ts = torch.stack([t, -t, t, -t], dim=-3)

    return Rs, Ts


def motion_from_essential_choose_solution(
    E_mat: torch.Tensor,
    K1: torch.Tensor,
    K2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Pick the relative pose of an essential matrix that puts the points in front of both cameras.

    ``R, t, points3d, count = motion_from_essential_choose_solution(E_mat, K1, K2, x1, x2)`` takes essential matrices
    ``(B, 3, 3)`` with :math:`x_2^\top E x_1 = 0` in normalized camera coordinates, the pixel intrinsics
    ``(B, 3, 3)`` of the first and the second camera, and pixel correspondences ``(B, N, 2)`` of the first and the
    second image. Of the four candidates of :func:`motion_from_essential` it keeps the one that puts the most points
    at positive depth in both cameras. It returns that candidate's rotation ``(B, 3, 3)`` and unit translation
    ``(B, 3, 1)`` of camera 2 relative to camera 1, :math:`X_2 = R X_1 + t` as in :func:`relative_camera_motion`. It
    also returns the points triangulated by :func:`triangulate_points` in the frame of camera 1 at the scale
    :math:`\|t\| = 1`, ``(B, N, 3)``, and the number of points that passed, ``(B,)``, the count that
    ``cv2.recoverPose`` also returns. For all four candidates, use :func:`motion_from_essential`.

    Convention:
        - ``K1`` and ``K2`` are applied inside, so ``x1`` and ``x2`` are pixel coordinates.
        - The count is the number of points at positive depth in both cameras for the returned
          candidate. A count of ``0`` means no point passed, and the returned pose is then candidate 0 of
          :func:`motion_from_essential`, not a recovered motion.
        - A caller's autocast region does not change the result. ``K1`` and ``K2`` are cast to the dtype of
          ``E_mat``. A float16 or bfloat16 ``E_mat`` is decomposed, triangulated and tested in float32, and the
          rotation, translation and points are returned in its dtype.
        - The first and second derivatives with respect to ``E_mat`` are finite and correct as for
          :func:`motion_from_essential`, while the selected candidate stays the same and the points triangulate to
          finite positions, which a point at infinity does not; a third derivative is not correct.

    Args:
        E_mat: The essential matrix in the form of ``(B, 3, 3)``, or ``(3, 3)`` with every other input
            unbatched too.
        K1: The camera matrix from first camera with shape ``(B, 3, 3)``.
        K2: The camera matrix from second camera with shape ``(B, 3, 3)``.
        x1: The set of points in the first image with shape ``(B, N, 2)``.
        x2: The set of points in the second image with shape ``(B, N, 2)``.
        mask: A boolean mask which can be used to exclude some points from choosing
          the best solution. This is useful for using this function with sets of points of
          different cardinality (for instance after filtering with RANSAC) while keeping batch
          semantics. Mask is of shape ``(B, N)``.

    Returns:
        The rotation, translation, 3d triangulated points, and the number of points
        with positive depth in both cameras for the selected candidate.
        The tuple is as following ``(B, 3, 3)``, ``(B, 3, 1)``, ``(B, N, 3)`` and ``(B,)``,
        without ``B`` for unbatched inputs.

    See Also:
        - :func:`motion_from_essential`: all four candidate poses, without a cheirality test.
        - :func:`decompose_essential_matrix`: the rotations and translation the candidates combine.
        - :func:`triangulate_points`: the triangulation it tests the candidates with.
        - :func:`find_essential`: the essential matrices to pass, from normalized camera coordinates.

    """
    KORNIA_CHECK_SHAPE(E_mat, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(K1, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(K2, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(x1, ["*", "N", "2"])
    KORNIA_CHECK_SHAPE(x2, ["*", "N", "2"])
    KORNIA_CHECK(
        len(E_mat.shape[:-2]) == len(K1.shape[:-2]) == len(K2.shape[:-2]),
        lambda: (
            "E_mat, K1 and K2 must have the same number of batch dimensions, got shapes "
            f"{list(E_mat.shape)}, {list(K1.shape)} and {list(K2.shape)}."
        ),
    )

    if mask is not None:
        KORNIA_CHECK_SHAPE(mask, ["*", "N"])
        KORNIA_CHECK(
            mask.shape == x1.shape[:-1],
            lambda: (
                f"mask must have shape {list(x1.shape[:-1])}, the shape of x1 without its last dimension, got "
                f"{list(mask.shape)}."
            ),
        )

    unbatched = len(E_mat.shape) == 2

    if unbatched:
        # add a leading batch dimension. We will remove it at the end, before
        # returning the results
        E_mat = E_mat[None]
        K1 = K1[None]
        K2 = K2[None]
        x1 = x1[None]
        x2 = x2[None]
        if mask is not None:
            mask = mask[None]

    # Autocast is off below, so the intrinsics are cast to the dtype of ``E_mat`` here, as autocast casts
    # half-precision intrinsics and a float32 ``E_mat`` to one dtype.
    K1, K2 = K1.to(E_mat.dtype), K2.to(E_mat.dtype)
    # A half-precision choice runs in float32: triangulated in half precision, a point a few tens of units away
    # already has a homogeneous w at roundoff and comes back NaN, and the depths near zero round. The pose and the
    # points are rounded once, on return; float32 and float64 inputs are unchanged.
    dtype = E_mat.dtype
    E_mat, K1, K2 = _at_least_float32(E_mat), _at_least_float32(K1), _at_least_float32(K2)
    x1, x2 = _at_least_float32(x1), _at_least_float32(x2)

    # A caller's autocast region would build the projection matrices and the depths in half precision, which moves
    # the triangulated points and can change the chosen candidate, and would return a half-precision rotation.
    with _autocast_disabled(E_mat.device.type):
        # compute four possible pose solutions
        Rs, ts = motion_from_essential(E_mat)

        # set reference view pose and compute projection matrix
        R1 = eye_like(3, E_mat)  # Bx3x3
        t1 = vec_like(3, E_mat)  # Bx3x1

        # compute the projection matrices for first camera
        R1 = R1[:, None].expand(-1, 4, -1, -1)
        t1 = t1[:, None].expand(-1, 4, -1, -1)
        K1 = K1[:, None].expand(-1, 4, -1, -1)
        P1 = projection_from_KRt(K1, R1, t1)  # 1x4x4x4

        # compute the projection matrices for second camera
        R2 = Rs
        t2 = ts
        K2 = K2[:, None].expand(-1, 4, -1, -1)
        P2 = projection_from_KRt(K2, R2, t2)  # Bx4x4x4

        # triangulate the points
        x1 = x1[:, None].expand(-1, 4, -1, -1)
        x2 = x2[:, None].expand(-1, 4, -1, -1)
        X = triangulate_points(P1, P2, x1, x2)  # Bx4xNx3

        # project points and compute their depth values
        d1 = depth_from_point(R1, t1, X)
        d2 = depth_from_point(R2, t2, X)

        # verify the point values that have a positive depth value
        depth_mask = (d1 > 0.0) & (d2 > 0.0)
        if mask is not None:
            depth_mask &= mask.unsqueeze(1)

        valid_count, mask_indices = torch.max(depth_mask.sum(-1), dim=-1)

        # get pose and points 3d and return
        batch_idx = torch.arange(mask_indices.shape[0], device=mask_indices.device)
        R_out = Rs[batch_idx, mask_indices].to(dtype)
        t_out = ts[batch_idx, mask_indices].to(dtype)
        points3d_out = X[batch_idx, mask_indices].to(dtype)

    if unbatched:
        R_out = R_out[0]
        t_out = t_out[0]
        points3d_out = points3d_out[0]
        valid_count = valid_count[0]

    return R_out, t_out, points3d_out, valid_count


def relative_camera_motion(
    R1: torch.Tensor, t1: torch.Tensor, R2: torch.Tensor, t2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the motion from camera 1 to camera 2 from their world-to-camera rotations and translations.

    ``R, t = relative_camera_motion(R1, t1, R2, t2)`` takes the world-to-camera extrinsics of two cameras,
    rotations ``(*, 3, 3)`` and translations ``(*, 3, 1)``, and returns the rotation ``(*, 3, 3)`` and translation
    ``(*, 3, 1)`` that take camera-1 coordinates to camera-2 coordinates, :math:`X_2 = R X_1 + t`: the pose of the
    second camera when the first one is at the origin. This is the motion that :func:`essential_from_Rt` encodes and
    :func:`motion_from_essential_choose_solution` recovers. For the same motion from ``4 x 4`` extrinsics, compute
    ``E2 @ inverse_transformation(E1)`` with :func:`~kornia.geometry.linalg.inverse_transformation`;
    :func:`~kornia.geometry.linalg.relative_transformation` composes in the other order.

    Convention:
        - Inputs are world-to-camera extrinsics, :math:`x_{cam} = R X + t` (see :doc:`camera and world
          conventions </get-started/camera-conventions>`); the result is :math:`R = R_2 R_1^\top` and
          :math:`t = t_2 - R_2 R_1^\top t_1`, the motion from camera 1 to camera 2. As 4x4 matrices this is
          :math:`E_2 E_1^{-1}`, whereas :func:`~kornia.geometry.linalg.relative_transformation` of :math:`E_1` and
          :math:`E_2` returns :math:`E_1^{-1} E_2`.
        - Outside TorchScript, a caller's autocast region does not narrow the products. Mixed float16, bfloat16 and
          float32 inputs that autocast would reconcile meet in float32 inside a region.

    Args:
        R1: The first camera rotation matrix with shape ``(*, 3, 3)``.
        t1: The first camera translation vector with shape ``(*, 3, 1)``.
        R2: The second camera rotation matrix with shape ``(*, 3, 3)``.
        t2: The second camera translation vector with shape ``(*, 3, 1)``.

    Returns:
        A tuple with the relative rotation matrix and
        translation vector with the shapes ``(*, 3, 3)`` and ``(*, 3, 1)``.

    See Also:
        - :func:`essential_from_Rt`: the essential matrix of this motion.
        - :func:`~kornia.geometry.linalg.relative_transformation`: the relative pose of two 4x4 matrices,
          :math:`E_1^{-1} E_2` rather than :math:`E_2 E_1^{-1}`.
        - :func:`motion_from_essential_choose_solution`: the same motion, up to scale, from an essential matrix.

    """
    KORNIA_CHECK_SHAPE(R1, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(R2, ["*", "3", "3"])
    KORNIA_CHECK_SHAPE(t1, ["*", "3", "1"])
    KORNIA_CHECK_SHAPE(t2, ["*", "3", "1"])

    if torch.jit.is_scripting():
        return _relative_camera_motion(R1, t1, R2, t2)
    # The baseline can be much smaller than the absolute translations: rounding R @ t1 before the
    # subtraction can change the translation direction by tens of degrees, even for float32 inputs.
    if _caller_autocast_on(R1.device.type):
        # Include t2 when choosing precision for a mixed float32/half pose. Other dtypes follow
        # the subtraction's normal promotion rules and must not prevent reconciling the products.
        pose_t2 = t2 if t2.dtype in (torch.float16, torch.bfloat16, torch.float32) else None
        R1, t1, R2, _ = _reconcile_under_autocast(R1, t1, R2, pose_t2)
        with _autocast_disabled(R1.device.type):
            return _relative_camera_motion(R1, t1, R2, t2)
    return _relative_camera_motion(R1, t1, R2, t2)


def _relative_camera_motion(
    R1: torch.Tensor, t1: torch.Tensor, R2: torch.Tensor, t2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    R = R2 @ R1.transpose(-2, -1)
    return R, t2 - R @ t1


def find_essential(
    points1: torch.Tensor, points2: torch.Tensor, weights: Optional[torch.Tensor] = None
) -> torch.Tensor:
    r"""Estimate up to ten essential matrices from calibrated points with Nister's five-point solver.

    ``Es = find_essential(points1, points2)`` takes correspondences ``(B, N, 2)``, ``N >= 5``, of the first and the
    second image in normalized camera coordinates :math:`K^{-1} [u, v, 1]^\top`, not pixels (see
    :func:`~kornia.geometry.conversions.normalize_points_with_intrinsics`), and returns ``(B, 10, 3, 3)``: one slot
    per root of Nister's degree-ten polynomial, a candidate of unit Frobenius norm for each real root and ``NaN`` for
    each complex one. Five points satisfy :math:`x_2^\top E x_1 = 0` exactly for every candidate; with more, the null
    space of the epipolar constraints is fitted by least squares first, so the candidates satisfy it only
    approximately. Pick a candidate by its :func:`sampson_epipolar_distance` on other
    correspondences, ignoring the ``NaN`` slots. For one essential matrix from correspondences with outliers, use
    :class:`~kornia.geometry.ransac.RANSAC` with ``model_type="essential"``; for pixel correspondences of unknown
    cameras, :func:`find_fundamental`.

    Convention:
        - :ref:`Two-view geometry <two-view-conventions>` maps the argument order and the candidate layout onto
          OpenCV.
        - All ten slots are always returned, so a sample with no real solution returns ten ``NaN`` slots.
        - The solve runs in float64 whatever the input dtype, and the degree-ten polynomial's roots come from LAPACK
          on the host for every device. MPS has no float64, so MPS inputs are solved on the host and the candidates
          copied back, which on an Apple M1 was also faster than a float32 solve on the device. A sample whose five
          design rows are rank deficient, such as one with a repeated correspondence, has no unique solution: ten
          ``NaN`` slots and a zero gradient.

    Args:
         points1: A set of points in the first image with a tensor shape ``(B, N, 2)``, ``N >= 5``.
         points2: A set of points in the second image with a tensor shape ``(B, N, 2)``, ``N >= 5``.
         weights: Accepted with a shape of ``(B, N)`` and ignored for compatibility, including for :math:`N > 5`.
           Positive weights leave the null space of an exact five-point sample unchanged; for larger sets they can
           affect the least-squares fit.

    Returns:
         the computed essential matrices with shape ``(B, 10, 3, 3)``.
         To choose the best one out of 10, try to check the one with the lowest Sampson distance, ignoring the
         ``NaN`` slots.

    See Also:
        - :func:`find_fundamental`: the model of uncalibrated cameras, from pixel correspondences.
        - :func:`~kornia.geometry.homography.find_homography_dlt`: a homography instead, for a planar scene or a
          camera that only rotates.
        - :class:`~kornia.geometry.ransac.RANSAC`: one essential matrix, robust to wrong correspondences.
        - :func:`motion_from_essential_choose_solution`: the relative pose of a chosen candidate.
        - :func:`essential_from_fundamental`: an essential matrix from a fundamental matrix and both intrinsics.

    """
    return run_5point(points1, points2, weights).to(points1.dtype)


def _refine_essential_lm(
    E: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    mask: Optional[torch.Tensor],
    loss: str,
    scale2: Union[float, torch.Tensor],
    iters: int,
) -> torch.Tensor:
    """Levenberg-Marquardt on the Sampson distance, batched over essential matrices ``(K, 3, 3)``.

    ``E = U diag(1, 1, 0) V^T / sqrt(2)`` with ``U`` and ``V`` in SO(3): the factorization of
    :func:`~kornia.geometry.epipolar.fundamental._refine_fundamental_lm` with its singular-value ratio fixed to one.
    Five parameters, as many as the rotation and translation direction of PoseLib's ``refine_relpose``: Cayley
    rotations of ``U`` about the three axes and of ``V`` about ``V e_1`` and ``V e_2``. Rotating both about their third
    axes by the same angle leaves ``E`` unchanged, so that direction is left out and the normal equations stay regular.
    Residuals, losses, masks and step acceptance as for the fundamental matrix; ``x1`` and ``x2`` are homogeneous
    ``(N, 3)`` calibrated points. Returns matrices of unit Frobenius norm. For RANSAC, under ``torch.no_grad``.
    """
    K = E.shape[0]
    dtype, device = E.dtype, E.device
    cpu = K > 0 and device.type == "cpu" and not torch.is_grad_enabled()
    if cpu and K == 1 and mask is not None and mask.dtype == torch.bool:
        x1, x2, mask = x1[mask[0]], x2[mask[0]], None
    H = _hat_basis(dtype, device)
    eye3 = torch.eye(3, dtype=dtype, device=device)
    eye5 = torch.eye(5, dtype=dtype, device=device)
    algebraic = _epipolar_design_rows(x1, x2).T  # (9, N)
    quadratic = torch.cat([_epipolar_design_rows(x1, x1), _epipolar_design_rows(x2, x2)], 1).T  # (18, N)
    U, _, Vh = torch.linalg.svd(E)
    V = Vh.mT
    # Proper rotations: the third singular vectors do not enter E, so their signs are free.
    U = torch.cat([U[..., :2], U[..., 2:] * torch.linalg.det(U).sign()[:, None, None]], -1)
    V = torch.cat([V[..., :2], V[..., 2:] * torch.linalg.det(V).sign()[:, None, None]], -1)
    damping = torch.full((K, 1, 1), 1e-3, dtype=dtype, device=device)

    def compose(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return (U[..., :2] @ V[..., :2].mT) * 0.5**0.5

    def normal_equations(E: torch.Tensor, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Directions dE/dp: H_a E (rotations of U), -E [V e_k]_x (rotations of V about its first two axes).
        axes = (V[..., :2].mT.reshape(K * 2, 3) @ H.reshape(3, 9)).reshape(K, 2, 3, 3)
        tangent = torch.cat([H @ E[:, None], (E[:, None] @ axes).neg()], 1)
        return _sampson_normal_equations(E, tangent, algebraic, quadratic, mask, loss, scale2)

    def cayley(half: torch.Tensor) -> torch.Tensor:
        # The rotation by the vector 2 * half: Cayley transform of the half-angle skew matrix.
        skew = (half @ H.reshape(3, 9)).reshape(-1, 3, 3)
        factor = (2.0 / (1.0 + half.square().sum(1)))[:, None, None]
        return eye3 + factor * (skew + skew @ skew)

    E = compose(U, V)
    system, cost = normal_equations(E, V)
    for iteration in range(iters):
        delta = -torch.linalg.solve_ex(system[..., :5] + damping * eye5, system[..., 5:])[0][..., 0]
        U_new = cayley(0.5 * delta[:, :3]) @ U
        V_new = cayley(0.5 * (V[..., :2] @ delta[:, 3:, None])[..., 0]) @ V
        E_new = compose(U_new, V_new)
        if cpu and iteration + 1 == iters:
            cost_new = _sampson_cost(E_new, algebraic, quadratic, mask, loss, scale2)
            accepted = cost_new < cost
            return torch.where(accepted[:, None, None], E_new, E)
        system_new, cost_new = normal_equations(E_new, V_new)
        accept = (cost_new < cost)[:, None, None]
        U, V = torch.where(accept, U_new, U), torch.where(accept, V_new, V)
        E, system = torch.where(accept, E_new, E), torch.where(accept, system_new, system)
        cost = torch.where(accept[:, 0, 0], cost_new, cost)
        damping = damping * torch.where(accept, 0.1, 10.0)
    return E

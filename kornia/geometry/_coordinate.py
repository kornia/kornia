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

import torch


def _cast_to_floating_point(coordinates: torch.Tensor) -> torch.Tensor:
    """Preserve floating inputs; cast integer coordinates to at least float32."""
    if coordinates.is_floating_point():
        return coordinates
    return coordinates.to(torch.promote_types(torch.get_default_dtype(), torch.float32))


def _pixel_centre_matrix_to_edge_frame(M: torch.Tensor, coordinate_dtype: torch.dtype) -> torch.Tensor:
    r"""Express a matrix of the pixel-centre frame in the edge frame of boxes and keypoints.

    kornia's image matrices map pixel centres, with pixel ``i`` centred at ``i``. Edge coordinates are shifted,
    with pixel ``i`` spanning ``[i, i + 1)``, so a vertex ``e`` is the point ``e - 1/2`` of the pixel-centre frame. The
    same image transform on the vertices is :math:`T(+\tfrac{1}{2})\, M\, T(-\tfrac{1}{2})`. It works for any
    ``(..., D + 1, D + 1)`` homogeneous matrix: affine and perspective alike. It is exact for flips, quarter turns and
    integer translations, which keep the same numbers in both frames.

    The result is float64 when ``M`` or ``coordinate_dtype`` is, and float32 otherwise: in half precision the half-pixel
    terms round, and the translation ``257`` of a bfloat16 flip of a 257-pixel image becomes ``256``.
    :func:`~kornia.geometry.linalg.transform_points` then applies it in that dtype and returns ``coordinate_dtype``.
    """
    M = _cast_to_floating_point(M)
    M = M.to(torch.promote_types(torch.promote_types(M.dtype, coordinate_dtype), torch.float32))
    # The product in closed form, with elementwise operations only: autocast would run a matmul in reduced precision
    # and round the matrix itself. With M = [[A, b], [c, s]] and h = (1/2, ..., 1/2), the conjugate is
    # [[A + h c, b - A h + h (s - c h)], [c, s - c h]]. Its operands are float32 or float64, which the ``torch.cat``
    # below accepts in every autocast region.
    linear, translation = M[..., :-1, :-1], M[..., :-1, -1:]
    projective, scale = M[..., -1:, :-1], M[..., -1:, -1:]
    scale_out = scale - 0.5 * projective.sum(dim=-1, keepdim=True)
    # The frame correction is formed before it meets the translation: it is zero for an identity, and adding it last
    # keeps a translation far below one half intact.
    translation_out = translation + (0.5 * scale_out - 0.5 * linear.sum(dim=-1, keepdim=True))
    top = torch.cat([linear + 0.5 * projective, translation_out], dim=-1)
    return torch.cat([top, torch.cat([projective, scale_out], dim=-1)], dim=-2)

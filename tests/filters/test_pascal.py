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

import math

import numpy as np
import pytest
import torch

from kornia.core.exceptions import BaseError
from kornia.filters.kernels import get_pascal_kernel_1d, get_pascal_kernel_2d

from testing.base import BaseTester


class TestPascalKernel2d(BaseTester):
    @pytest.mark.parametrize("kernel_size", [5, 7, 9, 11, 17, 33, (9, 11), (3, 17)])
    def test_normalized_binomial_coefficients(self, kernel_size, device, dtype):
        ky, kx = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        # Pascal rows sum to 2**(size - 1), so the reference needs no tensor reduction.
        expected = torch.tensor(
            [[math.comb(ky - 1, y) * math.comb(kx - 1, x) / 2 ** (ky + kx - 2) for x in range(kx)] for y in range(ky)],
            device=device,
            dtype=dtype,
        )
        actual = get_pascal_kernel_2d(kernel_size, device=device, dtype=dtype)

        self.assert_close(actual, expected)
        self.assert_close(actual.sum(), actual.new_tensor(1.0))

    def test_unnormalized(self, device, dtype):
        actual = get_pascal_kernel_2d((3, 4), norm=False, device=device, dtype=dtype)
        expected = torch.tensor([[1, 3, 3, 1], [2, 6, 6, 2], [1, 3, 3, 1]], device=device, dtype=dtype)
        self.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "make_kernel_size",
        [
            pytest.param(lambda: 0, id="zero"),
            pytest.param(lambda: -3, id="neg"),
            pytest.param(lambda: np.array(0), id="numpy_0d_zero"),
            pytest.param(lambda: torch.tensor(0), id="tensor_0d_zero"),
            pytest.param(lambda: (0, 3), id="pair_zero_first"),
            pytest.param(lambda: (3, -1), id="pair_neg_second"),
            pytest.param(lambda: False, id="false"),
            pytest.param(lambda: True, id="true"),
            pytest.param(lambda: (True, 3), id="pair_true"),
            pytest.param(lambda: torch.tensor(True), id="tensor_bool_0d"),
            pytest.param(lambda: (torch.tensor(True), 3), id="pair_tensor_bool"),
            pytest.param(lambda: torch.tensor([True, True]), id="tensor_bool_pair"),
            pytest.param(lambda: np.bool_(True), id="numpy_bool"),
            pytest.param(lambda: (np.bool_(True), 3), id="pair_numpy_bool"),
            pytest.param(lambda: np.array(True), id="numpy_bool_0d"),
            pytest.param(lambda: np.array([True, True]), id="numpy_bool_pair"),
            pytest.param(lambda: 3.0, id="float"),
            pytest.param(lambda: (2.9, 2.9), id="pair_float"),
            pytest.param(lambda: (3, 2.9), id="pair_mixed_float"),
            pytest.param(lambda: np.array(3.0), id="numpy_0d_float"),
            pytest.param(lambda: torch.tensor(3.0), id="tensor_0d_float"),
            pytest.param(lambda: None, id="none"),
            pytest.param(lambda: "33", id="str"),
        ],
    )
    def test_non_positive_kernel_size(self, make_kernel_size):
        with pytest.raises(BaseError, match="Kernel size must be"):
            get_pascal_kernel_2d(make_kernel_size())

    @pytest.mark.parametrize(
        "make_kernel_size",
        [
            lambda: (3,),
            lambda: (),
            lambda: (3, 3, 3),
            lambda: np.array([3]),
            lambda: np.array([3, 3, 3]),
            lambda: torch.tensor([3, 3, 3]),
            lambda: (x for x in (3,)),
            lambda: (x for x in (3, 3, 3)),
        ],
        ids=[
            "tuple_1",
            "tuple_0",
            "tuple_3",
            "numpy_1",
            "numpy_3",
            "tensor_3",
            "gen_1",
            "gen_3",
        ],
    )
    def test_wrong_length_kernel_size(self, make_kernel_size):
        with pytest.raises(BaseError, match=r"2D Kernel size should have a length of 2\."):
            get_pascal_kernel_2d(make_kernel_size())

    def test_wrong_length_iterator_is_not_materialized(self):
        def _counting_gen():
            yield 3
            yield 3
            yield 3
            raise AssertionError("iterable was materialized beyond the third element")

        with pytest.raises(BaseError, match=r"2D Kernel size should have a length of 2\."):
            get_pascal_kernel_2d(_counting_gen())

    @pytest.mark.parametrize(
        "make_kernel_size",
        [
            lambda: 3,
            lambda: np.int64(3),
            lambda: np.array(3),
            lambda: torch.tensor(3),
            lambda: (3, 3),
            lambda: (np.array(3), torch.tensor(3)),
            lambda: torch.tensor([3, 3]),
            lambda: np.array([3, 3]),
            lambda: (x for x in (3, 3)),
        ],
        ids=[
            "int",
            "numpy_int",
            "numpy_0d",
            "tensor_0d",
            "tuple_pair",
            "mixed_scalar_pair",
            "tensor_pair",
            "numpy_pair",
            "gen_pair",
        ],
    )
    def test_scalar_and_pair_kernel_size(self, make_kernel_size, device, dtype):
        actual = get_pascal_kernel_2d(make_kernel_size(), norm=False, device=device, dtype=dtype)
        expected = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], device=device, dtype=dtype)
        self.assert_close(actual, expected, atol=0, rtol=0)


class TestPascalKernel1d(BaseTester):
    @pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
    def test_normalized_nonfloating_dtype(self, device, dtype):
        row = get_pascal_kernel_1d(5, device=device, dtype=dtype)
        expected = row / row.sum()
        self.assert_close(get_pascal_kernel_1d(5, norm=True, device=device, dtype=dtype), expected)
        raw = row[:, None] * row
        self.assert_close(get_pascal_kernel_2d(5, device=device, dtype=dtype), raw / raw.sum())

    @pytest.mark.parametrize(
        "kernel_size",
        [
            0,
            -1,
            -3,
            np.array(0),
            torch.tensor(0),
            False,
            True,
            torch.tensor(True),
            np.bool_(True),
            np.array(True),
            3.0,
            np.array(3.0),
            torch.tensor(3.0),
            None,
        ],
    )
    def test_non_positive_or_bool_kernel_size(self, kernel_size):
        with pytest.raises(BaseError, match="Kernel size must be"):
            get_pascal_kernel_1d(kernel_size)

    def test_index_compatible_kernel_size(self, device, dtype):
        class _Three:
            def __index__(self) -> int:
                return 3

        expected = torch.tensor([1, 2, 1], device=device, dtype=dtype)
        expected_2d = expected[:, None] * expected[None, :]
        for size in (_Three(), np.int64(3), np.array(3), torch.tensor(3)):
            actual = get_pascal_kernel_1d(size, device=device, dtype=dtype)
            self.assert_close(actual, expected, atol=0, rtol=0)
            actual_2d = get_pascal_kernel_2d((size, size), norm=False, device=device, dtype=dtype)
            self.assert_close(actual_2d, expected_2d, atol=0, rtol=0)

    def test_default_float16(self, device):
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            actual = get_pascal_kernel_2d(17, device=device)
            expected = get_pascal_kernel_2d(17, device=device, dtype=torch.float32).half()
            self.assert_close(actual, expected)
            self.assert_close(actual.sum(), actual.new_tensor(1.0))
        finally:
            torch.set_default_dtype(previous_dtype)

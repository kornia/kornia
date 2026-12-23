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
from typing import Union

import pytest
import torch
from torch.nn import Parameter
from torch.utils._python_dispatch import TorchDispatchMode

from kornia.geometry.quaternion import Quaternion, average_quaternions

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    assert_deepcopy_copies_state_as_leaves,
    dynamo_is_available,
)


def _quaternion_arithmetic_tol(dtype: torch.dtype) -> dict:
    """Return the tolerance of a short chain of Quaternion products and powers, which run in the data dtype.

    A product rounds each of its sums of four products and a power its norm, angle, sine and cosine, so in float16 and
    bfloat16 such a chain is a few eps off on unit-norm entries (up to 3 eps over 5000 random quaternions); 4 eps
    absolute holds that, while a wrong sign or factor misses by a sizeable fraction of 1. Other dtypes get no override.
    """
    if dtype in (torch.float16, torch.bfloat16):
        return {"rtol": 0.0, "atol": 4 * torch.finfo(dtype).eps}
    return {}


class TestQuaternion(BaseTester):
    def _make_rand_data(self, device, dtype, batch_size):
        shape = [] if batch_size is None else [batch_size]
        return torch.rand([*shape, 4], device=device, dtype=dtype)

    def test_smoke(self, device, dtype):
        q = Quaternion.from_coeffs(1.0, 0.0, 0.0, 0.0)
        q = q.to(device, dtype)
        q_data = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        assert isinstance(q, Quaternion)
        assert q.shape == (4,)
        self.assert_close(q.data, q_data)
        self.assert_close(q.q, q_data)
        self.assert_close(q.real, q_data[..., 0])
        self.assert_close(q.scalar, q_data[..., 0])
        self.assert_close(q.vec, q_data[..., 1:])

    def test_from_coeffs_integer_and_types(self) -> None:
        # 1. Normal Python float coefficients produce (4,)
        q_float = Quaternion.from_coeffs(1.0, 0.0, 0.0, 0.0)
        assert q_float.data.is_floating_point()
        assert q_float.data.dtype == torch.get_default_dtype()
        assert q_float.data.shape == (4,)
        self.assert_close(q_float.data, torch.tensor([1.0, 0.0, 0.0, 0.0]))

        # 2. Integer-only coefficients produce floating-point data with default dtype
        q_int = Quaternion.from_coeffs(1, 0, 0, 0)
        assert q_int.data.is_floating_point()
        assert q_int.data.dtype == torch.get_default_dtype()
        assert q_int.data.shape == (4,)
        self.assert_close(q_int.data, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        # Operations on integer-constructed quaternion must succeed
        self.assert_close(q_int.matrix(), torch.eye(3))
        self.assert_close(q_int.to_axis_angle(), torch.zeros(3))

        # Mixed float and int coefficients
        q_mixed = Quaternion.from_coeffs(1, 0.0, 0, 0.0)
        assert q_mixed.data.is_floating_point()
        assert q_mixed.data.dtype == torch.get_default_dtype()

        # 3. Complex Python scalar coefficients raise ValueError
        with pytest.raises(ValueError, match="real"):
            Quaternion.from_coeffs(1 + 2j, 0, 0, 0)

        # 4. Complex tensor coefficients raise ValueError
        with pytest.raises(ValueError, match="real"):
            Quaternion.from_coeffs(torch.tensor(1.0 + 1.0j), 0.0, 0.0, 0.0)

        # 5. Four tensor coefficients of shape (1,) preserve original upstream behavior
        t_w = torch.tensor([1.0])
        t_z = torch.tensor([0.0])
        q_1d = Quaternion.from_coeffs(t_w, t_z, t_z, t_z)
        expected_shape = torch.tensor([t_w, t_z, t_z, t_z]).shape
        assert q_1d.data.shape == expected_shape

        # 6. Mixed float32 and float64 tensor coefficients preserve original behavior (promote to float64)
        t_f32 = torch.tensor(1.0, dtype=torch.float32)
        t_f64 = torch.tensor(0.0, dtype=torch.float64)
        q_promoted = Quaternion.from_coeffs(t_f32, t_f64, t_f32, t_f32)
        expected_promoted = torch.tensor([t_f32, t_f64, t_f32, t_f32])
        assert q_promoted.data.dtype == expected_promoted.dtype
        assert q_promoted.data.dtype == torch.float64

        # Default floating-point dtype behavior when default is changed
        orig_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            q_f64_default = Quaternion.from_coeffs(1, 0, 0, 0)
            assert q_f64_default.data.dtype == torch.float64
        finally:
            torch.set_default_dtype(orig_default)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_init(self, device, dtype, batch_size):
        q1 = Quaternion.identity(batch_size, device, dtype)
        q2 = Quaternion(q1.data)
        assert isinstance(q2, Quaternion)
        self.assert_close(q1, q2)

    def test_init_fail(self):
        with pytest.raises(TypeError):
            _ = Quaternion("q")

        with pytest.raises(TypeError):
            _ = Quaternion([1, 0, 0, 0])

        with pytest.raises(TypeError):
            _ = Quaternion(1, [0, 0, 0])

    def test_constructor_scalar_tensre(self, device, dtype):
        with pytest.raises(ValueError):
            Quaternion(torch.tensor(1.0, device=device, dtype=dtype))

    def test_constructor_wrong_last_dim(self, device, dtype):
        with pytest.raises(ValueError):
            Quaternion(torch.randn(3, 5, device=device, dtype=dtype))

    def test_constructor_valid_shape(self, device, dtype):
        data = torch.randn(2, 4, device=device, dtype=dtype)
        q = Quaternion(data)
        self.assert_close(q.data, data)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_random(self, device, dtype, batch_size):
        q = Quaternion.random(batch_size, device, dtype)
        q_n = q.normalize().norm()
        self.assert_close(q_n, q_n.new_ones(q_n.shape))

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_minus(self, device, dtype, batch_size):
        data = self._make_rand_data(device, dtype, batch_size)
        q = Quaternion(data)
        q = q.to(device, dtype)
        self.assert_close(-q, -data)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_add(self, device, dtype, batch_size):
        d1 = self._make_rand_data(device, dtype, batch_size)
        d2 = self._make_rand_data(device, dtype, batch_size)
        q1 = Quaternion(d1)
        q2 = Quaternion(d2)
        q3 = q1 + q2
        assert isinstance(q3, Quaternion)
        self.assert_close(q3, d1 + d2)
        q1 += q2
        self.assert_close(q1, q3)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_subtract(self, device, dtype, batch_size):
        d1 = self._make_rand_data(device, dtype, batch_size)
        d2 = self._make_rand_data(device, dtype, batch_size)
        q1 = Quaternion(d1)
        q2 = Quaternion(d2)
        q3 = q1 - q2
        assert isinstance(q3, Quaternion)
        self.assert_close(q3, d1 - d2)
        q1 -= q2
        self.assert_close(q1, q3)

    def test_multiplication_of_bases(self, device, dtype):
        one = Quaternion.from_coeffs(1.0, 0.0, 0.0, 0.0).to(device, dtype)
        i = Quaternion.from_coeffs(0.0, 1.0, 0.0, 0.0).to(device, dtype)
        j = Quaternion.from_coeffs(0.0, 0.0, 1.0, 0.0).to(device, dtype)
        k = Quaternion.from_coeffs(0.0, 0.0, 0.0, 1.0).to(device, dtype)

        self.assert_close(i * i, j * j)
        self.assert_close(j * j, k * k)
        self.assert_close(k * k, i * j * k)
        self.assert_close(i * j * k, -one)

        self.assert_close(i * j, k)
        self.assert_close(i * i, -one)
        self.assert_close(i * k, -j)
        self.assert_close(j * i, -k)
        self.assert_close(j * j, -one)
        self.assert_close(j * k, i)
        self.assert_close(k * i, j)
        self.assert_close(k * j, -i)
        self.assert_close(k * k, -one)
        self.assert_close(i * j * k, -one)

    def test_division_of_bases(self, device, dtype):
        one = Quaternion.from_coeffs(1.0, 0.0, 0.0, 0.0).to(device, dtype)
        i = Quaternion.from_coeffs(0.0, 1.0, 0.0, 0.0).to(device, dtype)
        j = Quaternion.from_coeffs(0.0, 0.0, 1.0, 0.0).to(device, dtype)
        k = Quaternion.from_coeffs(0.0, 0.0, 0.0, 1.0).to(device, dtype)

        self.assert_close(i / i, j / j)
        self.assert_close(j / j, k / k)
        self.assert_close(k / k, one)
        self.assert_close(k / -k, -one)

        self.assert_close(i / j, -k)
        self.assert_close(i / i, one)
        self.assert_close(i / k, j)
        self.assert_close(j / i, k)
        self.assert_close(j / j, one)
        self.assert_close(j / k, -i)
        self.assert_close(k / i, -j)
        self.assert_close(k / j, i)
        self.assert_close(k / k, one)
        self.assert_close(i / -j, k)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_pow(self, device, dtype, batch_size):
        q = Quaternion.random(batch_size, device, dtype)
        q1 = Quaternion.identity(batch_size, device, dtype)
        tol = _quaternion_arithmetic_tol(dtype)
        self.assert_close(q**0, q1, **tol)
        self.assert_close(q**1, q, **tol)
        self.assert_close(q**2, q * q, **tol)
        self.assert_close(q**-1, q.inv(), **tol)
        self.assert_close((q**0.5) * (q**0.5), q, **tol)
        self.assert_close((q1**1), q1, **tol)
        self.assert_close((q1**2), q1, **tol)

    def test_pow_non_unit(self, device, dtype):
        # issue #4926: q**t keeps the norm, |q**t| == |q|**t, so it agrees with * and inv() for non-unit q
        data = [[1.0, 0.5, 0.0, 0.0], [0.5, -0.25, 0.5, 0.25], [1.5, 0.0, 0.5, -0.5], [0.0, 0.0, 0.75, 0.0]]
        q = Quaternion(torch.tensor(data, device=device, dtype=dtype))
        self.assert_close(q**0, Quaternion.identity(4, device, dtype))
        self.assert_close(q**1, q)
        self.assert_close(q**2, q * q)
        self.assert_close(q**-1, q.inv())
        self.assert_close((q**0.5) * (q**0.5), q)
        self.assert_close((q**0.5).norm(), q.norm() ** 0.5)
        # the direction is the power of the unit quaternion, as before
        self.assert_close((q**0.5).normalize(), q.normalize() ** 0.5)

    def test_pow_real_axis(self, device, dtype):
        q = Quaternion(torch.tensor([[2.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype))
        self.assert_close(q**2, q * q)
        self.assert_close(q**-1, q.inv())
        expected = torch.tensor([2.0**0.5, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        self.assert_close((q**0.5).data[0], expected)

    def test_pow_negative_real_axis_4955(self, device, dtype):
        # #4955 (fixed): on the negative real axis theta = pi and the axis n = v / |v| is undefined, so q**t returned
        # |q|**t cos(t pi) in the scalar and zeros elsewhere: [-2, 0, 0, 0]**0.5 was the zero quaternion. n = e_x is
        # taken there, so |q**t| == |q|**t, (q**0.5)**2 == q and the value is the limit from the +x side of the axis.
        eps = torch.finfo(dtype).eps
        q = Quaternion(torch.tensor([[-2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype))
        root = q**0.5
        expected = torch.tensor([[0.0, 2.0**0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device=device, dtype=dtype)
        self.assert_close(root.data, expected, rtol=4 * eps, atol=4 * eps)
        self.assert_close(root * root, q, rtol=4 * eps, atol=8 * eps)
        quarter = q**0.25
        self.assert_close(quarter.norm(), q.norm() ** 0.25)
        self.assert_close(quarter.polar_angle, torch.full((2,), math.pi / 4, device=device, dtype=dtype))
        self.assert_close(quarter * quarter, root, rtol=4 * eps, atol=8 * eps)
        self.assert_close((q**-0.5) * root, Quaternion.identity(2, device, dtype), rtol=4 * eps, atol=8 * eps)
        # Just off the axis on the +x side the power is continuous with the value on it.
        delta = math.sqrt(eps)
        near = Quaternion(torch.tensor([-2.0, delta, 0.0, 0.0], device=device, dtype=dtype)) ** 0.5
        self.assert_close(near.data, root.data[0], rtol=0.0, atol=delta)
        # An integer t is not on a branch cut: the vector part stays exactly zero and * and inv() agree, as before.
        for t in (-1.0, 2, 3.0):
            assert torch.equal((q**t).vec, torch.zeros_like(q.vec))
        self.assert_close(q**2, q * q)
        self.assert_close(q**-1, q.inv())
        # For an odd nearest integer k (t = 1.25, -0.75) sin(t pi) = -sin(pi (t - k)): x follows sin(t pi).
        for t in (1.25, -0.75):
            norm_t = torch.tensor([[2.0**t], [1.0]], device=device, dtype=dtype)
            unit = torch.tensor([[math.cos(t * math.pi), math.sin(t * math.pi), 0.0, 0.0]], device=device, dtype=dtype)
            self.assert_close((q**t).data, norm_t * unit, rtol=4 * eps, atol=4 * eps)

    def test_pow_negative_real_axis_gradient_is_finite_4955(self, device, dtype):
        # The output jumps across the cut, so the gradient there has no defined value; it is finite, not nan.
        data = torch.tensor([[-2.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype, requires_grad=True)
        (Quaternion(data) ** 0.5).data.sum().backward()
        assert torch.isfinite(data.grad).all()

    def test_pow_tensor_exponent(self, device, dtype):
        # A tensor t, 0-d or one exponent per quaternion, gives the power of the float t and keeps its gradient.
        q = Quaternion(torch.tensor([[-2.0, 0.0, 0.0, 0.0], [0.5, 0.3, -0.2, 0.1]], device=device, dtype=dtype))
        t = torch.tensor(0.5, device=device, dtype=dtype, requires_grad=True)
        self.assert_close((q**t).data, (q**0.5).data)
        ts = torch.tensor([[1.25], [-0.75]], device=device, dtype=dtype)
        self.assert_close((q**ts).data, torch.stack(((q**1.25).data[0], (q**-0.75).data[1])))
        # x = |q|^t sin(t pi) on the cut: dx/dt = |q|^t (log|q| sin(t pi) + pi cos(t pi)) = sqrt(2) log(2) at 0.5.
        (q**t).data[0, 1].backward()
        self.assert_close(t.grad, torch.tensor(2.0**0.5 * math.log(2.0), device=device, dtype=dtype))

    @pytest.mark.parametrize(
        "exponent,expected",
        [
            (-1.0, [-math.pi, -math.pi / 2]),
            (0.0, [math.pi, math.pi]),
            (1.0, [-math.pi, -2 * math.pi]),
            (2.0, [math.pi, 4 * math.pi]),
        ],
    )
    @pytest.mark.parametrize("batched_exponent", [False, True])
    def test_pow_integer_tensor_exponent_gradient(self, device, dtype, exponent, expected, batched_exponent):
        # On the chosen e_x branch, x(t) = |q|**t sin(pi*t), so at an integer k:
        # dx/dt = |q|**k pi (-1)**k, even though the forward vector is exactly zero.
        q = Quaternion(torch.tensor([[-1.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype))
        shape = (2, 1) if batched_exponent else ()
        t = torch.full(shape, exponent, device=device, dtype=dtype, requires_grad=True)
        result = q**t
        assert torch.equal(result.vec, torch.zeros_like(result.vec))
        result.vec[..., 0].sum().backward()
        reference = torch.tensor(expected, device=device, dtype=dtype)
        self.assert_close(t.grad, reference[:, None] if batched_exponent else reference.sum())

    @pytest.mark.parametrize("exponent", [-1.0, 0.0, 1.0, 2.0])
    def test_pow_integer_exponent_gradcheck(self, device, exponent):
        q = Quaternion(torch.tensor([[-1.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float64))
        t = torch.full((2, 1), exponent, device=device, dtype=torch.float64, requires_grad=True)
        self.gradcheck(lambda power: (q**power).data, (t,))

    def test_dynamo_pow_integer_tensor_exponent_gradient(self, device, dtype, torch_optimizer):
        def power(data, exponent):
            # Explicit method dispatch avoids Dynamo treating q ** tensor as Tensor.pow.
            return Quaternion(data).__pow__(exponent).data

        data = torch.tensor([-1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        t = torch.tensor(1.0, device=device, dtype=dtype, requires_grad=True)
        result = torch_optimizer(power, fullgraph=True)(data, t)
        result[1].backward()
        self.assert_close(t.grad, torch.tensor(-math.pi, device=device, dtype=dtype))

    @pytest.mark.parametrize("t", [-1.0, 0.5, 2.0])
    def test_pow_gradcheck(self, device, t):
        # the first quaternion lies on the real axis, where the vector part has zero norm; the last is pure imaginary
        # (w = 0), where the unselected real-axis arm divides by w
        data = torch.tensor(
            [[2.0, 0.0, 0.0, 0.0], [1.0, 0.5, -0.3, 0.2], [0.0, 0.3, -0.4, 0.5]], device=device, dtype=torch.float64
        )
        self.gradcheck(lambda x: (Quaternion(x) ** t).data, (data,))

    @pytest.mark.parametrize("t", [-1.0, 2.0, 3.0])
    def test_pow_gradcheck_negative_real_axis(self, device, t):
        # q = -2 has theta = pi, where the real-axis limit t * cos(t * theta) / w carries the signs of cos(t * pi) and
        # of w. Only integer t: for a non-integer t the negative real axis is a branch cut with no derivative.
        data = torch.tensor([[-2.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float64)
        self.gradcheck(lambda x: (Quaternion(x) ** t).data, (data,))

    def test_polar_angle(self, device, dtype):
        # polar_angle is acos(w / |q|), half the rotation angle, in [0, pi], and the same for every positive scale of q
        angles = torch.tensor([0.0, 0.3, 1.2, math.pi / 2, math.pi - 0.1, math.pi], dtype=torch.float64)
        axis = torch.tensor(
            [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [-0.36, 0.48, 0.8], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        data = torch.cat((angles.cos()[:, None], angles.sin()[:, None] * axis.double()), -1)
        q = Quaternion(data.to(device=device, dtype=dtype))
        expected = angles.to(device=device, dtype=dtype)
        self.assert_close(q.polar_angle, expected)
        self.assert_close((q * 3.0).polar_angle, expected)
        self.assert_close(Quaternion(q.data[1]).polar_angle, expected[1])

    def test_polar_angle_small_angle(self, device, dtype):
        # below sqrt(eps) the norm of q rounds to |w|, so acos(w / |q|) returned exactly 0 for an angle that is not
        # zero (#4927); q = (1, tan(theta) n) has polar angle theta whatever the formula
        eps = torch.finfo(dtype).eps
        theta = math.sqrt(eps) / 8
        data = torch.tensor([[1.0, math.tan(theta) * 0.6, 0.0, math.tan(theta) * 0.8]], device=device, dtype=dtype)
        expected = torch.tensor([theta], device=device, dtype=dtype)
        # no absolute tolerance, the old result 0 is within the default one
        self.assert_close(Quaternion(data).polar_angle, expected, rtol=8 * eps, atol=0.0)

    def test_polar_angle_gradient_is_zero_on_the_real_axis(self, device, dtype):
        # acos has an infinite derivative at 1, so the gradient of polar_angle used to be nan at the identity and at
        # every other quaternion with a zero vector part (#4927); atan2(|v|, w) gives the zero subgradient there
        data = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.8, 0.0, 0.6, 0.0]],
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        Quaternion(data).polar_angle.sum().backward()
        self.assert_close(data.grad[:3], torch.zeros_like(data.grad[:3]), rtol=0.0, atol=0.0)
        # d acos(w / |q|) / d(w, x, y, z) at (0.8, 0, 0.6, 0) is (-0.6, 0, 0.8, 0)
        expected = torch.tensor([-0.6, 0.0, 0.8, 0.0], device=device, dtype=dtype)
        self.assert_close(data.grad[3], expected)

    def test_polar_angle_gradcheck(self, device):
        # identity, negative real axis, generic, and pure imaginary (w = 0)
        data = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0], [1.0, 0.5, -0.3, 0.2], [0.0, 0.3, -0.4, 0.5]],
            device=device,
            dtype=torch.float64,
        )
        self.gradcheck(lambda x: Quaternion(x).polar_angle, (data,))

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_quaternion_scalar_multiplication(self, device, dtype, batch_size):
        """Test scalar multiplication for issue #3101."""
        # Create a quaternion with parameters to test gradient flow
        q_data = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        if batch_size is not None:
            q_data = q_data.repeat(batch_size, 1)
        q = Quaternion(Parameter(q_data))  # the Parameter is the leaf that requires grad

        # This should not raise a TypeError
        result = q * q * 5

        # Verify the result has proper gradient tracking
        assert result.data.shape == q_data.shape
        self.assert_close(result.data, 5 * q_data)
        assert result.data.requires_grad

        # Backward pass should work
        loss = result.data.sum()
        loss.backward()

        # The quaternion's parameter should have gradients
        assert q.data.grad is not None

    @pytest.mark.parametrize(("left_batch", "right_batch"), [(None, 3), (3, None), (1, 3), (3, 1)])
    def test_mul_broadcasts_an_unbatched_or_size_one_batch(self, device, dtype, left_batch, right_batch):
        # #6481: the Hamilton product used to raise in torch.linalg.cross when one operand was unbatched
        q1 = Quaternion.random(left_batch, device, dtype)
        q2 = Quaternion.random(right_batch, device, dtype)
        expected = torch.stack(
            [(Quaternion(a) * Quaternion(b)).data for a, b in zip(*torch.broadcast_tensors(q1.data, q2.data))]
        )
        self.assert_close((q1 * q2).data, expected)

    def test_mul_unbatched_by_a_tensor_of_scalars(self, device, dtype):
        q = Quaternion.random(None, device, dtype)
        s = torch.tensor([1.0, 2.0, -3.0], device=device, dtype=dtype)
        expected = s[:, None] * q.data
        self.assert_close((q * s).data, expected)
        self.assert_close((s * q).data, expected)

    @pytest.mark.parametrize(("left_shape", "right_shape"), [((3, 4), (2, 4)), ((2, 3, 4), (3, 4))])
    def test_mul_incompatible_batches_raise(self, device, dtype, left_shape, right_shape):
        q1 = Quaternion(torch.rand(left_shape, device=device, dtype=dtype))
        q2 = Quaternion(torch.rand(right_shape, device=device, dtype=dtype))
        with pytest.raises(ValueError, match="Cannot multiply quaternions of batch shapes"):
            q1 * q2

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_inverse(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        q2 = Quaternion.identity(batch_size, device, dtype)
        self.assert_close(q1 * q1.inv(), q2, **(_quaternion_arithmetic_tol(dtype) or {"rtol": 1e-4, "atol": 1e-4}))

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_conjugate(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        q2 = Quaternion.random(batch_size, device, dtype)
        self.assert_close((q1 * q2).conj(), q2.conj() * q1.conj())

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_double_conjugate(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        self.assert_close(q1, q1.conj().conj())

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_norm(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        q2 = Quaternion.random(batch_size, device, dtype)
        self.assert_close((q1 * q2).norm(), q1.norm() * q2.norm())

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_norm_shape(self, device, dtype, batch_size):
        q = Quaternion.random(batch_size, device, dtype)
        expected_shape = () if batch_size is None else (batch_size,)
        self.assert_close(tuple(q.norm().shape), expected_shape)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_normalize(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        q1_n = q1.normalize().norm()
        self.assert_close(q1_n, q1_n.new_ones(q1_n.shape))

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_matrix(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        m1 = q1.matrix()
        q2 = Quaternion.from_matrix(m1)
        for qq1, qq2 in zip(q1.data, q2.data):
            try:
                self.assert_close(qq1, qq2)
            except Exception:
                self.assert_close(qq1, -qq2)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_from_matrix_check_rotation(self, device, dtype, batch_size):
        # kornia#4773: the reflection diag(-1, 1, 1) is orthogonal but has det = -1, and by default
        # comes back as the non-unit quaternion [0.7071, 0, 0, 0] rather than being rejected.
        reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=dtype))
        reflection = reflection.repeat(batch_size, 1, 1)

        assert Quaternion.from_matrix(reflection).data.shape == (batch_size, 4)
        with pytest.raises(ValueError, match="reflection"):
            Quaternion.from_matrix(reflection, check_rotation=True)

        rotation = Quaternion.random(batch_size, device, dtype).matrix()
        self.assert_close(
            Quaternion.from_matrix(rotation, check_rotation=True).data,
            Quaternion.from_matrix(rotation).data,
        )

    @pytest.mark.parametrize("batch_size", [1, 2, 5])
    def test_getitem(self, device, dtype, batch_size):
        q = Quaternion.random(batch_size, device, dtype)
        for i in range(batch_size):
            q1 = q[i]
            self.assert_close(q1.data, q.data[i])

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_axis_angle(self, device, dtype, batch_size):
        q1 = Quaternion.random(batch_size, device, dtype)
        # The reference axis-angle vector is derived in float64 from the stored coefficients, so that only the
        # conversion under test runs in the dtype: arccos near w = 1 amplifies a half-precision rounding of w. A
        # half-precision random quaternion is unit norm only to about eps, and axis = vec / sin(angle / 2) inflates
        # that error near w = -1, so the coefficients are normalized first. The reference runs on the CPU, since MPS
        # has no float64.
        q64 = q1.data.cpu().double()
        q64 = q64 / q64.norm(dim=-1, keepdim=True)
        angle = 2 * q64[..., :1].arccos()
        axis = q64[..., 1:] / (angle / 2).sin()
        axis_angle = (axis * angle).to(device=device, dtype=dtype)
        q2 = Quaternion.from_axis_angle(axis_angle)
        q2 = q2.to(device, dtype)
        self.assert_close(q1, q2)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_to_axis_angle(self, device, dtype, batch_size):
        random_coefs = torch.tensor(
            [
                [2.5398e-04, -2.2677e-01, -8.3897e-01, 4.9467e-01],
                [-1.7005e-01, -1.0974e-01, 3.7635e-01, -9.0410e-01],
                [9.1273e-01, 4.8935e-02, -6.2994e-03, 4.0558e-01],
                [-9.8316e-01, 5.4078e-03, 1.4471e-01, 1.1145e-01],
                [4.5794e-02, -7.0831e-01, 6.7577e-01, 1.9883e-01],
            ],
            device=device,
            dtype=dtype,
        )

        random_coefs = random_coefs[0] if batch_size is None else random_coefs[:batch_size]
        q = Quaternion(random_coefs)
        axis_angle_actual = q.to_axis_angle()

        axis_angle_expected = torch.tensor(
            [
                [-0.7123, -2.6353, 1.5538],
                [0.3118, -1.0693, 2.5687],
                [0.1008, -0.0130, 0.8356],
                [-0.0109, -0.2911, -0.2242],
                [-2.1626, 2.0632, 0.6071],
            ],
            device=device,
            dtype=dtype,
        )

        axis_angle_expected = axis_angle_expected[0] if batch_size is None else axis_angle_expected[:batch_size]
        assert axis_angle_actual.shape == axis_angle_expected.shape

        if dtype in (torch.float16, torch.bfloat16):
            # the 4-decimal literals and the result each round to the dtype, half an ULP of up to 2.6: the defaults
            self.assert_close(axis_angle_expected, axis_angle_actual)
        else:
            self.assert_close(axis_angle_expected, axis_angle_actual, 1e-4, 1e-4)

    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_slerp(self, device, dtype, batch_size):
        for axis in torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]):
            axis = axis.to(device, dtype)
            if batch_size is not None:
                axis = axis.repeat(batch_size, 1)
            q1 = Quaternion.from_axis_angle(axis * 0)
            q1.to(device, dtype)
            q2 = Quaternion.from_axis_angle(axis * 3.14159)
            q2.to(device, dtype)
            for t in torch.linspace(0.1, 1, 10):
                q3 = q1.slerp(q2, t)
                q4 = Quaternion.from_axis_angle(axis * t * 3.14159)
                self.assert_close(q3, q4)

    def test_slerp_takes_the_short_arc(self, device, dtype):
        # q and -q are the same rotation; the interpolation must not depend on the stored sign (#4944).
        # a and b are 0.33 rad apart with dot(a, b) = 0.986, so dot(a, -b) < 0.
        a = Quaternion.from_axis_angle(torch.tensor([[0.3, 0.2, -0.1]], device=device, dtype=dtype))
        b = Quaternion.from_axis_angle(torch.tensor([[0.5, 0.1, 0.15]], device=device, dtype=dtype))
        rel_angle = (a.inv() * b).to_axis_angle().norm()
        for t in (0.25, 0.5, 0.75):
            short = a.slerp(b, t).matrix()
            self.assert_close(a.slerp(-b, t).matrix(), short)
            # the interpolant sits at t times the relative angle from a
            self.assert_close((a.inv() * a.slerp(-b, t)).to_axis_angle().norm(), t * rel_angle)

    def test_slerp_exact_half_turn_follows_the_stored_sign(self, device, dtype):
        # At an exact half turn both arcs are equally short. The arc follows the sign of the vector part of
        # q0^-1 q1, so q1 and -q1 take opposite arcs, each of length t * pi from q0 (see the slerp docstring).
        # Every product below is exact, so the real part of q0^-1 q1 is exactly zero in every dtype.
        q0 = Quaternion(torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype))
        q1 = q0 * Quaternion(torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device, dtype=dtype))
        for t in (0.25, 0.5):
            for sign in (1.0, -1.0):
                rel = (q0.inv() * q0.slerp(q1 * sign, t)).to_axis_angle()
                expected = torch.tensor([[sign * t * math.pi, 0.0, 0.0]], device=device, dtype=dtype)
                self.assert_close(rel, expected)

    def test_slerp_gradient_is_finite_at_equal_endpoints(self, device, dtype):
        # slerp(q, q, t) = q is smooth in both endpoints; its gradient must not be nan (#4927).
        q = Quaternion.from_axis_angle(torch.tensor([[0.3, 0.2, -0.1]], device=device, dtype=dtype)).data
        q0 = q.clone().requires_grad_(True)
        q1 = q.clone().requires_grad_(True)
        Quaternion(q0).slerp(Quaternion(q1), 0.3).data.sum().backward()
        assert torch.isfinite(q0.grad).all()
        assert torch.isfinite(q1.grad).all()

    @pytest.mark.parametrize("batch_size", [1, 2, 3, 4])
    def test_slerp_per_batch_ratio_4991(self, device, dtype, batch_size):
        # #4991: a (B,) ratio is one ratio per quaternion, like a (B, 1) one. With B == 3 it used to scale the
        # x, y and z components of every rotation vector instead, and other B > 1 raised.
        torch.manual_seed(0)
        q0 = Quaternion(torch.nn.functional.normalize(torch.randn(batch_size, 4, device=device, dtype=dtype), dim=-1))
        q1 = Quaternion(torch.nn.functional.normalize(torch.randn(batch_size, 4, device=device, dtype=dtype), dim=-1))
        t = torch.linspace(0.1, 0.9, batch_size, device=device, dtype=dtype)
        expected = torch.cat([q0[i : i + 1].slerp(q1[i : i + 1], float(t[i])).data for i in range(batch_size)])
        self.assert_close(q0.slerp(q1, t).data, expected)
        self.assert_close(q0.slerp(q1, t[:, None]).data, expected)

    @pytest.mark.parametrize("batch_size", [None, 2])
    def test_slerp_scalar_tensor_ratio(self, device, dtype, batch_size):
        # A 0-d tensor ratio is a scalar, like a float, also on another device or in another dtype: giving it a
        # trailing axis for #4991 made it a (1,) tensor, which an unbatched quaternion then refused.
        q0 = Quaternion.identity(batch_size, device=device, dtype=dtype)
        q1 = Quaternion(torch.tensor([1.0, 0.5, 0.0, 0.0], device=device, dtype=dtype))
        if batch_size is not None:
            q1 = Quaternion(q1.data.repeat(batch_size, 1))
        expected = q0.slerp(q1, 0.3).data
        for t in (torch.tensor(0.3, device=device, dtype=dtype), torch.tensor(0.3, dtype=torch.float64)):
            out = q0.slerp(q1, t).data
            assert out.dtype == dtype
            self.assert_close(out, expected)

    def test_slerp_gradcheck(self, device):
        q0 = Quaternion.from_axis_angle(torch.tensor([[0.3, 0.2, -0.1]], device=device, dtype=torch.float64)).data
        q1 = Quaternion.from_axis_angle(torch.tensor([[0.5, 0.1, 0.15]], device=device, dtype=torch.float64)).data
        self.gradcheck(lambda a, b: Quaternion(a).slerp(Quaternion(b), 0.3).data, (q0, q1))
        self.gradcheck(lambda a, b: Quaternion(a).slerp(Quaternion(b), 0.3).data, (q0, q0.detach().clone()))

    def test_from_to_euler_values(self, device, dtype):
        # num_samples = 5
        # data = 2 * torch.rand(3, num_samples, device=device, dtype=dtype) - 1
        # roll, pitch, yaw = torch.pi * data
        roll = torch.tensor(
            [2.6518599987, 0.0612506270, 1.2417907715, 2.8829660416, -1.9961174726, 0], device=device, dtype=dtype
        )

        pitch = torch.tensor(
            [2.3267219067, -2.7309591770, -1.4011553526, -2.1962766647, 2.1454355717, 0], device=device, dtype=dtype
        )

        yaw = torch.tensor(
            [-0.8856627345, 0.2605336905, 0.4579202533, -1.3095731735, 0.6096843481, 0], device=device, dtype=dtype
        )

        euler_expected = torch.tensor(
            [
                [-0.4897327125, 0.8148705959, 2.2559301853],
                [-3.0803420544, -0.4106334746, -2.8810589314],
                [1.2417914867, -1.4011553526, 0.4579201937],
                [-0.2586266696, -0.9453159571, 1.8320195675],
                [1.1454752684, 0.9961569905, -2.5319085121],
                [0, 0, 0],
            ],
            device=device,
            dtype=dtype,
        )

        q = Quaternion.from_euler(roll, pitch, yaw)
        euler = q.to_euler()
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

    def test_deepcopy_with_autograd_history_4923(self, device, dtype):
        # Data with a grad_fn is registered as a buffer, which torch cannot deep-copy; the copy holds it as a new
        # leaf.
        w = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype, requires_grad=True)
        q = Quaternion(w * 2)
        copied = assert_deepcopy_copies_state_as_leaves(q)
        self.assert_close(copied.data.detach(), q.data.detach(), rtol=0, atol=0)
        q.data.sum().backward()
        assert w.grad is not None


def _to_tensor(x: Union[torch.Tensor, Quaternion]) -> torch.Tensor:
    # Unwrap Quaternion/Parameter to a plain Tensor for comparisons
    if isinstance(x, Quaternion):
        x = x.data
    if isinstance(x, torch.nn.Parameter):
        x = x.data
    if x.ndim == 2 and x.shape[0] == 1:
        x = x.squeeze(0)
    return x


def _align_sign(q: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # Flip sign of q so it points roughly in the same direction as ref
    if torch.dot(q, ref) < 0:
        return -q
    return q


class TestQuaternionState(BaseTester):
    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_plain_tensor_is_persistent_buffer(self, device, dtype, requires_grad):
        data = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype, requires_grad=requires_grad)
        q = Quaternion(data)
        assert q.data is data
        assert q.data.requires_grad == requires_grad
        assert not isinstance(q.data, Parameter)
        assert list(q.named_parameters()) == []
        assert dict(q.named_buffers())["_data"] is data
        assert q.state_dict(keep_vars=True)["_data"] is data

    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_explicit_parameter_keeps_identity(self, device, dtype, requires_grad):
        data = Parameter(torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype), requires_grad)
        q = Quaternion(data)
        assert q.data is data
        assert q.data.requires_grad == requires_grad
        assert dict(q.named_parameters())["_data"] is data
        assert list(q.named_buffers()) == []
        assert q.state_dict(keep_vars=True)["_data"] is data

    def test_parameter_optimizer_updates_callers_tensor(self, device, dtype):
        data = Parameter(torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype))
        q = Quaternion(data)
        optimizer = torch.optim.SGD(q.parameters(), lr=0.25)
        q.norm().sum().backward()
        self.assert_close(data.grad, torch.full_like(data, 0.5))
        optimizer.step()
        assert q.data is data
        self.assert_close(data, torch.full_like(data, 0.375))

    @pytest.mark.parametrize("non_leaf", [False, True])
    def test_tensor_keeps_autograd_connection(self, device, dtype, non_leaf):
        leaf = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype, requires_grad=True)
        data = -leaf if non_leaf else leaf  # Both signs represent the same unit rotation.
        q = Quaternion(data)
        assert q.data is data
        assert q.data.is_leaf == (not non_leaf)
        assert q.data.grad_fn is data.grad_fn
        assert not isinstance(q.data, Parameter)
        q.norm().sum().backward()
        self.assert_close(leaf.grad, leaf.detach())

    @pytest.mark.parametrize("as_parameter", [False, True])
    def test_state_dict_round_trip(self, device, dtype, as_parameter):
        saved = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device, dtype=dtype)
        stale = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype)
        source = Quaternion(Parameter(saved) if as_parameter else saved)
        target = Quaternion(Parameter(stale.clone()) if as_parameter else stale.clone())
        target_data = target.data
        target.load_state_dict(source.state_dict())
        assert target.data is target_data
        self.assert_close(target.data, saved)
        self.assert_close(target.matrix(), source.matrix())
        expected = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device, dtype=dtype))[None]
        self.assert_close(target.matrix(), expected)

    @pytest.mark.parametrize("as_parameter", [False, True])
    def test_to_returns_new_quaternion(self, device, dtype, as_parameter):
        data = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype)
        q = Quaternion(Parameter(data) if as_parameter else data)
        same_dtype = q.to(dtype=dtype)
        assert same_dtype is not q
        assert same_dtype.data is q.data
        other = torch.float16 if dtype == torch.float32 else torch.float32
        converted = q.to(dtype=other)
        assert converted is not q
        assert converted.data.dtype == other
        assert q.data.dtype == dtype
        self.assert_close(converted.data, data.to(other))

    def test_old_checkpoint_missing_rotation_4923(self, device, dtype):
        q = Quaternion.identity(1, device, dtype)
        with pytest.raises(RuntimeError, match=r'Missing key.*"_data"'):
            q.load_state_dict({}, strict=True)
        result = q.load_state_dict({}, strict=False)
        assert result.missing_keys == ["_data"]
        assert result.unexpected_keys == []
        self.assert_close(q.data, torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype))

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_dynamo(self, device, dtype, torch_optimizer):
        def matrix(data):
            return Quaternion(data).matrix()

        data = torch.tensor([[0.5, 0.5, 0.5, 0.5]], device=device, dtype=dtype)
        self.assert_close(torch_optimizer(matrix, fullgraph=True)(data), matrix(data))


class TestQuaternionAverage(BaseTester):
    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    def test_dynamo_fullgraph(self, device, dtype, torch_optimizer):
        def average(data):
            return average_quaternions(Quaternion(data)).data

        data = Quaternion.random(5, device=device, dtype=dtype).data
        actual = torch_optimizer(average, fullgraph=True)(data)
        expected = average(data)
        self.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("M", [1, 2, 5, 10])
    def test_average_identity(self, device, dtype, M):
        """All identity quaternions → should return identity"""
        Q = Quaternion.identity(M, device=device, dtype=dtype)
        out = average_quaternions(Q)
        q = _to_tensor(out)

        expected = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        q = _align_sign(q, expected)

        self.assert_close(q, expected, rtol=1e-6, atol=1e-6)

    def test_output_is_normalized(self, device, dtype):
        """Averaged quaternion should always have unit norm"""
        Q = Quaternion.random(6, device=device, dtype=dtype).normalize()
        out = average_quaternions(Q)
        q = _to_tensor(out)

        self.assert_close(q.norm(), torch.tensor(1.0, device=device, dtype=dtype), rtol=1e-6, atol=1e-6)

    def test_weighted_bias(self, device, dtype):
        """Heavier weights should bias the average toward the corresponding quaternion"""
        q1 = Quaternion(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype))
        q2 = Quaternion(torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device, dtype=dtype))
        Q = Quaternion(torch.cat([q1.data, q2.data], dim=0))

        w = torch.tensor([0.9, 0.1], device=device, dtype=dtype)
        out = average_quaternions(Q, w=w)
        q = _to_tensor(out)

        dot1 = torch.dot(q, q1.data.squeeze())
        dot2 = torch.dot(q, q2.data.squeeze())
        assert dot1 > dot2  # should align closer to q1

    @pytest.mark.parametrize("column_weights", [False, True])
    def test_weighted_average_uses_linear_storage(self, device, dtype, column_weights):
        # Repeating a pose and its negation cannot change their mean rotation. Observe tensor sizes during the
        # public call so a quadratic weight matrix fails at a modest batch size, without an out-of-memory test.
        members = 256
        pose = torch.tensor([0.5, -0.5, 0.5, -0.5], device=device, dtype=dtype)
        data = pose.expand(members, -1).clone()
        data[1::2] = -data[1::2]
        weights = torch.tensor([1.0, 0.0, 2.0, 0.0], device=device, dtype=dtype).repeat(members // 2)[::2]
        if column_weights:
            weights = weights[:, None]

        class LinearStorage(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                output = func(*args, **(kwargs or {}))
                tensors = output if isinstance(output, (tuple, list)) else (output,)
                for tensor in tensors:
                    if isinstance(tensor, torch.Tensor):
                        assert tensor.numel() <= 8 * members
                return output

        with LinearStorage():
            result = average_quaternions(Quaternion(data), weights)

        self.assert_close(_align_sign(result.data[0], pose), pose)
        assert result.data.dtype == dtype
        assert result.data.device == device

    def test_single_quaternion_returns_itself(self, device, dtype):
        """Averaging a single quaternion should return it"""
        q = Quaternion.random(1, device=device, dtype=dtype).normalize()
        out = average_quaternions(q)
        out_t = _to_tensor(out)
        q_t = _to_tensor(q)

        out_t = _align_sign(out_t, q_t)
        if dtype in (torch.float16, torch.bfloat16):
            # the mean is normalised and rounded back to the dtype, up to an ULP of each entry: the defaults
            self.assert_close(out_t, q_t)
        else:
            self.assert_close(out_t, q_t, rtol=1e-6, atol=1e-6)

    def test_opposite_quaternions(self, device, dtype):
        """Opposite quaternions should average to something consistent (sign ambiguity)"""
        q1 = Quaternion.identity(1, device=device, dtype=dtype)
        q2 = Quaternion(-q1.data.clone())
        Q = Quaternion(torch.cat([q1.data, q2.data], dim=0))

        out = average_quaternions(Q)
        q = _to_tensor(out)

        # Should still be a valid unit quaternion
        self.assert_close(q.norm(), torch.tensor(1.0, device=device, dtype=dtype), rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("half_dtype", [torch.float16])
    def test_weight_sum_exceeds_half_range(self, device, half_dtype):
        # 128 pose estimates with 600 inliers each. The counts fit in float16 but their sum does not.
        members = torch.full((128, 4), 0.5, device=device, dtype=half_dtype)
        weights = torch.full((128,), 600.0, device=device, dtype=half_dtype)
        mean = average_quaternions(Quaternion(members), weights).data
        # Identical rotations must average to themselves, up to a global sign.
        self.assert_close(_align_sign(mean[0], members[0]), members[0])

    def test_invalid_weights_raise(self, device, dtype):
        """Mismatched number of weights should raise"""
        Q = Quaternion.random(3, device=device, dtype=dtype)
        w = torch.tensor([0.5, 0.5], device=device, dtype=dtype)  # wrong length
        with pytest.raises(ValueError):
            average_quaternions(Q, w=w)
        # #4974: a negative weight extrapolated past a member, and an all-zero weight divided by zero
        with pytest.raises(ValueError, match="non-negative"):
            average_quaternions(Q, w=torch.tensor([1.0, -0.5, 0.5], device=device, dtype=dtype))
        with pytest.raises(ValueError, match="zero"):
            average_quaternions(Q, w=torch.zeros(3, device=device, dtype=dtype))

    def test_average_quaternions_weight_shapes(self, device: torch.device, dtype: torch.dtype) -> None:
        # Issue 6482 reproduction: Quaternion.random(6) with torch.ones(6, 1)
        q6 = Quaternion.random(6, device=device, dtype=dtype)
        w6_2d = torch.ones(6, 1, device=device, dtype=dtype)
        w6_1d = torch.ones(6, device=device, dtype=dtype)
        out6_2d = average_quaternions(q6, w=w6_2d)
        out6_1d = average_quaternions(q6, w=w6_1d)
        self.assert_close(out6_2d.data, out6_1d.data)

        Q = Quaternion.random(3, device=device, dtype=dtype)
        w_1d = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=dtype)
        w_2d = torch.tensor([[1.0], [2.0], [3.0]], device=device, dtype=dtype)

        # (M, 1) weights must match (M,) weights
        out_1d = average_quaternions(Q, w=w_1d)
        out_2d = average_quaternions(Q, w=w_2d)
        self.assert_close(out_1d.data, out_2d.data)

        # Incompatible shapes must raise ValueError mentioning the expected shape
        with pytest.raises(ValueError, match=r"must be \(3,\) or \(3, 1\)"):
            average_quaternions(Q, w=torch.tensor([[1.0, 2.0, 3.0]], device=device, dtype=dtype))

        with pytest.raises(ValueError, match=r"must be \(3,\) or \(3, 1\)"):
            average_quaternions(Q, w=torch.zeros((3, 2), device=device, dtype=dtype))

        with pytest.raises(ValueError, match=r"must be \(3,\) or \(3, 1\)"):
            average_quaternions(Q, w=torch.zeros((3, 1, 1), device=device, dtype=dtype))

        with pytest.raises(ValueError, match=r"must be \(3,\) or \(3, 1\)"):
            average_quaternions(Q, w=torch.zeros((2, 1), device=device, dtype=dtype))

        with pytest.raises(ValueError, match=r"must be \(3,\) or \(3, 1\)"):
            average_quaternions(Q, w=torch.zeros((2,), device=device, dtype=dtype))

    def test_member_norm_is_not_a_weight_4974(self, device, dtype):
        # #4974: the members were used as stored, so a member stored as 3 q counted 9 times (the result was scipy's
        # Rotation.mean with weights [9, 1]). Reference: scipy 1.18.1 Rotation.from_rotvec(rv).mean().as_rotvec().
        rv = torch.tensor([[0.9, -0.3, 0.2], [-0.2, 1.1, 0.5]], dtype=torch.float64)
        q = Quaternion.from_axis_angle(rv).data
        expected = torch.tensor([0.3823365186803238, 0.41998759136458697, 0.3733961630971692], dtype=torch.float64)
        scaled = torch.stack((3.0 * q[0], q[1])).to(device=device, dtype=dtype)
        for members in (q.to(device=device, dtype=dtype), scaled):
            out = average_quaternions(Quaternion(members))
            self.assert_close(out.to_axis_angle()[0], expected.to(device=device, dtype=dtype))


class TestQuaternionConventions(BaseTester):
    def _unit(self, data, device, dtype):
        # normalised in float64 and rounded once, so the fixture is unit to the working dtype's resolution
        q = torch.tensor(data, dtype=torch.float64)
        return (q / q.norm(dim=-1, keepdim=True)).to(device=device, dtype=dtype)

    def test_convention_quaternion_storage_is_wxyz(self, device, dtype):
        # The data is (w, x, y, z), real part first. Expected matrix from scipy:
        #   Rotation.from_quat([0.8, 0.2, -0.4, 0.4], scalar_first=True).as_matrix()
        data = torch.tensor([[0.8, 0.2, -0.4, 0.4]], device=device, dtype=dtype)
        expected = torch.tensor(
            [[[0.36, -0.8, -0.48], [0.48, 0.6, -0.64], [0.8, 0.0, 0.6]]], device=device, dtype=dtype
        )
        q = Quaternion(data)
        self.assert_close(q.w, data[:, 0])
        self.assert_close(q.vec, data[:, 1:])
        self.assert_close(q.matrix(), expected)
        # the same four numbers read as (x, y, z, w) are another rotation, far from this one
        assert (Quaternion(data[:, [1, 2, 3, 0]]).matrix() - expected).abs().max() > 1.0

    def test_convention_quaternion_mul_is_hamilton_matrix_product(self, device, dtype):
        q1 = Quaternion(self._unit([[0.9, 0.1, -0.3, 0.2]], device, dtype))
        q2 = Quaternion(self._unit([[0.7, -0.4, 0.2, 0.5]], device, dtype))
        # precondition: the pair does not commute (|q1 q2 - q2 q1| = 2 |v1 x v2| = 0.53)
        assert ((q1 * q2).data - (q2 * q1).data).norm() > 0.1
        # q1 * q2 is the Hamilton product, the rotation "q2 first, then q1": its matrix is R1 @ R2
        self.assert_close((q1 * q2).matrix(), q1.matrix() @ q2.matrix())
        # q1 / q2 divides on the right, q1 * q2^-1; the left quotient q2^-1 * q1 differs by 0.40 for this pair
        self.assert_close((q1 / q2).data, (q1 * q2.inv()).data)
        assert ((q1 / q2).data - (q2.inv() * q1).data).abs().max() > 0.1

    def test_convention_quaternion_scalar_operand_is_real_part(self, device, dtype):
        # A Python number or a tensor operand is the real quaternion (s, 0, 0, 0): + and - move only w, and * and /
        # scale all four components.
        data = torch.tensor([[0.75, 0.125, -0.375, 0.25]], device=device, dtype=dtype)
        q = Quaternion(data)
        real = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=dtype)
        self.assert_close((q + 1.0).data, data + real)
        self.assert_close((1.0 + q).data, data + real)
        self.assert_close((q - 0.5).data, data - 0.5 * real)
        self.assert_close((q + torch.tensor([2.0], device=device, dtype=dtype)).data, data + 2.0 * real)
        self.assert_close((q * 2.0).data, 2.0 * data)
        self.assert_close((2.0 * q).data, 2.0 * data)
        self.assert_close((q * torch.tensor([2.0], device=device, dtype=dtype)).data, 2.0 * data)
        self.assert_close((q / 2.0).data, 0.5 * data)
        # a tensor holds one scalar per quaternion of the batch
        batch = torch.cat((data, 2.0 * data))
        per_item = torch.tensor([2.0, 3.0], device=device, dtype=dtype)
        self.assert_close((Quaternion(batch) + per_item).data, batch + per_item[:, None] * real)
        self.assert_close((Quaternion(batch) * per_item).data, batch * per_item[:, None])
        self.assert_close((Quaternion(batch) / per_item).data, batch / per_item[:, None])

    def test_convention_quaternion_matrix_normalises(self, device, dtype):
        data = torch.tensor([[2.0, 0.2, -0.6, 0.4]], device=device, dtype=dtype)
        q = Quaternion(data)
        # precondition: |q| = sqrt(4.56) = 2.14, far from unit
        assert (q.norm() - 1.0).abs().max() > 1.0
        # matrix() is the rotation of q / |q|, a proper rotation, as So3.matrix() is (#4942)
        rotation = q.matrix()
        self.assert_close(rotation, q.normalize().matrix())
        eye = torch.eye(3, device=device, dtype=dtype)[None]
        self.assert_close(rotation @ rotation.transpose(-2, -1), eye)

    def test_convention_quaternion_polar_angle_is_half_rotation_angle(self, device, dtype):
        # polar_angle is the angle a of q = |q| (cos a + n sin a), half the rotation angle, whatever |q|.
        # The rotation is 0.788 rad about an off-axis unit vector, built in float64 and rounded once.
        axis_angle = 0.788 * torch.tensor([[0.48, 0.6, 0.64]], dtype=torch.float64)
        data = Quaternion.from_axis_angle(axis_angle).data.to(device=device, dtype=dtype)
        expected = torch.tensor([0.394], device=device, dtype=dtype)
        angle = Quaternion(data).polar_angle
        assert angle.shape == (1,)
        self.assert_close(angle, expected)
        self.assert_close(Quaternion(3.0 * data).polar_angle, expected)
        # the range is [0, pi]: -q, the same rotation, has the supplementary angle
        self.assert_close(Quaternion(-data).polar_angle, math.pi - expected)

    def test_convention_quaternion_slerp_normalises_inputs(self, device, dtype):
        q1 = self._unit([[0.9, 0.1, -0.3, 0.2]], device, dtype)
        q2 = self._unit([[0.7, -0.4, 0.2, 0.5]], device, dtype)
        # precondition: dot(q1, q2) = 0.67 > 0, so the short arc ends at q2 itself and not at -q2
        assert (q1 * q2).sum() > 0.5
        a, b = Quaternion(2.0 * q1), Quaternion(3.0 * q2)
        # both endpoints are normalised first, and the result is a unit quaternion
        self.assert_close(a.slerp(b, 0.0).data, q1)
        self.assert_close(a.slerp(b, 1.0).data, q2)
        # Expected value from scipy, whose Slerp also normalises:
        #   Slerp([0, 1], Rotation.from_quat([q1, q2], scalar_first=True))([0.3]).as_quat(scalar_first=True)
        expected = torch.tensor(
            [[0.9297807322749576, -0.06174707057580068, -0.1602249202393802, 0.3256118304052157]],
            device=device,
            dtype=dtype,
        )
        self.assert_close(a.slerp(b, 0.3).data, expected)

    def test_convention_quaternion_slerp_extrapolates_outside_unit_interval(self, device, dtype):
        q1 = Quaternion(self._unit([[0.9, 0.1, -0.3, 0.2]], device, dtype))
        q2 = Quaternion(self._unit([[0.7, -0.4, 0.2, 0.5]], device, dtype))
        # t is not validated or clamped: t = 2 continues the arc by one more step, q1 (q1^-1 q2)^2 = q2 q1^-1 q2,
        # and t = -1 steps back from q1, q1 (q1^-1 q2)^-1 = q1 q2^-1 q1
        self.assert_close(q1.slerp(q2, 2.0).data, (q2 * q1.conj() * q2).data)
        self.assert_close(q1.slerp(q2, -1.0).data, (q1 * q2.conj() * q1).data)

    def test_convention_average_quaternions_is_the_chordal_mean(self, device, dtype):
        # The weighted chordal (eigenvector) mean of Markley et al., "Averaging Quaternions" (2007), the same as
        # scipy's Rotation.mean. Expected rotation vectors from scipy:
        #   A, B = Rotation.from_rotvec([0.9, -0.3, 0.2]), Rotation.from_rotvec([-0.2, 1.1, 0.5])
        #   Rotation.concatenate([A, B]).mean(weights=w).as_rotvec()  for w = [1, 1] and w = [1, 3]
        # A normalised linear mean of the quaternions gives [0.084, 0.783, 0.446] for w = [1, 3].
        rotvecs = torch.tensor([[0.9, -0.3, 0.2], [-0.2, 1.1, 0.5]], dtype=torch.float64)
        data = Quaternion.from_axis_angle(rotvecs).data.to(device=device, dtype=dtype)
        uniform = torch.tensor([[0.3823365186803237, 0.41998759136458735, 0.37339616309716916]], dtype=torch.float64)
        weighted = torch.tensor([[0.02860900532725633, 0.8470541010728433, 0.4576793994589019]], dtype=torch.float64)
        # a half-precision fixture is off by one rounding of the quaternions, under 1e-2 rad in bfloat16
        tol = {torch.bfloat16: 2e-2, torch.float16: 3e-3}.get(dtype, 1e-5)
        # the weights are relative ([1, 3] and [2, 6] agree), and the sign of a member does not matter (-A is A)
        cases = [(None, uniform), ([1.0, 3.0], weighted), ([2.0, 6.0], weighted)]
        for members in (data, torch.stack((-data[0], data[1]))):
            for w, expected in cases:
                weights = None if w is None else torch.tensor(w, device=device, dtype=dtype)
                out = average_quaternions(Quaternion(members), w=weights)
                assert out.shape == (1, 4)
                # to_axis_angle is the principal log, so the arbitrary sign of the eigenvector does not matter
                self.assert_close(out.to_axis_angle(), expected.to(device=device, dtype=dtype), rtol=0.0, atol=tol)


def _average_with_fixed_sign_6213(data, reference, weights=None):
    # The mean's sign is arbitrary; fix it against a reference for central differences.
    mean = average_quaternions(Quaternion(data), weights).data
    return mean * torch.where((mean.detach() * reference).sum(-1, keepdim=True) < 0, -1.0, 1.0)


def _yaw_only_6213(device):
    yaw = torch.tensor([0.1, -0.3, 0.5, 0.2], dtype=torch.float64)
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], -1).to(device)


class TestQuaternionAverageGradient(BaseTester):
    """``average_quaternions``' gradient is finite when the three smaller eigenvalues are not distinct (#6213)."""

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_identical_members_6213(self, device):
        # Two identity quaternions: sum q q^T = diag(2, 0, 0, 0), and eigh's backward divided by the zero gaps.
        data = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float64)
        reference = average_quaternions(Quaternion(data)).data.detach()
        self.gradcheck(lambda q: _average_with_fixed_sign_6213(q, reference), (data,), fast_mode=False)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_rotations_about_one_axis_have_first_and_second_derivatives_6213(self, device):
        # Members about a common coordinate axis span a plane, so two of the eigenvalues are zero.
        data = _yaw_only_6213(device)
        reference = average_quaternions(Quaternion(data)).data.detach()
        self.gradcheck(lambda q: _average_with_fixed_sign_6213(q, reference), (data,), fast_mode=False)
        q = data.clone().requires_grad_(True)
        assert torch.autograd.gradgradcheck(lambda q: _average_with_fixed_sign_6213(q, reference), (q,))

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_weighted_rotations_about_one_axis_6213(self, device):
        data = _yaw_only_6213(device)
        weights = torch.tensor([0.5, 1.0, 2.0, 0.25], device=device, dtype=torch.float64)
        reference = average_quaternions(Quaternion(data), weights).data.detach()
        self.gradcheck(lambda q, w: _average_with_fixed_sign_6213(q, reference, w), (data, weights), fast_mode=False)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS has no float64")
    def test_forward_mode_under_no_grad_6213(self, device):
        # torch.func.jvp runs under no_grad too, so a call whose input carries a tangent needs the gradient path even
        # when grad mode is off; skipping it there made the tangent 0.
        g = torch.Generator().manual_seed(0)
        q = torch.randn(6, 4, generator=g, dtype=torch.float64).to(device)
        t = torch.randn(6, 4, generator=g, dtype=torch.float64).to(device)

        def average(x):
            return average_quaternions(Quaternion(x)).data

        _, expected = torch.func.jvp(average, (q,), (t,))
        with torch.no_grad():
            _, actual = torch.func.jvp(average, (q,), (t,))
        assert expected.abs().max() > 1e-3
        self.assert_close(actual, expected)

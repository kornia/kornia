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

import copy
import io
import os
import pickle
import re
import subprocess
import sys
import warnings
from typing import Any, Dict, Optional, Tuple, Type
from unittest.mock import patch

import pytest
import torch

import kornia
from kornia.augmentation import (
    AugmentationSequential,
    CenterCrop,
    ColorJiggle,
    ColorJitter,
    Denormalize,
    LongestMaxSize,
    Normalize,
    PadTo,
    RandomBoxBlur,
    RandomBrightness,
    RandomChannelDropout,
    RandomChannelShuffle,
    RandomClahe,
    RandomContrast,
    RandomCrop,
    RandomDissolving,
    RandomElasticTransform,
    RandomEqualize,
    RandomErasing,
    RandomFisheye,
    RandomGamma,
    RandomGaussianBlur,
    RandomGaussianIllumination,
    RandomGaussianNoise,
    RandomGrayscale,
    RandomHorizontalFlip,
    RandomHue,
    RandomInvert,
    RandomJPEG,
    RandomLinearCornerIllumination,
    RandomLinearIllumination,
    RandomMedianBlur,
    RandomPlanckianJitter,
    RandomPlasmaBrightness,
    RandomPlasmaContrast,
    RandomPlasmaShadow,
    RandomPosterize,
    RandomRain,
    RandomResizedCrop,
    RandomRGBShift,
    RandomRotation,
    RandomRotation90,
    RandomSaltAndPepperNoise,
    RandomSaturation,
    RandomSnow,
    RandomThinPlateSpline,
    RandomVerticalFlip,
    Resize,
    SmallestMaxSize,
)
from kornia.augmentation._2d.base import AugmentationBase2D
from kornia.constants import Resample, pi
from kornia.core.exceptions import BaseError, ShapeError
from kornia.core.utils import _torch_inverse_cast
from kornia.geometry import create_meshgrid, transform_points
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints

from testing.augmentation.datasets import DummyMPDataset
from testing.augmentation.utils import float32_literal_tolerance, oversized_random_crop_params
from testing.base import DYNAMO_UNAVAILABLE_REASON, BaseTester, dynamo_is_available, skip_unsupported_autocast
from testing.overwrite import default_with_one_parameter_changed


def _assert_dynamo_fullgraph(make_op, tester, device, dtype, shape=(2, 3, 8, 8)):
    """Compile an augmentation two ways and assert both are fullgraph and match eager.

    ``make_op`` is a zero-arg factory: compiling the *full* forward needs a fresh module so the
    parameter-generation path is traced rather than replayed. The first check feeds pre-sampled
    ``params`` (exercises ``apply_transform`` under compile, as the per-op ``test_dynamo`` tests
    historically did); the second compiles ``op(input)`` with no ``params`` so that
    ``forward_parameters`` is captured inside the graph too — a path the ``params=`` form skips.
    """
    torch.manual_seed(0)
    input = torch.rand(*shape, device=device, dtype=dtype)
    op = make_op()
    params = op.forward_parameters(input.shape)
    expected = op(input, params=params)
    torch._dynamo.reset()
    tester.assert_close(torch.compile(op, fullgraph=True)(input, params=params), expected)
    torch._dynamo.reset()
    assert torch.compile(make_op(), fullgraph=True)(input).shape == input.shape


@pytest.mark.usefixtures("device", "dtype")
class CommonTests(BaseTester):
    # TODO same_on_batch tests?

    fixture_names = ("device", "dtype")

    ############################################################################################################
    # Attribute variables to set
    ############################################################################################################
    _augmentation_cls: Optional[Type[AugmentationBase2D]] = None
    _default_param_set: Dict["str", Any] = {}
    # input shapes the shared tests use; override for an augmentation that needs square images
    _batch_shape = (4, 3, 5, 6)
    _p0_shape = (2, 3, 4, 5)
    _inverse_shape = (1, 3, 50, 100)

    ############################################################################################################
    # Fixtures
    ############################################################################################################

    @pytest.fixture(autouse=True)
    def auto_injector_fixture(self, request):
        for fixture_name in self.fixture_names:
            setattr(self, fixture_name, request.getfixturevalue(fixture_name))

    @pytest.fixture(scope="class")
    def param_set(self, request):
        raise NotImplementedError("param_set must be overridden in subclasses")

    ############################################################################################################
    # Test cases
    ############################################################################################################
    def test_smoke(self, param_set):
        self._test_smoke_implementation(params=param_set)
        self._test_smoke_call_implementation(params=param_set)

    @pytest.mark.parametrize(
        "input_shape",
        [(4, 5), (3, 4, 5), (2, 3, 4, 5)],
    )
    @pytest.mark.parametrize(
        "keepdim",
        [True, False],
    )
    def test_cardinality(self, input_shape, keepdim):
        self._test_cardinality_implementation(input_shape=input_shape, keepdim=keepdim, params=self._default_param_set)

    def test_random_p_0(self):
        self._test_random_p_0_implementation(params=self._default_param_set)

    def test_inverse_coordinate_check(self):
        self._test_inverse_coordinate_check_implementation(params=self._default_param_set)

    def test_module(self):
        self._test_module_implementation(params=self._default_param_set)

    @pytest.mark.slow
    def test_gradcheck(self):
        self._test_gradcheck_implementation(params=self._default_param_set)

    # TODO Implement
    # test_batch
    # test_batch_return_transform
    # test_coordinate check
    # test_jit
    # test_gradcheck

    def _create_augmentation_from_params(self, **params):
        return self._augmentation_cls(**params)

    ############################################################################################################
    # Test case implementations
    ############################################################################################################

    def _test_smoke_implementation(self, params):
        assert issubclass(self._augmentation_cls, AugmentationBase2D), (
            f"{self._augmentation_cls} is not a subclass of AugmentationBase2D"
        )

        # Can be instantiated
        augmentation = self._create_augmentation_from_params(**params)
        assert issubclass(type(augmentation), AugmentationBase2D), (
            f"{type(augmentation)} is not a subclass of AugmentationBase2D"
        )

        # generate_parameters can be called and returns the correct amount of parameters
        batch_shape = self._batch_shape
        generated_params = augmentation.forward_parameters(batch_shape)
        assert isinstance(generated_params, dict)

        # compute_transformation now operates on the full batch (ONNX-friendly contract)
        # and returns a (B, 3, 3) transform matrix.
        expected_transformation_shape = torch.Size((batch_shape[0], 3, 3))
        test_input = torch.ones(batch_shape, device=self.device, dtype=self.dtype)
        transformation = augmentation.compute_transformation(test_input, generated_params, augmentation.flags)
        assert transformation.shape == expected_transformation_shape

        # apply_transform can be called on the full batch and returns full-batch output
        output = augmentation.apply_transform(
            test_input,
            generated_params,
            augmentation.flags,
            transformation,
        )
        assert output.shape[0] == batch_shape[0]

    def _test_smoke_call_implementation(self, params):
        batch_shape = self._batch_shape
        expected_transformation_shape = torch.Size((batch_shape[0], 3, 3))
        test_input = torch.ones(batch_shape, device=self.device, dtype=self.dtype)
        augmentation = self._create_augmentation_from_params(**params)
        generated_params = augmentation.forward_parameters(batch_shape)

        output = augmentation(test_input, params=generated_params)
        assert output.shape[0] == batch_shape[0]
        assert augmentation.transform_matrix.shape == expected_transformation_shape

    def _test_cardinality_implementation(self, input_shape, params, keepdim=False, expected_output_shape=None):
        # p==0.0
        augmentation = self._create_augmentation_from_params(**params, p=0.0, keepdim=keepdim)
        test_input = torch.rand(input_shape, device=self.device, dtype=self.dtype)
        output = augmentation(test_input)

        if keepdim:
            assert output.shape == input_shape
        else:
            assert len(output.shape) == 4
            assert output.shape == torch.Size((1,) * (4 - len(input_shape)) + tuple(input_shape))

        # p==1.0
        augmentation = self._create_augmentation_from_params(**params, p=1.0, keepdim=keepdim)
        test_input = torch.rand(input_shape, device=self.device, dtype=self.dtype)
        output = augmentation(test_input)

        if expected_output_shape:
            assert len(output.shape) == 4
            assert output.shape == expected_output_shape
        elif keepdim:
            assert output.shape == input_shape
        else:
            assert (*(1,) * (4 - len(input_shape)), *input_shape) == output.shape

    def _test_random_p_0_implementation(self, params):
        augmentation = self._create_augmentation_from_params(**params, p=0.0)
        test_input = torch.rand(self._p0_shape, device=self.device, dtype=self.dtype)
        output = augmentation(test_input)
        self.assert_close(output, test_input)

    def _test_random_p_1_implementation(self, input_tensor, expected_output, params, expected_transformation=None):
        augmentation = self._create_augmentation_from_params(**params, p=1.0)
        output = augmentation(input_tensor.to(self.device).to(self.dtype))

        # Output should match
        assert output.shape == expected_output.shape
        self.assert_close(
            output,
            expected_output.to(device=self.device, dtype=self.dtype),
            low_tolerance=True,
        )
        if expected_transformation is not None:
            transform = augmentation.transform_matrix
            self.assert_close(transform, expected_transformation, low_tolerance=True)

    def _test_module_implementation(self, params):
        # Verifies the composition invariant of AugmentationSequential:
        #   Sequential(aug_a, aug_b)(x) == aug_b(aug_a(x))
        # and the transform matrix is the product of the individual matrices.
        #
        # Two distinct instances are required because `AugmentationSequential(aug, aug)`
        # registers a single child (nn.Module dedupes same-instance children).
        # We force p=1.0 so both augmentations always fire.
        augmentation_a = self._create_augmentation_from_params(**params, p=1.0)
        augmentation_b = self._create_augmentation_from_params(**params, p=1.0)

        augmentation_sequence = AugmentationSequential(augmentation_a, augmentation_b)

        input_tensor = torch.rand(2, 3, 5, 5, device=self.device, dtype=self.dtype)

        torch.manual_seed(42)
        out_manual_a = augmentation_a(input_tensor)
        transform_a = augmentation_a.transform_matrix
        out_manual = augmentation_b(out_manual_a)
        transform_manual = augmentation_b.transform_matrix @ transform_a

        torch.manual_seed(42)
        out_sequence = augmentation_sequence(input_tensor)
        transform_sequence = augmentation_sequence.transform_matrix

        assert out_manual.shape == out_sequence.shape
        assert transform_manual.shape == transform_sequence.shape
        self.assert_close(out_manual, out_sequence, low_tolerance=True)
        self.assert_close(transform_manual, transform_sequence, low_tolerance=True)

    def _test_inverse_coordinate_check_implementation(self, params):
        torch.manual_seed(42)

        input_tensor = torch.zeros(self._inverse_shape, device=self.device, dtype=self.dtype)
        input_tensor[:, :, 20:30, 40:60] = 1.0

        augmentation = self._create_augmentation_from_params(**params, p=1.0)
        output = augmentation(input_tensor)
        transform = augmentation.transform_matrix

        if (transform == kornia.core.ops.eye_like(3, transform)).all():
            pytest.skip("Test not relevant for intensity augmentations.")

        indices = create_meshgrid(
            height=output.shape[-2],
            width=output.shape[-1],
            normalized_coordinates=False,
            device=self.device,
        )
        output_indices = indices.reshape((1, -1, 2)).to(dtype=self.dtype)
        input_indices = transform_points(_torch_inverse_cast(transform.to(self.dtype)), output_indices)

        output_indices = output_indices.round().long().squeeze(0)
        input_indices = input_indices.round().long().squeeze(0)
        output_values = output[0, 0, output_indices[:, 1], output_indices[:, 0]]
        value_mask = output_values > 0.9999

        output_values = output[0, :, output_indices[:, 1][value_mask], output_indices[:, 0][value_mask]]
        input_values = input_tensor[0, :, input_indices[:, 1][value_mask], input_indices[:, 0][value_mask]]

        self.assert_close(output_values, input_values, low_tolerance=True)

    @pytest.mark.slow
    def _test_gradcheck_implementation(self, params):
        input_tensor = torch.rand((3, 5, 5), device=self.device, dtype=self.dtype)  # 3 x 3
        self.gradcheck(self._create_augmentation_from_params(**params, p=1.0), (input_tensor,))


class TestRandomEqualizeAlternative(CommonTests):
    possible_params: Dict["str", Tuple] = {}

    _augmentation_cls = RandomEqualize
    _default_param_set: Dict["str", Any] = {}

    @pytest.fixture(params=[_default_param_set], scope="class")
    def param_set(self, request):
        return request.param

    def test_dynamo(self, device, dtype, torch_optimizer):
        # Guards the batched-histogram fullgraph path (#3841): the full forward, including
        # parameter generation, must compile without a graph break — not just apply_transform.
        _assert_dynamo_fullgraph(lambda: RandomEqualize(p=1.0), self, device, dtype)

    def test_exception(self):
        with pytest.raises(ValueError, match=r"Input size must have a shape"):
            self._create_augmentation_from_params(p=1.0)(
                torch.ones((1, 3, 4, 5) * 3, device=self.device, dtype=self.dtype)
            )


class TestCenterCropAlternative(CommonTests):
    possible_params: Dict["str", Tuple] = {
        "size": (2, (2, 2)),
        "resample": (0, Resample.BILINEAR.name, Resample.BILINEAR),
        "align_corners": (False, True),
    }
    _augmentation_cls = CenterCrop
    _default_param_set: Dict["str", Any] = {"size": (2, 2), "align_corners": True}

    @pytest.fixture(
        params=default_with_one_parameter_changed(default=_default_param_set, **possible_params),
        scope="class",
    )
    def param_set(self, request):
        return request.param

    @pytest.mark.parametrize(
        "input_shape,expected_output_shape",
        [
            ((4, 5), (1, 1, 2, 3)),
            ((3, 4, 5), (1, 3, 2, 3)),
            ((2, 3, 4, 5), (2, 3, 2, 3)),
        ],
    )
    def test_cardinality(self, input_shape, expected_output_shape):
        self._test_cardinality_implementation(
            input_shape=input_shape,
            expected_output_shape=expected_output_shape,
            params={"size": (2, 3), "align_corners": True},
        )

    def test_random_p_1(self):
        torch.manual_seed(42)

        input_tensor = torch.tensor(
            [[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 0.0, 0.1, 0.2]]],
            device=self.device,
            dtype=self.dtype,
        )
        expected_output = torch.tensor([[[[0.6, 0.7]]]], device=self.device, dtype=self.dtype)

        parameters = {"size": (1, 2), "align_corners": True, "resample": 0}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            params=parameters,
        )

    def test_batch(self):
        torch.manual_seed(42)

        input_tensor = torch.rand((2, 3, 4, 4), device=self.device, dtype=self.dtype)
        expected_output = input_tensor[:, :, 1:3, 1:3]
        expected_transformation = torch.tensor(
            [[[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat(2, 1, 1)
        parameters = {
            "size": (2, 2),
            "align_corners": True,
            "resample": 0,
            "cropping_mode": "resample",
        }
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            expected_transformation=expected_transformation,
            params=parameters,
        )

    @pytest.mark.xfail(reason="No input validation is implemented yet.")
    def test_exception(self):
        # Wrong type
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(size=0.0)
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(size=2, align_corners=0)
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(size=2, resample=True)

        # Bound check
        with pytest.raises(ValueError, match=r"size"):
            self._create_augmentation_from_params(size=-1)
        with pytest.raises(ValueError, match=r"size"):
            self._create_augmentation_from_params(size=(-1, 2))
        with pytest.raises(ValueError, match=r"size"):
            self._create_augmentation_from_params(size=(2, -1))


class TestRandomHorizontalFlipAlternative(CommonTests):
    possible_params: Dict["str", Tuple] = {}
    _augmentation_cls = RandomHorizontalFlip
    _default_param_set: Dict["str", Any] = {}

    @pytest.fixture(params=[_default_param_set], scope="class")
    def param_set(self, request):
        return request.param

    def test_batch(self):
        torch.manual_seed(12)

        input_tensor = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1, 1))
        expected_output = torch.tensor(
            [[[[0.3, 0.2, 0.1], [0.6, 0.5, 0.4], [0.9, 0.8, 0.7]]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1, 1))
        expected_transformation = torch.tensor(
            [[[-1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1))
        parameters = {}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            expected_transformation=expected_transformation,
            params=parameters,
        )


class TestRandomVerticalFlipAlternative(CommonTests):
    possible_params: Dict["str", Tuple] = {}
    _augmentation_cls = RandomVerticalFlip
    _default_param_set: Dict["str", Any] = {}

    @pytest.fixture(params=[_default_param_set], scope="class")
    def param_set(self, request):
        return request.param

    def test_batch(self):
        torch.manual_seed(12)

        input_tensor = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1, 1))
        expected_output = torch.tensor(
            [[[[0.7, 0.8, 0.9], [0.4, 0.5, 0.6], [0.1, 0.2, 0.3]]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1, 1))
        expected_transformation = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, -1.0, 2.0], [0.0, 0.0, 1.0]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1))
        parameters = {}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            expected_transformation=expected_transformation,
            params=parameters,
        )


class TestRandomRotationAlternative(CommonTests):
    possible_params: Dict["str", Tuple] = {
        "degrees": (0.0, (-360.0, 360.0), [0.0, 0.0], torch.tensor((-180.0, 180))),
        "resample": (0, Resample.BILINEAR.name, Resample.BILINEAR),
        "align_corners": (False, True),
    }
    _augmentation_cls = RandomRotation
    _default_param_set: Dict["str", Any] = {
        "degrees": (30.0, 30.0),
        "align_corners": True,
    }

    @pytest.fixture(
        params=default_with_one_parameter_changed(default=_default_param_set, **possible_params),
        scope="class",
    )
    def param_set(self, request):
        return request.param

    def test_random_p_1(self):
        torch.manual_seed(42)

        input_tensor = torch.tensor(
            [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]],
            device=self.device,
            dtype=self.dtype,
        )
        expected_output = torch.tensor(
            [[[[0.3, 0.6, 0.9], [0.2, 0.5, 0.8], [0.1, 0.4, 0.7]]]],
            device=self.device,
            dtype=self.dtype,
        )

        parameters = {"degrees": (90.0, 90.0), "align_corners": True}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            params=parameters,
        )

    def test_batch(self):

        torch.manual_seed(12)

        input_tensor = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1, 1))
        expected_output = input_tensor
        expected_transformation = kornia.core.ops.eye_like(3, input_tensor)
        parameters = {"degrees": (-360.0, -360.0), "align_corners": True}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            expected_transformation=expected_transformation,
            params=parameters,
        )

    @pytest.mark.xfail(reason="No input validation is implemented yet.")
    def test_exception(self):
        # Wrong type
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(degrees="")
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(degrees=(3, 3), align_corners=0)
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(degrees=(3, 3), resample=True)

        # Bound check
        with pytest.raises(ValueError, match=r"degrees"):
            self._create_augmentation_from_params(degrees=-361.0)
        with pytest.raises(ValueError, match=r"degrees"):
            self._create_augmentation_from_params(degrees=(-361.0, 360.0))
        with pytest.raises(ValueError, match=r"degrees"):
            self._create_augmentation_from_params(degrees=(-360.0, 361.0))
        with pytest.raises(ValueError, match=r"degrees"):
            self._create_augmentation_from_params(degrees=(360.0, -360.0))


class TestRandomRotation90(CommonTests):
    possible_params: dict["str", tuple] = {
        "times": ((-3, 3), (1, 1)),
        "resample": (0, Resample.BILINEAR.name, Resample.BILINEAR),
        "align_corners": (False, True),
    }
    _augmentation_cls = RandomRotation90
    # an odd number of quarter turns of a non-square image raises (#4409), so use square images
    _batch_shape = (4, 3, 5, 5)
    _p0_shape = (2, 3, 5, 5)
    _inverse_shape = (1, 3, 50, 50)
    _default_param_set: dict["str", Any] = {
        "times": (-3, 3),
        "align_corners": True,
    }

    def test_gradcheck(self):
        # One draw of quarter turns for every evaluation, as in TestRandomFisheye.test_gradcheck.
        aug = RandomRotation90(**self._default_param_set, p=1.0)
        input_tensor = torch.rand((1, 3, 5, 5), device=self.device, dtype=torch.float64)
        params = aug.forward_parameters(input_tensor.shape)
        self.gradcheck(lambda x: aug(x, params=params), (input_tensor,))

    @pytest.fixture(params=[_default_param_set], scope="class")
    def param_set(self, request):
        return request.param

    @pytest.mark.parametrize(
        "input_shape,expected_output_shape",
        [((3, 5, 5), (1, 3, 5, 5)), ((2, 3, 5, 5), (2, 3, 5, 5))],
    )
    def test_cardinality(self, input_shape, expected_output_shape):
        self._test_cardinality_implementation(
            input_shape=input_shape,
            expected_output_shape=expected_output_shape,
            params=self._default_param_set,
        )

    def test_random_p_1(self):
        torch.manual_seed(42)

        input_tensor = torch.tensor(
            [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]],
            device=self.device,
            dtype=self.dtype,
        )
        expected_output = torch.tensor(
            [[[[0.3, 0.6, 0.9], [0.2, 0.5, 0.8], [0.1, 0.4, 0.7]]]],
            device=self.device,
            dtype=self.dtype,
        )

        parameters = {"times": (1, 1), "align_corners": True}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            params=parameters,
        )

    def test_batch(self):

        torch.manual_seed(12)

        input_tensor = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]]],
            device=self.device,
            dtype=self.dtype,
        ).repeat((2, 1, 1, 1))
        expected_output = input_tensor
        expected_transformation = kornia.core.ops.eye_like(3, input_tensor)
        parameters = {"times": (0, 0), "align_corners": True}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            expected_transformation=expected_transformation,
            params=parameters,
        )

    def test_exception(self):
        # Wrong type
        with pytest.raises(TypeError):
            self._create_augmentation_from_params(times="")
        with pytest.raises(ValueError, match=r"times out of bounds"):
            self._create_augmentation_from_params(times=(30, 60), align_corners=0)


class TestRandomGrayscaleAlternative(CommonTests):
    possible_params: Dict["str", Tuple] = {}

    _augmentation_cls = RandomGrayscale
    _default_param_set: Dict["str", Any] = {}

    @pytest.fixture(params=[_default_param_set], scope="class")
    def param_set(self, request):
        return request.param

    @pytest.mark.parametrize(
        "input_shape,expected_output_shape",
        [((3, 4, 5), (1, 3, 4, 5)), ((2, 3, 4, 5), (2, 3, 4, 5))],
    )
    def test_cardinality(self, input_shape, expected_output_shape):
        self._test_cardinality_implementation(
            input_shape=input_shape,
            expected_output_shape=expected_output_shape,
            params=self._default_param_set,
        )

    def test_batch(self):
        # Distinct channels: a grayscale of three equal channels is the input itself, whatever the weights.
        input_tensor = torch.tensor(
            [
                [[[1.0, 0.0], [0.0, 0.5]], [[0.0, 1.0], [0.0, 0.5]], [[0.0, 0.0], [1.0, 0.5]]],
                [[[0.2, 0.4], [0.6, 0.8]], [[0.8, 0.6], [0.4, 0.2]], [[0.0, 0.5], [1.0, 0.25]]],
            ],
            device=self.device,
            dtype=self.dtype,
        )
        # 0.299 R + 0.587 G + 0.114 B per pixel, worked by hand: the pure-channel pixels give the weights.
        expected_output = torch.tensor(
            [[[0.299, 0.587], [0.114, 0.5]], [[0.5294, 0.5288], [0.5282, 0.3851]]],
            device=self.device,
            dtype=self.dtype,
        )[:, None].repeat(1, 3, 1, 1)

        expected_transformation = kornia.core.ops.eye_like(3, input_tensor)
        parameters = {}
        self._test_random_p_1_implementation(
            input_tensor=input_tensor,
            expected_output=expected_output,
            expected_transformation=expected_transformation,
            params=parameters,
        )

    @pytest.mark.xfail(reason="No input validation is implemented yet when p=0.")
    def test_exception(self):
        torch.manual_seed(42)

        with pytest.raises(ValueError, match=r"channel"):
            self._create_augmentation_from_params(p=0.0)(torch.rand((1, 1, 4, 5), device=self.device, dtype=self.dtype))
        with pytest.raises(ValueError, match=r"channel"):
            self._create_augmentation_from_params(p=1.0)(torch.rand((1, 4, 4, 5), device=self.device, dtype=self.dtype))


class TestRandomHorizontalFlip(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomHorizontalFlip(p=0.5)
        repr = "RandomHorizontalFlip(p=0.5, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_dynamo(self, device, dtype, torch_optimizer):
        torch.manual_seed(0)
        input = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        op = RandomHorizontalFlip(p=1.0)
        params = op.forward_parameters(input.shape)
        expected = op(input, params=params)
        compiled = torch.compile(op, fullgraph=True)
        self.assert_close(compiled(input, params=params), expected)
        # Also compile the full forward (parameters generated internally) so the
        # parameter-generation path is fullgraph too, not just apply_transform.
        torch._dynamo.reset()
        assert torch.compile(RandomHorizontalFlip(p=1.0), fullgraph=True)(input).shape == input.shape

    def test_random_hflip(self, device, dtype):
        f = RandomHorizontalFlip(p=1.0, keepdim=True)
        f1 = RandomHorizontalFlip(p=0.0, keepdim=True)

        input = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 4

        expected = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 4

        expected = expected.to(device)

        expected_transform = torch.tensor(
            [[[-1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        identity = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        self.assert_close(f(input), expected)
        self.assert_close(f.transform_matrix, expected_transform)
        self.assert_close(f1(input), input)
        self.assert_close(f1.transform_matrix, identity)
        self.assert_close(f.inverse(expected), input)
        self.assert_close(f1.inverse(expected), expected)

    def test_batch_random_hflip(self, device, dtype):
        f = RandomHorizontalFlip(p=1.0)
        f1 = RandomHorizontalFlip(p=0.0)

        input = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected_transform = torch.tensor(
            [[[-1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        identity = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        input = input.repeat(5, 3, 1, 1)  # 5 x 3 x 3 x 3
        expected = expected.repeat(5, 3, 1, 1)  # 5 x 3 x 3 x 3
        expected_transform = expected_transform.repeat(5, 1, 1)  # 5 x 3 x 3
        identity = identity.repeat(5, 1, 1)  # 5 x 3 x 3

        self.assert_close(f(input), expected)
        self.assert_close(f.transform_matrix, expected_transform)
        self.assert_close(f1(input), input)
        self.assert_close(f1.transform_matrix, identity)
        self.assert_close(f.inverse(expected), input)
        self.assert_close(f1.inverse(expected), expected)

    def test_same_on_batch(self, device, dtype):
        f = RandomHorizontalFlip(p=0.5, same_on_batch=True)
        input = torch.eye(3, device=device, dtype=dtype).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 1, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])
        self.assert_close(f.inverse(res), input)

    def test_sequential(self, device, dtype):
        f = AugmentationSequential(RandomHorizontalFlip(p=1.0), RandomHorizontalFlip(p=1.0))

        input = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected_transform = torch.tensor(
            [[[-1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        expected_transform_1 = expected_transform @ expected_transform

        out = f(input)
        self.assert_close(out, input)
        self.assert_close(f.transform_matrix, expected_transform_1)
        self.assert_close(f.inverse(out), input)

    def test_random_hflip_coord_check(self, device, dtype):
        f = RandomHorizontalFlip(p=1.0)

        input = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 4

        input_coordinates = torch.tensor(
            [
                [
                    [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],  # x coord
                    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],  # y coord
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        expected_output = torch.tensor(
            [[[[4.0, 3.0, 2.0, 1.0], [8.0, 7.0, 6.0, 5.0], [12.0, 11.0, 10.0, 9.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 4

        output = f(input)
        transform = f.transform_matrix
        result_coordinates = transform @ input_coordinates
        # NOTE: without rounding it might produce unexpected results
        input_coordinates = input_coordinates.round().long()
        result_coordinates = result_coordinates.round().long()

        # Tensors must have the same shapes and values
        assert output.shape == expected_output.shape
        self.assert_close(output, expected_output)
        # Transformed indices must not be out of bound
        assert (
            torch.torch.logical_and(
                result_coordinates[0, 0, :] >= 0,
                result_coordinates[0, 0, :] < input.shape[-1],
            )
        ).all()
        assert (
            torch.torch.logical_and(
                result_coordinates[0, 1, :] >= 0,
                result_coordinates[0, 1, :] < input.shape[-2],
            )
        ).all()
        # Values in the output tensor at the places of transformed indices must
        # have the same value as the input tensor has at the corresponding
        # positions
        self.assert_close(
            output[..., result_coordinates[0, 1, :], result_coordinates[0, 0, :]],
            input[..., input_coordinates[0, 1, :], input_coordinates[0, 0, :]],
        )

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 3), device=device, dtype=torch.float64)  # 3 x 3
        self.gradcheck(RandomHorizontalFlip(p=1.0), (input,))


class TestRandomVerticalFlip(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomVerticalFlip(p=0.5)
        repr = "RandomVerticalFlip(p=0.5, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_dynamo(self, device, dtype, torch_optimizer):
        torch.manual_seed(0)
        input = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        op = RandomVerticalFlip(p=1.0)
        params = op.forward_parameters(input.shape)
        expected = op(input, params=params)
        compiled = torch.compile(op, fullgraph=True)
        self.assert_close(compiled(input, params=params), expected)
        # Also compile the full forward (parameters generated internally) so the
        # parameter-generation path is fullgraph too, not just apply_transform.
        torch._dynamo.reset()
        assert torch.compile(RandomVerticalFlip(p=1.0), fullgraph=True)(input).shape == input.shape

    def test_random_vflip(self, device, dtype):
        f = RandomVerticalFlip(p=1.0)
        f1 = RandomVerticalFlip(p=0.0)

        input = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected = torch.tensor(
            [[[[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected_transform = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, -1.0, 2.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 3 x 3

        identity = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)
        self.assert_close(f1(input), input, low_tolerance=True)
        self.assert_close(f1.transform_matrix, identity, low_tolerance=True)

        self.assert_close(f.inverse(expected), input, low_tolerance=True)
        self.assert_close(f1.inverse(input), input, low_tolerance=True)

    def test_batch_random_vflip(self, device, dtype):
        f = RandomVerticalFlip(p=1.0)

        input = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected = torch.tensor(
            [[[[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected_transform = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, -1.0, 2.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        identity = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        input = input.repeat(5, 3, 1, 1)  # 5 x 3 x 3 x 3
        expected = expected.repeat(5, 3, 1, 1)  # 5 x 3 x 3 x 3
        expected_transform = expected_transform.repeat(5, 1, 1)  # 5 x 3 x 3
        identity = identity.repeat(5, 1, 1)  # 5 x 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)
        self.assert_close(f.inverse(expected), input, low_tolerance=True)

    def test_same_on_batch(self, device, dtype):
        f = RandomVerticalFlip(p=0.5, same_on_batch=True)
        input = torch.eye(3, device=device, dtype=dtype).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 1, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])
        self.assert_close(f.inverse(res), input)

    def test_sequential(self, device, dtype):
        f = AugmentationSequential(RandomVerticalFlip(p=1.0), RandomVerticalFlip(p=1.0))

        input = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3

        expected_transform = torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, -1.0, 2.0], [0.0, 0.0, 1.0]]],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        expected_transform_1 = expected_transform @ expected_transform

        self.assert_close(f(input), input, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform_1, low_tolerance=True)

    def test_random_vflip_coord_check(self, device, dtype):
        f = RandomVerticalFlip(p=1.0)

        input = torch.tensor(
            [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 4

        input_coordinates = torch.tensor(
            [
                [
                    [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],  # x coord
                    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],  # y coord
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        expected_output = torch.tensor(
            [[[[9.0, 10.0, 11.0, 12.0], [5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 4

        output = f(input)
        transform = f.transform_matrix
        result_coordinates = transform @ input_coordinates
        # NOTE: without rounding it might produce unexpected results
        input_coordinates = input_coordinates.round().long()
        result_coordinates = result_coordinates.round().long()

        # Tensors must have the same shapes and values
        assert output.shape == expected_output.shape
        self.assert_close(output, expected_output)
        # Transformed indices must not be out of bound
        assert (
            torch.torch.logical_and(
                result_coordinates[0, 0, :] >= 0,
                result_coordinates[0, 0, :] < input.shape[-1],
            )
        ).all()
        assert (
            torch.torch.logical_and(
                result_coordinates[0, 1, :] >= 0,
                result_coordinates[0, 1, :] < input.shape[-2],
            )
        ).all()
        # Values in the output tensor at the places of transformed indices must
        # have the same value as the input tensor has at the corresponding
        # positions
        self.assert_close(
            output[..., result_coordinates[0, 1, :], result_coordinates[0, 0, :]],
            input[..., input_coordinates[0, 1, :], input_coordinates[0, 0, :]],
        )

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 3), device=device, dtype=torch.float64)
        self.gradcheck(RandomVerticalFlip(p=1.0), (input,))


class TestHueAugmentationBlackPixels(BaseTester):
    @pytest.mark.parametrize("augmentation", [ColorJiggle, ColorJitter])
    def test_black_pixels(self, device, dtype, augmentation):
        data = torch.tensor([0.75, 0.5, 0.25], device=device, dtype=dtype).view(1, 3, 1, 1).repeat(1, 1, 6, 8)
        data[..., :2, :3] = 0.0
        data.requires_grad_()

        result = augmentation(hue=(0.1, 0.1), p=1.0)(data)
        assert torch.isfinite(result).all()
        self.assert_close(result[..., :2, :3], torch.zeros_like(result[..., :2, :3]))
        (gradient,) = torch.autograd.grad(result.sum(), data)
        assert torch.isfinite(gradient).all()


class TestColorJiggle(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = ColorJiggle(brightness=0.5, contrast=0.3, saturation=[0.2, 1.2], hue=0.1)
        repr = (
            "ColorJiggle(brightness=tensor([0.5000, 1.5000]), contrast=tensor([0.7000, 1.3000]), "
            "saturation=tensor([0.2000, 1.2000]), hue=tensor([-0.1000,  0.1000]), "
            "p=1.0, p_batch=1.0, same_on_batch=False)"
        )
        assert str(f) == repr

    @pytest.mark.parametrize("C", [1, 3])
    def test_color_jiggle(self, device, dtype, C):
        f = ColorJiggle()

        input = torch.rand(C, 5, 5, device=device, dtype=dtype).unsqueeze(0)  # 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)  # 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_color_jiggle_batch(self, device, dtype):
        f = ColorJiggle()

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand((2, 3, 3))  # 2 x 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_same_on_batch(self):
        f = ColorJiggle(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1, same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def test_fixed_order(self, device, dtype):
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        op = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))
        params = op.forward_parameters(image.shape)
        expected = op(image, params=params)
        params["order"] = torch.tensor([3, 2, 1, 0], device=device, dtype=torch.long)
        self.assert_close(op(image, params=params), expected)
        # Both fixed and sampled orders apply the same per-step transforms.
        params["order"] = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.long)
        sampled = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0)
        assert torch.equal(sampled(image, params=params), expected)
        with pytest.raises(ValueError, match=r"entries must be in 0\.\.3"):
            ColorJiggle(order=(0, 1, 9))
        with pytest.raises(ValueError, match="must not repeat an index"):
            ColorJiggle(order=(0, 0, 1))

    @pytest.mark.device_agnostic
    def test_fixed_order_keeps_distribution_validation(self):
        # A fresh interpreter makes this guard independent of any earlier Dynamo entry in the test process.
        script = (
            "import torch\n"
            "from torch.distributions import Distribution\n"
            "from kornia.augmentation import ColorJiggle\n"
            "Distribution.set_default_validate_args(True)\n"
            "ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))(torch.rand(2, 3, 8, 8))\n"
            "assert Distribution._validate_args, 'ColorJiggle disabled Distribution validation'\n"
        )
        # Trusted, fixed command (the current interpreter running a literal script); no external input.
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr

    def test_fixed_order_dispatch_on_every_platform(self, device, dtype, monkeypatch):
        # The torch.where dispatcher needs no Dynamo, so a fixed order runs it where Dynamo is unavailable
        # (torch 2.5.1 on Python 3.13) too: one code path on every platform.
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        op = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        params = op.forward_parameters(image.shape)
        expected = op(image, params=params)
        monkeypatch.setattr(torch._dynamo, "is_dynamo_supported", lambda: False)
        without_dynamo = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        assert without_dynamo._cond_fn is not None
        assert torch.equal(without_dynamo(image, params=params), expected)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("augmentation", [ColorJiggle, ColorJitter])
    def test_fixed_order_eager_does_not_call_cond(self, augmentation, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("eager fixed-order dispatch must not call torch.cond")

        monkeypatch.setattr(torch, "cond", fail)
        image = torch.rand(2, 3, 8, 8, requires_grad=True)
        output = augmentation(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))(image)
        output.sum().backward()
        assert image.grad is not None

    def test_dynamo_fixed_order(self, device, dtype):
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype, requires_grad=True)
        op = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        params = op.forward_parameters(image.shape)
        compiled = torch.compile(op, fullgraph=True)
        expected = op(image, params=params)
        actual = compiled(image, params=params)
        self.assert_close(actual, expected)
        expected_grad = torch.autograd.grad(expected.sum(), image, retain_graph=True)[0]
        actual_grad = torch.autograd.grad(actual.sum(), image, retain_graph=True)[0]
        self.assert_close(actual_grad, expected_grad)

        # The full forward samples factors in graph while using the fixed application order.
        fresh = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        assert torch.compile(fresh, fullgraph=True)(image).shape == image.shape

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("layout", ["channels_last", "transposed"])
    def test_dynamo_fixed_order_noncontiguous(self, layout):
        image = torch.rand(2, 3, 8, 10)
        image = image.to(memory_format=torch.channels_last) if layout == "channels_last" else image.transpose(-1, -2)
        image.requires_grad_()

        op = ColorJiggle(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        params = op.forward_parameters(image.shape)
        expected = op(image, params=params)
        actual = torch.compile(op, fullgraph=True)(image, params=params)
        self.assert_close(actual, expected)
        expected_grad = torch.autograd.grad(expected.sum(), image, retain_graph=True)[0]
        actual_grad = torch.autograd.grad(actual.sum(), image)[0]
        self.assert_close(actual_grad, expected_grad)

    def _get_expected_brightness(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.2529, 0.3529, 0.4529],
                        [0.7529, 0.6529, 0.5529],
                        [0.8529, 0.9529, 1.0000],
                    ],
                    [
                        [0.2529, 0.3529, 0.4529],
                        [0.7529, 0.6529, 0.5529],
                        [0.8529, 0.9529, 1.0000],
                    ],
                    [
                        [0.2529, 0.3529, 0.4529],
                        [0.7529, 0.6529, 0.5529],
                        [0.8529, 0.9529, 1.0000],
                    ],
                ],
                [
                    [
                        [0.2660, 0.3660, 0.4660],
                        [0.7660, 0.6660, 0.5660],
                        [0.8660, 0.9660, 1.0000],
                    ],
                    [
                        [0.2660, 0.3660, 0.4660],
                        [0.7660, 0.6660, 0.5660],
                        [0.8660, 0.9660, 1.0000],
                    ],
                    [
                        [0.2660, 0.3660, 0.4660],
                        [0.7660, 0.6660, 0.5660],
                        [0.8660, 0.9660, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_brightness(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(brightness=0.2)

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_brightness(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_brightness_tuple(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(brightness=(0.8, 1.2))

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_brightness(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def _get_expected_contrast(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.0953, 0.1906, 0.2859],
                        [0.5719, 0.4766, 0.3813],
                        [0.6672, 0.7625, 0.9531],
                    ],
                    [
                        [0.0953, 0.1906, 0.2859],
                        [0.5719, 0.4766, 0.3813],
                        [0.6672, 0.7625, 0.9531],
                    ],
                    [
                        [0.0953, 0.1906, 0.2859],
                        [0.5719, 0.4766, 0.3813],
                        [0.6672, 0.7625, 0.9531],
                    ],
                ],
                [
                    [
                        [0.1184, 0.2367, 0.3551],
                        [0.7102, 0.5919, 0.4735],
                        [0.8286, 0.9470, 1.0000],
                    ],
                    [
                        [0.1184, 0.2367, 0.3551],
                        [0.7102, 0.5919, 0.4735],
                        [0.8286, 0.9470, 1.0000],
                    ],
                    [
                        [0.1184, 0.2367, 0.3551],
                        [0.7102, 0.5919, 0.4735],
                        [0.8286, 0.9470, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_contrast(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(contrast=0.2)

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_contrast(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_contrast_list(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(contrast=[0.8, 1.2])

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_contrast(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def _get_expected_saturation(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1876, 0.2584, 0.3389],
                        [0.6292, 0.5000, 0.4000],
                        [0.7097, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.5292, 0.6097],
                        [0.6292, 0.3195, 0.2195],
                        [0.8000, 0.1682, 0.2779],
                    ],
                    [
                        [0.6389, 0.8000, 0.7000],
                        [0.9000, 0.3195, 0.2195],
                        [0.8000, 0.4389, 0.5487],
                    ],
                ],
                [
                    [
                        [0.0000, 0.1295, 0.2530],
                        [0.5648, 0.5000, 0.4000],
                        [0.6883, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4648, 0.5883],
                        [0.5648, 0.2765, 0.1765],
                        [0.8000, 0.0178, 0.1060],
                    ],
                    [
                        [0.5556, 0.8000, 0.7000],
                        [0.9000, 0.2765, 0.1765],
                        [0.8000, 0.3530, 0.4413],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_saturation(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(saturation=0.2)

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)
        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_saturation_tensor(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(saturation=torch.tensor(0.2))

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_saturation_tuple(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(saturation=(0.8, 1.2))

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def _get_expected_hue(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1000, 0.2000, 0.3000],
                        [0.6000, 0.5000, 0.4000],
                        [0.7000, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.5251, 0.6167],
                        [0.6126, 0.3000, 0.2000],
                        [0.8000, 0.1000, 0.2000],
                    ],
                    [
                        [0.5623, 0.8000, 0.7000],
                        [0.9000, 0.3084, 0.2084],
                        [0.7958, 0.4293, 0.5335],
                    ],
                ],
                [
                    [
                        [0.1000, 0.2000, 0.3000],
                        [0.6116, 0.5000, 0.4000],
                        [0.7000, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4769, 0.5846],
                        [0.6000, 0.3077, 0.2077],
                        [0.7961, 0.1000, 0.2000],
                    ],
                    [
                        [0.6347, 0.8000, 0.7000],
                        [0.9000, 0.3000, 0.2000],
                        [0.8000, 0.3730, 0.4692],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_hue(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(hue=0.1 / pi.item())

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_hue(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_hue_list(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(hue=[-0.1 / pi, 0.1 / pi])

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_hue(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="float64 is unavailable on MPS")
    @pytest.mark.parametrize("order", [None, (3,)])
    def test_float64_half_turn_uses_full_precision_pi_5127(self, device, order):
        torch.manual_seed(0)
        image = torch.rand(2, 3, 5, 5, device=device, dtype=torch.float64)
        hue = kornia.color.rgb_to_hsv(image)[:, 0]
        # A float64 range gives float64 factors. The random order and a fixed `order` apply the hue step
        # through separate functions (the per-step loop and the fixed-order branch table).
        aug = ColorJiggle(hue=torch.tensor((0.5, 0.5), dtype=torch.float64), p=1.0, order=order)
        shifted = kornia.color.rgb_to_hsv(aug(image))[:, 0]
        error = torch.remainder(shifted - hue, 2 * torch.pi) - torch.pi
        self.assert_close(error, torch.zeros_like(error), rtol=0.0, atol=1e-12)

    def test_color_jitter_batch_sequential(self, device, dtype):

        f = AugmentationSequential(ColorJiggle(), ColorJiggle())

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand((2, 3, 3))  # 2 x 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64).unsqueeze(0)  # 3 x 3
        self.gradcheck(ColorJiggle(p=1.0), (input,))


class TestColorJitter(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = ColorJitter(brightness=0.5, contrast=0.3, saturation=[0.2, 1.2], hue=0.1)
        repr = (
            "ColorJitter(brightness=tensor([0.5000, 1.5000]), contrast=tensor([0.7000, 1.3000]), "
            "saturation=tensor([0.2000, 1.2000]), hue=tensor([-0.1000,  0.1000]), "
            "p=1.0, p_batch=1.0, same_on_batch=False)"
        )
        assert str(f) == repr

    def test_fixed_order(self, device, dtype):
        # A fixed `order` applies the same adjustments deterministically; invalid entries raise.
        img = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        out = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))(img)
        assert out.shape == img.shape
        with pytest.raises(ValueError, match=r"entries must be in 0\.\.3"):
            ColorJitter(0.2, 0.2, 0.2, 0.1, order=(0, 1, 9))
        with pytest.raises(ValueError, match="must not repeat an index"):
            ColorJitter(0.2, 0.2, 0.2, 0.1, order=(0, 0, 1))

    def test_dynamo_fixed_order(self, device, dtype, torch_optimizer):
        # A fixed `order` avoids iterating the random order tensor, so it is fullgraph-safe.
        # Replay the sampled params so the (random) eager and compiled runs are comparable.
        img = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        op = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))
        eager = op(img)
        op_optimized = torch_optimizer(op)
        self.assert_close(eager, op_optimized(img, params=op._params))
        # Full forward (no params): the parameter-generation path must be fullgraph too.
        torch._dynamo.reset()
        fresh = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))
        assert torch.compile(fresh, fullgraph=True)(img).shape == img.shape

    @pytest.mark.device_agnostic
    def test_fixed_order_keeps_distribution_validation(self):
        # A fresh interpreter makes this guard independent of any earlier Dynamo entry in the test process.
        script = (
            "import torch\n"
            "from torch.distributions import Distribution\n"
            "from kornia.augmentation import ColorJitter\n"
            "Distribution.set_default_validate_args(True)\n"
            "ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(0, 1, 2, 3))(torch.rand(2, 3, 8, 8))\n"
            "assert Distribution._validate_args, 'ColorJitter disabled Distribution validation'\n"
        )
        # Trusted, fixed command (the current interpreter running a literal script); no external input.
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr

    def test_fixed_order_dispatch_on_every_platform(self, device, dtype, monkeypatch):
        # The torch.where dispatcher needs no Dynamo, so a fixed order runs it where Dynamo is unavailable
        # (torch 2.5.1 on Python 3.13) too: one code path on every platform.
        image = torch.rand(2, 3, 8, 8, device=device, dtype=dtype)
        op = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        params = op.forward_parameters(image.shape)
        expected = op(image, params=params)
        monkeypatch.setattr(torch._dynamo, "is_dynamo_supported", lambda: False)
        without_dynamo = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(2, 3, 1, 0))
        assert without_dynamo._cond_fn is not None
        assert torch.equal(without_dynamo(image, params=params), expected)

    @pytest.mark.parametrize(
        ("step", "factors"),
        [
            (0, [0.0, 0.0]),
            (0, [1.0, 1.0]),
            (0, [0.0, 1.2]),
            (1, [1.0, 1.0]),
            (1, [1.0, 1.2]),
            (2, [1.0, 1.0]),
            (2, [1.0, 0.8]),
            (3, [0.0, 0.0]),
            (3, [0.0, 0.05]),
        ],
        ids=[
            "brightness-0",
            "brightness-1",
            "brightness-mixed",
            "contrast-1",
            "contrast-mixed",
            "saturation-1",
            "saturation-mixed",
            "hue-0",
            "hue-mixed",
        ],
    )
    def test_fixed_order_guards_match_sampled_order(self, device, dtype, step, factors):
        # A fixed order on an RGB input uses tensor selection, a sampled order uses Python guards. Both must skip
        # the same factors, and run a step on the whole batch when any factor in it is
        # not neutral: a skipped step returns the out-of-range pixels as they are, a step that runs clamps them,
        # and a hue step that runs zeroes the pixel whose largest channel is 0.
        pixels = torch.tensor([[-0.5, -0.5], [0.25, -0.2], [1.75, 0.0]], device=device, dtype=dtype)
        image = pixels.reshape(1, 3, 1, 2).repeat(2, 1, 1, 1)
        op = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0, order=(step,))
        params = op.forward_parameters(image.shape)
        key = ("brightness_factor", "contrast_factor", "saturation_factor", "hue_factor")[step]
        params[key] = torch.tensor(factors, device=params[key].device, dtype=params[key].dtype)
        params["order"] = torch.tensor([step], device=params["order"].device, dtype=params["order"].dtype)
        sampled = ColorJitter(0.2, 0.2, 0.2, 0.1, p=1.0)
        assert torch.equal(op(image, params=params), sampled(image, params=params))

    def test_color_jitter(self, device, dtype):

        f = ColorJitter()

        input = torch.rand(3, 5, 5, device=device, dtype=dtype).unsqueeze(0)  # 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)  # 3 x 3

        self.assert_close(f(input), expected)
        self.assert_close(f.transform_matrix, expected_transform)

    def test_color_jitter_batch(self, device, dtype):

        f = ColorJitter()

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand((2, 3, 3))  # 2 x 3 x 3

        self.assert_close(f(input), expected)
        self.assert_close(f.transform_matrix, expected_transform)

    def test_same_on_batch(self):
        f = ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1, same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def _get_expected_brightness(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1153, 0.2306, 0.3459],
                        [0.6917, 0.5764, 0.4612],
                        [0.8070, 0.9223, 1.0000],
                    ],
                    [
                        [0.1153, 0.2306, 0.3459],
                        [0.6917, 0.5764, 0.4612],
                        [0.8070, 0.9223, 1.0000],
                    ],
                    [
                        [0.1153, 0.2306, 0.3459],
                        [0.6917, 0.5764, 0.4612],
                        [0.8070, 0.9223, 1.0000],
                    ],
                ],
                [
                    [
                        [0.1166, 0.2332, 0.3498],
                        [0.6996, 0.5830, 0.4664],
                        [0.8162, 0.9328, 1.0000],
                    ],
                    [
                        [0.1166, 0.2332, 0.3498],
                        [0.6996, 0.5830, 0.4664],
                        [0.8162, 0.9328, 1.0000],
                    ],
                    [
                        [0.1166, 0.2332, 0.3498],
                        [0.6996, 0.5830, 0.4664],
                        [0.8162, 0.9328, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_brightness(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(brightness=0.2)

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_brightness(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_brightness_tuple(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(brightness=(0.8, 1.2))

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_brightness(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def _get_expected_contrast(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1193, 0.2146, 0.3099],
                        [0.5958, 0.5005, 0.4052],
                        [0.6911, 0.7865, 0.9771],
                    ],
                    [
                        [0.1193, 0.2146, 0.3099],
                        [0.5958, 0.5005, 0.4052],
                        [0.6911, 0.7865, 0.9771],
                    ],
                    [
                        [0.1193, 0.2146, 0.3099],
                        [0.5958, 0.5005, 0.4052],
                        [0.6911, 0.7865, 0.9771],
                    ],
                ],
                [
                    [
                        [0.0245, 0.1428, 0.2612],
                        [0.6163, 0.4980, 0.3796],
                        [0.7347, 0.8531, 1.0000],
                    ],
                    [
                        [0.0245, 0.1428, 0.2612],
                        [0.6163, 0.4980, 0.3796],
                        [0.7347, 0.8531, 1.0000],
                    ],
                    [
                        [0.0245, 0.1428, 0.2612],
                        [0.6163, 0.4980, 0.3796],
                        [0.7347, 0.8531, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_contrast(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(contrast=0.2)

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_contrast(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_contrast_list(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(contrast=[0.8, 1.2])

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_contrast(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_non_rgb_contrast_is_batch_independent(self, device, dtype):
        image = torch.tensor([[[[0.8, 0.9], [0.7, 0.6]]], [[[0.0, 0.1], [0.2, 0.1]]]], device=device, dtype=dtype)
        jitter = ColorJitter(contrast=(0.5, 0.5), p=1.0, order=(1,))

        batched = jitter(image)
        separate = torch.cat([jitter(sample.unsqueeze(0)) for sample in image])

        self.assert_close(batched, separate)

    def _get_expected_saturation(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1570, 0.2238, 0.3216],
                        [0.6033, 0.4863, 0.3863],
                        [0.7068, 0.7555, 0.9487],
                    ],
                    [
                        [0.9693, 0.4946, 0.5924],
                        [0.6033, 0.3058, 0.2058],
                        [0.7971, 0.1237, 0.2266],
                    ],
                    [
                        [0.6083, 0.7654, 0.6826],
                        [0.8741, 0.3058, 0.2058],
                        [0.7971, 0.3945, 0.4974],
                    ],
                ],
                [
                    [
                        [0.0312, 0.1713, 0.2740],
                        [0.5960, 0.5165, 0.4165],
                        [0.6918, 0.8536, 1.0000],
                    ],
                    [
                        [1.0000, 0.5065, 0.6092],
                        [0.5960, 0.2930, 0.1930],
                        [0.8035, 0.0714, 0.1679],
                    ],
                    [
                        [0.5900, 0.8418, 0.7210],
                        [0.9312, 0.2930, 0.1930],
                        [0.8035, 0.4066, 0.5031],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_saturation(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(saturation=0.2)

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)
        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_saturation_tensor(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(saturation=torch.tensor(0.2))

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_saturation_tuple(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJitter(saturation=(0.8, 1.2))

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def _get_expected_hue(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1000, 0.2000, 0.3000],
                        [0.6000, 0.5000, 0.4000],
                        [0.7000, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.5251, 0.6167],
                        [0.6126, 0.3000, 0.2000],
                        [0.8000, 0.1000, 0.2000],
                    ],
                    [
                        [0.5623, 0.8000, 0.7000],
                        [0.9000, 0.3084, 0.2084],
                        [0.7958, 0.4293, 0.5335],
                    ],
                ],
                [
                    [
                        [0.1000, 0.2000, 0.3000],
                        [0.6116, 0.5000, 0.4000],
                        [0.7000, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4769, 0.5846],
                        [0.6000, 0.3077, 0.2077],
                        [0.7961, 0.1000, 0.2000],
                    ],
                    [
                        [0.6347, 0.8000, 0.7000],
                        [0.9000, 0.3000, 0.2000],
                        [0.8000, 0.3730, 0.4692],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_hue(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(hue=0.1 / pi.item())

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_hue(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_hue_list(self, device, dtype):
        torch.manual_seed(42)
        f = ColorJiggle(hue=[-0.1 / pi, 0.1 / pi])

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_hue(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="float64 is unavailable on MPS")
    def test_float64_half_turn_uses_full_precision_pi_5127(self, device):
        torch.manual_seed(0)
        image = torch.rand(2, 3, 5, 5, device=device, dtype=torch.float64)
        hue = kornia.color.rgb_to_hsv(image)[:, 0]
        aug = ColorJitter(hue=(0.5, 0.5), p=1.0)
        # ColorJitter draws its factors in the generator dtype, float32 unless set otherwise.
        aug.set_rng_device_and_dtype(device, torch.float64)
        shifted = kornia.color.rgb_to_hsv(aug(image))[:, 0]
        error = torch.remainder(shifted - hue, 2 * torch.pi) - torch.pi
        self.assert_close(error, torch.zeros_like(error), rtol=0.0, atol=1e-12)

    def test_color_jitter_batch_sequential(self, device, dtype):

        f = AugmentationSequential(ColorJitter(), ColorJitter())

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand((2, 3, 3))  # 2 x 3 x 3

        self.assert_close(f(input), expected)
        self.assert_close(f(input), expected)
        self.assert_close(f.transform_matrix, expected_transform)

    @pytest.mark.parametrize("fixed", [True, False], ids=["fixed-order", "sampled-order"])
    @pytest.mark.parametrize(
        "jitter_kwargs,order",
        [
            ({"brightness": (1.2, 1.2)}, (0,)),
            ({"contrast": (1.2, 1.2)}, (1,)),
            ({"saturation": (1.2, 1.2)}, (2,)),
            ({"hue": (0.1, 0.1)}, (3,)),
        ],
        ids=["brightness", "contrast", "saturation", "hue"],
    )
    def test_compile_uses_helpers(self, device, dtype, jitter_kwargs, order, fixed):
        # .compile() must replace what apply_transform executes (#4038): the fixed-order dispatcher for RGB,
        # or the four step helpers for a sampled order.
        compiled_graphs = []

        def backend(graph_module, _example_inputs):
            compiled_graphs.append(graph_module)
            return graph_module.forward

        input = torch.tensor(
            [[[[0.1, 0.2], [0.3, 0.4]], [[0.2, 0.4], [0.6, 0.8]], [[0.9, 0.7], [0.5, 0.3]]]],
            device=device,
            dtype=dtype,
        )
        f = ColorJitter(**jitter_kwargs, p=1.0, order=order if fixed else None)
        params = f.forward_parameters(input.shape)
        params["order"] = torch.tensor(order, device=params["order"].device, dtype=params["order"].dtype)
        expected = f(input, params=params)
        assert not torch.equal(expected, input)

        torch._dynamo.reset()
        f.compile(fullgraph=True, backend=backend)
        self.assert_close(f(input, params=params), expected)
        assert len(compiled_graphs) == 1

    @pytest.mark.slow
    def test_dynamo(self, device, dtype, torch_optimizer):
        input = torch.rand((1, 3, 5, 5), device=device, dtype=dtype)
        f = ColorJitter(p=1.0).compile(fullgraph=True)
        out = f(input)
        assert out.shape == input.shape


class TestRandomBrightness(BaseTester):
    def test_dynamo(self, device, dtype, torch_optimizer):
        _assert_dynamo_fullgraph(lambda: RandomBrightness((0.8, 1.2), p=1.0), self, device, dtype)

    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomBrightness(brightness=(0.5, 1.5))
        repr = "RandomBrightness(brightness_factor=tensor([0.5000, 1.5000]), p=1.0, p_batch=1.0, same_on_batch=False))"
        assert str(f.__repr__) == repr

    def test_random_brighness_identity(self, device, dtype):
        f = RandomBrightness()

        input = torch.rand(3, 5, 5, device=device, dtype=dtype).unsqueeze(0)  # 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)  # 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_same_on_batch(self):
        f = RandomBrightness(brightness=(0.5, 1.5), same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def _get_expected_brightness(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.2529, 0.3529, 0.4529],
                        [0.7529, 0.6529, 0.5529],
                        [0.8529, 0.9529, 1.0000],
                    ],
                    [
                        [0.2529, 0.3529, 0.4529],
                        [0.7529, 0.6529, 0.5529],
                        [0.8529, 0.9529, 1.0000],
                    ],
                    [
                        [0.2529, 0.3529, 0.4529],
                        [0.7529, 0.6529, 0.5529],
                        [0.8529, 0.9529, 1.0000],
                    ],
                ],
                [
                    [
                        [0.2660, 0.3660, 0.4660],
                        [0.7660, 0.6660, 0.5660],
                        [0.8660, 0.9660, 1.0000],
                    ],
                    [
                        [0.2660, 0.3660, 0.4660],
                        [0.7660, 0.6660, 0.5660],
                        [0.8660, 0.9660, 1.0000],
                    ],
                    [
                        [0.2660, 0.3660, 0.4660],
                        [0.7660, 0.6660, 0.5660],
                        [0.8660, 0.9660, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_brightness(self, device, dtype):
        torch.manual_seed(42)
        f = RandomBrightness(brightness=(0.8, 1.2))

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_brightness(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_brightness_batch_sequential(self, device, dtype):

        f = AugmentationSequential(RandomBrightness(), RandomBrightness())

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        self.assert_close(f(input), expected, low_tolerance=True)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64).unsqueeze(0)  # 3 x 3
        self.gradcheck(RandomBrightness(p=1.0), (input,))


class TestRandomContrast(BaseTester):
    def test_dynamo(self, device, dtype, torch_optimizer):
        _assert_dynamo_fullgraph(lambda: RandomContrast((0.8, 1.2), p=1.0), self, device, dtype)

    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomContrast(contrast=(0.7, 1.3))
        repr = "RandomContrast(contrast=tensor([0.7000, 1.3000]), p=1.0, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_random_contrast_identity(self, device, dtype):
        f = RandomContrast()

        input = torch.rand(3, 5, 5, device=device, dtype=dtype).unsqueeze(0)  # 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)  # 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_same_on_batch(self):
        f = RandomContrast(contrast=(0.5, 1.5), same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def _get_expected_contrast(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1153, 0.2306, 0.3459],
                        [0.6917, 0.5765, 0.4612],
                        [0.8070, 0.9225, 1.0000],
                    ],
                    [
                        [0.1153, 0.2306, 0.3459],
                        [0.6917, 0.5765, 0.4612],
                        [0.8070, 0.9225, 1.0000],
                    ],
                    [
                        [0.1153, 0.2306, 0.3459],
                        [0.6917, 0.5765, 0.4612],
                        [0.8070, 0.9225, 1.0000],
                    ],
                ],
                [
                    [
                        [0.1166, 0.2332, 0.3498],
                        [0.6996, 0.5830, 0.4664],
                        [0.8162, 0.9328, 1.0000],
                    ],
                    [
                        [0.1166, 0.2332, 0.3498],
                        [0.6996, 0.5830, 0.4664],
                        [0.8162, 0.9328, 1.0000],
                    ],
                    [
                        [0.1166, 0.2332, 0.3498],
                        [0.6996, 0.5830, 0.4664],
                        [0.8162, 0.9328, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_contrast(self, device, dtype):
        torch.manual_seed(42)
        f = RandomContrast(contrast=(0.8, 1.2))

        input = torch.tensor(
            [[[[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]]]],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 3, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_contrast(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_contrast_batch_sequential(self, device, dtype):

        f = AugmentationSequential(RandomContrast(), RandomContrast())

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        self.assert_close(f(input), expected, low_tolerance=True)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64).unsqueeze(0)  # 3 x 3
        self.gradcheck(RandomContrast(p=1.0), (input,))


class TestRandomHue(BaseTester):
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomHue(hue=(-0.2, 0.3))
        repr = "RandomHue(hue=tensor([-0.2000, 0.3000]), p=1.0, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_random_hue_identity(self, device, dtype):
        f = RandomHue(hue=(0.0, 0.0))

        input = torch.rand(3, 5, 5, device=device, dtype=dtype).unsqueeze(0)  # 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)  # 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="float64 is unavailable on MPS")
    def test_float64_half_turn_uses_full_precision_pi_5127(self, device):
        torch.manual_seed(0)
        image = torch.rand(2, 3, 5, 5, device=device, dtype=torch.float64)
        hue = kornia.color.rgb_to_hsv(image)[:, 0]
        shifted = kornia.color.rgb_to_hsv(RandomHue(hue=(0.5, 0.5), p=1.0)(image))[:, 0]
        # Circular distance of the shift from pi; the float32 pi overshot it by 8.7e-8.
        error = torch.remainder(shifted - hue, 2 * torch.pi) - torch.pi
        self.assert_close(error, torch.zeros_like(error), rtol=0.0, atol=1e-12)

    def test_same_on_batch(self):
        f = RandomHue(hue=(-0.5, 0.5), same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def _get_expected_hue(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.1000, 0.2000, 0.3000],
                        [0.6438, 0.5000, 0.4000],
                        [0.7000, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4124, 0.5416],
                        [0.6000, 0.3292, 0.2292],
                        [0.7854, 0.1000, 0.2000],
                    ],
                    [
                        [0.7314, 0.8000, 0.7000],
                        [0.9000, 0.3000, 0.2000],
                        [0.8000, 0.2978, 0.3832],
                    ],
                ],
                [
                    [
                        [0.1000, 0.2000, 0.3000],
                        [0.6476, 0.5000, 0.4000],
                        [0.7000, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4049, 0.5366],
                        [0.6000, 0.3317, 0.2317],
                        [0.7841, 0.1000, 0.2000],
                    ],
                    [
                        [0.7427, 0.8000, 0.7000],
                        [0.9000, 0.3000, 0.2000],
                        [0.8000, 0.2890, 0.3732],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_hue(self, device, dtype):
        torch.manual_seed(42)
        f = RandomHue(hue=(-0.1 / pi, 0.1 / pi))

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_hue(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_hue_batch_sequential(self, device, dtype):

        f = AugmentationSequential(RandomHue(), RandomHue())

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        self.assert_close(f(input), expected, low_tolerance=True)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64).unsqueeze(0)  # 3 x 3
        self.gradcheck(RandomHue(p=1.0), (input,))


class TestRandomSaturation(BaseTester):
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomSaturation(saturation=(0.5, 1.5))
        repr = "RandomSaturation(hue=tensor([0.5000, 1.5000]), p=1.0, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_random_saturation_identity(self, device, dtype):
        f = RandomSaturation(saturation=(1.0, 1.0))

        input = torch.rand(3, 5, 5, device=device, dtype=dtype).unsqueeze(0)  # 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)  # 3 x 3

        self.assert_close(f(input), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_same_on_batch(self):
        f = RandomSaturation(saturation=(0.5, 1.5), same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def _get_expected_saturation(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.0000, 0.0000, 0.1471],
                        [0.4853, 0.5000, 0.4000],
                        [0.6618, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4000, 0.5618],
                        [0.4853, 0.2235, 0.1235],
                        [0.8000, 0.0000, 0.0000],
                    ],
                    [
                        [0.5556, 0.8000, 0.7000],
                        [0.9000, 0.2235, 0.1235],
                        [0.8000, 0.3429, 0.3750],
                    ],
                ],
                [
                    [
                        [0.0000, 0.0000, 0.1340],
                        [0.4755, 0.5000, 0.4000],
                        [0.6585, 0.8000, 1.0000],
                    ],
                    [
                        [1.0000, 0.4000, 0.5585],
                        [0.4755, 0.2170, 0.1170],
                        [0.8000, 0.0000, 0.0000],
                    ],
                    [
                        [0.5556, 0.8000, 0.7000],
                        [0.9000, 0.2170, 0.1170],
                        [0.8000, 0.3429, 0.3750],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_saturation(self, device, dtype):
        torch.manual_seed(42)
        f = RandomSaturation(saturation=(0.5, 1.5))

        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 3 x 3
        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3

        expected = self._get_expected_saturation(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_saturation_batch_sequential(self, device, dtype):

        f = AugmentationSequential(RandomSaturation(), RandomSaturation())

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        self.assert_close(f(input), expected, low_tolerance=True)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64).unsqueeze(0)  # 3 x 3
        self.gradcheck(RandomSaturation(p=1.0), (input,))


class TestRectangleRandomErasing(BaseTester):
    @pytest.mark.parametrize("erase_scale_range", [(0.001, 0.001), (1.0, 1.0)])
    @pytest.mark.parametrize("aspect_ratio_range", [(0.1, 0.1), (10.0, 10.0)])
    @pytest.mark.parametrize("batch_shape", [(1, 4, 8, 15), (2, 3, 11, 7)])
    def test_random_rectangle_erasing_shape(self, batch_shape, erase_scale_range, aspect_ratio_range):
        input = torch.rand(batch_shape)
        rand_rec = RandomErasing(erase_scale_range, aspect_ratio_range, p=1.0)
        assert rand_rec(input).shape == batch_shape

    @pytest.mark.parametrize("erase_scale_range", [(0.001, 0.001), (1.0, 1.0)])
    @pytest.mark.parametrize("aspect_ratio_range", [(0.1, 0.1), (10.0, 10.0)])
    @pytest.mark.parametrize("batch_shape", [(1, 4, 8, 15), (2, 3, 11, 7)])
    def test_no_rectangle_erasing_shape(self, batch_shape, erase_scale_range, aspect_ratio_range):
        input = torch.rand(batch_shape)
        rand_rec = RandomErasing(erase_scale_range, aspect_ratio_range, p=0.0)
        assert rand_rec(input).equal(input)

    @pytest.mark.parametrize("erase_scale_range", [(0.001, 0.001), (1.0, 1.0)])
    @pytest.mark.parametrize("aspect_ratio_range", [(0.1, 0.1), (10.0, 10.0)])
    @pytest.mark.parametrize("shape", [(3, 11, 7)])
    def test_same_on_batch(self, shape, erase_scale_range, aspect_ratio_range):
        f = RandomErasing(erase_scale_range, aspect_ratio_range, same_on_batch=True, p=0.5)
        input = torch.rand(shape).unsqueeze(dim=0).repeat(2, 1, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_empty_shared_batch_4429(self, p, device, dtype):
        image = torch.empty(0, 3, 16, 24, device=device, dtype=dtype, requires_grad=True)
        mask = torch.empty(0, 1, 16, 24, device=device, dtype=torch.long)
        erase = RandomErasing(same_on_batch=True, p=p)

        erased = erase(image)
        replayed = erase(image, params=erase._params)
        sequence = kornia.augmentation.AugmentationSequential(erase, data_keys=["input", "mask"])
        erased_image, erased_mask = sequence(image, mask)
        replayed_image, replayed_mask = sequence(image, mask, params=sequence._params)

        for result in (erased, replayed, erased_image, replayed_image):
            self.assert_close(result, image)
            (gradient,) = torch.autograd.grad(result.sum(), image)
            self.assert_close(gradient, torch.zeros_like(image))
        self.assert_close(erased_mask, mask)
        self.assert_close(replayed_mask, mask)

    @pytest.mark.applies_to(
        devices=("cpu",), reason="This regression exercises the CPU sampler with half tensor parameters."
    )
    @pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_half_precision_random_erasing_replays_native_params(self, device, parameter_dtype, same_on_batch):
        batch_size, height, width = 65536, 16, 16
        scale = torch.tensor((0.25, 0.25), device=device, dtype=parameter_dtype)
        ratio = torch.tensor((1.0, 1.0), device=device, dtype=parameter_dtype)
        input = torch.ones((batch_size, 1, height, width), device=device, dtype=parameter_dtype)
        augmentation = RandomErasing(
            scale=scale,
            ratio=ratio,
            value=0.25,
            same_on_batch=same_on_batch,
            p=1.0,
        )
        torch.manual_seed(0)
        params = augmentation.forward_parameters(input.shape)
        output = augmentation(input, params=params)
        replay = augmentation(input, params=params)
        assert output.shape == input.shape
        assert output.device == input.device
        assert output.dtype == input.dtype
        assert torch.equal(output, replay)
        if same_on_batch:
            assert torch.equal(output[0], output[1])
        assert bool((output != input).any())
        for name in ("xs", "ys", "widths", "heights"):
            assert params[name].dtype == parameter_dtype, name
            assert params[name].device == device, name
        xs = params["xs"].to(torch.float64)
        ys = params["ys"].to(torch.float64)
        widths = params["widths"].to(torch.float64)
        heights = params["heights"].to(torch.float64)
        assert bool((xs + widths <= width).all())
        assert bool((ys + heights <= height).all())
        observed_area = (output != input).flatten(1).sum(dim=1).to(torch.float64)
        expected_area = widths * heights
        assert torch.equal(observed_area, expected_area)
        for index in (0, batch_size // 2, batch_size - 1):
            x, y, box_width, box_height = (
                params[name][index].long().item() for name in ("xs", "ys", "widths", "heights")
            )
            expected = input[index].clone()
            expected[:, y : y + box_height, x : x + box_width] = params["values"][index].to(input)
            assert torch.equal(output[index], expected)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("parameter_dtype,image_size", [(torch.bfloat16, 299), (torch.float16, 2051)])
    def test_half_precision_erasing_positions_are_nonnegative_for_rounded_extents(self, parameter_dtype, image_size):
        scale = torch.tensor([1.0, 1.0], dtype=parameter_dtype)
        ratio = torch.tensor([1.0, 1.0], dtype=parameter_dtype)
        augmentation = RandomErasing(scale=scale, ratio=ratio, same_on_batch=True, p=1.0)
        input = torch.ones((4, 1, image_size, image_size), dtype=parameter_dtype)

        torch.manual_seed(0)
        params = augmentation.forward_parameters(input.shape)
        assert bool((params["xs"] >= 0).all())
        assert bool((params["ys"] >= 0).all())
        assert torch.equal(params["xs"], params["xs"][0].expand_as(params["xs"]))
        assert torch.equal(params["ys"], params["ys"][0].expand_as(params["ys"]))

        output = augmentation(input, params=params)
        assert torch.equal(output[0], output[1])
        assert torch.equal(output, torch.zeros_like(output))

    def test_dynamo(self, device, dtype, torch_optimizer):
        torch.manual_seed(0)
        input = torch.rand(2, 3, 11, 7, device=device, dtype=dtype)
        op = RandomErasing(p=1.0)
        params = op.forward_parameters(input.shape)
        expected = op(input, params=params)
        compiled = torch.compile(op, fullgraph=True)
        self.assert_close(compiled(input, params=params), expected)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        # test parameters
        batch_shape = (2, 3, 11, 7)
        erase_scale_range = (0.2, 0.4)
        aspect_ratio_range = (0.3, 0.5)

        rand_rec = RandomErasing(erase_scale_range, aspect_ratio_range, p=1.0)
        rect_params = rand_rec.forward_parameters(batch_shape)

        # evaluate function gradient
        input = torch.rand(batch_shape, device=device, dtype=torch.float64)
        self.gradcheck(rand_rec, (input, rect_params))

    def test_float64_default_with_input_on_device(self, device):
        # The augmentation is not moved, so its parameters stay on the CPU in the default dtype and the boxes cross to
        # the input's device. With a float64 default they crossed as float64, which MPS does not have.
        image = torch.rand(2, 3, 11, 7, device=device)
        mask = torch.ones(2, 1, 11, 7, device=device)
        seq = kornia.augmentation.AugmentationSequential(
            RandomErasing(scale=(0.1, 0.3), p=1.0), data_keys=["input", "mask"]
        )
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            out_image, out_mask = seq(image, mask)
            expected_image, expected_mask = seq(image.cpu(), mask.cpu(), params=seq._params)
        finally:
            torch.set_default_dtype(original_dtype)
        assert out_image.device == device
        assert (out_mask == 0).any()
        self.assert_close(out_image.cpu(), expected_image, rtol=0, atol=0)
        self.assert_close(out_mask.cpu(), expected_mask, rtol=0, atol=0)


class TestRandomGamma(BaseTester):
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomGamma(gamma=(0.5, 2.0), gain=(0.5, 0.5))
        repr = (
            "RandomGamma(gamma=tensor([0.5000, 2.5000]), gain=tensor([0.5000, 1.5000]), "
            "p=1.0, p_batch=1.0, same_on_batch=False)"
        )
        assert str(f) == repr

    def test_same_on_batch(self):
        f = RandomGamma(gamma=(0.5, 2.0), gain=(0.5, 0.5), same_on_batch=True)
        input = torch.eye(3).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def _get_expected_gamma(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.0703, 0.1564, 0.2496],
                        [0.5549, 0.4497, 0.3477],
                        [0.6628, 0.7732, 1.0000],
                    ],
                    [
                        [1.0000, 0.4497, 0.5549],
                        [0.5549, 0.2496, 0.1564],
                        [0.7732, 0.0703, 0.1564],
                    ],
                    [
                        [0.5549, 0.7732, 0.6628],
                        [0.8856, 0.2496, 0.1564],
                        [0.7732, 0.3477, 0.4497],
                    ],
                ],
                [
                    [
                        [0.0682, 0.1531, 0.2457],
                        [0.5512, 0.4457, 0.3436],
                        [0.6598, 0.7709, 1.0000],
                    ],
                    [
                        [1.0000, 0.4457, 0.5512],
                        [0.5512, 0.2457, 0.1531],
                        [0.7709, 0.0682, 0.1531],
                    ],
                    [
                        [0.5512, 0.7709, 0.6598],
                        [0.8844, 0.2457, 0.1531],
                        [0.7709, 0.3436, 0.4457],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def test_random_gamma(self, device, dtype):
        torch.manual_seed(42)
        f = RandomGamma(gamma=(0.8, 1.2))
        input = torch.tensor(
            [
                [
                    [[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.7, 0.8, 1.0]],
                    [[1.0, 0.5, 0.6], [0.6, 0.3, 0.2], [0.8, 0.1, 0.2]],
                    [[0.6, 0.8, 0.7], [0.9, 0.3, 0.2], [0.8, 0.4, 0.5]],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3 x 3

        input = input.repeat(2, 1, 1, 1)  # 2 x 3 x 3 x 3

        expected = self._get_expected_gamma(device, dtype)

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_random_gamma_batch_sequential(self, device, dtype):

        f = AugmentationSequential(RandomGamma(gamma=(0.5, 0.5)), RandomGamma(gamma=(2.0, 2.0)))

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        self.assert_close(f(input), expected, low_tolerance=True)

    def test_black_pixel_gradient_is_finite(self, device, dtype):
        # gamma < 1 has an infinite derivative at black pixels; they get a zero gradient instead of NaN.
        image = torch.tensor([[[[0.0, 0.25, 0.5]]]], device=device, dtype=dtype).repeat(2, 3, 1, 1).requires_grad_()
        out = RandomGamma(gamma=(0.5, 0.5), p=1.0)(image)
        out.sum().backward()
        expected_grad = torch.tensor([0.0, 1.0, 0.5**0.5], device=device, dtype=dtype).expand_as(image)
        self.assert_close(out, image.detach().sqrt())
        self.assert_close(image.grad, expected_grad)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64).unsqueeze(0)  # 3 x 3
        self.gradcheck(RandomGamma(p=1.0), (input,))


class TestRandomGrayscale(BaseTester):
    def test_multispectral(self, device, dtype):
        # Non-RGB channel counts (e.g. satellite imagery) grayscale to the weighted average
        # across all bands, broadcast back to the input channel count.
        x = torch.rand(2, 7, 8, 8, device=device, dtype=dtype)
        out = RandomGrayscale(p=1.0)(x)
        assert out.shape == x.shape
        expected = x.mean(dim=1, keepdim=True).expand(-1, 7, -1, -1)  # equal weights by default
        self.assert_close(out, expected)
        # every output band is identical (a true grayscale)
        self.assert_close(out[:, 0], out[:, 3])
        # custom per-band weights are honoured; a wrong length is rejected
        weights = torch.full((7,), 1.0 / 7, device=device, dtype=dtype)
        self.assert_close(RandomGrayscale(rgb_weights=weights, p=1.0)(x), expected)
        with pytest.raises(BaseError, match=r"rgb_weights needs one weight per channel"):
            RandomGrayscale(rgb_weights=torch.ones(4, device=device, dtype=dtype), p=1.0)(x)

    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomGrayscale()
        repr = "RandomGrayscale(p=0.1, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_same_on_batch(self, device, dtype):
        f = RandomGrayscale(p=0.5, same_on_batch=True)
        input = torch.eye(3, device=device, dtype=dtype).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def test_opencv_true(self, device, dtype):
        data = torch.tensor(
            [
                [
                    [
                        [0.3944633, 0.8597369, 0.1670904, 0.2825457, 0.0953912],
                        [0.1251704, 0.8020709, 0.8933256, 0.9170977, 0.1497008],
                        [0.2711633, 0.1111478, 0.0783281, 0.2771807, 0.5487481],
                        [0.0086008, 0.8288748, 0.9647092, 0.8922020, 0.7614344],
                        [0.2898048, 0.1282895, 0.7621747, 0.5657831, 0.9918593],
                    ],
                    [
                        [0.5414237, 0.9962701, 0.8947155, 0.5900949, 0.9483274],
                        [0.0468036, 0.3933847, 0.8046577, 0.3640994, 0.0632100],
                        [0.6171775, 0.8624780, 0.4126036, 0.7600935, 0.7279997],
                        [0.4237089, 0.5365476, 0.5591233, 0.1523191, 0.1382165],
                        [0.8932794, 0.8517839, 0.7152701, 0.8983801, 0.5905426],
                    ],
                    [
                        [0.2869580, 0.4700376, 0.2743714, 0.8135023, 0.2229074],
                        [0.9306560, 0.3734594, 0.4566821, 0.7599275, 0.7557513],
                        [0.7415742, 0.6115875, 0.3317572, 0.0379378, 0.1315770],
                        [0.8692724, 0.0809556, 0.7767404, 0.8742208, 0.1522012],
                        [0.7708948, 0.4509611, 0.0481175, 0.2358997, 0.6900532],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

        # Output data generated with OpenCV 4.1.1: cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        expected = torch.tensor(
            [
                [
                    [
                        [0.4684734, 0.8954562, 0.6064363, 0.5236061, 0.6106016],
                        [0.1709944, 0.5133104, 0.7915002, 0.5745703, 0.1680204],
                        [0.5279005, 0.6092287, 0.3034387, 0.5333768, 0.6064113],
                        [0.3503858, 0.5720159, 0.7052018, 0.4558409, 0.3261529],
                        [0.6988886, 0.5897652, 0.6532392, 0.7234108, 0.7218805],
                    ],
                    [
                        [0.4684734, 0.8954562, 0.6064363, 0.5236061, 0.6106016],
                        [0.1709944, 0.5133104, 0.7915002, 0.5745703, 0.1680204],
                        [0.5279005, 0.6092287, 0.3034387, 0.5333768, 0.6064113],
                        [0.3503858, 0.5720159, 0.7052018, 0.4558409, 0.3261529],
                        [0.6988886, 0.5897652, 0.6532392, 0.7234108, 0.7218805],
                    ],
                    [
                        [0.4684734, 0.8954562, 0.6064363, 0.5236061, 0.6106016],
                        [0.1709944, 0.5133104, 0.7915002, 0.5745703, 0.1680204],
                        [0.5279005, 0.6092287, 0.3034387, 0.5333768, 0.6064113],
                        [0.3503858, 0.5720159, 0.7052018, 0.4558409, 0.3261529],
                        [0.6988886, 0.5897652, 0.6532392, 0.7234108, 0.7218805],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

        img_gray = RandomGrayscale(p=1.0)(data)
        self.assert_close(img_gray, expected)

    def test_opencv_true_batch(self, device, dtype):
        data = torch.tensor(
            [
                [
                    [0.3944633, 0.8597369, 0.1670904, 0.2825457, 0.0953912],
                    [0.1251704, 0.8020709, 0.8933256, 0.9170977, 0.1497008],
                    [0.2711633, 0.1111478, 0.0783281, 0.2771807, 0.5487481],
                    [0.0086008, 0.8288748, 0.9647092, 0.8922020, 0.7614344],
                    [0.2898048, 0.1282895, 0.7621747, 0.5657831, 0.9918593],
                ],
                [
                    [0.5414237, 0.9962701, 0.8947155, 0.5900949, 0.9483274],
                    [0.0468036, 0.3933847, 0.8046577, 0.3640994, 0.0632100],
                    [0.6171775, 0.8624780, 0.4126036, 0.7600935, 0.7279997],
                    [0.4237089, 0.5365476, 0.5591233, 0.1523191, 0.1382165],
                    [0.8932794, 0.8517839, 0.7152701, 0.8983801, 0.5905426],
                ],
                [
                    [0.2869580, 0.4700376, 0.2743714, 0.8135023, 0.2229074],
                    [0.9306560, 0.3734594, 0.4566821, 0.7599275, 0.7557513],
                    [0.7415742, 0.6115875, 0.3317572, 0.0379378, 0.1315770],
                    [0.8692724, 0.0809556, 0.7767404, 0.8742208, 0.1522012],
                    [0.7708948, 0.4509611, 0.0481175, 0.2358997, 0.6900532],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        data = data.unsqueeze(0).repeat(4, 1, 1, 1)

        # Output data generated with OpenCV 4.1.1: cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        expected = torch.tensor(
            [
                [
                    [0.4684734, 0.8954562, 0.6064363, 0.5236061, 0.6106016],
                    [0.1709944, 0.5133104, 0.7915002, 0.5745703, 0.1680204],
                    [0.5279005, 0.6092287, 0.3034387, 0.5333768, 0.6064113],
                    [0.3503858, 0.5720159, 0.7052018, 0.4558409, 0.3261529],
                    [0.6988886, 0.5897652, 0.6532392, 0.7234108, 0.7218805],
                ],
                [
                    [0.4684734, 0.8954562, 0.6064363, 0.5236061, 0.6106016],
                    [0.1709944, 0.5133104, 0.7915002, 0.5745703, 0.1680204],
                    [0.5279005, 0.6092287, 0.3034387, 0.5333768, 0.6064113],
                    [0.3503858, 0.5720159, 0.7052018, 0.4558409, 0.3261529],
                    [0.6988886, 0.5897652, 0.6532392, 0.7234108, 0.7218805],
                ],
                [
                    [0.4684734, 0.8954562, 0.6064363, 0.5236061, 0.6106016],
                    [0.1709944, 0.5133104, 0.7915002, 0.5745703, 0.1680204],
                    [0.5279005, 0.6092287, 0.3034387, 0.5333768, 0.6064113],
                    [0.3503858, 0.5720159, 0.7052018, 0.4558409, 0.3261529],
                    [0.6988886, 0.5897652, 0.6532392, 0.7234108, 0.7218805],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        expected = expected.unsqueeze(0).repeat(4, 1, 1, 1)

        img_gray = RandomGrayscale(p=1.0)(data)
        self.assert_close(img_gray, expected)

    def test_random_grayscale_sequential_batch(self, device, dtype):
        f = AugmentationSequential(RandomGrayscale(p=0.0), RandomGrayscale(p=0.0))

        input = torch.rand(2, 3, 5, 5, device=device, dtype=dtype)  # 2 x 3 x 5 x 5
        expected = input

        expected_transform = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand((2, 3, 3))  # 2 x 3 x 3
        expected_transform = expected_transform.to(device)

        self.assert_close(f(input), expected)
        self.assert_close(f.transform_matrix, expected_transform)

    @pytest.mark.slow
    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_gradcheck(self, device, p):
        input = torch.rand((3, 5, 5), device=device, dtype=torch.float64)  # 3 x 3
        self.gradcheck(RandomGrayscale(p=p), (input,))


class TestCenterCrop(BaseTester):
    def test_invalid_size_type(self):
        with pytest.raises(TypeError, match="Expected int or tuple\\[int, int\\]"):
            CenterCrop([4, 6])

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("size", [(-2, 3), (3, -2)])
    def test_negative_size_raises(self, size, cropping_mode, device, dtype):
        # The slice mode returned an empty crop for a negative size, where the resample mode raised.
        inp = torch.rand(1, 2, 5, 5, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="must be non-negative"):
            CenterCrop(size, cropping_mode=cropping_mode)(inp)

    def test_dynamo(self, device, dtype, torch_optimizer):
        # slice cropping mode: a static-size centered crop is fullgraph-safe and matches eager.
        input = torch.rand(2, 3, 20, 24, device=device, dtype=dtype)
        op = CenterCrop((16, 10))
        params = op.forward_parameters(input.shape)
        expected = op(input, params=params)
        compiled = torch.compile(op, fullgraph=True)
        self.assert_close(compiled(input, params=params), expected)

    def test_no_transform(self, device, dtype):
        inp = torch.rand(1, 2, 4, 4, device=device, dtype=dtype)
        out = CenterCrop(2)(inp)
        assert out.shape == (1, 2, 2, 2)
        aug = CenterCrop(2, cropping_mode="resample")
        out = aug(inp)
        assert out.shape == (1, 2, 2, 2)
        assert aug.inverse(out).shape == (1, 2, 4, 4)

    def test_transform(self, device, dtype):
        inp = torch.rand(1, 2, 5, 4, device=device, dtype=dtype)
        # The odd height leaves 3 spare rows; the crop starts at floor(3 / 2) = 1, as it does on the even width.
        expected = inp[..., 1:3, 1:3]
        expected_transform = torch.tensor(
            [[[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]]], device=device, dtype=dtype
        )
        aug = CenterCrop(2)
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.transform_matrix, expected_transform)
        aug = CenterCrop(2, cropping_mode="resample")
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.transform_matrix, expected_transform)
        assert aug.inverse(out).shape == (1, 2, 5, 4)

    def test_no_transform_tuple(self, device, dtype):
        inp = torch.rand(1, 2, 5, 4, device=device, dtype=dtype)
        out = CenterCrop((3, 4))(inp)
        assert out.shape == (1, 2, 3, 4)
        aug = CenterCrop((3, 4), cropping_mode="resample")
        out = aug(inp)
        assert out.shape == (1, 2, 3, 4)
        assert aug.inverse(out).shape == (1, 2, 5, 4)

    def test_crop_modes(self, device, dtype):
        torch.manual_seed(0)
        img = torch.rand(1, 3, 5, 5, device=device, dtype=dtype)

        op1 = CenterCrop(size=(2, 2), cropping_mode="resample")
        out = op1(img)

        op2 = CenterCrop(size=(2, 2), cropping_mode="slice")

        self.assert_close(out, op2(img, op1._params))

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand(1, 2, 3, 4, device=device, dtype=torch.float64)
        self.gradcheck(CenterCrop(3), (input,))


class TestRandomRotation(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomRotation(degrees=45.5)
        repr = (
            "RandomRotation(degrees=tensor([-45.5000,  45.5000]), interpolation=BILINEAR, p=0.5, "
            "p_batch=1.0, same_on_batch=False)"
        )
        assert str(f) == repr

    def test_random_rotation(self, device, dtype):
        # This is included in doctest
        torch.manual_seed(0)  # for random reproductibility

        f = RandomRotation(degrees=45.0, p=1.0)

        input = torch.tensor(
            [
                [1.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 2.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            device=device,
            dtype=dtype,
        )  # 4 x 4

        expected = torch.tensor(
            [
                [
                    [
                        [0.9824, 0.0088, 0.0000, 1.9649],
                        [0.0000, 0.0029, 0.0000, 0.0176],
                        [0.0029, 1.0000, 1.9883, 0.0000],
                        [0.0000, 0.0088, 1.0117, 1.9649],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 4 x 4

        expected_transform = torch.tensor(
            [
                [
                    [1.0000, -0.0059, 0.0088],
                    [0.0059, 1.0000, -0.0088],
                    [0.0000, 0.0000, 1.0000],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        out = f(input)
        self.assert_close(out, expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_batch_random_rotation(self, device, dtype):
        torch.manual_seed(0)  # for random reproductibility

        f = RandomRotation(degrees=45.0, p=1.0)

        input = torch.tensor(
            [
                [
                    [
                        [1.0, 0.0, 0.0, 2.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 2.0, 0.0],
                        [0.0, 0.0, 1.0, 2.0],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 1 x 4 x 4

        expected = torch.tensor(
            [
                [
                    [
                        [0.9824, 0.0088, 0.0000, 1.9649],
                        [0.0000, 0.0029, 0.0000, 0.0176],
                        [0.0029, 1.0000, 1.9883, 0.0000],
                        [0.0000, 0.0088, 1.0117, 1.9649],
                    ]
                ],
                [
                    [
                        [0.1322, 0.0000, 0.7570, 0.2644],
                        [0.3785, 0.0000, 0.4166, 0.0000],
                        [0.0000, 0.6309, 1.5910, 1.2371],
                        [0.0000, 0.1444, 0.3177, 0.6499],
                    ]
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2 x 1 x 4 x 4

        expected_transform = torch.tensor(
            [
                [
                    [1.0000, -0.0059, 0.0088],
                    [0.0059, 1.0000, -0.0088],
                    [0.0000, 0.0000, 1.0000],
                ],
                [
                    [0.9125, 0.4090, -0.4823],
                    [-0.4090, 0.9125, 0.7446],
                    [0.0000, 0.0000, 1.0000],
                ],
            ],
            device=device,
            dtype=dtype,
        )  # 2 x 3 x 3

        input = input.repeat(2, 1, 1, 1)  # 5 x 3 x 3 x 3

        out = f(input)
        self.assert_close(out, expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    def test_same_on_batch(self, device, dtype):
        f = RandomRotation(degrees=40, same_on_batch=True)
        input = torch.eye(6, device=device, dtype=dtype).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def test_sequential(self, device, dtype):
        torch.manual_seed(0)  # for random reproductibility

        f = AugmentationSequential(
            RandomRotation(torch.tensor([-45.0, 90]), p=1.0),
            RandomRotation(10.4, p=1.0),
        )

        input = torch.tensor(
            [
                [1.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 2.0, 0.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            device=device,
            dtype=dtype,
        )  # 4 x 4

        expected = torch.tensor(
            [
                [
                    [
                        [0.1314, 0.1050, 0.6649, 0.2628],
                        [0.3234, 0.0202, 0.4256, 0.1671],
                        [0.0525, 0.5976, 1.5199, 1.1306],
                        [0.0000, 0.1453, 0.3224, 0.5796],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 4 x 4

        expected_transform = torch.tensor(
            [
                [
                    [0.8864, 0.4629, -0.5240],
                    [-0.4629, 0.8864, 0.8647],
                    [0.0000, 0.0000, 1.0000],
                ]
            ],
            device=device,
            dtype=dtype,
        )  # 1 x 3 x 3

        out = f(input)
        self.assert_close(out, expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, expected_transform, low_tolerance=True)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        torch.manual_seed(0)  # for random reproductibility

        input = torch.rand((3, 3), device=device, dtype=torch.float64)  # 3 x 3
        self.gradcheck(RandomRotation(degrees=(15.0, 15.0), p=1.0), (input,))


class TestRandomCrop(BaseTester):
    @pytest.mark.parametrize("exporting", [False, True])
    @pytest.mark.parametrize(
        ("input_size", "size", "expected_scale"),
        [
            ((329, 1209), (416, 416), (1.0, 416 / 329)),
            ((1209, 329), (416, 416), (416 / 329, 1.0)),
            ((329, 329), (416, 416), (416 / 329, 416 / 329)),
            ((500, 500), (416, 416), (1.0, 1.0)),
        ],
    )
    def test_slice_crop_transform_scales_each_oversized_axis_independently(
        self, input_size, size, expected_scale, exporting, device, dtype, monkeypatch
    ):
        from kornia.augmentation._2d.geometric import crop as crop_module

        image = torch.zeros(1, 1, *input_size, device=device, dtype=dtype)
        aug = RandomCrop(size, cropping_mode="slice", p=1.0)
        # A forward call rejects an oversized crop (#4414); its replayed parameters still reach the scaling.
        params = oversized_random_crop_params(aug, image.shape)
        monkeypatch.setattr(crop_module, "is_exporting", lambda: exporting)

        transform = aug.compute_transformation(image, params, aug.flags)

        self.assert_close(
            transform[0, :2, :2],
            torch.diag(torch.tensor(expected_scale, device=device, dtype=dtype)),
        )

    @pytest.mark.parametrize("exporting", [False, True])
    @pytest.mark.parametrize(
        ("input_size", "size", "expected_scale"),
        [
            ((329, 1209), (416, 416), (1.0, 416 / 329)),
            ((1209, 329), (416, 416), (416 / 329, 1.0)),
            ((5, 6), (10, 9), (1.5, 2.0)),
            ((500, 500), (416, 416), (1.0, 1.0)),
        ],
    )
    def test_slice_crop_transform_stretches_on_the_half_pixel_grid(
        self, input_size, size, expected_scale, exporting, device, dtype, monkeypatch
    ):
        """A stretched axis maps x to (x + 0.5) * scale - 0.5, as the slice resize does; a cropped one to x - x0."""
        from kornia.augmentation._2d.geometric import crop as crop_module

        image = torch.zeros(1, 1, *input_size, device=device, dtype=dtype)
        aug = RandomCrop(size, cropping_mode="slice", p=1.0)
        # A forward call rejects an oversized crop (#4414); its replayed parameters still reach the scaling.
        params = oversized_random_crop_params(aug, image.shape)
        monkeypatch.setattr(crop_module, "is_exporting", lambda: exporting)

        transform = aug.compute_transformation(image, params, aug.flags)

        scale = torch.tensor(expected_scale, device=device, dtype=dtype)
        expected = torch.diag_embed(torch.cat((scale, scale.new_ones(1))))
        expected[:2, 2] = (scale - 1) / 2 - params["src"][0, 0].to(scale)
        self.assert_close(transform[0], expected)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("padding", [None, 1])
    def test_crop_matrices_are_built_where_the_parameters_are_4531(self, cropping_mode, padding):
        """The crop matrices are built on the CPU when the parameters are there, and copied to the input's device once.

        Each small operation on MPS is a kernel launch, which cost ``RandomCrop`` about 1 ms per call (#4531).
        ``meta`` stands in for the accelerator, so this runs on CPU-only machines too.
        """
        from torch.utils._python_dispatch import TorchDispatchMode

        class InputDeviceOps(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.ops: list = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if any(isinstance(arg, torch.Tensor) and arg.device.type == "meta" for arg in args):
                    self.ops.append(func.overloadpacket.__name__)
                return func(*args, **(kwargs or {}))

        aug = RandomCrop((4, 5), padding=padding, cropping_mode=cropping_mode, p=1.0)
        params = aug.forward_parameters((2, 3, 8, 9))
        image = torch.empty(2, 3, 8, 9, device="meta")
        with InputDeviceOps() as mode:
            crop = aug._compute_crop_transformation(image, params, aug.flags)
        assert crop.device.type == "cpu"
        assert mode.ops == []
        assert aug.compute_transformation(image, params, aug.flags).device.type == "meta"

    def test_fill_accepts_one_value_per_channel(self, device, dtype):
        image = torch.zeros(1, 3, 2, 2, device=device, dtype=dtype)
        fill = (0.25, 0.5, 0.75)
        padded = RandomCrop((4, 4), padding=1, fill=fill, p=1.0).precrop_padding(image)
        assert padded.shape == (1, 3, 4, 4)
        expected = image.new_tensor(fill).view(1, 3, 1, 1)
        self.assert_close(padded[:, :, 0, 0], expected[:, :, 0, 0])
        self.assert_close(padded[:, :, -1, -1], expected[:, :, 0, 0])
        self.assert_close(padded[:, :, 1:3, 1:3], image)
        scalar = RandomCrop((4, 4), padding=1, fill=7.0, p=1.0).precrop_padding(image)
        self.assert_close(scalar[:, :, 0, 0], torch.full((1, 3), 7.0, device=device, dtype=dtype))

    @pytest.mark.device_agnostic
    def test_fill_sequence_is_validated(self):
        image = torch.zeros(1, 3, 2, 2)
        with pytest.raises(ValueError, match="one value per channel"):
            RandomCrop((4, 4), padding=1, fill=(1.0, 0.0), p=1.0).precrop_padding(image)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    @pytest.mark.parametrize("size", [(-2, 3), (3, -2)])
    def test_negative_size_raises(self, size, cropping_mode, device, dtype):
        # The slice mode raised an error about the input image size, where the resample mode named the crop size.
        inp = torch.rand(1, 2, 5, 5, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="must be non-negative"):
            RandomCrop(size, cropping_mode=cropping_mode, p=1.0)(inp)

    @pytest.mark.parametrize("cropping_mode", ["slice", "resample"])
    def test_negative_size_raises_on_empty_batch(self, cropping_mode, device, dtype):
        inp = torch.rand(0, 2, 5, 5, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="must be non-negative"):
            RandomCrop((-2, 3), cropping_mode=cropping_mode, p=1.0)(inp)

    def test_dynamo(self, device, dtype, torch_optimizer):
        torch.manual_seed(0)
        input = torch.rand(4, 3, 64, 64, device=device, dtype=dtype)
        op = RandomCrop((32, 32), p=1.0)
        params = op.forward_parameters(input.shape)
        expected = op(input, params=params)
        compiled = torch_optimizer(op, fullgraph=True)
        self.assert_close(compiled(input, params=params), expected)
        # Also compile the full forward so parameter generation is captured too.
        torch._dynamo.reset()
        assert torch_optimizer(RandomCrop((32, 32), p=1.0), fullgraph=True)(input).shape == input.shape[:2] + (32, 32)

    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomCrop(size=(2, 3), padding=(0, 1), fill=10, pad_if_needed=False, p=1.0)
        repr = (
            "RandomCrop(crop_size=(2, 3), padding=(0, 1), fill=10, pad_if_needed=False, padding_mode=constant, "
            "resample=BILINEAR, p=1.0, p_batch=1.0, same_on_batch=False)"
        )
        assert str(f) == repr

    def test_no_padding(self, device, dtype):
        torch.manual_seed(0)
        inp = torch.tensor(
            [[[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]],
            device=device,
            dtype=dtype,
        )
        expected = torch.tensor([[[[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]], device=device, dtype=dtype)
        rc = RandomCrop(size=(2, 3), padding=None, align_corners=True, p=1.0)
        out = rc(inp)

        torch.manual_seed(0)
        out2 = rc(inp.squeeze())

        self.assert_close(out, expected)
        self.assert_close(out2, expected)
        torch.manual_seed(0)
        inversed = torch.tensor(
            [[[[0.0, 0.0, 0.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]],
            device=device,
            dtype=dtype,
        )
        aug = RandomCrop(
            size=(2, 3),
            padding=None,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inversed)

    def test_no_padding_batch(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 2
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]],
                [[[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(2, 3), padding=None, align_corners=True, p=1.0)
        out = rc(inp)
        self.assert_close(out, expected)

        torch.manual_seed(42)
        inversed = torch.tensor(
            [
                [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [0.0, 0.0, 0.0]]],
                [[[0.0, 0.0, 0.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        aug = RandomCrop(
            size=(2, 3),
            padding=None,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inversed)

    def test_same_on_batch(self, device, dtype):
        f = RandomCrop(size=(2, 3), padding=1, same_on_batch=True, align_corners=True, p=1.0)
        input = torch.eye(3, device=device, dtype=dtype).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 3, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def test_padding(self, device, dtype):
        torch.manual_seed(42)
        inp = torch.tensor(
            [[[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]],
            device=device,
            dtype=dtype,
        )
        expected = torch.tensor([[[[7.0, 8.0, 7.0], [4.0, 5.0, 4.0]]]], device=device, dtype=dtype)
        rc = RandomCrop(size=(2, 3), padding=1, padding_mode="reflect", align_corners=True, p=1.0)
        out = rc(inp)

        torch.manual_seed(42)
        out2 = rc(inp.squeeze())

        self.assert_close(out, expected)
        self.assert_close(out2, expected)
        torch.manual_seed(42)
        inversed = torch.tensor(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 7.0, 8.0]]]],
            device=device,
            dtype=dtype,
        )
        aug = RandomCrop(
            size=(2, 3),
            padding=1,
            padding_mode="reflect",
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out, padding_mode="constant"), inversed)

    def test_padding_batch_1(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 2
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[1.0, 2.0, 0.0], [4.0, 5.0, 0.0]]],
                [[[7.0, 8.0, 0.0], [0.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(2, 3), padding=1, align_corners=True, p=1.0)
        out = rc(inp)

        self.assert_close(out, expected)

        torch.manual_seed(42)
        inversed = torch.tensor(
            [
                [[[0.0, 1.0, 2.0], [0.0, 4.0, 5.0], [0.0, 0.0, 0.0]]],
                [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 7.0, 8.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        aug = RandomCrop(size=(2, 3), padding=1, align_corners=True, p=1.0, cropping_mode="resample")
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inversed)

    def test_padding_batch_2(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 2
        padding = (0, 1)  # order: left-right, top-bottom
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]],
                [[[6.0, 7.0, 8.0], [10.0, 10.0, 10.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(2, 3), padding=padding, fill=10, align_corners=True, p=1.0)
        out = rc(inp)

        assert rc._params["input_size"][0][0] == (inp.shape[-2] + 2 * padding[1])  # height + top + bottom
        assert rc._params["input_size"][0][1] == (inp.shape[-1] + 2 * padding[0])  # height + left + right
        self.assert_close(out, expected)
        torch.manual_seed(42)
        inversed = torch.tensor(
            [
                [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [0.0, 0.0, 0.0]]],
                [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [6.0, 7.0, 8.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        aug = RandomCrop(
            size=(2, 3),
            padding=padding,
            fill=10,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inversed)

    def test_padding_batch_3(self, device, dtype):
        torch.manual_seed(0)
        batch_size = 2
        padding = (0, 1, 2, 3)  # order: left, top, right, bottom
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[8.0, 8.0, 8.0], [1.0, 2.0, 8.0]]],
                [[[8.0, 8.0, 8.0], [2.0, 8.0, 8.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(2, 3), padding=padding, fill=8, align_corners=True, p=1.0)
        out = rc(inp)

        assert rc._params["input_size"][0][0] == (inp.shape[-2] + padding[1] + padding[3])  # height + top + bottom
        assert rc._params["input_size"][0][1] == (inp.shape[-1] + padding[0] + padding[2])  # height + left + right
        self.assert_close(out, expected, low_tolerance=True)

        torch.manual_seed(0)
        inversed = torch.tensor(
            [
                [[[0.0, 1.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
                [[[0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        aug = RandomCrop(
            size=(2, 3),
            padding=(0, 1, 2, 3),
            fill=8,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected, low_tolerance=True)
        self.assert_close(aug.inverse(out), inversed, low_tolerance=True)

    def test_padding_no_forward(self, device, dtype):
        torch.manual_seed(0)
        inp = torch.tensor([[[[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]], device=device, dtype=dtype)
        trans = torch.eye(3, device=device, dtype=dtype)[None]
        # Not return transform
        rc = RandomCrop(
            size=(2, 3),
            padding=(0, 1, 2, 3),
            fill=9,
            align_corners=True,
            p=0.0,
            cropping_mode="resample",
        )

        out = rc(inp)
        self.assert_close(out, inp)
        self.assert_close(rc.transform_matrix, trans)

    def test_pad_if_needed_width(self, device, dtype):
        torch.manual_seed(0)
        batch_size = 2
        inp = torch.tensor([[[0.0], [1.0], [2.0]]], device=device, dtype=dtype).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[9.0, 0.0], [9.0, 1.0], [9.0, 2.0]]],
                [[[0.0, 9.0], [1.0, 9.0], [2.0, 9.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(3, 2), pad_if_needed=True, fill=9, align_corners=True, p=1.0)
        out = rc(inp)

        self.assert_close(out, expected)

        torch.manual_seed(0)
        aug = RandomCrop(
            size=(3, 2),
            pad_if_needed=True,
            fill=9,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inp)

    def test_pad_if_needed_height(self, device, dtype):
        torch.manual_seed(0)
        batch_size = 2
        inp = torch.tensor([[[0.0, 1.0, 2.0]]], device=device, dtype=dtype).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[9.0, 9.0, 9.0], [0.0, 1.0, 2.0]]],
                [[[9.0, 9.0, 9.0], [0.0, 1.0, 2.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(2, 3), pad_if_needed=True, fill=9, align_corners=True, p=1.0)
        out = rc(inp)

        self.assert_close(out, expected)

        torch.manual_seed(0)
        aug = RandomCrop(
            size=(2, 3),
            pad_if_needed=True,
            fill=9,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inp)

    def test_pad_if_needed_both(self, device, dtype):
        torch.manual_seed(0)
        batch_size = 2
        inp = torch.tensor([[[0.0], [1.0]]], device=device, dtype=dtype).repeat(batch_size, 1, 1, 1)
        expected = torch.tensor(
            [
                [[[9.0, 9.0], [9.0, 0.0], [9.0, 1.0]]],
                [[[9.0, 9.0], [0.0, 9.0], [1.0, 9.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        rc = RandomCrop(size=(3, 2), pad_if_needed=True, fill=9, align_corners=True, p=1.0)
        out = rc(inp)

        self.assert_close(out, expected)

        torch.manual_seed(0)
        aug = RandomCrop(
            size=(3, 2),
            pad_if_needed=True,
            fill=9,
            align_corners=True,
            p=1.0,
            cropping_mode="resample",
        )
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inp)

    def test_crop_modes(self, device, dtype):
        torch.manual_seed(0)
        img = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        )

        op1 = RandomCrop(size=(2, 2), cropping_mode="resample")
        out = op1(img)

        op2 = RandomCrop(size=(2, 2), cropping_mode="slice")

        self.assert_close(out, op2(img, op1._params))

    @pytest.mark.slow
    def test_gradcheck(self, device):
        torch.manual_seed(0)  # for random reproductibility
        inp = torch.rand((3, 3, 3), device=device, dtype=torch.float64)  # 3 x 3
        self.gradcheck(RandomCrop(size=(3, 3), p=1.0), (inp,))


class TestRandomResizedCrop(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomResizedCrop(size=(2, 3), scale=(1.0, 1.0), ratio=(1.0, 1.0))
        repr = (
            "RandomResizedCrop(size=(2, 3), scale=tensor([1., 1.]), ratio=tensor([1., 1.]), "
            "interpolation=BILINEAR, p=1.0, p_batch=1.0, same_on_batch=False)"
        )
        assert str(f) == repr

    def test_no_resize(self, device, dtype):
        torch.manual_seed(0)
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [[[[0.0000, 1.0000, 2.0000], [6.0000, 7.0000, 8.0000]]]],
            device=device,
            dtype=dtype,
        )

        rrc = RandomResizedCrop(size=(2, 3), scale=(1.0, 1.0), ratio=(1.0, 1.0))
        # It will crop a size of (2, 3) from the aspect ratio implementation of torch
        out = rrc(inp)
        self.assert_close(out, expected)

        torch.manual_seed(0)
        aug = RandomResizedCrop(size=(2, 3), scale=(1.0, 1.0), ratio=(1.0, 1.0), cropping_mode="resample")
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inp[None])

    def test_same_on_batch(self, device, dtype):
        f = RandomResizedCrop(size=(2, 3), scale=(1.0, 1.0), ratio=(1.0, 1.0), same_on_batch=True)
        input = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        ).repeat(2, 1, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

        torch.manual_seed(0)
        aug = RandomResizedCrop(
            size=(2, 3),
            scale=(1.0, 1.0),
            ratio=(1.0, 1.0),
            same_on_batch=True,
            cropping_mode="resample",
        )
        out = aug(input)
        inversed = aug.inverse(out)
        self.assert_close(inversed[0], inversed[1])

    def test_crop_scale_ratio(self, device, dtype):
        # This is included in doctest
        torch.manual_seed(0)
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        )

        expected = torch.tensor(
            [
                [
                    [
                        [3.0000, 4.0000, 5.0000],
                        [4.5000, 5.5000, 6.5000],
                        [6.0000, 7.0000, 8.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        rrc = RandomResizedCrop(size=(3, 3), scale=(3.0, 3.0), ratio=(2.0, 2.0))
        # No candidate fits (area 3x the image), so the fallback applies: with width / height = 2 it keeps the
        # full width, a 2 x 3 crop, as torchvision's get_params does (#4814).
        out = rrc(inp)
        self.assert_close(out, expected)

        torch.manual_seed(0)
        inversed = torch.tensor(
            [[[[0.0, 0.0, 0.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]],
            device=device,
            dtype=dtype,
        )
        aug = RandomResizedCrop(size=(3, 3), scale=(3.0, 3.0), ratio=(2.0, 2.0), cropping_mode="resample")
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inversed)

    def test_crop_size_greater_than_input(self, device, dtype):
        # This is included in doctest
        torch.manual_seed(0)
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        )

        exp = torch.tensor(
            [
                [
                    [
                        [3.0000, 3.6667, 4.3333, 5.0000],
                        [4.0000, 4.6667, 5.3333, 6.0000],
                        [5.0000, 5.6667, 6.3333, 7.0000],
                        [6.0000, 6.6667, 7.3333, 8.0000],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        rrc = RandomResizedCrop(size=(4, 4), scale=(3.0, 3.0), ratio=(2.0, 2.0))
        # No candidate fits (area 3x the image), so the fallback applies: with width / height = 2 it keeps the
        # full width, a 2 x 3 crop, as torchvision's get_params does (#4814).
        out = rrc(inp)
        assert out.shape == torch.Size([1, 1, 4, 4])
        self.assert_close(out, exp, low_tolerance=True)

        torch.manual_seed(0)
        inversed = torch.tensor(
            [[[[0.0, 0.0, 0.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]]],
            device=device,
            dtype=dtype,
        )
        aug = RandomResizedCrop(size=(4, 4), scale=(3.0, 3.0), ratio=(2.0, 2.0), cropping_mode="resample")
        out = aug(inp)
        self.assert_close(out, exp, low_tolerance=True)
        self.assert_close(aug.inverse(out), inversed, low_tolerance=True)

    def test_crop_scale_ratio_batch(self, device, dtype):
        torch.manual_seed(0)
        batch_size = 2
        inp = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1, 1, 1)

        expected = torch.tensor(
            [
                [
                    [
                        [3.0000, 4.0000, 5.0000],
                        [4.5000, 5.5000, 6.5000],
                        [6.0000, 7.0000, 8.0000],
                    ]
                ],
                [
                    [
                        [0.0000, 1.0000, 2.0000],
                        [1.5000, 2.5000, 3.5000],
                        [3.0000, 4.0000, 5.0000],
                    ]
                ],
            ],
            device=device,
            dtype=dtype,
        )
        rrc = RandomResizedCrop(size=(3, 3), scale=(3.0, 3.0), ratio=(2.0, 2.0))
        # No candidate fits (area 3x the image), so the fallback applies: with width / height = 2 it keeps the
        # full width, a 2 x 3 crop, as torchvision's get_params does (#4814).
        out = rrc(inp)
        self.assert_close(out, expected)

        torch.manual_seed(0)
        inversed = torch.tensor(
            [
                [[[0.0, 0.0, 0.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
                [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [0.0, 0.0, 0.0]]],
            ],
            device=device,
            dtype=dtype,
        )
        aug = RandomResizedCrop(size=(3, 3), scale=(3.0, 3.0), ratio=(2.0, 2.0), cropping_mode="resample")
        out = aug(inp)
        self.assert_close(out, expected)
        self.assert_close(aug.inverse(out), inversed)

    def test_crop_modes(self, device, dtype):
        torch.manual_seed(0)
        img = torch.tensor(
            [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]],
            device=device,
            dtype=dtype,
        )

        op1 = RandomResizedCrop(size=(4, 4), cropping_mode="resample")
        out = op1(img)

        op2 = RandomResizedCrop(size=(4, 4), cropping_mode="slice")

        self.assert_close(out, op2(img, op1._params))

    @pytest.mark.slow
    def test_gradcheck(self, device):
        torch.manual_seed(0)  # for random reproductibility
        inp = torch.rand((1, 3, 3), device=device, dtype=torch.float64)  # 3 x 3
        self.gradcheck(RandomResizedCrop(size=(3, 3), scale=(1.0, 1.0), ratio=(1.0, 1.0)), (inp,))


class TestRandomEqualize(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing precision.")
    def test_smoke(self):
        f = RandomEqualize(p=0.5)
        repr = "RandomEqualize(p=0.5, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    def test_batch_random_equalize(self, device, dtype):
        f = RandomEqualize(p=1.0)
        f1 = RandomEqualize(p=0.0)

        bs, channels, height, width = 2, 3, 20, 20

        inputs = self.build_input(channels, height, width, bs, device=device, dtype=dtype)

        row_expected = torch.tensor(
            [
                0.0000,
                0.07843,
                0.15686,
                0.2353,
                0.3137,
                0.3922,
                0.4706,
                0.5490,
                0.6275,
                0.7059,
                0.7843,
                0.8627,
                0.9412,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
            ]
        )
        expected = self.build_input(channels, height, width, bs, row=row_expected, device=device, dtype=dtype)
        # Mirror the second image: equalization is a per-pixel lookup from the histogram, which mirroring keeps, so
        # its output is the first image's output mirrored. Equal images could not tell the samples apart.
        inputs[1] = inputs[1].flip(-1)
        expected[1] = expected[1].flip(-1)

        identity = kornia.core.ops.eye_like(3, expected)  # 2 x 3 x 3

        self.assert_close(f(inputs), expected, low_tolerance=True)
        self.assert_close(f.transform_matrix, identity, low_tolerance=True)
        self.assert_close(f1(inputs), inputs, low_tolerance=True)
        self.assert_close(f1.transform_matrix, identity, low_tolerance=True)

    def test_same_on_batch(self, device, dtype):
        f = RandomEqualize(p=0.5, same_on_batch=True)
        input = torch.eye(4, device=device, dtype=dtype)
        input = input.unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 1, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    @pytest.mark.slow
    def test_gradcheck(self, device):
        torch.manual_seed(0)  # for random reproductibility

        input = torch.rand((3, 3, 3), device=device, dtype=torch.float64)  # 3 x 3 x 3
        self.gradcheck(RandomEqualize(p=0.5), (input,))

    @staticmethod
    def build_input(channels, height, width, bs=1, row=None, device="cpu", dtype=torch.float32):
        if row is None:
            row = torch.arange(width, device=device, dtype=dtype) / float(width)

        channel = torch.stack([row] * height)
        image = torch.stack([channel] * channels)
        batch = torch.stack([image] * bs)

        return batch.to(device, dtype)


class TestRandomGaussianBlur(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = RandomGaussianBlur((3, 3), (0.1, 2.0), p=1.0)
        repr = "RandomGaussianBlur(sigma=(0.1, 2.0), p=1.0, p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    @pytest.mark.parametrize("batch_shape", [(1, 4, 8, 15), (2, 3, 11, 7)])
    def test_cardinality(self, batch_shape, device, dtype):
        kernel_size = (5, 7)
        sigma = (1.5, 2.1)
        input = torch.rand(batch_shape, device=device, dtype=dtype)
        aug = RandomGaussianBlur(kernel_size, sigma, "replicate")
        actual = aug(input)
        assert actual.shape == batch_shape

    def test_noncontiguous(self, device, dtype):
        batch_size = 3
        input = torch.rand(3, 5, 5, device=device, dtype=dtype).expand(batch_size, -1, -1, -1)

        kernel_size = (3, 3)
        sigma = (1.5, 2.1)
        aug = RandomGaussianBlur(kernel_size, sigma, "replicate", p=1.0)
        actual = aug(input)
        # The expanded batch shares one storage; it must blur as the same images laid out contiguously.
        self.assert_close(actual, aug(input.contiguous(), params=aug._params))

    def test_module(self, device, dtype):
        func_params = [(3, 3), torch.tensor([1.5, 1.5]).view(1, -1)]
        params = [(3, 3), (1.5, 1.5)]
        op = kornia.filters.gaussian_blur2d
        op_module = RandomGaussianBlur(*params, p=1.0)

        # A non-constant image: blurring a constant one returns it for any kernel and sigma.
        img = torch.rand(1, 3, 5, 5, device=device, dtype=dtype)
        self.assert_close(op(img, *func_params), op_module(img))

    def test_module_kernel_int(self, device, dtype):
        func_params = [3, torch.tensor([1.5, 1.5]).view(1, -1)]
        params = [3, (1.5, 1.5)]
        op = kornia.filters.gaussian_blur2d
        op_module = RandomGaussianBlur(*params, p=1.0)

        # A non-constant image: blurring a constant one returns it for any kernel and sigma.
        img = torch.rand(1, 3, 5, 5, device=device, dtype=dtype)
        self.assert_close(op(img, *func_params), op_module(img))

    def test_module_sigma_tensor(self, device, dtype):
        func_params = [(3, 3), torch.tensor([1.5, 1.5]).view(1, -1)]
        params = [(3, 3), torch.tensor((1.5, 1.5))]
        op = kornia.filters.gaussian_blur2d
        op_module = RandomGaussianBlur(*params, p=1.0)

        # A non-constant image: blurring a constant one returns it for any kernel and sigma.
        img = torch.rand(1, 3, 5, 5, device=device, dtype=dtype)
        self.assert_close(op(img, *func_params), op_module(img))

    @pytest.mark.slow
    def test_dynamo(self, device, dtype, torch_optimizer):
        kernel_size = (3, 3)
        sigma = (1.5, 2.1)
        img = torch.rand(1, 3, 5, 5, device=device, dtype=dtype)
        aug = RandomGaussianBlur(kernel_size, sigma, "replicate")
        aug = aug.compile(fullgraph=True)
        actual = aug(img)
        assert actual.shape == img.shape


class TestRandomInvert(BaseTester):
    def test_dynamo(self, device, dtype, torch_optimizer):
        _assert_dynamo_fullgraph(lambda: RandomInvert(p=1.0), self, device, dtype)

    def test_smoke(self, device, dtype):
        # Varying values below 1: an all-ones image maps to zeros under many wrong formulas, and an image whose
        # maximum is 1 cannot tell ``1 - img`` from ``img.max() - img``.
        img = torch.tensor([[[[0.0, 0.25], [0.6, 0.8]]]], device=device, dtype=dtype)
        expected = torch.tensor([[[[1.0, 0.75], [0.4, 0.2]]]], device=device, dtype=dtype)  # 1 - img, by hand
        self.assert_close(RandomInvert(p=1.0)(img), expected)


class TestRandomChannelShuffle(BaseTester):
    def test_smoke(self, device, dtype):
        torch.manual_seed(0)
        img = torch.arange(1 * 3 * 2 * 2, device=device, dtype=dtype).view(1, 3, 2, 2)

        out_expected = torch.tensor(
            [
                [
                    [[8.0, 9.0], [10.0, 11.0]],
                    [[0.0, 1.0], [2.0, 3.0]],
                    [[4.0, 5.0], [6.0, 7.0]],
                ]
            ],
            device=device,
            dtype=dtype,
        )

        aug = RandomChannelShuffle(p=1.0)
        out = aug(img)
        self.assert_close(out, out_expected)

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.rand(1, 3, 5, 5, device=device, dtype=dtype).repeat(2, 1, 1, 1)
        transform = RandomChannelShuffle(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])


class TestRandomClahe(BaseTester):
    def test_smoke(self, device, dtype):
        img = torch.arange(36, device=device, dtype=dtype).reshape(2, 2, 3, 3) / 36
        # Centre-anchored blending of the 2 x 2 tile LUTs, evaluated with the per-pixel reference.
        expected = torch.tensor(102320 / (16 * 255), device=device, dtype=dtype)
        self.assert_close(RandomClahe(p=1.0, grid_size=(2, 2))(img).sum(), expected)

    @pytest.mark.parametrize("batch_shape", [(1, 3, 5, 7), (3, 1, 5, 7)])
    def test_cardinality(self, batch_shape, device, dtype):
        input_data = (torch.arange(105).reshape(*batch_shape) / 105).to(device=device, dtype=dtype)
        output_data = RandomClahe(p=1.0, grid_size=(2, 2))(input_data)
        assert output_data.shape == batch_shape

    @pytest.mark.parametrize("batch_prob", [(True, True), (False, True), (False, False)])
    @pytest.mark.parametrize("slow_and_differentiable", [False, True])
    @pytest.mark.parametrize("limits", [(0.5, 40.0), (7.0, 7.0), (0.0, -1.0)])
    def test_per_sample_clip_limit_replay(self, batch_prob, slow_and_differentiable, limits, device, dtype):
        torch.manual_seed(0)
        input_data = torch.rand(2, 1, 32, 32).pow(3).to(device=device, dtype=dtype)
        input_data.requires_grad_(slow_and_differentiable)
        clip_limits = torch.tensor(limits)
        aug = RandomClahe(
            clip_limit=(0.5, 40.0),
            grid_size=(2, 2),
            slow_and_differentiable=slow_and_differentiable,
            p=0.5,
        )
        params = aug.forward_parameters(input_data.shape)
        params["clip_limit_factor"] = clip_limits
        params["batch_prob"] = torch.tensor(batch_prob)

        transformed = torch.cat(
            [
                kornia.enhance.equalize_clahe(
                    input_data[index : index + 1], float(clip_limit), (2, 2), slow_and_differentiable
                )
                for index, clip_limit in enumerate(clip_limits)
            ]
        )
        expected = torch.where(torch.tensor(batch_prob, device=device).view(-1, 1, 1, 1), transformed, input_data)

        actual = aug(input_data, params=params)
        self.assert_close(actual, expected)
        if slow_and_differentiable:
            weights = torch.rand_like(actual)
            grad_actual = torch.autograd.grad(actual, input_data, weights)[0]
            grad_expected = torch.autograd.grad(expected, input_data, weights)[0]
            # The gradients reach a few hundred, so rounding leaves absolute noise above the float32 atol on
            # entries near zero; compare relative to the largest entry.
            scale = grad_expected.abs().max()
            self.assert_close(grad_actual / scale, grad_expected / scale)

    def test_clip_limit_on_the_input_device(self, device, dtype):
        # The per-sample thresholds are computed in float64, on the CPU for an MPS clip tensor. A single
        # clip.to("cpu", torch.float64) from MPS raised on torch 2.5.1 and returned zeros on torch 2.14, which
        # clipped every tile histogram at 1. 16x16 tiles make a limit of 40 differ from that floor.
        torch.manual_seed(0)
        input_data = torch.rand(2, 1, 32, 32).pow(3).to(device=device, dtype=dtype)
        aug = RandomClahe(clip_limit=(0.5, 40.0), grid_size=(2, 2), p=1.0)
        params = aug.forward_parameters(input_data.shape)
        params["clip_limit_factor"] = torch.tensor([0.5, 40.0], device=device, dtype=dtype)
        expected = torch.cat(
            [kornia.enhance.equalize_clahe(input_data[i : i + 1], clip, (2, 2)) for i, clip in enumerate((0.5, 40.0))]
        )
        self.assert_close(aug(input_data, params=params), expected)

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(0)
        input_data = torch.rand(1, 1, 32, 32).to(device=device, dtype=dtype).repeat(2, 1, 1, 1)
        aug = RandomClahe(clip_limit=(0.5, 40.0), grid_size=(2, 2), same_on_batch=True, p=1.0)

        output = aug(input_data)

        self.assert_close(aug._params["clip_limit_factor"][0], aug._params["clip_limit_factor"][1])
        self.assert_close(output[0], output[1])


class TestRandomGaussianNoise(BaseTester):
    def test_dynamo(self, device, dtype, torch_optimizer):
        _assert_dynamo_fullgraph(lambda: RandomGaussianNoise(p=1.0), self, device, dtype)

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.rand(1, 1, 5, 5, device=device, dtype=dtype).repeat(2, 1, 1, 1)
        transform = RandomGaussianNoise(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])
        assert not torch.allclose(input_tensor, output_tensor)


class TestRandomSaltAndPepperNoise(BaseTester):
    @pytest.mark.parametrize(
        "expected",
        [
            torch.tensor(
                [
                    [
                        [
                            [1.0000, 1.0000, 0.5000, 0.5000, 0.5000],
                            [0.5000, 0.5000, 0.5000, 0.5000, 0.5000],
                            [0.0000, 0.0000, 0.5000, 0.5000, 0.5000],
                            [0.5000, 1.0000, 0.5000, 0.5000, 0.5000],
                            [0.5000, 0.5000, 0.5000, 0.5000, 0.5000],
                        ]
                    ]
                ]
            )
        ],
    )
    def test_smoke(self, expected, device, dtype):
        torch.manual_seed(0)
        input_tensor = torch.ones(1, 1, 5, 5, device=device, dtype=dtype) * 0.5
        expected = expected.to(device, dtype=dtype)
        aug = RandomSaltAndPepperNoise(amount=0.2, salt_vs_pepper=0.5, p=1.0)
        res = aug(input_tensor)
        assert input_tensor.shape == res.shape
        self.assert_close(res, expected)

    def test_exception(self):
        with pytest.raises(ValueError, match="salt_vs_pepper must be a tuple or a float"):
            RandomSaltAndPepperNoise(salt_vs_pepper=[0.4, 0.6])
        with pytest.raises(
            ValueError,
            match=r"The length of salt_vs_pepper must be greater than 0 and less than or equal to 2, "
            r"and it should be a tuple\.",
        ):
            RandomSaltAndPepperNoise(salt_vs_pepper=(0.1, 0.2, 0.3))
        from kornia.core.exceptions import BaseError

        with pytest.raises(
            BaseError,
            match=r"Salt_vs_pepper values must be between 0 and 1\. "
            r"Recommended value 0\.5\.",
        ):
            RandomSaltAndPepperNoise(salt_vs_pepper=(0.4, 3))
        with pytest.raises(ValueError, match="amount must be a tuple or a float"):
            RandomSaltAndPepperNoise(amount=[0.01, 0.06])
        with pytest.raises(
            ValueError,
            match=r"The length of amount must be greater than 0 and less than or equal to 2, "
            r"and it should be a tuple\.",
        ):
            RandomSaltAndPepperNoise(amount=())
        with pytest.raises(
            BaseError,
            match=r"amount of noise values must be between 0 and 1\. "
            r"Recommended values less than 0\.2\.",
        ):
            RandomSaltAndPepperNoise(amount=(0.05, 3))

    @pytest.mark.parametrize("batch_shape", [1, 3, 5])
    @pytest.mark.parametrize("channel_shape", [1, 3])
    def test_cardinality(self, batch_shape, channel_shape, device, dtype):
        input_tensor = torch.ones(batch_shape, channel_shape, 16, 16, device=device, dtype=dtype) * 0.5
        transform = RandomSaltAndPepperNoise(p=1.0)
        output_tensor = transform(input_tensor)
        assert input_tensor.shape[0] == output_tensor.shape[0]
        assert input_tensor.shape[1] == output_tensor.shape[1]

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.ones(2, 1, 5, 5, device=device, dtype=dtype) * 0.5
        transform = RandomSaltAndPepperNoise(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])


class TestRandomGaussianIllumination(BaseTester):
    @pytest.mark.parametrize("sigma", [0.0, 0.001, 0.02])
    @pytest.mark.parametrize("size", [1, 2, 3, 4, 8, 32])
    def test_a_small_sigma_it_admits_returns_a_finite_image_4589(self, sigma, size, device, dtype):
        torch.manual_seed(0)
        img = torch.rand(4, 3, size, size, device=device, dtype=dtype)
        out = RandomGaussianIllumination(sigma=sigma, p=1.0)(img)
        assert torch.isfinite(out).all()

    def _roundtrip(self, aug, serializer):
        if serializer == "pickle":
            return pickle.loads(pickle.dumps(aug))  # noqa: S301
        if serializer == "torch":
            buffer = io.BytesIO()
            torch.save(aug, buffer)
            buffer.seek(0)
            return torch.load(buffer, weights_only=False)
        return copy.deepcopy(aug)

    @pytest.mark.parametrize("serializer", ["pickle", "torch", "deepcopy"])
    @pytest.mark.parametrize("after_forward", [False, True])
    @pytest.mark.parametrize("shape,keepdim", [((2, 3, 6, 8), False), ((1, 6, 8), True)])
    def test_serialization_roundtrip(self, device, dtype, serializer, after_forward, shape, keepdim):
        input = torch.full(shape, 0.5, device=device, dtype=dtype)
        original = input.clone()
        aug = RandomGaussianIllumination(gain=0.25, sign=1.0, p=1.0, same_on_batch=True, keepdim=keepdim)
        if after_forward:
            aug(input)

        restored = self._roundtrip(aug, serializer)
        assert isinstance(restored, RandomGaussianIllumination)
        assert repr(restored) == repr(aug)
        assert restored.keepdim == aug.keepdim
        assert restored._params.keys() == aug._params.keys()
        for key in aug._params:
            self.assert_close(restored._params[key], aug._params[key])

        # Replay the restored state, rather than passing the original module's saved draw.
        batch_shape = torch.Size(shape if len(shape) == 4 else (1, *shape))
        params = copy.deepcopy(restored._params) if after_forward else aug.forward_parameters(batch_shape)
        expected = aug(input, params=params)
        actual = restored(input, params=params)
        self.assert_close(actual, expected)
        assert actual.shape == input.shape
        assert actual.device == device
        assert actual.dtype == dtype
        assert not torch.equal(actual, input)
        self.assert_close(input, original, rtol=0, atol=0)

    @pytest.mark.parametrize("batch_prob", [[True, True], [False, True], [False, False]])
    def test_input_preserved(self, device, dtype, batch_prob):
        input = torch.tensor([0.1, 0.4, 0.7, 0.9], device=device, dtype=dtype).reshape(1, 1, 2, 2).repeat(2, 1, 1, 1)
        original = input.clone()
        aug = RandomGaussianIllumination(p=0.5)
        params = aug.forward_parameters(input.shape)
        # Deliberately keep generator output on CPU, including for accelerator inputs.
        gradient = torch.tensor([-0.2, 0.2, 0.5, -0.3]).reshape(1, 1, 2, 2).repeat(2, 1, 1, 1)
        params["gradient"] = gradient
        params["batch_prob"] = torch.tensor(batch_prob)
        expected = torch.where(
            params["batch_prob"].to(device).view(2, 1, 1, 1),
            (original + gradient.to(device=device, dtype=dtype)).clamp(0, 1),
            original,
        )
        actual = aug(input, params=params)
        self.assert_close(actual, expected)
        self.assert_close(input, original, rtol=0, atol=0)

    @pytest.mark.parametrize("serializer", ["pickle", "torch"])
    def test_compile_after_serialization(self, device, dtype, serializer, torch_optimizer):
        compiled_graphs = []
        executions = []

        def backend(graph_module, _example_inputs):
            compiled_graphs.append(graph_module)

            def execute(*args):
                executions.append(True)
                return graph_module.forward(*args)

            return execute

        input = torch.full((2, 3, 6, 8), 0.5, device=device, dtype=dtype)
        original = input.clone()
        aug = RandomGaussianIllumination(gain=0.25, sign=1.0, p=1.0)
        expected = aug(input)
        restored = self._roundtrip(aug, serializer)
        params = copy.deepcopy(restored._params)
        assert restored.compile(fullgraph=True, backend=backend) is restored
        for _ in range(2):
            self.assert_close(restored(input, params=params), expected)
        assert len(compiled_graphs) == 1
        assert len(executions) == 2
        self.assert_close(input, original, rtol=0, atol=0)

    def _get_expected(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.867512464523315, 0.999994516372681, 0.683359920978546],
                        [0.789115190505981, 0.907470583915710, 0.624598741531372],
                        [0.622879266738892, 0.711280286312103, 0.500000000000000],
                    ],
                    [
                        [0.867512464523315, 0.999994516372681, 0.683359920978546],
                        [0.789115190505981, 0.907470583915710, 0.624598741531372],
                        [0.622879266738892, 0.711280286312103, 0.500000000000000],
                    ],
                    [
                        [0.867512464523315, 0.999994516372681, 0.683359920978546],
                        [0.789115190505981, 0.907470583915710, 0.624598741531372],
                        [0.622879266738892, 0.711280286312103, 0.500000000000000],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def test_smoke(self, device, dtype):
        torch.manual_seed(1)
        input_tensor = torch.ones(1, 3, 3, 3, device=device, dtype=dtype) * 0.5
        expected = self._get_expected(device=device, dtype=dtype)
        aug = RandomGaussianIllumination(gain=0.5, p=1.0)
        res = aug(input_tensor)
        assert input_tensor.shape == res.shape
        self.assert_close(res, expected, **float32_literal_tolerance(dtype))

    def test_exception(self):
        with pytest.raises(ValueError, match="sign must be a tuple or a float"):
            RandomGaussianIllumination(sign=3)

        with pytest.raises(ValueError, match="center must be a tuple or a float"):
            RandomGaussianIllumination(center=3)

        with pytest.raises(ValueError, match="sigma must be a tuple or a float"):
            RandomGaussianIllumination(sigma=[0.01, 0.06])

        with pytest.raises(ValueError, match="gain must be a tuple or a float"):
            RandomGaussianIllumination(gain=[0.01, 0.06])

        with pytest.raises(
            Exception,
            match=r"gain values must be between 0 and 1. Recommended values less than 0.2.",
        ):
            RandomGaussianIllumination(gain=(0.01, 2))

        with pytest.raises(Exception, match=r"sigma of gaussian value must be between 0 and 1."):
            RandomGaussianIllumination(sigma=(0.01, 2))

        with pytest.raises(Exception, match=r"center of gaussian value must be between 0 and 1."):
            RandomGaussianIllumination(center=(0.01, 2))

        with pytest.raises(Exception, match=r"sign of gaussian value must be between -1 and 1."):
            RandomGaussianIllumination(sign=(0.01, 2))

    @pytest.mark.parametrize("channel_shape, batch_shape", [(1, 1), (3, 2), (5, 3)])
    def test_cardinality(self, batch_shape, channel_shape, device, dtype):
        input_tensor = torch.ones(batch_shape, channel_shape, 16, 16, device=device, dtype=dtype) * 0.5
        transform = RandomGaussianIllumination(p=1.0)
        output_tensor = transform(input_tensor)
        assert input_tensor.shape[0] == output_tensor.shape[0]
        assert input_tensor.shape[1] == output_tensor.shape[1]

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.ones(2, 1, 5, 5, device=device, dtype=dtype) * 0.5
        transform = RandomGaussianIllumination(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])

    @pytest.mark.slow
    def test_dynamo(self, device, dtype, torch_optimizer):
        input_tensor = torch.ones(1, 3, 3, 3, device=device, dtype=dtype) * 0.5
        aug = RandomGaussianIllumination(gain=0.5, p=1.0)
        params = aug.forward_parameters(input_tensor.shape)
        expected = aug(input_tensor, params=params)
        aug = aug.compile(fullgraph=True)
        actual = aug(input_tensor, params=params)
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("param", ["gain", "center", "sigma", "sign"])
    def test_length_message_6454(self, param):
        # The message carried a run of spaces from a backslash-continued string literal.
        with pytest.raises(ValueError) as excinfo:
            RandomGaussianIllumination(**{param: (0.1, 0.1, 0.1)})
        assert str(excinfo.value) == (
            f"The length of {param} must be greater than 0 and less than or equal to 2, "
            "and it should be a tuple or a float."
        )


class TestRandomLinearIllumination(BaseTester):
    def _get_expected(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.2500000000, 0.2500000000, 0.2500000000],
                        [0.3750000000, 0.3750000000, 0.3750000000],
                        [0.5000000000, 0.5000000000, 0.5000000000],
                    ],
                    [
                        [0.2500000000, 0.2500000000, 0.2500000000],
                        [0.3750000000, 0.3750000000, 0.3750000000],
                        [0.5000000000, 0.5000000000, 0.5000000000],
                    ],
                    [
                        [0.2500000000, 0.2500000000, 0.2500000000],
                        [0.3750000000, 0.3750000000, 0.3750000000],
                        [0.5000000000, 0.5000000000, 0.5000000000],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def test_smoke(self, device, dtype):
        torch.manual_seed(1)
        input_tensor = torch.ones(1, 3, 3, 3, device=device, dtype=dtype) * 0.5
        expected = self._get_expected(device=device, dtype=dtype)
        aug = RandomLinearIllumination(gain=0.25, p=1.0)
        res = aug(input_tensor)
        assert input_tensor.shape == res.shape
        self.assert_close(res, expected, rtol=1e-4, atol=1e-4)

    def test_exception(self):
        with pytest.raises(ValueError, match="sign must be a tuple or a float"):
            RandomLinearIllumination(sign=3)

        with pytest.raises(ValueError, match="gain must be a tuple or a float"):
            RandomLinearIllumination(gain=[0.01, 0.06])

        with pytest.raises(
            Exception,
            match=r"gain values must be between 0 and 1. Recommended values less than 0.2.",
        ):
            RandomLinearIllumination(gain=(0.01, 2))

        with pytest.raises(Exception, match=r"sign of linear value must be between -1 and 1."):
            RandomLinearIllumination(sign=(0.01, 2))

    @pytest.mark.parametrize("channel_shape, batch_shape", [(1, 1), (3, 2), (5, 3)])
    def test_cardinality(self, batch_shape, channel_shape, device, dtype):
        input_tensor = torch.ones(batch_shape, channel_shape, 16, 16, device=device, dtype=dtype) * 0.5
        transform = RandomLinearIllumination(p=1.0)
        output_tensor = transform(input_tensor)
        assert input_tensor.shape[0] == output_tensor.shape[0]
        assert input_tensor.shape[1] == output_tensor.shape[1]

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.ones(2, 1, 5, 5, device=device, dtype=dtype) * 0.5
        transform = RandomLinearIllumination(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])

    @pytest.mark.parametrize("param", ["gain", "sign"])
    def test_length_message_6454(self, param):
        # The message carried a run of spaces from a backslash-continued string literal.
        with pytest.raises(ValueError) as excinfo:
            RandomLinearIllumination(**{param: (0.1, 0.1, 0.1)})
        assert str(excinfo.value) == (
            f"The length of {param} must be greater than 0 and less than or equal to 2, "
            "and it should be a tuple or a float."
        )


class TestRandomLinearCornerIllumination(BaseTester):
    def _get_expected(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.3750000596, 0.4375000298, 0.5000000000],
                        [0.3125000894, 0.3750000596, 0.4375000298],
                        [0.2500001192, 0.3125000894, 0.3750000596],
                    ],
                    [
                        [0.3750000596, 0.4375000298, 0.5000000000],
                        [0.3125000894, 0.3750000596, 0.4375000298],
                        [0.2500001192, 0.3125000894, 0.3750000596],
                    ],
                    [
                        [0.3750000596, 0.4375000298, 0.5000000000],
                        [0.3125000894, 0.3750000596, 0.4375000298],
                        [0.2500001192, 0.3125000894, 0.3750000596],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def test_smoke(self, device, dtype):
        torch.manual_seed(1)
        input_tensor = torch.ones(1, 3, 3, 3, device=device, dtype=dtype) * 0.5
        expected = self._get_expected(device=device, dtype=dtype)
        aug = RandomLinearCornerIllumination(gain=0.25, p=1.0)
        res = aug(input_tensor)
        assert input_tensor.shape == res.shape
        self.assert_close(res, expected, rtol=1e-4, atol=1e-4)

    def test_exception(self):
        with pytest.raises(ValueError, match="sign must be a tuple or a float"):
            RandomLinearCornerIllumination(sign=3)

        with pytest.raises(ValueError, match="gain must be a tuple or a float"):
            RandomLinearCornerIllumination(gain=[0.01, 0.06])

        with pytest.raises(
            Exception,
            match=r"gain values must be between 0 and 1. Recommended values less than 0.2.",
        ):
            RandomLinearCornerIllumination(gain=(0.01, 2))

        with pytest.raises(Exception, match=r"sign of linear value must be between -1 and 1."):
            RandomLinearCornerIllumination(sign=(0.01, 2))

    @pytest.mark.parametrize("channel_shape, batch_shape", [(1, 1), (3, 2), (5, 3)])
    def test_cardinality(self, batch_shape, channel_shape, device, dtype):
        input_tensor = torch.ones(batch_shape, channel_shape, 16, 16, device=device, dtype=dtype) * 0.5
        transform = RandomLinearCornerIllumination(p=1.0)
        output_tensor = transform(input_tensor)
        assert input_tensor.shape[0] == output_tensor.shape[0]
        assert input_tensor.shape[1] == output_tensor.shape[1]

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.ones(2, 1, 5, 5, device=device, dtype=dtype) * 0.5
        transform = RandomLinearCornerIllumination(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])

    @pytest.mark.parametrize("param", ["gain", "sign"])
    def test_length_message_6454(self, param):
        # The message carried a run of spaces from a backslash-continued string literal.
        with pytest.raises(ValueError) as excinfo:
            RandomLinearCornerIllumination(**{param: (0.1, 0.1, 0.1)})
        assert str(excinfo.value) == (
            f"The length of {param} must be greater than 0 and less than or equal to 2, "
            "and it should be a tuple or a float."
        )


class TestRandomChannelDropout(BaseTester):
    def _get_expected(self, device, dtype):
        return torch.tensor(
            [
                [
                    [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def test_smoke(self, device, dtype):
        torch.manual_seed(1)
        input_tensor = torch.ones(1, 3, 3, 3, device=device, dtype=dtype)
        expected = self._get_expected(device=device, dtype=dtype)
        aug = RandomChannelDropout(p=1.0)
        res = aug(input_tensor)
        assert input_tensor.shape == res.shape
        self.assert_close(res, expected, rtol=1e-4, atol=1e-4)

    def test_exception(self, device, dtype):
        from kornia.core.exceptions import BaseError, TypeCheckError

        num_drop_channels = 2.0
        with pytest.raises(TypeCheckError, match=f"`num_drop_channels` must be an int. Got: {type(num_drop_channels)}"):
            RandomChannelDropout(num_drop_channels=num_drop_channels, fill_value=0.0)

        num_drop_channels = 0
        with pytest.raises(
            BaseError,
            match=f"Invalid value in `num_drop_channels`. Must be an int greater than 1. Got: {num_drop_channels}",
        ):
            RandomChannelDropout(num_drop_channels=num_drop_channels, fill_value=0.0)

        num_drop_channels = 5
        input_tensor = torch.ones(1, 3, 3, 3, device=device, dtype=dtype)
        with pytest.raises(
            Exception,
            match=r"Invalid value in `num_drop_channels`. Cannot be greater than the number of channels of `input`.",
        ):
            RandomChannelDropout(num_drop_channels=num_drop_channels, p=1.0)(input_tensor)

        # an out-of-range int is rejected on the bound just like a float
        for fill_value in (2.0, 2, -1):
            with pytest.raises(
                BaseError, match=f"Invalid value in `fill_value`. Must be a number between 0 and 1. Got: {fill_value}"
            ):
                RandomChannelDropout(fill_value=fill_value)

        fill_value = "1"
        with pytest.raises(TypeCheckError, match=f"`fill_value` must be an int or a float. Got: {type(fill_value)}"):
            RandomChannelDropout(fill_value=fill_value)

    @pytest.mark.parametrize(("fill_value", "as_float"), [(0, 0.0), (1, 1.0), (True, 1.0)])
    def test_int_fill_value_matches_float_4606(self, fill_value, as_float, device, dtype):
        # RandomErasing accepts an int `value`; an int `fill_value` used to be rejected on type here.
        input_tensor = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        torch.manual_seed(0)
        out_int = RandomChannelDropout(fill_value=fill_value, p=1.0)(input_tensor)
        torch.manual_seed(0)
        out_float = RandomChannelDropout(fill_value=as_float, p=1.0)(input_tensor)
        assert out_int.dtype == dtype
        self.assert_close(out_int, out_float, rtol=0.0, atol=0.0)

    def test_int_fill_value_buffer_follows_module_casts_4606(self, device):
        aug = RandomChannelDropout(fill_value=1, p=1.0)
        assert aug.fill_value.dtype == torch.float32
        assert aug.to(device).half().fill_value.dtype == torch.float16

    @pytest.mark.parametrize("channel_shape, batch_shape", [(3, 1), (1, 1), (5, 5)])
    def test_cardinality(self, batch_shape, channel_shape, device, dtype):
        input_tensor = torch.ones(batch_shape, channel_shape, 5, 5, device=device, dtype=dtype)
        transform = RandomChannelDropout(p=1.0)
        output_tensor = transform(input_tensor)
        assert input_tensor.shape[0] == output_tensor.shape[0]
        assert input_tensor.shape[1] == output_tensor.shape[1]

    def test_same_on_batch(self, device, dtype):
        input_tensor = torch.ones(2, 3, 5, 5, device=device, dtype=dtype)
        transform = RandomChannelDropout(p=1.0, same_on_batch=True)
        output_tensor = transform(input_tensor)
        self.assert_close(output_tensor[0], output_tensor[1])

    def test_fill_value_is_a_registered_buffer(self, device, dtype):
        # `fill_value` used to be a plain attribute -- invisible to state_dict() and to
        # Module.to()/.half()/.cuda() (apply_transform compensated with its own inline
        # `.to()`, so this was never a crash risk, just missing buffer hygiene).
        aug = RandomChannelDropout(fill_value=0.3, p=1.0)
        # persistent=False -> visible via named_buffers()/.to() but excluded from
        # state_dict(), as in the buffer fixes #4079 and #4319 (keeps checkpoint
        # keys unchanged); not every kornia buffer is non-persistent.
        assert "fill_value" in dict(aug.named_buffers())
        assert "fill_value" not in aug.state_dict()

        moved = aug.to(device=device, dtype=dtype)
        assert moved.fill_value.device.type == torch.device(device).type
        assert moved.fill_value.dtype == dtype
        # the moved buffer is the value the forward actually fills with, except that a float64 image gets the number
        # itself while the buffer still holds it as built
        out = moved(torch.zeros(1, 3, 8, 8, device=device, dtype=dtype))
        fill = 0.3 if dtype == torch.float64 else moved.fill_value
        assert (out == fill).any()
        assert out.max() == fill

    def test_float64_fill_is_the_exact_number(self, device):
        # A float64 image is filled with fill_value itself, not the float32 buffer's 0.3700000047683716, while the
        # buffer still holds it as built; a value changed in place is used as it is, and so is the buffer of a
        # module pickled before the number was kept. MPS has no float64, so there the image stays on the CPU.
        image_device = torch.device("cpu") if device.type == "mps" else device
        img = torch.rand(2, 3, 4, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(image_device)
        aug = RandomChannelDropout(num_drop_channels=1, fill_value=0.37, p=1.0).to(device)
        for fill in (0.37, 0.5):
            if fill == 0.5:
                aug.fill_value.fill_(0.5)
            out = aug(img)
            dropped = (out != img).flatten(2).any(-1)
            assert int(dropped.sum()) == 2
            self.assert_close(out[dropped], torch.full_like(out[dropped], fill), rtol=0.0, atol=0.0)
        del aug._fill_numbers
        aug.fill_value.fill_(0.37)
        out = aug(img)
        dropped = (out != img).flatten(2).any(-1)
        self.assert_close(out[dropped], torch.full_like(out[dropped], float(torch.tensor(0.37))), rtol=0.0, atol=0.0)


class TestNormalize(BaseTester):
    def test_noncontiguous(self, device, dtype):
        data = torch.rand(2, 3, 4, 5, device=device, dtype=dtype).transpose(-1, -2)
        aug = Normalize(mean=0.5, std=0.25, p=1.0)
        self.assert_close(aug(data), (data - 0.5) / 0.25)

    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = Normalize(mean=torch.tensor([1.0]), std=torch.tensor([1.0]))
        repr = "Normalize(mean=torch.tensor([1.]), std=torch.tensor([1.]), p=1., p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    @pytest.mark.parametrize(
        "mean, std",
        [
            ((1.0, 1.0, 1.0), (0.5, 0.5, 0.5)),
            (1.0, 0.5),
            (torch.tensor([1.0]), torch.tensor([0.5])),
        ],
    )
    def test_random_normalize_different_parameter_types(self, mean, std):
        f = Normalize(mean=mean, std=std, p=1)
        data = torch.ones(2, 3, 16, 17)
        if isinstance(mean, float):
            expected = (data - torch.as_tensor(mean)) / torch.as_tensor(std)
        else:
            expected = (data - torch.as_tensor(mean[0])) / torch.as_tensor(std[0])
        self.assert_close(f(data), expected)

    @staticmethod
    @pytest.mark.parametrize(
        "mean, std",
        [((1.0, 1.0, 1.0, 1.0), (0.5, 0.5, 0.5, 0.5)), ((1.0, 1.0), (0.5, 0.5))],
    )
    def test_random_normalize_invalid_parameter_shape(mean, std):
        f = Normalize(mean=mean, std=std, p=1.0)
        inputs = torch.arange(0.0, 16.0, step=1).reshape(1, 4, 4).unsqueeze(0)
        with pytest.raises(ValueError, match=r"mean length and number of channels do not match"):
            f(inputs)

    def test_batch_random_normalize(self, device, dtype):
        f = Normalize(mean=torch.tensor([1.0]), std=torch.tensor([0.5]), p=1.0)
        f1 = Normalize(mean=torch.tensor([1.0]), std=torch.tensor([0.5]), p=0.0)

        inputs = torch.arange(0.0, 16.0 * 2, step=1, device=device, dtype=dtype).reshape(2, 1, 4, 4)

        expected = (inputs - 1) * 2

        identity = kornia.core.ops.eye_like(3, expected)

        self.assert_close(f(inputs), expected)
        self.assert_close(f.transform_matrix, identity)
        self.assert_close(f1(inputs), inputs)
        self.assert_close(f1.transform_matrix, identity)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        torch.manual_seed(0)  # for random reproductibility

        input = torch.rand((3, 3, 3), device=device, dtype=torch.float64)  # 3 x 3 x 3
        self.gradcheck(
            Normalize(mean=torch.tensor([1.0]), std=torch.tensor([1.0]), p=1.0),
            (input,),
        )

    def test_float64_matches_the_numpy_reference(self, device):
        # A float64 image is normalized with the numbers themselves, not with the float32 tensors the flags hold; the
        # expected values come from plain NumPy (snippet in the PR). A mean set in the flags afterwards, or given as a
        # number for one call, is used as it is, and so are the flags of a module pickled before the numbers were kept.
        if device.type == "mps":
            pytest.skip("MPS does not support float64")
        img = ((torch.arange(18, dtype=torch.float64) * 0.37 + 0.11) % 1.0).reshape(1, 3, 2, 3).to(device)
        scalar = Normalize(0.37, 0.29)
        per_channel = Normalize([0.485, 0.456, 0.406], (0.229, 0.224, 0.225))
        actual = torch.stack([scalar(img)[0, 0, 0, 0], per_channel(img)[0, 2, 1, 2]])
        expected = torch.tensor([-0.8965517241379312, -0.026666666666665208], device=device, dtype=torch.float64)
        self.assert_close(actual, expected, rtol=1e-12, atol=0.0)
        # The expected values divide by a float64 tensor, as Normalize does: CUDA computes a tensor divided by a Python
        # number as a product with its reciprocal, which can miss the correctly rounded quotient by 1 ulp.
        std = torch.tensor(0.29, device=device, dtype=torch.float64)
        scalar.flags["mean"] = torch.tensor([0.5])
        self.assert_close(scalar(img), (img - 0.5) / std, rtol=0.0, atol=0.0)
        self.assert_close(scalar(img, mean=0.25), (img - 0.25) / std, rtol=0.0, atol=0.0)
        del scalar._mean_numbers, scalar._std_numbers
        std_rounded_to_float32 = torch.tensor(0.29).to(device=device, dtype=torch.float64)
        self.assert_close(scalar(img), (img - 0.5) / std_rounded_to_float32, rtol=0.0, atol=0.0)

    def test_float64_statistics_keep_their_gradient(self, device):
        # The exact numbers pass the gradient on to the flags they stand for, as the flags themselves do in float32.
        if device.type == "mps":
            pytest.skip("MPS does not support float64")
        img = torch.rand(2, 3, 4, 5, device=device, dtype=torch.float64)
        aug = Normalize([0.485, 0.456, 0.406], (0.229, 0.224, 0.225))
        aug.flags["mean"].requires_grad_(True)
        aug(img).sum().backward()
        # The gradient of sum((x - mean) / std) for each channel's mean is -N / std, with N = 2 * 4 * 5 values.
        expected = -40.0 / torch.tensor([0.229, 0.224, 0.225], dtype=torch.float64)
        self.assert_close(aug.flags["mean"].grad, expected.float())

    def test_float64_infinite_statistics_give_no_nan(self, device):
        # An infinite mean or std, or a number the float32 flag rounds to infinity, held as built: the exact
        # number still applies to a float64 image, and the gradient term (``inf - inf``) does not turn it into NaN.
        if device.type == "mps":
            pytest.skip("MPS does not support float64")
        img = torch.rand(1, 3, 2, 3, device=device, dtype=torch.float64)
        self.assert_close(Normalize(0.0, float("inf"))(img), torch.zeros_like(img), rtol=0.0, atol=0.0)
        self.assert_close(Normalize(1e39, 1.0)(img), torch.full_like(img, -1e39), rtol=0.0, atol=0.0)
        self.assert_close(Denormalize(float("inf"), 1.0)(img), torch.full_like(img, float("inf")), rtol=0.0, atol=0.0)

    def test_float64_cpu_image_under_another_default_device(self, device):
        # The numbers are built on the CPU, not on the default device: under ``torch.device("mps")`` a float64 CPU
        # image would otherwise ask MPS for a float64 tensor. The expected value is the NumPy reference's above.
        img = ((torch.arange(18, dtype=torch.float64) * 0.37 + 0.11) % 1.0).reshape(1, 3, 2, 3)
        with torch.device(device):
            out = Normalize([0.485, 0.456, 0.406], (0.229, 0.224, 0.225))(img)
        expected = torch.tensor(-0.026666666666665208, dtype=torch.float64)
        self.assert_close(out[0, 2, 1, 2], expected, rtol=1e-12, atol=0.0)


class TestDenormalize(BaseTester):
    # TODO: improve and implement more meaningful smoke tests e.g check for a consistent
    # return values such a Tensor variable.
    @pytest.mark.xfail(reason="might fail under windows OS due to printing preicision.")
    def test_smoke(self):
        f = Denormalize(mean=torch.tensor([1.0]), std=torch.tensor([1.0]))
        repr = "Denormalize(mean=torch.tensor([1.]), std=torch.tensor([1.]), p=1., p_batch=1.0, same_on_batch=False)"
        assert str(f) == repr

    @pytest.mark.parametrize(
        "mean, std",
        [
            (0, 255),
            (2, 0.5),
            (0.25, 4),
        ],
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_integer_statistics_affine_and_normalize_inverse(self, device, dtype, mean, std, batched):
        values = torch.tensor(
            [
                [
                    [0.125, 0.5],
                    [0.75, 1.25],
                ],
                [
                    [1.5, 2.25],
                    [3.0, 4.5],
                ],
            ],
            device=device,
            dtype=dtype,
        )
        inputs = values.unsqueeze(0).repeat(2, 1, 1, 1) if batched else values
        expected = inputs * std + mean

        output = Denormalize(mean=mean, std=std, p=1.0, keepdim=True)(inputs)
        assert output.shape == inputs.shape
        assert output.device == inputs.device
        assert output.dtype == inputs.dtype
        self.assert_close(output, expected)

        normalized = Normalize(mean=mean, std=std, p=1.0, keepdim=True)(inputs)
        recovered = Denormalize(mean=mean, std=std, p=1.0, keepdim=True)(normalized)
        self.assert_close(recovered, inputs)

    def test_batch_random_denormalize(self, device, dtype):
        f = Denormalize(mean=torch.tensor([1.0]), std=torch.tensor([0.5]), p=1.0)
        f1 = Denormalize(mean=torch.tensor([1.0]), std=torch.tensor([0.5]), p=0.0)

        inputs = torch.arange(0.0, 16.0 * 2, step=1, device=device, dtype=dtype).reshape(2, 1, 4, 4)

        expected = inputs / 2 + 1

        identity = kornia.core.ops.eye_like(3, expected)

        self.assert_close(f(inputs), expected)
        self.assert_close(f.transform_matrix, identity)
        self.assert_close(f1(inputs), inputs)
        self.assert_close(f1.transform_matrix, identity)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        torch.manual_seed(0)  # for random reproductibility

        input = torch.rand((3, 3, 3), device=device, dtype=torch.float64)  # 3 x 3 x 3
        self.gradcheck(
            Denormalize(mean=torch.tensor([1.0]), std=torch.tensor([1.0]), p=1.0),
            (input,),
        )

    def test_float64_matches_the_numpy_reference(self, device):
        # A float64 image is denormalized with the numbers themselves, not with the float32 tensors the flags hold; the
        # expected values come from plain NumPy (snippet in the PR). A mean set in the flags afterwards is used as
        # it is, and so are the flags of a module pickled before the numbers were kept; each matches a module given
        # those values as tensors.
        if device.type == "mps":
            pytest.skip("MPS does not support float64")
        img = ((torch.arange(18, dtype=torch.float64) * 0.37 + 0.11) % 1.0).reshape(1, 3, 2, 3).to(device)
        scalar = Denormalize(0.37, 0.29)
        per_channel = Denormalize([0.485, 0.456, 0.406], (0.229, 0.224, 0.225))
        actual = torch.stack([scalar(img)[0, 0, 0, 0], per_channel(img)[0, 2, 1, 2]])
        expected = torch.tensor([0.4019, 0.4960000000000001], device=device, dtype=torch.float64)
        self.assert_close(actual, expected, rtol=1e-12, atol=0.0)
        scalar.flags["mean"] = torch.tensor([0.5])
        expected = Denormalize(torch.tensor([0.5]), torch.tensor([0.29], dtype=torch.float64))(img)
        self.assert_close(scalar(img), expected, rtol=0.0, atol=0.0)
        del scalar._mean_numbers, scalar._std_numbers
        self.assert_close(scalar(img), Denormalize(torch.tensor([0.5]), torch.tensor([0.29]))(img), rtol=0.0, atol=0.0)


class TestRandomFisheye(BaseTester):
    @pytest.mark.parametrize("gamma_value", [0.9, 1.0, 2.0])
    def test_center_parameter_gradients(self, device, dtype, gamma_value):
        center_x = torch.zeros(2, device=device, dtype=dtype, requires_grad=True)
        center_y = torch.zeros(2, device=device, dtype=dtype, requires_grad=True)
        gamma = torch.full((2,), gamma_value, device=device, dtype=dtype, requires_grad=True)
        image = torch.arange(63, device=device, dtype=dtype).reshape(1, 1, 7, 9) / 63

        output = RandomFisheye(center_x, center_y, gamma, p=1.0)(image)
        gradients = torch.autograd.grad(output.sum(), (center_x, center_y, gamma))
        assert torch.isfinite(output).all()
        for gradient in gradients:
            assert torch.isfinite(gradient).all()

    @pytest.mark.parametrize("gamma_value", [0.9, 1.0, 2.0])
    def test_center_parameter_gradcheck(self, device, gamma_value):
        image = torch.arange(63, device=device, dtype=torch.float64).reshape(1, 1, 7, 9) / 63
        bounds = torch.zeros(2, device=device)
        aug = RandomFisheye(bounds, bounds, torch.ones_like(bounds), p=1.0)

        def apply(center_x, center_y, gamma):
            params = {"center_x": center_x, "center_y": center_y, "gamma": gamma, "batch_prob": image.new_ones(1)}
            return aug(image, params=params)

        self.gradcheck(
            apply,
            (bounds[:1], bounds[:1], torch.tensor([gamma_value], device=device)),
            nondet_tol=1e-5,
        )

    def test_smoke(self, device, dtype):
        torch.manual_seed(0)
        center_x = torch.tensor([-0.3, 0.3])
        center_y = torch.tensor([-0.3, 0.3])
        gamma = torch.tensor([-1.0, 1.0])
        img = torch.rand(1, 1, 2, 2, device=device, dtype=dtype)
        aug = RandomFisheye(center_x, center_y, gamma, p=1.0)
        assert img.shape == aug(img).shape

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(0)
        center_x = torch.tensor([-0.3, 0.3], device=device, dtype=dtype)
        center_y = torch.tensor([-0.3, 0.3], device=device, dtype=dtype)
        gamma = torch.tensor([-1.0, 1.0], device=device, dtype=dtype)
        img = torch.rand(1, 1, 5, 5, device=device, dtype=dtype)
        aug = RandomFisheye(center_x, center_y, gamma, same_on_batch=True, p=1.0)
        # Two equal images: with one image the test cannot see whether the draw is shared.
        out = aug(img.repeat(2, 1, 1, 1))
        for key in ("center_x", "center_y", "gamma"):
            self.assert_close(aug._params[key][0], aug._params[key][1])
        self.assert_close(out[0], out[1])

    def test_gradcheck(self, device):
        # One parameter draw for every evaluation: gradcheck calls the op repeatedly, and a fresh draw each time
        # makes the numerical Jacobian compare different warps.
        img = torch.rand(1, 1, 3, 3, device=device, dtype=torch.float64)
        center_x = torch.tensor([-0.3, 0.3], device=device, dtype=torch.float64)
        center_y = torch.tensor([-0.3, 0.3], device=device, dtype=torch.float64)
        gamma = torch.tensor([-1.0, 1.0], device=device, dtype=torch.float64)
        aug = RandomFisheye(center_x, center_y, gamma, p=1.0)
        params = aug.forward_parameters(img.shape)
        self.gradcheck(lambda x: aug(x, params=params), (img,))

    def test_float64_matches_the_numpy_reference(self, device):
        # The sampling grid is built in float64 for a float64 image; the expected values come from plain NumPy (snippet
        # in the PR), and a grid built in float32 misses them by far more than 1e-12.
        if device.type == "mps":
            pytest.skip("MPS does not support float64")
        img = ((torch.arange(42, dtype=torch.float64) * 0.37 + 0.11) % 1.0).reshape(1, 1, 6, 7).to(device)
        bounds = torch.zeros(2, device=device)
        aug = RandomFisheye(bounds, bounds, torch.ones_like(bounds), p=1.0)
        params = {
            "center_x": torch.tensor([0.23], device=device, dtype=torch.float64),
            "center_y": torch.tensor([-0.17], device=device, dtype=torch.float64),
            "gamma": torch.tensor([0.9], device=device, dtype=torch.float64),
            "batch_prob": img.new_ones(1),
        }
        out = aug(img, params=params)[0, 0]
        expected = torch.tensor([0.5205761288578419, 0.03817829207170546], device=device, dtype=torch.float64)
        self.assert_close(torch.stack([out[1, 2], out[4, 5]]), expected, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("default_dtype", [torch.float16, torch.float32, torch.float64])
    def test_sampling_grid_has_at_least_float32_precision(self, device, default_dtype, monkeypatch):
        # Float64 images use a float64 grid. Float32 images retain the default grid dtype,
        # except when the default would build a low-precision sampling grid.
        if device.type == "mps":
            pytest.skip("MPS does not support float64")
        from kornia.augmentation._2d.geometric import fisheye as fisheye_module

        grid_dtypes = []

        def spy(*args, **kwargs):
            grid = create_meshgrid(*args, **kwargs)
            grid_dtypes.append(grid.dtype)
            return grid

        monkeypatch.setattr(fisheye_module, "create_meshgrid", spy)
        bounds = torch.zeros(2, device=device)
        aug = RandomFisheye(bounds, bounds, torch.ones_like(bounds), p=1.0)
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(default_dtype)
            for image_dtype in (torch.float32, torch.float64):
                aug(torch.rand(1, 1, 4, 5, device=device, dtype=image_dtype))
        finally:
            torch.set_default_dtype(original_dtype)
        expected = torch.float32 if default_dtype == torch.float16 else default_dtype
        assert grid_dtypes == [expected, torch.float64]


class TestRandomElasticTransform(BaseTester):
    @pytest.mark.parametrize("autocast_dtype", ["bfloat16", "float16"])
    def test_region_does_not_change_the_output_6601(self, autocast_dtype, device):
        # 0.017 off on a [0, 1] image in bfloat16, through elastic_transform2d.
        skip_unsupported_autocast(device, autocast_dtype)
        image = torch.rand(1, 1, 256, 256, generator=torch.Generator().manual_seed(0)).to(device)

        def run():
            torch.manual_seed(5)
            return RandomElasticTransform(p=1.0)(image)

        expected = run()
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual = run()
        self.assert_close(actual, expected, rtol=0, atol=0)

    def test_zero_padding_with_replayed_noise(self, device, dtype):
        image = torch.ones(1, 1, 5, 5, device=device, dtype=dtype)
        noise = torch.zeros(1, 2, 5, 5, device=device, dtype=dtype)
        noise[:, 0] = 1.0
        params = {"noise": noise, "batch_prob": torch.ones(1, device=device, dtype=dtype)}
        aug = RandomElasticTransform(
            kernel_size=(1, 1),
            sigma=(1.0, 1.0),
            alpha=(0.8, 0.0),
            resample="nearest",
            padding_mode="zeros",
            p=1.0,
        )
        expected = torch.ones_like(image)
        expected[..., -2:] = 0.0
        self.assert_close(aug(image, params=params), expected)
        self.assert_close(aug(image, params=aug._params), expected)

    def test_smoke(self, device, dtype):
        img = torch.rand(1, 1, 2, 2, device=device, dtype=dtype)
        aug = RandomElasticTransform(p=1.0)
        assert img.shape == aug(img).shape

    def test_alpha_is_x_then_y(self, device, dtype):
        # #4418: `alpha` is (x, y), unlike `kernel_size` and `sigma`, which are (y, x). The image is constant
        # down each column, so a vertical displacement cannot change it and a horizontal one must.
        img = torch.arange(8, device=device, dtype=dtype).repeat(6, 1).reshape(1, 1, 6, 8)
        noise = torch.ones(1, 2, 6, 8, device=device, dtype=dtype)
        params = {"noise": noise, "batch_prob": torch.tensor([True], device=device)}

        def warp(alpha):
            aug = RandomElasticTransform(
                kernel_size=(3, 3), sigma=(1.0, 1.0), alpha=alpha, padding_mode="border", p=1.0
            )
            return aug(img, params=params)

        still = warp((0.0, 0.0))
        self.assert_close(warp((0.0, 4.0)), still)
        assert (warp((4.0, 0.0)) - still).abs().max().item() > 1.0

    def test_same_on_batch(self, device, dtype):
        f = RandomElasticTransform(p=1.0, same_on_batch=True)
        input = torch.eye(3, device=device, dtype=dtype).unsqueeze(dim=0).unsqueeze(dim=0).repeat(2, 1, 1, 1)
        res = f(input)
        self.assert_close(res[0], res[1])

    def test_mask_transform(self, device, dtype):
        torch.manual_seed(0)
        features = torch.rand(1, 1, 4, 4, dtype=dtype, device=device)
        labels = torch.ones(1, 1, 4, 4, dtype=dtype, device=device) * 10
        labels[:, :, :, :2] = 0
        labels[:, :, :2, :] = 0

        compose = AugmentationSequential(RandomElasticTransform(alpha=(10, 10)))

        # Use an example which would produce invalid label values
        torch.manual_seed(0)
        labels_transformed = compose(features, labels, data_keys=["input", "input"])[1]
        assert len(labels_transformed.unique()) > 2

        # The transformed values are fine if we use mask input type
        labels_transformed = compose(features, labels, data_keys=["input", "mask"])[1]
        self.assert_close(
            labels_transformed.unique(),
            torch.tensor([0, 10], dtype=dtype, device=device),
        )

    @pytest.mark.parametrize("batch_prob", [[True, True], [False, True], [False, False]])
    def test_apply(self, batch_prob, device, dtype):
        torch.manual_seed(0)

        aug_list = AugmentationSequential(RandomElasticTransform(sigma=(2, 2), alpha=(2, 2)))
        features = torch.rand(2, 3, 10, 10, dtype=dtype, device=device)
        labels = torch.randint(0, 10, (2, 1, 10, 10), dtype=dtype, device=device)

        # Make sure the transformation works correctly even if only applied to some images in the batch
        to_apply = torch.tensor(batch_prob, device=device)
        with patch.object(aug_list[0], "__batch_prob_generator__", return_value=to_apply):
            features_transformed, labels_transformed = aug_list(features, labels, data_keys=["input", "mask"])
            self.assert_close(aug_list._params[0].data["batch_prob"], to_apply)

            # Images should remain unchanged if the transformation is not applied
            self.assert_close(features_transformed[~to_apply], features[~to_apply])
            self.assert_close(labels_transformed[~to_apply], labels[~to_apply])

            # At least one value in the images should change if the transformation is applied
            if to_apply.any():
                assert features_transformed[to_apply].ne(features[to_apply]).any()
                assert labels_transformed[to_apply].ne(labels[to_apply]).any()

    @staticmethod
    def _bump_images(points, size, device, dtype):
        # One Gaussian bump (sigma 1 px) per image, centred on the pixel-centre coordinates of its point.
        rows = torch.arange(size, device=device, dtype=torch.float32)[:, None]
        cols = torch.arange(size, device=device, dtype=torch.float32)[None, :]
        images = [torch.exp(-((cols - x) ** 2 + (rows - y) ** 2) / 2)[None, None] for x, y in points.float().tolist()]
        return torch.cat(images).to(dtype)

    def test_keypoint_lands_on_its_bright_pixel_4420(self, device, dtype):
        # The round trip: a bump drawn on the keypoint is warped with the image, and the moved keypoint lands on it.
        size = 48
        torch.manual_seed(9)  # a draw that moves every point at least 1.5 px, so the identity cannot pass
        aug = RandomElasticTransform(
            kernel_size=(31, 31), sigma=(6.0, 6.0), alpha=(2.0, 2.0), same_on_batch=True, p=1.0
        )
        points = torch.tensor([[20.3, 17.6], [30.7, 28.2], [12.4, 33.1]], device=device, dtype=dtype)
        images = self._bump_images(points, size, device, dtype)
        params = aug.forward_parameters(images.shape)
        warped = aug(images, params=params).float()
        moved = aug.transform_keypoints(Keypoints(points[:, None]), params, aug.flags).data[:, 0].float()
        assert (moved - points.float()).norm(dim=-1).min() > 1.5
        for image, target in zip(warped[:, 0], moved):
            peak = image.argmax()
            peak_xy = torch.stack([peak % size, peak // size]).to(target)
            assert (peak_xy - target).abs().max() <= 1.0
            x0, y0 = int(peak_xy[0]) - 2, int(peak_xy[1]) - 2
            window = image[y0 : y0 + 5, x0 : x0 + 5]
            ys, xs = torch.meshgrid(
                torch.arange(y0, y0 + 5, device=device), torch.arange(x0, x0 + 5, device=device), indexing="ij"
            )
            centroid = torch.stack([(window * xs).sum(), (window * ys).sum()]) / window.sum()
            assert (centroid - target).abs().max() <= 0.5

    def test_box_contains_the_warped_content_4420(self, device, dtype):
        torch.manual_seed(9)
        aug = RandomElasticTransform(
            kernel_size=(31, 31), sigma=(6.0, 6.0), alpha=(2.0, 2.0), same_on_batch=True, p=1.0
        )
        image = torch.zeros(1, 1, 48, 48, device=device, dtype=dtype)
        image[..., 12:26, 10:30] = 1.0
        params = aug.forward_parameters(image.shape)
        warped = aug(image, params=params)[0, 0].float()
        box = Boxes.from_tensor(torch.tensor([[[10.0, 12.0, 30.0, 26.0]]], device=device, dtype=dtype))
        moved = aug.transform_boxes(box, params, aug.flags).to_tensor("xyxy")[0, 0].float()
        content = (warped > 0.5).nonzero()
        content_box = torch.stack(
            [content[:, 1].min(), content[:, 0].min(), content[:, 1].max() + 1, content[:, 0].max() + 1]
        ).to(moved)
        assert (moved[:2] - content_box[:2] <= 0.5).all()
        assert (content_box[2:] - moved[2:] <= 0.5).all()
        assert ((content_box[:2] - moved[:2]).abs() <= 1.5).all()
        assert ((moved[2:] - content_box[2:]).abs() <= 1.5).all()

    def test_bent_edge_pushes_the_box_past_its_corners_4420(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            pytest.skip("pins a value tighter than the resolution of a half dtype")
        aug = RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), alpha=(1.0, 1.0), p=1.0)
        noise = torch.zeros(1, 2, 16, 16, device=device, dtype=dtype)
        noise[:, 1, :, 6:9] = 0.25  # D_y = 2 px on columns 6 to 8, ramping to 0 on both sides
        params = {"noise": noise, "batch_prob": torch.ones(1, device=device, dtype=dtype)}
        box = Boxes.from_tensor(torch.tensor([[[2.0, 4.0, 12.0, 10.0]]], device=device, dtype=dtype))
        moved = aug.transform_boxes(box, params, aug.flags).to_tensor("xyxy")
        self.assert_close(
            moved, torch.tensor([[[2.0, 2.0, 12.0, 10.0]]], device=device, dtype=dtype), atol=1e-4, rtol=0
        )
        from kornia.geometry.transform.elastic_transform import _elastic_transform_points2d

        # The four corners sit at x = 1.5 and 11.5, where the field is zero, so they alone would keep ymin at 4.
        corners = box.data.reshape(1, 4, 2) - 0.5
        corners_moved = _elastic_transform_points2d(
            corners, noise, aug.flags["kernel_size"], aug.flags["sigma"], aug.flags["alpha"], False
        )
        self.assert_close(
            corners_moved[..., 1].amin() + 0.5, torch.tensor(4.0, device=device, dtype=dtype), atol=1e-4, rtol=0
        )

    def test_boxes_are_clipped_to_the_image_4420(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            pytest.skip("pins a value tighter than the resolution of a half dtype")
        aug = RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), alpha=(1.0, 1.0), p=1.0)
        noise = torch.zeros(1, 2, 16, 16, device=device, dtype=dtype)
        noise[:, 0] = -3 / 8  # D_x = -3 px: content moves 3 px to the right
        params = {"noise": noise, "batch_prob": torch.ones(1, device=device, dtype=dtype)}
        box = Boxes.from_tensor(torch.tensor([[[10.0, 2.0, 15.0, 6.0]]], device=device, dtype=dtype))
        moved = aug.transform_boxes(box, params, aug.flags).to_tensor("xyxy")
        self.assert_close(
            moved, torch.tensor([[[13.0, 2.0, 16.0, 6.0]]], device=device, dtype=dtype), atol=1e-4, rtol=0
        )

    def test_same_on_batch_moves_every_sample_alike_4420(self, device, dtype):
        aug = RandomElasticTransform(
            kernel_size=(15, 15), sigma=(3.0, 3.0), alpha=(3.0, 3.0), same_on_batch=True, p=1.0
        )
        params = aug.forward_parameters((3, 1, 32, 32))
        keypoints = torch.tensor([[[8.5, 9.5], [20.0, 22.5]]], device=device, dtype=dtype).expand(3, -1, -1).clone()
        boxes = torch.tensor([[[6.0, 5.0, 20.0, 18.0]]], device=device, dtype=dtype).expand(3, -1, -1).clone()
        moved_keypoints = aug.transform_keypoints(Keypoints(keypoints), params, aug.flags).data
        moved_boxes = aug.transform_boxes(Boxes.from_tensor(boxes), params, aug.flags).data
        self.assert_close(moved_keypoints[0], moved_keypoints[1])
        self.assert_close(moved_keypoints[0], moved_keypoints[2])
        self.assert_close(moved_boxes[0], moved_boxes[2])
        assert (moved_keypoints - keypoints).abs().max() > 0.1
        assert (moved_boxes - Boxes.from_tensor(boxes).data).abs().max() > 0.1

    @pytest.mark.parametrize("batch_prob", [[False, True], [False, False], [True, True]])
    def test_p0_and_mixed_gates_keep_skipped_coordinates_4420(self, batch_prob, device, dtype):
        torch.manual_seed(0)
        keys = ["input", "keypoints", "bbox_xyxy"]
        aug = AugmentationSequential(RandomElasticTransform(sigma=(2, 2), alpha=(2, 2)), data_keys=keys)
        image = torch.rand(2, 3, 24, 24, dtype=dtype, device=device)
        keypoints = torch.tensor([[[5.5, 6.5]], [[14.0, 9.0]]], device=device, dtype=dtype)
        boxes = torch.tensor([[[3.0, 4.0, 15.0, 12.0]], [[6.0, 5.0, 20.0, 18.0]]], device=device, dtype=dtype)
        to_apply = torch.tensor(batch_prob, device=device)
        with patch.object(aug[0], "__batch_prob_generator__", return_value=to_apply):
            _, out_keypoints, out_boxes = aug(image, keypoints, boxes)
        # The reference moves every row through the same noise; only the gate differs.
        full = AugmentationSequential(RandomElasticTransform(sigma=(2, 2), alpha=(2, 2), p=1.0), data_keys=keys)
        params = aug._params
        _, all_keypoints, all_boxes = full(image, keypoints, boxes, params=params)
        for row in range(2):
            expected_keypoints = all_keypoints[row] if batch_prob[row] else keypoints[row]
            expected_boxes = all_boxes[row] if batch_prob[row] else boxes[row]
            self.assert_close(out_keypoints[row], expected_keypoints, rtol=0, atol=0)
            self.assert_close(out_boxes[row], expected_boxes, rtol=0, atol=0)
        if any(batch_prob):
            assert (out_keypoints - keypoints).abs().max() > 0.01
        else:
            self.assert_close(out_keypoints, keypoints, rtol=0, atol=0)
            self.assert_close(out_boxes, boxes, rtol=0, atol=0)

    def test_box_moved_outside_the_image_is_removed_4420(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            pytest.skip("pins a value tighter than the resolution of a half dtype")
        aug = RandomElasticTransform(kernel_size=(1, 1), sigma=(1.0, 1.0), alpha=(1.0, 1.0), p=1.0)
        noise = torch.zeros(1, 2, 16, 16, device=device, dtype=dtype)
        noise[:, 0] = 6 / 8  # D_x = +6 px: content moves 6 px to the left
        params = {"noise": noise, "batch_prob": torch.ones(1, device=device, dtype=dtype)}
        boxes = Boxes.from_tensor(
            torch.tensor([[[1.0, 4.0, 4.0, 8.0], [8.0, 4.0, 12.0, 8.0]]], device=device, dtype=dtype)
        )
        moved = aug.transform_boxes(boxes, params, aug.flags)
        expected = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [2.0, 4.0, 6.0, 8.0]]], device=device, dtype=dtype)
        self.assert_close(moved.to_tensor("xyxy"), expected, rtol=0, atol=1e-4)
        assert moved._valid.tolist() == [[False, True]]
        # A later rotation cannot give the removed box an area.
        seq = AugmentationSequential(aug, RandomRotation((45.0, 45.0), p=1.0), data_keys=["input", "bbox_xywh"])
        image = torch.rand(1, 1, 16, 16, device=device, dtype=dtype)
        seq_params = seq.forward_parameters(image.shape)
        seq_params[0].data["noise"] = noise
        xywh = torch.tensor([[[1.0, 4.0, 3.0, 4.0], [8.0, 4.0, 4.0, 4.0]]], device=device, dtype=dtype)
        _, rotated = seq(image, xywh, params=seq_params)
        self.assert_close(rotated[0, 0], torch.zeros(4, device=device, dtype=dtype), rtol=0, atol=0)
        assert rotated[0, 1].abs().max() > 0
        # Under the bare bbox_xyxy key the box stays on the border, half a pixel before the first centre, and valid.
        bare = AugmentationSequential(aug, data_keys=["input", "bbox_xyxy"])
        bare_params = bare.forward_parameters(image.shape)
        bare_params[0].data["noise"] = noise
        box = torch.tensor([[[1.0, 4.0, 4.0, 8.0]]], device=device, dtype=dtype)
        _, kept = bare(image, box, params=bare_params)
        expected = torch.tensor([[[-0.5, 4.0, -0.5, 8.0]]], device=device, dtype=dtype)
        self.assert_close(kept, expected, rtol=0, atol=1e-4)

    @pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
    def test_half_precision_boxes_follow_the_float32_solve_4420(self, half, device):
        # A half pixel offset is lost above 128 in bfloat16: only the result may round.
        torch.manual_seed(1)
        aug = RandomElasticTransform(p=1.0)
        params = aug.forward_parameters((1, 1, 256, 256))
        xyxy = torch.tensor([[[33.0, 60.0, 190.0, 200.0], [129.0, 130.0, 221.0, 211.0]]], device=device)
        expected = aug.transform_boxes(Boxes.from_tensor(xyxy), params, aug.flags)
        actual = aug.transform_boxes(Boxes.from_tensor(xyxy.to(half)), params, aug.flags)
        self.assert_close(actual.data, expected.data.to(half), rtol=0, atol=0)

    def test_float16_boxes_in_a_bfloat16_autocast_region_4420(self, device):
        skip_unsupported_autocast(device, "bfloat16")
        torch.manual_seed(3)
        aug = RandomElasticTransform(kernel_size=(15, 15), sigma=(3.0, 3.0), alpha=(3.0, 3.0), p=1.0)
        params = aug.forward_parameters((2, 1, 32, 32))
        xyxy = torch.tensor([[[4.0, 5.0, 20.0, 18.0]], [[10.0, 8.0, 28.0, 26.0]]], device=device)
        expected = aug.transform_boxes(Boxes.from_tensor(xyxy), params, aug.flags)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = aug.transform_boxes(Boxes.from_tensor(xyxy.half()), params, aug.flags)
        assert actual.data.dtype == torch.float16
        self.assert_close(actual.data.float(), expected.data.half().float(), rtol=0, atol=0.05)

    def test_p0_keeps_the_coordinates_4420(self, device, dtype):
        aug = AugmentationSequential(RandomElasticTransform(p=0.0), data_keys=["input", "keypoints", "bbox_xyxy"])
        image = torch.rand(2, 3, 24, 24, dtype=dtype, device=device)
        keypoints = torch.tensor([[[5.5, 6.5]], [[14.0, 9.0]]], device=device, dtype=dtype)
        boxes = torch.tensor([[[3.0, 4.0, 15.0, 12.0]], [[6.0, 5.0, 20.0, 18.0]]], device=device, dtype=dtype)
        _, out_keypoints, out_boxes = aug(image, keypoints, boxes)
        self.assert_close(out_keypoints, keypoints, rtol=0, atol=0)
        self.assert_close(out_boxes, boxes, rtol=0, atol=0)


class TestRandomBoxBlur(BaseTester):
    @pytest.mark.parametrize("normalized", [True, False])
    def test_normalized_selects_the_separable_path(self, normalized, device, dtype):
        from kornia.filters import box_blur

        torch.manual_seed(0)
        img = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        out = RandomBoxBlur((3, 3), normalized=normalized, p=1.0)(img.clone())

        expected = box_blur(img, (3, 3), border_type="reflect", separable=normalized)
        torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("normalized", [True, False])
    def test_output_is_the_window_mean_for_either_setting(self, normalized, device, dtype):
        torch.manual_seed(0)
        img = torch.rand(1, 1, 6, 8, device=device, dtype=dtype)
        out = RandomBoxBlur((3, 3), normalized=normalized, p=1.0)(img.clone())

        self.assert_close(out[0, 0, 2, 2], img[0, 0, 1:4, 1:4].mean())

    @pytest.mark.parametrize("border_type", ["circular", "CIRCULAR", 3, "BorderType.CIRCULAR"])
    def test_border_type_accepts_the_spellings_of_the_other_blurs_4590(self, border_type, device, dtype):
        from kornia.constants import BorderType
        from kornia.filters import box_blur

        if border_type == "BorderType.CIRCULAR":
            border_type = BorderType.CIRCULAR
        torch.manual_seed(0)
        img = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        out = RandomBoxBlur((3, 3), border_type=border_type, p=1.0)(img.clone())

        expected = box_blur(img, (3, 3), border_type="circular", separable=True)
        torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)

    def test_unknown_border_type_is_rejected_at_construction_4590(self):
        with pytest.raises(KeyError):
            RandomBoxBlur((3, 3), border_type="bogus")

    @pytest.mark.parametrize("border_type", ["circular", 3, "BorderType.CIRCULAR"])
    def test_per_call_border_type_override_is_honoured_4590(self, border_type, device, dtype):
        from kornia.constants import BorderType
        from kornia.filters import box_blur

        if border_type == "BorderType.CIRCULAR":
            border_type = BorderType.CIRCULAR
        torch.manual_seed(0)
        img = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        # forward(**kwargs) puts the raw override into `flags`, bypassing __init__'s normalization
        out = RandomBoxBlur((3, 3), p=1.0)(img.clone(), border_type=border_type)

        expected = box_blur(img, (3, 3), border_type="circular", separable=True)
        torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)


class TestPadTo(BaseTester):
    def test_smoke(self, device, dtype):
        img = torch.rand(1, 1, 2, 2, device=device, dtype=dtype)
        aug = PadTo(size=(4, 5))
        out = aug(img)
        assert out.shape == (1, 1, 4, 5)
        self.assert_close(aug.inverse(out), img)

    def test_crop_if_exceeds_true_crops_larger_input(self, device, dtype):
        img = torch.rand(1, 1, 6, 6, device=device, dtype=dtype)
        aug = PadTo(size=(4, 5), crop_if_exceeds=True)
        out = aug(img)
        assert out.shape == (1, 1, 4, 5)
        self.assert_close(out, img[..., :4, :5])

    def test_crop_if_exceeds_false_keeps_larger_input_unchanged(self, device, dtype):
        img = torch.rand(1, 1, 6, 6, device=device, dtype=dtype)
        aug = PadTo(size=(4, 5), crop_if_exceeds=False)
        out = aug(img)
        assert out.shape == (1, 1, 6, 6)
        self.assert_close(out, img)
        self.assert_close(aug.inverse(out), img)

    def test_crop_if_exceeds_false_mixed_dims(self, device, dtype):
        # height (6) exceeds target (4); width (2) is below target (5)
        img = torch.rand(1, 1, 6, 2, device=device, dtype=dtype)
        aug = PadTo(size=(4, 5), crop_if_exceeds=False)
        out = aug(img)
        assert out.shape == (1, 1, 6, 5)
        # the exceeding height dimension is left untouched, and the original
        # content is preserved with zeros padded onto the short width dimension
        self.assert_close(out[..., :2], img)
        self.assert_close(out[..., 2:], torch.zeros(1, 1, 6, 3, device=device, dtype=dtype))
        self.assert_close(aug.inverse(out), img)

    def test_default_crops_larger_input(self, device, dtype):
        img = torch.rand(1, 1, 6, 6, device=device, dtype=dtype)
        out = PadTo(size=(4, 5))(img)
        assert out.shape == (1, 1, 4, 5)
        self.assert_close(out, img[..., :4, :5])

    def test_flags_without_crop_if_exceeds_keep_cropping(self, device, dtype):
        # A PadTo pickled before ``crop_if_exceeds`` existed unpickles with no such key in ``flags``.
        aug = PadTo(size=(4, 5), crop_if_exceeds=False)
        del aug.flags["crop_if_exceeds"]
        img = torch.rand(1, 1, 6, 6, device=device, dtype=dtype)
        self.assert_close(aug(img), img[..., :4, :5])

    @pytest.mark.parametrize("crop_if_exceeds", [True, False])
    def test_dynamo(self, device, dtype, torch_optimizer, crop_if_exceeds):
        # The input is taller and narrower than the target: one call crops (or keeps) the height and pads the width.
        img = torch.rand(2, 3, 6, 2, device=device, dtype=dtype)
        aug = PadTo(size=(4, 5), crop_if_exceeds=crop_if_exceeds)
        compiled = torch_optimizer(aug, fullgraph=True)
        self.assert_close(compiled(img), aug(img))


class TestResize:
    def test_smoke(self, device, dtype):
        img = torch.rand(1, 1, 4, 6, device=device, dtype=dtype)
        aug = Resize(size=(4, 5))
        out = aug(img)
        assert out.shape == (1, 1, 4, 5)
        assert aug.inverse(out).shape == (1, 1, 4, 6)

    def test_dynamo(self, device, dtype):
        # A tuple output size resizes the whole batch in one call and the transform matrix is
        # built without a data-dependent branch, so Resize is fullgraph-safe and matches eager.
        img = torch.rand(3, 3, 20, 24, device=device, dtype=dtype)
        aug = Resize(size=(16, 16))
        torch._dynamo.reset()
        compiled = torch.compile(aug, fullgraph=True)
        torch.testing.assert_close(aug(img), compiled(img), rtol=1e-4, atol=1e-4)

    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize(
        "make",
        [lambda: Resize(8), lambda: LongestMaxSize(8), lambda: SmallestMaxSize(8)],
        ids=["Resize", "LongestMaxSize", "SmallestMaxSize"],
    )
    def test_int_size_traces_in_one_graph_like_eager_5037(self, make, device, dtype):
        # An int size takes its output size from the input shape under any capture, not only under export (#5037):
        # the sampled ``output_size`` tensor is a host read, which a fullgraph trace cannot make.
        from torch._dynamo.testing import CompileCounter

        img = torch.rand(2, 3, 10, 16, generator=torch.Generator().manual_seed(0)).to(device, dtype)
        aug = make()
        counter = CompileCounter()
        torch._dynamo.reset()
        traced = torch.compile(aug, backend=counter, fullgraph=True)
        torch.testing.assert_close(traced(img), aug(img), rtol=0, atol=0)
        assert counter.frame_count == 1

    @pytest.mark.parametrize(
        "size, src_size",
        [((1, 4), (6, 7)), ((4, 1), (6, 7)), ((1, 1), (6, 7)), ((4, 8), (1, 8)), ((5, 3), (6, 7))],
        ids=["one_row_out", "one_col_out", "one_pixel_out", "one_row_in", "no_one_pixel_axis"],
    )
    def test_convention_one_pixel_axis_matrix_follows_corner_aligned_output_6644(self, size, src_size, device, dtype):
        # The default align_corners=True has no scale along a one-pixel axis, and the solved matrix was NaN (#6644).
        # F.interpolate samples the first pixel there, so that axis is a translation onto output pixel 0.
        h, w = src_size
        ys, xs = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype), torch.arange(w, device=device, dtype=dtype), indexing="ij"
        )
        # Bilinear interpolation of a linear ramp is exact: each output pixel holds the source (x, y) it sampled.
        img = torch.stack((xs, ys))[None]
        aug = Resize(size)
        out = aug(img)
        matrix = aug.transform_matrix
        assert torch.isfinite(matrix).all()
        inverse = aug.inverse(out)
        assert inverse.shape == img.shape
        assert torch.isfinite(inverse).all()

        tol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        sampled = out[0].flatten(1).T  # (N, 2) source (x, y) of every output pixel
        out_ys, out_xs = torch.meshgrid(
            torch.arange(size[0], device=device, dtype=dtype),
            torch.arange(size[1], device=device, dtype=dtype),
            indexing="ij",
        )
        # A one-pixel source axis is repeated along the output; the matrix sends that pixel to output index 0.
        expected = torch.stack((out_xs * (w > 1), out_ys * (h > 1)), -1).flatten(0, 1)
        mapped = kornia.geometry.transform_points(matrix, sampled[None])[0]
        torch.testing.assert_close(mapped, expected, rtol=tol, atol=tol)
        # Keypoints and box corners mapped through the matrix come back through its inverse.
        # MPS has no float64, so the reference inverse is built on the CPU.
        inv = torch.linalg.inv(matrix.cpu().double()).to(device, dtype)
        back = kornia.geometry.transform_points(inv, mapped[None])[0]
        torch.testing.assert_close(back, sampled, rtol=tol, atol=tol)

    def test_inverse_one_row_output_restores_its_source_row_6644(self, device, dtype):
        # The one-pixel output row goes back to source row 0, which it sampled; the other rows are padding.
        img = torch.rand(1, 2, 6, 7, device=device, dtype=dtype) + 1
        aug = Resize((1, 7))
        inverse = aug.inverse(aug(img))
        torch.testing.assert_close(inverse[..., 0, :], img[..., 0, :])
        assert (inverse[..., 1:, :] == 0).all()

    @pytest.mark.parametrize("align_corners", [True, False])
    def test_matrix_unchanged_without_one_pixel_axis_6644(self, align_corners, device, dtype):
        aug = Resize((100, 37), align_corners=align_corners)
        aug(torch.rand(2, 1, 6, 7, device=device, dtype=dtype))
        src, dst = aug._params["src"], aug._params["dst"]
        if align_corners:
            expected = kornia.geometry.get_perspective_transform(src, dst)
        else:
            expected = kornia.geometry.transform._crop._half_pixel_resize_transform(src.to(dtype), dst.to(dtype))
        assert torch.equal(aug.transform_matrix, expected.to(device, dtype).expand(2, -1, -1))

    def test_align_corners_false_one_pixel_axis_unchanged_6644(self, device, dtype):
        # The half-pixel matrix was already finite for one-pixel axes: x' = (x + 0.5) * W'/W - 0.5, likewise for y.
        aug = Resize((1, 4), align_corners=False)
        out = aug(torch.rand(1, 1, 6, 7, device=device, dtype=dtype))
        sx, sy = 4 / 7, 1 / 6
        expected = torch.tensor([[[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]]])
        torch.testing.assert_close(aug.transform_matrix, expected.to(device, dtype))
        assert torch.isfinite(aug.inverse(out)).all()

    def test_inverse_bilinear_align_corners_false_preserves_constant_image(self, device, dtype):
        input = torch.ones(1, 1, 4, 4, device=device, dtype=dtype)

        op = Resize((2, 2), align_corners=False)
        resized = op(input)
        restored = op.inverse(resized)

        torch.testing.assert_close(restored, torch.ones_like(input))

    def test_inverse_bilinear_align_corners_false_matches_interpolate(self, device, dtype):
        input = torch.arange(35, device=device, dtype=dtype).reshape(1, 1, 5, 7)

        op = Resize((3, 4), align_corners=False)
        resized = op(input)
        restored = op.inverse(resized)

        expected = torch.nn.functional.interpolate(
            resized,
            size=(5, 7),
            mode="bilinear",
            align_corners=False,
        )
        torch.testing.assert_close(restored, expected)

    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize(
        "src_size, dst_size", [((4, 4), (2, 2)), ((1, 4), (1, 2))], ids=["4x4_to_2x2", "1x4_to_1x2"]
    )
    def test_inverse_bicubic_preserves_constant_image_7111(self, align_corners, src_size, dst_size, device, dtype):
        img = torch.ones(1, 1, *src_size, device=device, dtype=dtype)
        op = Resize(dst_size, resample="bicubic", align_corners=align_corners)
        small = op(img)
        restored = op.inverse(small)
        torch.testing.assert_close(restored, torch.ones_like(img))

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_inverse_bicubic_matches_interpolate_7111(self, align_corners, device, dtype):
        img = torch.arange(35, device=device, dtype=dtype).reshape(1, 1, 5, 7)
        op = Resize((3, 4), resample="bicubic", align_corners=align_corners)
        small = op(img)
        restored = op.inverse(small)
        expected = torch.nn.functional.interpolate(small, size=(5, 7), mode="bicubic", align_corners=align_corners)
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("align_corners", [False, True])
    def test_inverse_bicubic_large_smooth_matches_interpolate_7111(self, align_corners, device, dtype):
        # Avoids matrix rounding in float16/bfloat16 (0.018 / 0.29 on main for 224->96->224).
        y = torch.linspace(0, 1, 224, device=device, dtype=dtype)[:, None]
        x = torch.linspace(0, 1, 224, device=device, dtype=dtype)[None, :]
        img = (0.5 * (y + x))[None, None]
        op = Resize((96, 96), resample="bicubic", align_corners=align_corners)
        small = op(img)
        restored = op.inverse(small)
        expected = torch.nn.functional.interpolate(small, size=(224, 224), mode="bicubic", align_corners=align_corners)
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "src_size, dst_size, axis",
        [((6, 7), (1, 7), -2), ((6, 7), (1, 4), -2), ((6, 7), (4, 1), -1)],
        ids=["one_row_same_w", "one_row_scaled_w", "one_col_scaled_h"],
    )
    def test_inverse_bicubic_one_pixel_axis_preserves_6655_7111(self, src_size, dst_size, axis, device, dtype):
        img = torch.ones(1, 2, *src_size, device=device, dtype=dtype)
        op = Resize(dst_size, resample="bicubic", align_corners=True)
        restored = op.inverse(op(img))
        if axis == -2:
            torch.testing.assert_close(restored[..., 0, :], torch.ones_like(restored[..., 0, :]))
            assert (restored[..., 1:, :] == 0).all()
        else:
            torch.testing.assert_close(restored[..., :, 0], torch.ones_like(restored[..., :, 0]))
            assert (restored[..., :, 1:] == 0).all()


class TestSmallestMaxSize:
    def test_smoke(self, device, dtype):
        img_A = torch.rand(1, 1, 4, 6, device=device, dtype=dtype)
        img_B = torch.rand(1, 1, 9, 6, device=device, dtype=dtype)
        aug = SmallestMaxSize(max_size=2)

        assert aug(img_A).shape == (1, 1, 2, 3)
        assert aug(img_B).shape == (1, 1, 3, 2)

        aug = SmallestMaxSize(max_size=2)
        assert aug(img_B).shape == (1, 1, 3, 2)
        assert aug(img_A).shape == (1, 1, 2, 3)


class TestLongestMaxSize:
    def test_smoke(self, device, dtype):
        img_A = torch.rand(1, 1, 4, 6, device=device, dtype=dtype)
        img_B = torch.rand(1, 1, 8, 6, device=device, dtype=dtype)
        aug = LongestMaxSize(max_size=3)

        assert aug(img_A).shape == (1, 1, 2, 3)
        assert aug(img_B).shape == (1, 1, 3, 2)

        aug = LongestMaxSize(max_size=3)
        assert aug(img_B).shape == (1, 1, 3, 2)
        assert aug(img_A).shape == (1, 1, 2, 3)


class TestRandomPosterize:
    def test_smoke(self, device, dtype):
        img = torch.rand(1, 1, 4, 5, device=device, dtype=dtype)
        aug = RandomPosterize(bits=6, p=1.0).to(device, dtype)
        out = aug(img)
        assert out.shape == (1, 1, 4, 5)


class TestRandomPlasma:
    @pytest.mark.parametrize(
        "augmentation_cls",
        [
            RandomPlasmaBrightness,
            RandomPlasmaContrast,
            RandomPlasmaShadow,
        ],
    )
    @pytest.mark.parametrize("spatial_shape", [(8, 8), (5, 9)])
    def test_same_on_batch_reuses_plasma_map_4570(self, augmentation_cls, device, dtype, spatial_shape):
        torch.manual_seed(4570)
        image = torch.full((4, 3, *spatial_shape), 0.3, device=device, dtype=dtype)
        aug = augmentation_cls(roughness=(0.2, 0.8), same_on_batch=True, p=1.0).to(device, dtype)
        output = aug(image)
        plasma = aug._params["plasma"]
        expected_channels = 1 if augmentation_cls is RandomPlasmaShadow else 3
        assert plasma.shape == (4, expected_channels, *spatial_shape)
        assert plasma.device == image.device
        assert plasma.dtype == image.dtype
        assert torch.isfinite(plasma).all(), "plasma-same-on-batch: nonfinite map"
        assert torch.equal(plasma, plasma[:1].expand_as(plasma)), "plasma-same-on-batch: map differs across batch"
        assert torch.isfinite(output).all(), "plasma-same-on-batch: nonfinite output"
        assert torch.equal(output, output[:1].expand_as(output)), "plasma-same-on-batch: output differs across batch"
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == image.dtype

    @pytest.mark.parametrize(
        "augmentation_cls",
        [
            RandomPlasmaBrightness,
            RandomPlasmaContrast,
            RandomPlasmaShadow,
        ],
    )
    def test_different_on_batch_keeps_independent_maps_4570(self, augmentation_cls, device, dtype):
        torch.manual_seed(4570)
        image = torch.full((4, 3, 8, 8), 0.3, device=device, dtype=dtype)
        aug = augmentation_cls(roughness=(0.2, 0.8), same_on_batch=False, p=1.0).to(device, dtype)
        output = aug(image)
        plasma = aug._params["plasma"]
        assert plasma.shape[0] == image.shape[0]
        assert torch.max(torch.abs(plasma[0] - plasma[1:])).item() > 0, "plasma-independent: maps unexpectedly equal"
        assert torch.isfinite(output).all(), "plasma-independent: nonfinite output"

    @pytest.mark.parametrize(
        "augmentation_cls",
        [
            RandomPlasmaBrightness,
            RandomPlasmaContrast,
            RandomPlasmaShadow,
        ],
    )
    def test_same_on_batch_params_replay_4570(self, augmentation_cls, device, dtype):
        torch.manual_seed(4570)
        image = torch.full((4, 3, 8, 8), 0.3, device=device, dtype=dtype)
        aug = augmentation_cls(roughness=(0.2, 0.8), same_on_batch=True, p=1.0).to(device, dtype)
        output = aug(image)
        params = {key: value.clone() for key, value in aug._params.items()}
        torch.manual_seed(123)
        replayed = aug(image, params=params)
        assert torch.equal(output, replayed), "plasma-replay: output changed with saved parameters"
        assert torch.equal(params["plasma"], aug._params["plasma"]), "plasma-replay: saved map changed"
        assert params["forward_input_shape"].tolist() == list(image.shape), (
            "plasma-replay: input shape metadata changed"
        )

    @pytest.mark.parametrize(
        "augmentation_cls",
        [
            RandomPlasmaBrightness,
            RandomPlasmaContrast,
            RandomPlasmaShadow,
        ],
    )
    def test_same_on_batch_unbatched_keepdim_4570(self, augmentation_cls, device, dtype):
        image = torch.full((3, 8, 8), 0.3, device=device, dtype=dtype)
        aug = augmentation_cls(roughness=(0.2, 0.8), same_on_batch=True, p=1.0, keepdim=True).to(device, dtype)
        output = aug(image)
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == image.dtype

    @pytest.mark.parametrize(
        "augmentation_cls",
        [
            RandomPlasmaBrightness,
            RandomPlasmaContrast,
            RandomPlasmaShadow,
        ],
    )
    def test_same_on_batch_single_batch_map_4570(self, augmentation_cls, device, dtype):
        torch.manual_seed(4570)
        image = torch.full((1, 3, 5, 9), 0.3, device=device, dtype=dtype)
        aug = augmentation_cls(roughness=(0.2, 0.8), same_on_batch=True, p=1.0).to(device, dtype)
        output = aug(image)
        plasma = aug._params["plasma"]
        expected_channels = 1 if augmentation_cls is RandomPlasmaShadow else 3
        assert plasma.shape == (1, expected_channels, 5, 9)
        assert plasma.device == image.device
        assert plasma.dtype == image.dtype
        assert torch.isfinite(plasma).all(), "plasma-single-batch: nonfinite map"
        assert torch.isfinite(output).all(), "plasma-single-batch: nonfinite output"
        assert output.shape == image.shape
        assert output.device == image.device
        assert output.dtype == image.dtype
        params = {key: value.clone() for key, value in aug._params.items()}
        torch.manual_seed(123)
        assert torch.equal(output, aug(image, params=params)), "plasma-single-batch: replay mismatch"

    @pytest.mark.parametrize(
        "augmentation_cls",
        [
            RandomPlasmaBrightness,
            RandomPlasmaContrast,
            RandomPlasmaShadow,
        ],
    )
    def test_params_replay_4445(self, augmentation_cls, device, dtype):
        torch.manual_seed(0)

        input = torch.rand(2, 3, 6, 8, device=device, dtype=dtype)
        aug = augmentation_cls(p=1.0).to(device)

        output = aug(input)
        params = aug._params

        torch.manual_seed(123)
        replayed = aug(input, params=params)

        assert torch.equal(output, replayed)


class TestPlanckianJitter(BaseTester):
    def _get_expected_output_blackbody(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.7350, 1.0000, 0.1311, 0.1955],
                        [0.4553, 0.9391, 0.7258, 1.0000],
                        [0.6748, 0.9364, 0.5167, 0.5949],
                        [0.0330, 0.2501, 0.4353, 0.7679],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.0691, 0.1059, 0.0592, 0.0124],
                        [0.0817, 0.3650, 0.2839, 0.2914],
                        [0.2066, 0.0957, 0.2295, 0.0130],
                        [0.0545, 0.0951, 0.3202, 0.3114],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def _get_expected_output_cied(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.6058, 0.9377, 0.1080, 0.1611],
                        [0.3752, 0.7740, 0.5982, 1.0000],
                        [0.5561, 0.7718, 0.4259, 0.4903],
                        [0.0272, 0.2062, 0.3587, 0.6329],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.1149, 0.1762, 0.0984, 0.0207],
                        [0.1359, 0.6072, 0.4722, 0.4848],
                        [0.3437, 0.1592, 0.3818, 0.0217],
                        [0.0906, 0.1582, 0.5326, 0.5180],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def _get_expected_output_batch(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.7350, 1.0000, 0.1311, 0.1955],
                        [0.4553, 0.9391, 0.7258, 1.0000],
                        [0.6748, 0.9364, 0.5167, 0.5949],
                        [0.0330, 0.2501, 0.4353, 0.7679],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.0691, 0.1059, 0.0592, 0.0124],
                        [0.0817, 0.3650, 0.2839, 0.2914],
                        [0.2066, 0.0957, 0.2295, 0.0130],
                        [0.0545, 0.0951, 0.3202, 0.3114],
                    ],
                ],
                [
                    [
                        [0.4963, 0.7682, 0.0885, 0.1320],
                        [0.3074, 0.6341, 0.4901, 0.8964],
                        [0.4556, 0.6323, 0.3489, 0.4017],
                        [0.0223, 0.1689, 0.2939, 0.5185],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.1759, 0.2698, 0.1507, 0.0317],
                        [0.2081, 0.9298, 0.7231, 0.7423],
                        [0.5263, 0.2437, 0.5846, 0.0332],
                        [0.1387, 0.2422, 0.8155, 0.7932],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def _get_expected_output_same_on_batch(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.3736, 0.5783, 0.0666, 0.0994],
                        [0.2314, 0.4774, 0.3690, 0.6749],
                        [0.3430, 0.4760, 0.2627, 0.3024],
                        [0.0168, 0.1272, 0.2213, 0.3904],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.2621, 0.4020, 0.2245, 0.0472],
                        [0.3101, 1.0000, 1.0000, 1.0000],
                        [0.7842, 0.3631, 0.8711, 0.0495],
                        [0.2067, 0.3609, 1.0000, 1.0000],
                    ],
                ],
                [
                    [
                        [0.3736, 0.5783, 0.0666, 0.0994],
                        [0.2314, 0.4774, 0.3690, 0.6749],
                        [0.3430, 0.4760, 0.2627, 0.3024],
                        [0.0168, 0.1272, 0.2213, 0.3904],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.2621, 0.4020, 0.2245, 0.0472],
                        [0.3101, 1.0000, 1.0000, 1.0000],
                        [0.7842, 0.3631, 0.8711, 0.0495],
                        [0.2067, 0.3609, 1.0000, 1.0000],
                    ],
                ],
            ],
            device=device,
            dtype=dtype,
        )

    def _get_input(self, device, dtype):
        return torch.tensor(
            [
                [
                    [
                        [0.4963, 0.7682, 0.0885, 0.1320],
                        [0.3074, 0.6341, 0.4901, 0.8964],
                        [0.4556, 0.6323, 0.3489, 0.4017],
                        [0.0223, 0.1689, 0.2939, 0.5185],
                    ],
                    [
                        [0.6977, 0.8000, 0.1610, 0.2823],
                        [0.6816, 0.9152, 0.3971, 0.8742],
                        [0.4194, 0.5529, 0.9527, 0.0362],
                        [0.1852, 0.3734, 0.3051, 0.9320],
                    ],
                    [
                        [0.1759, 0.2698, 0.1507, 0.0317],
                        [0.2081, 0.9298, 0.7231, 0.7423],
                        [0.5263, 0.2437, 0.5846, 0.0332],
                        [0.1387, 0.2422, 0.8155, 0.7932],
                    ],
                ]
            ],
            device=device,
            dtype=dtype,
        )

    def test_planckian_jitter_blackbody(self, device, dtype):
        torch.manual_seed(0)
        f = RandomPlanckianJitter(select_from=1)
        input = self._get_input(device, dtype)
        expected = self._get_expected_output_blackbody(device, dtype)
        self.assert_close(f(input), expected, low_tolerance=True)

    def test_planckian_jitter_cied(self, device, dtype):
        torch.manual_seed(0)
        f = RandomPlanckianJitter(mode="CIED", select_from=1)
        input = self._get_input(device, dtype)
        expected = self._get_expected_output_cied(device, dtype)
        self.assert_close(f(input), expected, low_tolerance=True)

    def test_planckian_jitter_batch(self, device, dtype):
        torch.manual_seed(0)
        input = self._get_input(device, dtype).repeat(2, 1, 1, 1)

        select_from = [1, 2, 24]
        f = RandomPlanckianJitter(select_from=select_from)
        expected = self._get_expected_output_batch(device, dtype)
        self.assert_close(f(input), expected, low_tolerance=True)

    def test_planckian_jitter_same_on_batch(self, device, dtype):
        torch.manual_seed(0)
        input = self._get_input(device, dtype).repeat(2, 1, 1, 1)

        select_from = [1, 2, 24, 3, 4, 5]
        f = RandomPlanckianJitter(select_from=select_from, same_on_batch=True, p=1.0)
        expected = self._get_expected_output_same_on_batch(device, dtype)
        self.assert_close(f(input), expected, low_tolerance=True)

    def test_planckian_jitter_preserves_dtype_4574(self, device, dtype):
        input = torch.rand(2, 3, 4, 4, device=device, dtype=dtype)
        output = RandomPlanckianJitter(p=1.0)(input)

        assert output.dtype == input.dtype
        assert output.device == input.device

    # The half dtypes are named rather than taken from the fixture so the preservation is
    # exercised on the default float32 leg too, not only on the two half-precision jobs.
    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["half_dtype"] is torch.bfloat16),
        reason="bfloat16 support on MPS is incomplete",
    )
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_planckian_jitter_preserves_half_dtype_on_any_leg_4574(self, device, half_dtype):
        input = torch.rand(2, 3, 4, 4, device=device, dtype=half_dtype)
        output = RandomPlanckianJitter(p=1.0)(input)

        assert output.dtype == half_dtype
        assert output.device == input.device


class TestRandomRGBShift(BaseTester):
    def test_smoke(self, device, dtype):
        img = torch.rand(2, 3, 4, 5, device=device, dtype=dtype)
        aug = RandomRGBShift(p=1.0).to(device)
        out = aug(img)
        assert out.shape == (2, 3, 4, 5)

    @pytest.mark.applies_to(
        devices=("cpu",), reason="Random parameters are device-dependent; expected values were computed on CPU"
    )
    def test_random_rgb_shift(self, device, dtype):
        torch.manual_seed(0)
        input = torch.tensor(
            [
                [[[0.2, 0.0]], [[0.3, 0.5]], [[0.4, 0.7]]],
                [[[0.2, 0.7]], [[0.0, 0.8]], [[0.2, 0.3]]],
            ],
            device=device,
            dtype=dtype,
        )

        f = RandomRGBShift(p=1.0).to(device)
        expected = torch.tensor(
            [
                [[[0.19626, 0.00000]], [[0.00000, 0.08848]], [[0.20742, 0.50742]]],
                [[[0.46822, 0.96822]], [[0.00000, 0.43203]], [[0.33408, 0.43408]]],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(f(input), expected, **float32_literal_tolerance(dtype))

    @pytest.mark.applies_to(
        devices=("cpu",), reason="Random parameters are device-dependent; expected values were computed on CPU"
    )
    def test_random_rgb_shift_same_batch(self, device, dtype):
        torch.manual_seed(0)
        input = torch.tensor(
            [
                [[[0.2, 0.0]], [[0.3, 0.5]], [[0.4, 0.7]]],
                [[[0.2, 0.7]], [[0.0, 0.8]], [[0.2, 0.3]]],
            ],
            device=device,
            dtype=dtype,
        )

        f = RandomRGBShift(p=1.0, same_on_batch=True).to(device)
        expected = torch.tensor(
            [
                [[[0.19626, 0.00000]], [[0.56822, 0.76822]], [[0.00000, 0.28848]]],
                [[[0.19626, 0.69626]], [[0.26822, 1.00000]], [[0.00000, 0.00000]]],
            ],
            device=device,
            dtype=dtype,
        )
        self.assert_close(f(input), expected, **float32_literal_tolerance(dtype))


class TestRandomTranslate(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    def test_smoke_no_transform(self, device):
        x_data = torch.rand(1, 2, 8, 9).to(device)
        aug = kornia.augmentation.RandomTranslate((0.5, 0.5))
        out = aug(x_data)
        assert out.shape == x_data.shape
        assert aug.inverse(out).shape == x_data.shape
        assert aug.inverse(out, aug._params).shape == x_data.shape

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand(1, 2, 5, 7, device=device)
        self.gradcheck(kornia.augmentation.RandomTranslate((0.5, 0.5), p=1.0), (input,))


class TestRandomAutoContrast(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    def test_noncontiguous(self, device, dtype):
        data = torch.rand(2, 3, 4, 5, device=device, dtype=dtype).transpose(-1, -2)
        aug = kornia.augmentation.RandomAutoContrast(p=1.0)
        self.assert_close(aug(data), aug(data.contiguous()))

    def test_smoke_no_transform(self, device):
        x_data = torch.rand(1, 2, 8, 9).to(device)
        aug = kornia.augmentation.RandomAutoContrast()
        out = aug(x_data)
        assert out.shape == x_data.shape

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize(
        ("args", "kwargs", "clip_output"),
        [((), {"clip_output": True}, True), ((), {"clip_output": False}, False), ((False,), {}, False)],
    )
    def test_clip_output_deprecated(self, args, kwargs, clip_output):
        with pytest.warns(DeprecationWarning, match="clip_output") as record:
            aug = kornia.augmentation.RandomAutoContrast(*args, **kwargs)
        assert [w.filename for w in record if "clip_output" in str(w.message)] == [__file__]
        assert aug.clip_output is clip_output

    @pytest.mark.device_agnostic
    def test_no_warning_without_clip_output(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            aug = kornia.augmentation.RandomAutoContrast(p=1.0)
            kornia.augmentation.auto.operations.AutoContrast()
            kornia.augmentation.auto.AutoAugment()
        assert aug.clip_output is True

    @pytest.mark.parametrize("clip_output", [None, True, False])
    @pytest.mark.parametrize(("scale", "shift"), [(1.0, 0.0), (2.0, 0.0), (1.0, -1.0), (0.0, 0.5)])
    def test_clip_output_does_not_change_the_output(self, clip_output, scale, shift, device, dtype):
        torch.manual_seed(0)
        x = torch.rand(2, 3, 6, 8, device=device, dtype=dtype) * scale + shift
        if clip_output is None:
            aug = kornia.augmentation.RandomAutoContrast(p=1.0)
        else:
            with pytest.warns(DeprecationWarning, match="clip_output"):
                aug = kornia.augmentation.RandomAutoContrast(clip_output=clip_output, p=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            actual = aug(x)
        self.assert_close(actual, kornia.enhance.normalize_min_max(x), rtol=0.0, atol=0.0)

    @pytest.mark.device_agnostic
    @pytest.mark.parametrize("clip_output", [None, True, False])
    def test_quantized_input_gradient(self, clip_output):
        # Repeated extrema with unequal weights expose the clamp's boundary gradient (#4436).
        x = (torch.arange(16, dtype=torch.float64).repeat(2).reshape(1, 1, 4, 8) / 16).requires_grad_()
        weights = torch.arange(32, dtype=torch.float64).reshape_as(x) / 32
        if clip_output is None:
            aug = kornia.augmentation.RandomAutoContrast(p=1.0)
        else:
            with pytest.warns(DeprecationWarning, match="clip_output"):
                aug = kornia.augmentation.RandomAutoContrast(clip_output=clip_output, p=1.0)
        actual = torch.autograd.grad((aug(x) * weights).sum(), x)[0]
        expected = torch.autograd.grad((kornia.enhance.normalize_min_max(x) * weights).sum(), x)[0]
        self.assert_close(actual, expected, rtol=0.0, atol=0.0)

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input = torch.rand(1, 2, 5, device=device, dtype=torch.float64)
        # TODO: turned off with p=0
        self.gradcheck(kornia.augmentation.RandomAutoContrast(p=1.0), (input,))


class TestRandomSnow(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    def _get_exception_test_data(self, device, dtype):
        err_msg_sw_coef = "Snow coefficient values must be between 0 and 1."
        err_msg_brght_coef = "Brightness values must be 1 or greater."
        err_msg_wrong_ch = "Number of color channels should be 3."
        err_msg_wrong_sh = "Input size must have a shape of either (H, W), (C, H, W) or (*, C, H, W)."

        return [
            (
                err_msg_sw_coef,
                (-0.3, 0.6),
                (1.2, 3.4),
                torch.rand(1, 3, 3, device=device, dtype=dtype),
            ),
            (
                err_msg_sw_coef,
                (0.3, -0.9),
                (1.3, 2.5),
                torch.rand(1, 3, 4, device=device, dtype=dtype),
            ),
            (
                err_msg_sw_coef,
                (-0.6, -0.9),
                (1.1, 3.1),
                torch.rand(2, 3, 4, device=device, dtype=dtype),
            ),
            (
                err_msg_brght_coef,
                (0.1, 0.7),
                (0.3, 1.5),
                torch.rand(1, 3, 5, device=device, dtype=dtype),
            ),
            (
                err_msg_brght_coef,
                (0.4, 0.6),
                (1.3, 0.8),
                torch.rand(1, 3, 6, device=device, dtype=dtype),
            ),
            (
                err_msg_brght_coef,
                (0.3, 0.9),
                (0.5, 0.7),
                torch.rand(1, 3, 7, device=device, dtype=dtype),
            ),
            (
                err_msg_wrong_ch,
                (0.2, 0.8),
                (1.6, 3.7),
                torch.rand(1, 4, 7, device=device, dtype=dtype),
            ),
            (
                err_msg_wrong_sh,
                (0.1, 0.5),
                (1.1, 2.5),
                torch.rand(1, 2, 3, 4, 5, device=device, dtype=dtype),
            ),
        ]

    @pytest.mark.parametrize("batch_shape", [(1, 3, 4, 7), (1, 3, 6, 9)])
    def test_cardinality(self, batch_shape, device, dtype):
        input_data = torch.rand(batch_shape, device=device, dtype=dtype)
        aug = RandomSnow(p=1.0, snow_coefficient=(0.0, 0.5), brightness=(1.0, 3.0))
        output_data = aug(input_data)
        assert output_data.shape == batch_shape

    def test_gray_patch_is_finite_and_replayed(self, device, dtype):
        input_data = torch.full((1, 3, 4, 4), 0.25, device=device, dtype=dtype)
        input_data[:, 0, 2:, 2:] = 0.9
        input_data[:, 1, 2:, 2:] = 0.2
        input_data[:, 2, 2:, 2:] = 0.4
        aug = RandomSnow(snow_coefficient=(0.5, 0.5), brightness=(2.0, 2.0), p=1.0)
        params = aug.forward_parameters(input_data.shape)
        params["snow_coefficient"].fill_(0.5)
        params["brightness"].fill_(2.0)
        output_data = aug(input_data, params=params)
        assert torch.isfinite(output_data).all(), "random-snow-gray-oracle: nonfinite output"
        expected_gray = torch.full_like(output_data[..., :2, :2], 0.5)
        self.assert_close(output_data[..., :2, :2], expected_gray)
        replayed = aug(input_data, params=params)
        self.assert_close(replayed, output_data)
        assert output_data.shape == input_data.shape
        assert output_data.device == input_data.device
        assert output_data.dtype == input_data.dtype

    @pytest.mark.slow
    def test_gradcheck(self, device):
        input_data = torch.rand(1, 3, 6, 8, device=device, dtype=torch.float64)
        self.gradcheck(RandomSnow(p=1.0), (input_data,))

    def test_exception(self, device, dtype):
        exception_test_data = self._get_exception_test_data(device, dtype)
        for err_msg, snow_coef, brght_coef, input_data in exception_test_data:
            with pytest.raises((BaseError, ValueError), match=re.escape(err_msg)) as errinfo:
                RandomSnow(p=1.0, snow_coefficient=snow_coef, brightness=brght_coef)(input_data)

            assert err_msg in str(errinfo)


class TestRandomMedianBlur(BaseTester):
    def test_feature_median_blur(self, device, dtype):
        # A varying image at p=1: a constant image is its own median, and p=0.5 may skip the blur.
        img = torch.tensor(
            [
                [
                    [
                        [0.1, 0.9, 0.2, 0.3, 0.0],
                        [0.4, 0.5, 1.0, 0.6, 0.2],
                        [0.8, 0.0, 0.7, 0.3, 0.5],
                        [0.2, 0.6, 0.1, 0.9, 0.4],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )
        out = RandomMedianBlur((3, 3), p=1.0)(img)

        # Snippet used to generate expected (3 x 3 median over the reflect-padded image, without kornia):
        #   p = torch.nn.functional.pad(img, (1, 1, 1, 1), mode="reflect")
        #   p.unfold(2, 3, 1).unfold(3, 3, 1).reshape(1, 1, 4, 5, 9).median(-1).values
        expected = torch.tensor(
            [
                [
                    [
                        [0.5, 0.5, 0.6, 0.3, 0.3],
                        [0.5, 0.5, 0.5, 0.3, 0.3],
                        [0.5, 0.5, 0.6, 0.5, 0.5],
                        [0.2, 0.6, 0.3, 0.5, 0.4],
                    ]
                ]
            ],
            device=device,
            dtype=dtype,
        )

        self.assert_close(out, expected)

    def test_exception(self):
        with pytest.raises(BaseError, match=r"Kernel size must be an odd integer bigger than 0") as errinfo:
            RandomMedianBlur((4, 4), p=1.0)
        assert "Kernel size must be an odd integer" in str(errinfo.value)

        with pytest.raises(BaseError, match=r"Kernel size must be an odd integer bigger than 0") as errinfo:
            RandomMedianBlur((3, 4), p=1.0)
        assert "Kernel size must be an odd integer" in str(errinfo.value)


class TestRandomRain(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    def _get_exception_test_data(self, device, dtype):
        err_msg_height_bigger = "Height of drop should be greater than zero and less than image height."
        err_msg_width_bigger = "Width of drop should be less than image width"
        err_msg_wrong_ch = "Number of color channels should be 1 or 3."

        return [
            (
                err_msg_height_bigger,
                (-2, 0),
                (2, 3),
                torch.rand(1, 5, 5, device=device, dtype=dtype),
            ),
            (
                err_msg_height_bigger,
                (6, 6),
                (2, 3),
                torch.rand(1, 5, 5, device=device, dtype=dtype),
            ),
            (
                err_msg_width_bigger,
                (2, 2),
                (6, 6),
                torch.rand(1, 5, 5, device=device, dtype=dtype),
            ),
            (
                err_msg_wrong_ch,
                (1, 2),
                (1, 2),
                torch.rand(2, 4, 5, device=device, dtype=dtype),
            ),
        ]

    @pytest.mark.parametrize("batch_shape", [(1, 3, 5, 7), (1, 3, 6, 9), (5, 7)])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_cardinality(self, batch_shape, keepdim, device, dtype):
        input_data = torch.rand(batch_shape, device=device, dtype=dtype)
        output_data = RandomRain(
            p=1.0,
            drop_height=(3, 4),
            drop_width=(2, 3),
            number_of_drops=(1, 3),
            keepdim=keepdim,
        )(input_data)
        if keepdim:
            assert output_data.shape == batch_shape
        else:
            assert (*(1,) * (4 - len(batch_shape)), *batch_shape) == output_data.shape

    @pytest.mark.parametrize("same_on_batch", [False, True])
    @pytest.mark.parametrize(
        "drop_height,drop_width,number_of_drops",
        [((1, 1), (0, 0), (1, 1)), ((1, 2), (-3, -2), (1, 3)), ((3, 3), (2, 3), (5, 10)), ((5, 20), (-5, 5), (20, 40))],
    )
    def test_batched_rasterisation_matches_per_drop_reference_4530(
        self, device, dtype, same_on_batch, drop_height, drop_width, number_of_drops
    ):
        # The drops are rasterised for the whole batch in one indexed write (#4530). This pins that
        # against the straightforward formulation it replaced: one write per step of every drop of
        # every sample. Both are fed the same params, so only the drawing code is compared, and the
        # comparison is exact: a vectorised rewrite that moved a single pixel would fail here.
        torch.manual_seed(0)
        image = torch.rand(4, 3, 24, 30, device=device, dtype=dtype)
        aug = RandomRain(
            p=1.0,
            drop_height=drop_height,
            drop_width=drop_width,
            number_of_drops=number_of_drops,
            same_on_batch=same_on_batch,
        )
        torch.manual_seed(1)
        params = aug.forward_parameters(image.shape)

        reference = image.clone()
        for i in range(image.shape[0]):
            n = int(params["number_of_drops_factor"][i])
            h, w = int(params["drop_height_factor"][i]), int(params["drop_width_factor"][i])
            size = max(h, abs(w))
            last_dy = h - 1
            last_dx = w - 1 if w > 0 else w + 1 if w < 0 else 0
            x = torch.linspace(0, last_dy, steps=size, dtype=torch.long).to(device)
            y = torch.linspace(0, last_dx, steps=size, dtype=torch.long).to(device)
            rows, cols = image.shape[2] - last_dy, image.shape[3] - abs(last_dx)
            coords = params["coordinates_factor"][i][:n]
            r0 = (coords[:, 0] * rows).long().clamp(max=rows - 1).to(device)
            c0 = (coords[:, 1] * cols).long().clamp(max=cols - 1).to(device) + max(-last_dx, 0)
            for k in range(size):
                reference[i, :, r0 + x[k], c0 + y[k]] = 200 / 255

        out = aug.apply_transform(image, params, {})
        assert torch.equal(out, reference)

    def test_exception(self, device, dtype):
        exception_test_data = self._get_exception_test_data(device, dtype)
        for err_msg, drop_height, drop_width, input_data in exception_test_data:
            with pytest.raises(BaseError, match=re.escape(err_msg)) as errinfo:
                RandomRain(p=1.0, drop_height=drop_height, drop_width=drop_width)(input_data)

            assert err_msg in str(errinfo)

    @pytest.mark.parametrize(
        "drop_height,drop_width,error_message",
        [
            (
                (5, 5),
                (1, 1),
                "Height of drop should be greater than zero and less than image height.",
            ),
            ((1, 1), (7, 7), "Width of drop should be less than image width."),
            ((1, 1), (-7, -7), "Width of drop should be less than image width."),
        ],
    )
    def test_drop_size_boundaries(self, drop_height, drop_width, error_message, device, dtype):
        from kornia.core.exceptions import BaseError

        input_data = torch.zeros(1, 3, 5, 7, device=device, dtype=dtype)
        aug = RandomRain(p=1.0, drop_height=drop_height, drop_width=drop_width, number_of_drops=(1, 1))

        with pytest.raises(BaseError) as errinfo:
            aug(input_data)

        assert str(errinfo.value) == error_message

    def test_drop_size_immediately_inside_boundaries(self, device, dtype):
        input_data = torch.zeros(1, 3, 5, 7, device=device, dtype=dtype)
        aug = RandomRain(p=1.0, drop_height=(4, 4), drop_width=(6, 6), number_of_drops=(1, 1))

        output_data = aug(input_data)

        assert output_data.shape == input_data.shape

    def test_zero_probability(self, device):
        input_data = torch.rand(10, 3, 8, 8, device=device)
        aug = RandomRain(p=0.0, drop_height=(2, 3), drop_width=(2, 3), number_of_drops=(1, 3))
        self.assert_close(aug(input_data), input_data, rtol=0, atol=0)

    def test_same_on_batch(self, device, dtype):
        aug = RandomRain(p=1.0, drop_height=(2, 3), drop_width=(2, 3), number_of_drops=(5, 10), same_on_batch=True)
        input = torch.rand(1, 3, 10, 10, device=device, dtype=dtype).repeat(4, 1, 1, 1)
        output = aug(input)
        self.assert_close(output[0], output[1])
        self.assert_close(output[1], output[2])
        self.assert_close(output[2], output[3])
        assert (aug._params["number_of_drops_factor"] == aug._params["number_of_drops_factor"][0]).all()
        assert (aug._params["drop_height_factor"] == aug._params["drop_height_factor"][0]).all()
        assert (aug._params["drop_width_factor"] == aug._params["drop_width_factor"][0]).all()
        self.assert_close(aug._params["coordinates_factor"][0], aug._params["coordinates_factor"][1])

    def test_construction_ignores_the_ambient_default_device(self):
        # The sampler bounds are built on the generator's own device.  A bare `torch.tensor` follows
        # `torch.set_default_device` instead, which puts them on the ambient device and then moves them
        # straight back -- and under a `meta` context the move raises `Cannot copy out of meta tensor`.
        with torch.device("meta"):
            aug = RandomRain(p=1.0, drop_height=(2, 3), drop_width=(2, 3), number_of_drops=(1, 3))
        assert aug._param_generator.drop_height_sampler.high.device == torch.device("cpu")


class TestMultiprocessing:
    torch.manual_seed(0)  # for random reproductibility

    @pytest.mark.uses_accelerator
    @pytest.mark.slow
    @pytest.mark.parametrize("context", ["spawn", "forkserver", "fork"] if os.name != "nt" else ["spawn"])
    def test_spawn_multiprocessing_context(self, context: str):
        dataset = DummyMPDataset(context=context)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=4,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            multiprocessing_context=context,
        )

        for _ in dataloader:
            pass

        torch.cuda.empty_cache()


@pytest.mark.slow
class TestRandomJPEG(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    def test_smoke(self):
        images = torch.rand(4, 3, 16, 16)
        aug = RandomJPEG(jpeg_quality=(1.0, 100.0), p=1.0)
        images_aug = aug(images)
        assert images_aug.shape == images.shape

    def test_same_on_batch(self):
        images = torch.rand(1, 3, 16, 16).repeat(2, 1, 1, 1)
        aug = RandomJPEG(jpeg_quality=(1.0, 100.0), same_on_batch=True)
        images_aug = aug(images)
        self.assert_close(images_aug[0], images_aug[1])

    def test_single_jpeg_quality(self):
        images = torch.rand(4, 3, 16, 16)
        aug = RandomJPEG(jpeg_quality=19.04, p=1.0)
        images_aug = aug(images)
        assert images_aug.shape == images.shape

    def test_single_image(self):
        images = torch.rand(3, 16, 16)
        aug = RandomJPEG(jpeg_quality=19.04, p=1.0, keepdim=True)
        images_aug = aug(images)
        assert images_aug.shape == images.shape

    @pytest.mark.slow
    def test_gradcheck(self, device):
        B, H, W = 1, 16, 16
        img = torch.zeros(B, 3, H, W, device=device, dtype=torch.float)
        img[..., 0, 4:-4, 4:-4] = 1.0
        img[..., 1, 4:-4, 4:-4] = 0.5
        img[..., 2, 4:-4, 4:-4] = 0.5
        img.requires_grad = True
        aug = RandomJPEG(jpeg_quality=(10.0, 10.0))
        img_jpeg = aug(img)
        (img_jpeg - torch.zeros_like(img_jpeg)).abs().sum().backward()
        # Numbers generated based on reference implementation
        img_jpeg_mean_grad_ref = torch.tensor([0.1919], device=device)
        # We use a slightly higher tolerance since our implementation varies from the reference implementation
        self.assert_close(img.grad.mean().view(-1), img_jpeg_mean_grad_ref, rtol=0.01, atol=0.01)


class TestRandomJPEGEmptyBatch(BaseTester):
    # Not marked slow like TestRandomJPEG: an empty batch never reaches the codec, so these run on every CI leg.

    @pytest.mark.parametrize("p", [1.0, 0.5])
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_empty_batch(self, p, same_on_batch, device, dtype):
        # #4429: for an empty batch, no JPEG quality is drawn and there are no pixels to code, so the
        # augmentation bypasses the codec entirely and keeps the input's shape, matching the other
        # classes' empty-batch convention.
        image = torch.rand(0, 3, 8, 10, device=device, dtype=dtype, requires_grad=True)
        output = RandomJPEG(p=p, same_on_batch=same_on_batch)(image)
        assert output.shape == image.shape
        assert output.dtype == dtype
        output.sum().backward()
        assert image.grad is not None
        assert image.grad.shape == image.shape

    @pytest.mark.parametrize(
        ("params_batch", "batch", "error", "match"),
        [
            (0, 2, ShapeError, r"jpeg_quality needs one quality per image"),
            (2, 0, ShapeError, r"jpeg_quality needs one quality per image"),
        ],
    )
    def test_empty_batch_shortcut_needs_an_empty_batch(self, params_batch, batch, error, match, device, dtype):
        # Replaying parameters drawn for another batch size still raises, now at the codec's batch-size check; a
        # non-empty batch with no drawn quality must not come back uncoded.
        aug = RandomJPEG(p=1.0)
        params = aug.forward_parameters(torch.Size((params_batch, 3, 8, 10)))
        with pytest.raises(error, match=match):
            aug(torch.rand(batch, 3, 8, 10, device=device, dtype=dtype), params=params)

    @pytest.mark.parametrize(
        ("shape", "match"),
        [
            ((0, 1, 8, 10), r"expected 3"),
            ((0, 3, 0, 10), r"it is empty"),
            ((0, 3, 8, 0), r"it is empty"),
        ],
    )
    def test_empty_batch_keeps_the_input_checks(self, shape, match, device, dtype):
        # The codec checks for three channels (for (0, 1, 8, 10)) and for non-empty images
        # (for (0, 3, 0, 10) and (0, 3, 8, 0)).
        with pytest.raises(ValueError, match=match):
            RandomJPEG(p=1.0)(torch.rand(*shape, device=device, dtype=dtype))


class TestRandomDissolvingEmptyBatch(BaseTester):
    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("mode", ["direct", "replay", "sequence"])
    def test_empty_batch_4429(self, p, mode, device, dtype):
        image = torch.empty((0, 3, 8, 10), device=device, dtype=dtype, requires_grad=True)
        model = torch.nn.Identity()
        with (
            patch("kornia.augmentation._2d.intensity.dissolving.StableDiffusionDissolving", return_value=model),
            patch.object(model, "forward", side_effect=AssertionError("Empty images must bypass the diffusion model")),
        ):
            aug = RandomDissolving(p=p)
            if mode == "sequence":
                output = AugmentationSequential(aug)(image)
            elif mode == "replay":
                output = aug(image, params=aug.forward_parameters(image.shape))
            else:
                output = aug(image)

        self.assert_close(output, image)
        output.sum().backward()
        self.assert_close(image.grad, torch.empty_like(image))


@pytest.mark.slow
class TestRandomDissolving(BaseTester):
    torch.manual_seed(0)  # for random reproductibility

    @pytest.fixture(autouse=True)
    def _needs_diffusers(self):
        # `diffusers` left the `dev` extra; skip rather than hit the LazyLoader's ImportError under --runslow.
        pytest.importorskip("diffusers", reason='`diffusers` is not installed: pip install "kornia[sd]"')

    def test_batch_proc(self):
        images = torch.rand(4, 3, 16, 16)
        aug = RandomDissolving(p=1.0, version="1.5", cache_dir="weights/")
        images_aug = aug(images)
        assert images_aug.shape == images.shape

    def test_single_proc(self):
        images = torch.rand(3, 16, 16)
        aug = RandomDissolving(p=1.0, keepdim=True, version="1.5", cache_dir="weights/")
        images_aug = aug(images)
        assert images_aug.shape == images.shape


class TestRandomThinPlateSpline(CommonTests):
    possible_params: Dict["str", Tuple] = {}
    _augmentation_cls = RandomThinPlateSpline
    _default_param_set: Dict["str", Any] = {}

    @pytest.fixture(params=[_default_param_set], scope="class")
    def param_set(self, request):
        return request.param

    # Disable unsupported base tests
    @pytest.mark.applies_to(
        when=lambda p: False, reason="RandomThinPlateSpline does not implement compute_transformation"
    )
    def test_smoke(self, param_set):
        pass

    @pytest.mark.applies_to(when=lambda p: False, reason="RandomThinPlateSpline does not expose transform_matrix")
    def test_module(self):
        pass

    @pytest.mark.applies_to(when=lambda p: False, reason="RandomThinPlateSpline does not expose transform_matrix")
    def test_random_p_1(self):
        pass

    @pytest.mark.applies_to(when=lambda p: False, reason="RandomThinPlateSpline does not expose transform_matrix")
    def test_inverse_coordinate_check(self):
        pass

    @pytest.mark.applies_to(when=lambda p: False, reason="RandomThinPlateSpline does not expose transform_matrix")
    def test_exception(self):
        pass

    @pytest.mark.applies_to(when=lambda p: False, reason="RandomThinPlateSpline does not expose transform_matrix")
    def test_batch(self):
        pass

    def test_same_on_batch_true(self):
        torch.manual_seed(0)
        x = torch.randn(4, 3, 64, 64, device=self.device, dtype=self.dtype)
        aug = self._augmentation_cls(p=1.0, same_on_batch=True)
        _ = aug(x)
        params = aug._params
        assert (params["src"][0] == params["src"][1]).all()
        for j in range(1, 4):
            torch.testing.assert_close(params["dst"][0], params["dst"][j])

    def test_same_on_batch_false(self):
        torch.manual_seed(0)
        x = torch.randn(4, 3, 64, 64, device=self.device, dtype=self.dtype)
        aug = self._augmentation_cls(p=1.0, same_on_batch=False)
        _ = aug(x)
        params = aug._params
        diffs = [(params["dst"][0] - params["dst"][j]).abs().sum().item() for j in range(1, 4)]

        assert any(d > 0 for d in diffs)

    @pytest.mark.parametrize("batch_size", [0, 1, 4])
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_zero_scale_parameters(self, batch_size, same_on_batch, device, dtype):
        aug = self._augmentation_cls(scale=0.0, same_on_batch=same_on_batch, p=1.0)
        aug.set_rng_device_and_dtype(device=device, dtype=dtype)

        params = aug.generate_parameters((batch_size, 3, 6, 8))

        assert params["dst"].shape == (batch_size, 5, 2)
        assert params["dst"].device == device
        assert params["dst"].dtype == dtype
        self.assert_close(params["dst"], params["src"], atol=0, rtol=0)

    @pytest.mark.parametrize("align_corners", [True, False])
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_zero_scale_identity(self, same_on_batch, align_corners, device, dtype):
        # Both conventions: a zero-scale spline is the identity whichever one the class is built
        # with, and align_corners=False is the class default. This used to be pinned at True only,
        # because warp_image_tps built its sampling grid corner-aligned whatever flag reached
        # grid_sample, so the default path moved the image by half a pixel (#3928, #4411).
        aug = self._augmentation_cls(scale=0.0, align_corners=align_corners, same_on_batch=same_on_batch, p=1.0)
        image = torch.arange(48, device=device, dtype=dtype).reshape(1, 1, 6, 8) / 48
        image = image.expand(2, 1, 6, 8).clone().requires_grad_()

        output = aug(image)

        self.assert_close(output, image)
        self.assert_close(aug(image, params=aug._params), output)
        output.sum().backward()
        self.assert_close(image.grad, torch.ones_like(image))

    @pytest.mark.slow
    def _test_gradcheck_implementation(self, params):
        # RandomThinPlateSpline generates fresh random control points on every forward call,
        # which makes the standard gradcheck non-deterministic (numerical Jacobian sees a
        # different warp each perturbation step).  Fix the params from a single forward pass
        # so that gradcheck only tests gradient flow through the deterministic warp path.
        # fork_rng saves/restores CPU RNG state so this seed doesn't affect other tests.
        # (generate_parameters uses rsample on CPU then .to(device), so CPU RNG governs both
        # input_tensor and the TPS control-point sampling.)
        aug = self._create_augmentation_from_params(**params, p=1.0)
        with torch.random.fork_rng():
            torch.manual_seed(0)
            input_tensor = torch.rand((1, 3, 5, 5), device=self.device, dtype=self.dtype)
            _ = aug(input_tensor)
            fixed_params = aug._params

        def forward_with_fixed_params(x: torch.Tensor) -> torch.Tensor:
            return aug(x, params=fixed_params)

        self.gradcheck(forward_with_fixed_params, (input_tensor,))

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
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from kornia.augmentation import RandomGaussianBlur, RandomMotionBlur
from kornia.augmentation.random_generator import (
    AffineGenerator,
    ColorJiggleGenerator,
    ColorJitterGenerator,
    CropGenerator,
    CropGenerator3D,
    CutmixGenerator,
    MixupGenerator,
    MotionBlurGenerator,
    PatchMixGenerator,
    PerspectiveGenerator,
    PlainUniformGenerator,
    PlanckianJitterGenerator,
    PosterizeGenerator,
    ProbabilityGenerator,
    RandomGaussianBlurGenerator,
    RectangleEraseGenerator,
    ResizedCropGenerator,
    center_crop_generator,
)
from kornia.augmentation.utils import _truncate_to_start

from testing.augmentation.utils import float32_literal_tolerance
from testing.base import BaseTester, assert_close, requires_torchscript


class RandomGeneratorBaseTests:
    def test_valid_param_combinations(self):
        raise NotImplementedError

    def test_invalid_param_combinations(self):
        raise NotImplementedError

    def test_random_gen(self):
        raise NotImplementedError

    def test_same_on_batch(self):
        raise NotImplementedError


class TestRandomProbGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, p, batch_size, same_on_batch):
        ProbabilityGenerator(p)(torch.Size([batch_size]), same_on_batch)

    @pytest.mark.parametrize(
        "p",
        [
            # Should be failed if p > 1. or p < 0.
            (-1.0),
            (2.0),
        ],
    )
    def test_invalid_param_combinations(self, p):
        with pytest.raises(ValueError, match=r"Expected parameter probs"):
            ProbabilityGenerator(p)(torch.Size([8]))

    @pytest.mark.parametrize(
        "p,expected",
        [
            (0.0, [False] * 8),
            (0.5, [False, False, True, False, True, False, True, False]),
            (1.0, [True] * 8),
        ],
    )
    def test_random_gen(self, p, expected):
        torch.manual_seed(42)
        batch_size = 8
        res = ProbabilityGenerator(p)(torch.Size([batch_size]))
        assert (res["probs"] == torch.tensor(expected)).long().sum() == batch_size

    @pytest.mark.parametrize("seed,expected", [(42, [False] * 8), (0, [True] * 8)])
    def test_same_on_batch(self, seed, expected):
        torch.manual_seed(seed)
        batch_size = 8
        res = ProbabilityGenerator(0.5)(torch.Size([batch_size]), True)
        assert (res["probs"] == torch.tensor(expected)).long().sum() == batch_size


# The colour generators read each range on its own, so the cases need every range both set and unset, not all 16
# combinations: none set, all set, and two halves set side by side.
_COLOR_RANGES = (torch.tensor([0.8, 1.2]),) * 3 + (torch.tensor([-0.1, 0.1]),)
_COLOR_RANGE_CASES = [
    tuple(value if keep else None for value, keep in zip(_COLOR_RANGES, mask))
    for mask in [(False,) * 4, (True,) * 4, (True, False, True, False), (False, True, False, True)]
]
# translate, scale and shear of the affine generator, each also left unset.
_AFFINE_OPTIONAL_RANGES = (torch.tensor([0.1, 0.1]), torch.tensor([0.7, 1.2]), torch.tensor([[0, 20], [0, 20]]))


class TestColorJiggleGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("brightness,contrast,saturation,hue", _COLOR_RANGE_CASES)
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(
        self,
        brightness,
        contrast,
        saturation,
        hue,
        batch_size,
        same_on_batch,
        device,
        dtype,
    ):
        ColorJiggleGenerator(
            torch.as_tensor(
                brightness if brightness is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
            torch.as_tensor(
                contrast if contrast is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
            torch.as_tensor(
                saturation if saturation is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
            torch.as_tensor(
                hue if hue is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
        )(torch.Size([batch_size]), same_on_batch)

    @pytest.mark.parametrize(
        "brightness,contrast,saturation,hue",
        [
            # Should be failed if value out of bounds or tensor.shape != [1, 2]
            (torch.tensor([-1.0, 2.0]), None, None, None),
            (torch.tensor([0.0, 3.0]), None, None, None),
            (torch.tensor([0.0]), None, None, None),
            (torch.tensor([0.0, 1.0, 2.0]), None, None, None),
            (None, torch.tensor([-1.0, 2.0]), None, None),
            (None, torch.tensor([0.0]), None, None),
            (None, torch.tensor([0.0, 1.0, 2.0]), None, None),
            (None, None, torch.tensor([-1.0, 2.0]), None),
            (None, None, torch.tensor([0.0]), None),
            (None, None, torch.tensor([0.0, 1.0, 2.0]), None),
            (None, None, None, torch.tensor([-1.0, 0.0])),
            (None, None, None, torch.tensor([0, 1.0])),
            (None, None, None, torch.tensor([0.0])),
            (None, None, None, torch.tensor([0.0, 1.0, 2.0])),
        ],
    )
    def test_invalid_param_combinations(self, brightness, contrast, saturation, hue, device, dtype):
        with pytest.raises(
            (TypeError, ValueError),
            match=r"(brightness|contrast|saturation|hue) (out of bounds|should be)",
        ):
            ColorJiggleGenerator(
                torch.as_tensor(
                    brightness if brightness is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
                torch.as_tensor(
                    contrast if contrast is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
                torch.as_tensor(
                    saturation if saturation is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
                torch.as_tensor(
                    hue if hue is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
            )(torch.Size([8]))

    def test_random_gen(self, device, dtype):
        tol = float32_literal_tolerance(dtype)
        torch.manual_seed(42)
        batch_size = 8
        jitter_params = ColorJiggleGenerator(
            brightness=torch.tensor([0.8, 1.2], device=device, dtype=dtype),
            contrast=torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            saturation=torch.tensor([0.6, 1.4], device=device, dtype=dtype),
            hue=torch.tensor([-0.1, 0.1], device=device, dtype=dtype),
        )(torch.Size([batch_size]))

        expected_jitter_params = {
            "brightness_factor": torch.tensor(
                [1.1529, 1.1660, 0.9531, 1.1837, 0.9562, 1.0404, 0.9026, 1.1175],
                device=device,
                dtype=dtype,
            ),
            "contrast_factor": torch.tensor(
                [1.2645, 0.7799, 1.2608, 1.0561, 1.2216, 1.0406, 1.1447, 0.9576],
                device=device,
                dtype=dtype,
            ),
            "hue_factor": torch.tensor(
                [0.0771, 0.0148, -0.0467, 0.0255, -0.0461, -0.0117, -0.0406, 0.0663],
                device=device,
                dtype=dtype,
            ),
            "saturation_factor": torch.tensor(
                [0.6843, 0.8156, 0.8871, 0.7595, 1.0378, 0.6049, 1.3612, 0.6602],
                device=device,
                dtype=dtype,
            ),
            "order": torch.tensor([3, 2, 0, 1], device=device, dtype=torch.long),
        }

        assert set(jitter_params.keys()) == {
            "brightness_factor",
            "contrast_factor",
            "hue_factor",
            "saturation_factor",
            "order",
        }, (
            "Redundant keys found apart from \
                'brightness_factor', 'contrast_factor', 'hue_factor', 'saturation_factor', 'order'"
        )

        assert_close(
            jitter_params["brightness_factor"],
            expected_jitter_params["brightness_factor"],
            **tol,
        )
        assert_close(
            jitter_params["contrast_factor"],
            expected_jitter_params["contrast_factor"],
            **tol,
        )
        assert_close(
            jitter_params["hue_factor"],
            expected_jitter_params["hue_factor"],
            **tol,
        )
        assert_close(
            jitter_params["saturation_factor"],
            expected_jitter_params["saturation_factor"],
            **tol,
        )
        assert_close(
            jitter_params["order"],
            expected_jitter_params["order"],
            **tol,
        )

    def test_random_gen_accumulative_additive_additive(self, device, dtype):
        tol = float32_literal_tolerance(dtype)
        torch.manual_seed(42)
        batch_size = 8
        jitter_params = ColorJiggleGenerator(
            brightness=torch.tensor([0.8, 1.2], device=device, dtype=dtype),
            contrast=torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            saturation=torch.tensor([0.6, 1.4], device=device, dtype=dtype),
            hue=torch.tensor([-0.1, 0.1], device=device, dtype=dtype),
        )(torch.Size([batch_size]))

        expected_jitter_params = {
            "brightness_factor": torch.tensor(
                [1.1529, 1.1660, 0.9531, 1.1837, 0.9562, 1.0404, 0.9026, 1.1175],
                device=device,
                dtype=dtype,
            ),
            "contrast_factor": torch.tensor(
                [1.2645, 0.7799, 1.2608, 1.0561, 1.2216, 1.0406, 1.1447, 0.9576],
                device=device,
                dtype=dtype,
            ),
            "hue_factor": torch.tensor(
                [0.0771, 0.0148, -0.0467, 0.0255, -0.0461, -0.0117, -0.0406, 0.0663],
                device=device,
                dtype=dtype,
            ),
            "saturation_factor": torch.tensor(
                [0.6843, 0.8156, 0.8871, 0.7595, 1.0378, 0.6049, 1.3612, 0.6602],
                device=device,
                dtype=dtype,
            ),
            "order": torch.tensor([3, 2, 0, 1], device=device, dtype=torch.long),
        }

        assert set(jitter_params.keys()) == {
            "brightness_factor",
            "contrast_factor",
            "hue_factor",
            "saturation_factor",
            "order",
        }, (
            "Redundant keys found apart from \
                'brightness_factor', 'contrast_factor', 'hue_factor', 'saturation_factor', 'order'"
        )

        assert_close(
            jitter_params["brightness_factor"],
            expected_jitter_params["brightness_factor"],
            **tol,
        )
        assert_close(
            jitter_params["contrast_factor"],
            expected_jitter_params["contrast_factor"],
            **tol,
        )
        assert_close(
            jitter_params["hue_factor"],
            expected_jitter_params["hue_factor"],
            **tol,
        )
        assert_close(
            jitter_params["saturation_factor"],
            expected_jitter_params["saturation_factor"],
            **tol,
        )
        assert_close(
            jitter_params["order"],
            expected_jitter_params["order"],
            **tol,
        )

    def test_same_on_batch(self, device, dtype):
        tol = float32_literal_tolerance(dtype)
        torch.manual_seed(42)
        batch_size = 8
        jitter_params = ColorJiggleGenerator(
            brightness=torch.tensor([0.8, 1.2], device=device, dtype=dtype),
            contrast=torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            saturation=torch.tensor([0.6, 1.4], device=device, dtype=dtype),
            hue=torch.tensor([-0.1, 0.1], device=device, dtype=dtype),
        )(torch.Size([batch_size]), same_on_batch=True)

        expected_res = {
            "brightness_factor": torch.tensor([1.1529] * batch_size, device=device, dtype=dtype),
            "contrast_factor": torch.tensor([1.2490] * batch_size, device=device, dtype=dtype),
            "hue_factor": torch.tensor([-0.0234] * batch_size, device=device, dtype=dtype),
            "saturation_factor": torch.tensor([1.3674] * batch_size, device=device, dtype=dtype),
            "order": torch.tensor([2, 3, 0, 1], device=device, dtype=torch.long),
        }

        assert_close(
            jitter_params["brightness_factor"],
            expected_res["brightness_factor"],
            **tol,
        )
        assert_close(
            jitter_params["contrast_factor"],
            expected_res["contrast_factor"],
            **tol,
        )
        assert_close(
            jitter_params["hue_factor"],
            expected_res["hue_factor"],
            **tol,
        )
        assert_close(
            jitter_params["saturation_factor"],
            expected_res["saturation_factor"],
            **tol,
        )
        assert_close(
            jitter_params["order"],
            expected_res["order"],
            **tol,
        )


class TestColorJitterGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("brightness,contrast,saturation,hue", _COLOR_RANGE_CASES)
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(
        self,
        brightness,
        contrast,
        saturation,
        hue,
        batch_size,
        same_on_batch,
        device,
        dtype,
    ):
        ColorJitterGenerator(
            torch.as_tensor(
                brightness if brightness is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
            torch.as_tensor(
                contrast if contrast is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
            torch.as_tensor(
                saturation if saturation is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
            torch.as_tensor(
                hue if hue is not None else torch.tensor([0.0, 0.0]),
                device=device,
                dtype=dtype,
            ),
        )(torch.Size([batch_size]), same_on_batch)

    @pytest.mark.parametrize(
        "brightness,contrast,saturation,hue",
        [
            # Should be failed if value out of bounds or tensor.shape != [1, 2]
            (torch.tensor([-1.0, 2.0]), None, None, None),
            (torch.tensor([0.0]), None, None, None),
            (torch.tensor([0.0, 1.0, 2.0]), None, None, None),
            (None, torch.tensor([-1.0, 2.0]), None, None),
            (None, torch.tensor([0.0]), None, None),
            (None, torch.tensor([0.0, 1.0, 2.0]), None, None),
            (None, None, torch.tensor([-1.0, 2.0]), None),
            (None, None, torch.tensor([0.0]), None),
            (None, None, torch.tensor([0.0, 1.0, 2.0]), None),
            (None, None, None, torch.tensor([-1.0, 0.0])),
            (None, None, None, torch.tensor([0, 1.0])),
            (None, None, None, torch.tensor([0.0])),
            (None, None, None, torch.tensor([0.0, 1.0, 2.0])),
        ],
    )
    def test_invalid_param_combinations(self, brightness, contrast, saturation, hue, device, dtype):
        with pytest.raises(
            (TypeError, ValueError),
            match=r"(brightness|contrast|saturation|hue) (out of bounds|should be)",
        ):
            ColorJitterGenerator(
                torch.as_tensor(
                    brightness if brightness is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
                torch.as_tensor(
                    contrast if contrast is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
                torch.as_tensor(
                    saturation if saturation is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
                torch.as_tensor(
                    hue if hue is not None else torch.tensor([0.0, 0.0]),
                    device=device,
                    dtype=dtype,
                ),
            )(torch.Size([8]))

    @pytest.mark.applies_to(
        devices=("cpu",),
        dtypes=("float32",),
        reason="Random parameters are device- and dtype-dependent; expected values were computed on CPU float32",
    )
    def test_random_gen(self, device, dtype):
        # The generator documents that samples are not reproducible across devices or dtypes.
        torch.manual_seed(42)
        batch_size = 8
        gen = ColorJitterGenerator(
            brightness=torch.tensor([0.8, 1.2], device=device, dtype=dtype),
            contrast=torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            saturation=torch.tensor([0.6, 1.4], device=device, dtype=dtype),
            hue=torch.tensor([-0.1, 0.1], device=device, dtype=dtype),
        ).to(device, dtype)
        jitter_params = gen(torch.Size([batch_size]))

        expected_jitter_params = {
            "brightness_factor": torch.tensor(
                [1.1529, 1.1660, 0.9531, 1.1837, 0.9562, 1.0404, 0.9026, 1.1175],
                device=device,
                dtype=dtype,
            ),
            "contrast_factor": torch.tensor(
                [1.2645, 0.7799, 1.2608, 1.0561, 1.2216, 1.0406, 1.1447, 0.9576],
                device=device,
                dtype=dtype,
            ),
            "hue_factor": torch.tensor(
                [0.0771, 0.0148, -0.0467, 0.0255, -0.0461, -0.0117, -0.0406, 0.0663],
                device=device,
                dtype=dtype,
            ),
            "saturation_factor": torch.tensor(
                [0.6843, 0.8156, 0.8871, 0.7595, 1.0378, 0.6049, 1.3612, 0.6602],
                device=device,
                dtype=dtype,
            ),
            "order": torch.tensor([3, 2, 0, 1], device=device, dtype=torch.long),
        }

        assert set(jitter_params.keys()) == {
            "brightness_factor",
            "contrast_factor",
            "hue_factor",
            "saturation_factor",
            "order",
        }, (
            "Redundant keys found apart from \
                'brightness_factor', 'contrast_factor', 'hue_factor', 'saturation_factor', 'order'"
        )

        assert_close(
            jitter_params["brightness_factor"],
            expected_jitter_params["brightness_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["contrast_factor"],
            expected_jitter_params["contrast_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["hue_factor"],
            expected_jitter_params["hue_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["saturation_factor"],
            expected_jitter_params["saturation_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["order"],
            expected_jitter_params["order"],
            rtol=1e-4,
            atol=1e-4,
        )

    @pytest.mark.applies_to(
        devices=("cpu",),
        dtypes=("float32",),
        reason="Random parameters are device- and dtype-dependent; expected values were computed on CPU float32",
    )
    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 8
        gen = ColorJitterGenerator(
            brightness=torch.tensor([0.8, 1.2], device=device, dtype=dtype),
            contrast=torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            saturation=torch.tensor([0.6, 1.4], device=device, dtype=dtype),
            hue=torch.tensor([-0.1, 0.1], device=device, dtype=dtype),
        ).to(device, dtype)
        jitter_params = gen(torch.Size([batch_size]), same_on_batch=True)

        expected_res = {
            "brightness_factor": torch.tensor([1.1529] * batch_size, device=device, dtype=dtype),
            "contrast_factor": torch.tensor([1.2490] * batch_size, device=device, dtype=dtype),
            "hue_factor": torch.tensor([-0.0234] * batch_size, device=device, dtype=dtype),
            "saturation_factor": torch.tensor([1.3674] * batch_size, device=device, dtype=dtype),
            "order": torch.tensor([2, 3, 0, 1], device=device, dtype=torch.long),
        }

        assert_close(
            jitter_params["brightness_factor"],
            expected_res["brightness_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["contrast_factor"],
            expected_res["contrast_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["hue_factor"],
            expected_res["hue_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["saturation_factor"],
            expected_res["saturation_factor"],
            rtol=1e-4,
            atol=1e-4,
        )
        assert_close(
            jitter_params["order"],
            expected_res["order"],
            rtol=1e-4,
            atol=1e-4,
        )


class TestRandomPerspectiveGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("height,width", [(200, 200)])
    @pytest.mark.parametrize("distortion_scale", [torch.tensor(0.0), torch.tensor(0.5), torch.tensor(1.0)])
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, height, width, distortion_scale, batch_size, same_on_batch, device, dtype):
        PerspectiveGenerator(distortion_scale.to(device=device, dtype=dtype))(
            torch.Size([batch_size, 1, height, width]), same_on_batch
        )

    @pytest.mark.parametrize(
        "height,width,distortion_scale",
        [
            # Should be failed if distortion_scale > 1. or distortion_scale < 0.
            (-100, 100, torch.tensor(0.5)),
            (100, -100, torch.tensor(0.5)),
            (100, 100, torch.tensor(-0.5)),
            (100, 100, torch.tensor(1.5)),
            (100, 100, torch.tensor([0.0, 0.5])),
        ],
    )
    def test_invalid_param_combinations(self, height, width, distortion_scale, device, dtype):
        with pytest.raises(AssertionError):
            PerspectiveGenerator(distortion_scale.to(device=device, dtype=dtype))(torch.Size([8, 1, height, width]))

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 2
        res = PerspectiveGenerator(torch.tensor(0.5, device=device, dtype=dtype))(torch.Size([batch_size, 1, 200, 200]))

        expected = {
            "start_points": torch.tensor(
                [
                    [[0.0, 0.0], [199.0, 0.0], [199.0, 199.0], [0.0, 199.0]],
                    [[0.0, 0.0], [199.0, 0.0], [199.0, 199.0], [0.0, 199.0]],
                ],
                device=device,
                dtype=dtype,
            ),
            "end_points": torch.tensor(
                [
                    [
                        [44.1135, 45.7502],
                        [179.8568, 47.9653],
                        [179.4776, 168.9552],
                        [12.8286, 159.3179],
                    ],
                    [
                        [47.0386, 6.6593],
                        [152.2701, 29.6790],
                        [155.5298, 170.6142],
                        [37.0547, 177.5298],
                    ],
                ],
                device=device,
                dtype=dtype,
            ),
        }
        assert res.keys() == expected.keys()
        assert_close(res["start_points"], expected["start_points"])
        assert_close(res["end_points"], expected["end_points"])

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 2
        res = PerspectiveGenerator(torch.tensor(0.5, device=device, dtype=dtype))(
            torch.Size([batch_size, 1, 200, 200]), same_on_batch=True
        )
        expected = {
            "start_points": torch.tensor(
                [[[0.0, 0.0], [199.0, 0.0], [199.0, 199.0], [0.0, 199.0]]],
                device=device,
                dtype=dtype,
            ).repeat(2, 1, 1),
            "end_points": torch.tensor(
                [
                    [
                        [44.1135, 45.7502],
                        [179.8568, 47.9653],
                        [179.4776, 168.9552],
                        [12.8286, 159.3179],
                    ]
                ],
                device=device,
                dtype=dtype,
            ).repeat(2, 1, 1),
        }
        assert res.keys() == expected.keys()
        assert_close(res["start_points"], expected["start_points"])
        assert_close(res["end_points"], expected["end_points"])

    @requires_torchscript
    @pytest.mark.parametrize("height,width", [(1, 8), (8, 1), (1, 1), (2, 5)])
    @pytest.mark.device_agnostic
    def test_traced_singleton_axis_5000(self, height, width):
        # #5000: torch.onnx.export(dynamo=False) traces with 0-d tensor sizes. The size-1 rule must
        # reach the graph: a unit source extent, and no corner offset along that axis. Every other
        # axis keeps the eager extent, so the traced parameters equal the eager ones for the same seed.
        class _Params(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.generator = PerspectiveGenerator(torch.tensor(1.0))

            def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
                params = self.generator(x.shape)
                return params["start_points"], params["end_points"]

        image = torch.zeros(2, 1, height, width)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = torch.jit.trace(_Params(), image, check_trace=False)
        torch.manual_seed(0)
        start, end = traced(image)
        torch.manual_seed(0)
        eager = PerspectiveGenerator(torch.tensor(1.0))(image.shape)

        x_end, y_end = max(width - 1, 1), max(height - 1, 1)
        expected = torch.tensor([[0.0, 0.0], [x_end, 0.0], [x_end, y_end], [0.0, y_end]]).expand(2, 4, 2)
        assert torch.equal(start, expected)
        assert torch.equal(start, eager["start_points"])
        assert torch.equal(end, eager["end_points"])
        for axis, size in ((0, width), (1, height)):
            if size == 1:
                assert torch.equal(end[..., axis], start[..., axis])

    def test_sampling_method(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 2
        res = PerspectiveGenerator(
            torch.tensor(0.5, device=device, dtype=dtype),
            sampling_method="area_preserving",
        )(torch.Size([batch_size, 1, 200, 200]))

        expected = {
            "start_points": torch.tensor(
                [
                    [[0.0, 0.0], [199.0, 0.0], [199.0, 199.0], [0.0, 199.0]],
                    [[0.0, 0.0], [199.0, 0.0], [199.0, 199.0], [0.0, 199.0]],
                ],
                device=device,
                dtype=dtype,
            ),
            "end_points": torch.tensor(
                [
                    [
                        [38.2269, 41.5004],
                        [187.2864, 45.9306],
                        [188.0448, 209.0895],
                        [-24.3428, 228.3641],
                    ],
                    [
                        [44.0771, -36.6814],
                        [242.4598, 9.3580],
                        [235.9404, 205.7715],
                        [24.1094, 191.9404],
                    ],
                ],
                device=device,
                dtype=dtype,
            ),
        }
        assert res.keys() == expected.keys()
        assert_close(res["start_points"], expected["start_points"])
        assert_close(res["end_points"], expected["end_points"])

    def test_not_implemented_sampling_method(self, device, dtype):
        batch_size = 2
        with pytest.raises(NotImplementedError):
            PerspectiveGenerator(
                torch.tensor(0.5, device=device, dtype=dtype),
                sampling_method="non_existing_method",
            )(torch.Size([batch_size, 1, 200, 200]))

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="checks the half-precision rounding")
    def test_perspective_half_corners_round_once(self, device, dtype):
        scale = torch.tensor(0.37, device=device, dtype=dtype)
        gen = PerspectiveGenerator(scale)
        gen.set_rng_device_and_dtype(device, dtype)
        torch.manual_seed(0)
        res = gen(torch.Size([16, 3, 300, 411]))
        # Uniform(0, 1).rsample in ``dtype`` is torch.rand in ``dtype``; the corner is offset in float32 and rounded
        # once.
        torch.manual_seed(0)
        draw = torch.rand(16, 4, 2, device=device, dtype=dtype).float()
        sign = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], device=device, dtype=torch.float32)
        start = torch.tensor([[0, 0], [410, 0], [410, 299], [0, 299]], device=device, dtype=torch.float32)
        factor = float(scale) * torch.tensor([411.0, 300.0], device=device) / 2
        assert torch.equal(res["end_points"], (start + factor * draw * sign).to(dtype))

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64.")
    @pytest.mark.parametrize(
        ("scale_dtype", "sampler_dtype"),
        [(None, torch.float64), (torch.float64, torch.float32)],
        ids=["py-f64", "f64-f32"],
    )
    def test_perspective_offsets_in_the_sampler_dtype(self, device, scale_dtype, sampler_dtype):
        # Only a half-precision sampler widens the scale: a float32 or float64 sampler scales in its own dtype, which
        # need not be the input dtype, and the factor is then cast to the input dtype, as before the half fix.
        scale = 0.3 if scale_dtype is None else torch.tensor(0.3, device=device, dtype=scale_dtype)
        out_dtype = torch.float32 if scale_dtype is None else scale_dtype
        gen = PerspectiveGenerator(scale)
        gen.set_rng_device_and_dtype(device, sampler_dtype)
        torch.manual_seed(0)
        res = gen(torch.Size([16, 3, 37, 1001]))
        torch.manual_seed(0)
        draw = torch.rand(16, 4, 2, device=device, dtype=sampler_dtype).to(out_dtype)
        sampler_scale = torch.tensor(0.3, device=device, dtype=sampler_dtype)
        factor = torch.stack([sampler_scale * 1001 / 2, sampler_scale * 37 / 2]).to(out_dtype)
        sign = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], device=device, dtype=out_dtype)
        start = torch.tensor([[0, 0], [1000, 0], [1000, 36], [0, 36]], device=device, dtype=out_dtype)
        # A Python scale puts the corners on the default device.
        assert torch.equal(res["end_points"].to(device), start + factor * draw * sign)


class TestRandomAffineGen(RandomGeneratorBaseTests, BaseTester):
    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64.")
    def test_float64_constant_angle_is_not_rounded_via_float32_4426(self, device):
        degrees = torch.tensor((0.1, 0.1), device=device, dtype=torch.float64)
        default_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            generator = AffineGenerator(degrees)
            generator.set_rng_device_and_dtype(device, torch.float64)
        finally:
            torch.set_default_dtype(default_dtype)
        angle = generator((4, 3, 8, 9))["angle"]
        self.assert_close(angle, torch.full((4,), 0.1, device=device, dtype=torch.float64), rtol=0, atol=0)

    @pytest.mark.parametrize("range_name", ["degrees", "translate", "scale", "shear"])
    def test_tensor_range_keeps_placement(self, range_name, device, dtype):
        ranges = {"degrees": 30.0, "translate": (0.1, 0.1), "scale": (0.8, 1.2), "shear": (0.0, 5.0, 0.0, 5.0)}
        # Any tensor-valued range, including an optional one, controls returned placement.
        ranges[range_name] = torch.tensor(ranges[range_name], device="cpu", dtype=dtype)
        generator = AffineGenerator(**ranges)
        generator.set_rng_device_and_dtype(device, torch.float32)
        params = generator((4, 3, 8, 9))
        for name, value in params.items():
            assert value.device == torch.device("cpu"), name
            assert value.dtype == dtype, name

    @pytest.mark.parametrize("batch_size", [0, 1, 4])
    @pytest.mark.parametrize("height", [200])
    @pytest.mark.parametrize("width", [300])
    @pytest.mark.parametrize(
        "degrees,translate,scale,shear",
        # Each range is read on its own: every form of each one, set and unset ranges side by side, in four cases.
        [
            (degrees, *(value if keep else None for value, keep in zip(_AFFINE_OPTIONAL_RANGES, mask)))
            for degrees, mask in [
                (torch.tensor([0, 30]), (False, False, False)),
                (0.5, (True, True, True)),
                (torch.tensor([0, 30]), (True, False, True)),
                (0.5, (False, True, False)),
            ]
        ],
    )
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(
        self,
        batch_size,
        height,
        width,
        degrees,
        translate,
        scale,
        shear,
        same_on_batch,
        device,
        dtype,
    ):
        AffineGenerator(
            degrees=degrees.to(device=device, dtype=dtype) if isinstance(degrees, Tensor) else degrees,
            translate=(translate.to(device=device, dtype=dtype) if translate is not None else None),
            scale=scale.to(device=device, dtype=dtype) if scale is not None else None,
            shear=shear.to(device=device, dtype=dtype) if shear is not None else None,
        )(torch.Size([batch_size, 1, height, width]), same_on_batch)

    @pytest.mark.parametrize(
        "height,width,degrees,translate,scale,shear",
        [
            (-100, 100, torch.tensor([10, 20]), None, None, None),
            (100, -100, torch.tensor([10, 20]), None, None, None),
            # A scalar 0.5 is valid; use an out-of-range tensor to reach generator validation.
            # bfloat16 rounds 361 to 360, inside the range; 400 is exact in every dtype.
            (100, 100, torch.tensor([-400, 400]), None, None, None),
            (100, 100, torch.tensor([10, 20, 30]), None, None, None),
            (100, 100, torch.tensor([10, 20]), torch.tensor([0.1]), None, None),
            (10, 10, torch.tensor([1, 2]), torch.tensor([0.1, 0.2, 0.3]), None, None),
            (100, 100, torch.tensor([10, 20]), None, torch.tensor([1]), None),
            (100, 100, torch.tensor([10, 20]), None, torch.tensor([1, 2, 3]), None),
            (100, 100, torch.tensor([10, 20]), None, None, torch.tensor([1])),
            (10, 10, torch.tensor([1, 2]), None, None, torch.tensor([1, 2, 3])),
            (10, 10, torch.tensor([1, 2]), None, None, torch.tensor([1, 2, 3, 4, 5])),
        ],
    )
    def test_invalid_param_combinations(self, height, width, degrees, translate, scale, shear, device, dtype):
        with pytest.raises(
            (AssertionError, TypeError, ValueError),
            match=r"height|width|degrees|translate|scale|shear",
        ):
            AffineGenerator(
                degrees=degrees.to(device=device, dtype=dtype),
                translate=(translate.to(device=device, dtype=dtype) if translate is not None else None),
                scale=(scale.to(device=device, dtype=dtype) if scale is not None else None),
                shear=(shear.to(device=device, dtype=dtype) if shear is not None else None),
            )(torch.Size([8, 1, height, width]))

    def test_random_gen(self, device, dtype):
        tol = float32_literal_tolerance(dtype)
        torch.manual_seed(42)
        degrees = torch.tensor([10, 20], device=device, dtype=dtype)
        translate = torch.tensor([0.1, 0.1], device=device, dtype=dtype)
        scale = torch.tensor([0.7, 1.2], device=device, dtype=dtype)
        shear = torch.tensor([[10, 20], [10, 20]], device=device, dtype=dtype)
        res = AffineGenerator(
            degrees=degrees.to(device=device, dtype=dtype),
            translate=(translate.to(device=device, dtype=dtype) if translate is not None else None),
            scale=scale.to(device=device, dtype=dtype) if scale is not None else None,
            shear=shear.to(device=device, dtype=dtype) if shear is not None else None,
        )(torch.Size([2, 1, 200, 200]))
        expected = {
            "translations": torch.tensor([[-4.3821, -9.7371], [4.0358, 11.7457]], device=device, dtype=dtype),
            "center": torch.tensor([[99.5000, 99.5000], [99.5000, 99.5000]], device=device, dtype=dtype),
            "scale": torch.tensor([[0.8914, 0.8914], [1.1797, 1.1797]], device=device, dtype=dtype),
            "angle": torch.tensor([18.8227, 19.1500], device=device, dtype=dtype),
            "shear_x": torch.tensor([19.4077, 11.3319], device=device, dtype=dtype),
            "shear_y": torch.tensor([19.3460, 15.9358], device=device, dtype=dtype),
        }
        assert res.keys() == expected.keys()
        assert_close(res["translations"], expected["translations"], **tol)
        assert_close(res["center"], expected["center"], **tol)
        assert_close(res["scale"], expected["scale"], **tol)
        assert_close(res["angle"], expected["angle"], **tol)
        assert_close(res["shear_x"], expected["shear_x"], **tol)
        assert_close(res["shear_y"], expected["shear_y"], **tol)

    def test_same_on_batch(self, device, dtype):
        tol = float32_literal_tolerance(dtype)
        torch.manual_seed(42)
        degrees = torch.tensor([10, 20], device=device, dtype=dtype)
        translate = torch.tensor([0.1, 0.1], device=device, dtype=dtype)
        scale = torch.tensor([0.7, 1.2], device=device, dtype=dtype)
        shear = torch.tensor([[10, 20], [10, 20]], device=device, dtype=dtype)
        res = AffineGenerator(
            degrees=degrees.to(device=device, dtype=dtype),
            translate=(translate.to(device=device, dtype=dtype) if translate is not None else None),
            scale=scale.to(device=device, dtype=dtype) if scale is not None else None,
            shear=shear.to(device=device, dtype=dtype) if shear is not None else None,
        )(torch.Size([2, 1, 200, 200]), True)
        expected = {
            "translations": torch.tensor([[-4.6854, 18.3722], [-4.6854, 18.3722]], device=device, dtype=dtype),
            "center": torch.tensor([[99.5000, 99.5000], [99.5000, 99.5000]], device=device, dtype=dtype),
            "scale": torch.tensor([[1.1575, 1.1575], [1.1575, 1.1575]], device=device, dtype=dtype),
            "angle": torch.tensor([18.8227, 18.8227], device=device, dtype=dtype),
            "shear_x": torch.tensor([13.9045, 13.9045], device=device, dtype=dtype),
            "shear_y": torch.tensor([16.0090, 16.0090], device=device, dtype=dtype),
        }
        assert res.keys() == expected.keys()
        assert_close(res["translations"], expected["translations"], **tol)
        assert_close(res["center"], expected["center"], **tol)
        assert_close(res["scale"], expected["scale"], **tol)
        assert_close(res["angle"], expected["angle"], **tol)
        assert_close(res["shear_x"], expected["shear_x"], **tol)
        assert_close(res["shear_y"], expected["shear_y"], **tol)


class TestRandomCropGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("batch_size", [0, 2])
    @pytest.mark.parametrize("input_size", [(200, 200)])
    @pytest.mark.parametrize("size", [(100, 100), torch.tensor([50, 50])])
    @pytest.mark.parametrize("resize_to", [None, (100, 100)])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, batch_size, input_size, size, resize_to, same_on_batch, device, dtype):
        if isinstance(size, Tensor):
            size = size.repeat(batch_size, 1).to(device=device, dtype=dtype)
        CropGenerator(size, resize_to)(torch.Size([batch_size, 1, *input_size]), same_on_batch)

    @pytest.mark.parametrize(
        "input_size,size,resize_to",
        [
            ((-300, 300), (200, 200), (100, 100)),
            ((200, 200), torch.tensor([50, 50]), (100, 100)),
        ],
    )
    def test_invalid_param_combinations(self, input_size, size, resize_to, device, dtype):
        batch_size = 2
        with pytest.raises(AssertionError):
            CropGenerator(
                (size.to(device=device, dtype=dtype) if isinstance(size, Tensor) else size),
                resize_to,
            )(torch.Size([batch_size, 1, *input_size]))

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        res = CropGenerator(torch.tensor([[50, 60], [70, 80]], device=device, dtype=dtype), (200, 200))(
            torch.Size([2, 1, 100, 100])
        )
        expected = {
            "src": torch.tensor(
                [
                    [[36, 19], [95, 19], [95, 68], [36, 68]],
                    [[19, 29], [98, 29], [98, 98], [19, 98]],
                ],
                device=device,
                dtype=dtype,
            ),
            "dst": torch.tensor(
                [
                    [[0, 0], [199, 0], [199, 199], [0, 199]],
                    [[0, 0], [199, 0], [199, 199], [0, 199]],
                ],
                device=device,
                dtype=dtype,
            ),
            "input_size": torch.tensor([[100, 100], [100, 100]], device=device, dtype=torch.long),
            "output_size": torch.tensor([[200, 200], [200, 200]], device=device, dtype=torch.long),
        }
        assert res.keys() == expected.keys()
        assert_close(res["src"], expected["src"])
        assert_close(res["dst"], expected["dst"])

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        res = CropGenerator(torch.tensor([[50, 60], [70, 80]], device=device, dtype=dtype), (200, 200))(
            torch.Size([2, 1, 100, 100]), True
        )
        expected = {
            "src": torch.tensor(
                [
                    [[36, 46], [95, 46], [95, 95], [36, 95]],
                    [[36, 46], [115, 46], [115, 115], [36, 115]],
                ],
                device=device,
                dtype=dtype,
            ),
            "dst": torch.tensor(
                [
                    [[0, 0], [199, 0], [199, 199], [0, 199]],
                    [[0, 0], [199, 0], [199, 199], [0, 199]],
                ],
                device=device,
                dtype=dtype,
            ),
            "input_size": torch.tensor([[100, 100], [100, 100]], device=device, dtype=torch.long),
            "output_size": torch.tensor([[200, 200], [200, 200]], device=device, dtype=torch.long),
        }
        assert res.keys() == expected.keys()
        assert_close(res["src"], expected["src"])
        assert_close(res["dst"], expected["dst"])

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="checks the half-precision rounding")
    def test_crop_half_size_corners_round_once(self, device, dtype):
        size = torch.tensor([[300, 332]] * 64, device=device, dtype=dtype)
        torch.manual_seed(0)
        res = CropGenerator(size)(torch.Size([64, 3, 500, 700]))
        # The size is exact in both half dtypes and the start draws are float32; bfloat16 spaces whole numbers 4 apart
        # in [512, 1024), so a corner rounded twice lands a step off.
        torch.manual_seed(0)
        x = (torch.rand(64) * (700 - 332 + 1)).floor()
        y = (torch.rand(64) * (500 - 300 + 1)).floor()
        corners = [(x, y), (x + 331, y), (x + 331, y + 299), (x, y + 299)]
        expected = torch.stack([torch.stack(c, -1) for c in corners], 1).to(device=device, dtype=dtype)
        assert torch.equal(res["src"], expected)


class TestCropIntSizeMessages:
    # #4417: `RandomCrop(4)` and `RandomResizedCrop(4)` are rejected (whether to accept an int is the window
    # decision), but the errors used to be about a torch.Tensor shape and `len()` of an int. They now name the
    # argument, the expected form and the value passed.
    def test_random_crop_int_size_names_the_argument(self, device, dtype):
        from kornia.augmentation import RandomCrop

        x = torch.rand(2, 1, 8, 8, device=device, dtype=dtype)
        with pytest.raises(AssertionError, match=r"`size` must be a \(height, width\) pair of integers.*Got 4\."):
            RandomCrop(4)(x)

    def test_random_crop_tensor_size_message_is_unchanged(self, device, dtype):
        gen = CropGenerator(torch.tensor([[4, 4, 4]], device=device, dtype=dtype))
        with pytest.raises(AssertionError, match=r"If `size` is a torch.Tensor, it must be shaped as \(B, 2\)"):
            gen(torch.Size([1, 1, 8, 8]))

    def test_random_resized_crop_int_size_names_the_argument(self):
        from kornia.augmentation import RandomResizedCrop

        with pytest.raises(
            TypeError, match=r"`size` on RandomResizedCrop\) must be a \(height, width\).*Got 4 of type int"
        ):
            RandomResizedCrop(4)


class TestRandomCropSizeGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("size", [(200, 200)])
    @pytest.mark.parametrize("scale", [torch.tensor([0.7, 1.3])])
    @pytest.mark.parametrize("ratio", [torch.tensor([0.9, 1.1])])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, batch_size, size, scale, ratio, same_on_batch, device, dtype):
        ResizedCropGenerator(
            size,
            torch.as_tensor(scale, device=device, dtype=dtype),
            torch.as_tensor(ratio, device=device, dtype=dtype),
        )(torch.Size([batch_size, 1, 300, 300]), same_on_batch)

    @pytest.mark.parametrize(
        "size,scale,ratio",
        [
            ((100), torch.tensor([0.7, 1.3]), torch.tensor([0.9, 1.1])),
            ((100, 100, 100), torch.tensor([0.7, 1.3]), torch.tensor([0.9, 1.1])),
            ((100, 100), torch.tensor([0.7]), torch.tensor([0.9, 1.1])),
            ((100, 100), torch.tensor([0.7, 1.3, 1.5]), torch.tensor([0.9, 1.1])),
            ((100, 100), torch.tensor([0.7, 1.3]), torch.tensor([0.9])),
            ((100, 100), torch.tensor([0.7, 1.3]), torch.tensor([0.9, 1.1, 1.3])),
        ],
    )
    def test_invalid_param_combinations(self, size, scale, ratio, device, dtype):
        batch_size = 2
        with pytest.raises((TypeError, AssertionError), match=r"output_size|scale|ratio"):
            ResizedCropGenerator(
                size,
                torch.as_tensor(scale, device=device, dtype=dtype),
                torch.as_tensor(ratio, device=device, dtype=dtype),
            )(torch.Size([batch_size, 1, 300, 300]))

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        res = ResizedCropGenerator(
            (100, 100),
            torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            torch.tensor([0.9, 1.1], device=device, dtype=dtype),
        )(torch.Size([2, 1, 300, 300]))
        expected = {
            "src": torch.tensor(
                [
                    [[11.0, 3.0], [293.0, 3.0], [293.0, 298.0], [11.0, 298.0]],
                    [[8.0, 22.0], [286.0, 22.0], [286.0, 298.0], [8.0, 298.0]],
                ],
                device=device,
                dtype=dtype,
            ),
            "dst": torch.tensor(
                [
                    [[0.0, 0.0], [99.0, 0.0], [99.0, 99.0], [0.0, 99.0]],
                    [[0.0, 0.0], [99.0, 0.0], [99.0, 99.0], [0.0, 99.0]],
                ],
                device=device,
                dtype=dtype,
            ),
            "input_size": torch.tensor([[300, 300], [300, 300]], device=device, dtype=torch.int64),
            "output_size": torch.tensor([[100, 100], [100, 100]], device=device, dtype=torch.long),
        }
        if dtype == torch.bfloat16:
            # bfloat16 holds the ratio range as [0.8984, 1.1016], which moves the first crop by a pixel: the
            # reference is the float32 draw from that rounded range, rounded to bfloat16 (293 becomes 292). Generated by
            #   torch.manual_seed(42); ResizedCropGenerator((100, 100), torch.tensor([0.7, 1.3]).bfloat16().float(),
            #   torch.tensor([0.9, 1.1]).bfloat16().float())(torch.Size([2, 1, 300, 300]))["src"].bfloat16()
            expected["src"] = torch.tensor(
                [
                    [[12.0, 3.0], [292.0, 3.0], [292.0, 298.0], [12.0, 298.0]],
                    [[8.0, 22.0], [286.0, 22.0], [286.0, 298.0], [8.0, 298.0]],
                ],
                device=device,
                dtype=dtype,
            )
        assert res.keys() == expected.keys()
        assert_close(res["src"], expected["src"])
        assert_close(res["dst"], expected["dst"])
        assert_close(res["input_size"], expected["input_size"])

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        res = ResizedCropGenerator(
            (100, 100),
            torch.tensor([0.7, 1.3], device=device, dtype=dtype),
            torch.tensor([0.9, 1.1], device=device, dtype=dtype),
        )(torch.Size([2, 1, 300, 300]), same_on_batch=True)
        expected = {
            "src": torch.tensor(
                [
                    [[0.0, 9.0], [298.0, 9.0], [298.0, 287.0], [0.0, 287.0]],
                    [[0.0, 9.0], [298.0, 9.0], [298.0, 287.0], [0.0, 287.0]],
                ],
                device=device,
                dtype=dtype,
            ),
            "dst": torch.tensor(
                [
                    [[0.0, 0.0], [99.0, 0.0], [99.0, 99.0], [0.0, 99.0]],
                    [[0.0, 0.0], [99.0, 0.0], [99.0, 99.0], [0.0, 99.0]],
                ],
                device=device,
                dtype=dtype,
            ),
            "input_size": torch.tensor([[300, 300], [300, 300]], device=device, dtype=torch.int64),
            "output_size": torch.tensor([[100, 100], [100, 100]], device=device, dtype=torch.long),
        }
        assert res.keys() == expected.keys()
        assert_close(res["src"], expected["src"])
        assert_close(res["dst"], expected["dst"])
        assert_close(res["input_size"], expected["input_size"])


class TestRandomRectangleGen(RandomGeneratorBaseTests):
    @staticmethod
    def _assert_rectangle_parameters_in_bounds(params, batch_size, height, width, device, dtype):
        for name in ("xs", "ys", "widths", "heights", "values"):
            value = params[name]
            assert value.shape == (batch_size,), name
            assert value.device == device, name
            assert value.dtype == dtype, name
            assert bool(torch.isfinite(value).all()), name
        xs = params["xs"].to(torch.float64)
        ys = params["ys"].to(torch.float64)
        widths = params["widths"].to(torch.float64)
        heights = params["heights"].to(torch.float64)
        assert bool((xs >= 0).all() and (ys >= 0).all())
        assert bool((widths >= 1).all() and (heights >= 1).all())
        assert bool((xs + widths <= width).all())
        assert bool((ys + heights <= height).all())

    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("height", [200])
    @pytest.mark.parametrize("width", [300])
    @pytest.mark.parametrize("scale", [torch.tensor([0.7, 1.1])])
    @pytest.mark.parametrize("ratio", [torch.tensor([0.7, 1.1])])
    @pytest.mark.parametrize("value", [0])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(
        self,
        batch_size,
        height,
        width,
        scale,
        ratio,
        value,
        same_on_batch,
        device,
        dtype,
    ):
        RectangleEraseGenerator(
            scale=scale.to(device=device, dtype=dtype),
            ratio=ratio.to(device=device, dtype=dtype),
            value=value,
        )(torch.Size([batch_size, 1, height, width]), same_on_batch)

    @pytest.mark.parametrize(
        "height,width,scale,ratio,value",
        [
            (-100, 100, torch.tensor([0.7, 1.3]), torch.tensor([0.7, 1.3]), 0),
            (100, -100, torch.tensor([0.7, 1.3]), torch.tensor([0.7, 1.3]), 0),
            (100, -100, torch.tensor([0.7]), torch.tensor([0.7, 1.3]), 0),
            (100, 100, torch.tensor([0.7, 1.3, 1.5]), torch.tensor([0.7, 1.3]), 0),
            (100, 100, torch.tensor([0.7, 1.3]), torch.tensor([0.7]), 0),
            (100, 100, torch.tensor([0.7, 1.3]), torch.tensor([0.7, 1.3, 1.5]), 0),
            (100, 100, torch.tensor([0.7, 1.3]), torch.tensor([0.7, 1.3]), -1),
            (100, 100, torch.tensor([0.7, 1.3]), torch.tensor([0.7, 1.3]), 2),
            (
                100,
                100,
                torch.tensor([0.5, 0.7]),
                torch.tensor([0.7, 0.9]),
                torch.tensor(0.5),
            ),
        ],
    )
    def test_invalid_param_combinations(self, height, width, scale, ratio, value, device, dtype):
        batch_size = 8
        with pytest.raises((AssertionError, TypeError), match=r"height|width|value|scale|ratio"):
            RectangleEraseGenerator(
                scale=scale.to(device=device, dtype=dtype),
                ratio=ratio.to(device=device, dtype=dtype),
                value=value,
            )(torch.Size([batch_size, 1, height, width]))

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        width, height = 100, 150
        scale = torch.tensor([0.7, 1.3], device=device, dtype=dtype)
        ratio = torch.tensor([0.7, 1.3], device=device, dtype=dtype)
        value = 0.5
        res = RectangleEraseGenerator(
            scale=scale.to(device=device, dtype=dtype),
            ratio=ratio.to(device=device, dtype=dtype),
            value=value,
        )(torch.Size([2, 1, height, width]))
        expected = {
            "widths": torch.tensor([100, 100], device=device, dtype=dtype),
            "heights": torch.tensor([0, 0], device=device, dtype=dtype),
            "xs": torch.tensor([0, 0], device=device, dtype=dtype),
            "ys": torch.tensor([6, 8], device=device, dtype=dtype),
            "values": torch.tensor([0.5000, 0.5000], device=device, dtype=dtype),
        }
        assert res.keys() == expected.keys()
        assert_close(res["widths"], expected["widths"])
        assert_close(res["widths"], expected["widths"])
        assert_close(res["xs"], expected["xs"])
        assert_close(res["ys"], expected["ys"])
        assert_close(res["values"], expected["values"])

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        width, height = 100, 150
        scale = torch.tensor([0.7, 1.3], device=device, dtype=dtype)
        ratio = torch.tensor([0.7, 1.3], device=device, dtype=dtype)
        value = 0.5
        res = RectangleEraseGenerator(
            scale=scale.to(device=device, dtype=dtype),
            ratio=ratio.to(device=device, dtype=dtype),
            value=value,
        )(torch.Size([2, 1, height, width]), True)
        expected = {
            "widths": torch.tensor([100, 100], device=device, dtype=dtype),
            "heights": torch.tensor([0, 0], device=device, dtype=dtype),
            "xs": torch.tensor([0, 0], device=device, dtype=dtype),
            "ys": torch.tensor([10, 10], device=device, dtype=dtype),
            "values": torch.tensor([0.5000, 0.5000], device=device, dtype=dtype),
        }
        assert res.keys() == expected.keys()
        assert_close(res["widths"], expected["widths"])
        assert_close(res["widths"], expected["widths"])
        assert_close(res["xs"], expected["xs"])
        assert_close(res["ys"], expected["ys"])
        assert_close(res["values"], expected["values"])

    @pytest.mark.applies_to(
        devices=("cpu",), reason="This regression exercises the CPU sampler with half tensor parameters."
    )
    @pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_positions_stay_in_bounds(self, device, parameter_dtype):
        batch_size, height, width = 65536, 16, 16
        scale = torch.tensor((0.25, 0.25), device=device, dtype=parameter_dtype)
        ratio = torch.tensor((1.0, 1.0), device=device, dtype=parameter_dtype)
        generator = RectangleEraseGenerator(scale=scale, ratio=ratio, value=0.25)
        assert generator.uniform_sampler.low.dtype == torch.float32
        assert generator.uniform_sampler.low.device == device
        torch.manual_seed(0)
        params = generator(torch.Size([batch_size, 1, height, width]))
        self._assert_rectangle_parameters_in_bounds(params, batch_size, height, width, device, parameter_dtype)

    @pytest.mark.applies_to(
        devices=("cpu",), reason="This regression exercises the CPU sampler with half tensor parameters."
    )
    @pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_positions_stay_in_bounds_on_wide_image(self, device, parameter_dtype):
        batch_size, height, width = 1024, 4, 4096
        scale = torch.tensor((0.001, 0.001), device=device, dtype=parameter_dtype)
        ratio = torch.tensor((1.0, 1.0), device=device, dtype=parameter_dtype)
        generator = RectangleEraseGenerator(scale=scale, ratio=ratio, value=0.25)
        torch.manual_seed(0)
        params = generator(torch.Size([batch_size, 1, height, width]))
        self._assert_rectangle_parameters_in_bounds(params, batch_size, height, width, device, parameter_dtype)

    @pytest.mark.applies_to(devices=("cpu",), reason="This control records CPU sampler parity.")
    @pytest.mark.parametrize("parameter_dtype", [torch.float32, torch.float64])
    def test_float_positions_stay_in_bounds(self, device, parameter_dtype):
        batch_size, height, width = 32, 11, 19
        scale = torch.tensor((0.25, 0.25), device=device, dtype=parameter_dtype)
        ratio = torch.tensor((1.0, 1.0), device=device, dtype=parameter_dtype)
        torch.manual_seed(0)
        params = RectangleEraseGenerator(scale=scale, ratio=ratio, value=0.25)(
            torch.Size([batch_size, 1, height, width])
        )
        self._assert_rectangle_parameters_in_bounds(params, batch_size, height, width, device, parameter_dtype)

    @pytest.mark.applies_to(devices=("cpu",), reason="This control records CPU sampler parity.")
    @pytest.mark.parametrize(
        "requested_sampler_dtype, expected_sampler_dtype",
        [
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ],
    )
    def test_tuple_position_sampler_uses_safe_bounds(self, device, requested_sampler_dtype, expected_sampler_dtype):
        generator = RectangleEraseGenerator(scale=(0.25, 0.25), ratio=(1.0, 1.0))
        generator.set_rng_device_and_dtype(device, requested_sampler_dtype)
        assert generator.uniform_sampler.low.dtype == expected_sampler_dtype
        assert generator.uniform_sampler.high.dtype == expected_sampler_dtype
        assert generator.uniform_sampler.low.device == device
        assert generator.uniform_sampler.high.device == device

    @pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.bfloat16])
    def test_half_position_sampler_uses_selected_device(self, device, parameter_dtype):
        generator = RectangleEraseGenerator(
            scale=torch.tensor((0.25, 0.25), device=device, dtype=parameter_dtype),
            ratio=torch.tensor((1.0, 1.0), device=device, dtype=parameter_dtype),
        )
        generator.set_rng_device_and_dtype(device, parameter_dtype)
        assert generator.uniform_sampler.low.dtype == torch.float32
        assert generator.uniform_sampler.high.dtype == torch.float32
        assert generator.uniform_sampler.low.device == device
        assert generator.uniform_sampler.high.device == device

    @pytest.mark.applies_to(devices=("cpu",), reason="This control records CPU sampler parity.")
    def test_tuple_positions_stay_in_bounds(self, device):
        batch_size, height, width = 32, 11, 19
        torch.manual_seed(0)
        params = RectangleEraseGenerator(scale=(0.25, 0.25), ratio=(1.0, 1.0), value=0.25)(
            torch.Size([batch_size, 1, height, width])
        )
        self._assert_rectangle_parameters_in_bounds(params, batch_size, height, width, device, torch.float32)

    @pytest.mark.applies_to(
        devices=("cpu",), reason="This regression exercises the CPU sampler with half tensor parameters."
    )
    @pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_same_on_batch_preserves_rectangle(self, device, parameter_dtype):
        height, width = 16, 16
        scale = torch.tensor((0.25, 0.25), device=device, dtype=parameter_dtype)
        ratio = torch.tensor((1.0, 1.0), device=device, dtype=parameter_dtype)
        generator = RectangleEraseGenerator(scale=scale, ratio=ratio, value=0.25)
        torch.manual_seed(0)
        params = generator(torch.Size([2, 1, height, width]), same_on_batch=True)
        self._assert_rectangle_parameters_in_bounds(params, 2, height, width, device, parameter_dtype)
        for name in ("xs", "ys", "widths", "heights", "values"):
            assert torch.equal(params[name][0], params[name][1]), name


# A centre crop draws nothing, so it has no same_on_batch behaviour to pin and does not take the generator base.
class TestCenterCropGen:
    @pytest.mark.parametrize("batch_size", [0, 2])
    @pytest.mark.parametrize("height", [200])
    @pytest.mark.parametrize("width", [200])
    @pytest.mark.parametrize("size", [(100, 100)])
    def test_valid_param_combinations(self, batch_size, height, width, size):
        center_crop_generator(batch_size=batch_size, height=height, width=width, size=size)

    @pytest.mark.parametrize(
        "height,width,size",
        [
            (200, -200, (100, 100)),
            (-200, 200, (100, 100)),
            (100, 100, (120, 120)),
            (150, 100, (120, 120)),
            (100, 150, (120, 120)),
        ],
    )
    def test_invalid_param_combinations(self, height, width, size):
        batch_size = 2
        with pytest.raises(AssertionError):
            center_crop_generator(batch_size=batch_size, height=height, width=width, size=size)

    def test_random_gen(self, device):
        torch.manual_seed(42)
        res = center_crop_generator(batch_size=2, height=200, width=200, size=(120, 150))
        expected = {
            "src": torch.tensor(
                [
                    [[25, 40], [174, 40], [174, 159], [25, 159]],
                    [[25, 40], [174, 40], [174, 159], [25, 159]],
                ],
                device=device,
                dtype=torch.long,
            ),
            "dst": torch.tensor(
                [
                    [[0, 0], [149, 0], [149, 119], [0, 119]],
                    [[0, 0], [149, 0], [149, 119], [0, 119]],
                ],
                device=device,
                dtype=torch.long,
            ),
            "input_size": torch.tensor([[200, 200], [200, 200]], device=device, dtype=torch.long),
            "output_size": torch.tensor([[120, 150], [120, 150]], device=device, dtype=torch.long),
        }
        assert res.keys() == expected.keys()
        assert_close(res["src"].to(device=device), expected["src"])
        assert_close(res["dst"].to(device=device), expected["dst"])


class TestRandomMotionBlur(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_shared_kernel_size_4671(self, same_on_batch, device, dtype):
        torch.manual_seed(0)
        gen = MotionBlurGenerator(
            (3, 9),
            torch.tensor([-45.0, 45.0], device=device, dtype=dtype),
            torch.tensor([-1.0, 1.0], device=device, dtype=dtype),
        )
        params = gen(torch.Size([8]), same_on_batch=same_on_batch)
        sizes = params["ksize_factor"]
        assert sizes.shape == (8,)
        assert sizes.device == device
        assert sizes.dtype == torch.int32
        assert sizes.unique().numel() == 1
        for name in ("angle_factor", "direction_factor"):
            assert params[name].shape == (8,)
            assert params[name].device == device
            assert params[name].dtype == dtype
            assert (params[name].unique().numel() == 1) == same_on_batch

    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("kernel_size", [3, (3, 5)])
    @pytest.mark.parametrize("angle", [torch.tensor([10, 30])])
    @pytest.mark.parametrize("direction", [torch.tensor([-1, -1]), torch.tensor([1, 1])])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, batch_size, kernel_size, angle, direction, same_on_batch, device, dtype):
        MotionBlurGenerator(
            kernel_size=kernel_size,
            angle=angle.to(device=device, dtype=dtype),
            direction=direction.to(device=device, dtype=dtype),
        )(torch.Size([batch_size]), same_on_batch)

    @pytest.mark.parametrize(
        "kernel_size,angle,direction",
        [
            (4, torch.tensor([30, 100]), torch.tensor([-1, 1])),
            (1, torch.tensor([30, 100]), torch.tensor([-1, 1])),
            ((1, 2, 3), torch.tensor([30, 100]), torch.tensor([-1, 1])),
            (3, torch.tensor([30, 100]), torch.tensor([-2, 1])),
            (3, torch.tensor([30, 100]), torch.tensor([-1, 2])),
        ],
    )
    def test_invalid_param_combinations(self, kernel_size, angle, direction, device, dtype):
        with pytest.raises((AssertionError, ValueError), match=r"kernel_size|direction out of bounds"):
            MotionBlurGenerator(
                kernel_size=kernel_size,
                angle=angle.to(device=device, dtype=dtype),
                direction=direction.to(device=device, dtype=dtype),
            )(torch.Size([8]))

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        angle = torch.tensor([30, 90])
        direction = torch.tensor([-1, 1])
        res = MotionBlurGenerator(
            kernel_size=3,
            angle=angle.to(device=device, dtype=dtype),
            direction=direction.to(device=device, dtype=dtype),
        )(torch.Size([2]))
        expected = {
            "ksize_factor": torch.tensor([3, 3], device=device, dtype=torch.int32),
            "angle_factor": torch.tensor([82.9362, 84.9002], device=device, dtype=dtype),
            "direction_factor": torch.tensor([-0.2343, 0.9186], device=device, dtype=dtype),
        }
        assert res.keys() == expected.keys()
        assert_close(res["ksize_factor"], expected["ksize_factor"], rtol=1e-4, atol=1e-4)
        assert_close(res["angle_factor"], expected["angle_factor"], rtol=1e-4, atol=1e-4)
        assert_close(res["direction_factor"], expected["direction_factor"], rtol=1e-4, atol=1e-4)

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        angle = torch.tensor([30, 90])
        direction = torch.tensor([-1, 1])
        res = MotionBlurGenerator(
            kernel_size=3,
            angle=angle.to(device=device, dtype=dtype),
            direction=direction.to(device=device, dtype=dtype),
        )(torch.Size([2]), True)
        expected = {
            "ksize_factor": torch.tensor([3, 3], device=device, dtype=torch.int32),
            "angle_factor": torch.tensor([82.9362, 82.9362], device=device, dtype=dtype),
            "direction_factor": torch.tensor([0.8300, 0.8300], device=device, dtype=dtype),
        }
        assert res.keys() == expected.keys()
        assert_close(res["ksize_factor"], expected["ksize_factor"], rtol=1e-4, atol=1e-4)
        assert_close(res["angle_factor"], expected["angle_factor"], rtol=1e-4, atol=1e-4)
        assert_close(res["direction_factor"], expected["direction_factor"], rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("kernel_size, expected", [((3, 5), 5), ((5, 11), 11), ((11, 41), 41)])
    def test_kernel_size_draw_rounded_onto_the_open_end_stays_in_range_4599(self, kernel_size, expected, device, dtype):
        # The half-size sampler is uniform on [lo, hi + 1); the top float32 draw is
        # lo + (1 - 2**-24) * (hi + 1 - lo), which for these ranges lands exactly on hi + 1 and would
        # floor one odd size above the cap.  Drive the real sampler to that draw rather than swapping
        # in one production cannot build, so the pin records that the escape exists as well as that
        # the clamp catches it.  It is reachable from the default sampler about once in 2**24 draws.
        gen = MotionBlurGenerator(
            kernel_size=kernel_size, angle=torch.tensor([0.0, 0.0]), direction=torch.tensor([0.0, 0.0])
        )
        gen.set_rng_device_and_dtype(device, dtype)
        top = torch.nextafter(torch.ones(1, dtype=torch.float32), torch.zeros(1, dtype=torch.float32)).item()
        real_rand = torch.rand

        def _top_draw(*args: Any, **kwargs: Any) -> torch.Tensor:
            return torch.full_like(real_rand(*args, **kwargs), top)

        with patch("torch.rand", _top_draw):
            drawn = gen(torch.Size([4]))["ksize_factor"]
        assert drawn.tolist() == [expected] * 4

    def test_a_list_kernel_size_range_is_drawn_like_a_tuple_4599(self, device, dtype):
        # A two-element list is a range exactly as a tuple is: one kernel size shared by the batch, and
        # every odd size in the closed range drawn, the upper bound included.  A list used to raise
        # TypeError, and the shared-draw condition checked `tuple` only.
        torch.manual_seed(0)
        gen = MotionBlurGenerator(
            kernel_size=[3, 9], angle=torch.tensor([0.0, 0.0]), direction=torch.tensor([0.0, 0.0])
        )
        gen.set_rng_device_and_dtype(device, dtype)
        seen = set()
        for _ in range(200):
            drawn = gen(torch.Size([8]))["ksize_factor"]
            assert drawn.unique().numel() == 1, drawn.tolist()
            seen.add(int(drawn[0]))
        assert seen == {3, 5, 7, 9}
        with pytest.raises(ValueError, match=r"`kernel_size`\[0\] should be smaller than or equal to"):
            MotionBlurGenerator(kernel_size=[9, 3], angle=torch.tensor([0.0, 0.0]), direction=torch.tensor([0.0, 0.0]))

    def test_a_reversed_kernel_size_range_is_refused_4599(self, device, dtype):
        # A reversed pair used to be drawn silently as if ordered -- `(20, 3)` drew 3..19 -- and
        # `half_hi = max(half_lo, ...)` would turn it into a draw above BOTH bounds, so the ordering is
        # refused, as #4568 refuses it for RandomRain's closed integer ranges.
        # the generator builds its samplers in __post_init__, so this is a construction-time raise
        with pytest.raises(ValueError, match=r"`kernel_size`\[0\] should be smaller than or equal to"):
            MotionBlurGenerator(kernel_size=(20, 3), angle=torch.tensor([0.0, 0.0]), direction=torch.tensor([0.0, 0.0]))
        with pytest.raises(ValueError, match=r"`kernel_size`\[0\] should be smaller than or equal to"):
            RandomMotionBlur((20, 3), (0.0, 0.0), (0.0, 0.0), p=1.0)
        # the degenerate equal pair is not reversed and still draws
        ok = MotionBlurGenerator(kernel_size=(5, 5), angle=torch.tensor([0.0, 0.0]), direction=torch.tensor([0.0, 0.0]))
        ok.set_rng_device_and_dtype(device, dtype)
        assert ok(torch.Size([4]))["ksize_factor"].tolist() == [5, 5, 5, 5]


class TestRandomPosterizeGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("bits", [torch.tensor([0, 8])])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, batch_size, bits, same_on_batch):
        PosterizeGenerator(bits)(torch.Size([batch_size]), same_on_batch)

    @pytest.mark.parametrize(
        "bits",
        [
            (torch.tensor([-1, 1])),
            (torch.tensor([0, 9])),
            (torch.tensor([3])),
            ([0, 8],),
        ],
    )
    def test_invalid_param_combinations(self, bits, device, dtype):
        with pytest.raises(ValueError, match=r"bits.*(out of bounds|shall be)"):
            PosterizeGenerator(bits.to(device=device, dtype=dtype) if isinstance(bits, Tensor) else bits)(
                torch.Size([3])
            )

    def test_random_gen(self, device, dtype):
        torch.manual_seed(9)
        batch_size = 8
        res = PosterizeGenerator(bits=torch.tensor([0, 8], device=device, dtype=dtype))(torch.Size([batch_size]))
        expected = {"bits_factor": torch.tensor([5, 2, 4, 6, 8, 8, 2, 8], device=device, dtype=torch.int32)}
        assert res.keys() == expected.keys()
        assert_close(res["bits_factor"], expected["bits_factor"], rtol=1e-4, atol=1e-4)

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(9)
        batch_size = 8
        res = PosterizeGenerator(bits=torch.tensor([0, 8], device=device, dtype=dtype))(
            torch.Size([batch_size]), same_on_batch=True
        )
        expected = {"bits_factor": torch.tensor([5, 5, 5, 5, 5, 5, 5, 5], device=device, dtype=torch.int32)}
        assert res.keys() == expected.keys()
        assert_close(res["bits_factor"], expected["bits_factor"], rtol=1e-4, atol=1e-4)


class TestPlainUniformGenerator(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("sharpness", [torch.tensor([0.0, 1.0])])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, batch_size, sharpness, same_on_batch, device, dtype):
        PlainUniformGenerator(
            (sharpness.to(device=device, dtype=dtype), "sharpness", None, None),
            (sharpness.to(device=device, dtype=dtype), "sharpness_xx", 0.0, (0.0, 1.0)),
        )(torch.Size([batch_size, 1]), same_on_batch)

    @pytest.mark.parametrize("sharpness", [(torch.tensor([-1, 5])), (torch.tensor([3])), ([0, 1.0])])
    def test_invalid_param_combinations(self, sharpness, device, dtype):
        # Convert before the raises block so a list cannot fail on .to() instead of the duplicate name.
        sharpness = torch.as_tensor(sharpness, device=device, dtype=dtype)
        with pytest.raises(RuntimeError, match=r"factor name `sharpness` has already been registered"):
            PlainUniformGenerator(
                (sharpness.to(device=device, dtype=dtype), "sharpness", None, None),
                (
                    sharpness.to(device=device, dtype=dtype),
                    "sharpness",
                    0.0,
                    (0.0, 1.0),
                ),
            )(torch.Size([8, 1]))

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 8
        res = PlainUniformGenerator(
            (
                torch.tensor([0.0, 1.0], device=device, dtype=dtype),
                "sharpness_factor",
                None,
                None,
            )
        )(torch.Size([batch_size, 1]))
        expected = {
            "sharpness_factor": torch.tensor(
                [0.8823, 0.9150, 0.3829, 0.9593, 0.3904, 0.6009, 0.2566, 0.7936],
                device=device,
                dtype=dtype,
            )
        }
        assert res.keys() == expected.keys()
        assert_close(res["sharpness_factor"], expected["sharpness_factor"], rtol=1e-4, atol=1e-4)

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 8
        res = PlainUniformGenerator(
            (
                torch.tensor([0.0, 1.0], device=device, dtype=dtype),
                "sharpness_factor",
                None,
                None,
            )
        )(torch.Size([batch_size, 1]), True)
        expected = {
            "sharpness_factor": torch.tensor(
                [0.8823, 0.8823, 0.8823, 0.8823, 0.8823, 0.8823, 0.8823, 0.8823],
                device=device,
                dtype=dtype,
            )
        }
        assert res.keys() == expected.keys()
        assert_close(res["sharpness_factor"], expected["sharpness_factor"], rtol=1e-4, atol=1e-4)


class TestRandomMixUpGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("lambda_val", [None, torch.tensor([0.0, 1.0]), [0.0, 1.0]])
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(self, batch_size, p, lambda_val, same_on_batch, device, dtype):
        MixupGenerator(
            p=p,
            lambda_val=(lambda_val.to(device=device, dtype=dtype) if isinstance(lambda_val, (Tensor)) else lambda_val),
        )(torch.Size([batch_size, 3, 200, 200]), same_on_batch=same_on_batch)

    @pytest.mark.parametrize(
        "lambda_val",
        [
            (torch.tensor([-1, 1])),
            (torch.tensor([0, 2])),
            (torch.tensor([0, 0.5, 1])),
        ],
    )
    def test_invalid_param_combinations(self, lambda_val, device, dtype):
        with pytest.raises((TypeError, ValueError), match=r"lambda_val (out of bounds|should be)"):
            MixupGenerator(p=1.0, lambda_val=lambda_val.to(device=device, dtype=dtype))(
                torch.Size([8, 3, 200, 200]), same_on_batch=False
            )

    @pytest.mark.applies_to(
        devices=("cpu",),
        reason="Random number sequences differ between CPU and non-CPU devices; expected values computed on CPU",
    )
    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        batch_size = 8
        res = MixupGenerator(p=0.5, lambda_val=torch.tensor([0.0, 1.0], device=device, dtype=dtype))(
            torch.Size([batch_size, 3, 200, 200]), same_on_batch=False
        )
        expected = {
            "mixup_pairs": torch.tensor([6, 1, 0, 7, 2, 5, 3, 4], device=device, dtype=torch.long),
            "mixup_lambdas": torch.tensor(
                [0.0000, 0.0000, 0.5739, 0.0000, 0.6274, 0.0000, 0.4414, 0.0000],
                device=device,
                dtype=dtype,
            ),
        }
        assert res.keys() == expected.keys()
        assert_close(res["mixup_pairs"], expected["mixup_pairs"], rtol=1e-4, atol=1e-4)
        assert_close(res["mixup_lambdas"], expected["mixup_lambdas"], rtol=1e-4, atol=1e-4)

    @pytest.mark.applies_to(
        devices=("cpu",),
        reason="Random number sequences differ between CPU and non-CPU devices; expected values computed on CPU",
    )
    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(9)
        batch_size = 8
        res = MixupGenerator(p=0.999999, lambda_val=torch.tensor([0.0, 1.0], device=device, dtype=dtype))(
            torch.Size([batch_size, 3, 200, 200]), same_on_batch=True
        )
        expected = {
            "mixup_pairs": torch.tensor([4, 6, 7, 5, 0, 1, 3, 2], device=device, dtype=torch.long),
            "mixup_lambdas": torch.tensor(
                [0.3804, 0.3804, 0.3804, 0.3804, 0.3804, 0.3804, 0.3804, 0.3804],
                device=device,
                dtype=dtype,
            ),
        }
        assert res.keys() == expected.keys()
        assert_close(res["mixup_pairs"], expected["mixup_pairs"], rtol=1e-4, atol=1e-4)
        assert_close(res["mixup_lambdas"], expected["mixup_lambdas"], rtol=1e-4, atol=1e-4)


class TestRandomCutMixGen(RandomGeneratorBaseTests):
    @pytest.mark.parametrize("num_mix", [1, 3])
    @pytest.mark.parametrize("same_on_batch", [False, True])
    def test_empty_batch_parameters_4429(self, num_mix, same_on_batch, device, dtype):
        generator = CutmixGenerator(
            num_mix=num_mix,
            beta=torch.tensor(1.0, device=device, dtype=dtype),
            cut_size=torch.tensor([0.0, 1.0], device=device, dtype=dtype),
        )
        params = generator(torch.Size([0, 3, 7, 9]), same_on_batch=same_on_batch)

        assert params.keys() == {"mix_pairs", "crop_src", "image_shape"}
        assert params["mix_pairs"].shape == (num_mix, 0)
        assert params["mix_pairs"].dtype == torch.long
        assert params["mix_pairs"].device == device
        assert params["crop_src"].shape == (num_mix, 0, 4, 2)
        assert params["crop_src"].dtype == dtype
        assert params["crop_src"].device == device
        assert_close(params["image_shape"], torch.tensor([7, 9], device=device, dtype=dtype))

    @pytest.mark.parametrize("batch_size", [0, 1, 8])
    @pytest.mark.parametrize("width,height", [(200, 200)])
    # The small beta is 1e-2: Beta(1e-2, 1e-2) puts most draws of lambda next to 0 or 1, so the generator reaches
    # the full-size and the empty cut in every dtype. A tinier value does not: 1e-15 rounds to 0 in float16, which
    # Beta rejects, and torch samples exactly 0.5 from Beta(1e-15, 1e-15) in float32 and float64.
    # Every beta meets every cut_size, which clamps the lambda beta draws; p runs a Latin square over the two, so it
    # meets each of them, and num_mix alternates. Nine cases instead of the 54 of the full product.
    @pytest.mark.parametrize(
        "beta,cut_size,p,num_mix",
        [
            (beta, cut_size, (0, 0.5, 1.0)[(i + j) % 3], (1, 3)[(3 * i + j) % 2])
            for i, beta in enumerate([None, torch.tensor(1e-2), torch.tensor(1.0)])
            for j, cut_size in enumerate([None, torch.tensor([0.0, 1.0]), torch.tensor([0.3, 0.6])])
        ],
    )
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_valid_param_combinations(
        self,
        batch_size,
        p,
        width,
        height,
        num_mix,
        beta,
        cut_size,
        same_on_batch,
        device,
        dtype,
    ):
        CutmixGenerator(
            p=p,
            num_mix=num_mix,
            beta=(beta.to(device=device, dtype=dtype) if isinstance(beta, (Tensor)) else beta),
            cut_size=(cut_size.to(device=device, dtype=dtype) if isinstance(cut_size, (Tensor)) else cut_size),
        )(torch.Size([batch_size, 3, height, width]), same_on_batch=same_on_batch)

    @pytest.mark.parametrize(
        "width,height,num_mix,beta,cut_size",
        [
            (200, -200, 1, None, None),
            (-200, 200, 1, None, None),
            (200, 200, 0, None, None),
            (200, 200, 1.5, None, None),
            (200, 200, 1, torch.tensor([0.0, 1.0]), None),
            (200, 200, 1, None, torch.tensor([-1.0, 1.0])),
            (200, 200, 1, None, torch.tensor([0.0, 2.0])),
            (200, 200, 1, None, torch.tensor([1.0, 1.0])),
        ],
    )
    @pytest.mark.parametrize("same_on_batch", [True, False])
    def test_invalid_param_combinations(self, width, height, num_mix, beta, cut_size, same_on_batch, device, dtype):
        with pytest.raises((AssertionError, ValueError), match=r"height|width|num_mix|concentration|cut_size"):
            CutmixGenerator(
                p=0.5,
                num_mix=num_mix,
                beta=(beta.to(device=device, dtype=dtype) if isinstance(beta, (Tensor)) else beta),
                cut_size=(cut_size.to(device=device, dtype=dtype) if isinstance(cut_size, (Tensor)) else cut_size),
            )(torch.Size([8, 3, height, width]), same_on_batch=same_on_batch)

    def test_a_minimum_cut_size_of_one_is_rejected_by_name_4439(self, device, dtype):
        # kornia#4439: cut_size clamps lambda, so (1.0, 1.0) forced lambda = 1 and built an inverted,
        # zero-size box that silently made the augmentation an identity.
        with pytest.raises(ValueError, match="forces lambda = 1, which cuts nothing"):
            CutmixGenerator(cut_size=torch.tensor([1.0, 1.0], device=device, dtype=dtype))

    def test_a_larger_cut_size_gives_a_smaller_cut_4439(self, device, dtype):
        side = []
        for cut_size in ((0.1, 0.1), (0.9, 0.9)):
            torch.manual_seed(0)
            params = CutmixGenerator(cut_size=torch.tensor(cut_size, device=device, dtype=dtype), p=1.0)(
                torch.Size([4, 3, 60, 80])
            )
            box = params["crop_src"][0, 0]
            side.append(float(box[:, 0].max() - box[:, 0].min()))
        assert side[0] > side[1]

    def test_start_reaches_every_legal_position_uniformly_4730(self, device, dtype):
        # kornia#4730: starts were drawn from 0 .. side - cut - 2, so the last two legal starts were never drawn.
        torch.manual_seed(0)
        gen = CutmixGenerator(cut_size=torch.tensor([0.75, 0.75], device=device, dtype=dtype), p=1.0)
        crop = gen(torch.Size([3000, 1, 7, 10]))["crop_src"][0]
        # sqrt(1 - 0.75) = 0.5: every cut is 5 wide and 3 tall, so x starts 0..5 and y starts 0..4.
        assert ((crop[:, 1, 0] - crop[:, 0, 0] + 1) == 5).all()
        assert ((crop[:, 2, 1] - crop[:, 0, 1] + 1) == 3).all()
        for start, n_legal in ((crop[:, 0, 0], 6), (crop[:, 0, 1], 5)):
            counts = torch.bincount(start.long().cpu(), minlength=n_legal)
            assert counts.numel() == n_legal, counts  # no start past side - cut
            expected = len(start) / n_legal
            assert counts.min() > 0.8 * expected, counts
            assert counts.max() < 1.2 * expected, counts

    def test_start_stays_inside_when_the_draw_rounds_to_one_4730(self, device, dtype, monkeypatch):
        # A float16/bfloat16 parameter dtype rounds a float32 draw above 1 - 2**-12 (float16) or 1 - 2**-9
        # (bfloat16) to exactly 1.0, and MPS half-precision rand can return 1.0; floor(1.0 * (side - cut + 1)) is one
        # past the last legal start, so the generator must clamp it.
        rand = torch.rand
        monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.ones_like(rand(*args, **kwargs)))
        gen = CutmixGenerator(cut_size=torch.tensor([0.75, 0.75], device=device, dtype=dtype), p=1.0)
        crop = gen(torch.Size([2, 1, 7, 10]))["crop_src"]
        # 5 x 3 cut in a 10 x 7 image: the last legal start is (5, 4).
        box = torch.tensor([[5.0, 4.0], [9.0, 4.0], [9.0, 6.0], [5.0, 6.0]], device=device, dtype=dtype)
        assert_close(crop, box.expand_as(crop), rtol=0.0, atol=0.0)

    def test_random_gen(self, device, dtype):
        torch.manual_seed(42)
        image_shape = torch.Size([8, 3, 200, 200])
        res = CutmixGenerator(
            p=0.5,
            num_mix=1,
            beta=torch.tensor(1.0, device=device, dtype=dtype),
            cut_size=torch.tensor([0.0, 1.0], device=device, dtype=dtype),
        )(image_shape, same_on_batch=False)

        expected = {
            "mix_pairs": torch.tensor([[1, 7, 5, 3, 6, 4, 2, 0]], device=device, dtype=torch.long),
            "crop_src": torch.tensor(
                [
                    [
                        [[48.0, 49.0], [47.0, 49.0], [47.0, 48.0], [48.0, 48.0]],
                        [[31.0, 131.0], [30.0, 131.0], [30.0, 130.0], [31.0, 130.0]],
                        [[58.0, 46.0], [182.0, 46.0], [182.0, 170.0], [58.0, 170.0]],
                        [[59.0, 74.0], [58.0, 74.0], [58.0, 73.0], [59.0, 73.0]],
                        [[55.0, 55.0], [186.0, 55.0], [186.0, 186.0], [55.0, 186.0]],
                        [[76.0, 168.0], [75.0, 168.0], [75.0, 167.0], [76.0, 167.0]],
                        [[29.0, 5.0], [192.0, 5.0], [192.0, 168.0], [29.0, 168.0]],
                        [[22.0, 46.0], [21.0, 46.0], [21.0, 45.0], [22.0, 45.0]],
                    ]
                ],
                device=device,
                dtype=dtype,
            ),
            "image_shape": image_shape,
        }
        assert res.keys() == expected.keys(), res.keys()
        assert_close(res["mix_pairs"], expected["mix_pairs"], rtol=1e-4, atol=1e-4)
        # The start is computed in the parameter dtype: float16 and bfloat16 keep 11 and 8 significant bits, so
        # ``floor(u * span)`` can land one pixel from the float32 literal.
        half = dtype in (torch.float16, torch.bfloat16)
        tolerance = {"rtol": 0.0, "atol": 1.0} if half else {"rtol": 1e-4, "atol": 1e-4}
        assert_close(res["crop_src"], expected["crop_src"], **tolerance)

    def test_same_on_batch(self, device, dtype):
        torch.manual_seed(42)
        image_shape = torch.Size([2, 3, 200, 200])
        res = CutmixGenerator(
            p=0.5,
            num_mix=1,
            beta=torch.tensor(1.0, device=device, dtype=dtype),
            cut_size=torch.tensor([0.0, 1.0], device=device, dtype=dtype),
        )(image_shape, same_on_batch=True)
        expected = {
            "mix_pairs": torch.tensor([[1, 0]], device=device, dtype=torch.long),
            "crop_src": torch.tensor(
                [
                    [
                        [[115, 53], [114, 53], [114, 52], [115, 52]],
                        [[115, 53], [114, 53], [114, 52], [115, 52]],
                    ]
                ],
                device=device,
                dtype=dtype,
            ),
            "image_shape": image_shape,
        }
        assert res.keys() == expected.keys(), res.keys()
        assert_close(res["mix_pairs"], expected["mix_pairs"], rtol=1e-4, atol=1e-4)
        assert_close(res["crop_src"], expected["crop_src"], rtol=1e-4, atol=1e-4)


class TestGaussianBlurGenBufferHygiene:
    # `sigma` used to be a plain attribute when passed as a Tensor -- invisible to
    # state_dict() and to Module.to()/.half()/.cuda() (make_samplers compensated with
    # its own inline `.to()`, so this was never a crash risk, just missing buffer
    # hygiene). A plain (min, max) tuple of Python floats has no device/dtype and stays
    # a plain attribute, which is correct.
    def test_tensor_sigma_is_a_registered_buffer(self, device, dtype):
        gen = RandomGaussianBlurGenerator(sigma=torch.tensor([0.1, 2.0]))
        # persistent=False -> visible via named_buffers() but excluded from
        # state_dict(), as in the buffer fixes #4079 and #4319 (keeps checkpoint
        # keys unchanged); not every kornia buffer is non-persistent.
        assert "sigma" in dict(gen.named_buffers())
        assert "sigma" not in gen.state_dict()

        # RandomGeneratorBase.to() is a special-cased override (see its own "TODO:
        # refine the logic with module.to()") that only rebuilds sigma_sampler via
        # make_samplers() -- it never calls nn.Module.to(), so calling it directly on
        # a standalone generator does NOT exercise the buffer-move machinery this fix
        # relies on. The real path this fix targets is a PARENT module's .to()/.half(),
        # which nn.Module recurses into via `_apply()` (not `.to()`) on every
        # submodule -- including this generator when assigned as `_param_generator`,
        # exactly how RandomGaussianBlur uses it. Exercise that real path directly.
        aug = RandomGaussianBlur((3, 3), sigma=torch.tensor([0.1, 2.0]))
        moved = aug.to(device=device, dtype=dtype)
        moved_sigma = moved._param_generator.sigma
        assert moved_sigma.device == torch.tensor(0.0, device=device).device
        assert moved_sigma.dtype == dtype

    def test_tuple_sigma_stays_a_plain_attribute(self):
        gen = RandomGaussianBlurGenerator(sigma=(0.1, 2.0))
        assert "sigma" not in dict(gen.named_buffers())
        assert gen.sigma == (0.1, 2.0)


class TestPlanckianJitterGenerator:
    # The half dtypes are named rather than taken from the fixture so the pins run on the default float32
    # legs too; the device comes from the fixture so the MPS leg draws on MPS.
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_index_sampler_stays_float32_for_half_precision(self, device, half_dtype):
        # The draw is truncated to a table index. Half-precision torch.rand on MPS
        # can return exactly 1.0, which gave an index one past the end (#4553).
        generator = PlanckianJitterGenerator([0, 25])
        generator.set_rng_device_and_dtype(device, half_dtype)
        assert generator.pl_idx_dist.low.dtype == torch.float32
        assert generator.pl_idx_dist.high.dtype == torch.float32
        assert generator.pl_idx_dist.low.device.type == device.type

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_index_sampler_follows_full_precision_dtype(self, dtype):
        generator = PlanckianJitterGenerator([0, 25])
        generator.set_rng_device_and_dtype(torch.device("cpu"), dtype)
        assert generator.pl_idx_dist.low.dtype == dtype

    # CPU half torch.rand never returns 1.0, so this only discriminates on the MPS leg: there, with a
    # half-precision sampler, 2**16 draws give about 16 (float16) and 128 (bfloat16) indices equal to 25.
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_indices_in_range(self, device, half_dtype):
        generator = PlanckianJitterGenerator([0, 25])
        generator.set_rng_device_and_dtype(device, half_dtype)
        torch.manual_seed(0)
        idx = generator(torch.Size([1 << 16, 3, 4, 4]))["idx"]
        assert idx.dtype == torch.long
        assert idx.device.type == device.type
        assert int(idx.min()) >= 0
        assert int(idx.max()) < 25


# The four generators that truncate a Uniform(0, 1) draw to a crop or patch start. Each case builds a
# fresh generator and gives the batch shape of an 8-pixel-wide input that a size-4 crop or patch fits
# in exactly five ways per axis.
_POSITION_SAMPLER_CASES = [
    pytest.param(lambda: CropGenerator((4, 4)), torch.Size([1 << 16, 1, 8, 8]), id="crop"),
    pytest.param(
        lambda: ResizedCropGenerator((4, 4), (0.25, 0.25), (1.0, 1.0)),
        torch.Size([1 << 16, 1, 8, 8]),
        id="resized_crop",
    ),
    pytest.param(lambda: CropGenerator3D((4, 4, 4)), torch.Size([1 << 16, 1, 8, 8, 8]), id="crop3d"),
    pytest.param(lambda: PatchMixGenerator(patch_size=4), torch.Size([1 << 16, 1, 8, 8]), id="patchmix"),
]


# The three crop generators with a half-precision ``size``, ``scale`` or ``ratio`` tensor. The parameter dtype
# follows the tensor while the draw stays float32, so the start used to be computed in half precision.
_HALF_PARAMETER_CASES = [
    pytest.param(
        lambda device, dtype: CropGenerator(torch.full((1 << 16, 2), 4.0, device=device, dtype=dtype)),
        torch.Size([1 << 16, 1, 8, 8]),
        id="crop",
    ),
    pytest.param(
        lambda device, dtype: ResizedCropGenerator(
            (4, 4),
            torch.tensor([0.25, 0.25], device=device, dtype=dtype),
            torch.tensor([1.0, 1.0], device=device, dtype=dtype),
        ),
        torch.Size([1 << 16, 1, 8, 8]),
        id="resized_crop",
    ),
    pytest.param(
        lambda device, dtype: CropGenerator3D(torch.full((1 << 16, 3), 4.0, device=device, dtype=dtype)),
        torch.Size([1 << 16, 1, 8, 8, 8]),
        id="crop3d",
    ),
]


class TestHalfPrecisionPositionSamplers:
    # The half dtypes are named rather than taken from the fixture so the pins run on the default float32
    # legs too; the device comes from the fixture so the MPS leg draws on MPS.
    @pytest.mark.parametrize("make_generator,batch_shape", _POSITION_SAMPLER_CASES)
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_position_sampler_stays_float32_for_half_precision(self, make_generator, batch_shape, device, half_dtype):
        # The draw is truncated to a start position. Half-precision torch.rand on MPS can return
        # exactly 1.0, which put the start one past the last valid position (#4553).
        generator = make_generator()
        generator.set_rng_device_and_dtype(device, half_dtype)
        assert generator.rand_sampler.low.dtype == torch.float32
        assert generator.rand_sampler.high.dtype == torch.float32
        assert generator.rand_sampler.low.device.type == device.type
        assert generator.rand_sampler.high.device.type == device.type

    @pytest.mark.parametrize("make_generator,batch_shape", _POSITION_SAMPLER_CASES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_position_sampler_follows_full_precision_dtype(self, make_generator, batch_shape, dtype):
        generator = make_generator()
        generator.set_rng_device_and_dtype(torch.device("cpu"), dtype)
        assert generator.rand_sampler.low.dtype == dtype
        assert generator.rand_sampler.high.dtype == dtype

    # CPU half torch.rand never returns 1.0, so this only discriminates on the MPS leg: there, with a
    # half-precision sampler, 2**16 draws put about 16 (float16) or 128 (bfloat16) starts per axis one
    # past the edge.
    @pytest.mark.parametrize("make_generator,batch_shape", _POSITION_SAMPLER_CASES)
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_starts_stay_in_range(self, make_generator, batch_shape, device, half_dtype):
        generator = make_generator()
        generator.set_rng_device_and_dtype(device, half_dtype)
        torch.manual_seed(0)
        params = generator(batch_shape)
        # PatchMix gives (B, 2) patch starts, and the far corner of a size-4 patch is 3 pixels on; the other
        # generators give (B, 4, 2) or (B, 8, 3) crop corners in pixel coordinates.
        last_covered = params["patch_coords"] + 3 if isinstance(generator, PatchMixGenerator) else params["src"]
        assert int(last_covered.min()) >= 0
        assert int(last_covered.max()) < 8

    # A half ``size``, ``scale`` or ``ratio`` tensor makes the parameter dtype half while the draw stays float32.
    # Cast to half before it was scaled, about 30 (float16) or 270 (bfloat16) of 2**16 draws rounded up to 1.0 and
    # put the start one past the last valid position (#5052).
    @pytest.mark.parametrize("make_generator,batch_shape", _HALF_PARAMETER_CASES)
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_half_precision_parameters_keep_starts_in_range(self, make_generator, batch_shape, device, half_dtype):
        generator = make_generator(device, half_dtype)
        generator.set_rng_device_and_dtype(device, half_dtype)
        torch.manual_seed(0)
        src = generator(batch_shape)["src"]
        assert src.dtype == half_dtype
        assert int(src.min()) >= 0
        assert int(src.max()) < 8

    # With ``same_on_batch`` the batch shares one draw, so a large batch never reaches the rare draw above. Pin the
    # draw to the largest float32 below 1 instead: rounded to half precision it is 1.0, and the start was 5, not 4.
    @pytest.mark.parametrize("same_on_batch", [False, True])
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("ndim", [2, 3])
    def test_draw_below_one_keeps_the_last_start(self, device, half_dtype, same_on_batch, ndim):
        if ndim == 2:
            generator = CropGenerator(torch.full((2, 2), 4.0, device=device, dtype=half_dtype))
        else:
            generator = CropGenerator3D(torch.full((2, 3), 4.0, device=device, dtype=half_dtype))
        generator.set_rng_device_and_dtype(device, half_dtype)
        draw = torch.tensor(1.0 - 2.0**-24, device=device, dtype=torch.float32)
        generator.rand_sampler = torch.distributions.Uniform(draw, draw, validate_args=False)
        src = generator(torch.Size([2, 1, *([8] * ndim)]), same_on_batch)["src"]
        assert src[:, 0].tolist() == [[4.0] * ndim] * 2


class TestIndexPermutationsInHalfPrecision:
    # The ColorJiggle order and the MixUp pairs are index permutations, drawn as int64 whatever the sampling dtype.
    # CUDA has no bfloat16 randperm, so a generator moved to bfloat16 -- directly, or by a container's or a model's
    # .to() -- raised there; the CPU legs pin the dtype and the permutation. torch draws the same permutation for
    # every dtype, so full-precision draws are unchanged.
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_color_jiggle_order_is_an_int64_permutation(self, device, half_dtype):
        generator = ColorJiggleGenerator(0.1, 0.1, 0.1, 0.1)
        generator.set_rng_device_and_dtype(device, half_dtype)
        order = generator(torch.Size([2, 3, 4, 4]))["order"]
        assert order.dtype == torch.int64
        assert sorted(order.tolist()) == [0, 1, 2, 3]

    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_mixup_pairs_are_an_int64_permutation(self, device, half_dtype):
        generator = MixupGenerator(p=1.0)
        generator.set_rng_device_and_dtype(device, half_dtype)
        pairs = generator(torch.Size([5, 3, 4, 4]))["mixup_pairs"]
        assert pairs.dtype == torch.int64
        assert sorted(pairs.tolist()) == [0, 1, 2, 3, 4]

    def test_full_precision_orders_are_unchanged(self):
        # Recorded on CPU float32 with the generator's former float32 randperm: the int64 draw is the same.
        generator = ColorJiggleGenerator(0.1, 0.1, 0.1, 0.1)
        torch.manual_seed(0)
        orders = [generator(torch.Size([2, 3, 4, 4]))["order"].tolist() for _ in range(5)]
        assert orders == [[1, 0, 3, 2], [1, 3, 0, 2], [1, 0, 3, 2], [3, 2, 0, 1], [1, 2, 3, 0]]


class TestBetaSamplersInHalfPrecision:
    # torch draws Beta through Dirichlet, which has no CPU half-precision kernel, so a CutMix or PatchMix generator
    # moved to float16 or bfloat16 -- set_rng_device_and_dtype, or .to() on the augmentation or on a module holding it
    # -- raised "dirichlet not implemented for 'Half'" on every draw. The Beta sampler now draws in float32 for half
    # precision, as the position samplers do (#4553).
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "make_generator,batch_shape",
        [
            (lambda: CutmixGenerator(p=1.0), torch.Size([4, 3, 16, 16])),
            (lambda: PatchMixGenerator(patch_size=4), torch.Size([4, 3, 16, 16])),
        ],
        ids=["CutmixGenerator", "PatchMixGenerator"],
    )
    def test_beta_draws_in_half_precision(self, device, half_dtype, make_generator, batch_shape):
        generator = make_generator()
        generator.set_rng_device_and_dtype(device, half_dtype)
        assert generator.beta_sampler.concentration1.dtype == torch.float32
        torch.manual_seed(0)
        params = generator(batch_shape)
        for value in params.values():
            if value.is_floating_point():
                assert torch.isfinite(value).all()

    # 1e5 overflows float16 and 1e-8 underflows it. A float16 round trip turned the first into an inf concentration,
    # whose draws are all ~0 (a full-image cut instead of a lambda near 0.5), and the second into 0, which Beta rejects.
    @pytest.mark.parametrize("beta", [1e5, 1e-8])
    @pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
    def test_cutmix_beta_outside_half_range_keeps_its_value(self, device, half_dtype, beta):
        generator = CutmixGenerator(beta=beta, p=1.0)
        generator.set_rng_device_and_dtype(device, half_dtype)
        expected = torch.tensor(beta, device=device, dtype=torch.float32)
        assert torch.equal(generator.beta_sampler.concentration1, expected)
        assert torch.equal(generator.beta_sampler.concentration0, expected)
        if beta > 1:
            torch.manual_seed(0)
            draws = generator.beta_sampler.sample((64,))
            assert ((draws - 0.5).abs() < 0.02).all()

    @pytest.mark.parametrize("dtype_", [torch.float32, torch.float64])
    def test_beta_sampler_follows_full_precision(self, dtype_):
        generator = CutmixGenerator(p=1.0)
        generator.set_rng_device_and_dtype(torch.device("cpu"), dtype_)
        assert generator.beta_sampler.concentration1.dtype == dtype_


class TestTruncateToStart:
    # The largest float32 below 1 rounds to 1.0 in float16 and in bfloat16, the largest float64 below 1 rounds to
    # 1.0 in float32. The start has to stay at the last valid position and come back in the extent's dtype.
    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["draw_dtype"] == torch.float64),
        reason="MPS has no float64.",
    )
    @pytest.mark.parametrize(
        "draw_dtype,extent_dtype",
        [(torch.float32, torch.float16), (torch.float32, torch.bfloat16), (torch.float64, torch.float32)],
    )
    def test_draw_below_one_stays_in_range(self, device, draw_dtype, extent_dtype):
        draw = torch.tensor([0.0, 0.5, 1.0 - torch.finfo(draw_dtype).eps / 2], device=device, dtype=draw_dtype)
        extent = torch.tensor(5.0, device=device, dtype=extent_dtype)
        start = _truncate_to_start(draw, extent)
        assert start.dtype == extent_dtype
        assert start.device.type == device.type
        assert start.tolist() == [0.0, 2.0, 4.0]

    def test_same_dtype_matches_the_plain_formula(self, device, dtype):
        torch.manual_seed(0)
        draw = torch.rand(1 << 12, device=device, dtype=dtype)
        extent = torch.randint(1, 100, (1 << 12,), device=device).to(dtype)
        assert torch.equal(_truncate_to_start(draw, extent), (draw * extent).floor())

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

import pytest
import torch

import kornia.augmentation as K
from kornia.core.exceptions import InputRankError

from testing.base import BaseTester


class TestNestedVolumeSequential(BaseTester):
    @staticmethod
    def _sequence(container):
        return K.AugmentationSequential(container(container(K.RandomHorizontalFlip3D(p=1.0))))

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("input_rank", [3, 5])
    def test_nested_volume_output_and_replay(self, container, input_rank, device, dtype):
        shape = (3, 4, 6) if input_rank == 3 else (2, 1, 3, 4, 6)
        image = torch.arange(torch.Size(shape).numel(), device=device, dtype=dtype).reshape(shape) / 143.0
        image.requires_grad_()
        sequence = self._sequence(container)

        output = sequence(image)
        params = sequence._params

        expected = image.flip(-1)
        if input_rank == 3:
            expected = expected[None, None]
        self.assert_close(output, expected)
        output.sum().backward()
        self.assert_close(image.grad, torch.ones_like(image))
        # Reflection of x about the center of a width-6 volume, leaving y and z unchanged.
        matrix = image.new_tensor(
            [[-1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
        self.assert_close(sequence.transform_matrix, matrix.expand(output.shape[0], 4, 4))
        self.assert_close(
            sequence.identity_matrix(output), torch.eye(4, device=device, dtype=dtype).expand(output.shape[0], 4, 4)
        )
        leaf = params[0].data[0].data[0].data
        assert leaf["forward_input_shape"].tolist() == list(output.shape)

        sequence(torch.zeros(1, 1, 2, 3, 4, device=device, dtype=dtype))
        self.assert_close(sequence(image.detach(), params=params), expected.detach())
        self.assert_close(self._sequence(container)(image.detach(), params=params), expected.detach())

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("replay", [False, True])
    def test_nested_volume_rejects_ambiguous_4d_input(self, container, replay, device, dtype):
        sequence = self._sequence(container)
        params = sequence.forward_parameters(torch.Size((2, 1, 3, 4, 6))) if replay else None
        image = torch.zeros(2, 1, 4, 6, device=device, dtype=dtype)

        with pytest.raises(InputRankError, match=r"\(B, C, D, H, W\)"):
            sequence(image, params=params)

    @pytest.mark.parametrize("video", [False, True])
    def test_image_and_video_layouts_are_preserved(self, video, device, dtype):
        child = K.RandomHorizontalFlip(p=1.0)
        nested = K.VideoSequential(child, data_format="BTCHW") if video else K.ImageSequential(child)
        sequence = K.AugmentationSequential(nested)
        shape = (2, 3, 1, 4, 6) if video else (2, 1, 4, 6)
        image = torch.arange(torch.Size(shape).numel(), device=device, dtype=dtype).reshape(shape)

        self.assert_close(sequence(image), image.flip(-1))

    def test_nested_volume_dynamo(self, device, dtype, torch_optimizer):
        sequence = self._sequence(K.AugmentationSequential)
        image = torch.arange(72, device=device, dtype=dtype).reshape(1, 1, 3, 4, 6)

        self.assert_close(torch_optimizer(sequence)(image), image.flip(-1))

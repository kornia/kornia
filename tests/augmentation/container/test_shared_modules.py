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
from kornia.constants import DataKey
from kornia.core._compat import torch_version_lt
from kornia.enhance import Normalize

from testing.base import BaseTester


@pytest.mark.usefixtures("restore_torch_rng")
class TestSharedSequentialModules(BaseTester):
    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("random_apply", [False, True])
    def test_shared_module_runs_at_each_position(self, container, random_apply, device, dtype):
        # Applying the same scalar convolution twice gives w**2 * x. For w=2 and 24 unit pixels,
        # d(sum(output))/dw = 2*w*24 = 96; copying the module would lose this shared gradient.
        shared = torch.nn.Conv2d(1, 1, 1, bias=False).to(device=device, dtype=dtype)
        with torch.no_grad():
            shared.weight.fill_(2.0)
        sequence = container(shared, shared, random_apply=random_apply)
        image = torch.ones(2, 1, 3, 4, device=device, dtype=dtype, requires_grad=True)

        output = sequence(image)
        params = sequence._params

        self.assert_close(output, torch.full_like(image, 4.0))
        assert sorted(param.name for param in params) == ["Conv2d_0", "Conv2d_1"]
        assert sequence[0] is sequence[1] is shared
        output.sum().backward()
        self.assert_close(image.grad, torch.full_like(image, 4.0))
        self.assert_close(shared.weight.grad, torch.full_like(shared.weight, 96.0))
        self.assert_close(sequence(image.detach(), params=params), output.detach())

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    def test_weights_can_select_a_later_shared_position(self, container, device, dtype):
        shared = Normalize(0.0, 2.0)
        sequence = container(shared, shared, random_apply=1, random_apply_weights=[0.0, 1.0])
        image = torch.ones(1, 1, 2, 2, device=device, dtype=dtype)

        output = sequence(image)

        self.assert_close(output, torch.full_like(image, 0.5))
        assert [param.name for param in sequence._params] == ["Normalize_1"]
        self.assert_close(sequence(image, params=sequence._params), output)

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    def test_shared_geometric_module_keeps_each_parameter_draw(self, container, device, dtype):
        if device.type == "mps" and torch_version_lt(2, 6, 0):
            pytest.skip("torch 2.5.1 MPS inverse of expanded matrices can abort the process")
        shared = K.RandomAffine(90.0, resample="nearest", p=1.0)
        sequence = container(shared, shared)
        image = torch.arange(25, device=device, dtype=dtype).reshape(1, 1, 5, 5) / 24.0
        params = sequence.forward_parameters(image.shape)
        assert [param.name for param in params] == ["RandomAffine_0", "RandomAffine_1"]
        assert params[0].data is not params[1].data
        params[0].data["angle"].fill_(90.0)
        params[1].data["angle"].fill_(-90.0)

        output = sequence(image, params=params)

        # Opposite quarter turns on a square cancel exactly under nearest-neighbor sampling.
        self.assert_close(output, image)
        self.assert_close(sequence.inverse(output, params=params), image)
        if container is K.AugmentationSequential:
            self.assert_close(sequence.transform_matrix, torch.eye(3, device=device, dtype=dtype)[None])
            keypoints = torch.tensor([[[1.0, 2.0], [3.0, 1.0]]], device=device, dtype=dtype)
            self.assert_close(sequence(keypoints, params=params, data_keys=["keypoints"]), keypoints)
        else:
            self.assert_close(
                sequence.get_transformation_matrix(image, params=params, recompute=True),
                torch.eye(3, device=device, dtype=dtype)[None],
            )
        # A later direct child call must not change the earlier sequence's explicit replay.
        shared(image)
        self.assert_close(sequence(image, params=params), output)

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    @pytest.mark.parametrize("mask_list", [False, True])
    def test_nested_shared_geometry_follows_each_image_call(self, container, mask_list, device, dtype):
        class CenterPeak(K.RandomAffine):
            def compute_transformation(self, input, params, flags):
                peak = input.sum(dim=(1, 2)).argmax(dim=-1)
                matrix = self.identity_matrix(input).clone()
                matrix[:, 0, 2] = input.shape[-1] // 2 - peak
                return matrix

        # The first draw moves the bright column from 2 to 4. The second sees it already centered.
        # Recomputing the first matrix from shape and params alone cannot recover its input pixels.
        shared = CenterPeak(0.0, resample="nearest", align_corners=True, p=1.0)
        seq = K.AugmentationSequential(container(shared, shared), data_keys=["input", "mask", "keypoints", "bbox_xyxy"])
        image = torch.zeros(1, 1, 9, 9, device=device, dtype=dtype)
        image[..., 3:6, 2] = 1
        mask = image.long()
        points = image.new_tensor([[[2, 4]]])
        boxes = image.new_tensor([[[1, 3, 3, 5]]])

        result, labels, moved, bounds = seq(image, [mask] if mask_list else mask, points, boxes)

        expected = torch.zeros_like(image)
        expected[..., 3:6, 4] = 1
        self.assert_close(result, expected)
        self.assert_close(labels[0] if mask_list else labels, expected.long())
        self.assert_close(moved, points.new_tensor([[[4, 4]]]))
        self.assert_close(bounds, boxes.new_tensor([[[3, 3, 5, 5]]]))
        self.assert_close(seq.transform_matrix, image.new_tensor([[[1, 0, 2], [0, 1, 0], [0, 0, 1]]]))

    def test_repeated_resize_keypoint_uses_the_image_draw(self, device, dtype):
        # The image override maps x=1 to (1 + 0.5) * 3 - 0.5 = 4. Reconstructing the first
        # matrix with the child's default align_corners=True would give 1 * 26 / 8 = 3.25.
        nested = K.ImageSequential(K.Resize((27, 27)), random_apply=2)
        seq = K.AugmentationSequential(
            nested, data_keys=["input", "keypoints"], extra_args={DataKey.INPUT: {"align_corners": False}}
        )
        image = torch.zeros(1, 1, 9, 9, device=device, dtype=dtype)
        image[..., 1, 1] = 1
        result, point = seq(image, image.new_tensor([[[1.0, 1.0]]]))
        assert result.argmax().item() == 4 * 27 + 4
        self.assert_close(point, point.new_tensor([[[4.0, 4.0]]]))

    def test_repeated_affine_mask_uses_the_image_draw(self, device, dtype):
        # The first displacement rounds to 0.5 in half precision. The integer mask is sampled in at
        # least float32, so rebuilding the matrix for it can put nearest samples on the other side of a tie.
        affine = K.RandomAffine(0.0, translate=(0.2, 0.2), resample="nearest", align_corners=True, p=1.0)
        nested = K.AugmentationSequential(affine, random_apply=2)
        seq = K.AugmentationSequential(nested, data_keys=["input", "mask"])
        image = (torch.arange(33, device=device) % 2).expand(1, 1, 33, 33).to(dtype)
        params = seq.forward_parameters(image.shape)
        first, second = params[0].data
        first.data["translations"].zero_()
        first.data["translations"][:, 0] = 0.5001
        second.data["translations"].zero_()

        result, mask = seq(image, image.long(), params=params)

        self.assert_close(mask, result.long())
        assert nested._params is params[0].data
        first.data["translations"].zero_()
        self.assert_close(seq(image.long(), params=params, data_keys=["mask"]), image.long())

    def test_shared_module_at_each_patch_location(self, device, dtype):
        shared = K.Normalize(0.0, 2.0)
        sequence = K.PatchSequential(shared, shared, grid_size=(1, 2), random_apply=False, padding="valid")
        image = torch.ones(2, 1, 2, 4, device=device, dtype=dtype)

        output = sequence(image)

        self.assert_close(output, torch.full_like(image, 0.5))
        assert [item.param.name for item in sequence._params] == ["Normalize_0", "Normalize_1"]
        self.assert_close(sequence(image, params=sequence._params), output)

    def test_nested_shape_tracking_reads_a_later_shared_position(self, device, dtype):
        shared = K.PadTo((6, 8))
        nested = K.ImageSequential(shared, K.CenterCrop((2, 4)), shared)
        sequence = K.ImageSequential(nested, K.CenterCrop((4, 6)))
        image = torch.ones(2, 1, 4, 6, device=device, dtype=dtype)

        output = sequence(image)

        assert output.shape == (2, 1, 4, 6)
        assert sequence._params[1].data["forward_input_shape"].tolist() == [2, 1, 6, 8]
        # PadTo adds zeros below/right: after the inner crop and second pad, the central outer crop
        # retains only the last row and last three columns of the 2x4 block of ones.
        expected = torch.zeros_like(output)
        expected[..., 0, :3] = 1.0
        self.assert_close(output, expected)

    @pytest.mark.parametrize("container", [K.ImageSequential, K.AugmentationSequential])
    def test_shared_module_dynamo(self, container, device, dtype, torch_optimizer):
        shared = Normalize(0.0, 2.0)
        sequence = container(shared, shared)
        image = torch.ones(1, 1, 2, 2, device=device, dtype=dtype)

        self.assert_close(torch_optimizer(sequence)(image), torch.full_like(image, 0.25))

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

from kornia.core.exceptions import BaseError
from kornia.feature import EfficientLoFTR

from testing.base import BaseTester
from testing.reference_data import load_reference_data


class TestELoFTR(BaseTester):
    @pytest.mark.parametrize("shape1", [(64, 88), (56, 96)])
    def test_image_sides_must_be_divisible_by_32(self, device, dtype, shape1):
        # The coarse features are 1/8 of the image, and the attention aggregates 4x4 of them: 88 and 56 are multiples
        # of 8 but not of 32.
        eloftr = EfficientLoFTR(pretrained=None).to(device, dtype).eval()
        image0 = torch.rand(1, 1, 64, 96, device=device, dtype=dtype)
        image1 = torch.rand(1, 1, *shape1, device=device, dtype=dtype)
        with torch.no_grad():
            eloftr({"image0": image0, "image1": image0})
            with pytest.raises(BaseError, match="divisible by 32"):
                eloftr({"image0": image0, "image1": image1})

    @pytest.mark.slow
    def test_pretrained_outdoor_smoke(self, device, dtype):
        eloftr = EfficientLoFTR().to(device, dtype)
        assert eloftr is not None

    @pytest.mark.slow
    @pytest.mark.applies_to(dtypes=("float32",), reason="the reference matches were computed in float32")
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    def test_matches_the_upstream_reference(self, device, dtype, data):
        # Upstream EfficientLoFTR at ffd4a4644 on this pair cropped to 448x576, written by
        # tests/feature/generate_eloftr_reference.py. The CPU matches it bitwise.
        expected = load_reference_data("eloftr_outdoor")
        images = {name: data[name][..., :448, :576].to(device, dtype) for name in ("image0", "image1")}
        eloftr = EfficientLoFTR().to(device, dtype).eval()
        with torch.no_grad():
            out = eloftr(images)

        self.assert_close(out["keypoints0"], expected["keypoints0"].to(device))
        self.assert_close(out["keypoints1"], expected["keypoints1"].to(device))
        # MPS differs from the CPU reference by up to 1.7e-5 in the confidences, above the float32 default atol of 1e-5.
        self.assert_close(out["confidence"], expected["confidence"].to(device), rtol=0.0, atol=1e-4)

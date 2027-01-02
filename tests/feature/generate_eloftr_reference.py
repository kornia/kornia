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

"""Generate the EfficientLoFTR reference matches that ``tests/feature/test_eloftr.py`` compares against.

The values come from the upstream implementation at zju3dv/EfficientLoFTR commit ffd4a4644 (2025-07-30), its last
Apache-2.0 release, with its ``full`` configuration in float32 on the CPU and the checkpoint that kornia downloads.
The input is the ``loftr_homo`` image pair of ``kornia/data_test``, both images cropped to their top-left 448x576
pixels, since EfficientLoFTR needs sides divisible by 32.

Upstream needs an old kornia, so run this in an environment of its own::

    git clone https://github.com/zju3dv/EfficientLoFTR
    git -C EfficientLoFTR checkout ffd4a4644064354468eb1f0c7a3e732233cb732f
    pip install torch kornia==0.6.12 einops yacs loguru joblib safetensors
    PYTHONPATH=EfficientLoFTR python tests/feature/generate_eloftr_reference.py eloftr_outdoor_reference.safetensors

With torch 2.14 on macOS arm64, kornia's ``EfficientLoFTR`` returns these values bitwise on the CPU.

Note: the stored reference predates the kornia#7292 fix in ``FineMatching``. Its image-1 keypoints use upstream's
3x3 refinement window at the cropped first-stage index, one pixel above-left of the matched pixel with a border
wrap-around, so kornia's ``keypoints1`` now intentionally differ from this file until it is regenerated.
"""

import sys
import tempfile
import types
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

# Upstream's src/utils/misc.py imports pytorch_lightning for a logging decorator that inference never calls.
_utilities = types.ModuleType("pytorch_lightning.utilities")
_utilities.rank_zero_only = lambda fn: fn
sys.modules.setdefault("pytorch_lightning", types.ModuleType("pytorch_lightning"))
sys.modules.setdefault("pytorch_lightning.utilities", _utilities)

from src.loftr import LoFTR, full_default_cfg, reparameter  # noqa: E402

PAIR_URL = (
    "https://raw.githubusercontent.com/kornia/data_test/fbd2207fe384be85897e105346ae3b85649adec2/"
    "loftr_outdoor_and_homography_data.safetensors"
)
CHECKPOINT_URL = "https://huggingface.co/kornia/Efficient_LOFTR/resolve/main/eloftr_outdoor.safetensors"


def main(output: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pair.safetensors"
        torch.hub.download_url_to_file(PAIR_URL, str(path), progress=False)
        pair = load_file(str(path))
        checkpoint = Path(tmp) / "eloftr_outdoor.safetensors"
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(checkpoint), progress=False)
        state = load_file(str(checkpoint))
    image0, image1 = (pair[name][..., :448, :576].contiguous() for name in ("image0", "image1"))

    matcher = LoFTR(config=deepcopy(full_default_cfg))
    matcher.load_state_dict(state)
    matcher = reparameter(matcher).eval()

    batch = {"image0": image0, "image1": image1}
    with torch.no_grad():
        matcher(batch)
    names = {"keypoints0": "mkpts0_f", "keypoints1": "mkpts1_f", "confidence": "mconf"}
    save_file({name: batch[key].contiguous() for name, key in names.items()}, output)


if __name__ == "__main__":
    main(sys.argv[1])

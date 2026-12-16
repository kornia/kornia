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

"""Describe the coordinate frame of every box and keypoint data key (#6710).

Two frames name the same pixel grid. In the **edge** frame of COCO and torchvision, pixel ``i`` spans ``[i, i + 1)``.
In the **pixel-centre** frame of kornia's image matrices and of :class:`~kornia.geometry.keypoints.Keypoints`, pixel
``i`` is centred at ``i`` and spans ``[i - 1/2, i + 1/2)``. A coordinate ``x`` of the pixel-centre frame is ``x + 1/2``
in the edge frame.
"""

import warnings
from typing import Iterable, NamedTuple, Set

import torch

from kornia.constants import DataKey
from kornia.core.utils import is_compiling
from kornia.geometry.boxes import Boxes


class BoxFrameWarning(UserWarning):
    """Warn about ambiguous box keys or mixed box and keypoint coordinate frames.

    It is raised once per process for each bare ``"bbox"`` and ``"bbox_xyxy"`` key, and once when one call mixes the
    edge and pixel-centre frames. A library that has checked its frames can silence it with
    ``warnings.filterwarnings("ignore", category=BoxFrameWarning)``.

    See Also:
        - :class:`~kornia.constants.DataKey`: the frame-named keys.
    """


class _BoxKey(NamedTuple):
    """How :class:`~kornia.augmentation.container.AugmentationSequential` reads and writes one box key.

    The bare keys keep the old import and export arithmetic. Explicit keys store continuous corners directly.
    """

    mode: str
    pixel_centre: bool
    bare: bool

    def import_boxes(self, data: torch.Tensor | list) -> Boxes:
        """Read a tensor or list, preserving legacy validation for bare container keys."""
        boxes = Boxes._from_tensor(data, mode=self.mode, inclusive=self.bare, allow_empty=not self.bare)
        boxes._index_frame = self.pixel_centre
        return boxes


_BOX_KEYS = {
    # The bare keys are aliases of the pixel-centre keys: the same frame and region rules.
    DataKey.BBOX: _BoxKey("vertices_plus", pixel_centre=True, bare=True),
    DataKey.BBOX_XYXY: _BoxKey("xyxy_plus", pixel_centre=True, bare=True),
    DataKey.BBOX_INDEX: _BoxKey("vertices", pixel_centre=True, bare=False),
    DataKey.BBOX_XYXY_INDEX: _BoxKey("xyxy", pixel_centre=True, bare=False),
    DataKey.BBOX_EDGE: _BoxKey("vertices", pixel_centre=False, bare=False),
    DataKey.BBOX_XYXY_EDGE: _BoxKey("xyxy", pixel_centre=False, bare=False),
    DataKey.BBOX_XYWH: _BoxKey("xywh", pixel_centre=False, bare=False),
}
_KEYPOINT_KEYS = (DataKey.KEYPOINTS, DataKey.KEYPOINTS_EDGE)
_EDGE_KEYS = frozenset({DataKey.BBOX_EDGE, DataKey.BBOX_XYXY_EDGE, DataKey.BBOX_XYWH, DataKey.KEYPOINTS_EDGE})
_BARE_KEY_REPLACEMENTS = {
    DataKey.BBOX: ("bbox_index", "bbox_edge"),
    DataKey.BBOX_XYXY: ("bbox_xyxy_index", "bbox_xyxy_edge"),
}
_warned: Set[str] = set()


def _box_key(key: DataKey) -> _BoxKey:
    """Return how a box ``key`` is read, or raise ``ValueError`` for a key that holds no boxes."""
    if key not in _BOX_KEYS:
        raise ValueError(f"Unsupported mode `{key.name}`.")
    return _BOX_KEYS[key]


def _warn_once(tag: str, message: str) -> None:
    if tag in _warned:
        return
    warnings.warn(message, BoxFrameWarning, stacklevel=4)
    _warned.add(tag)


def _warn_about_frames(keys: Iterable[DataKey]) -> None:
    """Warn once per process about a bare box key, and about a call that reads two frames.

    Graph capture skips the check: the eager calls before it, or the construction of the container, already warned.
    """
    if is_compiling():
        return
    keys = list(keys)
    for key in keys:
        if key in _BARE_KEY_REPLACEMENTS:
            index_key, edge_key = _BARE_KEY_REPLACEMENTS[key]
            bare = key.name.lower()
            _warn_once(
                bare,
                f'"{bare}" reads tensors in the pixel-centre frame in AugmentationSequential but in the edge'
                f' frame in standalone RandomMosaic. Use "{index_key}" for pixel centres at integer coordinates'
                f' or "{edge_key}" for COCO and torchvision boxes. If you already apply -0.5 / +0.5 around the'
                f' container, keep it with "{index_key}" or remove it with "{edge_key}". See kornia#6710.',
            )
    box_frames = {key in _EDGE_KEYS for key in keys if key in _BOX_KEYS}
    point_frames = {key in _EDGE_KEYS for key in keys if key in _KEYPOINT_KEYS}
    if box_frames and point_frames and box_frames != point_frames:
        _warn_once(
            "mixed",
            'These tensor keys use different frames for boxes and keypoints. "bbox_xywh", "bbox_edge" and'
            ' "bbox_xyxy_edge" use image edges. "keypoints" places pixel centres at integer coordinates and'
            ' "keypoints_edge" uses image edges. If each key matches its own coordinates, keep both keys.'
            " Otherwise choose the key that matches the points. See kornia#6710.",
        )

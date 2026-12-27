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

"""Union of connected pixel or block labels used by Canny and connected components."""

import torch


def _merge_components(parents: torch.Tensor, sources: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Connect the edges of a flat forest. Every parent initially points to a root."""
    # Some MPS devices cannot compile int64 atomic min. Keep the forest in
    # int32 when every zero-based label fits, without narrowing edge indices.
    if parents.device.type == "mps" and parents.numel() <= torch.iinfo(torch.int32).max + 1:
        parents = parents.to(torch.int32)
    while True:
        source_roots, target_roots = parents[sources], parents[targets]
        merged = parents.clone()
        merged.scatter_reduce_(
            0,
            torch.maximum(source_roots, target_roots).long(),
            torch.minimum(source_roots, target_roots),
            reduce="amin",
        )
        # Only roots are hooked and every parent decreases, so cycles cannot
        # form. Fully compress before hooking again: hooking non-roots could
        # detach an already-merged subtree.
        while True:
            compressed = merged[merged.long()]
            if torch.equal(compressed, merged):
                break
            merged = compressed
        if torch.equal(merged, parents):
            break
        parents = merged
    return parents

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
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import torch
from torch import nn

from kornia.core.check import KORNIA_CHECK_SHAPE
from kornia.core.download import _checkpoint_urls, load_state_dict_from_url
from kornia.core.ops import _copied_literal
from kornia.core.utils import dataclass_to_dict, dict_to_dataclass
from kornia.feature.sold2.structures import DetectorCfg, HeatMapRefineCfg, JunctionRefineCfg, LineDetectorCfg
from kornia.geometry.bbox import nms

from .backbones import SOLD2Net

urls: Dict[str, List[str]] = {}
urls["wireframe"] = _checkpoint_urls(
    "sold2",
    "sold2_wireframe.pth",
    "https://cmp.felk.cvut.cz/~mishkdmy/models/sold2_wireframe.pth",
)


class SOLD2_detector(nn.Module):
    r"""Detect line segments in grayscale images with SOLD2, without describing or matching them.

    ``detector = SOLD2_detector()`` builds the network with its pretrained weights, in evaluation mode, and
    ``outputs = detector(images)`` takes grayscale images ``(B, 1, H, W)`` in :math:`[0, 1]`, with ``H`` and ``W``
    multiples of 8, and returns a dict: ``"line_segments"``, one ``(N, 2, 2)`` tensor of ``(row, col)`` endpoints in
    pixels per image, and the ``"junction_heatmap"`` and ``"line_heatmap"``, ``(B, H, W)`` each. With the same weights
    and ``config``, these are the segments and heatmaps of :class:`SOLD2`; to also describe the segments and match them
    between images, use :class:`SOLD2` instead. This is based on the original code from the paper "SOLD²:
    Self-supervised Occlusion-aware Line Detector and Descriptor". See :cite:`SOLD22021` for more details.

    Convention:
        - Sizes that are not multiples of 8 raise an error or give heatmaps of another size.
        - ``line_segments`` holds one ``(N, 2, 2)`` tensor per image: the two endpoints of each segment as
          ``(row, col)`` in the pixel convention of :func:`~kornia.feature.laf_from_center_scale_ori`
          (see :ref:`Local features <local-features-conventions>`), so ``flip(-1)`` gives ``(x, y)``. The endpoints
          of a segment, and the segments by their first endpoint, are in raster order: the smaller row first or, on
          the same row, the smaller column, whatever the junction scores.
        - The endpoints are junction coordinates. The default junction refinement (``use_junction_refinement`` of
          ``LineDetectorCfg``) can produce sub-pixel endpoints in 0.25-pixel steps, up to one pixel per axis.
          On MPS and CUDA, the default local heatmap refinement can sum overlapping blocks in different orders.
          If two candidate endpoints score nearly equally, this rounding difference can change which one wins
          across repeated calls, even with identical raw heatmaps.
        - After a float16 conversion (``.half()`` or ``.to(torch.float16)``), the BatchNorm that ends each hourglass
          stack keeps its running statistics in float32 and normalizes in float32 with float32 copies of its weight
          and bias: the pretrained running variances exceed float16's range. Global module hooks, such as those of
          ``torch.utils.flop_counter.FlopCounterMode``, do not see these two BatchNorms on that path. Convert the
          model to float16 before tracing, scripting or exporting it; a trace or export taken from the float16 model
          cannot be converted to another dtype, and on torch 2.5 a non-strict ``torch.export`` of it raises. In the
          float16 model, forward or backward hooks or ``torch.nn.utils.prune`` on these two BatchNorms,
          ``torch.nn.SyncBatchNorm.convert_sync_batchnorm``, ``fuse_modules_qat`` and wrapping either BatchNorm in
          FSDP on its own make the next forward raise on CPU; on MPS the hooks, pruning and the two conversions abort
          the process.

    Args:
        config (DetectorCfg): Configuration object containing all parameters, or a dict of its fields. None will load
            the default parameters, which are tuned for images in the range 400~800 px. A ``config`` with
            ``use_descriptor=True`` builds the descriptor head, which the outputs do not use.
        pretrained (bool): If True, download and set pretrained weights to the model, and return it in eval mode;
            otherwise the weights are random and the model is in training mode.

    Returns:
        The raw junction and line heatmaps, as well as the list of detected line segments (ij coordinates convention).

    See Also:
        - :class:`SOLD2`: the same line detection plus the descriptor map and line matching.

    Example:
        >>> img = torch.rand(1, 1, 128, 128)
        >>> sold2_detector = SOLD2_detector(pretrained=False).eval()
        >>> line_segments = sold2_detector(img)["line_segments"]

    """

    def __init__(self, pretrained: bool = True, config: Optional[Union[DetectorCfg, Dict[str, Any]]] = None) -> None:
        if isinstance(config, dict):
            config = dict_to_dataclass(cast(Dict[str, Any], config), DetectorCfg)
        super().__init__()
        # Initialize some parameters
        self.config = config if config is not None else DetectorCfg()
        self.grid_size = self.config.grid_size
        self.junc_detect_thresh = self.config.detection_thresh
        self.max_num_junctions = self.config.max_num_junctions

        # Load the pre-trained model
        self.model = SOLD2Net(dataclass_to_dict(self.config))

        if pretrained:
            pretrained_dict = load_state_dict_from_url(urls["wireframe"], map_location=torch.device("cpu"))
            state_dict = self.adapt_state_dict(pretrained_dict.get("model_state_dict", pretrained_dict))
            self.model.load_state_dict(state_dict)

        # Initialize the line detector with a configuration from the dataclass
        self.line_detector = LineSegmentDetectionModule(self.config.line_detector_cfg)
        if pretrained:
            self.eval()

    def adapt_state_dict(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Adapt pretrained checkpoint keys to this module implementation.

        Args:
            state_dict: Checkpoint state dictionary whose keys are adapted to this module layout.

        Returns:
            State dictionary with checkpoint keys renamed or removed so it can be loaded by the current module.
        """
        del state_dict["w_junc"]
        del state_dict["w_heatmap"]
        del state_dict["w_desc"]
        state_dict["heatmap_decoder.conv_block_lst.2.0.weight"] = state_dict["heatmap_decoder.conv_block_lst.2.weight"]
        state_dict["heatmap_decoder.conv_block_lst.2.0.bias"] = state_dict["heatmap_decoder.conv_block_lst.2.bias"]
        del state_dict["heatmap_decoder.conv_block_lst.2.weight"]
        del state_dict["heatmap_decoder.conv_block_lst.2.bias"]
        return state_dict

    def forward(self, img: torch.Tensor) -> Dict[str, Any]:
        """Run forward.

        Args:
            img: batched images with shape ``(B, 1, H, W)``.

        Returns:
            line_segments: a list of ``B`` tensors ``(N, 2, 2)``, the ``(row, col)`` segment endpoints per image.
            junction_heatmap: raw junction heatmap of shape ``(B, H, W)``.
            line_heatmap: raw line heatmap of shape ``(B, H, W)``.

        """
        KORNIA_CHECK_SHAPE(img, ["B", "1", "H", "W"])
        outputs = {}

        # Forward pass of the CNN backbone
        net_outputs = self.model(img)
        outputs["junction_heatmap"] = net_outputs["junctions"]
        outputs["line_heatmap"] = net_outputs["heatmap"]

        # Loop through all images
        lines = []
        for junc_prob, heatmap in zip(net_outputs["junctions"], net_outputs["heatmap"]):
            # Get the junctions
            junctions = prob_to_junctions(junc_prob, self.grid_size, self.junc_detect_thresh, self.max_num_junctions)

            # Run the line detector
            line_map, junctions, _ = self.line_detector.detect(junctions, heatmap)
            lines.append(line_map_to_segments(junctions, line_map))
        outputs["line_segments"] = lines

        return outputs


class LineSegmentDetectionModule:
    r"""nn.Module extracting line segments from junctions and line heatmaps.

    Args:
        config (LineDetectorCfg): Configuration dataclass containing all settings required for line segment detection.
            - detect_thresh (float): Probability threshold for mean activation (0. ~ 1.).
            - num_samples (int): Number of sampling locations along the line segments.
            - inlier_thresh (float): Minimum inlier ratio to satisfy (0. ~ 1.) => 0. means no threshold.
            - heatmap_low_thresh (float): Lowest threshold for pixel considered as a candidate in junction recovery.
            - heatmap_high_thresh (float): Higher threshold for NMS in junction recovery.
            - max_local_patch_radius (float): Maximum patch to be considered in local maximum search.
            - lambda_radius (float): Lambda factor in linear local maximum search formulation.
            - use_candidate_suppression (bool): Apply candidate suppression to break long segments into sub-segments.
            - nms_dist_tolerance (float): Distance tolerance for NMS. Decides whether the junctions are on the line.
            - use_heatmap_refinement (bool): Whether to use heatmap refinement methods.
            - heatmap_refine_cfg: Configuration for heatmap refinement methods.
            - use_junction_refinement (bool): Whether to use junction refinement methods.
            - junction_refine_cfg: Configuration for junction refinement methods.

    Example:
        >>> config = LineDetectorCfg(detect_thresh=0.6, use_heatmap_refinement=True)
        >>> module = LineSegmentDetectionModule(config)
        >>> junctions, heatmap = torch.rand(10, 2), torch.rand(256, 256)
        >>> line_map, junctions, _ = module.detect(junctions, heatmap)

    """

    def __init__(self, config: Optional[LineDetectorCfg] = None) -> None:
        # Load LineDetectorCfg
        if config is None:
            config = LineDetectorCfg()
        self.config = config

        # Line detection parameters
        self.detect_thresh = self.config.detect_thresh
        # self.detect_thresh = detect_thresh

        # Line sampling parameters
        self.num_samples = self.config.num_samples
        self.inlier_thresh = self.config.inlier_thresh
        self.local_patch_radius = self.config.max_local_patch_radius
        self.lambda_radius = self.config.lambda_radius

        # Detecting junctions on the boundary parameters
        self.low_thresh = self.config.heatmap_low_thresh
        self.high_thresh = self.config.heatmap_high_thresh

        # Pre-compute the torch.linspace sampler
        self.torch_sampler = torch.linspace(0, 1, self.num_samples)

        # Long line segment suppression configuration
        self.use_candidate_suppression = self.config.use_candidate_suppression
        self.nms_dist_tolerance = self.config.nms_dist_tolerance

        # Heatmap refinement configuration
        self.use_heatmap_refinement = self.config.use_heatmap_refinement
        self.heatmap_refine_cfg = self.config.heatmap_refine_cfg
        if self.use_heatmap_refinement and self.heatmap_refine_cfg is None:
            raise ValueError("[Error] Missing heatmap refinement config.")

        # Junction refinement configuration
        self.use_junction_refinement = self.config.use_junction_refinement
        self.junction_refine_cfg = self.config.junction_refine_cfg
        if self.use_junction_refinement and self.junction_refine_cfg is None:
            raise ValueError("[Error] Missing junction refinement config.")

    def detect(self, junctions: torch.Tensor, heatmap: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform line segment detection."""
        KORNIA_CHECK_SHAPE(heatmap, ["H", "W"])
        H, W = heatmap.shape
        device = junctions.device

        # Perform the heatmap refinement
        if self.use_heatmap_refinement and isinstance(self.heatmap_refine_cfg, HeatMapRefineCfg):
            if self.heatmap_refine_cfg.mode == "global":
                heatmap = self.refine_heatmap(
                    heatmap, self.heatmap_refine_cfg.ratio, self.heatmap_refine_cfg.valid_thresh
                )
            elif self.heatmap_refine_cfg.mode == "local":
                heatmap = self.refine_heatmap_local(
                    heatmap,
                    self.heatmap_refine_cfg.num_blocks,
                    self.heatmap_refine_cfg.overlap_ratio,
                    self.heatmap_refine_cfg.ratio,
                    self.heatmap_refine_cfg.valid_thresh,
                )

        # Initialize empty line map
        num_junctions = len(junctions)
        line_map_pred = torch.zeros([num_junctions, num_junctions], device=device, dtype=torch.int32)

        # Stop if there are not enough junctions
        if num_junctions < 2:
            return line_map_pred, junctions, heatmap

        # Generate the candidate map
        candidate_map = torch.triu(
            torch.ones([num_junctions, num_junctions], device=device, dtype=torch.int32), diagonal=1
        )

        # Optionally perform candidate filtering
        if self.use_candidate_suppression:
            candidate_map = self.candidate_suppression(junctions, candidate_map)

        # Fetch the candidates
        candidate_indices = torch.where(candidate_map)
        candidate_index_map = torch.cat([candidate_indices[0][..., None], candidate_indices[1][..., None]], -1)

        # Get the corresponding start and end junctions
        candidate_junc_start = junctions[candidate_index_map[:, 0]]
        candidate_junc_end = junctions[candidate_index_map[:, 1]]

        # Get the sampling locations (N x 64)
        sampler = self.torch_sampler.to(device)[None]
        cand_samples_h = candidate_junc_start[:, 0:1] * sampler + candidate_junc_end[:, 0:1] * (1 - sampler)
        cand_samples_w = candidate_junc_start[:, 1:2] * sampler + candidate_junc_end[:, 1:2] * (1 - sampler)

        # Clip to image boundary
        cand_h = torch.clamp(cand_samples_h, min=0, max=H - 1)
        cand_w = torch.clamp(cand_samples_w, min=0, max=W - 1)

        # [Local maximum search]
        # Compute normalized segment lengths
        segments_length = torch.sqrt(
            torch.sum((candidate_junc_start.to(torch.float32) - candidate_junc_end.to(torch.float32)) ** 2, dim=-1)
        )
        normalized_seg_length = segments_length / (((H**2) + (W**2)) ** 0.5)

        # Perform local max search
        num_cand = len(cand_h)
        group_size = 10000
        if num_cand > group_size:
            num_iter = math.ceil(num_cand / group_size)
            sampled_feat_lst = []
            for iter_idx in range(num_iter):
                if iter_idx != num_iter - 1:
                    cand_h_ = cand_h[iter_idx * group_size : (iter_idx + 1) * group_size, :]
                    cand_w_ = cand_w[iter_idx * group_size : (iter_idx + 1) * group_size, :]
                    normalized_seg_length_ = normalized_seg_length[iter_idx * group_size : (iter_idx + 1) * group_size]
                else:
                    cand_h_ = cand_h[iter_idx * group_size :, :]
                    cand_w_ = cand_w[iter_idx * group_size :, :]
                    normalized_seg_length_ = normalized_seg_length[iter_idx * group_size :]
                sampled_feat_ = self.detect_local_max(heatmap, cand_h_, cand_w_, H, W, normalized_seg_length_, device)
                sampled_feat_lst.append(sampled_feat_)
            sampled_feat = torch.cat(sampled_feat_lst, 0)
        else:
            sampled_feat = self.detect_local_max(heatmap, cand_h, cand_w, H, W, normalized_seg_length, device)

        # [Simple threshold detection]
        # detection_results is a mask over all candidates
        detection_results = torch.mean(sampled_feat, dim=-1) > self.detect_thresh

        # [Inlier threshold detection]
        if self.inlier_thresh > 0:
            inlier_ratio = torch.sum(sampled_feat > self.detect_thresh, dim=-1).to(heatmap.dtype) / self.num_samples
            detection_results_inlier = inlier_ratio >= self.inlier_thresh
            detection_results = detection_results * detection_results_inlier

        # Convert detection results back to line_map_pred
        detected_junc_indexes = candidate_index_map[detection_results]
        line_map_pred[detected_junc_indexes[:, 0], detected_junc_indexes[:, 1]] = 1
        line_map_pred[detected_junc_indexes[:, 1], detected_junc_indexes[:, 0]] = 1

        # [Junction refinement]
        if self.use_junction_refinement and len(detected_junc_indexes) > 0:
            junctions, line_map_pred = self.refine_junction_perturb(junctions, line_map_pred, heatmap, H, W, device)

        return line_map_pred, junctions, heatmap

    def refine_heatmap(self, heatmap: torch.Tensor, ratio: float = 0.2, valid_thresh: float = 1e-2) -> torch.Tensor:
        """Global heatmap refinement method."""
        heatmap_values = heatmap[heatmap > valid_thresh]
        sorted_values = torch.sort(heatmap_values, descending=True)[0]
        top10_len = math.ceil(sorted_values.shape[0] * ratio)
        # An empty selection has a NaN mean. Use a unit scale to leave inactive probabilities unchanged.
        max20 = torch.mean(sorted_values[:top10_len]).nan_to_num(nan=1.0)
        return torch.clamp(heatmap / max20, min=0.0, max=1.0)

    def refine_heatmap_local(
        self,
        heatmap: torch.Tensor,
        num_blocks: int = 5,
        overlap_ratio: float = 0.5,
        ratio: float = 0.2,
        valid_thresh: float = 2e-3,
    ) -> torch.Tensor:
        """Refine overlapping heatmap blocks with batched threshold and normalization decisions.

        Pack equal-sized blocks together to avoid a scalar read and variable-length selection per block. One count
        transfer per shape group keeps Python's ceil and slice semantics for the selected fraction. Only active blocks
        are ranked, and topk retains the selected fraction. Packed values cover about four image areas at the default
        overlap. Indices and ranking intermediates can raise peak memory to a few dozen heatmap sizes. On CUDA and
        MPS, overlapping blocks can be summed in different orders across calls, causing small rounding differences.
        CUDA supports deterministic algorithms here. On MPS, PyTorch 2.16 raises for the accumulation when strict
        deterministic algorithms are enabled.
        """
        # Get the shape of the heatmap
        H, W = heatmap.shape
        increase_ratio = 1 - overlap_ratio
        h_block = round(H / (1 + (num_blocks - 1) * increase_ratio))
        w_block = round(W / (1 + (num_blocks - 1) * increase_ratio))

        blocks: Dict[Tuple[int, int], List[int]] = {}
        for h_idx in range(num_blocks):
            for w_idx in range(num_blocks):
                h_start = round(h_idx * h_block * increase_ratio)
                w_start = round(w_idx * w_block * increase_ratio)
                h_end = min(h_start + h_block, H) if h_idx < num_blocks - 1 else H
                w_end = min(w_start + w_block, W) if w_idx < num_blocks - 1 else W
                blocks.setdefault((h_end - h_start, w_end - w_start), []).append(h_start * W + w_start)

        count_map = torch.zeros(H * W, dtype=torch.int, device=heatmap.device)
        heatmap_output = torch.zeros(H * W, dtype=torch.float, device=heatmap.device)
        mean_dtype = torch.float64 if heatmap.dtype == torch.float64 else torch.float32
        for (height, width), starts in blocks.items():
            offsets = torch.arange(height, device=heatmap.device)[:, None] * W + torch.arange(
                width, device=heatmap.device
            )
            indices = (
                _copied_literal(starts, device=heatmap.device, dtype=torch.int64)[:, None] + offsets.flatten()
            ).flatten()
            values = heatmap.reshape(-1)[indices].reshape(len(starts), -1)
            active = values.amax(-1) > valid_thresh
            valid = values > valid_thresh
            counts = valid.sum(-1).masked_fill(~active, 0).tolist()
            # Inactive blocks pass through unscaled; an all-inactive group needs no ranking or normalization.
            rows = [i for i, n in enumerate(counts) if n]
            refined = values
            if rows:
                lengths = [slice(None, math.ceil(n * ratio)).indices(n)[1] for n in counts if n]
                rows_t = _copied_literal(rows, device=heatmap.device, dtype=torch.int64)
                lengths_t = _copied_literal(lengths, device=heatmap.device, dtype=torch.int64)
                active_values = values[rows_t]
                top = active_values.masked_fill(~valid[rows_t], float("-inf")).topk(max(lengths), dim=-1).values
                selected = torch.arange(top.shape[-1], device=heatmap.device)[None] < lengths_t[:, None]
                scale = torch.where(selected, top, 0).sum(-1, dtype=mean_dtype)
                scale = (scale / lengths_t).to(heatmap.dtype)
                refined = values.scatter(
                    0, rows_t[:, None].expand_as(active_values), (active_values / scale[:, None]).clamp(0, 1)
                )
            heatmap_output.index_add_(0, indices, refined.flatten().to(heatmap_output.dtype))
            count_map.index_add_(0, indices, torch.ones_like(indices, dtype=count_map.dtype))
        return torch.clamp((heatmap_output / count_map).reshape(H, W), max=1.0, min=0.0)

    def candidate_suppression(self, junctions: torch.Tensor, candidate_map: torch.Tensor) -> torch.Tensor:
        """Suppress overlapping long lines in the candidate segments."""
        # Define the distance tolerance
        dist_tolerance = self.nms_dist_tolerance

        # Fetch all the "detected lines"
        seg_indexes = torch.where(torch.triu(candidate_map, diagonal=1))
        start_point_idxs = seg_indexes[0]
        end_point_idxs = seg_indexes[1]
        start_points = junctions[start_point_idxs, :]
        end_points = junctions[end_point_idxs, :]

        line_vecs = end_points - start_points
        line_dists = torch.linalg.vector_norm(line_vecs, dim=-1, keepdim=True)
        # Zero-length candidates have no direction and are excluded from suppression.
        valid_segs = line_dists > 0
        safe_dists = torch.where(valid_segs, line_dists, 1.0)
        dir_vecs = line_vecs / safe_dists
        cand_vecs = junctions[None, ...] - start_points.unsqueeze(dim=1)

        # Check whether they are projected directly onto the segment
        proj = torch.einsum("bji,bi->bj", cand_vecs, dir_vecs) / safe_dists
        proj_mask = valid_segs & (proj >= 0) & (proj <= 1)

        # The 2D cross product with a unit direction gives the signed perpendicular distance.
        cand_dists = (cand_vecs[..., 0] * dir_vecs[:, None, 1] - cand_vecs[..., 1] * dir_vecs[:, None, 0]).abs()
        junc_mask = (cand_dists <= dist_tolerance) & proj_mask

        # Exclude the segment endpoints from the count.
        seg_ids = torch.arange(len(start_point_idxs), device=junctions.device)
        junc_counts = torch.sum(junc_mask, dim=1)
        junc_counts -= junc_mask[seg_ids, start_point_idxs].to(torch.int)
        junc_counts -= junc_mask[seg_ids, end_point_idxs].to(torch.int)

        # Get the invalid candidate mask
        final_mask = junc_counts > 0
        candidate_map[start_point_idxs[final_mask], end_point_idxs[final_mask]] = 0

        return candidate_map

    def refine_junction_perturb(
        self,
        junctions: torch.Tensor,
        line_map: torch.Tensor,
        heatmap: torch.Tensor,
        H: int,
        W: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refine the line endpoints in a similar way as in LSD."""
        # Fetch refinement parameters
        if not isinstance(self.junction_refine_cfg, JunctionRefineCfg):
            raise TypeError(
                "Expected to have dataclass of type JunctionRefineCfg for junction."
                f"Got {type(self.junction_refine_cfg)}"
            )
        num_perturbs = self.junction_refine_cfg.num_perturbs
        perturb_interval = self.junction_refine_cfg.perturb_interval
        side_perturbs = (num_perturbs - 1) // 2

        # Fetch the 2D perturb mat
        perturb_vec = torch.arange(
            start=-perturb_interval * side_perturbs,
            end=perturb_interval * (side_perturbs + 1),
            step=perturb_interval,
            device=device,
        )

        h1_grid, w1_grid, h2_grid, w2_grid = torch.meshgrid(
            [perturb_vec, perturb_vec, perturb_vec, perturb_vec], indexing="ij"
        )

        perturb_tensor = torch.cat([h1_grid[..., None], w1_grid[..., None], h2_grid[..., None], w2_grid[..., None]], -1)
        perturb_tensor_flat = perturb_tensor.view(-1, 2, 2)

        # Fetch all the detected lines
        detected_seg_indexes = torch.where(torch.triu(line_map, diagonal=1))
        start_points = junctions[detected_seg_indexes[0]]
        end_points = junctions[detected_seg_indexes[1]]
        line_segments = torch.stack([start_points, end_points], 1)

        line_segment_candidates = line_segments.unsqueeze(dim=1) + perturb_tensor_flat[None]
        # Clip the boundaries
        line_segment_candidates[..., 0] = torch.clamp(line_segment_candidates[..., 0], min=0, max=H - 1)
        line_segment_candidates[..., 1] = torch.clamp(line_segment_candidates[..., 1], min=0, max=W - 1)

        # Iterate through all the segments
        refined_segment_lst = []
        num_segments = len(line_segments)
        for idx in range(num_segments):
            segment = line_segment_candidates[idx]
            # Get the corresponding start and end junctions
            candidate_junc_start = segment[:, 0]
            candidate_junc_end = segment[:, 1]

            # Get the sampling locations (N x 64)
            sampler = self.torch_sampler.to(device)[None]
            cand_samples_h = candidate_junc_start[:, 0:1] * sampler + candidate_junc_end[:, 0:1] * (1 - sampler)
            cand_samples_w = candidate_junc_start[:, 1:2] * sampler + candidate_junc_end[:, 1:2] * (1 - sampler)

            # Clip to image boundary
            cand_h = torch.clamp(cand_samples_h, min=0, max=H - 1)
            cand_w = torch.clamp(cand_samples_w, min=0, max=W - 1)

            # Perform bilinear sampling
            segment_feat = self.detect_bilinear(heatmap, cand_h, cand_w)
            segment_results = torch.mean(segment_feat, dim=-1)
            max_idx = torch.argmax(segment_results)
            refined_segment_lst.append(segment[max_idx][None])

        # Concatenate back to segments
        refined_segments = torch.cat(refined_segment_lst, 0)

        # Convert back to junctions and line_map
        junctions_new = torch.cat([refined_segments[:, 0, :], refined_segments[:, 1, :]], 0)
        junctions_new = torch.unique(junctions_new, dim=0)
        line_map_new = self.segments_to_line_map(junctions_new, refined_segments)

        return junctions_new, line_map_new

    def segments_to_line_map(self, junctions: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        """Convert the list of segments to line map."""
        # Create empty line map
        num_junctions = len(junctions)
        line_map = torch.zeros([num_junctions, num_junctions], device=junctions.device)

        # Get the indices of paired junctions
        _, idx_junc1 = torch.where(torch.all(junctions[None] == segments[:, None, 0], dim=2))
        _, idx_junc2 = torch.where(torch.all(junctions[None] == segments[:, None, 1], dim=2))

        # Assign the labels
        line_map[idx_junc1, idx_junc2] = 1
        line_map[idx_junc2, idx_junc1] = 1

        return line_map

    def detect_bilinear(self, heatmap: torch.Tensor, cand_h: torch.Tensor, cand_w: torch.Tensor) -> torch.Tensor:
        """Detect by bilinear sampling.

        The reference SOLD2 implementation takes ``ceil`` as the second neighbour, so at an integer coordinate, where
        ``floor`` and ``ceil`` coincide, both weights of that axis are 0 and the sample scores 0. kornia takes
        ``floor + 1`` (clipped at the image border) instead: an integer sample keeps its pixel value, and the junction
        refinement no longer moves horizontal and vertical segments off the pixels that support them.
        """
        # Use the next pixel even at integer coordinates, where floor and ceil coincide.
        cand_h_floor = torch.floor(cand_h).to(torch.long)
        cand_h_ceil = (cand_h_floor + 1).clamp(max=heatmap.shape[0] - 1)
        cand_w_floor = torch.floor(cand_w).to(torch.long)
        cand_w_ceil = (cand_w_floor + 1).clamp(max=heatmap.shape[1] - 1)
        h_weight = cand_h - cand_h_floor
        w_weight = cand_w - cand_w_floor

        # Perform the bilinear sampling
        return (
            heatmap[cand_h_floor, cand_w_floor] * (1 - h_weight) * (1 - w_weight)
            + heatmap[cand_h_floor, cand_w_ceil] * (1 - h_weight) * w_weight
            + heatmap[cand_h_ceil, cand_w_floor] * h_weight * (1 - w_weight)
            + heatmap[cand_h_ceil, cand_w_ceil] * h_weight * w_weight
        )

    def detect_local_max(
        self,
        heatmap: torch.Tensor,
        cand_h: torch.Tensor,
        cand_w: torch.Tensor,
        H: int,
        W: int,
        normalized_seg_length: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Detect by local maximum search."""
        # Compute the distance threshold
        dist_thresh = 0.5 * (2**0.5) + self.lambda_radius * normalized_seg_length
        # Make it N x 64
        dist_thresh = torch.repeat_interleave(dist_thresh[..., None], self.num_samples, dim=-1)

        # Compute the candidate points
        cand_points = torch.cat([cand_h[..., None], cand_w[..., None]], -1)
        cand_points_round = torch.round(cand_points)  # N x 64 x 2

        # Construct local patches 9x9 = 81
        patch_mask = torch.zeros(
            [int(2 * self.local_patch_radius + 1), int(2 * self.local_patch_radius + 1)], device=device
        )
        patch_center = torch.tensor(
            [[self.local_patch_radius, self.local_patch_radius]], device=device, dtype=torch.float32
        )
        H_patch_points, W_patch_points = torch.where(patch_mask >= 0)
        patch_points = torch.cat([H_patch_points[..., None], W_patch_points[..., None]], -1)
        # Fetch the circle region
        patch_center_dist = torch.sqrt(torch.sum((patch_points - patch_center) ** 2, dim=-1))
        patch_points = patch_points[patch_center_dist <= self.local_patch_radius, :]
        # Shift [0, 0] to the center
        patch_points = patch_points - self.local_patch_radius

        # Construct local patch mask
        patch_points_shifted = torch.unsqueeze(cand_points_round, dim=2) + patch_points[None, None]
        patch_dist = torch.sqrt(torch.sum((torch.unsqueeze(cand_points, dim=2) - patch_points_shifted) ** 2, dim=-1))
        patch_dist_mask = patch_dist < dist_thresh[..., None]

        # Get all points => num_points_center x num_patch_points x 2
        points_H = torch.clamp(patch_points_shifted[:, :, :, 0], min=0, max=H - 1).to(torch.long)
        points_W = torch.clamp(patch_points_shifted[:, :, :, 1], min=0, max=W - 1).to(torch.long)
        points = torch.cat([points_H[..., None], points_W[..., None]], -1)

        # Sample the feature (N x 64 x 81)
        sampled_feat = heatmap[points[:, :, :, 0], points[:, :, :, 1]]
        # Filtering using the valid mask
        sampled_feat = sampled_feat * patch_dist_mask.to(torch.float32)
        if len(sampled_feat) == 0:
            sampled_feat_lmax = torch.empty(0, self.num_samples)
        else:
            sampled_feat_lmax = torch.max(sampled_feat, dim=-1)[0]

        return sampled_feat_lmax


def line_map_to_segments(junctions: torch.Tensor, line_map: torch.Tensor) -> torch.Tensor:
    """Convert a junction connectivity map to a Nx2x2 torch.Tensor of segments."""
    junc_loc1, junc_loc2 = torch.where(torch.triu(line_map))
    return torch.stack([junctions[junc_loc1], junctions[junc_loc2]], 1)


def prob_to_junctions(prob: torch.Tensor, dist: float, prob_thresh: float = 0.01, top_k: int = 0) -> torch.Tensor:
    """Extract junctions from a probability map, apply NMS, and extract the top k candidates.

    The strongest junction is kept first and suppresses every other junction within ``dist`` pixels of it along both
    axes, ``dist`` itself included, like ``super_nms`` of the SOLD2 reference implementation. The ``top_k`` strongest
    survivors are returned in raster order (by row, then by column), so the first endpoint of a line segment built
    from the junction indices is the one with the smaller row or, on the same row, the smaller column.

    Args:
        prob: junction probability map with shape ``(H, W)``.
        dist: suppression distance in pixels.
        prob_thresh: minimum probability of a junction.
        top_k: number of junctions to keep; ``0`` keeps all.

    Returns:
        Junction locations in ``(row, col)`` order with shape ``(N, 2)``.
    """
    # Extract the junctions
    junctions = torch.stack(torch.where(prob >= prob_thresh), -1).float()
    if len(junctions) == 0:
        return junctions

    # Perform NMS. Boxes of side ``floor(dist) + 0.5`` around the integer locations overlap exactly when both
    # coordinates differ by at most ``dist``; ``nms`` then drops every overlapping box.
    side = math.floor(dist) + 0.5
    boxes = torch.cat([junctions - side / 2, junctions + side / 2], 1)
    scores = prob[prob >= prob_thresh]
    remainings = nms(boxes, scores, 0.0)
    junctions = junctions[remainings]

    # Keep only the topk values
    if top_k > 0:
        k = min(len(junctions), top_k)
        junctions = junctions[:k]

    # Raster order: the line map, and so the endpoints of each segment, follow the junction indices
    return junctions[torch.argsort(junctions[:, 0].long() * prob.shape[-1] + junctions[:, 1].long())]

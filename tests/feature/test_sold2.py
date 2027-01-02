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
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from kornia.core._compat import torch_version_lt
from kornia.core.check import ShapeError
from kornia.feature._normalization import _Float32BatchNormSequential
from kornia.feature.sold2 import SOLD2, SOLD2_detector
from kornia.feature.sold2.sold2 import WunschLineMatcher, keypoints_to_grid
from kornia.feature.sold2.sold2_detector import LineSegmentDetectionModule, line_map_to_segments, prob_to_junctions
from kornia.feature.sold2.structures import DetectorCfg, HeatMapRefineCfg, LineDetectorCfg, LineMatcherCfg

from testing.base import (
    DYNAMO_UNAVAILABLE_REASON,
    BaseTester,
    dynamo_is_available,
    skip_unsupported_autocast,
    torchscript_is_available,
)


class TestGlobalHeatmapRefinement(BaseTester):
    @pytest.mark.parametrize("value", [0.0, 0.0005, 0.001])
    def test_no_values_above_threshold_7258(self, device, dtype, value):
        heatmap = torch.full((64, 64), value, device=device, dtype=dtype)
        refined = LineSegmentDetectionModule().refine_heatmap(heatmap, valid_thresh=0.001)
        # No normalization or rounding is needed for inactive probabilities.
        self.assert_close(refined, heatmap, rtol=0, atol=0)

    def test_detect_preserves_inactive_heatmap_7258(self, device, dtype):
        cfg = LineDetectorCfg(heatmap_refine_cfg=HeatMapRefineCfg(mode="global", valid_thresh=0.001))
        junctions = torch.tensor([[10.0, 10.0], [10.0, 40.0]], device=device, dtype=dtype)
        heatmap = torch.linspace(0.0, 0.001, 64 * 64, device=device, dtype=dtype).reshape(64, 64)
        _, _, refined = LineSegmentDetectionModule(cfg).detect(junctions, heatmap)
        self.assert_close(refined, heatmap, rtol=0, atol=0)

    def test_active_heatmap_7258(self, device, dtype):
        heatmap = torch.tensor([[0, 0.125, 0.25], [0.375, 0.5, 0.75]], device=device, dtype=dtype)
        refined = LineSegmentDetectionModule().refine_heatmap(heatmap, ratio=0.5, valid_thresh=0.125)
        # Four pixels exceed 1/8. Divide by the top two's mean (5/8) and cap at one.
        expected = torch.tensor([[0, 0.2, 0.4], [0.6, 0.8, 1]], device=device, dtype=dtype)
        self.assert_close(refined, expected)

    @pytest.mark.skipif(torch_version_lt(2, 15, 0), reason="Exercise dynamic selection on the PR compiler version")
    def test_dynamo_fullgraph_7258(self, device, dtype, torch_optimizer):
        refine = torch_optimizer(LineSegmentDetectionModule().refine_heatmap, fullgraph=True)
        active = torch.tensor([[0.25, 0.5], [0.125, 0.25]], device=device, dtype=dtype, requires_grad=True)
        inactive = torch.full_like(active, 0.0005, requires_grad=True)
        self.assert_close(refine(active), active * 2)
        refined = refine(inactive)
        self.assert_close(refined, inactive, rtol=0, atol=0)
        (grad,) = torch.autograd.grad(refined.sum(), inactive)
        self.assert_close(grad, torch.ones_like(inactive))


class TestLocalHeatmapRefinement(BaseTester):
    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="Reference literals use unrounded input values")
    def test_mixed_blocks_match_reference(self, device, dtype):
        """Different block sizes preserve strict thresholds and the rounded-up top fraction."""
        # Four overlapping blocks have rows 0:3/2:4 and cols 0:4/2:6. Three scales are
        # (0.9 + 0.8 + 0.7) / 3, (0.7 + 0.6 + 0.6) / 3 and (0.65 + 0.55) / 2.
        # The last block peaks exactly at the threshold and stays unrefined. Literals from
        # the per-block loop at 5cc9c44ed with num_blocks=2, overlap=.5, ratio=.3, threshold=.125.
        heatmap = torch.tensor(
            [
                [0.9, 0.2, 0.5, 0.7, 0.3, 0.6],
                [0.4, 0.8, 0.1, 0.6, 0.35, 0.45],
                [0.3, 0.55, 0.125, 0.0625, 0.125, 0.03125],
                [0.65, 0.15, 0.125, 0.0, 0.0625, 0.125],
            ],
            device=device,
            dtype=dtype,
        )
        expected = torch.tensor(
            [
                [1.0, 0.25, 0.7072368264, 0.9375, 0.4736842215, 0.9473684430],
                [0.5, 1.0, 0.1414473653, 0.8486841917, 0.5526315570, 0.7105262876],
                [0.4375, 0.8020833135, 0.1717379391, 0.0858689696, 0.1611842215, 0.0402960554],
                [1.0, 0.25, 0.1666666567, 0.0, 0.0625, 0.125],
            ],
            device=device,
            dtype=torch.float32,
        )
        actual = LineSegmentDetectionModule().refine_heatmap_local(
            heatmap, num_blocks=2, overlap_ratio=0.5, ratio=0.3, valid_thresh=0.125
        )
        self.assert_close(actual, expected)

    @pytest.mark.applies_to(devices=("cpu", "cuda"), reason="Gradcheck uses float64")
    def test_gradcheck_with_inactive_block(self, device):
        """Inactive blocks pass values and finite gradients through unchanged."""
        heatmap = torch.tensor(
            [
                [0.91, 0.23, 0.52, 0.74, 0.31, 0.63],
                [0.42, 0.85, 0.17, 0.66, 0.37, 0.48],
                [0.33, 0.57, 0.011, 0.023, 0.034, 0.041],
                [0.69, 0.13, 0.017, 0.029, 0.037, 0.044],
            ],
            device=device,
            dtype=torch.float64,
        )
        self.gradcheck(
            lambda x: LineSegmentDetectionModule().refine_heatmap_local(
                x, num_blocks=2, overlap_ratio=0.5, ratio=0.3, valid_thresh=0.05
            ),
            (heatmap,),
            eps=1e-3,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_top_fraction_and_strict_threshold(self, device, dtype):
        heatmap = torch.tensor([[0, 0.125, 0.25, 0.5], [0.75, 1, 0.0625, 0.125]], device=device, dtype=dtype)
        actual = LineSegmentDetectionModule().refine_heatmap_local(heatmap, num_blocks=1, ratio=0.5, valid_thresh=0.125)
        # Four pixels exceed 1/8, so the top half has mean (3/4 + 1) / 2 = 7/8.
        expected = torch.tensor(
            [[0, 1 / 7, 2 / 7, 4 / 7], [6 / 7, 1, 1 / 14, 1 / 7]], device=device, dtype=dtype
        ).float()
        self.assert_close(actual, expected)

    @pytest.mark.parametrize("shape", [(64, 80), (72, 64), (32, 64), (64, 32)])
    @pytest.mark.parametrize("num_blocks, overlap_ratio", [(1, 0.5), (5, 0.0), (20, 0.5), (20, 0.75)])
    @pytest.mark.parametrize("value", [0.0, 0.0005, 0.5])
    def test_overlapping_blocks_and_inactive_blocks(self, device, dtype, shape, num_blocks, overlap_ratio, value):
        heatmap = torch.full(shape, value, device=device, dtype=dtype)
        actual = LineSegmentDetectionModule().refine_heatmap_local(
            heatmap, num_blocks=num_blocks, overlap_ratio=overlap_ratio, valid_thresh=0.001
        )
        expected = torch.ones_like(actual) if value > 0.001 else heatmap.float()
        self.assert_close(actual, expected)
        self.assert_close(heatmap, torch.full_like(heatmap, value))

    @pytest.mark.parametrize("kind", ["dense", "sparse", "empty"])
    def test_does_not_read_block_scalars_or_compact_pixels(self, device, dtype, kind):
        torch.manual_seed(42)
        heatmap = torch.rand(64, 80).to(device=device, dtype=dtype)
        if kind == "sparse":
            heatmap = torch.where(heatmap > 0.99, heatmap, 0)
        elif kind == "empty":
            heatmap.zero_()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            LineSegmentDetectionModule().refine_heatmap_local(heatmap, num_blocks=20)
            if device.type == "cuda":
                torch.cuda.synchronize()
        events = {event.key: event.count for event in profile.key_averages()}
        assert events.get("aten::_local_scalar_dense", 0) == 0
        assert events.get("aten::nonzero", 0) == 0
        assert events.get("aten::sort", 0) == 0
        if kind == "empty":
            assert events.get("aten::topk", 0) == 0

    def test_gradcheck(self, device):
        heatmap = torch.tensor([[0.11, 0.23, 0.37, 0.49], [0.61, 0.73, 0.87, 0.97]], device=device, dtype=torch.float64)
        # Local refinement aggregates in float32, so finite differences need a step above float32 rounding.
        self.gradcheck(
            lambda x: LineSegmentDetectionModule().refine_heatmap_local(x, num_blocks=1, valid_thresh=0.05),
            (heatmap,),
            eps=1e-3,
            atol=1e-4,
            rtol=1e-3,
        )


class TestSOLD2_detector(BaseTester):
    def test_has_no_descriptor_head(self, device, dtype):
        # SOLD2_detector returns no descriptors, so its network neither builds nor runs the descriptor head; SOLD2 does
        detector = SOLD2_detector(pretrained=False).to(device, dtype).eval()
        assert detector.model.descriptor_decoder is None
        assert not any("descriptor_decoder" in key for key in detector.state_dict())
        assert SOLD2(pretrained=False).model.descriptor_decoder is not None
        with torch.no_grad():
            outputs = detector.model(torch.rand(1, 1, 64, 64, device=device, dtype=dtype))
        assert set(outputs) == {"junctions", "heatmap"}

    def test_loads_weights_with_a_descriptor_head_and_detects_as_sold2(self, device, dtype, monkeypatch):
        # the pretrained checkpoint, and state dicts saved from a detector that built the head, carry the head's weights
        torch.manual_seed(0)
        sold2 = SOLD2(pretrained=False).to(device, dtype).eval()
        detector = SOLD2_detector(pretrained=False).to(device, dtype).eval()
        weights = sold2.model.state_dict()
        detector.model.load_state_dict(weights)
        assert any(key.startswith("descriptor_decoder.") for key in weights)  # the caller's dict is left as it was
        # Overlapping blocks can accumulate in a different order on MPS and CUDA. Even a last-bit
        # difference in the refined heatmap can change the winning endpoint by a full perturbation step.
        refined_maps = []
        refine_expected = sold2.line_detector.refine_heatmap_local

        def record_refinement(*args, **kwargs):
            refined = refine_expected(*args, **kwargs)
            refined_maps.append(refined)
            return refined

        monkeypatch.setattr(sold2.line_detector, "refine_heatmap_local", record_refinement)
        # two images: SOLD2_detector.forward is separate from SOLD2.forward, and must keep every image of the batch
        img = torch.rand(2, 1, 64, 64, device=device, dtype=dtype)
        with torch.no_grad():
            expected, actual = sold2(img), detector(img)
        assert actual["junction_heatmap"].shape == actual["line_heatmap"].shape == (2, 64, 64)
        assert len(actual["line_segments"]) == 2
        self.assert_close(actual["junction_heatmap"], expected["junction_heatmap"])
        self.assert_close(actual["line_heatmap"], expected["line_heatmap"])
        # Compare both real refinements on shared CNN outputs, then compare the segments on identical refined maps.
        assert len(refined_maps) == 2
        refine_actual = detector.line_detector.refine_heatmap_local

        def check_refinement(*args, **kwargs):
            reference = refined_maps.pop(0)
            self.assert_close(refine_actual(*args, **kwargs), reference)
            return reference

        monkeypatch.setattr(detector.line_detector, "refine_heatmap_local", check_refinement)
        shared_maps = {"junctions": expected["junction_heatmap"], "heatmap": expected["line_heatmap"]}
        monkeypatch.setattr(detector.model, "forward", lambda img: shared_maps)
        with torch.no_grad():
            segments_by_image = detector(img)["line_segments"]
        assert not refined_maps
        assert len(segments_by_image) == len(expected["line_segments"]) == 2
        for segments, expected_segments in zip(segments_by_image, expected["line_segments"]):
            self.assert_close(segments, expected_segments)


class TestCandidateSuppression(BaseTester):
    def test_candidate_suppression_collinear_diagonal(self, device, dtype):
        junctions = torch.tensor([[10, 10], [22, 22], [34, 34]], device=device, dtype=dtype)
        candidates = torch.tensor([[0, 1, 1], [0, 0, 1], [0, 0, 0]], device=device, dtype=torch.int32)
        expected = torch.tensor([[0, 1, 0], [0, 0, 1], [0, 0, 0]], device=device, dtype=torch.int32)

        actual = LineSegmentDetectionModule().candidate_suppression(junctions, candidates)

        self.assert_close(actual, expected)

    def test_detect_with_candidate_suppression_collinear_diagonal(self, device, dtype):
        junctions = torch.tensor([[10, 10], [22, 22], [34, 34]], device=device, dtype=dtype)
        heatmap = torch.eye(40, device=device, dtype=dtype)
        config = LineDetectorCfg(use_heatmap_refinement=False, use_junction_refinement=False)
        expected = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], device=device, dtype=torch.int32)

        line_map, detected_junctions, _ = LineSegmentDetectionModule(config).detect(junctions, heatmap)

        self.assert_close(line_map, expected)
        self.assert_close(detected_junctions, junctions)

    @pytest.mark.applies_to(devices=("cpu",), reason="Exhaustive integer collinear sweep on CPU")
    def test_candidate_suppression_collinear_grid(self, device, dtype):
        detector = LineSegmentDetectionModule(LineDetectorCfg(nms_dist_tolerance=0.125))
        candidates = torch.tensor([[0, 1, 1], [0, 0, 1], [0, 0, 0]], device=device, dtype=torch.int32)
        expected = torch.tensor([[0, 1, 0], [0, 0, 1], [0, 0, 0]], device=device, dtype=torch.int32)
        failures = []
        for dx in range(1, 20):
            for dy in range(1, 20):
                junctions = torch.tensor([[0, 0], [dx, dy], [2 * dx, 2 * dy]], device=device, dtype=dtype)
                actual = detector.candidate_suppression(junctions, candidates.clone())
                if not torch.equal(actual, expected):
                    failures.append((dx, dy))

        assert not failures, f"{len(failures)}/361 collinear triplets had incorrect suppression: {failures}"

    @pytest.mark.parametrize(
        "junction",
        [(10.25, 160), (9.75, 160), (10, 9), (10, 311)],
        ids=["too-far", "too-far-other-side", "before-start", "after-end"],
    )
    def test_candidate_suppression_preserves_segment(self, device, dtype, junction):
        detector = LineSegmentDetectionModule(LineDetectorCfg(nms_dist_tolerance=0.125))
        junctions = torch.tensor([(10, 10), junction, (10, 310)], device=device, dtype=dtype)
        candidate = torch.tensor([[0, 0, 1], [0, 0, 0], [0, 0, 0]], device=device, dtype=torch.int32)

        actual = detector.candidate_suppression(junctions, candidate.clone())

        self.assert_close(actual, candidate)

    def test_candidate_suppression_preserves_zero_length_segment(self, device, dtype):
        junctions = torch.full((3, 2), 10, device=device, dtype=dtype)
        candidate = torch.tensor([[0, 0, 1], [0, 0, 0], [0, 0, 0]], device=device, dtype=torch.int32)

        actual = LineSegmentDetectionModule().candidate_suppression(junctions, candidate.clone())

        self.assert_close(actual, candidate)

    def test_candidate_suppression_places_indices_on_junction_device(self, device, monkeypatch):
        detector = LineSegmentDetectionModule()
        junctions = torch.tensor([[10.0, 10.0], [10.0, 34.0]], device=device)
        candidate = torch.tensor([[0, 1], [0, 0]], device=device, dtype=torch.int32)
        arange = torch.arange

        def checked_arange(*args, **kwargs):
            assert kwargs.get("device") == junctions.device
            return arange(*args, **kwargs)

        monkeypatch.setattr(torch, "arange", checked_arange)
        self.assert_close(detector.candidate_suppression(junctions, candidate.clone()), candidate)


class TestJunctionsAndSegments(BaseTester):
    def test_bilinear_integer_coordinates(self, device, dtype):
        detector = LineSegmentDetectionModule()
        heatmap = torch.arange(20, device=device, dtype=dtype).reshape(4, 5)
        rows = torch.tensor([[0.0, 1.0, 1.5, 2.0, 3.0, 3.0]], device=device, dtype=dtype)
        cols = torch.tensor([[0.0, 2.5, 2.0, 3.0, 2.5, 4.0]], device=device, dtype=dtype)
        expected = torch.tensor([[0.0, 7.5, 9.5, 13.0, 17.5, 19.0]], device=device, dtype=dtype)
        self.assert_close(detector.detect_bilinear(heatmap, rows, cols), expected, atol=0, rtol=0)

    @pytest.mark.parametrize("transpose", [False, True], ids=["horizontal", "vertical"])
    def test_refinement_keeps_integer_line(self, device, dtype, transpose):
        heatmap = torch.zeros(32, 96, device=device, dtype=dtype)
        heatmap[16, 16:80] = 1
        junctions = torch.tensor([[16.0, 16.0], [16.0, 79.0]], device=device, dtype=dtype)
        if transpose:
            heatmap = heatmap.t()
            junctions = junctions.flip(-1)
        config = LineDetectorCfg(use_heatmap_refinement=False, use_candidate_suppression=False)
        line_map, refined, _ = LineSegmentDetectionModule(config).detect(junctions, heatmap)
        segments = line_map_to_segments(refined, line_map)
        assert segments.shape == (1, 2, 2)
        axis = 1 if transpose else 0
        self.assert_close(segments[..., axis], torch.full_like(segments[..., axis], 16.0), atol=0, rtol=0)
        # Candidates may shorten a constant-strength line by one pixel without changing its score.
        self.assert_close(segments, junctions[None].to(segments.dtype), atol=1.0, rtol=0)

    def test_bilinear_integer_coordinate_gradient(self, device, dtype):
        detector = LineSegmentDetectionModule()
        heatmap = torch.arange(20, device=device, dtype=dtype).reshape(4, 5)
        rows = torch.tensor([[1.0, 1.5]], device=device, dtype=dtype, requires_grad=True)
        cols = torch.tensor([[2.0, 2.5]], device=device, dtype=dtype, requires_grad=True)
        row_grad, col_grad = torch.autograd.grad(detector.detect_bilinear(heatmap, rows, cols).sum(), (rows, cols))
        self.assert_close(row_grad, torch.full_like(rows, 5.0), atol=0, rtol=0)
        self.assert_close(col_grad, torch.ones_like(cols), atol=0, rtol=0)

    @staticmethod
    def _junction_map(points, device, dtype, shape=(96, 128)):
        prob = torch.zeros(shape, device=device, dtype=dtype)
        for (row, col), score in points:
            prob[row, col] = score
        return prob

    @pytest.mark.parametrize(
        "offset, n_kept",
        [
            # (d_row, d_col) between the strong and the weak junction; the reference suppresses up to and at 8 px
            ((0, 7), 1),
            ((0, 8), 1),
            ((0, 9), 2),
            ((8, 0), 1),
            ((9, 0), 2),
            ((8, 8), 1),
            ((8, 9), 2),
            ((-8, 3), 1),
            ((-9, 3), 2),
        ],
    )
    def test_nms_radius_matches_reference_5730(self, device, dtype, offset, n_kept):
        # reference: cvg/SOLD2 sold2/model/metrics.py ``super_nms`` / ``nms_fast`` (pad = 8, inclusive window)
        r0, c0 = 40, 30
        prob = self._junction_map([((r0, c0), 1.0), ((r0 + offset[0], c0 + offset[1]), 0.9)], device, dtype)
        junctions = prob_to_junctions(prob, 8, 0.0153846, 500)
        assert len(junctions) == n_kept
        assert [float(r0), float(c0)] in junctions.tolist()

    @pytest.mark.parametrize(
        "dist, offset, n_kept",
        [(8.7, (0, 8), 1), (8.7, (0, 9), 2), (3.6, (0, 3), 1), (3.6, (0, 4), 2), (3.6, (4, 4), 2)],
    )
    def test_nms_fractional_distance_5730(self, device, dtype, dist, offset, n_kept):
        # junction locations are integers, so a junction at most ``dist`` away is at most ``floor(dist)`` away
        r0, c0 = 40, 30
        prob = self._junction_map([((r0, c0), 1.0), ((r0 + offset[0], c0 + offset[1]), 0.9)], device, dtype)
        junctions = prob_to_junctions(prob, dist, 0.0153846, 500)
        assert len(junctions) == n_kept
        assert [float(r0), float(c0)] in junctions.tolist()

    def test_nms_is_greedy_by_score_5730(self, device, dtype):
        # the strongest junction suppresses both of its 8 px neighbours, which cannot then suppress the one beyond
        prob = self._junction_map([((40, 20), 0.9), ((40, 28), 1.0), ((40, 37), 0.8)], device, dtype)
        junctions = prob_to_junctions(prob, 8, 0.0153846, 500)
        assert junctions.tolist() == [[40.0, 28.0], [40.0, 37.0]]

    def test_junctions_are_in_raster_order_5730(self, device, dtype):
        # scores run against the raster order, in an H != W map
        points = [((70, 100), 1.0), ((30, 20), 0.9), ((30, 60), 0.8), ((10, 110), 0.7), ((90, 5), 0.6)]
        # row 40 ends at a column above row 41's start with a width stride, but not with a height stride
        points += [((40, 120), 0.55), ((41, 2), 0.5)]
        prob = self._junction_map(points, device, dtype)
        junctions = prob_to_junctions(prob, 8, 0.0153846, 500)
        expected = [[10.0, 110.0], [30.0, 20.0], [30.0, 60.0], [40.0, 120.0], [41.0, 2.0], [70.0, 100.0], [90.0, 5.0]]
        assert junctions.tolist() == expected

    def test_top_k_selects_by_score_then_raster_order_5730(self, device, dtype):
        points = [((70, 100), 1.0), ((30, 20), 0.9), ((30, 60), 0.8), ((10, 110), 0.7)]
        prob = self._junction_map(points, device, dtype)
        junctions = prob_to_junctions(prob, 8, 0.0153846, 3)
        assert junctions.tolist() == [[30.0, 20.0], [30.0, 60.0], [70.0, 100.0]]

    @pytest.mark.parametrize("end", [(70, 100), (30, 100)], ids=["diagonal", "horizontal"])
    @pytest.mark.parametrize("use_junction_refinement", [False, True])
    def test_segment_endpoints_are_in_raster_order_5730(self, device, dtype, use_junction_refinement, end):
        # a line from (row, col) = (30, 20) to ``end``, with the junction at ``end`` the stronger one. Raster order puts
        # (30, 20) first: by row on the diagonal line, by column on the horizontal one. cvg/SOLD2 b2e49f2 returns these
        # endpoints in this order in both modes, moved by up to 0.75 px by the junction refinement.
        prob = self._junction_map([(end, 1.0), ((30, 20), 0.5)], device, dtype)
        heatmap = torch.zeros(96, 128, device=device, dtype=dtype)
        t = torch.linspace(0, 1, 400, device=device)
        rows = torch.round(30 + (end[0] - 30) * t).long()
        cols = torch.round(20 + (end[1] - 20) * t).long()
        heatmap[rows, cols] = 1.0
        cfg = LineDetectorCfg(
            use_heatmap_refinement=False,
            use_junction_refinement=use_junction_refinement,
            use_candidate_suppression=False,
        )
        junctions = prob_to_junctions(prob, 8, 0.0153846, 500)
        line_map, junctions, _ = LineSegmentDetectionModule(cfg).detect(junctions, heatmap)
        segments = line_map_to_segments(junctions, line_map)
        assert segments.shape == (1, 2, 2)
        assert segments[0, 0].tolist() < segments[0, 1].tolist()  # lexicographic: row, then column
        expected = torch.tensor([[30.0, 20.0], [float(end[0]), float(end[1])]], device=device, dtype=segments.dtype)
        self.assert_close(segments[0], expected, atol=1.0, rtol=0)


class TestSOLD2(BaseTester):
    def test_config_is_not_modified_5722(self):
        cfg = DetectorCfg()
        assert cfg.use_descriptor is False
        sold2 = SOLD2(pretrained=False, config=cfg)
        assert cfg.use_descriptor is False
        assert sold2.config is not cfg
        assert sold2.config.use_descriptor is True

    def test_config_dict_is_not_modified_5722(self):
        cfg = {"grid_size": 4}
        sold2 = SOLD2(pretrained=False, config=cfg)
        assert cfg == {"grid_size": 4}
        assert sold2.config.grid_size == 4
        assert sold2.config.use_descriptor is True

    def test_detector_config_is_not_modified_5722(self):
        cfg = DetectorCfg()
        detector = SOLD2_detector(pretrained=False, config=cfg)
        assert cfg.use_descriptor is False
        assert detector.config.use_descriptor is False

    def test_detector_config_dict_is_accepted_without_a_warning(self):
        # SOLD2 takes a dict of DetectorCfg fields silently; its detector-only sibling takes one the same way.
        cfg = {"grid_size": 4}
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            detector = SOLD2_detector(pretrained=False, config=cfg)
        assert cfg == {"grid_size": 4}
        assert detector.config.grid_size == 4
        assert detector.config.use_descriptor is False

    def test_match_keeps_torch_diag_5722(self, device, dtype):
        sold2 = SOLD2(pretrained=False).to(device, dtype).eval()
        diag = torch.diag
        seg1 = torch.tensor([[[10.0, 10.0], [60.0, 90.0]], [[20.0, 70.0], [80.0, 20.0]]], device=device, dtype=dtype)
        desc = torch.randn(1, 128, 24, 32, device=device, dtype=dtype)
        sold2.match(seg1, seg1 + 1.0, desc, desc.flip(-1))
        assert torch.diag is diag
        assert callable(torch.diag)
        self.assert_close(
            torch.diag(torch.ones(3, device=device, dtype=dtype)), torch.eye(3, device=device, dtype=dtype)
        )

    def test_match_segment_dtype_differs_from_descriptors_5722(self, device, dtype):
        # SOLD2.forward returns float32 segments whatever the model dtype, so match must accept segments whose
        # dtype differs from the descriptor map's, in both directions.
        sold2 = SOLD2(pretrained=False).to(device, dtype).eval()
        seg = torch.tensor(
            [[[10.0, 10.0], [60.0, 90.0]], [[20.0, 70.0], [80.0, 20.0]], [[85.0, 5.0], [85.0, 120.0]]], device=device
        )
        desc = torch.randn(1, 128, 24, 32, device=device, dtype=dtype)
        # identical segments and descriptors in both images: every line matches itself
        assert sold2.match(seg, seg, desc, desc).tolist() == [0, 1, 2]
        desc32 = desc.float()
        assert sold2.match(seg.to(dtype), seg.to(dtype), desc32, desc32).tolist() == [0, 1, 2]


class TestWunschLineMatcher(BaseTester):
    def test_needleman_wunsch_keeps_torch_diag_5722(self, device, dtype):
        diag = torch.diag
        scores = torch.rand(2, 3, 5, device=device, dtype=dtype)
        out = WunschLineMatcher().needleman_wunsch(scores)
        assert out.shape == (2,)
        assert torch.diag is diag
        self.assert_close(
            torch.diag(torch.ones(3, device=device, dtype=dtype)), torch.eye(3, device=device, dtype=dtype)
        )

    @pytest.mark.applies_to(when=lambda p: p["device_name"] != "mps", reason="MPS does not support float64")
    def test_needleman_wunsch_float64_matches_float32_5722(self, device):
        scores = torch.rand(2, 3, 5, device=device, dtype=torch.float32)
        out32 = WunschLineMatcher().needleman_wunsch(scores)
        out64 = WunschLineMatcher().needleman_wunsch(scores.double())
        assert out64.dtype == torch.float64
        self.assert_close(out64.float(), out32, low_tolerance=True)

    def test_needleman_wunsch_value(self, device, dtype):
        # one-to-one alignment: dp[-1, -1] is the best sum of (score - 0.1) over a monotone matching
        scores = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]], device=device, dtype=dtype)
        out = WunschLineMatcher().needleman_wunsch(scores)
        self.assert_close(out, torch.tensor([2.8], device=device, dtype=dtype), low_tolerance=True)

    def test_end_to_end_ranking_keeps_the_valid_match(self, device, dtype):
        # One query line, two candidate lines: the perfect match, and a line whose descriptors are the exact
        # opposite, so every point pair scores a genuine cosine similarity of -1. That candidate has no score
        # left to average on main (0 / 0 = NaN) and argsort ranks NaN last, so the single top-k slot went to it
        # and the caller got the wrong line. It is a real, very poor candidate, not padding, so the fix keeps it
        # ranked below the match instead of dropping it.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=1, cross_check=False))
        desc1 = torch.zeros(1, 8, 16, 16, device=device, dtype=dtype)
        desc1[:, 0] = 1.0
        desc2 = torch.zeros(1, 8, 16, 16, device=device, dtype=dtype)
        desc2[:, 0, :8, :] = 1.0
        desc2[:, 0, 8:, :] = -1.0
        seg1 = torch.tensor([[[10.0, 10.0], [10.0, 20.0]]], device=device, dtype=dtype)
        seg2 = torch.tensor([[[10.0, 10.0], [10.0, 20.0]], [[40.0, 10.0], [50.0, 10.0]]], device=device, dtype=dtype)
        out = matcher(seg1, seg2, desc1, desc2)
        self.assert_close(out, torch.tensor([0], device=device, dtype=torch.long))

    def test_mutual_checking_keeps_the_anti_match(self, device, dtype):
        # Both directions are checked here. The only candidate is the line with the opposite descriptors, so
        # every point pair is a genuine -1 and the two directions agree on each other. The pair must survive as
        # a match: only padding is excluded, and the two are told apart by the mask.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=1, cross_check=True))
        desc1 = torch.zeros(1, 8, 16, 16, device=device, dtype=dtype)
        desc1[:, 0] = 1.0
        desc2 = torch.zeros(1, 8, 16, 16, device=device, dtype=dtype)
        desc2[:, 0, :8, :] = 1.0
        desc2[:, 0, 8:, :] = -1.0
        seg1 = torch.tensor([[[10.0, 10.0], [10.0, 20.0]]], device=device, dtype=dtype)
        seg2 = torch.tensor([[[40.0, 10.0], [50.0, 10.0]]], device=device, dtype=dtype)
        out = matcher(seg1, seg2, desc1, desc2)
        self.assert_close(out, torch.tensor([0], device=device, dtype=torch.long))

    def test_invalid_candidate_is_excluded_from_the_retained_set(self, device, dtype):
        # With spare top-k slots a candidate with no valid point pair stays in the retained set even though it
        # ranks last, and every candidate whose similarities sit at or below the 0.1 gap scores 0 in the
        # alignment. The tie used to go to the invalid candidate because it is first in the retained order.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=10, cross_check=False))
        scores = torch.tensor(
            [
                [
                    [[-1.0, -1.0], [-1.0, -1.0]],
                    [[-0.5, -0.5], [-0.5, -0.5]],
                    [[0.0, 0.0], [0.0, 0.0]],
                ]
            ],
            device=device,
            dtype=dtype,
        )
        out = matcher.filter_and_match_lines(scores)
        self.assert_close(out, torch.tensor([1], device=device, dtype=torch.long))

    def test_padded_candidate_is_distinguished_from_genuine_minus_one(self, device, dtype):
        # Two candidates score -1 everywhere. The first one carries real scores, the second one is padding. Only
        # the padded one is excluded, so the first is still selectable. Reading the -1 sentinel as "no score"
        # instead of using the mask would lose that candidate.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=10, cross_check=False))
        scores = torch.full((1, 2, 2, 2), -1.0, device=device, dtype=dtype)
        valid = torch.zeros(1, 2, 2, 2, device=device, dtype=torch.bool)
        valid[:, 0] = True
        out = matcher.filter_and_match_lines(scores, valid)
        self.assert_close(out, torch.tensor([0], device=device, dtype=torch.long))

    def test_all_invalid_candidates_return_unmatched(self, device, dtype):
        # Every candidate is padding, so there is nothing valid to match: the query line is reported unmatched
        # instead of being paired with an invalid candidate.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=10, cross_check=False))
        scores = torch.full((2, 3, 2, 2), -1.0, device=device, dtype=dtype)
        out = matcher.filter_and_match_lines(scores)
        self.assert_close(out, torch.tensor([-1, -1], device=device, dtype=torch.long))

    def test_all_padded_candidates_return_unmatched(self, device, dtype):
        # The same case with the padding mask given explicitly: no valid point pair anywhere.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=10, cross_check=False))
        scores = torch.full((2, 3, 2, 2), -1.0, device=device, dtype=dtype)
        valid = torch.zeros(2, 3, 2, 2, device=device, dtype=torch.bool)
        out = matcher.filter_and_match_lines(scores, valid)
        self.assert_close(out, torch.tensor([-1, -1], device=device, dtype=torch.long))

    def test_no_candidate_lines(self, device, dtype):
        # (M, 0, n, n): nothing to match against, so every query line is reported as unmatched. The empty
        # candidate axis used to reach argmax(dim=1) and raise.
        matcher = WunschLineMatcher(LineMatcherCfg(top_k_candidates=1, cross_check=False))
        out = matcher.filter_and_match_lines(torch.rand(3, 0, 4, 4, device=device, dtype=dtype))
        self.assert_close(out, torch.tensor([-1, -1, -1], device=device, dtype=torch.long))


class TestKeypointsToGrid(BaseTester):
    # keypoints_to_grid feeds F.grid_sample(..., align_corners=False) in WunschLineMatcher, so its
    # normalization has to be the one the reference implementation (cvg/SOLD2,
    # sold2/misc/geometry_utils.py) trained the weights with: keypoints * 2 / img_size - 1. Until
    # #4554 it used the corner-aligned normalize_pixel_coordinates, which drifts by p / (S - 1)
    # image pixels toward the far edge under that sampler.

    def test_smoke(self, device, dtype):
        kp = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device, dtype=dtype)
        grid = keypoints_to_grid(kp, (32, 64))
        assert grid.shape == (1, 3, 1, 2)
        assert grid.dtype == dtype
        assert grid.device == kp.device

    def test_exception(self, device, dtype):
        with pytest.raises(ShapeError, match=r"Expected shape: \['N', '2'\]"):
            keypoints_to_grid(torch.zeros(3, 3, device=device, dtype=dtype), (32, 64))
        with pytest.raises(ShapeError, match=r"Expected shape: \['N', '2'\]"):
            keypoints_to_grid(torch.zeros(1, 3, 2, device=device, dtype=dtype), (32, 64))

    def test_integer_keypoints_follow_the_default_dtype(self, device):
        # Integer keypoints promote through the float arithmetic to the ambient default dtype, the
        # dtype grid_sample will expect for a descriptor map built under the same default, and the
        # values are the reference ones (0 -> -1, the half size -> 0).
        kp = torch.tensor([[0, 0], [16, 32]], device=device, dtype=torch.int64)
        grid = keypoints_to_grid(kp, (32, 64))
        assert grid.dtype == torch.get_default_dtype()
        self.assert_close(grid[0, :, 0], torch.tensor([[-1.0, -1.0], [0.0, 0.0]], device=device))

    def test_convention_matches_reference_normalization_4554(self, device, dtype):
        # Reference: cvg/SOLD2 sold2/misc/geometry_utils.py, keypoints_to_grid.
        #   grid = keypoints.float() * 2 / torch.tensor(img_size) - 1, then (x, y) reorder.
        # The figures are the issue's: on a 480x640 image with grid_size 8 (a 60x80 descriptor
        # map), grid_sample(align_corners=False) reads descriptor coordinate (g + 1) * S_desc / 2 - 0.5.
        H, W, g = 480, 640, 8
        kp = torch.tensor([[0.0, 0.0], [240.0, 320.0], [479.0, 639.0], [100.0, 639.0]], device=device, dtype=dtype)
        grid = keypoints_to_grid(kp, (H, W))

        reference = kp * 2.0 / torch.tensor([H, W], device=device, dtype=dtype) - 1.0
        reference = reference[:, [1, 0]].view(1, -1, 1, 2)
        self.assert_close(grid, reference, atol=0.0, rtol=0.0)

        desc_size = torch.tensor([W // g, H // g], device=device, dtype=dtype)  # (x, y)
        reads = (grid[0, :, 0] + 1.0) * desc_size / 2.0 - 0.5
        expected = torch.tensor(
            [[-0.5, -0.5], [39.5, 29.5], [79.375, 59.375], [79.375, 12.0]], device=device, dtype=dtype
        )
        # Pre-#4554 the same keypoints read (-0.5, -0.5), (39.5625, 29.5625), (79.5, 59.5),
        # (79.5, 12.026), i.e. half a descriptor pixel past the last centre at the far edge.
        self.assert_close(reads, expected)

    def test_convention_cell_keypoint_reads_its_own_descriptor_4554(self, device, dtype):
        # Under the reference normalization image pixel p reads descriptor coordinate p / g - 0.5, so
        # the keypoint (g * (i + 0.5), g * (j + 0.5)) lands exactly on descriptor (i, j) and sampling
        # with the matcher's align_corners=False returns that descriptor untouched. (That keypoint is
        # half an image pixel past the centre of cell (i, j) under kornia's pixel-centre convention,
        # which is the constant offset from the half-pixel mapping the docstring records.)
        # Power-of-two sizes keep every coordinate exact at half precision.
        H, W, g = 32, 64, 8
        hd, wd = H // g, W // g
        desc = torch.rand(1, 5, hd, wd, device=device, dtype=dtype)
        ii, jj = torch.meshgrid(torch.arange(hd, device=device), torch.arange(wd, device=device), indexing="ij")
        kp = torch.stack(((ii.flatten() + 0.5) * g, (jj.flatten() + 0.5) * g), dim=-1).to(dtype)
        grid = keypoints_to_grid(kp, (H, W))
        sampled = F.grid_sample(desc, grid, align_corners=False)[0, :, :, 0]  # (C, hd * wd)
        self.assert_close(sampled, desc[0].reshape(5, -1))

    def test_dynamo(self, device, dtype, torch_optimizer):
        kp = torch.tensor([[1.0, 2.0], [30.0, 60.0]], device=device, dtype=dtype)
        op = keypoints_to_grid
        op_optimized = torch_optimizer(op)
        self.assert_close(op(kp, (32, 64)), op_optimized(kp, (32, 64)))


class _FixedSOLD2Net(torch.nn.Module):
    """A SOLD2 network stand-in that returns fixed outputs."""

    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs

    def forward(self, img):
        return self.outputs


class TestConventionsSOLD2(BaseTester):
    @staticmethod
    def _maps(start, end, s_start, s_end, device, dtype, h=96, w=128):
        # Junction and line heatmaps (B, H, W) for one line from start to end, given as (x, y), with the junction
        # scores s_start and s_end.
        junctions = torch.zeros(1, h, w)
        junctions[0, start[1], start[0]], junctions[0, end[1], end[0]] = s_start, s_end
        heatmap = torch.zeros(1, h, w)
        t = torch.linspace(0, 1, 400)
        heatmap[
            0,
            torch.round(start[1] + (end[1] - start[1]) * t).long(),
            torch.round(start[0] + (end[0] - start[0]) * t).long(),
        ] = 1.0
        return junctions.to(device, dtype), heatmap.to(device, dtype)

    @staticmethod
    def _segments(model, maps, image):
        # The network is replaced by one that returns the given junction and line maps (and empty descriptors); the
        # line detector runs as usual.
        junctions, heatmap = maps
        h, w = heatmap.shape[-2:]
        descriptors = heatmap.new_zeros(1, 128, h // 4, w // 4)
        network = model.model
        model.model = _FixedSOLD2Net({"junctions": junctions, "heatmap": heatmap, "descriptors": descriptors})
        try:
            with torch.no_grad():
                return model(image)["line_segments"][0]
        finally:
            model.model = network

    @pytest.mark.parametrize("model_cls", [SOLD2_detector, SOLD2])
    def test_convention_sold2_segments_are_row_col_endpoints_in_raster_order(self, device, dtype, model_cls):
        # A line from (x, y) = (100, 30) to (20, 70) on a 96 x 128 image. Segments are (N, 2, 2) endpoints (row, col) in
        # kornia's pixel frame (flip(-1) gives (x, y)), and the first endpoint is the one with the smaller row, here the
        # one with the larger column, whatever the junction scores. Without junction refinement the endpoints are the
        # junction pixels. The default refinement (JunctionRefineCfg: 9 perturbations 0.25 px apart) moves each
        # endpoint by at most 1 px per axis, in 0.25 px steps, and does not depend on the junction scores.
        image = torch.rand(1, 1, 96, 128, device=device, dtype=dtype)
        unrefined = DetectorCfg(line_detector_cfg=LineDetectorCfg(use_junction_refinement=False))
        junctions = torch.tensor([[[30.0, 100.0], [70.0, 20.0]]], device=device)
        for config in (unrefined, None):
            model = model_cls(pretrained=False, config=config).to(device, dtype).eval()
            per_score_order = []
            for scores in ((0.5, 1.0), (1.0, 0.5)):
                maps = self._maps((100, 30), (20, 70), *scores, device, dtype)
                per_score_order.append(self._segments(model, maps, image).float())
            for segments in per_score_order:
                if config is unrefined:
                    self.assert_close(segments, junctions, rtol=0.0, atol=0.0)
                else:
                    assert (segments - junctions).abs().max() <= 1.0
                    assert torch.equal(segments * 4, (segments * 4).round())
            assert torch.equal(per_score_order[0], per_score_order[1])
        # relabelling: the transposed maps give the transposed endpoints, (row, col) in the transposed image, where the
        # other endpoint now has the smaller row and comes first
        model = model_cls(pretrained=False, config=unrefined).to(device, dtype).eval()
        maps = self._maps((30, 100), (70, 20), 0.5, 1.0, device, dtype, h=128, w=96)
        segments = self._segments(model, maps, image.transpose(-1, -2))
        self.assert_close(segments.float(), junctions.flip(-1).flip(1), rtol=0.0, atol=0.0)

    def test_convention_sold2_takes_one_channel_and_returns_maps_at_the_input_size(self, device, dtype):
        # (B, 1, H, W) with H and W multiples of 8: the junction and line heatmaps are (B, H, W), SOLD2's dense
        # descriptors (B, 128, H / 4, W / 4); a three-channel image is rejected. SOLD2.match returns an int64 index into
        # the second set of segments per segment of the first, or -1.
        # The detection threshold is raised above any probability, so that the line detector, which this pin does not
        # read, has no junctions of the random network to connect.
        model = SOLD2(pretrained=False, config=DetectorCfg(detection_thresh=2.0)).to(device, dtype).eval()
        image = torch.rand(2, 1, 64, 96, device=device, dtype=dtype)
        with torch.no_grad():
            out = model(image)
            raw = model.model(image)["descriptors"]
            with pytest.raises(ShapeError):
                model(torch.rand(1, 3, 64, 96, device=device, dtype=dtype))
        assert out["junction_heatmap"].shape == (2, 64, 96)
        assert out["line_heatmap"].shape == (2, 64, 96)
        assert out["dense_desc"].shape == (2, 128, 16, 24)
        # dense_desc is the descriptor head's output as it is, not normalised per position
        assert torch.equal(out["dense_desc"], raw)
        assert (raw.float().norm(dim=1) - 1.0).abs().max() > 0.1
        segments1 = torch.tensor([[[10.0, 10.0], [50.0, 90.0]], [[20.0, 70.0], [55.0, 20.0]]], device=device)
        segments2 = torch.cat([segments1 + 1.0, torch.tensor([[[5.0, 5.0], [5.0, 60.0]]], device=device)])
        maps = torch.rand(2, 1, 128, 16, 24, device=device)  # float32: torch 2.5.1 has no CPU half grid_sample
        matches = model.match(segments1, segments2, maps[0], maps[1])
        assert matches.dtype == torch.int64
        assert matches.shape == (2,)
        assert ((matches >= -1) & (matches < 3)).all()

    def test_convention_sold2_match_returns_int64_when_a_set_of_segments_is_empty(self, device, dtype):
        # SOLD2.match returns an int64 index per segment of line_seg1, also when either set of segments is empty:
        # an empty tensor when image 1 has no segments, -1 per segment when image 2 has none (#5915).
        model = SOLD2(pretrained=False).eval()
        segments = torch.tensor([[[10.0, 10.0], [50.0, 90.0]], [[20.0, 70.0], [55.0, 20.0]]], device=device)
        maps = torch.rand(2, 1, 128, 16, 24, device=device, dtype=dtype)
        for line_seg1, line_seg2, expected in (
            (segments[:0], segments, []),
            (segments, segments[:0], [-1, -1]),
            (segments[:0], segments[:0], []),
        ):
            matches = model.match(line_seg1, line_seg2, maps[0], maps[1])
            assert matches.dtype == torch.int64
            assert matches.device == maps.device
            assert matches.tolist() == expected
        # two non-empty sets give int64 as well (float32 maps: torch 2.5.1 has no CPU half grid_sample)
        matches = model.match(segments, segments, maps[0].float(), maps[1].float())
        assert matches.dtype == torch.int64


def _block(
    weight: list[float], bias: list[float], mean: list[float], var: float, identity: bool = False, momentum: float = 0.1
) -> list[torch.nn.Module]:
    """A float32 ``_Float32BatchNormSequential`` and a plain ``nn.Sequential`` copy of it."""
    norm = torch.nn.BatchNorm2d(len(weight), momentum=momentum)
    conv = torch.nn.Conv2d(len(weight), len(weight), 1)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor(weight))
        norm.bias.copy_(torch.tensor(bias))
        norm.running_mean.copy_(torch.tensor(mean))
        norm.running_var.fill_(var)
        if identity:  # exact in float16 too, so a float16 block and a float32 reference see the same input
            conv.weight.copy_(torch.eye(len(weight)).reshape(len(weight), len(weight), 1, 1))
            conv.bias.zero_()
        else:  # fixed, so every run checks the same numbers
            conv.weight.copy_(torch.tensor([[0.7, -0.3], [0.2, 1.1]]).reshape(2, 2, 1, 1))
            conv.bias.copy_(torch.tensor([0.05, -0.1]))
    block = _Float32BatchNormSequential(conv, norm, torch.nn.ReLU())
    plain = torch.nn.Sequential(*copy.deepcopy(list(block)))
    return [block, plain]


_X = [256.1, -512.3, 1024.7, -2048.9]


class TestFloat16HourglassBatchNorm(BaseTester):
    @pytest.mark.parametrize("convert", ["half", "to", "type"])
    @pytest.mark.parametrize("model_cls", [SOLD2, SOLD2_detector])
    def test_half_keeps_the_hourglass_statistics_in_float32(self, device, model_cls, convert):
        # The pretrained running variances of these two BatchNorms reach 2.6e6, beyond float16's 65504. Converted to
        # float16 they became inf, those channels normalized to 0 and the heatmaps held no lines. The statistics stay
        # in float32 (0.1 is not a float16 number, so nothing is rounded through float16), and every parameter
        # converts as usual, so the model keeps one parameter dtype.
        model = model_cls(pretrained=False).to(device).eval()
        norms = [fc[1] for fc in model.model.backbone_net.net.fc]
        assert len(norms) == 2
        assert all(type(norm) is torch.nn.BatchNorm2d for norm in norms)
        with torch.no_grad():
            for norm in norms:
                norm.running_mean.fill_(0.1)
                norm.running_var.fill_(2.6e6)
        reference = copy.deepcopy(norms)
        if convert == "half":
            model.half()
        elif convert == "to":
            model.to(torch.float16)
        else:
            model.type(torch.float16)
        model.to(device)
        assert {parameter.dtype for parameter in model.parameters()} == {torch.float16}
        for norm, ref in zip(norms, reference):
            for name in ("running_mean", "running_var"):
                assert getattr(norm, name).dtype == torch.float32
                self.assert_close(getattr(norm, name), getattr(ref, name), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("momentum", [0.1, None])
    @pytest.mark.parametrize("training", [True, False])
    def test_float16_block_normalizes_in_float32(self, device, training, momentum):
        block, plain = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6, identity=True, momentum=momentum)
        block, plain = block.to(device).train(training), plain.to(device).train(training)
        block.half().to(device)
        with torch.no_grad():  # the reference has the float16 parameters and the exact float32 statistics
            for parameter in plain.parameters():
                parameter.copy_(parameter.half().float())
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).half().requires_grad_()
        ref_x = x.detach().float().requires_grad_()
        for _ in range(2):
            actual = block(x)
            expected = plain(ref_x).half()
            assert actual.dtype == torch.float16
            self.assert_close(actual, expected, rtol=0.0, atol=0.0)
        actual.sum().backward()
        expected.float().sum().backward()
        self.assert_close(x.grad, ref_x.grad.half(), rtol=0.0, atol=0.0)
        for name in ("weight", "bias"):
            self.assert_close(getattr(block[1], name).grad, getattr(plain[1], name).grad.half(), rtol=0.0, atol=0.0)
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            self.assert_close(getattr(block[1], name), getattr(plain[1], name), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("track_running_stats", [True, False])
    def test_float16_block_keeps_the_batchnorm_settings(self, device, track_running_stats):
        # eps and a later track_running_stats=False reach the float32 normalization as they reach the BatchNorm.
        block, plain = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6, identity=True)
        for norm in (block[1], plain[1]):
            norm.eps = 1e-3
            norm.track_running_stats = track_running_stats
        block, plain = block.to(device).train(), plain.to(device).train()
        block.half().to(device)
        with torch.no_grad():
            for parameter in plain.parameters():
                parameter.copy_(parameter.half().float())
        x = torch.tensor([0.75, -0.5, 1.25, -1.5], device=device).repeat(4).reshape(2, 2, 2, 2).half()
        self.assert_close(block(x), plain(x.float()).half(), rtol=0.0, atol=0.0)
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            self.assert_close(getattr(block[1], name), getattr(plain[1], name), rtol=0.0, atol=0.0)

    def test_half_with_gradients_keeps_one_parameter_dtype(self, device):
        # Tools that need one dtype across the parameters keep working: optimizers, parameters_to_vector.
        block, _ = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6)
        block = block.to(device).train()
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2)
        block(x).sum().backward()
        optimizer = torch.optim.Adam(block.parameters())
        block.half()
        assert {p.dtype for p in block.parameters()} == {torch.float16}
        assert {p.grad.dtype for p in block.parameters()} == {torch.float16}
        optimizer.step()
        vector = torch.nn.utils.parameters_to_vector(block.parameters())
        torch.nn.utils.vector_to_parameters(vector, block.parameters())
        assert block(x.half()).dtype == torch.float16

    def test_weight_held_as_a_plain_tensor(self, device):
        # FSDP and DataParallel replicas hold the BatchNorm's weight and bias as plain tensors instead of parameters.
        block, plain = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6, identity=True)
        block, plain = block.to(device).eval().half(), plain.to(device).eval()
        for name in ("weight", "bias"):
            setattr(block[1], name, block[1]._parameters.pop(name).detach())
        assert not list(block[1].parameters())
        with torch.no_grad():
            for parameter in plain.parameters():
                parameter.copy_(parameter.half().float())
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).half()
        self.assert_close(block(x), plain(x.float()).half(), rtol=0.0, atol=0.0)

    def test_subclassed_batchnorm_runs_its_own_forward(self, device):
        # A wrapper or subclass of the BatchNorm, such as an FSDP-wrapped layer, is called as it is.
        class Counting(torch.nn.BatchNorm2d):
            calls = 0

            def forward(self, input: torch.Tensor) -> torch.Tensor:
                Counting.calls += 1
                return input

        block, _ = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6, identity=True)
        block = block.to(device).eval().half()
        block[1].__class__ = Counting
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).half()
        self.assert_close(block(x), torch.relu(x), rtol=0.0, atol=0.0)
        assert Counting.calls == 1

    @pytest.mark.parametrize("kind", ["forward_pre", "forward", "full_backward_pre", "full_backward"])
    def test_batchnorm_with_its_own_hooks_runs_as_a_module(self, device, kind, monkeypatch):
        # The BatchNorm is called as a module, so that its own hooks run; in the float16 model that call raises on
        # CPU, as the Convention block of SOLD2 states. A stand-in forward keeps this test to the routing.
        calls = []
        monkeypatch.setattr(torch.nn.BatchNorm2d, "forward", lambda module, input: calls.append("forward") or input)
        block, _ = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6)
        block = block.to(device).train().half()
        getattr(block[1], f"register_{kind}_hook")(lambda module, *args: calls.append(kind))
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).half()
        block(x).float().sum().backward()
        assert sorted(calls) == sorted(["forward", kind])

    def test_global_hooks_keep_the_float32_path(self, device):
        # Global module hooks, such as those of FlopCounterMode, do not see the BatchNorm, which keeps normalizing in
        # float32.
        block, plain = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6, identity=True)
        block, plain = block.to(device).eval().half(), plain.to(device).eval()
        with torch.no_grad():
            for parameter in plain.parameters():
                parameter.copy_(parameter.half().float())
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).half()
        expected = plain(x.float()).half()
        seen = []
        handle = torch.nn.modules.module.register_module_forward_hook(lambda module, args, output: seen.append(module))
        try:
            self.assert_close(block(x), expected, rtol=0.0, atol=0.0)
        finally:
            handle.remove()
        assert block[1] not in seen
        with FlopCounterMode(display=False):
            self.assert_close(block(x), expected, rtol=0.0, atol=0.0)

    def test_batchnorm_made_float16_again_runs_as_a_plain_sequential(self, device):
        # A BatchNorm converted to float16 by its own call after the block's conversion runs in float16, as before.
        block, plain = _block([0.5, -2.0], [0.25, 1.0], [0.5, -0.25], 2.0)
        block, plain = block.to(device).eval().half(), plain.to(device).eval().half()
        block[1].half()
        x = torch.tensor([0.75, -0.5, 1.25, -1.5], device=device).repeat(4).reshape(2, 2, 2, 2).half()
        self.assert_close(block(x), plain(x), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("target", [torch.bfloat16, torch.float64])
    def test_other_dtypes_convert_as_a_plain_sequential(self, device, target):
        if device.type == "mps" and target == torch.float64:
            pytest.skip("MPS does not support float64")
        block, plain = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6)
        block, plain = block.to(device, target).eval(), plain.to(device, target).eval()
        for (name, value), (_, ref) in zip(block.state_dict().items(), plain.state_dict().items()):
            assert value.dtype == ref.dtype, name
            self.assert_close(value, ref, rtol=0.0, atol=0.0)
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).to(target)
        self.assert_close(block(x), plain(x), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("target", [torch.bfloat16, torch.float64])
    def test_conversion_back_from_float16_runs_as_a_plain_sequential(self, device, target):
        # With statistics float16 can hold, a block converted to float16 and then to another dtype matches a plain
        # Sequential converted the same way.
        if device.type == "mps" and target == torch.float64:
            pytest.skip("MPS does not support float64")
        block, plain = _block([0.5, -2.0], [0.25, 1.0], [0.5, -0.25], 2.0)
        block, plain = block.to(device).eval().half().to(target), plain.to(device).eval().half().to(target)
        x = torch.tensor([0.75, -0.5, 1.25, -1.5], device=device).repeat(4).reshape(2, 2, 2, 2).to(target)
        self.assert_close(block(x), plain(x), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize("autocast_dtype", ["float16", "bfloat16"])
    def test_autocast_runs_as_a_plain_sequential(self, device, training, autocast_dtype):
        # A float32 block under autocast was never converted to float16: its BatchNorm runs exactly as before.
        skip_unsupported_autocast(device, autocast_dtype)
        block, plain = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6)
        block, plain = block.to(device).train(training), plain.to(device).train(training)
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2)
        x, ref_x = x.clone().requires_grad_(), x.clone().requires_grad_()
        with torch.autocast(device.type, dtype=getattr(torch, autocast_dtype)):
            actual, expected = block(x), plain(ref_x)
        self.assert_close(actual, expected, rtol=0.0, atol=0.0)
        actual.float().sum().backward()
        expected.float().sum().backward()
        self.assert_close(x.grad, ref_x.grad, rtol=0.0, atol=0.0)
        self.assert_close(block[1].weight.grad, plain[1].weight.grad, rtol=0.0, atol=0.0)
        self.assert_close(block[1].running_var, plain[1].running_var, rtol=0.0, atol=0.0)

    @pytest.mark.applies_to(devices=("cpu",), reason="graph capture is checked once on CPU")
    @pytest.mark.skipif(not dynamo_is_available(), reason=DYNAMO_UNAVAILABLE_REASON)
    @pytest.mark.parametrize("target", [torch.float32, torch.float16])
    def test_captured_as_one_graph(self, device, target):
        # The Dynamo of torch 2.5 to 2.8 cannot trace next() with a default.
        block, _ = _block([0.1, -2.3], [0.3, 0.7], [0.1, -0.2], 2.6e6)
        block = block.to(device, target).eval()
        x = torch.tensor(_X, device=device).repeat(4).reshape(2, 2, 2, 2).to(target)
        expected = block(x)
        torch._dynamo.reset()
        self.assert_close(torch.compile(block, backend="eager", fullgraph=True)(x), expected, rtol=0.0, atol=0.0)
        exported = torch.export.export(block, (x,), strict=True)
        self.assert_close(exported.module()(x), expected, rtol=0.0, atol=0.0)

    def test_fx_fusion_and_scripting_see_a_plain_batchnorm(self, device):
        model = SOLD2_detector(pretrained=False).to(device).eval()
        x = torch.rand(1, 1, 64, 64, device=device)
        traced = torch.fx.symbolic_trace(model.model)
        expected, actual = model.model(x), traced(x)
        for key in ("junctions", "heatmap"):
            self.assert_close(actual[key], expected[key], rtol=0.0, atol=0.0)
        block = model.model.backbone_net.net.fc[0]
        features = torch.rand(1, 256, 8, 8, device=device)
        fused = torch.ao.quantization.fuse_modules(block, [["0", "1", "2"]], inplace=False)
        block16 = copy.deepcopy(block).half()
        if torchscript_is_available():
            self.assert_close(torch.jit.script(block)(features), block(features), rtol=0.0, atol=0.0)
            self.assert_close(torch.jit.script(fused)(features), fused(features), rtol=0.0, atol=0.0)
            self.assert_close(torch.jit.script(block16)(features.half()), block16(features.half()), rtol=0.0, atol=0.0)
        model16 = copy.deepcopy(model).half()
        traced16 = torch.fx.symbolic_trace(model16.model)
        expected, actual = model16.model(x.half()), traced16(x.half())
        for key in ("junctions", "heatmap"):
            self.assert_close(actual[key], expected[key], rtol=0.0, atol=0.0)

    @pytest.mark.slow
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    def test_pretrained_half_detects_lines(self, device, data):
        img = data["image0"][..., :448, :576].to(device)
        sold2 = SOLD2(pretrained=True).to(device).eval()
        with torch.no_grad():
            out32 = sold2(img)
            out16 = sold2.half()(img.half())
        n32, n16 = len(out32["line_segments"][0]), len(out16["line_segments"][0])
        # On macOS arm64 with torch 2.14: 80 segments in float32, 80 (CPU) or 81 (MPS) in float16, and the line
        # heatmaps differ by at most 0.007. Float16 used to find no segment, with a line heatmap below 0.007.
        assert n32 > 0
        assert 0.75 * n32 <= n16 <= 1.25 * n32
        self.assert_close(out16["line_heatmap"].float(), out32["line_heatmap"], rtol=0.0, atol=0.05)

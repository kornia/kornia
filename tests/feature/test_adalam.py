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

from __future__ import annotations

import pytest
import torch

from kornia.feature import GeometryAwareDescriptorMatcher, SIFTDescriptor, laf_from_center_scale_ori, match_adalam
from kornia.feature.adalam import AdalamFilter, get_adalam_default_config
from kornia.feature.adalam.core import _merge_duplicate_matches, extract_local_patterns, select_seeds
from kornia.feature.adalam.ransac import (
    _select_inliers,
    ransac,
    stable_sort_residuals,
)
from kornia.feature.adalam.utils import (
    batch_2x2_eigenvals,
    batch_2x2_ellipse,
    dist_matrix,
    draw_first_k_couples,
    piecewise_arange,
)

from testing.base import BaseTester


class TestAdalamConfig(BaseTester):
    @pytest.mark.parametrize("config_kind", ["default", "empty", "device", "disable_filters"])
    def test_partial_config_matches_translation(self, device, dtype, config_kind):
        if config_kind == "default":
            config = None
        elif config_kind == "empty":
            config = {}
        elif config_kind == "device":
            config = {"device": device}
        else:
            config = {"orientation_difference_threshold": None, "scale_rate_threshold": None}
        original = None if config is None else config.copy()

        # Twelve distinct correspondences support real local affine fits, beyond the few-point ratio fallback.
        points = torch.tensor(
            [[100 + 16 * col, 100 + 16 * row] for row in range(3) for col in range(4)], device=device, dtype=dtype
        )
        moved = points + points.new_tensor([8, 16])
        descriptors = torch.eye(12, device=device, dtype=dtype)
        orientations = None if config_kind == "disable_filters" else torch.zeros(12, device=device, dtype=dtype)
        scales = None if config_kind == "disable_filters" else torch.ones(12, device=device, dtype=dtype)
        image_shape = (480, 640)

        matches, quality = AdalamFilter(config).match_and_filter(
            points,
            moved,
            descriptors,
            descriptors,
            image_shape,
            image_shape,
            orientations,
            orientations,
            scales,
            scales,
            return_dist=True,
        )
        expected_device = device if config_kind == "device" else torch.device("cpu")
        indices = torch.arange(12, device=expected_device)
        self.assert_close(matches, torch.stack((indices, indices), dim=-1))
        assert quality.shape == (12, 1)
        assert quality.dtype == torch.float32
        assert quality.device == expected_device
        assert torch.isfinite(quality).all()
        assert ((quality > 0) & (quality <= 1 / 200)).all()

        # The functional wrapper already fills omitted defaults; both public entry points must agree.
        lafs = laf_from_center_scale_ori(points[None])
        moved_lafs = lafs.clone()
        moved_lafs[..., 2] = moved[None]
        expected_quality, expected_matches = match_adalam(
            descriptors, descriptors, lafs, moved_lafs, config=config, hw1=image_shape, hw2=image_shape
        )
        self.assert_close(matches, expected_matches.to(matches))
        self.assert_close(quality, expected_quality.to(quality))
        assert config == original


class TestAdalamRatioScores(BaseTester):
    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="match_adalam runs in float32")
    def test_duplicate_and_equidistant_descriptors_score_one(self, device, dtype):
        # Four keypoints cannot hold a seed neighbourhood (min_inliers is 6), so match_and_filter returns the
        # ratio-test fallback with the squared-distance ratios. Orthogonal base vectors keep the distances exact.
        dim = 8
        d1 = torch.zeros(4, dim, device=device, dtype=dtype)
        d2 = torch.zeros(8, dim, device=device, dtype=dtype)
        # Two exact duplicate targets: equal smallest and second distances of 0 score 1.0, not 0.0.
        d1[0, 0] = 1.0
        d2[0, 0] = d2[1, 0] = 1.0
        # Two targets at distance 0.02 from d1[1], squared distance 0.0004: equidistant, ratio 1.0, not 0.4.
        d1[1, 1] = 1.0
        d2[2, 1] = d2[3, 1] = 1.0
        d2[2, 2] = 0.02
        d2[3, 2] = -0.02
        # Unique near neighbours at 0.005 and 0.02: ratio (0.005 / 0.02) ** 2 = 0.0625, not the clamped 0.025.
        d1[2, 3] = 1.0
        d2[4, 3], d2[4, 4] = 1.0, 0.005
        d2[5, 3], d2[5, 4] = 1.0, 0.02
        # Unique exact match with a second neighbour at 0.01: kept with ratio 0.0.
        d1[3, 5] = 1.0
        d2[6, 5] = 1.0
        d2[7, 5], d2[7, 6] = 1.0, 0.01

        k1 = torch.tensor([[10.0, 10.0], [30.0, 10.0], [50.0, 10.0], [70.0, 10.0]], device=device, dtype=dtype)
        k2 = torch.arange(8.0, device=device, dtype=dtype)[:, None].repeat(1, 2) * 20.0 + 10.0
        config = {
            "device": device,
            "orientation_difference_threshold": None,
            "scale_rate_threshold": None,
        }
        matches, scores = AdalamFilter(config).match_and_filter(
            k1, k2, d1, d2, (200, 200), (200, 200), return_dist=True
        )

        assert matches.tolist() == [[2, 4], [3, 6]]
        assert scores.dtype == torch.float32
        self.assert_close(scores, torch.tensor([[0.0625745], [0.0]], device=device))

    @pytest.mark.applies_to(devices=("cpu", "cuda"), dtypes=("float32",), reason="SIFTDescriptor runs in float32")
    def test_match_adalam_rejects_duplicate_sift_descriptors_7291(self, device, dtype):
        # The flat patches of sd1 and sd2 are identical, so their zero ratio of 0 / 0 must be ambiguous (1.0)
        # and rejected, leaving only the unique corner match instead of letting the duplicate outrank it.
        sift = SIFTDescriptor(32).to(device=device)
        flat = torch.full((3, 1, 32, 32), 0.5, device=device, dtype=dtype)
        corner = torch.zeros(1, 1, 32, 32, device=device, dtype=dtype)
        corner[0, 0, :16, :16] = 1.0
        desc1 = sift(torch.cat([flat[:1], corner], dim=0))
        desc2 = sift(torch.cat([flat[:2], corner], dim=0))
        lafs1 = laf_from_center_scale_ori(torch.tensor([[[10.0, 10.0], [50.0, 50.0]]], device=device, dtype=dtype))
        lafs2 = laf_from_center_scale_ori(
            torch.tensor([[[10.0, 10.0], [90.0, 90.0], [50.0, 50.0]]], device=device, dtype=dtype)
        )

        quality, matches = match_adalam(desc1, desc2, lafs1, lafs2, hw1=(100, 100), hw2=(100, 100))

        assert matches.tolist() == [[1, 2]]
        assert quality.shape == (1, 1)
        assert torch.isfinite(quality).all()


class TestAdalamExact(BaseTester):
    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="filter_matches requires full-precision coordinates")
    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("sigma", [0.0, 0.001, 0.01, 0.02, 0.05, 0.5])
    def test_translation_5866(self, device, dtype, seed, sigma):
        g = torch.Generator().manual_seed(seed)
        n = 200
        xy = torch.rand(n, 2, generator=g, dtype=torch.float64) * torch.tensor([639.0, 479.0])
        scores = 0.5 * torch.rand(n, generator=g, dtype=torch.float64)
        noise = torch.randn(n, 2, generator=g, dtype=torch.float64)
        moved = (xy + torch.tensor([20.0, 10.0]) + sigma * noise).to(device, dtype)
        xy, scores = xy.to(device, dtype), scores.to(device, dtype)
        zero, scale = torch.zeros(n, device=device, dtype=dtype), torch.full((n,), 10.0, device=device, dtype=dtype)
        indices = torch.arange(n, device=device)
        config = get_adalam_default_config()
        config["device"] = device
        matches, quality = AdalamFilter(config).filter_matches(
            xy, moved, indices, scores, None, (480, 640), (480, 640), zero, zero, scale, scale, return_dist=True
        )
        if sigma <= 0.001:
            self.assert_close(matches, torch.stack([indices, indices], dim=-1))
        else:
            assert len(matches) >= 0.9 * n
            self.assert_close(matches[:, 0], matches[:, 1])
        assert torch.isfinite(quality).all()
        assert (quality <= 1 / config["min_confidence"]).all()

    @pytest.mark.parametrize("api", ["functional", "module"])
    @pytest.mark.parametrize("translated", [False, True])
    def test_public_matchers_5866(self, device, dtype, api, translated):
        g = torch.Generator().manual_seed(4)
        n = 200
        # Even coordinates below 512 stay exact in bfloat16 after the +16 shift; odd values in [240, 256) do not.
        xy = (2 * torch.randint(0, 200, (1, n, 2), generator=g)).to(device, dtype)
        desc = torch.randn(n, 32, generator=g).to(device, dtype)
        lafs = laf_from_center_scale_ori(xy, torch.full((1, n, 1, 1), 10.0, device=device, dtype=dtype))
        moved = lafs.clone()
        if translated:
            moved[..., 2] += 16
        if api == "functional":
            quality, matches = match_adalam(desc, desc, lafs, moved, hw1=(480, 640), hw2=(480, 640))
        else:
            quality, matches = GeometryAwareDescriptorMatcher("adalam")(desc, desc, lafs, moved)
        indices = torch.arange(n, device=device)
        self.assert_close(matches, torch.stack([indices, indices], dim=-1))
        assert torch.isfinite(quality).all()

    @pytest.mark.applies_to(
        devices=("cpu", "cuda"), dtypes=("float32",), reason="float32 matching inside an autocast region"
    )
    @pytest.mark.parametrize("autocast_dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("use_dm", [False, True])
    def test_autocast_preserves_close_descriptor_matches(self, device, dtype, autocast_dtype, use_dm):
        if device.type == "cuda" and autocast_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("bfloat16 autocast requires a supported CUDA device")
        # Unit vectors near a common descriptor model similar-looking patches. Each descriptor has one exact
        # counterpart, so the expected matches are the identity, independently of the distance implementation.
        generator = torch.Generator().manual_seed(2)
        desc = torch.nn.functional.normalize(
            torch.ones(12, 16) + 0.03 * torch.randn(12, 16, generator=generator), dim=1
        ).to(device=device, dtype=dtype)
        xy = torch.tensor(
            [
                [100, 100],
                [120, 100],
                [140, 100],
                [160, 100],
                [100, 120],
                [120, 120],
                [140, 120],
                [160, 120],
                [100, 140],
                [120, 140],
                [140, 140],
                [160, 140],
            ],
            device=device,
            dtype=dtype,
        ).unsqueeze(0)
        lafs = laf_from_center_scale_ori(xy, torch.full((1, 12, 1, 1), 10.0, device=device, dtype=dtype))
        moved = lafs.clone()
        moved[..., 2] = xy @ xy.new_tensor([[1.125, -0.125], [0.125, 1.125]]) + xy.new_tensor([4.0, 8.0])
        dm = torch.cdist(desc, desc) if use_dm else None
        with torch.autocast(device.type, dtype=autocast_dtype):
            quality, matches = match_adalam(desc, desc, lafs, moved, hw1=(480, 640), hw2=(480, 640), dm=dm)
        expected = torch.arange(12, device=device)
        self.assert_close(matches, torch.stack((expected, expected), dim=1))
        assert torch.isfinite(quality).all()
        assert (quality >= 0).all()
        assert quality.dtype == torch.float32

    @pytest.mark.applies_to(
        devices=("cpu", "cuda"), dtypes=("float32",), reason="float32 keypoint distances inside an autocast region"
    )
    @pytest.mark.parametrize("autocast_dtype", [torch.float16, torch.bfloat16])
    def test_autocast_keeps_pixel_keypoint_distances(self, device, dtype, autocast_dtype):
        if device.type == "cuda" and autocast_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("bfloat16 autocast requires a supported CUDA device")
        # Seeds and neighbourhoods compare squared keypoint distances in pixels. With the coordinate products in
        # float16, 400 * 403 + 300 * 304 overflows and the distances near the first two keypoints become -inf; in
        # bfloat16 the distance 25 between them comes out as -1031. The expected values are exact in float32.
        k = torch.tensor([[400.0, 300.0], [403.0, 304.0], [10.0, 20.0]], device=device, dtype=dtype)
        with torch.autocast(device.type, dtype=autocast_dtype):
            dist = dist_matrix(k, k)
        expected = torch.tensor(
            [[0.0, 25.0, 230500.0], [25.0, 0.0, 235105.0], [230500.0, 235105.0, 0.0]], device=device, dtype=dtype
        )
        self.assert_close(dist, expected)

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    @pytest.mark.parametrize("refit", [False, True])
    @pytest.mark.parametrize("n_inliers,n_outliers,seed", [(40, 8, 9), (9, 0, 0)])
    def test_affine_with_outliers(self, device, dtype, refit, n_inliers, n_outliers, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(n_inliers + n_outliers, 2, generator=g).to(device, dtype) - 0.5
        x[0] = 0
        affine = torch.tensor([[1.1, -0.2], [0.1, 0.9]], device=device, dtype=dtype)
        y = x @ affine.T
        y[n_inliers:] += 10
        config = get_adalam_default_config()
        config["device"] = device
        indices, fitted, confidence, counts = ransac(x, y, torch.tensor([len(x)], device=device), config, refit=refit)
        self.assert_close(indices.sort().values, torch.arange(n_inliers, device=device))
        self.assert_close(fitted[0], affine)
        assert counts.tolist() == [n_inliers]
        assert torch.isfinite(confidence).all()
        assert (confidence >= config["min_confidence"]).all()

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    @pytest.mark.parametrize("case", ["duplicates", "minimal", "collinear", "bad_scale", "one_target"])
    @pytest.mark.parametrize("refit", [False, True])
    def test_no_manufactured_support(self, device, dtype, case, refit):
        g = torch.Generator().manual_seed(17)
        x = torch.rand(40, 2, generator=g).to(device, dtype) - 0.5
        x[0] = 0
        if case == "duplicates":
            x = x[:5].repeat(8, 1)
        elif case == "collinear":
            x[:, 1] = 0
        y = x.clone()
        if case == "minimal":
            y[3:] = 10 + torch.rand(37, 2, generator=g).to(device, dtype)
        elif case == "bad_scale":
            y *= 10
        elif case == "one_target":
            y[:] = 0
        config = get_adalam_default_config()
        config["device"] = device
        _, _, confidence, counts = ransac(x, y, torch.tensor([len(x)], device=device), config, refit=refit)
        accepted = (confidence >= config["min_confidence"]) & (counts * (1 - 1 / confidence) >= config["min_inliers"])
        assert not accepted.any()

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="filter_matches requires full-precision coordinates")
    @pytest.mark.parametrize("refit", [False, True])
    def test_supported_exact_duplicates_are_retained(self, device, dtype, refit):
        points = torch.rand(12, 2, generator=torch.Generator().manual_seed(17)) - 0.5
        points[0] = 0
        xy = (100 + 30 * points.repeat(10, 1)).to(device, dtype)
        indices = torch.arange(len(xy), device=device)
        config = get_adalam_default_config()
        config.update(device=device, refit=refit)
        matches = AdalamFilter(config).filter_matches(
            xy, xy, indices, torch.linspace(0.1, 0.6, len(xy), device=device, dtype=dtype), None, (480, 640), (480, 640)
        )
        # Identity geometry has 12 distinct supporting locations; every repeated observation is also correct.
        self.assert_close(matches, torch.stack([indices, indices], dim=-1))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    @pytest.mark.parametrize("radius", [0.0, 0.01])
    def test_consensus_radius_includes_duplicate_ties(self, device, dtype, radius):
        # Group 0: 12 distinct inliers, ten copies each, and one outlier. Group 1: no support.
        points = torch.arange(12, device=device, dtype=dtype).unsqueeze(1).repeat(10, 2)
        points = torch.cat([points, points.new_tensor([[20, 20]]), points])
        dims = torch.tensor([121, 120], device=device)
        groups = torch.arange(2, device=device).repeat_interleave(dims)
        residuals = torch.full((1, 241), 2.0, device=device, dtype=dtype)
        residuals[:, :120] = radius
        result = _select_inliers(
            residuals,
            points,
            points,
            groups,
            dims,
            torch.tensor([0, 121], device=device),
            torch.eye(2, device=device, dtype=dtype).expand(1, 2, 2, 2),
            get_adalam_default_config(),
        )
        self.assert_close(result[1], torch.arange(120, device=device))
        assert result[2].tolist() == [120, 0]
        self.assert_close(result[0], torch.zeros(120, device=device, dtype=torch.long))
        # Confidence counts the 12 distinct locations minus three reserved samples, never the copies.
        expected = 9 / (13 * max(radius**2, 2.0**-24))
        self.assert_close(result[4], torch.tensor([expected, 0], device=device, dtype=dtype))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    @pytest.mark.parametrize("refit", [False, True])
    def test_mixed_exact_and_noisy_consensus(self, device, dtype, refit):
        g = torch.Generator().manual_seed(0)
        x = torch.rand(60, 2, generator=g).to(device, dtype) - 0.5
        x[0] = 0
        y = x @ torch.tensor([[1.1, -0.2], [0.1, 0.9]], device=device, dtype=dtype).T
        y[20:50] += 0.004 * torch.randn(30, 2, generator=g).to(device, dtype)
        y[50:] += 10
        config = get_adalam_default_config()
        config["device"] = device
        indices, _, _, counts = ransac(x, y, torch.tensor([60], device=device), config, refit=refit)
        # The first 50 correspondences follow the specified affine; the others are displaced by 10.
        self.assert_close(indices.sort().values, torch.arange(50, device=device))
        assert counts.tolist() == [50]

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    def test_dense_core_does_not_subsidize_sparse_outlier_tail(self, device, dtype):
        points = torch.arange(50, device=device, dtype=dtype).unsqueeze(1).repeat(1, 2)
        residuals = torch.cat(
            [
                torch.zeros(30, device=device, dtype=dtype),
                torch.linspace(0.001, 0.005, 10, device=device, dtype=dtype),
                torch.linspace(0.025, 0.06, 10, device=device, dtype=dtype),
            ]
        ).unsqueeze(0)
        result = _select_inliers(
            residuals,
            points,
            points,
            torch.zeros(50, device=device, dtype=torch.long),
            torch.tensor([50], device=device),
            torch.tensor([0], device=device),
            torch.eye(2, device=device, dtype=dtype).expand(1, 1, 2, 2),
            get_adalam_default_config(),
        )
        # Cumulative confidence at r=0.06 is 47 / (50 * 0.06**2) = 261.1 >= 200, but the
        # marginal density of the sparse outer 10 samples is below min_confidence.
        assert result[2].tolist() == [40]
        self.assert_close(result[1], torch.arange(40, device=device))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="filter_matches requires full-precision coordinates")
    @pytest.mark.parametrize("sigma", [0.1, 0.3, 0.5])
    def test_high_resolution_subpixel_matches(self, device, dtype, sigma):
        g = torch.Generator().manual_seed(0)
        n = 2000
        xy = torch.rand(n, 2, generator=g, dtype=torch.float64) * torch.tensor([3999.0, 2999.0])
        scores = 0.5 * torch.rand(n, generator=g, dtype=torch.float64)
        moved = xy + torch.tensor([20.0, 10.0]) + sigma * torch.randn(n, 2, generator=g, dtype=torch.float64)
        config = get_adalam_default_config()
        config["device"] = device
        matches = AdalamFilter(config).filter_matches(
            xy.to(device, dtype),
            moved.to(device, dtype),
            torch.arange(n, device=device),
            scores.to(device, dtype),
            None,
            (3000, 4000),
            (3000, 4000),
        )
        assert len(matches) >= 0.99 * n
        self.assert_close(matches[:, 0], matches[:, 1])

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    @pytest.mark.parametrize("case", ["noisy_duplicates", "random", "minimal_plus_duplicates"])
    def test_noisy_false_fits_have_no_independent_support(self, device, dtype, case):
        g = torch.Generator().manual_seed(37)
        x = torch.rand(60, 2, generator=g).to(device, dtype) - 0.5
        y = torch.rand(60, 2, generator=g).to(device, dtype) - 0.5
        if case == "noisy_duplicates":
            x = x[:5].repeat(12, 1)
            y = x + 0.004 * torch.randn(60, 2, generator=g).to(device, dtype)
        elif case == "minimal_plus_duplicates":
            x[:30] = x[:3].repeat(10, 1)
            y[:30] = x[:30]
        x[0] = y[0] = 0
        config = get_adalam_default_config()
        config["device"] = device
        for refit in (False, True):
            indices, _, confidence, counts = ransac(x, y, torch.tensor([60], device=device), config, refit=refit)
            assert counts.sum().item() == len(indices)
            assert not (confidence >= config["min_confidence"]).any()

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    def test_neighbourhood_isolation(self, device, dtype):
        n = 20
        g = torch.Generator().manual_seed(7)
        # The same source/target geometry occurs in both groups and must count separately.
        xy = torch.rand(n, 2, generator=g).to(device, dtype).repeat(2, 1)
        residuals = torch.zeros(1, 2 * n, device=device, dtype=dtype)
        residuals[0, n:] = torch.linspace(0.001, 0.01, n, device=device, dtype=dtype)
        groups = torch.arange(2, device=device).repeat_interleave(n)
        dims = torch.full((2,), n, device=device, dtype=torch.long)
        offsets = torch.tensor([0, n], device=device)
        config = get_adalam_default_config()
        result = _select_inliers(
            residuals,
            xy,
            xy,
            groups,
            dims,
            offsets,
            torch.eye(2, device=device, dtype=dtype).expand(1, 2, 2, 2),
            config,
        )
        self.assert_close(result[1][result[0] == 0], torch.arange(n, device=device))
        self.assert_close(result[1][result[0] == 1].sort().values, torch.arange(n, 2 * n, device=device))
        assert result[2].tolist() == [n, n]
        residuals.zero_()
        result = _select_inliers(
            residuals,
            xy,
            xy,
            groups,
            dims,
            offsets,
            torch.eye(2, device=device, dtype=dtype).expand(1, 2, 2, 2),
            config,
        )
        self.assert_close(result[1], torch.arange(2 * n, device=device))
        assert result[2].tolist() == [n, n]

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    @pytest.mark.parametrize("preferred_correct", [False, True])
    def test_conflicting_duplicates_keep_descriptor_preference(self, device, dtype, preferred_correct):
        points = torch.arange(9, device=device, dtype=dtype).unsqueeze(1).repeat(1, 2)
        x = points.repeat(2, 1)
        y = torch.cat([points + 20, points])
        if preferred_correct:
            y = y.flip(0)
            x = x.flip(0)
        residuals = (y - x).norm(dim=-1).unsqueeze(0)
        result = _select_inliers(
            residuals,
            x,
            y,
            torch.zeros(18, device=device, dtype=torch.long),
            torch.tensor([18], device=device),
            torch.tensor([0], device=device),
            torch.eye(2, device=device, dtype=dtype).expand(1, 1, 2, 2),
            get_adalam_default_config(),
        )
        # Samples arrive in descriptor-score order. A later duplicate cannot replace
        # the preferred observation merely because a hypothesis fits it better.
        assert result[2].tolist() == ([9] if preferred_correct else [0])
        assert len(result[1]) == result[2].sum()

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    def test_equal_support_prefers_tighter_consensus(self, device, dtype):
        points = torch.arange(20, device=device, dtype=dtype).unsqueeze(1).repeat(1, 2)
        residuals = torch.tensor([[0.02], [0.01]], device=device, dtype=dtype).expand(2, 20)
        result = _select_inliers(
            residuals,
            points,
            points,
            torch.zeros(20, device=device, dtype=torch.long),
            torch.tensor([20], device=device),
            torch.tensor([0], device=device),
            torch.eye(2, device=device, dtype=dtype).expand(2, 1, 2, 2),
            get_adalam_default_config(),
        )
        assert result[2].tolist() == [20]
        assert result[3].tolist() == [1]
        # 20 distinct points minus the 3 reserved samples, over 20 * 0.01**2.
        self.assert_close(result[4], torch.tensor([8500.0], device=device, dtype=dtype))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    def test_empty_consensus_between_supported_neighbourhoods(self, device, dtype):
        points = torch.arange(36, device=device, dtype=dtype).unsqueeze(1).repeat(1, 2)
        residuals = torch.zeros(1, 36, device=device, dtype=dtype)
        residuals[:, 12:24] = 2
        groups = torch.arange(3, device=device).repeat_interleave(12)
        result = _select_inliers(
            residuals,
            points,
            points,
            groups,
            torch.tensor([12, 12, 12], device=device),
            torch.tensor([0, 12, 24], device=device),
            torch.eye(2, device=device, dtype=dtype).expand(1, 3, 2, 2),
            get_adalam_default_config(),
        )
        assert result[2].tolist() == [12, 0, 12]
        expected = torch.cat([torch.arange(12, device=device), torch.arange(24, 36, device=device)])
        self.assert_close(result[1], expected)
        self.assert_close(result[0], groups[expected])
        assert result[4][1] == 0

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    def test_residual_order_survives_large_group_ids(self, device, dtype):
        groups = torch.full((4,), 5000, device=device, dtype=torch.long)
        residuals = torch.tensor([[0.0100001, 0.01, 2.0, 0.0]], device=device, dtype=dtype)
        sorted_residuals, order = stable_sort_residuals(residuals, groups)
        self.assert_close(order, torch.tensor([[3, 1, 0, 2]], device=device))
        self.assert_close(sorted_residuals, residuals.sort().values)

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="local RANSAC uses full-precision coordinates")
    def test_equal_residual_sort(self, device, dtype):
        groups = torch.tensor([1, 0, 1, 0], device=device)
        residuals = torch.zeros(1, 4, device=device, dtype=dtype)
        sorted_residuals, order = stable_sort_residuals(residuals, groups)
        self.assert_close(groups[order[0]], groups.sort().values)
        self.assert_close(sorted_residuals, residuals)


class TestDrawFirstKCouples(BaseTester):
    def test_no_host_scalar_reads(self, device):
        dims = torch.tensor([3, 17, 1000], device=device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            couples = draw_first_k_couples(128, dims, device)
        assert couples.shape == (128, 2, 3)
        assert not any(event.key == "aten::_local_scalar_dense" for event in profile.key_averages())

    @pytest.mark.parametrize("k", [0, 1, 2, 3, 4, 6, 7, 127, 128, 136, 137])
    def test_couples_are_the_first_k_distinct_pairs(self, k, device):
        # The k couples are the pairs (i, j), j < i, in row order. The residual row after the complete ones used
        # its length as its first index, so it repeated couples already drawn: 8 of the default 128.
        couples = draw_first_k_couples(k, torch.tensor([1000], device=device), device)
        expected = [(i, j) for i in range(1, k + 2) for j in range(i)][:k]
        assert couples.shape == (k, 2, 1)
        assert [tuple(c) for c in couples[:, :, 0].tolist()] == expected

    def test_couples_wrap_per_region(self, device):
        # Each region's couples are reduced modulo its own number of samples, so a region smaller than the couples
        # need wraps: here (3, 0) becomes (0, 0), a rank-deficient pair that the minimal fit marks as NaN.
        couples = draw_first_k_couples(4, torch.tensor([1000, 3], device=device), device)
        self.assert_close(couples[:, :, 0], torch.tensor([[1, 0], [2, 0], [2, 1], [3, 0]], device=device))
        self.assert_close(couples[:, :, 1], torch.tensor([[1, 0], [2, 0], [2, 1], [0, 0]], device=device))


class TestMergeDuplicateMatches(BaseTester):
    def test_keeps_each_match_once_with_its_smallest_distance_ratio(self, device, dtype):
        # overlapping neighbourhoods accept a match in several local RANSACs; the most confident copy is reported, in
        # whatever order the copies come
        matches = torch.tensor([[0, 1], [2, 3], [0, 1], [0, 1], [2, 0]], device=device)
        dists = torch.tensor([0.5, 0.2, 0.1, 0.9, 0.4], device=device, dtype=dtype)
        for order in ([0, 1, 2, 3, 4], [3, 4, 1, 2, 0]):
            unique, best = _merge_duplicate_matches(matches[order], dists[order], 5)
            assert unique.tolist() == [[0, 1], [2, 0], [2, 3]]
            self.assert_close(best, torch.tensor([0.1, 0.4, 0.2], device=device, dtype=dtype))

    def test_many_copies_and_ties_give_the_minimum_of_each_match(self, device, dtype):
        g = torch.Generator().manual_seed(0)
        matches = torch.randint(0, 6, (300, 2), generator=g)
        dists = torch.randint(0, 10, (300,), generator=g) / 10  # ties within and across matches
        unique, best = _merge_duplicate_matches(matches.to(device), dists.to(device, dtype), 6)
        expected = {}
        for (i, j), d in zip(matches.tolist(), dists.tolist()):
            expected[(i, j)] = min(d, expected.get((i, j), d))
        assert unique.tolist() == [list(key) for key in sorted(expected)]
        self.assert_close(best, torch.tensor([expected[key] for key in sorted(expected)], device=device, dtype=dtype))

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="seed selection uses full-precision coordinates")
    @pytest.mark.parametrize("use_mnn", [False, True])
    def test_select_seeds_from_k1_matches_precomputed_dist_matrix(self, device, dtype, use_mnn):
        g = torch.Generator().manual_seed(11)
        k1 = (torch.rand(120, 2, generator=g) * 500.0).to(device, dtype)
        scores1 = torch.rand(120, generator=g).to(device, dtype)
        fnn12 = torch.randint(0, 120, (120,), generator=g).to(device)
        mnn = (torch.rand(120, generator=g) > 0.3).to(device) if use_mnn else None
        dist1 = dist_matrix(k1, k1)
        s1_mat, s2_mat = select_seeds(dist1, 40.0, scores1, fnn12, mnn)
        s1_k1, s2_k1 = select_seeds(None, 40.0, scores1, fnn12, mnn, k1=k1)
        self.assert_close(s1_k1, s1_mat)
        self.assert_close(s2_k1, s2_mat)

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="2x2 eigenvalues use full-precision matrices")
    def test_batch_2x2_eigenvals_and_piecewise_arange(self, device, dtype):
        g = torch.Generator().manual_seed(5)
        m = torch.randn(16, 2, 2, generator=g).to(device, dtype)
        evals_only = batch_2x2_eigenvals(m)
        evals_full, _ = batch_2x2_ellipse(m)
        self.assert_close(evals_only, evals_full)
        idx = torch.tensor([0, 0, 0, 3, 3, 3, 3, 1, 1, 2], device=device)
        self.assert_close(piecewise_arange(idx), torch.tensor([0, 1, 2, 0, 1, 2, 3, 0, 1, 0], device=device))


class TestExtractLocalPatterns(BaseTester):
    @pytest.mark.parametrize("case", ["unit_boundary", "unbounded"])
    def test_scores_stay_within_their_seed(self, device, dtype, case):
        n_per_seed = 25
        n_total = 2 * n_per_seed
        k1 = torch.zeros(n_total, 2, device=device, dtype=dtype)
        k1[:n_per_seed, 0] = torch.arange(n_per_seed, device=device, dtype=dtype)
        k1[n_per_seed:, 0] = 100.0 + torch.arange(n_per_seed, device=device, dtype=dtype)
        k2 = k1 + torch.tensor([3.0, -2.0], device=device, dtype=dtype)
        fnn12 = torch.arange(n_total, device=device)
        im1seeds = torch.tensor([0, n_per_seed], device=device)
        im2seeds = im1seeds.clone()
        mask = torch.zeros(2, n_total, device=device, dtype=torch.bool)
        mask[0, :n_per_seed] = True
        mask[1, n_per_seed:] = True

        if case == "unit_boundary":
            # Ratio scores of 1.0 (equidistant top-2 descriptors) in seed 0 and 0.0 in seed 1
            # both gave `score + ransidx == 1.0`, letting unstable argsort swap samples across seeds.
            scores = torch.ones(n_total, device=device, dtype=dtype)
            scores[0] = 0.1
            scores[n_per_seed:] = 0.0
            scores[n_per_seed + 1 : n_per_seed + 5] = 0.5
        else:
            scores = torch.linspace(2.5, -0.5, n_total, device=device, dtype=dtype)

        im1loc, im2loc, ransidx, tokp1, tokp2 = extract_local_patterns(fnn12, mask, k1, k2, im1seeds, im2seeds, scores)

        if case == "unit_boundary":
            # Verify exact seed boundaries, score order, completeness, and stable order among ties.
            expected = torch.tensor([*range(25), 25, *range(30, 50), *range(26, 30)], device=device)
            self.assert_close(tokp1, expected)

        for seed_id in range(2):
            sel = ransidx == seed_id
            seed_kps = tokp1[sel]
            assert mask[seed_id, seed_kps].all()
            seed_scores = scores[seed_kps]
            assert (seed_scores[1:] >= seed_scores[:-1]).all()
            self.assert_close(im1loc[sel], k1[seed_kps] - k1[im1seeds[seed_id]])
            self.assert_close(im2loc[sel], k2[tokp2[sel]] - k2[im2seeds[seed_id]])
        self.assert_close(tokp2, fnn12[tokp1])

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="precision check targets float32/float64 scores")
    def test_score_order_survives_large_seed_indices(self, device, dtype):
        # At seed index 500, float32 spacing is about 3.05e-5. Adding the seed index collapses
        # distinct scores near 0.5 and rounds 500 + (1 - 1e-6) up to 501.0 (colliding with seed 501).
        num_seeds = 502
        n_total = num_seeds + 3
        k1 = torch.arange(2 * n_total, device=device, dtype=dtype).reshape(n_total, 2)
        k2 = k1.clone()
        fnn12 = torch.arange(n_total, device=device)
        im1seeds = torch.arange(num_seeds, device=device)
        im2seeds = im1seeds.clone()
        mask = torch.zeros(num_seeds, n_total, device=device, dtype=torch.bool)
        mask[torch.arange(num_seeds, device=device), torch.arange(num_seeds, device=device)] = True
        extra = torch.tensor([num_seeds, num_seeds + 1, num_seeds + 2], device=device)
        mask[500, extra] = True

        scores = torch.full((n_total,), 0.25, device=device, dtype=dtype)
        scores[500] = 0.500001
        scores[num_seeds] = 0.5
        scores[num_seeds + 1] = 1.0 - 1e-6
        scores[num_seeds + 2] = 0.500002
        scores[501] = 0.0

        _, _, ransidx, tokp1, _ = extract_local_patterns(fnn12, mask, k1, k2, im1seeds, im2seeds, scores)
        assert tokp1[ransidx == 500].tolist() == [num_seeds, 500, num_seeds + 2, num_seeds + 1]
        assert tokp1[ransidx == 501].tolist() == [501]

    @pytest.mark.applies_to(dtypes=("float32", "float64"), reason="match_adalam runs in float32")
    def test_match_adalam_preserves_exact_inliers_next_to_tied_descriptors(self, device, dtype):
        g = torch.Generator().manual_seed(0)
        pts0_good = torch.tensor(
            [[50.0 + 3.0 * i, 50.0 + 3.0 * (i % 3)] for i in range(10)], device=device, dtype=dtype
        )
        pts0_tie = torch.tensor(
            [[52.0 + 2.0 * (i % 10), 55.0 + 2.0 * (i // 10)] for i in range(40)], device=device, dtype=dtype
        )
        pts1_exact = torch.tensor(
            [[500.0 + 4.0 * (i % 3), 500.0 + 4.0 * (i // 3)] for i in range(9)], device=device, dtype=dtype
        )
        pts1_mid = torch.tensor(
            [[520.0 + 4.0 * (i % 5), 520.0 + 4.0 * (i // 5)] for i in range(10)], device=device, dtype=dtype
        )
        # An isolated exact-descriptor outlier that AdaLAM's ratio fallback would keep,
        # ensuring this test exercises local RANSAC verification rather than the fallback.
        pt_iso_outlier_1 = torch.tensor([[300.0, 100.0]], device=device, dtype=dtype)
        pt_iso_outlier_2 = torch.tensor([[100.0, 500.0]], device=device, dtype=dtype)

        k1_all = torch.cat([pts0_good, pts0_tie, pts1_exact, pts1_mid, pt_iso_outlier_1], dim=0)
        k2_0_good = pts0_good + torch.tensor([10.0, 0.0], device=device, dtype=dtype)
        # Tied-descriptor outliers sit within cluster 0's search radius with incoherent displacements.
        k2_0_tie_a = (
            pts0_tie
            + torch.tensor([40.0, -40.0], device=device, dtype=dtype)
            + (torch.rand(40, 2, generator=g) - 0.5).to(device=device, dtype=dtype) * 40.0
        )
        k2_0_tie_b = (
            pts0_tie
            + torch.tensor([-40.0, 40.0], device=device, dtype=dtype)
            + (torch.rand(40, 2, generator=g) - 0.5).to(device=device, dtype=dtype) * 40.0
        )
        rot_scale = torch.tensor([[0.8, -0.6], [0.6, 0.8]], device=device, dtype=dtype) * 1.2
        k2_1_exact = (pts1_exact - 500.0) @ rot_scale.T + torch.tensor([480.0, 530.0], device=device, dtype=dtype)
        k2_1_mid = (
            (pts1_mid - 500.0) @ rot_scale.T
            + torch.tensor([480.0, 530.0], device=device, dtype=dtype)
            + torch.randn(10, 2, generator=g).to(device=device, dtype=dtype) * 15.0
        )
        k2_all = torch.cat([k2_0_good, k2_0_tie_a, k2_0_tie_b, k2_1_exact, k2_1_mid, pt_iso_outlier_2], dim=0)

        dim = 32
        d1_0_good = torch.nn.functional.normalize(torch.randn(10, dim, generator=g), dim=-1).to(device, dtype)
        d1_0_tie = torch.nn.functional.normalize(torch.randn(40, dim, generator=g), dim=-1).to(device, dtype)
        d1_1_exact = torch.nn.functional.normalize(torch.randn(9, dim, generator=g), dim=-1).to(device, dtype)
        d1_1_mid = torch.nn.functional.normalize(torch.randn(10, dim, generator=g), dim=-1).to(device, dtype)
        d_iso_outlier = torch.nn.functional.normalize(torch.randn(1, dim, generator=g), dim=-1).to(device, dtype)
        d1_all = torch.cat([d1_0_good, d1_0_tie, d1_1_exact, d1_1_mid, d_iso_outlier], dim=0)

        noise_tie = torch.nn.functional.normalize(torch.randn(40, dim, generator=g), dim=-1).to(device, dtype)
        d2_0_tie_a = torch.nn.functional.normalize(d1_0_tie + 0.2 * noise_tie, dim=-1)
        d2_0_tie_b = d2_0_tie_a.clone()  # equidistant top-2 target descriptors -> ratio score == 1.0
        noise_mid = torch.nn.functional.normalize(torch.randn(10, dim, generator=g), dim=-1).to(device, dtype)
        d2_1_mid = torch.nn.functional.normalize(d1_1_mid + 0.6 * noise_mid, dim=-1)
        d2_all = torch.cat([d1_0_good, d2_0_tie_a, d2_0_tie_b, d1_1_exact, d2_1_mid, d_iso_outlier], dim=0)

        lafs1 = laf_from_center_scale_ori(
            k1_all[None], torch.full((1, len(k1_all), 1, 1), 10.0, device=device, dtype=dtype)
        )
        lafs2 = laf_from_center_scale_ori(
            k2_all[None], torch.full((1, len(k2_all), 1, 1), 10.0, device=device, dtype=dtype)
        )

        quality, matches = match_adalam(d1_all, d2_all, lafs1, lafs2, hw1=(600, 600), hw2=(600, 600))
        matched_pairs = {(int(i), int(j)) for i, j in matches.tolist()}
        matched_k1 = {i for i, _ in matched_pairs}
        # Cluster 0 inliers map i -> i; cluster 1 inliers map 50+i -> 90+i (after 40*2 tied targets).
        assert {(i, i) for i in range(10)}.issubset(matched_pairs)
        assert {(50 + i, 90 + i) for i in range(9)}.issubset(matched_pairs)
        assert matched_k1.isdisjoint(range(10, 50))
        assert 69 not in matched_k1  # isolated exact-descriptor outlier rejected by local RANSAC
        assert (quality <= 1.0 / 200).all()

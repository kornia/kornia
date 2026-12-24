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
import sys
import warnings

import pytest
import torch

import kornia
from kornia.core._compat import torch_version
from kornia.geometry import transform_points
from kornia.geometry.conversions import angle_to_rotation_matrix, denormalize_homography, normalize_homography
from kornia.geometry.transform import Homography, ImageRegistrator, Similarity, homography_warp

from testing.base import BaseTester, supports_bilinear_2d_grid_sample_backward, supports_reflect_padding
from testing.casts import dict_to


class TestSimilarity(BaseTester):
    def test_smoke(self, device, dtype):
        expected = torch.eye(3, device=device, dtype=dtype)[None]
        for r, sc, sh in zip([True, False], [True, False], [True, False]):
            sim = kornia.geometry.transform.Similarity(r, sc, sh).to(device, dtype)
            self.assert_close(sim(), expected, atol=1e-4, rtol=1e-4)

    def test_smoke_inverse(self, device, dtype):
        expected = torch.eye(3, device=device, dtype=dtype)[None]
        for r, sc, sh in zip([True, False], [True, False], [True, False]):
            s = kornia.geometry.transform.Similarity(r, sc, sh).to(device, dtype)
            self.assert_close(s.forward_inverse(), expected, atol=1e-4, rtol=1e-4)

    def test_scale(self, device, dtype):
        sc = 0.5
        sim = kornia.geometry.transform.Similarity(True, True, True).to(device, dtype)
        sim.scale.data *= sc
        expected = torch.tensor([[0.5, 0, 0.0], [0, 0.5, 0], [0, 0, 1]], device=device, dtype=dtype)[None]
        inv_expected = torch.tensor([[2.0, 0, 0.0], [0, 2.0, 0], [0, 0, 1]], device=device, dtype=dtype)[None]
        self.assert_close(sim.forward_inverse(), inv_expected, atol=1e-4, rtol=1e-4)
        self.assert_close(sim(), expected, atol=1e-4, rtol=1e-4)

    def test_repr(self, device, dtype):
        for r, sc, sh in zip([True, False], [True, False], [True, False]):
            s = kornia.geometry.transform.Similarity(r, sc, sh).to(device, dtype)
            assert s is not None
            text = repr(s)
            assert text.startswith("Similarity(angle = ")
            assert ",\n shift=" in text

    @pytest.mark.parametrize(
        "height, width, expected",
        [
            # diag(H / W, 1) @ R @ diag(W / H, 1) = [[c, s * H / W], [-s * W / H, c]], R = angle_to_rotation_matrix(6)
            (32, 48, [[0.9945219, 0.0696856, 0.0], [-0.1567927, 0.9945219, 0.0], [0.0, 0.0, 1.0]]),
            (48, 32, [[0.9945219, 0.1567927, 0.0], [-0.0696856, 0.9945219, 0.0], [0.0, 0.0, 1.0]]),
            (40, 40, [[0.9945219, 0.1045285, 0.0], [-0.1045285, 0.9945219, 0.0], [0.0, 0.0, 1.0]]),
            # without an image shape, R itself
            (None, None, [[0.9945219, 0.1045285, 0.0], [-0.1045285, 0.9945219, 0.0], [0.0, 0.0, 1.0]]),
        ],
    )
    def test_anisotropic_rotation(self, device, dtype, height, width, expected):
        sim = kornia.geometry.transform.Similarity(True, False, False).to(device, dtype)
        with torch.no_grad():
            sim.rot.fill_(6.0)
        if height is not None:
            sim.set_image_shape(height, width)
        expected = torch.tensor([expected], device=device, dtype=dtype)
        self.assert_close(sim(), expected)

    @pytest.mark.parametrize("height, width", [(32, 48), (48, 32), (33, 47), (40, 40)])
    def test_pixel_rotation_about_centre(self, device, dtype, height, width):
        # With the image shape set, the model is scale * angle_to_rotation_matrix(rot) about the image centre in
        # pixels, normalized like ImageRegistrator's warper (align_corners=False), for any aspect ratio (#5063).
        sim = kornia.geometry.transform.Similarity(True, True, False).to(device, dtype)
        with torch.no_grad():
            sim.rot.fill_(30.0)
            sim.scale.fill_(1.3)
        sim.set_image_shape(height, width)
        linear = 1.3 * angle_to_rotation_matrix(torch.tensor([30.0], dtype=torch.float64))[0]
        centre = torch.tensor([(width - 1) / 2, (height - 1) / 2], dtype=torch.float64)
        pixel = torch.eye(3, dtype=torch.float64)
        pixel[:2, :2] = linear
        pixel[:2, 2] = centre - linear @ centre
        expected = normalize_homography(pixel[None], (height, width), (height, width), align_corners=False)
        self.assert_close(sim(), expected.to(dtype).to(device))


class TestHomography(BaseTester):
    def test_smoke(self, device, dtype):
        expected = torch.eye(3, device=device, dtype=dtype)[None]
        h = kornia.geometry.transform.Homography().to(device, dtype)
        self.assert_close(h(), expected, atol=1e-4, rtol=1e-4)

    def test_smoke_inverse(self, device, dtype):
        expected = torch.eye(3, device=device, dtype=dtype)[None]
        h = kornia.geometry.transform.Homography().to(device, dtype)
        self.assert_close(h.forward_inverse(), expected, atol=1e-4, rtol=1e-4)

    def test_repr(self, device, dtype):
        h = kornia.geometry.transform.Homography().to(device, dtype)
        assert h is not None


class TestBaseModel(BaseTester):
    def test_base_cannot_be_instantiated(self):
        with pytest.raises(TypeError, match="abstract"):
            kornia.geometry.transform.BaseModel()

    def test_abstract_contract(self):
        assert kornia.geometry.transform.BaseModel.__abstractmethods__ == {"reset_model", "forward", "forward_inverse"}

    @pytest.mark.parametrize("missing", ["reset_model", "forward", "forward_inverse"])
    def test_subclass_missing_a_method_is_rejected(self, missing):
        methods = {
            "reset_model": lambda self: None,
            "forward": lambda self: torch.eye(3)[None],
            "forward_inverse": lambda self: torch.eye(3)[None],
        }
        del methods[missing]
        incomplete = type("Incomplete", (kornia.geometry.transform.BaseModel,), methods)

        with pytest.raises(TypeError, match=missing):
            incomplete()

    @pytest.mark.parametrize("model_cls", [Homography, Similarity])
    def test_builtin_models_stay_concrete(self, model_cls):
        model = model_cls()
        assert isinstance(model, kornia.geometry.transform.BaseModel)
        assert not getattr(model_cls, "__abstractmethods__", None)

    def test_custom_model_with_registrator(self, device, dtype):
        """Verify registration resets and invokes a custom model in both warp directions."""
        # A complete BaseModel subclass is still an ordinary nn.Module: ImageRegistrator resets it, calls both of its
        # transforms, optimizes its parameters and returns what it produces.
        if not supports_bilinear_2d_grid_sample_backward(device, dtype):
            pytest.skip(f"torch has no {dtype} bilinear grid_sample kernel with backward on {device.type}")
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"torch has no {dtype} reflection padding kernel on {device.type}")

        calls = {"reset_model": 0, "forward": 0, "forward_inverse": 0}
        shift_after_reset = 0.25

        class Translation(kornia.geometry.transform.BaseModel):
            def __init__(self) -> None:
                super().__init__()
                self.shift = torch.nn.Parameter(torch.zeros(2))

            def _homography(self, sign: float) -> torch.Tensor:
                homography = torch.eye(3, dtype=self.shift.dtype, device=self.shift.device)
                homography[:2, 2] = sign * self.shift
                return homography[None]

            def reset_model(self) -> None:
                calls["reset_model"] += 1
                torch.nn.init.constant_(self.shift, shift_after_reset)

            def forward(self) -> torch.Tensor:
                calls["forward"] += 1
                return self._homography(1.0)

            def forward_inverse(self) -> torch.Tensor:
                calls["forward_inverse"] += 1
                return self._homography(-1.0)

        model = Translation()
        assert [name for name, _ in model.named_parameters()] == ["shift"]

        ir = ImageRegistrator(
            model, warper=kornia.geometry.transform.HomographyWarper, num_iterations=1, pyramid_levels=1
        ).to(device, dtype)
        torch.manual_seed(0)
        image = torch.rand(1, 1, 16, 16).to(device, dtype)
        result = ir.register(image, image)

        assert result.shape == (1, 3, 3)
        # register() resets the model once and fits it through both warp directions
        assert calls["reset_model"] == 1
        assert calls["forward"] >= 1
        assert calls["forward_inverse"] >= 1
        # the result is the custom model's own transform: reset to the sentinel shift, then moved by one optimizer step
        # of learning rate 1e-3 at most
        expected_shift = torch.full((2,), shift_after_reset, device=device, dtype=dtype)
        self.assert_close(result.detach()[0, :2, 2], expected_shift, atol=0.05, rtol=0.0)


class TestImageRegistrator(BaseTester):
    @pytest.mark.parametrize("model_type", ["homography", "similarity", "translation", "scale", "rotation"])
    def test_smoke(self, device, dtype, model_type):
        ir = kornia.geometry.transform.ImageRegistrator(model_type).to(device, dtype)
        assert ir is not None

    @pytest.mark.slow
    def test_registration_toy(self, device, dtype):
        ch, height, width = 3, 16, 18
        homography = torch.eye(3, device=device, dtype=dtype)[None]
        homography[..., 0, 0] = 1.05
        homography[..., 1, 1] = 1.05
        homography[..., 0, 2] = 0.01
        img_src = torch.rand(1, ch, height, width, device=device, dtype=dtype)
        img_dst = kornia.geometry.homography_warp(img_src, homography, (height, width), align_corners=False)
        IR = ImageRegistrator("Similarity", num_iterations=500, lr=3e-4, pyramid_levels=2).to(device, dtype)
        model = IR.register(img_src, img_dst)
        self.assert_close(model, homography, atol=1e-3, rtol=1e-3)
        model, intermediate = IR.register(img_src, img_dst, output_intermediate_models=True)
        assert len(intermediate) == 2

    @pytest.mark.slow
    @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    @pytest.mark.skipif(
        torch_version() == "2.0.0" and "win" in sys.platform, reason="Tensor not matching on win with torch 2.0"
    )
    def test_registration_real(self, device, dtype, data):
        data_dev = dict_to(data, device, dtype)
        IR = ImageRegistrator("homography", num_iterations=1200, lr=2e-2, pyramid_levels=5).to(device, dtype)
        model = IR.register(data_dev["image0"], data_dev["image1"])
        homography_gt = torch.inverse(data_dev["H_gt"])
        homography_gt = homography_gt / homography_gt[2, 2]
        h0, w0 = data["image0"].shape[2], data["image0"].shape[3]
        h1, w1 = data["image1"].shape[2], data["image1"].shape[3]

        model_denormalized = denormalize_homography(model, (h0, w0), (h1, w1))
        model_denormalized = model_denormalized / model_denormalized[0, 2, 2]

        bbox = torch.tensor([[[0, 0], [w0, 0], [w0, h0], [0, h0]]], device=device, dtype=dtype)
        bbox_in_2_gt = transform_points(homography_gt[None], bbox)
        bbox_in_2_gt_est = transform_points(model_denormalized, bbox)
        # The tolerance is huge, because the error is in pixels
        # and transformation is quite significant, so
        # 15 px  reprojection error is not super huge
        self.assert_close(bbox_in_2_gt, bbox_in_2_gt_est, atol=15, rtol=0.1)

    def test_register_with_shape_mismatch(self, device):
        img1 = torch.rand(1, 1, 64, 64, device=device)
        img2 = torch.rand(1, 1, 32, 32, device=device)

        registrator = ImageRegistrator("similarity", allow_shape_mismatch=True, pyramid_levels=1, num_iterations=1).to(
            device
        )

        out = registrator.register(img1, img2)

        assert out is not None

    def test_register_shape_mismatch_raises(self, device):
        img1 = torch.rand(1, 1, 64, 64, device=device)
        img2 = torch.rand(1, 1, 32, 32, device=device)

        registrator = ImageRegistrator("similarity", allow_shape_mismatch=False)

        with pytest.raises(ValueError):
            registrator.register(img1, img2)

    def test_warp_dst_into_src_and_deprecated_alias(self, device, dtype):
        ch, height, width = 1, 8, 10
        ir = ImageRegistrator("Similarity").to(device, dtype)
        # A pure shift, so that the inverse warp differs from the forward one and equals the forward warp of the
        # opposite shift. An identity model cannot tell the two directions apart.
        with torch.no_grad():
            ir.model.shift.copy_(torch.tensor([[[0.5], [-0.25]]], device=device, dtype=dtype))
        opposite = ImageRegistrator("Similarity").to(device, dtype)
        with torch.no_grad():
            opposite.model.shift.copy_(-ir.model.shift)
        dst = torch.rand(1, ch, height, width, device=device, dtype=dtype)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            into_src = ir.warp_dst_into_src(dst)
        self.assert_close(into_src, opposite.warp_src_into_dst(dst))
        assert not torch.allclose(into_src, ir.warp_src_into_dst(dst))

        with pytest.warns(DeprecationWarning, match="`warp_dst_inro_src` is deprecated in favor of"):
            via_alias = ir.warp_dst_inro_src(dst)
        self.assert_close(via_alias, into_src)

    def test_tolerance_is_per_level_5073(self, device, dtype):
        # #5073: tolerance compares successive losses within one pyramid level, so every level takes its first
        # optimizer step even when its first loss equals the coarser level's final loss (identical images make every
        # loss equal). Comparing across levels stopped every finer level before its first update.
        if not supports_bilinear_2d_grid_sample_backward(device, dtype):
            pytest.skip(f"torch has no {dtype} bilinear grid_sample kernel with backward on {device.type}")
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"torch has no {dtype} reflection padding kernel on {device.type}")
        steps = []

        class CountingAdam(torch.optim.Adam):
            def step(self, *args, **kwargs):
                steps.append(1)
                return super().step(*args, **kwargs)

        image = torch.zeros(1, 1, 32, 48, device=device, dtype=dtype)
        for levels in (1, 2, 3):
            steps.clear()
            ir = ImageRegistrator(
                "translation", optimizer=CountingAdam, num_iterations=1, pyramid_levels=levels, tolerance=1e-4
            ).to(device, dtype)
            ir.register(image, image)
            assert len(steps) == levels

    def test_register_sets_full_resolution_shape_5063(self, device, dtype):
        # register() gives a Similarity the shape of dst_img before the first level. Every pyramid level spans the whole
        # image, so that is the pixel aspect ratio of each level, which a level's own rounded shape is not
        # (33 x 47 -> 16 x 23 -> 8 x 11). A second register() on another size replaces it.
        if not supports_bilinear_2d_grid_sample_backward(device, dtype):
            pytest.skip(f"torch has no {dtype} bilinear grid_sample kernel with backward on {device.type}")
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"torch has no {dtype} reflection padding kernel on {device.type}")
        seen = []

        def l1(a: torch.Tensor, b: torch.Tensor, reduction: str = "none") -> torch.Tensor:
            seen.append((ir.model.height, ir.model.width))
            return torch.nn.functional.l1_loss(a, b, reduction=reduction)

        ir = ImageRegistrator("similarity", loss_fn=l1, num_iterations=1, pyramid_levels=3).to(device, dtype)
        for height, width in ((33, 47), (47, 33)):
            seen.clear()
            image = torch.zeros(1, 1, height, width, device=device, dtype=dtype)
            ir.register(image, image)
            assert len(seen) == 6  # two losses per level
            assert set(seen) == {(height, width)}

    def test_register_homography_has_no_image_shape(self, device, dtype):
        # register() gives only a Similarity the image shape; a Homography has no set_image_shape.
        image = torch.zeros(1, 1, 8, 12, device=device, dtype=dtype)
        ir = ImageRegistrator("homography", num_iterations=0, pyramid_levels=1).to(device, dtype)
        self.assert_close(ir.register(image, image).detach(), torch.eye(3, device=device, dtype=dtype)[None])

    @pytest.mark.parametrize("height, width", [(32, 48), (48, 32)])
    def test_register_rotation_non_square_5063(self, device, dtype, height, width):
        # dst is src rotated by angle_to_rotation_matrix(6 deg) about the image centre, in pixels. The model maps dst to
        # src, so rot converges to -6 on a non-square image as on a square one: measured -6.00 to -6.01 in every dtype,
        # since half precision is optimized in float32 (bfloat16 then rounds the angle to -6.0). Optimizing in the half
        # dtype stopped at -5.78 to -5.85, and rotating in the anisotropic normalized frame converged to -5.27 and
        # -5.42 in float32.
        sampled = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype  # the dtype register() samples
        if not supports_bilinear_2d_grid_sample_backward(device, sampled):
            pytest.skip(f"torch has no {sampled} bilinear grid_sample kernel with backward on {device.type}")

        def scene(degrees: float) -> torch.Tensor:
            # smooth analytic blobs, so the fixture needs no seed; sampled at R^-1 (x - c) + c
            ys, xs = torch.meshgrid(
                torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij"
            )
            cx, cy, a = (width - 1) / 2, (height - 1) / 2, math.radians(degrees)
            xr = math.cos(a) * (xs - cx) - math.sin(a) * (ys - cy) + cx
            yr = math.sin(a) * (xs - cx) + math.cos(a) * (ys - cy) + cy
            img = torch.zeros(height, width, dtype=torch.float64)
            for bx, by, s, amp in [(0.3, 0.3, 0.12, 1.0), (0.7, 0.35, 0.1, 0.8), (0.45, 0.72, 0.09, 0.9)]:
                img = img + amp * torch.exp(
                    -(((xr - bx * width) / (s * width)) ** 2 + ((yr - by * height) / (s * height)) ** 2) / 2
                )
            return img[None, None].to(dtype).to(device)

        ir = ImageRegistrator("rotation", lr=0.02, num_iterations=60, pyramid_levels=1, tolerance=0.0).to(device, dtype)
        ir.register(scene(0.0), scene(6.0))
        assert abs(ir.model.rot.item() + 6.0) < 0.05

    @pytest.mark.parametrize("model_type", ["rotation", "similarity"])
    def test_default_settings_register_rotation_7130(self, device, dtype, model_type):
        # #7130: rot is an angle in degrees while scale and shift are of order 1. With one shared lr, Adam moved the
        # angle by about 0.001 degrees per step and the default tolerance stopped the level after one step: a 6 degree
        # rotation registered to ~0.005 degrees ("rotation") and ~0.04 degrees ("similarity"). rot now has its own
        # parameter group with the lr scaled by 180 / pi, so the default settings register the angle.
        height, width = 32, 48
        sampled = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype  # the dtype register() samples
        if not supports_bilinear_2d_grid_sample_backward(device, sampled):
            pytest.skip(f"torch has no {sampled} bilinear grid_sample kernel with backward on {device.type}")

        def scene(degrees: float) -> torch.Tensor:
            ys, xs = torch.meshgrid(
                torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij"
            )
            cx, cy, a = (width - 1) / 2, (height - 1) / 2, math.radians(degrees)
            xr = math.cos(a) * (xs - cx) - math.sin(a) * (ys - cy) + cx
            yr = math.sin(a) * (xs - cx) + math.cos(a) * (ys - cy) + cy
            img = torch.zeros(height, width, dtype=torch.float64)
            for bx, by, s, amp in [(0.3, 0.3, 0.12, 1.0), (0.7, 0.35, 0.1, 0.8), (0.45, 0.72, 0.09, 0.9)]:
                img = img + amp * torch.exp(
                    -(((xr - bx * width) / (s * width)) ** 2 + ((yr - by * height) / (s * height)) ** 2) / 2
                )
            return img[None, None].to(dtype).to(device)

        ir = ImageRegistrator(model_type).to(device, dtype)
        ir.register(scene(0.0), scene(6.0))
        assert abs(ir.model.rot.item() + 6.0) < 0.1

    def test_different_shapes_message_6454(self, device, dtype):
        # The message carried a run of spaces from its string literal.
        ir = ImageRegistrator("similarity").to(device, dtype)
        src = torch.rand(1, 1, 8, 8, device=device, dtype=dtype)
        dst = torch.rand(1, 1, 6, 6, device=device, dtype=dtype)
        with pytest.raises(ValueError) as excinfo:
            ir.get_single_level_loss(src, dst, ir.model())
        assert str(excinfo.value) == (
            "Cannot register images of different shapes torch.Size([1, 1, 8, 8]) torch.Size([1, 1, 6, 6])"
        )


class TestConventionsImageRegistrator(BaseTester):
    height, width = 32, 48

    def _scene(self, dx: float, dy: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Four Gaussian blobs, moved by (dx, dy) pixels. Analytic, so the fixture needs no seed; register() draws no
        # random numbers either, so every run is deterministic. Built in float64 on the CPU and then cast, so no
        # device needs a half arange kernel (torch 2.5.1 has no bfloat16 arange on MPS).
        ys, xs = torch.meshgrid(
            torch.arange(self.height, dtype=torch.float64), torch.arange(self.width, dtype=torch.float64), indexing="ij"
        )
        blobs = [(12.0, 9.0, 4.0, 1.0), (30.0, 20.0, 6.0, 0.8), (38.0, 7.0, 3.0, 0.6), (20.0, 24.0, 3.5, 0.9)]
        img = torch.zeros(self.height, self.width, dtype=torch.float64)
        for cx, cy, sigma, amplitude in blobs:
            img = img + amplitude * torch.exp(-((xs - dx - cx) ** 2 + (ys - dy - cy) ** 2) / (2 * sigma**2))
        return img[None, None].to(dtype).to(device)

    @staticmethod
    def _skip_without_kernels(device: torch.device, dtype: torch.dtype) -> None:
        # Registration differentiates through a bilinear grid_sample and builds its pyramid with reflection padding.
        # torch 2.5.1 has neither kernel for float16 on CPU, nor the grid_sample one for bfloat16.
        if not supports_bilinear_2d_grid_sample_backward(device, dtype):
            pytest.skip(f"torch has no {dtype} bilinear grid_sample kernel with backward on {device.type}")
        if not supports_reflect_padding(device, dtype):
            pytest.skip(f"torch has no {dtype} reflection padding kernel on {device.type}")

    def _register(
        self, device: torch.device, dtype: torch.dtype, num_iterations: int, pyramid_levels: int
    ) -> tuple[ImageRegistrator, torch.Tensor, torch.Tensor, torch.Tensor]:
        src = self._scene(0.0, 0.0, device, dtype)
        dst = self._scene(3.0, -1.5, device, dtype)  # the content moves by (+3, -1.5) px from src to dst
        ir = ImageRegistrator(
            "translation", lr=1e-2, num_iterations=num_iterations, pyramid_levels=pyramid_levels, tolerance=1e-9
        ).to(device, dtype)
        model = ir.register(src, dst).detach()
        return ir, model, src, dst

    @pytest.mark.parametrize("model_type", ["translation", "homography"])
    @pytest.mark.parametrize("pyramid_levels", [1, 2])
    @pytest.mark.parametrize("network_output", [False, True])
    def test_register_preserves_input_graphs(self, device, dtype, model_type, pyramid_levels, network_output):
        sampled = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self._skip_without_kernels(device, sampled)
        src_leaf = self._scene(0.0, 0.0, device, dtype).clamp(0, 1).requires_grad_()
        dst_leaf = self._scene(3.0, -1.5, device, dtype).clamp(0, 1).requires_grad_()
        src = src_leaf.sigmoid() if network_output else src_leaf
        dst = dst_leaf.sigmoid() if network_output else dst_leaf
        src_leaf.grad = torch.full_like(src_leaf, 0.25)
        dst_leaf.grad = torch.full_like(dst_leaf, -0.5)

        kwargs = {"num_iterations": 3, "pyramid_levels": pyramid_levels, "tolerance": 0.0}
        reference = ImageRegistrator(model_type, **kwargs).to(device, dtype)
        expected = reference.register(src.detach(), dst.detach())
        registrator = ImageRegistrator(model_type, **kwargs).to(device, dtype)
        # The second backward used to revisit the freed sigmoid or pyramid graph. A single-level leaf call ran,
        # but accumulated registration gradients in the images even though only transform parameters are optimized.
        actual = registrator.register(src, dst)
        exact = {"rtol": 0.0, "atol": 0.0} if device.type == "cpu" else {}
        self.assert_close(actual, expected, **exact)
        assert actual.isfinite().all()
        assert actual[0, :2, 2].count_nonzero() > 0
        self.assert_close(src_leaf.grad, torch.full_like(src_leaf, 0.25), rtol=0, atol=0)
        self.assert_close(dst_leaf.grad, torch.full_like(dst_leaf, -0.5), rtol=0, atol=0)

        # Registration must leave both producer graphs usable by the caller's own subsequent loss. The reference
        # is an independent PyTorch graph, including its native half-precision sigmoid backward rounding.
        src_reference = src_leaf.detach().clone().requires_grad_()
        dst_reference = dst_leaf.detach().clone().requires_grad_()
        ref_src = src_reference.sigmoid() if network_output else src_reference
        ref_dst = dst_reference.sigmoid() if network_output else dst_reference
        expected_src_grad, expected_dst_grad = torch.autograd.grad(
            ref_src.sum() + ref_dst.sum(), (src_reference, dst_reference)
        )
        (src.sum() + dst.sum()).backward()
        self.assert_close(src_leaf.grad, expected_src_grad + 0.25)
        self.assert_close(dst_leaf.grad, expected_dst_grad - 0.5)

    @pytest.mark.parametrize("model_type", ["translation", "homography"])
    def test_register_with_frozen_model_preserves_input_graphs(self, device, dtype, model_type):
        sampled = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self._skip_without_kernels(device, sampled)
        src = self._scene(0.0, 0.0, device, dtype).clamp(0, 1).requires_grad_()
        dst = self._scene(3.0, -1.5, device, dtype).clamp(0, 1).requires_grad_()
        src.grad = torch.full_like(src, 0.25)
        dst.grad = torch.full_like(dst, -0.5)
        registrator = ImageRegistrator(model_type, num_iterations=3, pyramid_levels=2, tolerance=0.0).to(device, dtype)
        registrator.model.requires_grad_(False)

        actual, intermediate = registrator.register(src, dst, output_intermediate_models=True)

        expected = torch.eye(3, device=device, dtype=dtype)[None]
        self.assert_close(actual, expected, rtol=0, atol=0)
        assert len(intermediate) == 2
        for model in intermediate:
            self.assert_close(model, expected, rtol=0, atol=0)
        self.assert_close(src.grad, torch.full_like(src, 0.25), rtol=0, atol=0)
        self.assert_close(dst.grad, torch.full_like(dst, -0.5), rtol=0, atol=0)
        (src.sum() + dst.sum()).backward()
        self.assert_close(src.grad, torch.full_like(src, 1.25), rtol=0, atol=0)
        self.assert_close(dst.grad, torch.full_like(dst, 0.5), rtol=0, atol=0)

    def test_convention_image_registrator_model_maps_dst_to_src(self, device, dtype):
        # register(src, dst) returns the (1, 3, 3) model that maps destination coordinates to source coordinates
        # (homography_warp's src_homo_dst: a pull warp), in normalised [-1, 1] coordinates with align_corners=False.
        # Content moved by (+3, -1.5) px from src to dst gives a model shift of (-3, +1.5) px; the inverse model would
        # give (+3, -1.5).
        self._skip_without_kernels(device, dtype)
        _, model, _, _ = self._register(device, dtype, num_iterations=60, pyramid_levels=2)
        size = (self.height, self.width)
        shift = denormalize_homography(model.float(), size, size, align_corners=False)[0, :2, 2]
        # Measured about (-3.0, 1.5); the 0.5 px margins absorb the half-precision error.
        assert -3.5 < shift[0].item() < -2.5
        assert 1.0 < shift[1].item() < 2.0

    def test_convention_image_registrator_warp_matches_homography_warp(self, device, dtype):
        # warp_src_into_dst(src) is homography_warp(src, model, (H, W), align_corners=False): the default
        # HomographyWarper reads the model in normalised coordinates with align_corners=False.
        self._skip_without_kernels(device, dtype)
        ir, model, src, _ = self._register(device, dtype, num_iterations=20, pyramid_levels=1)
        assert (model[0, :2, 2].abs() > 0.05).all()  # a model far from the identity
        size = (self.height, self.width)
        warped = ir.warp_src_into_dst(src).detach()
        self.assert_close(warped, homography_warp(src, model, size, align_corners=False))
        # The other align_corners convention samples elsewhere under this model (0.015 in float32).
        assert (warped - homography_warp(src, model, size, align_corners=True)).abs().max().item() > 5e-3

    def test_convention_image_registrator_register_resets_model(self, device, dtype):
        # A loaded state_dict drives the warps, but register() always starts again from the identity: the loaded
        # state is not a warm start, so a register() without iterations returns the identity.
        self._skip_without_kernels(device, dtype)
        ir, model, src, dst = self._register(device, dtype, num_iterations=20, pyramid_levels=1)
        assert (model[0, :2, 2].abs() > 0.05).all()  # a model far from the identity
        loaded = ImageRegistrator("translation", num_iterations=0).to(device, dtype)
        loaded.load_state_dict(ir.state_dict())
        self.assert_close(loaded.model().detach(), model)
        self.assert_close(loaded.warp_src_into_dst(src).detach(), ir.warp_src_into_dst(src).detach())
        identity = torch.eye(3, device=device, dtype=dtype)[None]
        self.assert_close(loaded.register(src, dst).detach(), identity)

    def test_convention_similarity_rotation_in_degrees(self, device, dtype):
        # Without an image shape, Similarity.forward() is [[scale * R(rot), shift], [0, 0, 1]], with
        # R = [[cos, sin], [-sin, cos]] from angle_to_rotation_matrix: rot is in degrees.
        sim = Similarity().to(device, dtype)
        with torch.no_grad():
            sim.rot.fill_(30.0)
            sim.scale.fill_(1.5)
            sim.shift.copy_(torch.tensor([[[0.2], [-0.1]]], device=device, dtype=dtype))
        c, s = 1.5 * math.cos(math.radians(30.0)), 1.5 * math.sin(math.radians(30.0))  # 1.299, 0.75
        expected = torch.tensor([[[c, s, 0.2], [-s, c, -0.1], [0.0, 0.0, 1.0]]], device=device, dtype=dtype)
        self.assert_close(sim().detach(), expected)

    @pytest.mark.parametrize(
        ("model_type", "optimized"),
        [
            ("homography", ["model"]),
            ("similarity", ["rot", "scale", "shift"]),
            ("translation", ["shift"]),
            ("rotation", ["rot"]),
            ("scale", ["scale"]),
        ],
    )
    def test_convention_image_registrator_model_type_parameters(self, model_type, optimized):
        # 'homography' optimizes a Homography; the other strings a Similarity that optimizes only the named parameters.
        ir = ImageRegistrator(model_type)
        assert isinstance(ir.model, Homography if model_type == "homography" else Similarity)
        assert sorted(name for name, _ in ir.model.named_parameters()) == optimized

    def test_convention_image_registrator_shape_mismatch_resizes_src(self, device, dtype):
        # allow_shape_mismatch=True resizes src_img to the height and width of dst_img before the loss, and a
        # different channel count still raises.
        self._skip_without_kernels(device, dtype)
        seen = []

        def l1(a: torch.Tensor, b: torch.Tensor, reduction: str = "none") -> torch.Tensor:
            seen.append((tuple(a.shape), tuple(b.shape)))
            return torch.nn.functional.l1_loss(a, b, reduction=reduction)

        ir = ImageRegistrator(
            "translation", num_iterations=1, pyramid_levels=1, loss_fn=l1, allow_shape_mismatch=True
        ).to(device, dtype)
        dst = self._scene(0.0, 0.0, device, dtype)
        ir.register(dst[..., ::2, ::2], dst)
        assert set(seen) == {((1, 1, self.height, self.width), (1, 1, self.height, self.width))}
        with pytest.raises(ValueError):
            ir.register(dst.expand(1, 3, -1, -1), dst)

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="float16/bfloat16 registration")
    @pytest.mark.parametrize("resize", [False, True])
    @pytest.mark.parametrize("model_type", ["similarity", "homography"])
    def test_convention_image_registrator_optimizes_half_in_float32(self, device, dtype, model_type, resize):
        # Adam's second-moment estimate 0.001 * g**2 and its eps of 1e-8 are both 0 in float16 once |g| < 0.0055, so
        # a float16 optimization divided by zero: a float16 similarity registration of this scene ended in NaN on CPU
        # and raised in linalg.inv on CUDA. A half model is optimized in float32 and handed back in its own dtype, so
        # it ends where a float32 registration of the same half images does. With allow_shape_mismatch=True that
        # includes the resize of src_img, which runs in float32 as well.
        self._skip_without_kernels(device, torch.float32)  # register() samples half images in float32
        src = self._scene(0.0, 0.0, device, dtype)
        dst = self._scene(3.0, -1.5, device, dtype)
        if resize:
            src = src[..., ::2, ::2]
        kwargs = {"lr": 3e-3, "num_iterations": 40, "pyramid_levels": 2, "allow_shape_mismatch": resize}
        ir = ImageRegistrator(model_type, **kwargs).to(device, dtype)
        reference = ImageRegistrator(model_type, **kwargs).to(device)
        actual = ir.register(src, dst)
        expected = reference.register(src.float(), dst.float())
        assert actual.dtype == dtype
        assert torch.isfinite(actual).all()
        for tensor in [*ir.model.parameters(), *ir.model.buffers()]:
            assert tensor.dtype == dtype
        expected_parameters = dict(reference.model.named_parameters())
        # The same float32 optimization: bit for bit on CPU, up to CUDA's atomic grid_sample backward elsewhere.
        exact = {"rtol": 0.0, "atol": 0.0} if device.type == "cpu" else {}
        for name, parameter in ir.model.named_parameters():
            assert parameter.grad is None or parameter.grad.dtype == dtype
            self.assert_close(parameter, expected_parameters[name].to(dtype), **exact)
        self.assert_close(actual, expected.to(dtype))

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="float16/bfloat16 registration")
    @pytest.mark.parametrize("model_is_half", [True, False])
    @pytest.mark.parametrize("other", ["float32", "other half"])
    def test_convention_image_registrator_warps_mixed_dtypes(self, device, dtype, model_is_half, other):
        # register() optimizes a half model or image in float32, so a model and images of different dtypes, one of
        # them half, register; the warps then sample such a pair in float32 as well and return the image's dtype.
        self._skip_without_kernels(device, torch.float32)  # register() and these warps sample in float32
        other_half = torch.bfloat16 if dtype == torch.float16 else torch.float16
        other_dtype = torch.float32 if other == "float32" else other_half
        model_dtype, image_dtype = (dtype, other_dtype) if model_is_half else (other_dtype, dtype)
        src = self._scene(0.0, 0.0, device, image_dtype)
        dst = self._scene(3.0, -1.5, device, image_dtype)
        ir = ImageRegistrator("similarity", lr=1e-2, num_iterations=10, pyramid_levels=1).to(device, model_dtype)
        model = ir.register(src, dst).detach()
        assert model.dtype == model_dtype
        assert (model[0, :2, 2].abs() > 0.01).all()  # a model away from the identity
        size = (self.height, self.width)
        expected_src_to_dst = homography_warp(src.float(), model.float(), size, align_corners=False).to(image_dtype)
        inverse = ir.model.forward_inverse().detach().float()
        expected_dst_to_src = homography_warp(dst.float(), inverse, size, align_corners=False).to(image_dtype)
        exact = {"rtol": 0.0, "atol": 0.0}
        self.assert_close(ir.warp_src_into_dst(src).detach(), expected_src_to_dst, **exact)
        self.assert_close(ir.warp_dst_into_src(dst).detach(), expected_dst_to_src, **exact)

    @pytest.mark.applies_to(dtypes=("float16", "bfloat16"), reason="float16/bfloat16 registration")
    def test_convention_image_registrator_failed_setup_keeps_model_dtype(self, device, dtype, monkeypatch):
        # register() promotes a half model and images to float32 only inside the region that gives the model's tensors
        # their dtype back, so an error while it prepares the images, such as running out of memory in the float32
        # copy of src_img, leaves the model in its own dtype.
        src = self._scene(0.0, 0.0, device, dtype)
        ir = ImageRegistrator("similarity", num_iterations=1, pyramid_levels=1).to(device, dtype)
        to_float = torch.Tensor.float

        def out_of_memory(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            if tensor.dim() == 4:  # an image, not one of the model's tensors
                raise torch.OutOfMemoryError("fake out of memory")
            return to_float(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "float", out_of_memory)
        with pytest.raises(torch.OutOfMemoryError):
            ir.register(src, src)
        monkeypatch.undo()
        for tensor in [*ir.model.parameters(), *ir.model.buffers()]:
            assert tensor.dtype == dtype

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

import io
import warnings

import pytest
import torch

import kornia
from kornia.contrib.face_detection import FaceKeypoint
from kornia.models.yunet import YuNet

from testing.base import BaseTester


class TestFaceDetection(BaseTester):
    @pytest.fixture
    def face_detector(self, device, dtype):
        return kornia.contrib.FaceDetector().to(device, dtype)

    @pytest.mark.slow
    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_valid(self, batch_size, device, dtype):
        torch.manual_seed(44)
        img = torch.rand(batch_size, 3, 320, 320, device=device, dtype=dtype)
        face_detection = kornia.contrib.FaceDetector().to(device, dtype)
        dets = face_detection(img)
        assert isinstance(dets, list)
        assert len(dets) == batch_size  # same as the number of images
        assert isinstance(dets[0], torch.Tensor)
        assert dets[0].shape[1] == 15  # dims of each detection

    @pytest.mark.slow
    def test_jit(self, device, dtype):
        op = kornia.contrib.FaceDetector().to(device, dtype)
        op_jit = torch.jit.script(op)
        assert op_jit is not None

    @pytest.mark.slow
    def test_results(self, device, dtype):
        data = torch.tensor(
            [0.0, 0.0, 100.0, 200.0, 10.0, 10.0, 20.0, 10.0, 10.0, 50.0, 100.0, 50.0, 150.0, 10.0, 0.99],
            device=device,
            dtype=dtype,
        )
        res = kornia.contrib.FaceDetectorResult(data)
        assert res.xmin == 0.0
        assert res.ymin == 0.0
        assert res.xmax == 100.0
        assert res.ymax == 200.0
        assert res.score == 0.99
        assert res.width == 100.0
        assert res.height == 200.0
        assert res.top_left.tolist() == [0.0, 0.0]
        assert res.top_right.tolist() == [100.0, 0.0]
        assert res.bottom_right.tolist() == [100.0, 200.0]
        assert res.bottom_left.tolist() == [0.0, 200.0]
        assert res.get_keypoint(FaceKeypoint.EYE_LEFT).tolist() == [10.0, 10.0]
        assert res.get_keypoint(FaceKeypoint.EYE_RIGHT).tolist() == [20.0, 10.0]
        assert res.get_keypoint(FaceKeypoint.NOSE).tolist() == [10.0, 50.0]
        assert res.get_keypoint(FaceKeypoint.MOUTH_LEFT).tolist() == [100.0, 50.0]
        assert res.get_keypoint(FaceKeypoint.MOUTH_RIGHT).tolist() == [150.0, 10.0]

    @pytest.mark.slow
    def test_results_raise(self, device, dtype):
        data = torch.zeros(14, device=device, dtype=dtype)
        with pytest.raises(ValueError):
            _ = kornia.contrib.FaceDetectorResult(data)

    @pytest.mark.slow
    def test_model_onnx(self, device, dtype, tmp_path):
        torch.manual_seed(44)
        img = torch.rand(1, 3, 320, 320, device=device, dtype=dtype)
        face_detection = kornia.contrib.FaceDetector().to(device, dtype)
        model = face_detection.model

        model_path = tmp_path / "facedetector_model.onnx"

        dynamic_axes = {"images": {0: "B"}}
        # Suppress onnxscript deprecation warnings (Python 3.15 compatibility)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, module="onnxscript.converter")
            torch.onnx.export(
                model,
                img,
                model_path,
                input_names=["images"],
                output_names=["loc", "conf", "iou"],
                dynamic_axes=dynamic_axes,
            )
        assert model_path.is_file()

    @pytest.mark.device_agnostic
    def test_yunet_legacy_onnx_declares_dynamic_output_sizes(self):
        """The TorchScript exporter declares each output's batch and anchor count dynamic, as the input sizes are."""
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        model = YuNet("test", pretrained=False).eval()
        buffer = io.BytesIO()
        torch.onnx.export(
            model,
            torch.rand(2, 3, 64, 64),
            buffer,
            input_names=["images"],
            output_names=["loc", "conf", "iou"],
            dynamic_axes={"images": {0: "B", 2: "H", 3: "W"}},
            dynamo=False,
        )
        for output in onnx.load_from_string(buffer.getvalue()).graph.output:
            batch, anchors, _ = output.type.tensor_type.shape.dim
            assert batch.dim_param, output
            assert anchors.dim_param, output
        # The graph also runs at another batch and a non-square size, and matches eager there.
        session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
        images = torch.rand(1, 3, 96, 80)
        with torch.no_grad():
            expected = model(images)
        for name, actual in zip(["loc", "conf", "iou"], session.run(None, {"images": images.numpy()})):
            torch.testing.assert_close(torch.from_numpy(actual), expected[name], rtol=1e-4, atol=1e-5)

    @pytest.mark.device_agnostic
    def test_yunet_mode(self, monkeypatch):
        # ``training`` of the model and of every submodule: ``{False}`` is evaluation mode throughout.
        assert {m.training for m in YuNet("test", pretrained=False).modules()} == {True}

        state_dict = YuNet("test", pretrained=False).state_dict()
        monkeypatch.setattr("kornia.models.yunet.model.load_state_dict_from_url", lambda *args, **kwargs: state_dict)
        assert {m.training for m in YuNet("test", pretrained=True).modules()} == {False}

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    @pytest.mark.parametrize("phase", ["test", "train"])
    def test_yunet_empty_batch_6266(self, device, dtype, phase):
        model = YuNet(phase, pretrained=False).to(device, dtype).eval()
        out = model(torch.rand(0, 3, 64, 64, device=device, dtype=dtype))
        assert {k: v.shape for k, v in out.items()} == {"loc": (0, 235, 14), "conf": (0, 235, 2), "iou": (0, 235, 1)}

    @pytest.mark.applies_to(
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="MPS does not support float64",
    )
    def test_empty_batch_6266(self, device, dtype, monkeypatch):
        """An empty batch gives one detection tensor per image: none."""
        state_dict = YuNet("test", pretrained=False).state_dict()
        monkeypatch.setattr("kornia.models.yunet.model.load_state_dict_from_url", lambda *args, **kwargs: state_dict)
        face_detector = kornia.contrib.FaceDetector().to(device, dtype)
        assert face_detector(torch.rand(0, 3, 64, 64, device=device, dtype=dtype)) == []

    @pytest.mark.parametrize("rejected_iou", [-0.25, 0.0, 0.125])
    def test_rejected_scores_do_not_poison_backward(self, device, dtype, monkeypatch, rejected_iou):
        state_dict = YuNet("test", pretrained=False).state_dict()
        monkeypatch.setattr("kornia.models.yunet.model.load_state_dict_from_url", lambda *args, **kwargs: state_dict)
        face_detector = kornia.contrib.FaceDetector().to(device, dtype)
        # At 64 x 64 YuNet has 235 anchors. Only the first image's first anchor clears the default threshold.
        loc = torch.zeros(2, 235, 14, device=device, dtype=dtype, requires_grad=True)
        logits = torch.zeros(2, 235, 2, device=device, dtype=dtype, requires_grad=True)
        iou = torch.full((2, 235, 1), rejected_iou, device=device, dtype=dtype)
        iou[0, 0, 0] = 0.5
        iou.requires_grad_()

        detections = face_detector.postprocess({"loc": loc, "conf": logits.softmax(-1), "iou": iou}, 64, 64)
        # The first prior has centre (4, 4) and size (10, 10); sqrt(0.5 * 0.5) gives score 0.5.
        expected = loc.new_tensor([[-1, -1, 9, 9, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0.5]])
        self.assert_close(detections[0], expected)
        assert detections[1].shape == (0, 15)

        loss = sum(detection[:, :4].sum() + detection[:, -1].sum() for detection in detections)
        loc_grad, logits_grad, iou_grad = torch.autograd.grad(loss, (loc, logits, iou))
        # The selected geometry has d(xmin + xmax)/d(loc_x) = 2 * 0.1 * 10, likewise for y.
        expected_loc_grad = torch.zeros_like(loc)
        expected_loc_grad[0, 0, :2] = 2
        # d(score)/d(p) = 0.5; softmax at equal logits gives dp/d(logits) = (-0.25, 0.25).
        expected_logits_grad = torch.zeros_like(logits)
        expected_logits_grad[0, 0] = logits.new_tensor([-0.125, 0.125])
        expected_iou_grad = torch.zeros_like(iou)
        expected_iou_grad[0, 0, 0] = 0.5
        self.assert_close(loc_grad, expected_loc_grad)
        self.assert_close(logits_grad, expected_logits_grad)
        self.assert_close(iou_grad, expected_iou_grad)

    @pytest.mark.applies_to(
        dtypes=("float32", "float64"),
        when=lambda p: not (p["device_name"] == "mps" and p["dtype_name"] == "float64"),
        reason="Check the ordinary YuNet backward path; MPS does not support float64",
    )
    def test_selected_boxes_keep_image_gradients(self, device, dtype, monkeypatch, restore_torch_rng):
        torch.manual_seed(0)
        state_dict = YuNet("test", pretrained=False).state_dict()
        monkeypatch.setattr("kornia.models.yunet.model.load_state_dict_from_url", lambda *args, **kwargs: state_dict)
        face_detector = kornia.contrib.FaceDetector(confidence_threshold=0.0).to(device, dtype)
        image = torch.linspace(0, 255, 3 * 64 * 64, device=device, dtype=dtype).reshape(1, 3, 64, 64).requires_grad_()
        captured = []
        handle = face_detector.model.register_forward_hook(lambda module, args, output: captured.append(output))
        try:
            detections = face_detector(image)
        finally:
            handle.remove()
        raw = captured[0]
        assert len(detections[0]) > 0
        assert (raw["iou"] < 0).any()
        actual_grad = torch.autograd.grad(detections[0][:, :4].sum(), image, retain_graph=True)[0]

        # For a geometry-only loss, scores only make discrete selection decisions. Detaching them preserves the
        # identical boxes and their image derivative, without traversing unused score roots in backward.
        reference = face_detector.postprocess(
            {"loc": raw["loc"], "conf": raw["conf"].detach(), "iou": raw["iou"].detach()}, 64, 64
        )
        self.assert_close(detections[0], reference[0], rtol=0, atol=0)
        reference_grad = torch.autograd.grad(reference[0][:, :4].sum(), image)[0]
        assert reference_grad.isfinite().all()
        assert reference_grad.count_nonzero() > 0
        self.assert_close(actual_grad, reference_grad)

    def test_exception(self, face_detector, device, dtype):
        img = torch.rand(1, 4, 320, 320, device=device, dtype=dtype)

        with pytest.raises(ValueError, match=r"\(\*, 3, H, W\)"):
            face_detector(img)

    def test_preprocess_checks_the_channels(self, face_detector, device, dtype):
        # ``preprocess`` flips RGB to BGR with ``rgb_to_bgr``, which checks for ``(*, 3, H, W)``. A plain ``flip(-3)``
        # would accept these and leave the error to YuNet, or flip the height of a channels-last image.
        for shape in ((1, 4, 64, 96), (1, 1, 64, 96), (1, 64, 96, 3)):
            with pytest.raises(ValueError, match=r"\(\*, 3, H, W\)"):
                face_detector.preprocess(torch.rand(*shape, device=device, dtype=dtype) * 255)

    def test_yunet_receives_bgr_0_255(self, face_detector, device, dtype):
        # The YuNet weights were trained on BGR, float 0-255, with no mean or std: the DALI loader converts to BGR and
        # resizes to float (ShiqiYu/libfacedetection.train@74f3aa7 src/data.py:76, 90), and evaluation reads
        # ``cv2.imread`` images (tasks/task1/datasets.py:53, detect.py:100-106).
        # ``FaceDetector`` takes RGB in [0, 255] and only flips the channels.
        captured = []
        handle = face_detector.model.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
        img = torch.rand(1, 3, 64, 96, device=device, dtype=dtype) * 255
        try:
            face_detector(img)
        finally:
            handle.remove()

        assert len(captured) == 1
        assert torch.equal(captured[0], img.flip(-3))
        assert torch.equal(face_detector.preprocess(img), img.flip(-3))

    def test_result_checks_the_last_dimension(self, device, dtype):
        # A row holds 15 values: the box (4), five (x, y) landmarks (10) and the score (1).
        kornia.contrib.FaceDetectorResult(torch.rand(15, device=device, dtype=dtype))
        kornia.contrib.FaceDetectorResult(torch.rand(3, 15, device=device, dtype=dtype))
        with pytest.raises(ValueError, match="15"):
            kornia.contrib.FaceDetectorResult(torch.rand(20, 14, device=device, dtype=dtype))

    @pytest.mark.slow
    def test_dynamo(self, face_detector, device, dtype, torch_optimizer):
        torch.manual_seed(44)
        img = torch.rand(1, 3, 320, 320, device=device, dtype=dtype)

        op_compiled = torch_optimizer(face_detector)

        out_ref = face_detector(img)
        out_opt = op_compiled(img)

        assert len(out_ref) == len(out_opt)

        for r, o in zip(out_ref, out_opt):
            torch.testing.assert_close(r, o, rtol=1e-4, atol=1e-4)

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

"""Based on code from PaddleDetection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Optional

import torch

from kornia.core.download import hf_url, load_state_dict_from_url
from kornia.core.mixin.onnx import ONNXExportMixin, _uses_dynamic_shapes
from kornia.models.base import ModelBase
from kornia.models.rt_detr.architecture.hgnetv2 import PPHGNetV2
from kornia.models.rt_detr.architecture.hybrid_encoder import HybridEncoder
from kornia.models.rt_detr.architecture.resnet_d import ResNetD
from kornia.models.rt_detr.architecture.rtdetr_head import RTDETRHead

URLs = {
    "rtdetr_r18vd": [
        hf_url("rt_detr", "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"),
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
    ],
    "rtdetr_r34vd": [
        hf_url("rt_detr", "rtdetr_r34vd_dec4_6x_coco_from_paddle.pth"),
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r34vd_dec4_6x_coco_from_paddle.pth",
    ],
    "rtdetr_r50vd_m": [
        hf_url("rt_detr", "rtdetr_r50vd_m_6x_coco_from_paddle.pth"),
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_m_6x_coco_from_paddle.pth",
    ],
    "rtdetr_r50vd": [
        hf_url("rt_detr", "rtdetr_r50vd_6x_coco_from_paddle.pth"),
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth",
    ],
    "rtdetr_r101vd": [
        hf_url("rt_detr", "rtdetr_r101vd_6x_coco_from_paddle.pth"),
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r101vd_6x_coco_from_paddle.pth",
    ],
}


class RTDETRModelType(Enum):
    """Enum class that maps RT-DETR model type."""

    resnet18d = 0
    resnet34d = 1
    resnet50d = 2
    resnet101d = 3
    hgnetv2_l = 4
    hgnetv2_x = 5
    resnet50d_m = 6


@dataclass
class RTDETRConfig:
    """Configuration to construct RT-DETR model.

    Args:
        model_type: model variant. Available models are

            - ResNetD-18: ``0``, ``'resnet18d'`` or :attr:`RTDETRModelType.resnet18d`
            - ResNetD-34: ``1``, ``'resnet34d'`` or :attr:`RTDETRModelType.resnet34d`
            - ResNetD-50: ``2``, ``'resnet50d'`` or :attr:`RTDETRModelType.resnet50d`
            - ResNetD-101: ``3``, ``'resnet101d'`` or :attr:`RTDETRModelType.resnet101d`
            - HGNetV2-L: ``4``, ``'hgnetv2_l'`` or :attr:`RTDETRModelType.hgnetv2_l`
            - HGNetV2-X: ``5``, ``'hgnetv2_x'`` or :attr:`RTDETRModelType.hgnetv2_x`
            - ResNetD-50-M: ``6``, ``'resnet50d_m'`` or :attr:`RTDETRModelType.resnet50d_m`

        num_classes: number of classes.
        input_size: size of the square image that
            :meth:`~kornia.contrib.object_detection.RTDETRDetectorBuilder.build` resizes the input to.
        checkpoint: URL or local path of a state dict with kornia's parameter names, loaded by
            :meth:`RTDETR.from_config`. The published RT-DETR checkpoints keep the reference implementation's names and
            load only through :meth:`RTDETR.from_pretrained`.
        neck_hidden_dim: hidden dim for neck.
        neck_dim_feedforward: feed-forward network dim for neck.
        neck_expansion: expansion ratio for neck.
        head_hidden_dim: hidden dim for head.
        head_num_queries: number of queries for Deformable DETR transformer decoder.
        head_num_decoder_layers: number of decoder layers for Deformable DETR transformer decoder.
        confidence_threshold: score threshold of the post-processor that
            :meth:`~kornia.contrib.object_detection.RTDETRDetectorBuilder.build` creates from this config when it is
            given no ``confidence_threshold``.
        eval_idx: index of the decoder layer whose predictions the model returns; a negative value counts back from
            the last layer (``-1``), and the layers after the selected one do not run. ``None`` selects the variant's
            layer: index 2, the third of six, for ``resnet50d_m``, as in the reference configs of that checkpoint (or
            the last layer of a decoder with fewer than three), and the last layer for the other variants.

    """

    model_type: RTDETRModelType | str | int
    num_classes: int
    input_size: int = 640
    checkpoint: Optional[str] = None

    neck_hidden_dim: Optional[int] = None
    neck_dim_feedforward: Optional[int] = None
    neck_expansion: Optional[float] = None
    head_hidden_dim: int = 256
    head_num_queries: int = 300
    head_num_decoder_layers: Optional[int] = None
    confidence_threshold: float = 0.3
    eval_idx: Optional[int] = None

    @staticmethod
    def from_name(model_name: str, num_classes: int = 80) -> RTDETRConfig:
        """Load model without pretrained weights.

        Args:
            model_name: 'rtdetr_r18vd', 'rtdetr_r34vd', 'rtdetr_r50vd_m', 'rtdetr_r50vd', 'rtdetr_r101vd'.
            num_classes: Number of classes to detect.

        """
        if model_name == "rtdetr_r18vd":
            config = RTDETRConfig(RTDETRModelType.resnet18d, num_classes, input_size=640)
        elif model_name == "rtdetr_r34vd":
            config = RTDETRConfig(RTDETRModelType.resnet34d, num_classes, input_size=640)
        elif model_name == "rtdetr_r50vd_m":
            config = RTDETRConfig(RTDETRModelType.resnet50d_m, num_classes, input_size=640)
        elif model_name == "rtdetr_r50vd":
            config = RTDETRConfig(RTDETRModelType.resnet50d, num_classes, input_size=640)
        elif model_name == "rtdetr_r101vd":
            config = RTDETRConfig(RTDETRModelType.resnet101d, num_classes, input_size=640)
        else:
            raise ValueError

        return config


class RTDETR(ONNXExportMixin, ModelBase[RTDETRConfig]):
    """RT-DETR Object Detection model, as described in https://arxiv.org/abs/2304.08069."""

    # The names of the ONNX outputs, in the order :meth:`forward` returns them. ``to_onnx`` and
    # :meth:`kornia.contrib.object_detection.ObjectDetector.to_onnx` without pre- and post-processing use them.
    ONNX_OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("pred_logits", "pred_boxes")

    def __init__(self, backbone: ResNetD | PPHGNetV2, encoder: HybridEncoder, decoder: RTDETRHead):
        """Construct RT-DETR Object Detection model.

        Args:
            backbone: backbone network for feature extraction.
            encoder: neck network for feature fusion.
            decoder: head network to decode features into detection results.

        """
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder

    @staticmethod
    def from_config(config: RTDETRConfig) -> RTDETR:
        """Construct RT-DETR Object Detection model from a config object.

        Returns the model in evaluation mode when ``config.checkpoint`` loads weights and in training mode otherwise
        (see :ref:`pretrained-models-conventions`).

        Args:
            config: configuration object for RT-DETR.

        .. note::
            For ``config.neck_hidden_dim``, ``config.neck_dim_feedforward``, ``config.neck_expansion``, and
            ``config.head_num_decoder_layers``, if they are ``None``, their values will be replaced with the
            default values depending on the ``config.model_type``. See the source code for the default values.

        """
        model_type = config.model_type
        if isinstance(model_type, int):
            model_type = RTDETRModelType(model_type)
        elif isinstance(model_type, str):
            model_type = getattr(RTDETRModelType, model_type)

        backbone: ResNetD | PPHGNetV2
        # the last decoder layer, except for R50-M below
        default_eval_idx = -1

        if model_type == RTDETRModelType.resnet18d:
            backbone = ResNetD.from_config(18)
            neck_hidden_dim = config.neck_hidden_dim or 256
            neck_dim_feedforward = config.neck_dim_feedforward or 1024
            head_num_decoder_layers = config.head_num_decoder_layers or 3
            neck_expansion = config.neck_expansion or 0.5

        elif model_type == RTDETRModelType.resnet34d:
            backbone = ResNetD.from_config(34)
            neck_hidden_dim = config.neck_hidden_dim or 256
            neck_dim_feedforward = config.neck_dim_feedforward or 1024
            head_num_decoder_layers = config.head_num_decoder_layers or 4
            neck_expansion = config.neck_expansion or 0.5

        elif model_type == RTDETRModelType.resnet50d:
            backbone = ResNetD.from_config(50)
            neck_hidden_dim = config.neck_hidden_dim or 256
            neck_dim_feedforward = config.neck_dim_feedforward or 1024
            head_num_decoder_layers = config.head_num_decoder_layers or 6
            neck_expansion = config.neck_expansion or 1.0

        elif model_type == RTDETRModelType.resnet50d_m:
            backbone = ResNetD.from_config(50)
            neck_hidden_dim = config.neck_hidden_dim or 256
            neck_dim_feedforward = config.neck_dim_feedforward or 1024
            head_num_decoder_layers = config.head_num_decoder_layers or 6
            neck_expansion = config.neck_expansion or 0.5
            # R50-M decodes with the third of its six layers: ``eval_idx: 2`` in both reference configs,
            # ``rtdetr_r50vd_m_6x_coco.yml`` of lyuwenyu/RT-DETR rtdetr_pytorch and rtdetr_paddle
            default_eval_idx = min(2, head_num_decoder_layers - 1)

        elif model_type == RTDETRModelType.resnet101d:
            backbone = ResNetD.from_config(101)
            neck_hidden_dim = config.neck_hidden_dim or 384
            neck_dim_feedforward = config.neck_dim_feedforward or 2048
            head_num_decoder_layers = config.head_num_decoder_layers or 6
            neck_expansion = config.neck_expansion or 1.0

        elif model_type == RTDETRModelType.hgnetv2_l:
            backbone = PPHGNetV2.from_config("L")
            neck_hidden_dim = config.neck_hidden_dim or 256
            neck_dim_feedforward = config.neck_dim_feedforward or 1024
            head_num_decoder_layers = config.head_num_decoder_layers or 6
            neck_expansion = config.neck_expansion or 1.0

        elif model_type == RTDETRModelType.hgnetv2_x:
            backbone = PPHGNetV2.from_config("X")
            neck_hidden_dim = config.neck_hidden_dim or 384
            neck_dim_feedforward = config.neck_dim_feedforward or 2048
            head_num_decoder_layers = config.head_num_decoder_layers or 6
            neck_expansion = config.neck_expansion or 1.0

        model = RTDETR(
            backbone,
            HybridEncoder(backbone.out_channels, neck_hidden_dim, neck_dim_feedforward, neck_expansion),
            RTDETRHead(
                num_classes=config.num_classes,
                hidden_dim=config.head_hidden_dim,
                num_queries=config.head_num_queries,
                in_channels=[neck_hidden_dim] * 3,
                num_decoder_layers=head_num_decoder_layers,
                eval_idx=config.eval_idx if config.eval_idx is not None else default_eval_idx,
            ),
        )

        if config.checkpoint:
            model.load_checkpoint(config.checkpoint)
            model.eval()
        return model

    @staticmethod
    def from_pretrained(model_name: str) -> RTDETR:
        """Load model from pretrained weights.

        Returns the model in evaluation mode, since it always loads weights (see
        :ref:`pretrained-models-conventions`).

        Args:
            model_name: 'rtdetr_r18vd', 'rtdetr_r34vd', 'rtdetr_r50vd_m', 'rtdetr_r50vd', 'rtdetr_r101vd'.

        """
        if model_name not in URLs:
            raise ValueError(f"No pretrained model for '{model_name}'. Please select from {list(URLs.keys())}.")

        # Load weights on CPU and let the caller move the returned model to its
        # target device with .to(device). Loading straight onto an accelerator is
        # a wasted round-trip anyway: the model is built on CPU and load_state_dict
        # copies into existing CPU parameters, so the map_location device is
        # discarded. Hard-coding "cuda:0" (as before) also forces the state dict
        # onto CUDA even on machines that expose a different accelerator (e.g.
        # Ascend NPU or Intel XPU) whose torch build reports no CUDA.
        state_dict = load_state_dict_from_url(URLs[model_name], map_location="cpu")

        def map_name(old_name: str) -> str:
            new_name = old_name

            # Encoder renaming
            new_name = re.sub("encoder.pan_blocks", "encoder.ccfm.pan_blocks", new_name)
            new_name = re.sub("encoder.downsample_convs", "encoder.ccfm.downsample_convs", new_name)
            new_name = re.sub("encoder.fpn_blocks", "encoder.ccfm.fpn_blocks", new_name)
            new_name = re.sub("encoder.lateral_convs", "encoder.ccfm.lateral_convs", new_name)

            # Backbone renaming
            new_name = re.sub(".branch2b.", ".convs.branch2b.", new_name)
            new_name = re.sub(".branch2a.", ".convs.branch2a.", new_name)
            return re.sub(".branch2c.", ".convs.branch2c.", new_name)

        def _state_dict_proc(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            state_dict = state_dict["ema"]["module"]
            new_state_dict = {}

            # Apply the regex-based mapping function to each key
            for old_name in state_dict:
                new_name = map_name(old_name)
                new_state_dict[new_name] = state_dict[old_name]

            return new_state_dict

        model = RTDETR.from_name(model_name, num_classes=80)

        model.load_state_dict(_state_dict_proc(state_dict))
        return model.eval()

    @staticmethod
    def from_name(model_name: str, num_classes: int = 80) -> RTDETR:
        """Load model without pretrained weights.

        Args:
            model_name: 'rtdetr_r18vd', 'rtdetr_r34vd', 'rtdetr_r50vd_m', 'rtdetr_r50vd', 'rtdetr_r101vd'.
            num_classes: number of classes to detect.

        """
        return RTDETR.from_config(RTDETRConfig.from_name(model_name, num_classes))

    def to_onnx(
        self,
        onnx_name: Optional[str] = None,
        pseudo_shape: Optional[list[int]] = None,
        save: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Export RT-DETR to ONNX with correct dual-output names and dynamic axes.

        RT-DETR's :meth:`forward` returns ``(logits, boxes)`` — a two-output model.
        The base :class:`~kornia.core.mixin.onnx.ONNXExportMixin` defaults to a single
        ``"output"`` name, which mismatches the actual graph. This override provides
        ``output_names=["pred_logits", "pred_boxes"]`` and exports a dynamic batch. On the
        legacy exporter, the batch axes of both outputs use the input's batch name.

        Args:
            onnx_name: Path for the saved ``.onnx`` file. Defaults to
                ``"Kornia-RTDETR.onnx"``.
            pseudo_shape: Concrete input shape used to trace the model, e.g.
                ``[1, 3, 640, 640]``.  Defaults to ``[1, 3, 640, 640]``. The batch is
                exported as dynamic, so a batch below 2 is traced at 2.
            save: Whether to write the model to disk. Default ``True``.
            **kwargs: Additional keyword arguments forwarded to
                :func:`torch.onnx.export`.

        Returns:
            ``onnx.ModelProto`` of the exported model.

        """
        if kwargs.get("output_names") is None:  # absent, or ``torch.onnx.export``'s own default of None
            kwargs["output_names"] = list(self.ONNX_OUTPUT_NAMES)
        if not _uses_dynamic_shapes(kwargs) and "dynamic_axes" not in kwargs and "dynamic_shapes" not in kwargs:
            # keyed by the names the graph gets, the caller's if given
            kwargs["dynamic_axes"] = {"input": {0: "batch"}, **{name: {0: "batch"} for name in kwargs["output_names"]}}
        if pseudo_shape is None:
            pseudo_shape = [1, 3, 640, 640]
        return super().to_onnx(
            onnx_name=onnx_name,
            input_shape=[-1, 3, pseudo_shape[2], pseudo_shape[3]],
            pseudo_shape=pseudo_shape,
            save=save,
            **kwargs,
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Detect objects in an image.

        Args:
            images: images to be detected. Shape ``(N, C, H, W)``.

        Returns:
            - **logits** - Tensor of shape ``(N, Q, K)``, where :math:`Q` is the number of queries,
              :math:`K` is the number of classes.
            - **boxes** - Tensor of shape ``(N, Q, 4)``, where :math:`Q` is the number of queries.

        """
        feats = self.backbone(images)
        feats_buf = self.encoder(feats)
        logits, boxes = self.decoder(feats_buf)
        return logits, boxes

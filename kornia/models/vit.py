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

"""Module that implement Vision Transformer (ViT).

Paper: https://paperswithcode.com/paper/an-image-is-worth-16x16-words-transformers-1

Based on: `https://towardsdatascience.com/implementing-visualttransformer-in-pytorch-184f9f16f632`

Added some tricks from: `https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py`
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn

from kornia.core.check import KORNIA_CHECK
from kornia.core.download import load_state_dict_from_url

__all__ = ["VisionTransformer"]


class ResidualAdd(nn.Module):
    def __init__(self, fn: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForward(nn.Sequential):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, dropout_rate: float = 0.0) -> None:
        super().__init__(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_features, out_features),
            nn.Dropout(dropout_rate),  # added one extra as in timm
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, att_drop: float, proj_drop: float) -> None:
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        head_size = emb_size // num_heads  # from timm
        self.scale = head_size**-0.5  # from timm

        if self.emb_size % self.num_heads:
            raise ValueError(
                f"Size of embedding inside the transformer decoder must be visible by number of heads"
                f"for correct multi-head attention "
                f"Got: {self.emb_size} embedding size and {self.num_heads} numbers of heads"
            )

        # fuse the queries, keys and values in one matrix
        self.qkv = nn.Linear(emb_size, emb_size * 3)
        self.att_drop = nn.Dropout(att_drop)
        self.projection = nn.Linear(emb_size, emb_size)
        self.projection_drop = nn.Dropout(proj_drop)  # added timm trick

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        # split keys, queries and values in num_heads
        # NOTE: the line below differs from timm
        # timm: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # sum up over the last axis
        att = torch.einsum("bhqd, bhkd -> bhqk", q, k) * self.scale
        att = att.softmax(dim=-1)
        att = self.att_drop(att)

        # sum up over the third axis
        out = torch.einsum("bhal, bhlv -> bhav ", att, v)
        out = out.permute(0, 2, 1, 3).flatten(2)
        out = self.projection(out)
        return self.projection_drop(out)


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, embed_dim: int, num_heads: int, dropout_rate: float, dropout_attn: float) -> None:
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(embed_dim, 1e-6),
                    MultiHeadAttention(embed_dim, num_heads, dropout_attn, dropout_rate),
                    nn.Dropout(dropout_rate),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(embed_dim, 1e-6),
                    FeedForward(embed_dim, embed_dim * 4, embed_dim, dropout_rate=dropout_rate),
                    nn.Dropout(dropout_rate),
                )
            ),
        )


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        dropout_rate: float = 0.0,
        dropout_attn: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *(TransformerEncoderBlock(embed_dim, num_heads, dropout_rate, dropout_attn) for _ in range(depth))
        )
        self.results: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.results = []
        out = x
        for m in self.blocks.children():
            out = m(out)
            self.results.append(out)
        return out


class PatchEmbedding(nn.Module):
    """Compute the 2d image patch embedding ready to pass to transformer encoder."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 768,
        patch_size: int = 16,
        image_size: int = 224,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size

        # logic needed in case a backbone is passed
        self.custom_backbone = backbone is not None
        self.backbone = backbone or nn.Conv2d(in_channels, out_channels, kernel_size=patch_size, stride=patch_size)
        # The token grid the position embeddings are built for: the backbone's output grid for an ``image_size``
        # input, or the patch grid of that input.
        self.grid_size: tuple[int, int]
        if backbone is not None:
            out_channels, self.grid_size = self._compute_feats_dims((in_channels, image_size, image_size))
            self.out_channels = out_channels
        else:
            self.grid_size = (image_size // patch_size, image_size // patch_size)
        feat_size = self.grid_size[0] * self.grid_size[1]

        self.cls_token = nn.Parameter(torch.randn(1, 1, out_channels))
        self.positions = nn.Parameter(torch.randn(feat_size + 1, out_channels))

    def _compute_feats_dims(self, image_size: tuple[int, int, int]) -> tuple[int, tuple[int, int]]:
        # A synthetic forward must not update training state. Restore each flag to preserve mixed modes.
        backbone = self.backbone
        modes = [(module, module.training) for module in backbone.modules()] if isinstance(backbone, nn.Module) else []
        device: torch.device | None = None
        dtype: torch.dtype | None = None
        if isinstance(backbone, nn.Module):
            first_tensor = next(backbone.parameters(), None)
            if first_tensor is None:
                first_tensor = next(backbone.buffers(), None)
            if first_tensor is not None:
                device = first_tensor.device
            float_tensor = next((p for p in backbone.parameters() if p.is_floating_point()), None)
            if float_tensor is None:
                float_tensor = next((b for b in backbone.buffers() if b.is_floating_point()), None)
            if float_tensor is not None:
                dtype = float_tensor.dtype
        try:
            for module, _ in modes:
                module.training = False
            with torch.no_grad():
                try:
                    out = backbone(torch.zeros(1, *image_size, device=device, dtype=dtype))
                except (RuntimeError, TypeError):
                    if dtype is None or dtype == torch.get_default_dtype():
                        raise
                    # Fall back to the default dtype when a mixed-dtype backbone expects it.
                    out = backbone(torch.zeros(1, *image_size, device=device))
        finally:
            for module, training in modes:
                module.training = training
        return out.shape[-3], (out.shape[-2], out.shape[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        B, _, height, width = x.shape
        if (height, width) != self.grid_size:
            raise ValueError(
                f"The patch embedding gives a {height}x{width} token grid, but the position embeddings are built for "
                f"the {self.grid_size[0]}x{self.grid_size[1]} grid of an image_size input."
            )
        x = x.flatten(2).permute(0, 2, 1)  # BxNxE
        cls_tokens = self.cls_token.repeat(B, 1, 1)  # Bx1xE
        # prepend the cls token to the input
        x = torch.cat([cls_tokens, x], dim=1)  # Bx(N+1)xE
        # add position embedding
        x += self.positions
        return x


class VisionTransformer(nn.Module):
    """Vision transformer (ViT) module.

    The module is expected to be used as operator for different vision tasks.

    The method is inspired from existing implementations of the paper :cite:`dosovitskiy2020vit`.

    Without a ``backbone``, the input must be ``image_size`` square with ``in_channels`` channels. With one, the
    backbone's token grid must be the one it gives for an ``image_size`` input, which the position embeddings are
    built for; a backbone that ends in adaptive pooling, for example, gives that grid at any input size. The AugReg
    weights that :meth:`from_config` loads were trained on images normalized with mean = std = 0.5 per channel, so a
    :math:`[0, 1]` image goes in as
    ``kornia.enhance.normalize(image, torch.tensor([0.5, 0.5, 0.5]), torch.tensor([0.5, 0.5, 0.5]))``.

    .. warning::
        This is an experimental API subject to changes in favor of flexibility.

    Args:
        image_size: the size of the input image.
        patch_size: the size of the patch to compute the embedding.
        in_channels: the number of channels for the input.
        embed_dim: the embedding dimension inside the transformer encoder.
        depth: the depth of the transformer.
        num_heads: the number of attention heads.
        dropout_rate: dropout rate.
        dropout_attn: attention dropout rate.
        backbone: an nn.Module to compute the image patches embeddings, as a :math:`(B, D, h, w)` map. The position
            embeddings are sized by probing an ``image_size`` input in evaluation mode. The backbone must give
            the same patch grid in training and evaluation modes for that input size.

    Example:
        >>> img = torch.rand(1, 3, 224, 224)
        >>> vit = VisionTransformer(image_size=224, patch_size=16)
        >>> vit(img).shape
        torch.Size([1, 197, 768])

    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        dropout_rate: float = 0.0,
        dropout_attn: float = 0.0,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_size = embed_dim

        self.patch_embedding = PatchEmbedding(in_channels, embed_dim, patch_size, image_size, backbone)
        hidden_dim = self.patch_embedding.out_channels
        self.encoder = TransformerEncoder(hidden_dim, depth, num_heads, dropout_rate, dropout_attn)
        self.norm = nn.LayerNorm(hidden_dim, 1e-6)

    @property
    def encoder_results(self) -> list[torch.Tensor]:
        """Return intermediate outputs captured by the transformer encoder.

        Returns:
            List of tensors produced by the encoder blocks. Each tensor stores
            token embeddings for a layer, typically shaped ``(B, N, D)``,
            where :math:`B` is batch size, :math:`N` is token count, and
            :math:`D` is embedding dimension.
        """
        return self.encoder.results

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode an image batch into Vision Transformer token embeddings.

        Args:
            x: Image tensor with shape ``(B, C, H, W)``. Without a
                ``backbone``, :math:`C` must equal ``self.in_channels`` and
                :math:`H` and :math:`W` must both equal ``self.image_size``;
                with one, the backbone's token grid must be the one it gives
                for an ``image_size`` input. The position embeddings are a
                fixed table, one row per token of that grid.

        Returns:
            Normalized token embedding tensor produced by patch embedding and
            the transformer encoder. The output shape follows the encoder
            layout, usually ``(B, N, D)``.

        Raises:
            ValueError: without a ``backbone``, if :math:`C` is not ``in_channels`` or ``(H, W)`` is not
                ``(image_size, image_size)``; with one, if the backbone's token grid is not the one it gives for an
                ``image_size`` input.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input x type is not a torch.Tensor. Got: {type(x)}")

        # A backbone's token grid is checked once it has run (PatchEmbedding.forward): an adaptive one gives the grid
        # of an image_size input at other sizes too.
        if not self.patch_embedding.custom_backbone and (
            x.shape[-3] != self.in_channels or tuple(x.shape[-2:]) != (self.image_size, self.image_size)
        ):
            raise ValueError(
                f"Input image shape must be Bx{self.in_channels}x{self.image_size}x{self.image_size}. Got: {x.shape}"
            )

        out = self.patch_embedding(x)
        out = self.encoder(out)
        return self.norm(out)

    @staticmethod
    def from_config(variant: str, pretrained: bool = False, **kwargs: Any) -> VisionTransformer:
        """Build ViT model based on the given config string.

        The format is ``vit_{size}/{patch_size}``.
        E.g. ``vit_b/16`` means ViT-Base, patch size 16x16. If ``pretrained=True``, AugReg weights are loaded.
        The weights are hosted on HuggingFace's model hub: https://huggingface.co/kornia.

        .. note::
            The available weights are: ``vit_l/16``, ``vit_b/16``, ``vit_s/16``, ``vit_ti/16``,
            ``vit_b/32``, ``vit_s/32``.

        Args:
            variant: ViT model variant e.g. ``vit_b/16``.
            pretrained: whether to load pre-trained AugReg weights.
            kwargs: other keyword arguments that will be passed to :func:`kornia.models.vit.VisionTransformer`.
                ``patch_size``, ``embed_dim``, ``depth`` and ``num_heads`` replace the values of the variant when
                ``pretrained=False``. With ``pretrained=True`` they are ignored and the variant's values are used,
                because the weights only fit that architecture.

        Returns:
            The respective ViT model, in evaluation mode when ``pretrained=True`` loads weights and in training mode
            otherwise (see :ref:`pretrained-models-conventions`).

        Example:
            >>> from kornia.models.vit import VisionTransformer
            >>> vit_model = VisionTransformer.from_config("vit_b/16", pretrained=True)

        """
        model_type, patch_size_str = variant.split("/")
        patch_size = int(patch_size_str)

        model_config = {
            "vit_ti": {"embed_dim": 192, "depth": 12, "num_heads": 3},
            "vit_s": {"embed_dim": 384, "depth": 12, "num_heads": 6},
            "vit_b": {"embed_dim": 768, "depth": 12, "num_heads": 12},
            "vit_l": {"embed_dim": 1024, "depth": 24, "num_heads": 16},
            "vit_h": {"embed_dim": 1280, "depth": 32, "num_heads": 16},
        }[model_type]
        model_config["patch_size"] = patch_size
        # The checkpoint defines the architecture of a pretrained model. Another num_heads would load without an error
        # and change the output. Without weights, the variant only fills the arguments the caller leaves out.
        model = VisionTransformer(**({**kwargs, **model_config} if pretrained else {**model_config, **kwargs}))

        if pretrained:
            url = _get_weight_url(variant)
            state_dict = load_state_dict_from_url(url)
            model.load_state_dict(state_dict)
            model.eval()

        return model


_AVAILABLE_WEIGHTS = ["vit_l/16", "vit_b/16", "vit_s/16", "vit_ti/16", "vit_b/32", "vit_s/32"]

# Hub repositories that do not follow the ``{model_type}{patch_size}_augreg_i21k_r224`` pattern.
_HUB_REPO_OVERRIDES = {"vit_s/32": "vit_s32_i21k_augreg_i21k_r224"}


def _get_weight_url(variant: str) -> str:
    """Return the URL of the model weights."""
    KORNIA_CHECK(variant in _AVAILABLE_WEIGHTS, f"Variant {variant} does not have pre-trained checkpoint")
    model_type, patch_size = variant.split("/")
    repo = _HUB_REPO_OVERRIDES.get(variant, f"{model_type}{patch_size}_augreg_i21k_r224")
    return f"https://huggingface.co/kornia/{repo}/resolve/main/{model_type}-{patch_size}.pth"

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

# https://github.com/microsoft/Cream/blob/8dc38822b99fff8c262c585a32a4f09ac504d693/TinyViT/models/tiny_vit.py
# https://github.com/ChaoningZhang/MobileSAM/blob/01ea8d0f5590082f0c1ceb0a3e2272593f20154b/mobile_sam/modeling/tiny_vit_sam.py

from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils import checkpoint

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SAME_SIZE
from kornia.core.download import hf_url, load_state_dict_from_url
from kornia.models.common import DropPath, LayerNorm2d, window_partition, window_unpartition


def _make_pair(x: int | tuple[int, int]) -> tuple[int, int]:
    return (x, x) if isinstance(x, int) else x


class ConvBN(nn.Sequential):
    """Implement a sequential block containing a convolution followed by Batch Normalization.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        kernel_size: The size of the convolving kernel. Default: 1.
        stride: The stride of the convolution. Default: 1.
        padding: The zero-padding added to both sides of the input. Default: 0.
        groups: The number of blocked connections from input to output. Default: 1.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        activation: type[nn.Module] = nn.Identity,
    ) -> None:
        super().__init__()
        self.c = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = activation()


class PatchEmbed(nn.Sequential):
    """Perform patch embedding using a series of convolutions.

    This module divides the input image into patches and projects them into
    the embedding dimension.

    Args:
        in_channels: The number of input image channels.
        embed_dim: The dimension of the resulting embeddings.
        activation: The activation layer to use. Default: :class:`nn.GELU`.
    """

    def __init__(self, in_channels: int, embed_dim: int, activation: type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        self.seq = nn.Sequential(
            ConvBN(in_channels, embed_dim // 2, 3, 2, 1), activation(), ConvBN(embed_dim // 2, embed_dim, 3, 2, 1)
        )


class MBConv(nn.Module):
    """Implement the Mobile Inverted Residual Bottleneck Convolution layer.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        expansion: The expansion ratio for the hidden dimension.
        kernel_size: The convolution kernel size.
        stride: The stride of the convolution.
        dropout: The dropout rate for the stochastic depth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion_ratio: float,
        activation: type[nn.Module] = nn.GELU,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_channels = int(in_channels * expansion_ratio)
        self.conv1 = ConvBN(in_channels, hidden_channels, 1, activation=activation)  # point-wise
        self.conv2 = ConvBN(hidden_channels, hidden_channels, 3, 1, 1, hidden_channels, activation)  # depth-wise
        self.conv3 = ConvBN(hidden_channels, out_channels, 1)
        self.drop_path = DropPath(drop_path)
        self.act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MBConv residual block to a feature map.

        Args:
            x: Feature map tensor with shape ``(B, C, H, W)``, where
                :math:`B` is batch size, :math:`C` is channels, :math:`H` is
                height, and :math:`W` is width.

        Returns:
            Tensor with the same shape as ``x`` after pointwise expansion,
            depthwise convolution, projection, stochastic depth, and residual
            activation.
        """
        return self.act(x + self.drop_path(self.conv3(self.conv2(self.conv1(x)))))


class PatchMerging(nn.Module):
    """Implement the patch merging layer for downsampling in TinyViT.

    Args:
        input_resolution: The height and width of the input feature map.
        dim: The number of input channels.
        out_dim: The number of output channels.
        act: The activation function class. Default: nn.GELU.
    """

    def __init__(
        self,
        input_resolution: int | tuple[int, int],
        dim: int,
        out_dim: int,
        stride: int,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        KORNIA_CHECK(stride in (1, 2), "stride must be either 1 or 2")
        super().__init__()
        self.input_resolution = _make_pair(input_resolution)
        # The token grid the next stage is built for (TinyViT.__init__ divides the resolution the same way).
        self.output_resolution = (self.input_resolution[0] // stride, self.input_resolution[1] // stride)
        self.conv1 = ConvBN(dim, out_dim, 1, activation=activation)
        self.conv2 = ConvBN(out_dim, out_dim, 3, stride, 1, groups=out_dim, activation=activation)
        self.conv3 = ConvBN(out_dim, out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge or project patch tokens for TinyViT downsampling.

        Args:
            x: Either token tensor with shape ``(B, H * W, C)`` or feature
                map tensor with shape ``(B, C, H, W)``.

        Returns:
            Token tensor with shape :math:`(B, H_{out} * W_{out}, C_{out})`.
            The spatial size is reduced when this layer was configured with
            stride ``2``.

        Raises:
            ValueError: if :math:`(H_{out}, W_{out})` is not the grid the next stage is built for: the input of a
                :class:`TinyViT` is not ``img_size`` (the first patch merging reads the image's own grid from a
                ``(B, C, H, W)`` map), or ``img_size`` is not a multiple of 32 (of 16 with ``mobile_sam=True``),
                so the stride-2 convolution rounds an odd grid up where the stages were built for it rounded down.
        """
        if x.ndim == 3:
            x = x.transpose(1, 2).unflatten(2, self.input_resolution)  # (B, H * W, C) -> (B, C, H, W)
        x = self.conv3(self.conv2(self.conv1(x)))
        if tuple(x.shape[-2:]) != self.output_resolution:
            raise ValueError(
                f"The input gives a {x.shape[-2]}x{x.shape[-1]} token grid, but the TinyViT stages are built for the "
                f"{self.output_resolution[0]}x{self.output_resolution[1]} grid of an img_size x img_size image "
                "(img_size must be a multiple of 32, of 16 with mobile_sam=True)."
            )
        return x.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, H * W, C)


class ConvLayer(nn.Module):
    """Implement a convolutional layer with optional checkpointing and downsample.

    Args:
        dim: The number of input channels.
        depth: The number of blocks in the convolutional layer.
        activation: The activation function to use. Default: :class:`nn.GELU`.
        drop_path: The dropout rate for the stochastic depth. Default: 0.0.
        downsample: The downsample module to use. Default: None.
        use_checkpoint: Whether to use checkpointing for memory efficiency. Default: False.
        conv_expand_ratio: The expansion ratio for the hidden dimension. Default: 4.0.
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        activation: type[nn.Module] = nn.GELU,
        drop_path: float | list[float] = 0.0,
        downsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False,
        conv_expand_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint

        # build blocks
        if not isinstance(drop_path, list):
            drop_path = [drop_path] * depth
        self.blocks = nn.ModuleList(
            [MBConv(dim, dim, conv_expand_ratio, activation, drop_path[i]) for i in range(depth)]
        )

        # patch merging layer
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a sequence of convolutional TinyViT blocks.

        Args:
            x: Feature tensor passed through the layer blocks.

        Returns:
            Tensor after all MBConv blocks and the optional downsample module.
            The output may be a token tensor when downsampling is configured.
        """
        for blk in self.blocks:
            x = checkpoint.checkpoint(blk, x, use_reentrant=False) if self.use_checkpoint else blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class MLP(nn.Sequential):
    """Implement a multi-layer perceptron (MLP) with optional dropout.

    Args:
        in_features: The number of input features.
        hidden_features: The number of hidden features.
        out_features: The number of output features.
        activation: The activation function to use. Default: :class:`nn.GELU`.
        drop: The dropout rate. Default: 0.0.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        activation: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act1 = activation()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)


# NOTE: differences from image_encoder.Attention:
# - different relative position encoding mechanism (separable/decomposed vs joint)
# - this impl supports attn_ratio (increase output size for value), though it is not used
class Attention(nn.Module):
    """Implement an attention mechanism with optional relative position encoding.

    Args:
        dim: The number of input channels.
        key_dim: The dimension of the key.
        num_heads: The number of attention heads. Default: 8.
        attn_ratio: The ratio of the attention dimension. Default: 4.0.
        resolution: The resolution of the input feature map. Default: (14, 14).
    """

    def __init__(
        self,
        dim: int,
        key_dim: int,
        num_heads: int = 8,
        attn_ratio: float = 4.0,
        resolution: tuple[int, int] = (14, 14),
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim**-0.5
        self.key_dim = key_dim
        self.nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio
        h = self.dh + self.nh_kd * 2

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, h)
        self.proj = nn.Linear(self.dh, dim)

        indices, attn_offset_size = self.build_attention_bias(resolution)
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, attn_offset_size))
        self.register_buffer("attention_bias_idxs", indices, persistent=False)
        self.attention_bias_idxs: torch.Tensor

    @staticmethod
    def build_attention_bias(resolution: tuple[int, int]) -> tuple[torch.Tensor, int]:
        """Build lookup indices for relative attention bias.

        Args:
            resolution: Window resolution ``(H, W)`` used by the attention
                block.

        Returns:
            Tuple ``(indices, size)``. ``indices`` maps each token pair in the
            window to a relative-position bias entry, and ``size`` is the
            number of unique bias entries.
        """
        H, W = resolution
        rows = torch.arange(H)
        cols = torch.arange(W)
        rr = rows.repeat_interleave(W)
        cc = cols.repeat(H)
        dr = (rr[:, None] - rr[None, :]).abs()
        dc = (cc[:, None] - cc[None, :]).abs()
        keys = dr * W + dc
        # Each absolute displacement (dr, dc) appears, and dr * W + dc already enumerates the sorted,
        # contiguous range [0, H * W). A unique/sort pass and its inverse would return the same indices.
        return keys, H * W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply relative-position self-attention to token features.

        Args:
            x: Token tensor with shape ``(B, N, C)``, where :math:`B` is
                batch size, :math:`N` is number of tokens, and :math:`C` is
                embedding dimension.

        Returns:
            Tensor with shape ``(B, N, C)`` after attention and projection.
        """
        B, N, _ = x.shape
        x = self.norm(x)
        qkv = self.qkv(x)
        qkv = qkv.unflatten(-1, (self.num_heads, -1)).permute(0, 2, 1, 3)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.d], dim=3)

        bias = self.attention_biases[:, self.attention_bias_idxs]
        attn = (q @ k.transpose(-2, -1)) * self.scale + bias

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, self.dh)
        return self.proj(x)


class TinyViTBlock(nn.Module):
    """Implement a single block of the TinyViT architecture.

    This block consists of multi-head self-attention and a feed-forward network
    with residual connections.

    Args:
        dim: The input dimension size.
        input_resolution: The height and width of the input feature map.
        num_heads: The number of attention heads.
        window_size: The size of the local attention window.
        mlp_ratio: The ratio of MLP hidden dimension to embedding dimension.
        drop: The dropout rate. Default: 0.0.
        drop_path: The stochastic depth rate. Default: 0.0.
        layer_scale_init_value: The initial value for layer scaling. Default: 1e-5.
    """

    def __init__(
        self,
        dim: int,
        input_resolution: int | tuple[int, int],
        num_heads: int,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        local_conv_size: int = 3,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        KORNIA_CHECK(dim % num_heads == 0, "dim must be divislbe by num_heads")
        super().__init__()
        self.input_resolution = _make_pair(input_resolution)
        self.window_size = window_size
        head_dim = dim // num_heads

        self.attn = Attention(dim, head_dim, num_heads, 1.0, (window_size, window_size))
        self.drop_path1 = DropPath(drop_path)
        self.local_conv = ConvBN(dim, dim, local_conv_size, 1, local_conv_size // 2, dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dim, activation, drop)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one TinyViT window-attention block.

        Args:
            x: Token tensor with shape ``(B, H * W, C)``, where
                :math:`H` and :math:`W` match ``self.input_resolution``.

        Returns:
            Tensor with the same shape as ``x`` after window attention, local
            convolution, MLP, and residual connections.
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        res_x = x

        x = x.view(B, H, W, C)
        x, pad_hw = window_partition(x, self.window_size)  # (B * num_windows, window_size, window_size, C)
        x = self.attn(x.flatten(1, 2)).unflatten(1, (self.window_size, self.window_size))
        x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = x.view(B, L, C)

        x = res_x + self.drop_path1(x)

        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.local_conv(x)
        x = x.view(B, C, L).transpose(1, 2)

        return x + self.drop_path2(self.mlp(x))


class BasicLayer(nn.Module):
    """Implement a basic layer of the TinyViT architecture.

    This layer consists of a series of TinyViT blocks, each followed by a patch
    merging operation.

    Args:
        dim: The input dimension size.
        input_resolution: The height and width of the input feature map.
        depth: The number of blocks in the layer.
        num_heads: The number of attention heads.
        window_size: The size of the local attention window.
        mlp_ratio: The ratio of MLP hidden dimension to embedding dimension.
        drop: The dropout rate. Default: 0.0.
        drop_path: The stochastic depth rate. Default: 0.0.
        downsample: The downsample module to use. Default: None.
        use_checkpoint: Whether to use checkpointing for memory efficiency. Default: False.
        local_conv_size: The size of the local convolution kernel. Default: 3.
        activation: The activation function to use. Default: :class:`nn.GELU`.
    """

    def __init__(
        self,
        dim: int,
        input_resolution: int | tuple[int, int],
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float | list[float] = 0.0,
        downsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False,
        local_conv_size: int = 3,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList(
            [
                TinyViTBlock(
                    dim,
                    input_resolution,
                    num_heads,
                    window_size,
                    mlp_ratio,
                    drop,
                    drop_path[i] if isinstance(drop_path, list) else drop_path,
                    local_conv_size,
                    activation,
                )
                for i in range(depth)
            ]
        )

        # patch merging layer
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a TinyViT stage made of several blocks.

        Args:
            x: Token tensor with shape ``(B, H * W, C)``.

        Returns:
            Tensor after all TinyViT blocks and optional patch merging. The
            channel count or token resolution may change if ``downsample`` is
            configured.
        """
        for blk in self.blocks:
            x = checkpoint.checkpoint(blk, x, use_reentrant=False) if self.use_checkpoint else blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class TinyViT(nn.Module):
    """TinyViT model, as described in https://arxiv.org/abs/2207.10666.

    The pretrained checkpoints of :meth:`from_config` were trained on images normalized with the ImageNet mean and
    standard deviation, so a :math:`[0, 1]` image goes in as
    ``kornia.enhance.normalize(image, torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225]))``.

    Args:
        img_size: Size of the square input image, a multiple of 32 (of 16 with ``mobile_sam=True``). The attention
            stages are built for the token grid of an ``img_size`` image (see :meth:`forward`).
        in_chans: Number of input image's channels.
        num_classes: Number of output classes.
        embed_dims: List of embedding dimensions.
        depths: List of block count for each downsampling stage
        num_heads: List of attention heads used in self-attention for each downsampling stage.
        window_sizes: List of self-attention's window size for each downsampling stage.
        mlp_ratio: Ratio of MLP dimension to embedding dimension in self-attention.
        drop_rate: Dropout rate.
        drop_path_rate: Stochastic depth rate.
        use_checkpoint: Whether to use activation checkpointing to trade compute for memory. Parameter gradients
            remain enabled when preceding layers are frozen, and ``torch.autograd.grad`` is supported. On MPS, torch's
            checkpoint does not restore the random state, so in training with ``drop_rate`` or ``drop_path_rate``
            above 0 the recomputed blocks draw other dropout masks and the gradients do not match the forward pass.
        mbconv_expand_ratio: Expansion ratio used in MBConv block.
        local_conv_size: Kernel size of convolution used in TinyViTBlock
        activation: activation function.
        mobile_sam: Whether to use modifications for MobileSAM.

    """

    def __init__(
        self,
        img_size: int = 224,
        in_chans: int = 3,
        num_classes: int = 1000,
        embed_dims: Sequence[int] = (96, 192, 384, 768),
        depths: Sequence[int] = (2, 2, 6, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_sizes: Sequence[int] = (7, 7, 14, 7),
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_checkpoint: bool = False,
        mbconv_expand_ratio: float = 4.0,
        local_conv_size: int = 3,
        # layer_lr_decay: float = 1.0,
        activation: type[nn.Module] = nn.GELU,
        mobile_sam: bool = False,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.mobile_sam = mobile_sam
        self.neck: Optional[nn.Module]
        if mobile_sam:
            # MobileSAM adjusts the stride to match the total stride of other ViT backbones
            # used in the original SAM (stride 16)
            strides = [2, 2, 1, 1]
            self.neck = nn.Sequential(
                nn.Conv2d(embed_dims[-1], 256, 1, bias=False),
                LayerNorm2d(256),
                nn.Conv2d(256, 256, 3, 1, 1, bias=False),
                LayerNorm2d(256),
            )
        else:
            strides = [2, 2, 2, 1]
            self.neck = None

        self.patch_embed = PatchEmbed(in_chans, embed_dims[0], activation)
        input_resolution = img_size // 4

        # NOTE: if we don't support training, this might be unimportant
        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # build layers
        n_layers = len(depths)
        layers = []
        for i_layer, (embed_dim, depth, num_heads_i, window_size, stride) in enumerate(
            zip(embed_dims, depths, num_heads, window_sizes, strides)
        ):
            out_dim = embed_dims[min(i_layer + 1, len(embed_dims) - 1)]
            downsample = (
                PatchMerging(input_resolution, embed_dim, out_dim, stride, activation)
                if (i_layer < n_layers - 1)
                else None
            )
            kwargs: dict[str, Any] = {
                "dim": embed_dim,
                "depth": depth,
                "drop_path": dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                "downsample": downsample,
                "use_checkpoint": use_checkpoint,
                "activation": activation,
            }
            layer: ConvLayer | BasicLayer
            if i_layer == 0:
                layer = ConvLayer(conv_expand_ratio=mbconv_expand_ratio, **kwargs)
            else:
                layer = BasicLayer(
                    input_resolution=input_resolution,
                    num_heads=num_heads_i,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    local_conv_size=local_conv_size,
                    **kwargs,
                )
            layers.append(layer)
            input_resolution //= stride
        self.layers = nn.Sequential(*layers)
        self.feat_size = input_resolution  # final feature map size

        # Classifier head
        # NOTE: this is redundant for MobileSAM, but we still need it
        # to load pre-trained weights with strict=True
        # TODO: enable strict=False, or host our own weights
        self.norm_head = nn.LayerNorm(embed_dims[-1])
        self.head = nn.Linear(embed_dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify images if ``mobile_sam=False``, produce feature maps if ``mobile_sam=True``.

        Args:
            x: images ``(B, C, H, W)`` with :math:`H = W =` ``img_size``. The strided convolutions before the
                first attention stage round up, so :math:`H` and :math:`W` from ``img_size - 7`` to ``img_size`` give
                the same token grid and run too.

        Raises:
            ValueError: if the input gives a token grid other than that of an ``img_size`` image.
        """
        x = self.patch_embed(x)
        x = self.layers(x)

        if self.mobile_sam:
            # MobileSAM
            x = x.unflatten(1, (self.feat_size, self.feat_size)).permute(0, 3, 1, 2)
            x = self.neck(x)
        else:
            # classification
            x = x.mean(1)
            x = self.head(self.norm_head(x))
        return x

    @staticmethod
    def from_config(variant: str, pretrained: bool | str = False, **kwargs: Any) -> TinyViT:
        """Create a TinyViT model from pre-defined variants.

        Returns the model in evaluation mode when ``pretrained`` loads the complete weights, classification head
        included, and in training mode otherwise (see :ref:`pretrained-models-conventions`).

        Args:
            variant: TinyViT variant. Possible values: ``'5m'``, ``'11m'``, ``'21m'``.
            pretrained: whether to use pre-trained weights. Possible values: ``False``, ``True``, ``'in22k'``,
                ``'in1k'``. For TinyViT-21M (``variant='21m'``), ``'in1k_384'``, ``'in1k_512'`` are also available;
                named, they build at the ``img_size`` you pass (224 by default), so pass ``img_size=384`` or ``512``
                to run them at their resolution.
            **kwargs: other keyword arguments that will be passed to :class:`TinyViT`. They override the variant's
                ``embed_dims``, ``depths``, ``num_heads``, ``window_sizes`` and ``drop_path_rate``.

        .. note::
            ``pretrained=True`` loads the ImageNet-1k checkpoint (``'in1k'``); for TinyViT-21M it loads ``'in1k_384'``
            when ``img_size`` is at least 384 and ``'in1k_512'`` when it is at least 512. For feature extraction or
            fine-tuning, the ImageNet-22k checkpoint (``'in22k'``) is preferred.

            ``img_size`` does not change the window sizes: they are the 224-px ``[7, 7, 14, 7]`` at every
            ``img_size``, except that the TinyViT-21M ``'in1k_384'`` and ``'in1k_512'`` checkpoints get the windows
            they were trained with, ``[12, 12, 24, 12]`` and ``[16, 16, 32, 16]``, and the stochastic depth rate
            they were fine-tuned with, ``drop_path_rate=0.1`` instead of TinyViT-21M's 0.2. A ``window_sizes`` or
            ``drop_path_rate`` argument overrides them. The checkpoint's attention biases are interpolated (bicubic)
            only when the window sizes differ from the checkpoint's. ``img_size`` must be a multiple of 32 (of 16 with
            ``mobile_sam=True``), and a checkpoint's accuracy is not preserved away from the resolution it was trained
            at: on the panda image of the :doc:`/models/tiny_vit` example, TinyViT-5M's probability of the right class
            drops from 0.37 at 224 px to 0.02 at ``img_size=256``.

            With ``pretrained`` and a ``num_classes`` other than the checkpoint's, the classification head is reset to
            zeros, and the model, a pretrained backbone to fine-tune, stays in training mode. The ``'in22k'``
            checkpoints have a 21841-class head: pass ``num_classes=21841`` to get the complete model in evaluation
            mode. With the default ``num_classes=1000`` the head is reset and the model stays in training mode, so call
            ``.eval()`` before extracting features.

        """
        KORNIA_CHECK(variant in ("5m", "11m", "21m"), "Only variant 5m, 11m, and 21m are supported")
        return {"5m": _tiny_vit_5m, "11m": _tiny_vit_11m, "21m": _tiny_vit_21m}[variant](pretrained, **kwargs)


# Module level, like every other weight registry in kornia, so the CI weights
# cache can enumerate it -- see tests/core/test_weights_prefetch.py.
urls: dict[str, dict[str, list[str]]] = {
    "5m": {
        "in22k": [
            hf_url("tiny_vit", "tiny_vit_5m_22k_distill.pth"),
            "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_5m_22k_distill.pth",
        ],
        "in1k": [
            hf_url("tiny_vit", "tiny_vit_5m_22kto1k_distill.pth"),
            "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_5m_22kto1k_distill.pth",
        ],
    },
    "11m": {
        "in22k": [
            hf_url("tiny_vit", "tiny_vit_11m_22k_distill.pth"),
            "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_11m_22k_distill.pth",
        ],
        "in1k": [
            hf_url("tiny_vit", "tiny_vit_11m_22kto1k_distill.pth"),
            "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_11m_22kto1k_distill.pth",
        ],
    },
    "21m": {
        "in22k": [
            hf_url("tiny_vit", "tiny_vit_21m_22k_distill.pth"),
            "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_21m_22k_distill.pth",
        ],
        "in1k": [
            hf_url("tiny_vit", "tiny_vit_21m_22kto1k_distill.pth"),
            "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_21m_22kto1k_distill.pth",
        ],
        "in1k_384": [
            hf_url("tiny_vit", "tiny_vit_21m_22kto1k_384_distill.pth"),
            (
                "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/"
                "tiny_vit_21m_22kto1k_384_distill.pth"
            ),
        ],
        "in1k_512": [
            hf_url("tiny_vit", "tiny_vit_21m_22kto1k_512_distill.pth"),
            (
                "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/"
                "tiny_vit_21m_22kto1k_512_distill.pth"
            ),
        ],
    },
}


def _load_pretrained(model: TinyViT, url: str | list[str]) -> TinyViT:
    model_state_dict = model.state_dict()
    state_dict = load_state_dict_from_url(url)

    # official checkpoint has "model" key
    if "model" in state_dict:
        state_dict = state_dict["model"]

    # https://github.com/microsoft/Cream/blob/8dc38822b99fff8c262c585a32a4f09ac504d693/TinyViT/utils.py#L163
    # bicubic interpolate attention biases
    ab_keys = [k for k in state_dict if "attention_biases" in k]
    for k in ab_keys:
        n_heads1, L1 = state_dict[k].shape
        n_heads2, L2 = model_state_dict[k].shape
        KORNIA_CHECK_SAME_SIZE(
            state_dict[k], model_state_dict[k], msg=f"Fail to load {k}: the checkpoint has a different number of heads."
        )

        if L1 != L2:
            S1 = int(L1**0.5)
            S2 = int(L2**0.5)
            attention_biases = state_dict[k].view(1, n_heads1, S1, S1)
            attention_biases = F.interpolate(attention_biases, size=(S2, S2), mode="bicubic")
            state_dict[k] = attention_biases.view(n_heads2, L2)

    head_loaded = state_dict["head.weight"].shape[0] == model.head.out_features
    if not head_loaded:
        msg = "Number of classes does not match pre-trained checkpoint's. Resetting classification head to zeros"
        warnings.warn(msg, stacklevel=1)
        state_dict["head.weight"] = torch.zeros_like(model.head.weight)
        state_dict["head.bias"] = torch.zeros_like(model.head.bias)

    model.load_state_dict(state_dict)
    # Complete weights are returned in evaluation mode. A reset head leaves a pretrained backbone to fine-tune, which
    # stays in training mode.
    if head_loaded:
        model.eval()
    return model


def _tiny_vit_5m(pretrained: bool | str = False, **kwargs: Any) -> TinyViT:
    kwargs.setdefault("embed_dims", [64, 128, 160, 320])
    kwargs.setdefault("depths", [2, 2, 6, 2])
    kwargs.setdefault("num_heads", [2, 4, 5, 10])
    kwargs.setdefault("window_sizes", [7, 7, 14, 7])
    kwargs.setdefault("drop_path_rate", 0.0)
    model = TinyViT(**kwargs)

    if pretrained:
        if pretrained is True:
            pretrained = "in1k"

        url = urls["5m"][pretrained]
        model = _load_pretrained(model, url)

    return model


def _tiny_vit_11m(pretrained: bool | str = False, **kwargs: Any) -> TinyViT:
    kwargs.setdefault("embed_dims", [64, 128, 256, 448])
    kwargs.setdefault("depths", [2, 2, 6, 2])
    kwargs.setdefault("num_heads", [2, 4, 8, 14])
    kwargs.setdefault("window_sizes", [7, 7, 14, 7])
    kwargs.setdefault("drop_path_rate", 0.1)
    model = TinyViT(**kwargs)

    if pretrained:
        if pretrained is True:
            pretrained = "in1k"

        url = urls["11m"][pretrained]
        model = _load_pretrained(model, url)

    return model


# The window sizes the TinyViT-21M 384 and 512 checkpoints were trained with (Cream ``tiny_vit_21m_384`` and
# ``tiny_vit_21m_512``), which also set drop_path_rate 0.1; the other 21M checkpoints use the 224-px windows
# (7, 7, 14, 7) and 0.2, as Cream ``tiny_vit_21m_224`` does.
_TINY_VIT_21M_WINDOW_SIZES = {"in1k_384": (12, 12, 24, 12), "in1k_512": (16, 16, 32, 16)}


def _tiny_vit_21m(pretrained: bool | str = False, **kwargs: Any) -> TinyViT:
    # The checkpoint is resolved before the model is built, which takes that checkpoint's window sizes.
    if pretrained is True:
        img_size = kwargs.get("img_size", 224)
        pretrained = "in1k_512" if img_size >= 512 else "in1k_384" if img_size >= 384 else "in1k"
    window_sizes = (7, 7, 14, 7)
    drop_path_rate = 0.2
    if isinstance(pretrained, str) and pretrained in _TINY_VIT_21M_WINDOW_SIZES:
        window_sizes = _TINY_VIT_21M_WINDOW_SIZES[pretrained]
        drop_path_rate = 0.1

    kwargs.setdefault("embed_dims", [96, 192, 384, 576])
    kwargs.setdefault("depths", [2, 2, 6, 2])
    kwargs.setdefault("num_heads", [3, 6, 12, 18])
    kwargs.setdefault("window_sizes", list(window_sizes))
    kwargs.setdefault("drop_path_rate", drop_path_rate)
    model = TinyViT(**kwargs)

    if pretrained:
        url = urls["21m"][pretrained]
        model = _load_pretrained(model, url)

    return model

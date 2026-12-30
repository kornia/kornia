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

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from kornia.augmentation import random_generator as rg
from kornia.augmentation._2d.geometric.base import GeometricAugmentationBase2D
from kornia.augmentation.base import _mixed_gate_shape_error
from kornia.augmentation.utils.helpers import _constant_tensor, _pad_with_fill
from kornia.constants import Resample
from kornia.core.utils import _samples_half_in_float32, _to_device_nonblocking, is_compiling, is_exporting
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints
from kornia.geometry.transform import crop_by_indices, crop_by_transform_mat
from kornia.geometry.transform._crop import _compiled_slice_resize
from kornia.geometry.transform.crop2d import _crop_translation


def _remove_padding(
    input: torch.Tensor, padding: List[int], fill: Union[float, Sequence[float], torch.Tensor], padding_mode: str
) -> torch.Tensor:
    """Undo ``precrop_padding`` with its ``[left, right, top, bottom]`` padding.

    A border the forward call added is sliced off, which needs no fill: an image's per-channel ``fill`` does not
    fit a one-channel mask. A negative entry cropped the input, and that border is padded back as the forward call
    pads; a per-channel ``fill`` that does not match the channels (a mask) pads it with zeros.
    """
    left, right, top, bottom = (max(side, 0) for side in padding)
    output = input[..., top : input.shape[-2] - bottom, left : input.shape[-1] - right]
    regrow = [max(-side, 0) for side in padding]
    if any(regrow):
        if not isinstance(fill, (int, float)) and torch.as_tensor(fill).numel() != output.shape[1]:
            fill = 0.0
        output = _pad_with_fill(output, regrow, fill, padding_mode)
    return output


class RandomCrop(GeometricAugmentationBase2D):
    r"""Crop random image patches to a requested size, applied to a batch with probability ``p`` (default 1.0).

    ``output = RandomCrop(size, ...)(input)`` chooses crop positions in images of shape ``(B, C, H, W)`` and returns
    patches of ``size``. Use :class:`RandomResizedCrop` to resize the sampled patch.

    Args:
        size: Desired output size (out_h, out_w) of the crop.
            Must be Tuple[int, int], then out_h = size[0], out_w = size[1].
        padding: Optional padding on each border
            of the image. Default is None, i.e no padding. If a sequence of length
            4 is provided, it is used to F.pad left, top, right, bottom borders
            respectively. If a sequence of length 2 is provided, it is used to
            F.pad left/right, top/bottom borders, respectively.
        pad_if_needed: It will F.pad the image if smaller than the
            desired size to avoid raising an exception. Since cropping is done
            after padding, the padding seems to be done at a random offset.
        fill: Pixel fill value for constant fill. Default is 0. A sequence gives one value per channel,
            so it must be as long as the input's channel dimension. This value is only used when the
            padding_mode is constant, and a sequence requires it.
        padding_mode: Type of padding. Should be: constant, reflect, replicate.
        resample: the interpolation mode.
        same_on_batch: apply the same transformation across the batch.
        align_corners: interpolation flag.
        p: probability of applying the transformation for the whole batch.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
                 to the batch form (False).
        cropping_mode: The used algorithm to crop. ``slice`` will use advanced slicing to extract the torch.Tensor based
                       on the sampled indices. ``resample`` will use `warp_affine` using the affine transformation
                       to extract and resize at once. Use `slice` for efficiency, or `resample` for proper
                       differentiability.

    Shape:
        - Input: ``(C, H, W)`` or ``(B, C, H, W)``, Optional: ``(B, 3, 3)``
        - Output: ``(B, C, out_h, out_w)``

    Note:
        Input torch.Tensor must be float and normalized into [0, 1] for the best differentiability support.
        Additionally, this function accepts another transformation torch.Tensor (``(B, 3, 3)``), then the
        applied transformation will be merged int to the input transformation torch.Tensor and returned.

    Convention:
        See :class:`~kornia.augmentation.GeometricAugmentationBase2D` for coordinates, defaults and inverse.
        ``size`` is an ``(height, width)`` tuple; a bare integer raises, unlike :class:`CenterCrop`
        (`#4417 <https://github.com/kornia/kornia/issues/4417>`_). ``p`` selects or skips the whole batch
        together; a skipped batch is returned unchanged and unpadded. ``transform_matrix`` maps original input
        coordinates to the crop, including the translation from ``padding`` or ``pad_if_needed``.

        Explicit ``padding`` is applied before sampling, in ``(left, top, right, bottom)`` order after its scalar
        or two-value shorthand is expanded. ``pad_if_needed=True`` pads each side by the maximum of that padding
        and the crop-minus-input size on its axis, so asymmetric explicit padding can stay asymmetric. In
        :class:`~kornia.augmentation.container.AugmentationSequential`, a per-channel ``fill`` pads only the image
        and the mask is padded with zero unless ``extra_args[DataKey.MASK]`` sets its ``fill``; a scalar ``fill``
        applies to both.

        With ``pad_if_needed=False``, a ``size`` larger than the canvas after explicit ``padding`` raises
        ``ValueError`` on either axis, whether or not the batch is selected; it used to return an upscale of the
        input. A crop that fits once padded is unaffected. Replayed ``params`` whose ``src`` box exceeds the canvas
        are not checked: slice mode resizes the available slice and scales only the matrix axes along which the box
        exceeds the canvas, on the resize's half-pixel grid, ``x' = (x + 0.5) * W_out / W_in - 0.5`` along a
        stretched axis (likewise for ``y``), and resample mode uses a warp that rescales both matrix axes and can
        blend in zero padding.

        Slice mode uses :func:`~kornia.geometry.transform.crop_by_indices` with its own defaults and ignores this
        class's ``resample`` and ``align_corners``. Resample mode uses the configured interpolation and
        ``align_corners`` and maps constant, replicate and reflect pre-padding to zero, border and reflection
        sampler padding. Both modes support ``inverse()``, for images, masks, boxes and keypoints: it warps with
        the inverse of the mode's ``transform_matrix``, removes the pre-crop padding, and cannot restore cropped or
        interpolated content.
        For an empty batch, ``forward_input_shape`` records the original, unpadded canvas for inverse replay.

    Note:
        Compiled slice-mode interpolation matches eager execution to floating-point tolerance,
        not bitwise. Eager execution retains native slicing and resizing for performance;
        the tensorized compiled path avoids recompilation as crop coordinates change.

    .. image:: _static/img/RandomCrop.png

    See Also:
        - :class:`CenterCrop`: extracts the deterministic centered patch.
        - :class:`RandomResizedCrop`: samples a crop and resizes it to the requested output size.
        - :class:`RandomCrop3D`: samples a fixed-size subvolume.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> inputs = torch.arange(1*1*3*3.).view(1, 1, 3, 3)
        >>> aug = RandomCrop((2, 2), p=1., cropping_mode="resample")
        >>> out = aug(inputs)
        >>> out
        tensor([[[[3., 4.],
                  [6., 7.]]]])
        >>> aug.inverse(out, padding_mode="replicate")
        tensor([[[[3., 4., 4.],
                  [3., 4., 4.],
                  [6., 7., 7.]]]])

    To apply the exact augmenation again, you may take the advantage of the previous parameter state:
        >>> input = torch.randn(1, 3, 32, 32)
        >>> aug = RandomCrop((2, 2), p=1., cropping_mode="resample")
        >>> (aug(input) == aug(input, params=aug._params)).all()
        tensor(True)

    """

    def __init__(
        self,
        size: Tuple[int, int],
        padding: Optional[Union[int, Tuple[int, int], Tuple[int, int, int, int]]] = None,
        pad_if_needed: Optional[bool] = False,
        fill: Union[float, Sequence[float]] = 0,
        padding_mode: str = "constant",
        resample: Union[str, int, Resample] = Resample.BILINEAR.name,
        same_on_batch: bool = False,
        align_corners: bool = True,
        p: float = 1.0,
        keepdim: bool = False,
        cropping_mode: str = "slice",
    ) -> None:
        # Since PyTorch does not support ragged torch.Tensor. So cropping function happens batch-wisely.
        super().__init__(p=1.0, same_on_batch=same_on_batch, p_batch=p, keepdim=keepdim)
        self._param_generator = rg.CropGenerator(size)
        self.flags = {
            "size": size,
            "padding": padding,
            "pad_if_needed": pad_if_needed,
            "fill": fill,
            "padding_mode": padding_mode,
            "resample": Resample.get(resample),
            "align_corners": align_corners,
            "cropping_mode": cropping_mode,
        }

    def compute_padding(self, shape: Tuple[int, ...], flags: Optional[Dict[str, Any]] = None) -> List[int]:
        flags = self.flags if flags is None else flags
        if len(shape) != 4:
            raise AssertionError(f"Expected BCHW. Got {shape}.")
        padding = [0, 0, 0, 0]  # left, right, top, bottom
        if flags["padding"] is not None:
            if isinstance(flags["padding"], int):
                padding = [flags["padding"]] * 4
            elif isinstance(flags["padding"], tuple) and len(flags["padding"]) == 2:
                padding = [flags["padding"][0], flags["padding"][0], flags["padding"][1], flags["padding"][1]]
            elif isinstance(flags["padding"], tuple) and len(flags["padding"]) == 4:
                padding = [flags["padding"][0], flags["padding"][2], flags["padding"][1], flags["padding"][3]]
            else:
                raise RuntimeError(f"Expect `padding` to be a scalar, or length 2/4 list. Got {flags['padding']}.")

        if flags["pad_if_needed"]:
            needed_padding: Tuple[int, int] = (flags["size"][0] - shape[-2], flags["size"][1] - shape[-1])  # HW
            # If crop width is larger than input width F.pad equally left and right
            if needed_padding[1] > 0:
                # Only use the extra padding if actually needed after possible fixed padding
                padding[0] = max(needed_padding[1], padding[0])
                padding[1] = max(needed_padding[1], padding[1])
            # If crop height is larger than input height F.pad equally top and bottom
            if needed_padding[0] > 0:
                # Only use the extra padding if actually needed after possible fixed padding
                padding[2] = max(needed_padding[0], padding[2])
                padding[3] = max(needed_padding[0], padding[3])
        return padding

    def precrop_padding(
        self, input: torch.Tensor, padding: Optional[List[int]] = None, flags: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        flags = self.flags if flags is None else flags
        if padding is None:
            padding = self.compute_padding(input.shape)

        if any(padding):
            input = _pad_with_fill(input, padding, flags["fill"], flags["padding_mode"])

        return input

    def _padding_offset(self, input: torch.Tensor, params: Dict[str, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        padding = params.get("padding_size")
        if is_exporting() or not isinstance(padding, torch.Tensor):
            # Recompute the canvas from the module flags, as ``precrop_padding`` does for the pixels.
            padding = _constant_tensor(tuple(self.compute_padding(tuple(input.shape))), dtype=torch.long)[None]
        # Integer padding can sit past what a half dtype holds (257 in bfloat16). Convert it to the crop
        # matrix dtype, which stays float32 on a half image.
        return _to_device_nonblocking(padding[:, ::2], input.device, dtype)

    def compute_transformation(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any]
    ) -> torch.Tensor:
        # The crop is built on the CPU when the parameters are there and copied to the input's device once: on MPS
        # each of its small operations costs a kernel launch, 1.0 ms in all at any batch size against 0.16 ms (#4531).
        transform = _to_device_nonblocking(self._compute_crop_transformation(input, params, flags), input.device)
        # Column vectors: M = crop @ padding, including the existing oversized-crop scale. The padding term stays on
        # the input's device, where ``apply_transform`` removes it again. Autocast would round a float32 product of
        # 257 to 256, so both products stay in the matrix dtype.
        offset = self._padding_offset(input, params, transform.dtype)
        device_type = "cpu" if transform.device.type == "meta" else transform.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            transform[:, :2, 2] += (transform[:, :2, :2] @ offset[..., None]).squeeze(-1)
        return transform

    def _compute_crop_transformation(
        self, input: torch.Tensor, params: Dict[str, torch.Tensor], flags: Dict[str, Any]
    ) -> torch.Tensor:
        if flags["cropping_mode"] in ("resample", "slice"):
            # Parameters on another device, such as a replay of MPS parameters on a float64 CPU input, are moved to
            # the input's device as before.
            device = params["src"].device if params["src"].device.type == "cpu" else input.device
            # Half corners cannot hold a start past 256 (bfloat16) or 2048 (float16), so the matrix stays float32.
            coord_dtype = torch.promote_types(input.dtype, torch.float32)
            src = _to_device_nonblocking(params["src"], device, coord_dtype)
            dst = _to_device_nonblocking(params["dst"], device, coord_dtype)
            transform = _crop_translation(src, dst)

            # Scale against the canvas represented by the effective replay parameters.
            # During export, retain the static-shape path rather than reading padding_size back to host.
            padding_size = params.get("padding_size")
            if is_exporting() or not isinstance(padding_size, torch.Tensor):
                h, w = input.shape[-2:]
                padding = self.compute_padding(tuple(input.shape))
                h += padding[2] + padding[3]
                w += padding[0] + padding[1]
                h_out, w_out = flags["size"]
                if flags["cropping_mode"] == "slice":
                    # The slice resize of an oversized axis is on the half-pixel grid: x' = (x + 0.5) * scale - 0.5.
                    if w_out > w:
                        transform[:, 0, 0] *= w_out / w
                        transform[:, 0, 2] += (w_out / w - 1) / 2
                    if h_out > h:
                        transform[:, 1, 1] *= h_out / h
                        transform[:, 1, 2] += (h_out / h - 1) / 2
                elif h_out > h or w_out > w:
                    transform[:, 0, 0] *= w_out / w
                    transform[:, 1, 1] *= h_out / h
                return transform

            padding_size = _to_device_nonblocking(padding_size, device)
            canvas = params.get("forward_input_shape")
            if isinstance(canvas, torch.Tensor) and input.shape[0] > 0:
                # The recorded padded canvas: an inverse passes the crop output as ``input``, and its shape would
                # lose the scale of an oversized crop. A forward call records the canvas it is given, so it agrees.
                canvas = _to_device_nonblocking(canvas, device)
                padded_h = canvas[-2].expand(input.shape[0])
                padded_w = canvas[-1].expand(input.shape[0])
            else:
                padded_h = input.shape[-2] + padding_size[:, 2] + padding_size[:, 3]
                padded_w = input.shape[-1] + padding_size[:, 0] + padding_size[:, 1]
            h_out, w_out = flags["size"]
            needs_scale = (h_out > padded_h) | (w_out > padded_w)
            scale_w = torch.where(
                (w_out > padded_w) if flags["cropping_mode"] == "slice" else needs_scale,
                torch.full_like(padded_w, w_out, dtype=transform.dtype) / padded_w.to(dtype=transform.dtype),
                torch.ones_like(padded_w, dtype=transform.dtype),
            )
            scale_h = torch.where(
                (h_out > padded_h) if flags["cropping_mode"] == "slice" else needs_scale,
                torch.full_like(padded_h, h_out, dtype=transform.dtype) / padded_h.to(dtype=transform.dtype),
                torch.ones_like(padded_h, dtype=transform.dtype),
            )
            transform[:, 0, 0] *= scale_w
            transform[:, 1, 1] *= scale_h
            if flags["cropping_mode"] == "slice":
                transform[:, 0, 2] += (scale_w - 1) / 2
                transform[:, 1, 2] += (scale_h - 1) / 2

            return transform
        raise NotImplementedError(f"Not supported type: {flags['cropping_mode']}.")

    def apply_transform_keypoint(
        self,
        input: Keypoints,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Keypoints:
        """Transform original keypoints without modifying the skipped branch."""
        input = input.clone()
        return super().apply_transform_keypoint(input=input, params=params, flags=flags, transform=transform)

    def apply_transform_box(
        self,
        input: Boxes,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> Boxes:
        """Transform original boxes without modifying the skipped branch."""
        input = input.clone()
        return super().apply_transform_box(input=input, params=params, flags=flags, transform=transform)

    def apply_transform(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        padding_size: Optional[List[int]] = None
        if is_exporting() or is_compiling():
            # ``padding_size`` is a function of the input shape (see ``forward_parameters``), so let
            # ``precrop_padding`` recompute it from the static shape instead of reading the tensor back.
            padding_size = None
        elif "padding_size" in params and isinstance(params["padding_size"], torch.Tensor):
            padding_size = params["padding_size"].unique(dim=0).cpu().squeeze().tolist()
        if flags["cropping_mode"] == "resample" and isinstance(transform, torch.Tensor):
            # Pixels are padded below; sample with the padded-canvas crop matrix.
            offset = self._padding_offset(input, params, transform.dtype)
            if not (self.p == 1.0 and self.p_batch == 1.0):
                # Only selected matrices include padding. Keep skipped rows as identity.
                applied = _to_device_nonblocking(
                    torch.atleast_1d(params["batch_prob"] > 0.5), offset.device, offset.dtype
                )
                applied = applied if applied.shape[0] == transform.shape[0] else applied.any()
                offset = offset * applied.reshape(-1, 1)
            transform = transform.clone()
            device_type = "cpu" if transform.device.type == "meta" else transform.device.type
            with torch.autocast(device_type=device_type, enabled=False):
                transform[:, :2, 2] -= (transform[:, :2, :2] @ offset[..., None]).squeeze(-1)
        input = self.precrop_padding(input, padding_size, flags)

        flags = self.flags if flags is None else flags
        if flags["cropping_mode"] == "resample":  # uses bilinear interpolation to crop
            if not isinstance(transform, torch.Tensor):
                raise TypeError(f"Expected the `transform` be a torch.Tensor. Got {type(transform)}.")
            # Fit the arg to F.F.pad
            if flags["padding_mode"] == "constant":
                padding_mode = "zeros"
            elif flags["padding_mode"] == "replicate":
                padding_mode = "border"
            elif flags["padding_mode"] == "reflect":
                padding_mode = "reflection"
            else:
                padding_mode = flags["padding_mode"]

            # crop_by_transform_mat casts the matrix to the image dtype, which would round the float32 crop again.
            out_dtype = input.dtype
            if _samples_half_in_float32(input):
                input = input.float()
            return crop_by_transform_mat(
                input,
                transform[:, :2, :],
                flags["size"],
                mode=flags["resample"].name.lower(),
                padding_mode=padding_mode,
                align_corners=flags["align_corners"],
            ).to(out_dtype)
        if flags["cropping_mode"] == "slice":  # uses advanced slicing to crop
            if is_compiling():
                return _compiled_slice_resize(input, params["src"], flags["size"], "bilinear", None)
            return crop_by_indices(input, params["src"], flags["size"])
        raise NotImplementedError(f"Not supported type: {flags['cropping_mode']}.")

    def inverse_transform(
        self,
        input: torch.Tensor,
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
        size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if size is None:
            raise RuntimeError("`size` has to be a tuple. Got None.")
        if not isinstance(transform, torch.Tensor):
            raise TypeError(f"Expected the `transform` be a torch.Tensor. Got {type(transform)}.")
        # Fit the arg to F.F.pad
        if flags["padding_mode"] == "constant":
            padding_mode = "zeros"
        elif flags["padding_mode"] == "replicate":
            padding_mode = "border"
        elif flags["padding_mode"] == "reflect":
            padding_mode = "reflection"
        else:
            padding_mode = flags["padding_mode"]
        out_dtype = input.dtype
        if _samples_half_in_float32(input):
            input = input.float()
        return crop_by_transform_mat(
            input,
            transform[:, :2, :],
            size,
            flags["resample"].name.lower(),
            padding_mode=padding_mode,
            align_corners=flags["align_corners"],
        ).to(out_dtype)

    def inverse_inputs(
        self,
        input: torch.Tensor,
        params: Dict[str, torch.Tensor],
        flags: Dict[str, Any],
        transform: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if isinstance(transform, torch.Tensor):
            # The inverse matrix returns original coordinates. The image inverse still renders
            # onto forward_input_shape (the padded canvas), then removes its border below.
            transform = transform.clone()
            transform[:, :2, 2] += _to_device_nonblocking(
                params["padding_size"][:, ::2], transform.device, transform.dtype
            )
        to_apply = self._gate(params)
        if not to_apply.any():
            return super().inverse_inputs(input, params, flags, transform, **kwargs)
        padding_size = params["padding_size"].unique(dim=0).cpu().squeeze().tolist()
        if to_apply.all():
            out = super().inverse_inputs(input, params, flags, transform, **kwargs)
            return _remove_padding(out, padding_size, flags["fill"], flags["padding_mode"])
        # A mixed gate: the applied rows come back at the unpadded input size, so invert and unpad them on
        # their own, and judge the shape change the caller sees, not the padded canvas.
        in_tensor = self.transform_tensor(input)
        canvas = params["forward_input_shape"].tolist()
        unpadded = (canvas[-2] - padding_size[2] - padding_size[3], canvas[-1] - padding_size[0] - padding_size[1])
        if tuple(in_tensor.shape[-2:]) != unpadded:
            raise _mixed_gate_shape_error(in_tensor.shape[1:], (*in_tensor.shape[1:-2], *unpadded), inverse=True)
        applied_params = dict(params)
        applied_params["batch_prob"] = params["batch_prob"][to_apply]
        applied_transform = transform[to_apply] if isinstance(transform, torch.Tensor) else transform
        out = super().inverse_inputs(in_tensor[to_apply], applied_params, flags, applied_transform, **kwargs)
        output = in_tensor.clone()
        output[to_apply] = _remove_padding(out, padding_size, flags["fill"], flags["padding_mode"])
        return output

    # Override parameters for precrop
    def forward_parameters(self, batch_shape: Tuple[int, ...]) -> Dict[str, torch.Tensor]:
        input_pad = self.compute_padding(batch_shape)
        batch_shape_new = torch.Size(
            (
                *batch_shape[:2],
                batch_shape[2] + input_pad[2] + input_pad[3],  # original height + top + bottom padding
                batch_shape[3] + input_pad[0] + input_pad[1],  # original width + left + right padding
            )
        )
        size = self.flags["size"]
        # A malformed ``size`` is left to the crop generator, whose message names the argument. With
        # ``pad_if_needed=True``, negative explicit padding can still leave the canvas short of ``size``; that case
        # keeps its resize, as before.
        if (
            not self.flags["pad_if_needed"]
            and isinstance(size, (tuple, list))
            and len(size) == 2
            and (size[0] > batch_shape_new[2] or size[1] > batch_shape_new[3])
        ):
            # A crop box past the canvas would be resampled into an upscale of the whole input.
            raise ValueError(
                f"RandomCrop size {tuple(size)} is larger than the input "
                f"{tuple(batch_shape[2:4])} (padded canvas {tuple(batch_shape_new[2:4])}) with "
                "pad_if_needed=False. Pass pad_if_needed=True to pad the input up to the crop size, "
                "or crop to a smaller size."
            )
        padding_size = _constant_tensor(tuple(input_pad), dtype=torch.long).expand(batch_shape[0], -1)
        # An empty batch has no padding rows and no pixels to pad. Keep its original canvas for inverse replay.
        _params = super().forward_parameters(batch_shape if batch_shape[0] == 0 else batch_shape_new)
        _params.update({"padding_size": padding_size})
        return _params

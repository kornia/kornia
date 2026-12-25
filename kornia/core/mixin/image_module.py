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

import datetime
import inspect
import math
import os
import sys
from functools import wraps
from pathlib import Path
from typing import Any, Callable, List, Literal, Optional, Tuple, Union

import torch

from kornia.core.external import PILImage as Image
from kornia.core.external import _require_numpy
from kornia.core.external import numpy as np
from kornia.core.utils import is_exporting


def _is_numpy_array(arg: Any) -> bool:
    # Look NumPy up instead of importing it through the lazy loader: an array can exist only once NumPy is
    # imported, and an import inside a compiled ``forward`` is a graph break (``importlib.import_module``).
    # A concurrent import may have registered the module without defining ndarray yet.
    ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
    return ndarray is not None and isinstance(arg, ndarray)


def _is_pil_image(arg: Any) -> bool:
    # A PIL image exists only once PIL is imported: look the module up instead of importing it through the lazy
    # loader, which on an install without the "image" extra raises, asks or installs Pillow for an input that cannot
    # be a PIL image.
    pil_module = sys.modules.get("PIL.Image")
    return pil_module is not None and isinstance(arg, pil_module.Image)


def _image_to_float(image: torch.Tensor) -> torch.Tensor:
    """Convert an image tensor to floating point, scaling an integer image by the maximum of its dtype.

    A ``uint8`` image is divided by 255, a ``uint16`` one by 65535, and so on; a ``bool`` image becomes 0 and 1; a
    floating image is returned unchanged, since it is taken to be in ``[0, 1]`` already. Integer and ``bool`` images
    become the default floating dtype. A signed integer image maps to ``[iinfo.min / iinfo.max, 1]``: negative values
    stay negative, and the minimum lands just below -1 (``int8`` -128 gives -128 / 127). The division runs in float32
    when the default dtype is narrower, so a ``float16`` default still maps the ``uint16`` maximum 65535, which is
    above the largest finite ``float16`` (65504), to 1 rather than ``inf``.
    """
    if image.is_floating_point():
        return image
    default_dtype = torch.get_default_dtype()
    if image.dtype == torch.bool:
        return image.to(default_dtype)
    working_dtype = torch.promote_types(default_dtype, torch.float32)
    return (image.to(working_dtype) / float(torch.iinfo(image.dtype).max)).to(default_dtype)


def _array_to_float_image(array: Any) -> torch.Tensor:
    """Convert a channels-last NumPy image to a channels-first tensor scaled by :func:`_image_to_float`."""
    from kornia.image.utils import image_to_tensor  # pylint: disable=C0415

    if not array.dtype.isnative:  # torch.from_numpy rejects big-endian data, such as PIL's "I;16B" mode
        array = array.astype(array.dtype.newbyteorder("="))
    return _image_to_float(image_to_tensor(array))


# Non-``uint8`` dtypes PIL stores as a one-channel image (modes "1", "I;16" and "I"); ``uint8`` takes 1 to 4 channels.
_PIL_ONE_CHANNEL_DTYPES = (torch.bool, torch.int8, torch.int16, torch.uint16, torch.int32, torch.uint32)


def _rebuild_container(source: Any, items: List[Any]) -> Any:
    """Rebuild a tuple or list output from converted elements.

    A namedtuple takes its elements as separate arguments, so a plain ``type(source)(items)``
    call would raise a ``TypeError`` for want of one argument per field: it is rebuilt with its
    field-aware ``_make``. A plain tuple or list takes an iterable.
    """
    if hasattr(type(source), "_make"):
        return type(source)._make(items)
    return type(source)(items)


def _to_uint8_image(image: torch.Tensor) -> torch.Tensor:
    """Convert a floating image in ``[0, 1]`` to ``uint8`` for display or an 8-bit file.

    Values are clamped to ``[0, 1]``, scaled by 255 and rounded, so an image that overshoots the range saturates
    instead of wrapping modulo 256 (1.1 would otherwise become 24, black where it should be white), and a negative
    value becomes 0 on every torch version. A half-precision image is scaled in float32, so the product is not rounded
    to the half dtype before ``round`` (``float16`` 0.0058823 is 1.49998 / 255 and gives 1, not 2). Non-floating
    images pass through untouched, so a ``uint8`` or ``uint16`` image keeps its values.
    """
    if not image.is_floating_point():
        return image
    working_dtype = torch.promote_types(image.dtype, torch.float32)
    return (image.detach().to(working_dtype).clamp(0.0, 1.0) * 255).round().to(torch.uint8)


class ImageModuleMixIn:
    """Convert image inputs and outputs between tensors, NumPy and PIL, and show or save outputs.

    ``wrapped = obj.convert_input_output(output_type="numpy")(func)`` returns a function that converts the arguments of
    ``func`` with :meth:`to_tensor`, calls it, and converts its output with :meth:`to_numpy` (``"numpy"``) or
    :meth:`to_pil` (``"pil"``), or returns it as is (``"pt"``). :class:`ImageModule` and :class:`ImageSequential` apply
    the same conversions in their call and keep the last output for :meth:`show` and :meth:`save`. File paths,
    :meth:`save` and :meth:`to_numpy` need NumPy (``kornia[io]``). PIL images, :meth:`to_pil` and :meth:`show`
    need both NumPy and Pillow (``kornia[image]``).

    Convention:
        - Non-tensor inputs convert as :meth:`to_tensor` describes; a tensor passes through unchanged.
        - ``output_type="numpy"`` returns channels-last arrays with the values of the output tensor, so a floating
          output fed back in converts to a tensor with the same values and layout. The array is detached and on the
          CPU, and a ``bfloat16`` output becomes ``float32``. The round trip therefore drops the gradient history and,
          outside a module that moves its inputs to its own device and dtype, an accelerator device or ``bfloat16``.
        - ``output_type="pil"``, :meth:`show` and :meth:`save` clamp a floating image to :math:`[0, 1]` and round it
          to 8 bits on the CPU, and pass a ``uint8`` image through with its values.

    See Also:
        - :class:`ImageModule`: the ``nn.Module`` base class built on this mixin.
        - :class:`ImageSequential`: the ``nn.Sequential`` built on this mixin.

    """

    _output_image: Any

    def convert_input_output(
        self,
        input_names_to_handle: Optional[List[Any]] = None,
        output_type: Literal["pt", "numpy", "pil"] = "pt",
        *,
        cache_output: bool = False,
    ) -> Callable[[Any], Any]:
        """Convert input and output types for a function.

        Args:
            input_names_to_handle: List of parameter names to convert. Module calls use the ``forward``
                signature; a variadic parameter name selects all its values.
                If None, convert every tensor, NumPy array and PIL image argument, and load a string as an image
                path only if it is the first positional argument.
            output_type: Desired output type ('pt', 'numpy', or 'pil').
            cache_output: Cache detached tensor outputs before converting their type, for visualization helpers.

        Returns:
            Callable: Decorated function with converted input and output types.

        """
        # Validate output_type at the start
        self._check_output_type(output_type)

        def decorator(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
            @wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Union[Any, List[Any]]:
                tensor_outputs = self._call_converted(func, args, kwargs, input_names_to_handle, "pt")
                if cache_output:
                    self._store_output_image(self._convert_output(tensor_outputs, "pt"), "pt")
                return self._convert_output(tensor_outputs, output_type)

            return wrapper

        return decorator

    def _call_converted(
        self,
        func: Callable[[Any], Any],
        args: Tuple[Any, ...],
        kwargs: dict[str, Any],
        input_names_to_handle: Optional[List[Any]],
        output_type: Literal["pt", "numpy", "pil"],
        *,
        signature_source: Optional[Callable[..., Any]] = None,
    ) -> Union[Any, List[Any]]:
        if input_names_to_handle is None:
            args = tuple(
                self.to_tensor(arg) if (i == 0 or not isinstance(arg, str)) and self._is_valid_arg(arg) else arg
                for i, arg in enumerate(args)
            )
            kwargs = {
                k: self.to_tensor(v) if not isinstance(v, str) and self._is_valid_arg(v) else v
                for k, v in kwargs.items()
            }
        else:
            signature = inspect.signature(func if signature_source is None else signature_source)
            try:
                bound = signature.bind(*args, **kwargs)
            except TypeError:
                # the arguments do not fit the signature: let the call raise its own error, which names the function
                return func(*args, **kwargs)
            for name, value in bound.arguments.items():
                kind = signature.parameters[name].kind
                if kind == inspect.Parameter.VAR_KEYWORD:
                    bound.arguments[name] = {
                        key: self.to_tensor(item)
                        if name in input_names_to_handle or key in input_names_to_handle
                        else item
                        for key, item in value.items()
                    }
                elif name in input_names_to_handle:
                    if kind == inspect.Parameter.VAR_POSITIONAL:
                        bound.arguments[name] = tuple(self.to_tensor(item) for item in value)
                    else:
                        bound.arguments[name] = self.to_tensor(value)
            # pass the converted values the way the caller did, positional or keyword, so hooks registered with
            # ``with_kwargs=True`` see the same split as without ``input_names_to_handle``
            var_keyword = next(
                (p.name for p in signature.parameters.values() if p.kind == inspect.Parameter.VAR_KEYWORD), None
            )
            named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            converted_kwargs: dict[str, Any] = {}
            for key in kwargs:
                if key in signature.parameters and signature.parameters[key].kind in named:
                    converted_kwargs[key] = bound.arguments[key]
                else:
                    converted_kwargs[key] = bound.arguments[var_keyword][key]
            args, kwargs = bound.args[: len(args)], converted_kwargs

        return func(*args, **kwargs)

    @staticmethod
    def _check_output_type(output_type: str) -> None:
        if output_type not in ("pt", "numpy", "pil"):
            raise ValueError(f"Invalid output_type '{output_type}'. Must be one of 'pt', 'numpy', or 'pil'.")

    def _convert_output(self, tensor_outputs: Any, output_type: str) -> Any:
        """Convert a forward output to ``output_type`` the way :meth:`convert_input_output` does.

        A tuple or a list is converted element by element and keeps its container type, so a
        one-element tuple stays a tuple. An output that is not a tensor, a tuple or a list (a dict,
        ``None``, a Python scalar) is returned as is: the mixin's contract covers a single image
        tensor, so there is nothing to convert (#5210).

        Args:
            tensor_outputs: The forward output: a tensor, or a tuple or list whose elements are
                converted one by one.
            output_type: Desired output type ('pt', 'numpy', or 'pil').

        Returns:
            The converted output, or a container of converted outputs of the same type.

        """
        if not isinstance(tensor_outputs, (list, tuple)):
            return self._convert_single_output(tensor_outputs, output_type)

        converted = [self._convert_single_output(output, output_type) for output in tensor_outputs]
        return _rebuild_container(tensor_outputs, converted)

    def _convert_single_output(self, output: Any, output_type: str) -> Any:
        """Convert one forward output, passing containers and non-tensors through unchanged."""
        if not isinstance(output, torch.Tensor):
            return output
        if output_type == "pt":
            return output
        if output_type == "numpy":
            return self.to_numpy(output)
        if output_type == "pil":
            return self.to_pil(output)
        raise ValueError("Output type not supported. Choose from 'pt', 'numpy', or 'pil'.")

    def _is_valid_arg(self, arg: Any) -> bool:
        """Check if the argument is a valid type for conversion.

        Args:
            arg: The argument to check.

        Returns:
            bool: True if valid, False otherwise.

        """
        if isinstance(arg, str) and os.path.exists(arg):
            return True
        if isinstance(arg, torch.Tensor):
            return True
        if _is_numpy_array(arg):
            return True
        return _is_pil_image(arg)

    def to_tensor(self, x: Any) -> torch.Tensor:
        """Convert input to tensor.

        Supports image path, numpy array, PIL image, and raw tensor. A NumPy array of shape ``(H, W)``,
        ``(H, W, C)`` or ``(B, H, W, C)`` becomes ``(C, H, W)`` or ``(B, C, H, W)``, with one channel
        for ``(H, W)``; a PIL image converts like its NumPy array, except that a palette image (mode ``P`` or
        ``PA``) is converted to RGB, or RGBA when it has transparency, first. A path is loaded with
        :func:`kornia.io.load_image` as ``ImageLoadType.UNCHANGED``, which keeps 16-bit data and alpha, except that
        an 8-bit palette PNG converts like its PIL image, to RGB, or RGBA when it has a ``tRNS`` chunk. An integer image
        is divided by the maximum of its dtype (``uint8`` by 255, ``uint16`` by 65535, a PIL mode ``I`` image by the
        ``int32`` maximum); a signed image maps to ``[iinfo.min / iinfo.max, 1]``, so its negative values stay negative.
        A ``bool`` image becomes 0 and 1, and a floating image keeps its values; integer and ``bool`` images become the
        default floating dtype. When this mixin belongs to a stateful :class:`torch.nn.Module`, the converted image is
        moved to the module's device and first floating parameter or buffer dtype. A tensor is returned unchanged.

        Args:
            x: The input to convert.

        Returns:
            Tensor: The converted tensor.

        Raises:
            TypeError: if ``x`` is none of the supported types.
            ValueError: if ``x`` is a NumPy array with a negative stride, such as OpenCV's ``img[..., ::-1]``; pass
                ``img[..., ::-1].copy()``.

        """
        if isinstance(x, str):
            from kornia.io import ImageLoadType, load_image  # pylint: disable=C0415
            from kornia.io.io import (  # pylint: disable=C0415
                _apply_png_palette_and_transparency,
                _read_png_header,
            )

            path = Path(x)
            image = load_image(path, ImageLoadType.UNCHANGED)
            if path.suffix.lower() == ".png" and (_read_png_header(path) or (None, None))[1] == 3:
                image = _apply_png_palette_and_transparency(path, image)
            image = _image_to_float(image)
        elif isinstance(x, torch.Tensor):
            return x
        elif _is_numpy_array(x):
            image = _array_to_float_image(x)
        elif _is_pil_image(x):
            if x.mode in ("P", "PA"):  # palette indices are not intensities
                x = x.convert("RGBA" if x.mode == "PA" or "transparency" in x.info else "RGB")
            image = _array_to_float_image(np.array(x))
        else:
            raise TypeError("Input type not supported")
        return self._to_module_device_dtype(image)

    def _module_state_reference(self) -> Optional[torch.Tensor]:
        """Return the module's first parameter, else its first buffer, or None for a stateless module or a mixin."""
        if not isinstance(self, torch.nn.Module):
            return None
        first_parameter = next(self.parameters(), None)
        return first_parameter if first_parameter is not None else next(self.buffers(), None)

    def _to_module_device(self, data: torch.Tensor) -> torch.Tensor:
        """Move a tensor converted from a non-tensor input to the module's device, keeping its dtype."""
        reference = self._module_state_reference()
        return data if reference is None else data.to(reference.device)

    def _to_module_device_dtype(self, image: torch.Tensor) -> torch.Tensor:
        reference = self._module_state_reference()
        if reference is None or not isinstance(self, torch.nn.Module):
            return image
        floating_dtype = next(
            (parameter.dtype for parameter in self.parameters() if parameter.is_floating_point()), None
        )
        if floating_dtype is None:
            floating_dtype = next((buffer.dtype for buffer in self.buffers() if buffer.is_floating_point()), None)
        if floating_dtype is None:
            floating_dtype = torch.get_default_dtype()
        return image.to(device=reference.device, dtype=floating_dtype)

    def to_numpy(self, x: Any) -> "np.array":
        """Convert input to numpy array.

        A ``(C, H, W)`` or ``(B, C, H, W)`` tensor becomes a channels-last ``(H, W, C)`` or
        ``(B, H, W, C)`` array with the same values, the layout :meth:`to_tensor` accepts, so a floating array
        converts back to a tensor with the same values and layout. The array is detached and on the CPU. A tensor of
        any other rank keeps its shape. Every 3-D or 4-D tensor is taken to be an image, so a non-image element of a
        tuple output, such as a ``(B, N, 4)`` box tensor, is moved to channels-last too.
        :class:`~kornia.augmentation.container.AugmentationSequential` knows its outputs: it converts its images and
        masks only, and rejects ``output_type="numpy"`` / ``"pil"`` when its data keys hold boxes, keypoints or
        labels. A ``bfloat16`` tensor becomes a ``float32`` array, since NumPy has no ``bfloat16``.

        Args:
            x: The input to convert.

        Returns:
            np.array: The converted numpy array.

        """
        if isinstance(x, torch.Tensor):
            _require_numpy()
            x = x.detach().cpu()
            if x.dtype == torch.bfloat16:
                x = x.float()
            if x.dim() == 3:
                x = x.permute(1, 2, 0)
            elif x.dim() == 4:
                x = x.permute(0, 2, 3, 1)
            return x.contiguous().numpy()
        if _is_numpy_array(x):
            return x
        if _is_pil_image(x):
            return np.array(x)
        raise TypeError("Input type not supported")

    def to_pil(self, x: Any) -> "Image.Image":
        """Convert input to PIL image.

        A floating image is clamped to ``[0, 1]`` and rounded to 8 bits on the CPU; a ``uint8`` image keeps its
        values. A one-channel image becomes a mode ``"L"`` image, and a ``(B, C, H, W)`` batch a list of images.
        Other integer and ``bool`` images convert only with one channel (PIL modes ``"I"``, ``"I;16"`` and ``"1"``).

        Args:
            x: The input to convert.

        Returns:
            Image.Image: The converted PIL image.

        """
        if isinstance(x, torch.Tensor):
            if x.dim() == 3:
                return self._chw_to_pil(x)
            if x.dim() == 4:
                return [self._chw_to_pil(_x) for _x in x]
            raise NotImplementedError(
                f"to_pil converts a (C, H, W) or (B, C, H, W) tensor, got a tensor of shape {tuple(x.shape)}."
            )
        if _is_numpy_array(x):
            raise NotImplementedError("to_pil does not convert NumPy arrays; convert them with to_tensor first.")
        if _is_pil_image(x):
            return x
        raise TypeError("Input type not supported")

    @staticmethod
    def _chw_to_pil(image: torch.Tensor) -> "Image.Image":
        image = _to_uint8_image(image.detach().cpu())
        if image.dtype != torch.uint8 and (image.shape[0] != 1 or image.dtype not in _PIL_ONE_CHANNEL_DTYPES):
            raise NotImplementedError(
                "to_pil converts a float or uint8 image, or a one-channel bool, int8, int16, int32, uint16 or uint32 "
                f"image; got a {image.shape[0]}-channel {image.dtype} tensor."
            )
        # Check Pillow first so a bare install gets the extra that provides both dependencies.
        fromarray = Image.fromarray
        _require_numpy()
        pixels = image[0] if image.shape[0] == 1 else image.permute(1, 2, 0)
        return fromarray(pixels.numpy())

    def _detach_tensor(
        self, output_image: Union[torch.Tensor, List[Any], Tuple[Any, ...]]
    ) -> Union[torch.Tensor, List[Any], Tuple[Any, ...]]:
        if isinstance(output_image, torch.Tensor):
            return output_image.detach()
        if isinstance(output_image, (list, tuple)):
            return _rebuild_container(output_image, [self._detach_tensor(out) for out in output_image])
        if isinstance(output_image, dict):
            return {key: self._detach_tensor(value) for key, value in output_image.items()}
        # ``None`` or a Python scalar: nothing to detach
        return output_image

    def _store_output_image(self, output_image: Any, output_type: str) -> None:
        """Cache detached outputs on their device; ``.show()`` / ``.save()`` move them to CPU on use.

        Skipped inside a ``torch.export`` capture: caching mutates module state in ``forward``,
        which ``torch.export`` (torch <= 2.9) rejects. The captured output is unaffected.
        """
        if is_exporting():
            return
        self._output_image = self._detach_tensor(output_image) if output_type == "pt" else output_image

    def _get_output_image(self) -> torch.Tensor:
        output_image: Any = getattr(self, "_output_image", None)
        if isinstance(output_image, tuple) and len(output_image) == 1 and isinstance(output_image[0], torch.Tensor):
            # a one-element tuple output keeps its container (#5210): ``show()`` / ``save()`` render
            # its sole tensor, the same image the call returned before the container was preserved
            output_image = output_image[0]
        if output_image is None:
            raise ValueError("No pre-computed images found. Needs to execute first.")
        if not isinstance(output_image, torch.Tensor) or output_image.ndim not in (3, 4):
            shape = tuple(output_image.shape) if isinstance(output_image, torch.Tensor) else type(output_image).__name__
            raise ValueError(f"Expected a 3D or 4D image tensor, got {shape}.")
        return output_image

    def show(self, n_row: Optional[int] = None, backend: str = "pil", display: bool = True) -> Optional[Any]:
        """Show the last output as a PIL image, a grid of images for a batch, or return that image.

        Args:
            n_row: Number of images displayed in each row of the grid. Defaults to ``ceil(sqrt(B))``.
            backend: visualization backend. Only ``"pil"`` is supported.
            display: Whether to show the image (``True``) or return it (``False``).

        Returns:
            ``None`` when ``display`` is ``True``, otherwise the PIL image.

        Raises:
            ValueError: if no output has been kept yet, the kept output is not a ``(C, H, W)`` or ``(B, C, H, W)``
                tensor, or ``backend`` is not ``"pil"``.

        """
        output_image = self._get_output_image().detach().cpu()

        if len(output_image.shape) == 3:
            out_image = output_image
        else:
            from kornia.image.utils import make_grid  # pylint: disable=C0415

            if n_row is None:
                n_row = max(1, math.ceil(output_image.shape[0] ** 0.5))
            out_image = make_grid(output_image, n_row, padding=2)

        if backend == "pil" and display:
            self.to_pil(out_image).show()
            return None
        if backend == "pil":
            return self.to_pil(out_image)
        raise ValueError(f"Unsupported backend `{backend}`.")

    def save(self, name: Optional[str] = None, n_row: Optional[int] = None) -> None:
        """Write the last output to one image file, as a grid of images for a batch.

        Args:
            name: Path of the image file to write, its format given by the extension: ``.jpg``, ``.jpeg``, ``.png``,
                ``.tif`` or ``.tiff``, in any case. Defaults to ``Kornia-<UTC date and time>.jpg`` in the working
                directory.
            n_row: Number of images displayed in each row of the grid. Defaults to ``ceil(sqrt(B))``.

        Raises:
            ValueError: if no output has been kept yet, or the kept output is not a ``(C, H, W)`` or ``(B, C, H, W)``
                tensor.
            BaseError: if ``name`` has another extension, such as ``.bmp``.

        """
        output_image = self._get_output_image().detach().cpu()

        if name is None:
            name = f"Kornia-{datetime.datetime.now(tz=datetime.UTC).strftime('%Y%m%d%H%M%S')!s}.jpg"
        if len(output_image.shape) == 3:
            out_image = output_image
        else:
            from kornia.image.utils import make_grid  # pylint: disable=C0415

            if n_row is None:
                n_row = max(1, math.ceil(output_image.shape[0] ** 0.5))
            out_image = make_grid(output_image, n_row, padding=2)
        from kornia.io import write_image  # pylint: disable=C0415

        write_image(name, _to_uint8_image(out_image))

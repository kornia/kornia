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

"""Extend sequential augmentation containers with child settings and data handlers.

Which class to use:

- ``BasicSequentialBase`` names child modules and stores the recorded parameter list.
- ``SequentialBase`` propagates batch and output-shape settings to compatible children.
- ``ImageSequentialBase`` provides image, mask, box and keypoint dispatch methods for concrete containers.
"""

from collections import OrderedDict
from contextlib import contextmanager
from itertools import zip_longest
from operator import index as _index
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn

import kornia.augmentation as K
from kornia.augmentation.base import _AugmentationBase
from kornia.augmentation.utils.helpers import (
    _IMAGE_SHAPES,
    _VOLUME_SHAPES,
    _detach_graph_tensors,
    _detach_recorded_graph_tensors,
    _raise_input_rank_error,
)
from kornia.augmentation.utils.random import _GeneratorMixin, _set_generator_on_tree, _with_generator
from kornia.core.utils import _autocast_disabled, is_exporting
from kornia.geometry.boxes import Boxes
from kornia.geometry.keypoints import Keypoints

from .ops import (
    BoxSequentialOps,
    InputSequentialOps,
    KeypointSequentialOps,
    MaskSequentialOps,
    _copy_mosaic_params,
    _tps_state_from_extra_args,
    _TPSFrameState,
    _validate_extra_args,
    _with_tps_state,
)
from .params import ParamItem

__all__ = ["BasicSequentialBase", "ImageSequentialBase", "SequentialBase"]


class BasicSequentialBase(_GeneratorMixin, nn.Sequential):
    r"""Provide child naming and recorded parameters for Kornia sequential containers.

    Subclasses construct ``BasicSequentialBase(*modules)`` and use its named children with a list of
    :class:`~kornia.augmentation.container.params.ParamItem` records. Use
    :class:`~kornia.augmentation.container.ImageSequential` or
    :class:`~kornia.augmentation.container.AugmentationSequential` as an application-facing container.

    Args:
        *args : a list of kornia augmentation and image operation modules.

    See Also:
        - :class:`~kornia.augmentation.container.base.SequentialBase`: adds sequence-wide child settings.
        - :class:`~kornia.augmentation.container.ImageSequential`: is the public image-only container.

    """

    def __init__(self, *args: nn.Module) -> None:
        # To name the modules properly
        _args = OrderedDict()
        for idx, mod in enumerate(args):
            if not isinstance(mod, nn.Module):
                raise NotImplementedError(f"Only nn.Module are supported at this moment. Got {mod}.")
            _args.update({f"{mod.__class__.__name__}_{idx}": mod})
        super().__init__(_args)
        self._params: Optional[List[ParamItem]] = None

    @contextmanager
    def _child_registration(
        self, name: str, parent: Optional[nn.Module] = None, generator: Optional[torch.Generator] = None
    ) -> Iterator[None]:
        """Bind the registered subtree or restore the previous registration on rejection."""
        if parent is None:
            parent, generator = self, self._generator
        if generator is None:
            yield
            return

        # Module.__setattr__ may replace an ordinary attribute, buffer or parameter with a child.
        registries = (parent.__dict__, parent._parameters, parent._buffers, parent._modules)
        previous = [(registry, name in registry, registry.get(name)) for registry in registries]
        non_persistent = name in parent._non_persistent_buffers_set
        try:
            yield
            # Registration hooks may replace the proposed child. Bind the one actually registered.
            child = parent._modules.get(name)
            if isinstance(child, _GeneratorMixin):
                streams = [(m, m._generator) for m in child.modules() if isinstance(m, _GeneratorMixin)]
                try:
                    child.set_generator(generator)
                except Exception:
                    # Preserve the public override contract for custom augmentation subclasses.
                    for module, old_generator in streams:
                        module._generator = old_generator
                    raise
            elif child is not None:
                _set_generator_on_tree(child, generator)
        except Exception:
            for registry, existed, old in previous:
                if existed:
                    registry[name] = old
                else:
                    registry.pop(name, None)
            if non_persistent:
                parent._non_persistent_buffers_set.add(name)
            else:
                parent._non_persistent_buffers_set.discard(name)
            raise

    def __setattr__(self, name: str, value: Any) -> None:
        # PyTorch uses setattr for fresh names, indexed replacement and set_submodule.
        # Non-module assignments (including per-call state) keep the ordinary fast path.
        if (
            (isinstance(value, nn.Module) or value is None)
            and self._generator is not None
            and "_modules" in self.__dict__
            and (isinstance(value, nn.Module) or name in self._modules)
        ):
            with self._child_registration(name):
                super().__setattr__(name, value)
        else:
            super().__setattr__(name, value)

    def add_module(self, name: str, module: Optional[nn.Module]) -> None:
        """Register a child and inherit the container's persistent generator when one is set."""
        with self._child_registration(name):
            super().add_module(name, module)

    def set_submodule(self, target: str, module: nn.Module, *args: Any, **kwargs: Any) -> None:
        """Register along a dotted path, including ordinary PyTorch wrappers, with the nearest bound stream."""
        # Keep PyTorch's own argument/name validation and version-dependent strict option.
        if not isinstance(target, str) or "." not in target or not isinstance(module, nn.Module):
            super().set_submodule(target, module, *args, **kwargs)
            return
        parent_path, _, name = target.rpartition(".")
        parent = self.get_submodule(parent_path)
        # A Kornia sequential parent already binds the actual registered child in its setattr hook.
        if isinstance(parent, BasicSequentialBase):
            super().set_submodule(target, module, *args, **kwargs)
            return
        # Select the nearest generator-owning ancestor, even if explicitly set to None.
        # Do not reset other children that may have their own persistent streams.
        generator = self._generator
        parts = parent_path.split(".")
        for i in range(1, len(parts) + 1):
            ancestor = self.get_submodule(".".join(parts[:i]))
            if isinstance(ancestor, _GeneratorMixin):
                generator = ancestor._generator
        with self._child_registration(name, parent, generator):
            super().set_submodule(target, module, *args, **kwargs)

    def insert(self, index: int, module: nn.Module) -> "BasicSequentialBase":
        """Insert a module by position, retaining the other children and their registered names."""
        if not isinstance(module, nn.Module):
            raise AssertionError(f"module should be of type: {nn.Module}")
        index = _index(index)
        n = len(self)
        if not -n <= index <= n:
            raise IndexError(f"Index out of range: {index}")
        if index < 0:
            index += n
        # nn.Sequential.insert manipulates _modules directly and assumes numeric keys.
        # Kornia names its children, so register once through add_module then change only order.
        suffix = n
        while hasattr(self, str(suffix)):
            suffix += 1
        name = str(suffix)
        self.add_module(name, module)
        entries = list(self._modules.items())
        entries.insert(index, entries.pop())
        self._modules.clear()
        self._modules.update(entries)
        return self

    def __getstate__(self) -> Dict[str, Any]:
        # With a learnable range, ``_params`` and the matrix state recorded by the last call are part of its graph;
        # a copy keeps their values, detached.
        return _detach_recorded_graph_tensors(super().__getstate__())

    def get_submodule(self, target: str) -> nn.Module:
        """Get submodule.

        This code is taken from torch 1.9.0 since it is not introduced
        back to torch 1.7.1. We included this for maintaining more
        backward torch versions.

        Args:
            target: The fully-qualified string name of the submodule
                to look for. (See above example for how to specify a
                fully-qualified string.)

        Returns:
            nn.Module: The submodule referenced by ``target``

        Raises:
            AttributeError: If the target string references an invalid
                path or resolves to something that is not an
                ``nn.Module``

        """
        if len(target) == 0:
            return self

        atoms: List[str] = target.split(".")
        mod = self

        for item in atoms:
            if not hasattr(mod, item):
                raise AttributeError(mod._get_name() + " has no attribute `" + item + "`")

            mod = getattr(mod, item)

            if not isinstance(mod, nn.Module):
                raise AttributeError("`" + item + "` is not an nn.Module")

        return mod

    def clear_state(self) -> None:
        """Reset self._params state to None."""
        if is_exporting():
            return
        self._params = None

    # TODO: Implement this for all submodules.
    @_with_generator
    def forward_parameters(
        self, batch_shape: torch.Size, *, generator: torch.Generator | None = None
    ) -> List[ParamItem]:
        """Generate parameters for a forward pass.

        Args:
            batch_shape: Input batch shape.
            generator: Optional call-local stream; otherwise use the configured or global stream.

        Returns:
            Per-module parameters in execution order.
        """
        raise NotImplementedError

    def get_children_by_indices(self, indices: torch.Tensor) -> Iterator[Tuple[str, nn.Module]]:
        """Yield child modules selected by index.

        Args:
            indices: Indices of children to fetch.

        Yields:
            ``(name, module)`` pairs matching ``indices`` order.
        """
        # Execution follows positions, as nn.Sequential does. named_children() drops repeated instances.
        modules = list(self._modules.items())
        for idx in indices:
            yield modules[idx]

    def get_children_by_params(self, params: List[ParamItem]) -> Iterator[Tuple[str, nn.Module]]:
        """Yield child modules referenced by a list of params.

        Args:
            params: Parameter items whose ``name`` fields identify the children.

        Yields:
            ``(name, module)`` pairs matching ``params`` order.
        """
        modules = list(self._modules.items())
        # TODO: Wrong params passed here when nested ImageSequential
        for param in params:
            yield modules[list(self._modules).index(param.name)]

    def get_params_by_module(self, named_modules: Iterator[Tuple[str, nn.Module]]) -> Iterator[ParamItem]:
        """Create placeholder params for a module iterator.

        Args:
            named_modules: Modules that will be executed.

        Yields:
            :class:`ParamItem` entries with ``data=None``.
        """
        # This will not take module._params
        for name, _ in named_modules:
            yield ParamItem(name, None)


def _chain_transform_matrices(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return ``a @ b`` outside a caller's autocast region, which would round the chained matrix to half precision.

    A 3D crop keeps its matrix in float32 on a half volume, and an intervening module can change the
    image dtype. Promote mixed floating matrices before multiplying so neither loses precision.
    """
    if a.dtype != b.dtype and a.is_floating_point() and b.is_floating_point():
        dtype = torch.promote_types(a.dtype, b.dtype)
        a, b = a.to(dtype), b.to(dtype)
    with _autocast_disabled(a.device.type):
        return a @ b


class SequentialBase(BasicSequentialBase):
    r"""Propagate batch and shape flags through a Kornia sequential container.

    A subclass constructs ``SequentialBase(*modules, same_on_batch=..., keepdim=...)``; the supplied non-``None``
    flags override compatible child augmentations, including nested sequential containers. Use
    :class:`~kornia.augmentation.container.ImageSequential` to process an image tensor.

    Args:
        *args : a list of kornia augmentation and image operation modules.
        same_on_batch: apply the same transformation across the batch.
            If None, it will not overwrite the function-wise settings.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
            to the batch form (False). If None, it will not overwrite the function-wise settings.

    See Also:
        - :class:`~kornia.augmentation.container.base.BasicSequentialBase`: provides child and parameter bookkeeping.
        - :class:`~kornia.augmentation.container.base.ImageSequentialBase`: supplies data-type-specific operations.

    """

    def __init__(self, *args: nn.Module, same_on_batch: Optional[bool] = None, keepdim: Optional[bool] = None) -> None:
        # To name the modules properly
        super().__init__(*args)
        self._same_on_batch = same_on_batch
        self._keepdim = keepdim
        self.update_attribute(same_on_batch, keepdim=keepdim)

    def update_attribute(
        self,
        same_on_batch: Optional[bool] = None,
        keepdim: Optional[bool] = None,
    ) -> None:
        """Propagate sequence-level flags to child augmentation modules.

        Args:
            same_on_batch: Override for ``same_on_batch``.
            keepdim: Override for ``keepdim``.
        """
        for mod in self.children():
            if isinstance(mod, (_AugmentationBase, K.MixAugmentationBaseV2)):
                if same_on_batch is not None:
                    mod.same_on_batch = same_on_batch
                if keepdim is not None:
                    mod.keepdim = keepdim
            if isinstance(mod, SequentialBase):
                mod.update_attribute(same_on_batch, keepdim)

    @property
    def same_on_batch(self) -> Optional[bool]:
        """Return the sequence-level ``same_on_batch`` setting."""
        return self._same_on_batch

    @same_on_batch.setter
    def same_on_batch(self, same_on_batch: Optional[bool]) -> None:
        self._same_on_batch = same_on_batch
        self.update_attribute(same_on_batch=same_on_batch)

    @property
    def keepdim(self) -> Optional[bool]:
        """Return the sequence-level ``keepdim`` setting."""
        return self._keepdim

    @keepdim.setter
    def keepdim(self, keepdim: Optional[bool]) -> None:
        self._keepdim = keepdim
        self.update_attribute(keepdim=keepdim)

    def autofill_dim(self, input: torch.Tensor, dim_range: Tuple[int, int] = (2, 4)) -> Tuple[torch.Size, torch.Size]:
        """Fill torch.Tensor dim to the upper bound of dim_range.

        A rank outside ``dim_range`` raises :class:`~kornia.core.exceptions.InputRankError` with the message an
        augmentation itself gives for that input (#4424).
        """
        ori_shape = input.shape
        if len(ori_shape) < dim_range[0] or len(ori_shape) > dim_range[1]:
            accepted = {(2, 4): _IMAGE_SHAPES, (3, 5): _VOLUME_SHAPES}.get(
                tuple(dim_range), f"{dim_range[0]} to {dim_range[1]} dimensions"
            )
            _raise_input_rank_error(ori_shape, accepted)
        while len(input.shape) < dim_range[1]:
            input = input[None]
        return ori_shape, input.shape


class ImageSequentialBase(SequentialBase):
    """Define image, mask, box and keypoint operations for a sequential container.

    Subclasses provide child selection and parameter sampling; these methods apply the resulting parameter records to
    their corresponding data type. Use :class:`~kornia.augmentation.container.AugmentationSequential` for public
    multi-input augmentation, or :class:`~kornia.augmentation.container.ImageSequential` for images only.

    See Also:
        - :class:`~kornia.augmentation.container.ImageSequential`: processes image tensors through its children.
        - :class:`~kornia.augmentation.container.AugmentationSequential`: applies the operations to aligned data types.

    """

    def identity_matrix(self, input: torch.Tensor) -> torch.Tensor:
        """Return identity matrix."""
        raise NotImplementedError

    def get_transformation_matrix(
        self,
        input: torch.Tensor,
        params: Optional[List[ParamItem]] = None,
        recompute: bool = False,
        extra_args: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        """Compute the transformation matrix according to the provided parameters.

        Args:
            input: the input torch.Tensor.
            params: params for the sequence.
            recompute: if to recompute the transformation matrix according to the params.
                default: False.
            extra_args: Optional dictionary of extra arguments with specific options for different input types.
        """
        raise NotImplementedError

    @_with_generator
    def forward_parameters(
        self, batch_shape: torch.Size, *, generator: torch.Generator | None = None
    ) -> List[ParamItem]:
        """Generate parameters for child modules.

        Args:
            batch_shape: Input batch shape.
            generator: Optional call-local stream; otherwise use the configured or global stream.

        Returns:
            Per-module parameter list.
        """
        raise NotImplementedError

    def get_forward_sequence(self, params: Optional[List[ParamItem]] = None) -> Iterator[Tuple[str, nn.Module]]:
        """Get module sequence by input params."""
        raise NotImplementedError

    def _params_for_new_image(self, params: List[ParamItem]) -> List[ParamItem]:
        """Return ``params`` with a separate draw for each cropping patch container, for the image to set its size.

        The random parameters are shared, not copied. Without such a container, ``params`` itself is returned.
        """
        separate = self._separate_draw(params)
        return params if separate is None else separate

    def _separate_draw(self, params: List[ParamItem]) -> Optional[List[ParamItem]]:
        """Return the parameters of :meth:`_params_for_new_image`, or ``None`` when ``params`` can be used as it is."""
        # ``None``, not ``params`` and an identity check: Dynamo on torch 2.5.1 compares two lists by their items.
        output: Optional[List[ParamItem]] = None
        for i, param in enumerate(params):
            if not isinstance(param.data, list):
                continue
            module = self.get_submodule(param.name)
            if not isinstance(module, ImageSequentialBase):
                continue
            data = module._separate_draw(param.data)
            if data is not None:
                if output is None:
                    output = list(params)
                output[i] = ParamItem(param.name, data)
        return output

    def transform_inputs(
        self, input: torch.Tensor, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Apply the sequence to an input tensor.

        Args:
            input: Input tensor.
            params: Parameters aligned with the execution sequence.
            extra_args: Optional per-input-type overrides.

        Returns:
            Transformed tensor.
        """
        extra_args = _validate_extra_args(self, extra_args, params)
        tps_state = _tps_state_from_extra_args(extra_args)
        publish_tps = False
        if tps_state is None and any(isinstance(child, K.RandomThinPlateSpline) for child in self.modules()):
            tps_state = _TPSFrameState()
            extra_args = _with_tps_state(extra_args, tps_state)
            publish_tps = True
        if not is_exporting():
            self._sequence_matrices: List[_MatrixPair] = []
        for param in params:
            module = self.get_submodule(param.name)
            input = InputSequentialOps.transform(input, module=module, param=param, extra_args=extra_args)
            if not is_exporting():
                if isinstance(module, TransformMatrixMinIn):
                    # A repeated child can replace or mutate its matrix on the next invocation.
                    matrix, replay_matrix = module.transform_matrix, module._replay_matrix()
                    snapshot = None if matrix is None else matrix.clone()
                    if replay_matrix is not None:
                        replay_matrix = snapshot if replay_matrix is matrix else replay_matrix.clone()
                    self._sequence_matrices.append((snapshot, replay_matrix))
                elif type(module) is K.ImageSequential:
                    self._sequence_matrices.extend(module._sequence_matrices)
        if publish_tps:
            tps_state.publish()
        return input

    def inverse_inputs(
        self, input: torch.Tensor, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Apply inverse transforms for an input tensor.

        Args:
            input: Tensor produced by :meth:`transform_inputs`.
            params: Parameters used during forward execution.
            extra_args: Optional per-input-type overrides.

        Returns:
            Tensor mapped back through inverse operations.
        """
        extra_args = _validate_extra_args(self, extra_args, params)
        for (_, module), param in zip_longest(list(self.get_forward_sequence(params))[::-1], params[::-1]):
            input = InputSequentialOps.inverse(input, module=module, param=param, extra_args=extra_args)
        return input

    def _transform_sequence(
        self,
        input: Any,
        params: List[ParamItem],
        op_cls: Any,
        extra_args: Optional[Dict[str, Any]] = None,
        matrix_extra_args: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Apply one annotation handler sequentially across child modules."""
        extra_args = _validate_extra_args(self, extra_args, params)
        matrix_extra_args = _validate_extra_args(self, matrix_extra_args, params)
        for param in params:
            module = self.get_submodule(param.name)
            input = op_cls.transform(
                input, module=module, param=param, extra_args=extra_args, matrix_extra_args=matrix_extra_args
            )
        return input

    def _inverse_sequence(
        self,
        input: Any,
        params: List[ParamItem],
        op_cls: Any,
        extra_args: Optional[Dict[str, Any]] = None,
        matrix_extra_args: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Invert one annotation handler sequentially across child modules."""
        extra_args = _validate_extra_args(self, extra_args, params)
        matrix_extra_args = _validate_extra_args(self, matrix_extra_args, params)
        for (_, module), param in zip_longest(list(self.get_forward_sequence(params))[::-1], params[::-1]):
            input = op_cls.inverse(
                input, module=module, param=param, extra_args=extra_args, matrix_extra_args=matrix_extra_args
            )
        return input

    def transform_masks(
        self, input: torch.Tensor, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Apply the sequence to mask tensors.

        Args:
            input: Mask tensor.
            params: Parameters aligned with the execution sequence.
            extra_args: Optional per-input-type overrides.

        Returns:
            Transformed mask tensor.
        """
        return self._transform_sequence(input, params, MaskSequentialOps, extra_args=extra_args)

    def inverse_masks(
        self, input: torch.Tensor, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Apply inverse transforms for mask tensors.

        Args:
            input: Mask tensor produced by :meth:`transform_masks`.
            params: Parameters used during forward execution.
            extra_args: Optional per-input-type overrides.

        Returns:
            Inverse-transformed mask tensor.
        """
        return self._inverse_sequence(input, params, MaskSequentialOps, extra_args=extra_args)

    def transform_boxes(
        self, input: Boxes, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> Boxes:
        """Apply the sequence to bounding boxes.

        Args:
            input: Bounding boxes.
            params: Parameters aligned with the execution sequence.
            extra_args: Optional per-input-type overrides.

        Returns:
            Transformed boxes.
        """
        return self._transform_sequence(input, params, BoxSequentialOps, extra_args=extra_args)

    def inverse_boxes(
        self, input: Boxes, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> Boxes:
        """Apply inverse transforms for bounding boxes.

        Args:
            input: Boxes produced by :meth:`transform_boxes`.
            params: Parameters used during forward execution.
            extra_args: Optional per-input-type overrides.

        Returns:
            Inverse-transformed boxes.
        """
        return self._inverse_sequence(input, params, BoxSequentialOps, extra_args=extra_args)

    def transform_keypoints(
        self, input: Keypoints, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> Keypoints:
        """Apply the sequence to keypoints.

        Args:
            input: Keypoints.
            params: Parameters aligned with the execution sequence.
            extra_args: Optional per-input-type overrides.

        Returns:
            Transformed keypoints.
        """
        return self._transform_sequence(input, params, KeypointSequentialOps, extra_args=extra_args)

    def inverse_keypoints(
        self, input: Keypoints, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> Keypoints:
        """Apply inverse transforms for keypoints.

        Args:
            input: Keypoints produced by :meth:`transform_keypoints` (conceptually
                ``(B, N, 2)`` coordinates, where the last dimension stores
                ``(x, y)``.
            params: Parameters used during forward execution.
            extra_args: Optional per-input-type overrides.

        Returns:
            Inverse-transformed keypoints.
        """
        return self._inverse_sequence(input, params, KeypointSequentialOps, extra_args=extra_args)

    def inverse(
        self, input: torch.Tensor, params: Optional[List[ParamItem]] = None, extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Inverse transformation.

        Used to inverse a torch.Tensor according to the performed transformation by a forward pass, or with respect to
        provided parameters.
        """
        if params is None:
            if self._params is None:
                raise ValueError(
                    "No parameters available for inversing, please run a forward pass first "
                    "or passing valid params into this function."
                )
            params = self._params

        return self.inverse_inputs(input, params, extra_args=extra_args)

    @_with_generator
    def forward(
        self,
        input: torch.Tensor,
        params: Optional[List[ParamItem]] = None,
        extra_args: Optional[Dict[str, Any]] = None,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Run the sequential augmentation pipeline.

        Args:
            input: Input tensor.
            params: Optional precomputed parameters. If omitted, parameters are
                sampled from ``input``.
            extra_args: Optional per-input-type overrides.
            generator: Optional call-local stream; otherwise use the configured or global stream.

        Returns:
            Augmented tensor.
        """
        self.clear_state()

        fresh = params is None
        if params is None:
            inp = input
            _, out_shape = self.autofill_dim(inp, dim_range=(2, 4))
            params = self.forward_parameters(out_shape)
        params = self._params_for_new_image(params)

        call_params = _copy_mosaic_params(self, params, True) if fresh and not is_exporting() else params
        input = self.transform_inputs(input, params=call_params, extra_args=extra_args)

        if not is_exporting():
            self._params = params
        return input


class _DeferredMatrix:
    """The matrix of one call of a child whose matrix is built lazily, built when the container's matrix is read.

    Holds the child and the ``_lazy_matrix_args`` of that call, so a later call of the same child, e.g. a child that
    appears twice in the sequence, cannot change it. Reading ``.transform_matrix`` on every child call made the
    container build the matrices that the children defer, on every forward, even when nothing reads them.
    """

    __slots__ = ("args", "grad_enabled", "module")

    def __init__(self, module: Any, args: Any, grad_enabled: Optional[bool] = None) -> None:
        self.module = module
        self.args = args
        # The gradient mode of the call, which the matrix would have been built in before deferral.
        self.grad_enabled = torch.is_grad_enabled() if grad_enabled is None else grad_enabled

    def __reduce__(self) -> Tuple[Any, Tuple[Any, Any, bool]]:
        # With a learnable range the recorded params are part of the call's graph; a copy or pickle keeps their
        # values, detached, as the containers' ``__getstate__`` does for the rest of the recorded state.
        return _DeferredMatrix, (self.module, _detach_graph_tensors(self.args, {}), self.grad_enabled)

    def materialize(self) -> torch.Tensor:
        module = self.module
        with torch.set_grad_enabled(self.grad_enabled):
            if module._transform_matrix is None and module._lazy_matrix_args is self.args:
                # Still the child's latest call: build it through the child, which keeps it for its own reads.
                return module.transform_matrix
            matrix_input, params, flags = self.args
            in_tensor = matrix_input.materialize() if hasattr(matrix_input, "materialize") else matrix_input
            return module.generate_transformation_matrix(in_tensor, params, flags)


def _materialize_matrix(matrix: Any) -> Optional[torch.Tensor]:
    return matrix.materialize() if isinstance(matrix, _DeferredMatrix) else matrix


# The matrix of a child in an image call, and the one a replay of that call with no image reports for it.
_MatrixPair = Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]


class TransformMatrixMinIn:
    """Enables computation matrix computation."""

    _valid_ops_for_transform_computation: Tuple[Any, ...] = ()
    _transformation_matrix_arg: str = "silent"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._transform_matrix: Optional[torch.Tensor] = None
        self._transform_matrices: List[Optional[torch.Tensor]] = []

    def _parse_transformation_matrix_mode(self, transformation_matrix_mode: str) -> None:
        _valid_transformation_matrix_args = {"silence", "silent", "rigid", "skip"}
        if transformation_matrix_mode not in _valid_transformation_matrix_args:
            raise ValueError(
                f"`transformation_matrix` has to be one of {_valid_transformation_matrix_args}. "
                f"Got {transformation_matrix_mode}."
            )
        self._transformation_matrix_arg = transformation_matrix_mode

    @property
    def transform_matrix(self) -> Optional[torch.Tensor]:
        # In AugmentationSequential, the parent class is accessed first.
        # So that it was None in the beginning. We hereby use lazy computation here.
        if self._transform_matrix is None and len(self._transform_matrices) != 0:
            matrices = [_materialize_matrix(mat) for mat in self._transform_matrices]
            if any(mat is None for mat in matrices):
                # A step without a matrix, such as an elastic warp in a policy, leaves the chain undefined. Chaining
                # ``None`` raised instead, and a container reads a policy's matrix on every image call.
                return None
            self._transform_matrix = matrices[0]
            for mat in matrices[1:]:
                self._update_transform_matrix(mat)
        return self._transform_matrix

    def _replay_matrix(self) -> Optional[torch.Tensor]:
        """Get what a replay with no image reports for the last image call: nothing for an auto-augment policy."""
        return None

    def _update_transform_matrix_for_valid_op(self, module: nn.Module) -> None:
        raise NotImplementedError(module)

    def _update_transform_matrix_by_module(self, module: nn.Module) -> None:
        if self._transformation_matrix_arg == "skip":
            return
        if isinstance(module, self._valid_ops_for_transform_computation):
            self._update_transform_matrix_for_valid_op(module)
        elif self._transformation_matrix_arg == "rigid":
            raise RuntimeError(
                f"Non-rigid module `{module}` is not supported under `rigid` computation mode. "
                "Please either update the module or change the `transformation_matrix` argument."
            )

    def _update_transform_matrix(self, transform_matrix: Optional[torch.Tensor]) -> None:
        if is_exporting():
            return
        if self._transform_matrix is None:
            self._transform_matrix = transform_matrix
        else:
            self._transform_matrix = _chain_transform_matrices(transform_matrix, self._transform_matrix)

    def _reset_transform_matrix_state(self) -> None:
        if is_exporting():
            return
        self._transform_matrix = None
        self._transform_matrices = []

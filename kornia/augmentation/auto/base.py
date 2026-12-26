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

from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, cast

import torch
from torch import nn

from kornia.augmentation._2d.geometric.base import GeometricAugmentationBase2D
from kornia.augmentation._2d.geometric.thin_plate_spline import RandomThinPlateSpline
from kornia.augmentation.auto.operations.base import OperationBase
from kornia.augmentation.auto.operations.policy import PolicySequential
from kornia.augmentation.container.base import ImageSequentialBase, TransformMatrixMinIn
from kornia.augmentation.container.ops import (
    InputSequentialOps,
    _filter_child_options,
    _tps_state_from_extra_args,
    _TPSFrameState,
    _validate_extra_args,
    _with_tps_state,
)
from kornia.augmentation.container.params import ParamItem
from kornia.core.ops import eye_like
from kornia.core.utils import is_exporting

NUMBER = Union[float, int]
OP_CONFIG = Tuple[str, NUMBER, Optional[NUMBER]]
SUBPOLICY_CONFIG = List[OP_CONFIG]


class PolicyAugmentBase(ImageSequentialBase, TransformMatrixMinIn):
    """Build and replay image augmentation policies made of named operations.

    ``output = MyPolicy(policy)(input)`` applies :class:`~kornia.augmentation.auto.PolicySequential` children to
    floating images of shape ``(B, C, H, W)`` once a subclass implements two hooks: ``compose_subpolicy_sequential``,
    which builds one sub-policy, and ``get_forward_sequence``, which picks the sub-policies for a call or, given
    ``params``, returns the recorded ones. Without ``get_forward_sequence``, ``forward(input)`` raises
    ``NotImplementedError``.

    Convention:
        - a concrete policy selects one or more :class:`~kornia.augmentation.auto.PolicySequential` children for each
          forward call and records that selected path, including every operation parameter dictionary, in ``_params``.
          Passing that list to ``forward(input, params=...)`` selects the recorded children rather than drawing a new
          path and reproduces their output.
        - the selected operations run in the order recorded in ``_params``: the listed order inside a sub-policy, and
          for :class:`~kornia.augmentation.auto.RandAugment` the order in which its sub-policies were drawn. When
          matrix computation is enabled, their geometric transformation matrices compose in that same execution order;
          a nonempty policy containing only intensity operations has the identity matrix. An empty selected sub-policy
          has no matrix. ``inverse`` reverses a geometry-only selected path and raises ``RuntimeError`` when an
          applied intensity operation cannot be undone.
        - input normalization, random-number generation, parameter placement, replay, and serialization follow
          the canonical augmentation contract in :doc:`/get-started/conventions`. This base does not expose a
          per-instance generator.

    Concrete policies define how they select children and interpret policy magnitudes.

    See Also:
        - :class:`~kornia.augmentation.auto.PolicySequential`: runs the operations in one sub-policy.
        - :class:`~kornia.augmentation.container.ImageSequential`: chains arbitrary image transforms without a policy.

    """

    def __init__(self, policy: List[SUBPOLICY_CONFIG], transformation_matrix_mode: str = "silence") -> None:
        policies = self.compose_policy(policy)
        super().__init__(*policies)
        # ``TransformMatrixMinIn`` sits after ``nn.Module`` in the MRO, so its ``__init__`` never runs.
        self._transform_matrix: Optional[torch.Tensor] = None
        self._transform_matrices: List[Optional[torch.Tensor]] = []
        self._parse_transformation_matrix_mode(transformation_matrix_mode)
        self._valid_ops_for_transform_computation: Tuple[Any, ...] = (PolicySequential,)

    def _update_transform_matrix_for_valid_op(self, module: PolicySequential) -> None:
        self._transform_matrices.append(module.transform_matrix)

    def clear_state(self) -> None:
        """Reset cached params and transformation-matrix state."""
        self._reset_transform_matrix_state()
        return super().clear_state()

    def compose_policy(self, policy: List[SUBPOLICY_CONFIG]) -> List[PolicySequential]:
        """Compose policy by the provided policy config."""
        return [self.compose_subpolicy_sequential(subpolicy) for subpolicy in policy]

    def compose_subpolicy_sequential(self, subpolicy: SUBPOLICY_CONFIG) -> PolicySequential:
        """Build a :class:`PolicySequential` from a single sub-policy spec.

        Args:
            subpolicy: Sub-policy definition used by the concrete augmentation.

        Returns:
            The sequential module representing that sub-policy.
        """
        raise NotImplementedError

    def identity_matrix(self, input: torch.Tensor) -> torch.Tensor:
        """Return identity matrix."""
        return eye_like(3, input)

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
        if params is None:
            raise NotImplementedError("requires params to be provided.")
        extra_args = _validate_extra_args(self, extra_args, params)
        named_modules: Iterator[Tuple[str, nn.Module]] = self.get_forward_sequence(params)

        # Define as 1 for broadcasting
        res_mat: Optional[torch.Tensor] = None
        for (_, module), param in zip(named_modules, params if params is not None else []):
            module = cast(PolicySequential, module)
            child_args = _filter_child_options(module, extra_args, param)
            mat = module.get_transformation_matrix(
                input, params=cast(Optional[List[ParamItem]], param.data), recompute=recompute, extra_args=child_args
            )
            res_mat = mat if res_mat is None else mat @ res_mat
        return res_mat

    def is_intensity_only(self, params: Optional[List[ParamItem]] = None) -> bool:
        """Check whether all selected sub-policies are intensity-only.

        Args:
            params: Optional parameters that define which sub-policies to inspect.

        Returns:
            ``True`` if no geometric transform is selected, ``False`` otherwise.
        """
        named_modules: Iterator[Tuple[str, nn.Module]] = self.get_forward_sequence(params)
        for _, module in named_modules:
            module = cast(PolicySequential, module)
            if not module.is_intensity_only():
                return False
        return True

    def _non_invertible_ops(self, params: List[ParamItem]) -> List[str]:
        """Name every applied operation that :meth:`inverse` cannot undo.

        An operation whose probability gate skipped every sample left the input untouched, so it does
        not count.

        Args:
            params: Parameters recorded by a forward pass.

        Returns:
            Class names of the applied operations that are not geometric, in execution order.
        """
        names: List[str] = []
        for (_, module), param in zip(self.get_forward_sequence(params), params):
            subpolicy = cast(PolicySequential, module)
            subparams = cast(List[ParamItem], param.data)
            for (_, operation), subparam in zip(subpolicy.get_forward_sequence(subparams), subparams):
                operation = cast(OperationBase, operation)
                if isinstance(operation.op, GeometricAugmentationBase2D):
                    continue
                batch_prob = cast(Dict[str, torch.Tensor], subparam.data).get("batch_prob")
                if batch_prob is not None and not batch_prob.any():
                    continue
                names.append(operation.op.__class__.__name__)
        return names

    def inverse(
        self, input: torch.Tensor, params: Optional[List[ParamItem]] = None, extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Undo the drawn sub-policy, or refuse when it cannot be undone.

        Only geometric operations are invertible. A policy draw that contains an intensity operation is
        not round-trippable, and inverting it would return a tensor that still carries that operation --
        for a draw with no geometry at all, the input unchanged. This raises instead, as ``inverse`` on
        :class:`~kornia.augmentation.MixAugmentationBaseV2` already does for the mix classes.

        Args:
            input: Tensor produced by a forward pass.
            params: Parameters used during that forward pass. Defaults to the cached ones.
            extra_args: Optional per-input-type overrides.

        Returns:
            The inverse-transformed tensor.

        Raises:
            RuntimeError: The drawn sub-policy contains a non-invertible operation.
        """
        if params is None:
            params = self._params
        if params is not None:
            non_invertible = self._non_invertible_ops(params)
            if non_invertible:
                raise RuntimeError(
                    f"Inverse for {self.__class__.__name__} is not supported: the drawn sub-policy applied "
                    f"{', '.join(non_invertible)}, which cannot be inverted. Only geometric operations are "
                    "invertible, and the sub-policy is redrawn on every forward pass."
                )
        return super().inverse(input, params, extra_args=extra_args)

    def forward_parameters(self, batch_shape: torch.Size) -> List[ParamItem]:
        """Generate per-module parameters for one policy forward pass.

        Args:
            batch_shape: Input shape used to sample operation parameters.

        Returns:
            Parameters for each selected child module, in execution order.
        """
        named_modules: Iterator[Tuple[str, nn.Module]] = self.get_forward_sequence()

        params: List[ParamItem] = []
        mod_param: Union[Dict[str, torch.Tensor], List[ParamItem]]
        for name, module in named_modules:
            module = cast(OperationBase, module)
            mod_param = module.forward_parameters(batch_shape)
            param = ParamItem(name, mod_param)
            params.append(param)
        return params

    def transform_inputs(
        self, input: torch.Tensor, params: List[ParamItem], extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Apply a prepared parameter list to the input tensor.

        Resets the cached parameters and transformation matrix first, so a policy nested inside another
        container ends up in the same state as after :meth:`forward` with these ``params``.

        Args:
            input: Input tensor.
            params: Parameters produced by :meth:`forward_parameters`.
            extra_args: Optional overrides forwarded to child transforms.

        Returns:
            Transformed tensor.
        """
        extra_args = _validate_extra_args(self, extra_args, params)
        tps_state = _tps_state_from_extra_args(extra_args)
        publish_tps = False
        if tps_state is None and any(isinstance(child, RandomThinPlateSpline) for child in self.modules()):
            tps_state = _TPSFrameState()
            extra_args = _with_tps_state(extra_args, tps_state)
            publish_tps = True
        self.clear_state()
        for param in params:
            module = self.get_submodule(param.name)
            input = InputSequentialOps.transform(input, module=module, param=param, extra_args=extra_args)
            self._update_transform_matrix_by_module(module)
        if not is_exporting():
            self._params = params
        if publish_tps and tps_state is not None:
            tps_state.publish()
        return input

    def forward(
        self, input: torch.Tensor, params: Optional[List[ParamItem]] = None, extra_args: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Apply the policy to ``input`` and cache the parameters used.

        Args:
            input: Input tensor.
            params: Optional precomputed parameters. If omitted, parameters are
                sampled on-the-fly.
            extra_args: Optional overrides forwarded to child transforms.

        Returns:
            Augmented tensor.
        """
        if params is None:
            _, out_shape = self.autofill_dim(input, dim_range=(2, 4))
            params = self.forward_parameters(out_shape)

        return self.transform_inputs(input, params=params, extra_args=extra_args)

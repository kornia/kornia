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

import operator
import warnings
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union, cast

import torch
from torch import nn

import kornia.augmentation as K
from kornia.augmentation.base import _AugmentationBase, _BasicAugmentationBase
from kornia.augmentation.utils import override_parameters
from kornia.augmentation.utils.random import _generator_kwargs, _with_generator
from kornia.core import ImageModule
from kornia.core.mixin.image_module import ImageModuleMixIn
from kornia.core.ops import eye_like
from kornia.core.utils import is_exporting
from kornia.geometry.transform.affwarp import _side_to_image_size

from .base import ImageSequentialBase, _chain_transform_matrices
from .ops import _filter_child_options, _resolve_transform_params, _validate_extra_args
from .params import ParamItem, PatchParamItem

__all__ = ["ImageSequential"]

_RANDOM_APPLY_SUM_RULE_MESSAGE = (
    "`random_apply` samples with replacement when the drawn count is above the sum of `random_apply_weights`, so "
    "children repeat although they could fill the count. This is deprecated since kornia 0.9.1: a future minor release "
    "stops these repeats, which changes what the call selects for a given seed and how often each child runs. Weights "
    "that sum to at least the largest count give that behavior now (kornia#6114)."
)


class ImageModuleForSequentialMixIn(ImageModuleMixIn):
    _disable_features: bool = False

    @property
    def disable_features(self) -> bool:
        return self._disable_features

    @disable_features.setter
    def disable_features(self, value: bool = True) -> None:
        self._disable_features = value
        if value:
            self._output_image = None

    def disable_item_features(self, *args: nn.Module) -> None:
        for arg in args:
            if isinstance(arg, ImageModule):
                arg.disable_features = True


class ImageSequential(ImageSequentialBase, ImageModuleForSequentialMixIn):
    r"""Chain image augmentations and image-processing modules on one image tensor.

    ``output = ImageSequential(*modules)(input)`` runs selected children on an image tensor and stores their order and
    sampled Kornia augmentation parameters in ``_params`` for replay. Ordinary ``nn.Module`` children also run,
    but their internal randomness is not recorded; use :class:`~kornia.augmentation.container.AugmentationSequential`
    when masks, boxes or keypoints must receive the matching geometric transform.

    See the Convention block on :class:`~kornia.augmentation.AugmentationBase2D`.

    Args:
        *args : a list of kornia augmentation and image operation modules. An instance passed more than once runs
            at each position. Multiple mix-augmentation positions, including a repeated mix instance, require
            ``random_apply``: at most one mix position is selected per forward call.
        same_on_batch: apply the same transformation across the batch.
            If None, it will not overwrite the function-wise settings.
        keepdim: whether to keep the output shape the same as input (True) or broadcast it
            to the batch form (False). If None, it will not overwrite the function-wise settings.
        random_apply: randomly select children to apply in random order. The selection probability aligns to the
            ``random_apply_weights``. Selections repeat when the requested count is larger than the number of children
            that can be drawn: the children with a nonzero weight, mix augmentations not counted, plus one place when
            the count and the mix augmentations together reach the number of children, since a mix augmentation is then
            certain to take a place. With only mix children one of them is drawn, and with all weights 0 and no mix
            child nothing is.
            An int or a range that is not fixed to the number of children also repeats when the drawn count is larger
            than the sum of the weights. That rule is deprecated since kornia 0.9.1: the calls whose draw it changes
            emit a ``FutureWarning``, and a future minor release stops them repeating, which changes what they select
            for a given seed and how often each child runs. Weights that sum to at least the largest count give the
            future behavior now.
            If int, a fixed number of transformations will be selected.
            If (a,), x number of transformations (a <= x <= len(args)) will be selected.
            If (a, b), x number of transformations (a <= x <= b) will be selected.
            If True, the whole list of args will be processed as a sequence in a random order, whatever the scale of
            the weights, and so will a count fixed to the number of children. With a non-mix child of weight 0 or more
            than one mix augmentation, that count cannot be filled: children repeat and some may be left out.
            If False, the whole list of args will be processed as a sequence in original order.
        random_apply_weights: a one-dimensional sequence or tensor of selection weights for each operation. The
            length shall be as same as the number of operations. Multiplying the weights by a constant does not change
            the selection probabilities; it changes whether selections repeat only through the deprecated rule of
            ``random_apply``. Integer and boolean weights are converted to floating point. By default, operations are
            sampled uniformly.
        if_unsupported_ops: what ``inverse`` does on reaching a plain ``nn.Module``, which has no inverse:
            ``'raise'`` raises ``NotImplementedError`` naming it, before anything is inverted, and ``'skip'``
            leaves it applied and inverts the other members. Any other value raises ``ValueError``.

    Convention:
        - this container takes image tensors only. It has no ``data_keys``, so masks, boxes and keypoints go
          through :class:`~kornia.augmentation.container.AugmentationSequential` instead. It also carries no
          ``.transform_matrix`` attribute: the chained matrix is reachable through
          ``get_transformation_matrix``, which needs the recorded ``params=`` handed back to it. To use params
          from an older call or when the same module instance occurs more than once in the selected sequence,
          pass ``recompute=True`` to reconstruct each occurrence's matrix from its recorded parameters.
        - any ``nn.Module`` may sit in the chain next to the augmentations -- the modules of
          ``kornia.filters``, ``kornia.color`` and ``kornia.enhance`` among them. ``random_apply``
          samples ordinary members and mix augmentations through separate paths; a mix member's insertion
          does not honor its ordinary selection weight. Each selected member is recorded in ``_params``, but
          a plain module records a ``None`` payload: only augmentation members carry a parameter draw to replay.
        - ``inverse`` treats a plain ``nn.Module`` member according to ``if_unsupported_ops``, and a nested
          container according to its own setting. Augmentation children can still raise, for example a 3D
          geometric augmentation, while intensity and non-rigid augmentation children are left applied; the round
          trip is not in general the input.

    .. note::
        Transformation matrix returned only considers the transformation applied in ``kornia.augmentation`` module.
        Those transformations in ``kornia.geometry`` will not be taken into account.

    Note:
        The output cache retains a detached reference to the last tensor output and is omitted when pickled.
        Setting ``disable_features = True`` clears it.

    See Also:
        - :class:`~kornia.augmentation.container.AugmentationSequential`: also transforms aligned masks and annotations.
        - :class:`~kornia.augmentation.container.PatchSequential`: runs transforms on a regular patch grid.
        - :class:`~kornia.augmentation.container.VideoSequential`: runs transforms on videos.
        - :class:`~kornia.core.ImageSequential`: the core container of the same name, which records no parameters to
          replay and adds a ``to_onnx`` export.

    Examples:
        >>> _ = torch.manual_seed(77)
        >>> import kornia
        >>> input = torch.randn(2, 3, 5, 6)
        >>> aug_list = ImageSequential(
        ...     kornia.color.BgrToRgb(),
        ...     kornia.augmentation.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
        ...     kornia.filters.MedianBlur((3, 3)),
        ...     kornia.augmentation.RandomAffine(360, p=1.0),
        ...     kornia.enhance.Invert(),
        ...     kornia.augmentation.RandomMixUpV2(p=1.0),
        ...     same_on_batch=True,
        ...     random_apply=10,
        ... )
        >>> out = aug_list(input)
        >>> out.shape
        torch.Size([2, 3, 5, 6])

        Reproduce with provided params.
        >>> out2 = aug_list(input, params=aug_list._params)
        >>> torch.equal(out, out2)
        True

    Perform ``OneOf`` transformation with ``random_apply=1`` and ``random_apply_weights`` in ``ImageSequential``.

        >>> import kornia
        >>> input = torch.randn(2, 3, 5, 6)
        >>> aug_list = ImageSequential(
        ...     kornia.color.BgrToRgb(),
        ...     kornia.augmentation.ColorJiggle(0.1, 0.1, 0.1, 0.1, p=1.0),
        ...     kornia.filters.MedianBlur((3, 3)),
        ...     kornia.augmentation.RandomAffine(360, p=1.0),
        ...     random_apply=1,
        ...     random_apply_weights=[0.5, 0.3, 0.2, 0.5]
        ... )
        >>> out= aug_list(input)
        >>> out.shape
        torch.Size([2, 3, 5, 6])

    """

    def __init__(
        self,
        *args: nn.Module,
        same_on_batch: Optional[bool] = None,
        keepdim: Optional[bool] = None,
        random_apply: Union[int, bool, Tuple[int, int]] = False,
        random_apply_weights: Optional[Union[Sequence[float], torch.Tensor]] = None,
        if_unsupported_ops: str = "raise",
        disable_item_features: bool = True,
        disable_sequential_features: bool = False,
    ) -> None:
        if if_unsupported_ops not in ("raise", "skip"):
            raise ValueError(f"`if_unsupported_ops` must be either `raise` or `skip`. Got {if_unsupported_ops!r}.")
        if disable_item_features:
            self.disable_item_features(*args)
        if disable_sequential_features:
            self.disable_features = True
        super().__init__(*args, same_on_batch=same_on_batch, keepdim=keepdim)

        self.random_apply = self._read_random_apply(random_apply, len(args))
        if random_apply_weights is not None and len(random_apply_weights) != len(self):
            raise ValueError(
                "The length of `random_apply_weights` must be as same as the number of operations."
                f"Got {len(random_apply_weights)} and {len(self)}."
            )
        # ``torch.multinomial`` samples floating-point weights only, so integer or boolean weights are converted; a
        # tensor argument is tested against ``None`` rather than for its truth value, which is ambiguous.
        weights = torch.as_tensor(random_apply_weights) if random_apply_weights is not None else torch.ones(len(self))
        if weights.dim() != 1:
            raise ValueError(f"`random_apply_weights` must be one-dimensional. Got shape {tuple(weights.shape)}.")
        if not weights.is_floating_point():
            weights = weights.to(torch.get_default_dtype())
        self.random_apply_weights = weights
        self.if_unsupported_ops = if_unsupported_ops
        self._output_image = None

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_output_image", None)
        return state

    def _read_random_apply(
        self, random_apply: Union[int, bool, Tuple[int, int]], max_length: int
    ) -> Union[Tuple[int, int], bool]:
        """Process the scenarios for random apply."""
        requested = random_apply
        if isinstance(random_apply, bool) and random_apply is False:
            random_apply = False
        elif isinstance(random_apply, bool) and random_apply is True:
            random_apply = (max_length, max_length + 1)
        elif isinstance(random_apply, int):
            random_apply = (random_apply, random_apply + 1)
        elif (
            isinstance(random_apply, tuple)
            and len(random_apply) == 2
            and isinstance(random_apply[0], int)
            and isinstance(random_apply[1], int)
        ):
            random_apply = (random_apply[0], random_apply[1] + 1)
        elif isinstance(random_apply, tuple) and len(random_apply) == 1 and isinstance(random_apply[0], int):
            random_apply = (random_apply[0], max_length + 1)
        else:
            raise ValueError(f"Non-readable random_apply. Got {random_apply}.")
        if random_apply is not False and not (
            isinstance(random_apply, tuple)
            and len(random_apply) == 2
            and isinstance(random_apply[0], int)
            and isinstance(random_apply[1], int)
        ):
            raise AssertionError(f"Expect a tuple of (int, int). Got {random_apply}.")
        # The stored upper bound is exclusive. A negative count or an upper bound below the lower one used to fail
        # only at call time, in torch.multinomial or torch.randint.
        if random_apply is not False and (random_apply[0] < 0 or random_apply[1] <= random_apply[0]):
            raise ValueError(
                "random_apply must select a non-negative number of transformations, with the lower bound not above "
                f"the upper one. Got {requested}."
            )
        return random_apply

    def get_random_forward_sequence(self, with_mix: bool = True) -> Tuple[Iterator[Tuple[str, nn.Module]], bool]:
        """Get a forward sequence when random apply is in need.

        Whether the draw samples with replacement follows the ``random_apply`` argument's description, including its
        deprecated rule for counts above the sum of the weights.

        Args:
            with_mix: if to require a mix augmentation for the sequence.

        Note:
            Mix augmentations (e.g. RandomMixUp) will be only applied once even in a random forward.

        """
        if isinstance(self.random_apply, tuple):
            num_samples = int(
                torch.randint(
                    *self.random_apply,
                    (1,),
                    device=self._generator.device if self._generator is not None else None,
                    **_generator_kwargs(self._generator),
                ).item()
            )
        else:
            raise TypeError(f"random apply should be a tuple. Got {type(self.random_apply)}")

        multinomial_weights = self.random_apply_weights.clone()
        if self._generator is not None:
            multinomial_weights = multinomial_weights.to(self._generator.device)
        # Mix augmentation can only be applied once per forward
        mix_indices = self.get_mix_augmentation_indices(iter(self._modules.items()))

        multinomial_weights[mix_indices] = 0

        total_weight = multinomial_weights.sum().item()
        # Without replacement, torch.multinomial cannot draw more indices than there are nonzero weights, as its docs
        # say. A certain mix insertion below takes one place, so one place more than those can be filled without
        # replacement; the draw leaves that place to the insertion.
        num_nonzero = int(torch.count_nonzero(multinomial_weights).item())
        num_mix = len(mix_indices) if with_mix else 0
        mix_place = int(num_mix != 0 and num_mix + num_samples >= len(self))
        replacement = num_samples > num_nonzero + mix_place
        # A range fixed to the number of children is what True stores. It promises the whole list, so repeating a member
        # because of the weights' scale breaks that contract (#6114). Any other count keeps the sum rule until the
        # deprecation window closes, including a range's draw of the number of children, whose seeded run moves with
        # the rest of that range.
        if self.random_apply != (len(self), len(self) + 1):
            replacement = replacement or num_samples > total_weight
            self._warn_if_sum_rule_changes_a_draw(self.random_apply, total_weight, num_nonzero, num_mix)
        # A drawn count of 0 selects nothing, like all-zero weights; torch.multinomial rejects a count of 0.
        if total_weight == 0 or num_samples == 0:
            count = 0
            indices = torch.tensor([], device=multinomial_weights.device, dtype=torch.long)
        else:
            count = num_samples
            drawn = num_samples if replacement else min(num_samples, num_nonzero)
            indices = torch.multinomial(
                multinomial_weights, drawn, replacement=replacement, **_generator_kwargs(self._generator)
            )

        mix_added = False
        # Make the selection fair. A mix member takes one of the drawn places, so a drawn count of 0 adds none.
        if (
            with_mix
            and num_samples > 0
            and len(mix_indices) != 0
            and (
                torch.rand(
                    1,
                    device=self._generator.device if self._generator is not None else None,
                    **_generator_kwargs(self._generator),
                )
                < ((len(mix_indices) + count) / len(self))
            ).item()
        ):
            # Draw among the mix members only: an ordinary member with weight 0 is also 0 in
            # ``multinomial_weights`` and must not be inserted in their place.
            mix_mask = torch.zeros_like(multinomial_weights, dtype=torch.float32)
            mix_mask[mix_indices] = 1.0
            mix_idx = torch.multinomial(mix_mask, 1, **_generator_kwargs(self._generator))
            if len(indices) == 0:
                indices = mix_idx
            elif len(indices) < count:
                indices = torch.cat([indices, mix_idx])
            else:
                indices[-1] = mix_idx
            indices = indices[
                torch.randperm(
                    len(indices),
                    device=self._generator.device if self._generator is not None else None,
                    **_generator_kwargs(self._generator),
                )
            ]
            mix_added = True

        return self.get_children_by_indices(indices), mix_added

    def _warn_if_sum_rule_changes_a_draw(
        self, count_range: Tuple[int, int], total_weight: float, num_nonzero: int, num_mix: int
    ) -> None:
        """Warn if ``count_range``, with its exclusive end, holds a count whose draw the deprecated sum rule changes.

        The rule changes a drawn count above ``total_weight`` that the members can fill without repeating. Those counts
        run up to ``num_nonzero``, plus one when the certain mix place is open at that count, so the largest one in the
        range decides. A count of 1 does not change, since ``torch.multinomial`` draws it the same way with and without
        replacement, and neither do all-zero weights, which skip the draw. The whole range warns and not only the count
        drawn in this call: a seeded run moves at the first draw of such a count.

        This takes a few comparisons of values the draw has already read: no host conversion and no random number, so
        the unaffected path keeps its draw. The message is a constant, so the default filter prints it once per
        location.
        """
        drawable = num_nonzero + int(num_mix != 0 and num_mix + num_nonzero + 1 >= len(self))
        changes_up_to = min(count_range[1] - 1, drawable)
        if total_weight != 0 and changes_up_to > total_weight and changes_up_to >= max(count_range[0], 2):
            warnings.warn(_RANDOM_APPLY_SUM_RULE_MESSAGE, FutureWarning, stacklevel=3)

    def get_mix_augmentation_indices(self, named_modules: Iterator[Tuple[str, nn.Module]]) -> List[int]:
        """Get all the mix augmentations since they are label-involved.

        Special operations needed for label-involved augmentations.
        """
        # NOTE: MixV2 will not be a special op in the future.
        return [idx for idx, (_, child) in enumerate(named_modules) if isinstance(child, K.MixAugmentationBaseV2)]

    def get_forward_sequence(self, params: Optional[List[ParamItem]] = None) -> Iterator[Tuple[str, nn.Module]]:
        """Return the module sequence used for the current forward call.

        Args:
            params: Optional recorded parameters. When provided, the sequence is
                reconstructed from them.

        Returns:
            Iterator of ``(name, module)`` pairs.

        Raises:
            ValueError: More than one mix-augmentation position is present while ``random_apply`` is disabled,
                including when those positions share the same instance.
        """
        if params is None:
            # Mix augmentation can only be applied once per forward
            mix_indices = self.get_mix_augmentation_indices(iter(self._modules.items()))

            if self.random_apply:
                return self.get_random_forward_sequence()[0]

            if len(mix_indices) > 1:
                raise ValueError(
                    "Multiple mix augmentation positions are prohibited without enabling random_apply. "
                    f"Detected {len(mix_indices)} mix positions, including any repeated instances."
                )

            return iter(self._modules.items())

        return self.get_children_by_params(params)

    @_with_generator
    def forward_parameters(
        self, batch_shape: torch.Size, *, generator: torch.Generator | None = None
    ) -> List[ParamItem]:
        """Generate parameters for all modules in the chosen sequence.

        Args:
            batch_shape: Input batch shape.
            generator: Optional call-local stream; otherwise use the configured or global stream.

        Returns:
            Parameter list aligned with the execution order.
        """
        named_modules: Iterator[Tuple[str, nn.Module]] = self.get_forward_sequence()

        params: List[ParamItem] = []
        mod_param: Union[Dict[str, torch.Tensor], List[ParamItem]]
        for name, module in named_modules:
            if isinstance(module, (_AugmentationBase, K.MixAugmentationBaseV2, ImageSequentialBase)):
                mod_param = module.forward_parameters(batch_shape)
                param = ParamItem(name, mod_param)
            else:
                param = ParamItem(name, None)
            batch_shape = _get_new_batch_shape(param, batch_shape, module)
            params.append(param)
        return params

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
            recompute: whether to reconstruct each occurrence's matrix from its recorded parameters. Set to True
                for parameters from an older call or when the same module instance occurs more than once in the
                selected sequence. The default False uses each module's latest cached matrix.
            extra_args: Runtime options for recomputation. For 3D geometry, pass the same parameter and flag
                overrides as in the image call. For 2D geometry only flag overrides affect recomputation.

        Returns:
            the chained matrix, or ``None`` if no geometric module contributes one. Mixed floating matrices
            use their promoted dtype, even under autocast. For example, a float32 crop matrix and a
            float16 flip matrix compose in float32.
        """
        if params is None:
            raise NotImplementedError("requires params to be provided.")
        matrix, _ = self._matrix_and_canvas(input, params, recompute, extra_args)
        return matrix

    def _matrix_and_canvas(
        self,
        input: torch.Tensor,
        params: List[ParamItem],
        recompute: bool,
        extra_args: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Carry the working volume through nested crops so each matrix uses its own input canvas."""
        extra_args = _validate_extra_args(self, extra_args, params)
        named_modules: Iterator[Tuple[str, nn.Module]] = self.get_forward_sequence(params)
        res_mat: Optional[torch.Tensor] = None
        for (_, module), param in zip(named_modules, params):
            child_args = _filter_child_options(module, extra_args, param)
            if isinstance(module, (K.GeometricAugmentationBase2D, K.GeometricAugmentationBase3D)) and isinstance(
                param.data, dict
            ):
                ori_shape = input.shape
                # Ignore error for 5-dim video. Keep try/except: Dynamo on torch 2.5.1 cannot trace
                # contextlib.suppress, so it would break the graph under torch.compile.
                try:  # noqa: SIM105
                    input = module.transform_tensor(input)
                except ValueError:
                    pass
                # Standardize shape
                if recompute:
                    flags = override_parameters(module.flags, child_args, in_place=False)
                    draw = param.data
                    if isinstance(module, K.GeometricAugmentationBase3D):
                        draw = _resolve_transform_params(draw, child_args)
                    mat = module.generate_transformation_matrix(input, draw, flags)
                    # A 3D crop changes the canvas only when applied. The static path avoids a device read,
                    # and an empty gate takes the crop just as it does in the forward pass.
                    if isinstance(module, (K.CenterCrop3D, K.RandomCrop3D)) and (
                        (module.p == 1.0 and module.p_batch == 1.0) or bool(module._gate(draw).all())
                    ):
                        size = module.size if isinstance(module, K.CenterCrop3D) else flags["size"]
                        input = input.new_empty(()).expand(*input.shape[:-3], *size)
                    elif isinstance(module, K.GeometricAugmentationBase2D):
                        # Later matrices, such as a rotation about the center, are relative to the resized canvas.
                        input = _get_recomputed_canvas(param, input, module, flags)
                elif module.transform_matrix is not None:
                    mat = module.transform_matrix.to(device=input.device)
                else:
                    raise RuntimeError(f"{module}._transform_matrix is None while `recompute=False`.")
                res_mat = mat if res_mat is None else _chain_transform_matrices(mat, res_mat)
                # keepdim restores the input rank of the canvas. Matrices always have a batch dimension.
                input = module.transform_output_tensor(input, ori_shape)
            elif isinstance(module, ImageSequentialBase):
                if isinstance(module, K.AugmentationSequential) and not recompute:
                    _mat = module.transform_matrix
                    if _mat is not None:
                        _mat = _mat.to(device=input.device)
                elif (
                    recompute
                    and isinstance(module, ImageSequential)
                    and type(module).get_transformation_matrix is ImageSequential.get_transformation_matrix
                    and isinstance(param.data, list)
                ):
                    # Reuse the canvas from this draw, including nested overrides. Respect custom matrix methods.
                    _mat, canvas = module._matrix_and_canvas(input, param.data, recompute, child_args)
                    input = canvas
                else:
                    maybe_param_data = cast(Optional[List[ParamItem]], param.data)
                    _mat = module.get_transformation_matrix(
                        input, maybe_param_data, recompute=recompute, extra_args=child_args
                    )
                # A nested ImageSequential without geometry has no matrix. Its 2D identity cannot compose
                # with a 3D crop, and an absent transform leaves the chain unchanged.
                if _mat is not None:
                    res_mat = _mat if res_mat is None else _chain_transform_matrices(_mat, res_mat)
            elif recompute and isinstance(module, K.RandomMosaic):
                # A mosaic has no matrix of its own, but it can change the canvas.
                flags = override_parameters(module.flags, child_args, in_place=False)
                input = _get_recomputed_canvas(param, input, module, flags)
        return res_mat, input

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

        Raises:
            NotImplementedError: if ``if_unsupported_ops`` is ``'raise'`` and ``params`` records a plain
                ``nn.Module``, which has no inverse.
        """
        if self.if_unsupported_ops == "raise":
            # Checked before inverting anything, so a raise never leaves a partial inverse behind.
            invertible = (_BasicAugmentationBase, ImageSequentialBase, K.auto.operations.OperationBase)
            for name, module in self.get_forward_sequence(params):
                if not isinstance(module, invertible):
                    raise NotImplementedError(
                        f"Cannot invert `{name}` ({type(module).__name__}): a plain `nn.Module` has no inverse, "
                        "so the result would keep it applied. Pass `if_unsupported_ops='skip'` to invert the "
                        "other members and leave it in place."
                    )
        return super().inverse_inputs(input, params, extra_args=extra_args)

    # TODO: Make this as a class property to avoid running every time.
    def is_intensity_only(self, strict: bool = True) -> bool:
        """Check if all transformations are intensity-based.

        Args:
            strict: if strict is False, it will allow non-augmentation Modules to be passed.
                e.g. `kornia.enhance.AdjustBrightness` will be recognized as non-intensity module
                if strict is set to True.

        Note: patch processing would break the continuity of labels (e.g. bbounding boxes, masks).

        """
        for arg in self.children():
            if isinstance(arg, ImageSequential):
                if not arg.is_intensity_only(strict):
                    return False
            elif strict and not isinstance(arg, K.IntensityAugmentationBase2D):
                # disallow non-registered ops if in strict mode
                # TODO: add an ops register module
                return False
        return True

    def __call__(
        self,
        *inputs: Any,
        input_names_to_handle: Optional[List[Any]] = None,
        output_type: Literal["pt", "numpy", "pil"] = "pt",
        **kwargs: Any,
    ) -> Any:
        """Overwrite the __call__ function to handle various inputs.

        Args:
            inputs: Inputs to operate on.
            input_names_to_handle: List of input names to convert.
                If None, convert every tensor, NumPy array and PIL image argument, and load a string as an image
                path only if it is the first positional argument.
            output_type: Desired output type ('pt', 'numpy', or 'pil').
            kwargs: Additional arguments.

        Returns:
            Callable: Decorated function with converted input and output types.

        """
        # Wrap the forward method with the decorator
        if not self._disable_features:
            self._check_output_type(output_type)
            # run the forward pass in tensor mode, cache that tensor for ``.show()`` / ``.save()``, and convert the
            # output to ``output_type`` only afterwards, so the helpers never receive a NumPy array or PIL images
            tensor_output = self._call_converted(
                super().__call__, inputs, kwargs, input_names_to_handle, "pt", signature_source=self.forward
            )
            self._store_output_image(self._convert_output(tensor_output, "pt"), "pt")
            _output_image = self._convert_output(tensor_output, output_type)
        else:
            _output_image = super().__call__(*inputs, **kwargs)
        return _output_image


def _get_recomputed_canvas(
    param: ParamItem, input: torch.Tensor, module: nn.Module, flags: Dict[str, Any]
) -> torch.Tensor:
    """Stand in for the image after one 2D operation, with the size that operation gives it in the forward pass.

    ``flags`` are the effective ones, including runtime overrides. Only the shape of the result is meaningful.
    """
    batch_shape = input.shape
    always = (K.PadTo, K.RandomMosaic)
    sized = (K.CenterCrop, K.RandomCrop, K.RandomResizedCrop, K.Resize, K.LongestMaxSize, K.SmallestMaxSize, *always)
    applied = isinstance(module, always) or (module.p == 1.0 and module.p_batch == 1.0)
    if is_exporting() and not applied:
        # An exported graph cannot follow the draw, so it keeps the size from before the operation.
        return input
    size = flags.get("output_size" if isinstance(module, K.RandomMosaic) else "size")
    if isinstance(module, K.CenterCrop) and flags["cropping_mode"] == "resample":
        size = module.size  # The resample path ignores a runtime ``size``.
    if (
        size is None
        or not isinstance(module, sized)
        # A subclass may sample its own size, unless the call overrides it.
        or (type(module) not in sized and size == module.flags.get("size"))
        # A resize to one side takes its output size from the recorded parameters, which an override does not change.
        or (isinstance(size, int) and (size, flags["side"]) != (module.flags["size"], module.flags["side"]))
    ):
        shape = _get_new_batch_shape(param, batch_shape, module)
    else:
        if isinstance(size, int):
            size = _side_to_image_size(size, batch_shape[-2], batch_shape[-1], flags["side"])
        elif isinstance(module, K.PadTo) and not flags.get("crop_if_exceeds", True):
            size = [max(old, new) for old, new in zip(batch_shape[-2:], size)]
        shape = torch.Size([*batch_shape[:-2], *size])
        # Read the gate last, and only when the size changes: the read synchronizes with the device and stops
        # ``fullgraph=True``.
        if not (applied or shape == batch_shape or bool(module._gate(cast(Dict[str, torch.Tensor], param.data)).all())):
            return input
    # Under export, comparing the sizes would fix a dynamic dimension.
    if not is_exporting() and shape == batch_shape:
        return input
    return input.new_zeros(()).expand(shape)


def _get_new_batch_shape(param: ParamItem, batch_shape: torch.Size, module: Optional[nn.Module] = None) -> torch.Size:
    """Get the new batch shape if the augmentation changes the image size.

    Note:
       Augmentations that change the spatial size provide `output_size` with shape (B, spatial_dims).
       `PadTo` and `RandomMosaic(output_size=...)` provide none, so their configured size is used; with
       `crop_if_exceeds=False`, `PadTo` keeps a dimension that is already larger.
       Empty crops and resizes have no sampled output-size rows, so their configured size is used,
       whatever their probability: an empty gate takes the transformed branch, as the image
       forward does (#4429).

    """
    data = param.data
    if data is None:
        return batch_shape

    # PatchSequential changes the image shape through its own padding/cropping, including when it is empty.
    # Its parameters describe operations on individual patches and cannot encode this image-level change.
    if module is not None:
        from .patch import PatchSequential

        if isinstance(module, PatchSequential):
            if module.padding == "valid":
                # Crop the last two dimensions to a multiple of the grid; video containers track 5-D shapes.
                rows, columns = module.grid_size
                new_batch_shape = list(batch_shape)
                new_batch_shape[-2] -= new_batch_shape[-2] % rows
                new_batch_shape[-1] -= new_batch_shape[-1] % columns
                return torch.Size(new_batch_shape)
            return batch_shape

    # If data is a list, process all subitems (exit early if all subitems are None)
    if isinstance(data, list):
        if data and isinstance(data[0], PatchParamItem):
            # Patch children transform patches in place; their output_size does not change the image size.
            return batch_shape
        children = module._modules if module is not None else {}
        for p in data:
            batch_shape = _get_new_batch_shape(p, batch_shape, children.get(p.name))
        return batch_shape

    # PadTo and RandomMosaic(output_size=...) return their configured size (PadTo(crop_if_exceeds=False): at least
    # the input size) but emit no ``output_size``.
    # No branch below matches them, so the final return passes the updated shape on.
    if isinstance(module, (K.PadTo, K.RandomMosaic)):
        size = module.flags["size" if isinstance(module, K.PadTo) else "output_size"]
        if size is not None:
            new_batch_shape = list(batch_shape)
            dims = [operator.index(dim) for dim in size]
            if isinstance(module, K.PadTo) and not module.flags.get("crop_if_exceeds", True):
                # A dimension already larger than the target is kept, not cropped.
                dims = [max(old, dim) for old, dim in zip(new_batch_shape[-len(dims) :], dims)]
            new_batch_shape[-len(dims) :] = dims
            batch_shape = torch.Size(new_batch_shape)

    if (
        batch_shape[0] == 0
        and isinstance(module, _AugmentationBase)
        and ("output_size" in data or isinstance(module, (K.RandomCrop, K.CenterCrop, K.RandomResizedCrop, K.Resize)))
    ):
        # Match the image forward: an empty gate takes the transformed branch under any probability,
        # including Resize's p_batch setting (#4429).
        size = module.flags.get("size")
        if size is None:
            return batch_shape
        if isinstance(module, K.Resize) and isinstance(size, int):
            size = _side_to_image_size(size, batch_shape[-2], batch_shape[-1], module.flags["side"])
        new_batch_shape = list(batch_shape)
        new_batch_shape[-len(size) :] = [operator.index(dim) for dim in size]
        return torch.Size(new_batch_shape)

    # Carefully avoid evaluating expression multiple times; batch_prob is often a 1-element torch.Tensor
    if "output_size" in data:
        size = getattr(module, "flags", {}).get("size") if module is not None else None
        # Fixed, always-applied crops and resizes also use this static path in eager/compile: reading their gate and
        # output-size tensors would synchronize with the device, and recent torch versions cannot compile those reads
        # with ``fullgraph=True``.
        # A subclass of a 2D one may sample its own size, so it keeps reading the sampled size.
        resizes = (K.Resize, K.LongestMaxSize, K.SmallestMaxSize)
        static_size = (
            (
                type(module) in (K.CenterCrop, K.RandomCrop, K.RandomResizedCrop, *resizes)
                or isinstance(module, (K.CenterCrop3D, K.RandomCrop3D))
            )
            and module.p == 1.0
            and module.p_batch == 1.0
            # ``CenterCrop`` draws its window from the attribute, which can be reassigned.
            and getattr(module, "size", size) == size
            and (
                type(module) in resizes
                if isinstance(size, int)
                else size is not None and all(isinstance(dim, int) for dim in size)
            )
        )
        if is_exporting() or static_size:
            # The sampled ``output_size`` is an unbacked tensor under export (no python int for
            # ``torch.Size``). Use the module's static ``flags["size"]`` — known at construction —
            # so the tracked shape stays correct for a *subsequent* shape-dependent child (e.g. a
            # resample-mode crop after a resize). Fall back to leaving the shape unchanged when the
            # size isn't statically available.
            # Export must not propagate the cropped canvas of a statically skipped 3D crop.
            # Intermediate probabilities still require data-dependent control flow in forward.
            if size is None or (isinstance(module, (K.CenterCrop3D, K.RandomCrop3D)) and module.p_batch == 0.0):
                return batch_shape
            if isinstance(module, K.Resize) and isinstance(size, int):
                size = _side_to_image_size(size, batch_shape[-2], batch_shape[-1], module.flags["side"])
            new_batch_shape = list(batch_shape)
            # ``operator.index`` would pin a symbolic size from a dynamic-shape export to its example value.
            new_batch_shape[-data["output_size"].shape[-1] :] = [
                dim if isinstance(dim, torch.SymInt) else operator.index(dim) for dim in size
            ]
            return torch.Size(new_batch_shape)
        # Inline check for common PyTorch float torch.Tensor case
        batch_prob = data.get("batch_prob", None)
        if batch_prob is None:
            # batch_prob missing, fallback do not update shape
            return batch_shape
        # Avoid repeated indexing, always fetch scalar efficiently
        prob = batch_prob.item() if batch_prob.numel() == 1 else batch_prob[0].item()
        if prob <= 0.5:
            return batch_shape
        # The generator declares how many spatial axes it changes (H/W or D/H/W).
        new_batch_shape = list(batch_shape)
        new_batch_shape[-data["output_size"].shape[-1] :] = data["output_size"][0]
        return torch.Size(new_batch_shape)

    return batch_shape

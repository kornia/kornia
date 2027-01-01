Base Classes
============

.. meta::
   :description: The Base Classes module in Kornia provides foundational classes for creating new image transformations. It supports rigid (e.g., affine) and non-rigid (e.g., cut-out) augmentations, with predefined routines for sampling, applying, and reversing transformations.

.. currentmodule:: kornia.augmentation

These are the base classes for creating a new transform on top of the predefined routine of `kornia.augmentation`.
Any given augmentation can be classified as either rigid (e.g. affine transformations that
manipulate images with a standard transformation matrix) or non-rigid (e.g. cutting out a random area). At the
image level, Kornia provides `GeometricAugmentationBase2D` for rigid transformations that modify the geometric
location of image pixels, `IntensityAugmentationBase2D` for transformations that preserve pixel locations, and the
generic `AugmentationBase2D`, which allows more freedom for customized augmentation design.

The Base-Class Hierarchy
------------------------

The bases form a chain, each layer adding one concern and shared by several subclasses — so pick the
*shallowest* base that already does what you need:

.. code-block:: text

   nn.Module
   └─ _BasicAugmentationBase          parameter sampling + the forward skeleton
      ├─ _AugmentationBase            dispatch to image / mask / box / keypoint / class data keys
      │  ├─ AugmentationBase2D        2D tensor validation  (subclass for a fully custom 2D op)
      │  │  └─ RigidAffineAugmentationBase2D     transform-matrix machinery
      │  │     ├─ IntensityAugmentationBase2D    intensity ops — override apply_transform
      │  │     └─ GeometricAugmentationBase2D    warp ops — also override compute_transformation
      │  └─ AugmentationBase3D … (the 3D mirror of the 2D chain)
      └─ MixAugmentationBaseV2        mix ops (MixUp / CutMix) — bypass the per-key dispatch

Each level is a distinct, reused axis (sampling, data-key dispatch, 2D vs 3D, rigid-matrix vs free-form,
intensity vs geometric); the four ``*Base2D`` classes are public API that external code subclasses.
For a custom augmentation, subclass ``IntensityAugmentationBase2D`` or ``GeometricAugmentationBase2D``.

The Predefined Augmentation Routine
-----------------------------------

Kornia augmentations generally follow a `sample-apply` routine.

- `sample`: Kornia aims at flexible tensor-level augmentations that augment every image in a batch with
  different parameters and probabilities. The sampling step first draws a set of random
  parameters. The sampled augmentation state is then stored in the ``_params`` attribute of the augmentation,
  for replay. Application-time draws can require additional RNG control; see the reproducibility notes below.
- `apply`: with the generated (or user-provided) parameters, the augmentation is performed accordingly.
  Apart from transforming image tensors, Kornia also supports inverse operations that revert the transform,
  and transforms of other data modalities (`data keys` in Kornia) such as masks, keypoints, and bounding boxes.
  These features depend on the concrete operation and its data-key handlers. `AugmentationSequential` passes the
  matrix of the call's parameters to the mask, box and keypoint handlers of geometric children and of custom
  `RigidAffineAugmentationBase2D` subclasses, recomputing it from replayed ``params`` that the child did not last
  apply to an image or that were edited since. Inference tensors have no version counter. An in-place edit of an ordinary saved inference parameter is not seen;
  replace that tensor instead. Explicit inference parameter overrides are copied and compared on eager replay.
  `RandomElasticTransform` and `RandomThinPlateSpline` have dedicated keypoint and box handlers without a matrix. A
  forward call through a pipeline containing `RandomFisheye` or `RandomGridDistortion` refuses keypoint and box data
  keys. The container does not call the box and
  keypoint handlers of a custom child that subclasses `AugmentationBase2D` directly, so those keys come back
  unchanged; subclass `GeometricAugmentationBase2D` to move them
  (`#4420 <https://github.com/kornia/kornia/issues/4420>`_).

.. _augmentation-empty-batches:

Empty image batches
-------------------

An empty batch has ``B = 0``: ``(0, C, H, W)`` for images or ``(0, C, D, H, W)`` for volumes.
Its output keeps the zero batch dimension and has the configured output geometry. Crops and resizes return
their configured spatial size even at ``p=0``: there are no samples to skip. For a nonempty batch, a gate
that skips the whole batch keeps the input canvas instead.

This does not bypass crop-size checks. For example, ``RandomCrop((9, 10), p=0)`` raises ``ValueError``
for an empty ``(0, 3, 8, 10)`` input because the crop exceeds the input canvas. Setting
``pad_if_needed=True`` pads the canvas so that this crop fits.

.. code-block:: python

   import torch
   import kornia.augmentation as K

   images = torch.empty(0, 3, 8, 10)
   crop = K.RandomCrop((4, 6), p=0.0)
   cropped = crop(images)                     # shape (0, 3, 4, 6)
   replay = crop(images, params=crop._params)  # the same empty output shape

The additional contracts are:

- **Masks:** supported image/mask pipelines keep the empty mask on the image's output canvas, including after
  a shape-changing crop or resize.
- **Mix labels:** ``RandomMixUpV2`` returns class data of shape ``(0, 3)``; ``RandomCutMixV2`` keeps its mix axis,
  giving ``(num_mix, 0, 3)``. Transplantation takes its driving label mask along with the empty image, and its
  recorded ``forward_input_shape`` describes that mask.
- **Dissolving:** ``RandomDissolving`` skips diffusion inference for an empty image batch. Construction still has
  its normal model and optional-dependency requirements.
- **Containers:** image, augmentation, video and patch sequences preserve the zero batch dimension.
- **Inverse:** an empty 2D geometric inverse restores the recorded spatial size when
  ``forward_input_shape`` is available. This is not a guarantee for every container:
  ``PatchSequential.inverse`` returns its input unchanged for intensity-only pipelines, so pixels removed
  by ``padding="valid"`` are not restored. For example, a 5-by-5 input on a 2-by-2 patch grid remains
  4-by-4 after the forward and inverse calls. Geometric patch pipelines raise ``NotImplementedError``
  on inverse.

Custom Augmentation Classes
---------------------------

`IntensityAugmentationBase2D` supplies an identity matrix and default passthrough handlers for most annotations.
Subclasses can override these defaults: `RandomErasing` zero-fills the erased mask region. Direct and container
calls pass masks, boxes, and keypoints through unchanged unless a subclass overrides
`apply_transform_mask`, `apply_transform_box`, or `apply_transform_keypoint`.
`GeometricAugmentationBase2D` supplies the dispatch used for geometric coordinate transformations.

For a geometric operation, implement `compute_transformation` and `apply_transform`. Supporting image inversion
also requires `inverse_transform`; the base provides matrix inversion.

.. autoclass:: GeometricAugmentationBase2D

   .. automethod:: compute_transformation
   .. automethod:: apply_transform
   .. automethod:: compute_inverse_transformation
   .. automethod:: inverse_transform

For `IntensityAugmentationBase2D`, the user only needs to override `apply_transform`.

.. autoclass:: IntensityAugmentationBase2D

   .. automethod:: apply_transform

The most common case is a pixel-wise augmentation with a random per-sample parameter. Subclass
`IntensityAugmentationBase2D`, declare a parameter generator in ``__init__``, and read the sampled
value in `apply_transform`:

.. code-block:: python

   from typing import Any, Dict, Optional

   import torch
   from torch import Tensor

   from kornia.augmentation import IntensityAugmentationBase2D
   from kornia.augmentation import random_generator as rg

   class RandomAddValue(IntensityAugmentationBase2D):
       """Add a per-sample value drawn uniformly from ``add_range``."""

       def __init__(self, add_range=(0.0, 0.2), same_on_batch=False, p=1.0, keepdim=False):
           super().__init__(p=p, same_on_batch=same_on_batch, keepdim=keepdim)
           # A PlainUniformGenerator sampler is a 4-tuple ``(range, name, center, bound)``:
           # sample a value inside ``range`` and expose it as ``params[name]``. ``center`` and
           # ``bound`` (``None`` here) are optional constraints for centered/bounded ranges.
           self._param_generator = rg.PlainUniformGenerator((add_range, "add", None, None))

       def apply_transform(
           self, input: Tensor, params: Dict[str, Tensor], flags: Dict[str, Any],
           transform: Optional[Tensor] = None,
       ) -> Tensor:
           # ``params["add"]`` has shape ``(B,)`` — reshape to broadcast over C, H, W.
           add = params["add"].to(input).view(-1, 1, 1, 1)
           return input + add

   aug = RandomAddValue((0.0, 0.2), p=1.0)
   out = aug(torch.rand(4, 3, 32, 32))                       # a different value per sample
   again = aug(torch.rand(4, 3, 32, 32), params=aug._params)  # reuse the recorded draw

Static (non-random) configuration goes in ``self.flags`` (a plain dict), read from the ``flags``
argument of `apply_transform`. A custom augmentation works standalone and inside
`AugmentationSequential` with no extra wiring.

For a rigid **geometric** augmentation, implement `compute_transformation` to return the
``(B, 3, 3)`` matrix and `apply_transform` to implement the corresponding image operation.
The geometric base propagates the matrix to boxes and keypoints; mask processing uses its mask handler.
The following example only illustrates the method signatures, not an invertible geometric warp:

.. code-block:: python

   from typing import Any, Dict, Optional

   import torch
   from torch import Tensor

   from kornia.augmentation import GeometricAugmentationBase2D
   from kornia.augmentation import random_generator as rg
   from kornia.core.ops import eye_like

   class MyRandomTransform(GeometricAugmentationBase2D):

      def __init__(
         self,
         factor=(0., 1.),
         same_on_batch: bool = False,
         p: float = 1.0,
         keepdim: bool = False,
      ) -> None:
         super().__init__(p=p, same_on_batch=same_on_batch, keepdim=keepdim)
         self._param_generator = rg.PlainUniformGenerator((factor, "factor", None, None))

      def compute_transformation(self, input, params, flags):
         # return the (B, 3, 3) transform matrix for this augmentation
         # identity shown only to illustrate the required matrix shape
         return eye_like(3, input)

      def apply_transform(
         self, input: Tensor, params: Dict[str, Tensor], flags: Dict[str, Any], transform: Optional[Tensor] = None
      ) -> Tensor:
         factor = params["factor"].to(input).view(-1, 1, 1, 1)
         return input * factor

For non-rigid augmentations, the user may implement the `apply_transform*` and `apply_non_transform*` APIs
as needed. Specifically, `apply_transform*` applies to the elements of a batch that are selected for augmentation,
while `apply_non_transform*` applies to the elements that are skipped. For example, a crop operation changes the size
of the selected elements, so the skipped elements must be resized as well to keep the whole batch tensor at one size.

.. autoclass:: AugmentationBase2D

   .. automethod:: apply_transform
   .. automethod:: apply_non_transform
   .. automethod:: apply_transform_mask
   .. automethod:: apply_non_transform_mask
   .. automethod:: apply_transform_box
   .. automethod:: apply_non_transform_box
   .. automethod:: apply_transform_keypoint
   .. automethod:: apply_non_transform_keypoint
   .. automethod:: apply_transform_class
   .. automethod:: apply_non_transform_class

`RigidAffineAugmentationBase2D` sits between `AugmentationBase2D` and the two rigid bases. It adds the
transform-matrix machinery — `compute_transformation` and the `transform_matrix` attribute — but no `inverse`.

.. autoclass:: RigidAffineAugmentationBase2D

   .. automethod:: compute_transformation

The 3D bases provide analogous shape, matrix and data-key machinery; see :class:`AugmentationBase3D` for their
contract, including the missing inverse.

.. autoclass:: AugmentationBase3D

.. autoclass:: RigidAffineAugmentationBase3D

.. autoclass:: GeometricAugmentationBase3D

.. autoclass:: IntensityAugmentationBase3D

Mix augmentations derive from `MixAugmentationBaseV2` and have their own forward and data-key contracts.
Some combine different samples; `RandomJigsaw` rearranges patches within each image. Label and box handling
are class-specific: `RandomMixUpV2` accepts class labels, while `RandomMosaic` accepts boxes but does not
implement class-label transforms. `RandomTransplantation` and `RandomTransplantation3D` require a segmentation
mask; a mask-only call needs ``data_keys=["mask"]``. The 3D transplantation class also inherits
`AugmentationBase3D`.

.. autoclass:: MixAugmentationBaseV2

Some Further Notes
------------------

Probabilities
^^^^^^^^^^^^^
:class:`AugmentationBase2D` states the ``p`` / ``p_batch`` model. Every augmentation honours ``p_batch``, and it can
be set as an attribute (``aug.p_batch = 0.5``). Only `RandomHorizontalFlip`, `RandomVerticalFlip`,
`RandomTransplantation` and `RandomTransplantation3D` also take it in the constructor. A concrete constructor can map
its public ``p`` to either gate: `RandomMixUpV2` gates the batch and `RandomJigsaw` individual samples. When
``0 < p_batch < 1``, the base draws the batch Bernoulli before the per-sample gate; endpoints skip that draw, and
``p=1.0, p_batch=0.0`` selects no sample.

With static ``p=1.0, p_batch=1.0`` every sample is transformed: a ``batch_prob`` put into ``params`` is not consulted
by the image, the transformation matrix, the labels or ``inverse``, in eager and compiled runs alike
(`#5585 <https://github.com/kornia/kornia/issues/5585>`_). Pass ``p < 1`` to skip samples by hand.

Random Generators
^^^^^^^^^^^^^^^^^
To get an automatically generated ``__repr__`` that lists all custom parameters, implement
``_param_generator`` by inheriting from ``RandomGeneratorBase`` to generate the random parameters, and
put all static parameters inside ``self.flags``. You can take advantage of ``PlainUniformGenerator`` to
generate simple uniform parameters with less boilerplate code.

Random Reproducibility
^^^^^^^^^^^^^^^^^^^^^^
See :class:`AugmentationBase2D` for where parameters are sampled and what ``params=`` replays, and
:doc:`/get-started/conventions` for seeding, worker seeds and consumption order.

Serialization
^^^^^^^^^^^^^
- Several constructors that accept ``nn.Parameter`` ranges propagate gradients to them.
- A ``kornia.augmentation.auto`` policy pickles when every operation wrapper in it does, and a wrapper does when
  its magnitude mapping is picklable; the built-in mappings are.
- :class:`AugmentationBase2D` covers the range buffers in ``state_dict()``, and
  :class:`RigidAffineAugmentationBase2D` what a lazily built matrix keeps.

Explicit random streams
-----------------------

Built-in 2D/3D augmentations and image, video, patch and augmentation containers support a persistent
stream via ``set_generator`` and a temporary stream via ``generator=`` on forward or parameter sampling.
A container passes its stream to its built-in augmentation children, including random order selection.
The call-local stream restores the previous child streams even if the call raises.

.. code-block:: python

   import torch
   import kornia.augmentation as K

   image = torch.linspace(0, 1, 128).reshape(2, 1, 8, 8)
   generator = torch.Generator(device="cpu").manual_seed(123)
   aug = K.RandomAffine(45.0).set_generator(generator)
   augmented = aug(image)
   # A different stream for this call only; the persistent stream is not consumed.
   augmented = aug(image, generator=torch.Generator().manual_seed(456))
   # Compile a deterministic application separately from eager parameter sampling.
   params = aug.forward_parameters(image.shape, generator=generator)

Generators must match the sampling device, normally CPU regardless of the image's device.
``.to()`` does not move a generator. Its state is not included in ``state_dict``: persist it with
``generator.get_state()`` and restore it with ``generator.set_state()``. PyTorch does not guarantee
identical draws across devices or releases.

With a stream bound, every built-in sampler draws on that stream's device. A few samplers build their
bounds from host-side constants, so the ``None`` path keeps drawing them on CPU even under
``set_rng_device_and_dtype("cuda")``. Generator-free calls retain their sampling devices, draw order
and seeded results. An explicit CUDA stream also controls the draws that normally use the CPU stream,
so it need not reproduce a globally seeded run that mixes CPU and CUDA draws.

A DataLoader worker must receive its own appropriately seeded generator. The workers inherit a copy of the
persistent stream, so without a fix each worker replays the same draws; copy the state to every worker and
they all stay duplicated. Seed a fresh generator per worker from the worker's own seed:

.. code-block:: python

   def worker_init_fn(worker_id):
       info = torch.utils.data.get_worker_info()
       info.dataset.aug.set_generator(torch.Generator().manual_seed(info.seed))

   loader = torch.utils.data.DataLoader(dataset, num_workers=2, worker_init_fn=worker_init_fn)

``info.seed`` differs per worker, so each worker samples its own stream while the global RNG is left alone.

This first implementation covers built-in parameter/noise samplers and the standard containers.
Auto-augmentation policies, model presets and ``RandomDissolving`` reject explicit streams before sampling; their learned
probability/model sampling requires separate work. Custom augmentations and arbitrary ``nn.Module`` children
must explicitly use the supplied stream themselves; ``set_generator`` does not intercept arbitrary torch
calls. Use eager parameter sampling with an explicit generator and replay recorded parameters when compiling
or exporting a transform. As with their recorded call state, simultaneous calls to the same augmentation
instance are not supported; independent instances with independent generators can run concurrently.

Keyword overrides
^^^^^^^^^^^^^^^^^

Augmentation calls and inverses accept keyword overrides for their existing sampled parameters and flags.
Unknown names emit ``FutureWarning`` and are ignored; they will raise ``TypeError`` in a future release. ``save_kwargs=True`` records
parameter overrides in ``_params``; flags remain call-local and must be passed again when replaying parameters.
Container ``extra_args`` are checked against the options supported by any descendant and forwarded only to
children that support them. The default mask options ``resample``, ``align_corners`` and ``antialias`` are
also accepted for pipelines without interpolation. Unknown container options emit the same warning.
:class:`~kornia.augmentation.AugmentationSequential` checks the options of a data key only in calls that pass that
data key. A forward call always keeps the ``INPUT`` options, since its matrix collection reads them.
Rigid annotation handlers inherit the effective image parameter draw unless that label key explicitly
overrides a parameter. These inherited values are call-local: a label's ``save_kwargs=True``
saves only that label's explicit parameter overrides, not the image's temporary overrides.
In a multi-key container, label saves are published after successful dispatch (including all deferred
mask-list samples), in data-key dispatch order. If several label keys explicitly save the same parameter,
the last such write wins; the other labels still use their own effective draw during that call.
TPS coordinate annotations instead share the authoritative image controls, which only the image
dispatch may save.

Validation does not expand which overrides a method consumes: matrix recomputation continues to consume
flag overrides only, and policy image operations retain their existing override behavior. Shared options
are filtered at each nested child boundary for forward, inverse and matrix traversal alike.

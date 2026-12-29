.. meta::
   :description: Install Kornia for PyTorch, warp an image and a mask together, and find guides for geometry, feature matching and image processing.

.. _kornia-docs-home:

Kornia for PyTorch
==================

.. rst-class:: kornia-index-links

|docs-version| · :doc:`Installation options <get-started/installation>` · :doc:`API reference <api>` · :doc:`Tensor conventions <get-started/conventions>`

.. raw:: html

   <form class="kornia-search" action="search.html" role="search" aria-label="Documentation">
     <input type="search" name="q" placeholder="Search the docs and API" aria-label="Search the docs and API" required>
     <button type="submit">Search all docs</button>
   </form>

.. code-block:: shell

   pip install kornia

Warp an image and its mask together
-----------------------------------

Pass both tensors to the same transform. Kornia samples one grid per image and uses nearest-neighbor
sampling for the mask so class IDs stay intact.

.. code-block:: python

   import torch
   import kornia.augmentation as K

   mask = torch.zeros(1, 1, 128, 128)
   mask[:, :, 32:96, 24:104] = 1
   image = mask.repeat(1, 3, 1, 1)

   warp = K.AugmentationSequential(
       K.RandomGridDistortion(
           num_steps=5, distort_limit=0.65, p=1.0
       ),
       data_keys=["input", "mask"],
   )
   image_out, mask_out = warp(image, mask)
   print(image_out.shape, mask_out.shape)

The output shapes are ``(1, 3, 128, 128)`` and ``(1, 1, 128, 128)``. The warp changes on each call.
See :class:`~kornia.augmentation.RandomGridDistortion` or
`try the tram example <https://www.kornia.org/#augmentation>`_.

.. _features:

Guides
------

- :doc:`Augment a batch <applications/image_augmentations>` or :doc:`match two views <applications/image_matching>`.
- :doc:`Align images <applications/image_registration>` or :doc:`stitch a panorama <applications/image_stitching>`.
- :doc:`Explore geometry <geometry>`, :doc:`camera conventions <get-started/camera-conventions>` and :doc:`perspective transforms <geometry.transform>`.
- :doc:`Browse pretrained models <models/index>` or `run a tutorial <https://www.kornia.org/tutorials/>`_.

.. _when-to-use-kornia:

When to use Kornia
------------------

Use Kornia for batched vision operations that stay on the same device as your PyTorch model.
Check :doc:`differentiability <get-started/differentiability>`,
:doc:`GPU acceleration <get-started/gpu-acceleration>` and
:doc:`compilation and export support <get-started/export-support>` for your pipeline.

:doc:`About Kornia <about>` · :doc:`Community and support <community/index>` · :doc:`Sponsor Kornia <community/sponsor>`

.. toctree::
   :hidden:

   Learn <get-started/index>
   API <api>
   Models <models/index>
   About <about>
   Support <community/index>

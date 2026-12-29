`RandomElasticTransform(align_corners=True)` now uses the same sampling grid for masks and images
in `AugmentationSequential` unless the mask explicitly overrides `align_corners`.

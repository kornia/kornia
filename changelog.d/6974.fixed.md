`transform_points` now raises `ValueError` for an incompatible multi-axis transform batch even when the point set is empty, instead of returning an empty tensor.

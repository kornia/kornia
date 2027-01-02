`kornia.enhance.normalize_min_max` now avoids intermediate overflow when rescaling `float16` images, for example from 10-bit intensities to the range [0, 255].

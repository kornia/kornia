`get_gaussian_discrete_kernel1d` now returns finite, normalized kernels where long windows with sigma near `1e-4` previously produced NaNs in float32, float16 and bfloat16.

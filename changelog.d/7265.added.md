`gaussian_blur2d` with a tuple `sigma` now builds its kernels on the host in eager mode, which makes it, `unsharp_mask`, `harris_response` and `gftt_response` faster on CUDA.

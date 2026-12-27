`LoFTR` and `EfficientLoFTR` use less memory and run faster on large image pairs
in CUDA float16 inference. Rounding in the coarse confidence scores can change
matches near the selection threshold or a tie.

`decompose_essential_matrix_no_svd` now accepts non-contiguous batched essential matrices with arbitrary leading dimensions instead of raising a `RuntimeError` from `view()`.

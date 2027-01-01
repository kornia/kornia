`transform_points` now computes the homogeneous transform with `torch.baddbmm` and divides by `torch.where(w != 0, w, 1.0)`, avoiding the padded homogeneous copy and extra mask allocations.

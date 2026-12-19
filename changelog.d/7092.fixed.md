`mean_average_precision` now returns `(tensor(-1.0), {1: -1.0, ..., n_classes - 1: -1.0})` when given empty per-image lists instead of raising `ValueError` in `torch.cat`.

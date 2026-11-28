Reduce `CLIDD.match` CUDA host synchronizations from five to one by combining mutuality and score-threshold filtering into a single `torch.nonzero` selection.

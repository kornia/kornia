`DETRPostProcessor` now raises `ShapeError` when the class count of `logits` differs from `num_classes`, instead of returning wrong labels and boxes or failing with an indexing error.

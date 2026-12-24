`guided_blur` and `GuidedBlur` now reject non-positive, `NaN`, and `bool` values of `eps` instead of returning `NaN`, raising `_LinAlgError`, or silently producing wrong outputs.

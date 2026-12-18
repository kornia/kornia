`LineSegmentDetectionModule.candidate_suppression` now clamps cosine values to `[-1.0, 1.0]` before calling `torch.acos`, preventing `NaN` outputs on collinear integer pixel coordinates.

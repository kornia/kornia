`distort_points` and `undistort_points` now promote mixed floating-point dtypes consistently during sensor tilt, avoiding a matrix-product error in distortion and loss of precision in undistortion.

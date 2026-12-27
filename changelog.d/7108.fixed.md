`undistort_image` now reconciles floating-point calibration tensors to the image's working dtype and returns the image dtype, allowing double-precision calibration with float32 images.

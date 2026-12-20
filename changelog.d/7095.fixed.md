`RandomMosaic(cropping_mode="resample")` now keeps float16 and bfloat16 images aligned with float32 boxes when the crop coordinates would round in the image dtype.

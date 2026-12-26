`rgb_to_hls` and `RgbToHls` now compute saturation more accurately near white, where rounding could push it above 1 or close to 0 for fully saturated colors.

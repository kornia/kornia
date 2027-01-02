`ImageStitcher` now raises a `RuntimeError` naming the sample when RANSAC finds no consensus. It could silently drop the right image from the panorama.

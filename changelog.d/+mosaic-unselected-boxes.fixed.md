`RandomMosaic` now clips the boxes of a sample it does not select when `output_size` crops that sample's image. Before, those boxes could lie outside the returned image.

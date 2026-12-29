kornia.geometry.homography
==========================

.. meta::
   :description: The kornia.geometry.homography module provides essential tools for manipulating and working with homographies, which describe the transformation between two images of the same scene from different viewpoints. The module includes a variety of functions for computing, applying, and manipulating homographies, making it useful for tasks such as image stitching, object tracking, and perspective warping.

.. automodule:: kornia.geometry.homography
    :members:

Batching different numbers of point matches
-------------------------------------------

For :func:`~kornia.geometry.homography.find_homography_dlt`, pad the source and destination
points to the largest match count in the batch. Use finite coordinates such as zeros for
padding and give those pairs zero weight. Each image pair needs at least four valid
correspondences in a non-degenerate configuration.

.. code-block:: python

    import torch

    from kornia.geometry.homography import (
        find_homography_dlt,
        find_homography_dlt_iterated,
        symmetric_transfer_error,
    )

    # Eight matches with a translation of (2, 0) pixels.
    short = torch.tensor(
        [[1, 1], [18, 1], [18, 14], [1, 14], [9, 3], [3, 7], [13, 9], [5, 12]],
        dtype=torch.float64,
        device="cpu",
    )
    short_dst = short + short.new_tensor([2, 0])

    # Thirty-two matches with a translation of (1, 1) pixels.
    grid = torch.cartesian_prod(torch.arange(8), torch.arange(4)).to(short)
    pad = short.new_zeros(24, 2)
    x = torch.stack([torch.cat([short, pad]), grid])
    y = torch.stack([torch.cat([short_dst, pad]), grid + 1])
    valid = short.new_ones(2, 32)
    valid[0, 8:] = 0

    H = find_homography_dlt(x, y, valid)  # (2, 3, 3)

:func:`~kornia.geometry.homography.find_homography_dlt_iterated` uses the supplied weights
for its first solve. With ``n_iter=1``, zero weights still exclude padding. Later solves
replace the weights using the transfer error, so padded pairs can affect the fit.
To use the iterated API, group image pairs by their valid match count and remove the
trailing padding before each call.

.. code-block:: python

    counts = (valid != 0).sum(dim=1)
    H_grouped = torch.empty_like(H)
    for count in counts.unique().tolist():
        rows = counts == count
        H_grouped[rows] = find_homography_dlt_iterated(
            x[rows, :count], y[rows, :count], valid[rows, :count]
        )

If the batch shape must stay fixed, apply the validity mask at every solve. With
``soft_inl_th=3`` pixels, the Gaussian weight is ``exp(-e2 / 18)``, where ``e2`` is the
squared symmetric transfer error. Start with the weighted DLT estimate and reweight
four times for a total of five solves.

.. code-block:: python

    H_masked = H
    soft_inl_th = 3.0
    for _ in range(4):
        e2 = symmetric_transfer_error(x, y, H_masked, squared=True)
        weights = valid * torch.exp(-e2 / (2 * soft_inl_th**2))
        H_masked = find_homography_dlt(x, y, weights)

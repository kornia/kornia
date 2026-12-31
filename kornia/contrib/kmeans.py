# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# based on https://github.com/subhadarship/kmeans_pytorch

from __future__ import annotations

import operator

import torch

from kornia.core.check import KORNIA_CHECK, KORNIA_CHECK_SAME_SIZE, KORNIA_CHECK_SHAPE
from kornia.core.utils import _autocast_disabled
from kornia.geometry.linalg import euclidean_distance


class KMeans:
    r"""Cluster ``(N, D)`` points into ``num_clusters`` groups by k-means with Euclidean distance.

    ``kmeans = KMeans(num_clusters, cluster_centers)`` stores the settings, and ``kmeans.fit(X)`` alternates
    nearest-centre assignment and centre means on the ``(N, D)`` points ``X``. ``labels = kmeans.predict(x)`` returns
    the ``int64`` index of the nearest centre for each row of ``(M, D)`` points. After :meth:`fit`,
    :attr:`cluster_centers` is ``(num_clusters, D)`` and :attr:`cluster_assignments` holds the ``(N,)`` labels of ``X``.

    Convention:
        - :meth:`fit` stops after the first update whose squared total centre shift,
          :math:`(\sum_k \lVert c_k^{\text{new}} - c_k \rVert)^2`, is at most ``tolerance``, or after ``max_iterations``
          updates. ``max_iterations=0`` sets no limit, so ``tolerance`` must not be ``None`` then.
        - ``seed`` calls ``torch.manual_seed(seed)``, which reseeds the global generator. The initial centres and the
          points that empty clusters move to are drawn from it; there is no ``generator`` argument. A second
          :meth:`fit` on the same data therefore starts from other centres unless the global generator is reseeded
          first.
        - A point at the same distance from two centres goes to the one with the lower index. A cluster that gets no
          point moves to a random data point.
        - Distances and means are computed in the promoted dtype of the data and the centres, at least ``float32``
          (``int64`` for integer data and centres). The centres keep the dtype of the data, so an integer mean is
          truncated toward zero.

    Args:
        num_clusters: number of clusters the data has to be assigned to, a positive integer. Required, also with
            ``cluster_centers``; without them, :meth:`fit` needs at least ``num_clusters`` samples.
        cluster_centers: the ``(num_clusters, D)`` starting centres, or ``None`` to sample them from the data in
            each :meth:`fit`. Pass ``None`` explicitly; the argument has no default.
        tolerance: the bound on the squared total centre shift that stops :meth:`fit`, or ``None`` to stop only after
            ``max_iterations`` updates.
        max_iterations: the maximum number of updates; 0 sets no limit.
        seed: if given, passed to ``torch.manual_seed`` when the object is created.

    Raises:
        BaseError: if ``num_clusters`` is not a positive integer, ``max_iterations`` or ``tolerance`` is negative,
            ``tolerance=None`` comes with ``max_iterations=0``, or ``cluster_centers`` is not ``(num_clusters, D)``.

    Example:
        >>> kmeans = kornia.contrib.KMeans(3, None, 10e-4, 100, 0)
        >>> kmeans.fit(torch.rand((1000, 5)))
        >>> predictions = kmeans.predict(torch.rand((10, 5)))

    """

    def __init__(
        self,
        num_clusters: int,
        cluster_centers: torch.Tensor | None,
        tolerance: float = 10e-4,
        max_iterations: int = 0,
        seed: int | None = None,
    ) -> None:
        # Any integer count, such as a NumPy integer or a 0-d integer tensor, is accepted and stored as an int; a
        # bool is not a count.
        try:
            count = operator.index(num_clusters)
        except TypeError:
            count = 0
        is_bool = isinstance(num_clusters, bool) or (
            isinstance(num_clusters, torch.Tensor) and num_clusters.dtype == torch.bool
        )
        KORNIA_CHECK(not is_bool and count > 0, f"num_clusters must be a positive int, got {num_clusters!r}")
        num_clusters = count
        KORNIA_CHECK(max_iterations >= 0, f"max_iterations must be >= 0, got {max_iterations}")
        KORNIA_CHECK(tolerance is None or tolerance >= 0, f"tolerance must be None or >= 0, got {tolerance}")
        KORNIA_CHECK(
            tolerance is not None or max_iterations > 0,
            "tolerance=None needs max_iterations > 0: with max_iterations=0 the fit would never stop.",
        )

        # cluster_centers should have only 2 dimensions
        if cluster_centers is not None:
            KORNIA_CHECK_SHAPE(cluster_centers, ["C", "D"])
            KORNIA_CHECK(
                cluster_centers.shape[0] == num_clusters,
                f"cluster_centers has {cluster_centers.shape[0]} rows but num_clusters={num_clusters}",
            )

        self.num_clusters = num_clusters
        self._initial_cluster_centers = cluster_centers  # user-given start; None means sample from each fit's X
        self._cluster_centers = cluster_centers
        self.tolerance = tolerance
        self.max_iterations = max_iterations

        self._final_cluster_assignments: torch.Tensor | None = None
        self._final_cluster_centers: torch.Tensor | None = None

        if seed is not None:
            torch.manual_seed(seed)

    @property
    def cluster_centers(self) -> torch.Tensor:
        """Return the current cluster centers.

        Returns:
            A tensor with shape ``(C, D)``:
            - ``C`` is the number of clusters.
            - ``D`` is the feature dimension of each sample.

            If :meth:`fit` has already been called, this returns the learned
            final centers. Otherwise, it returns the initialization provided
            during construction.

        Raises:
            TypeError: If no initial centers were provided and ``fit`` has not been run.
        """
        if isinstance(self._final_cluster_centers, torch.Tensor):
            return self._final_cluster_centers
        if isinstance(self._cluster_centers, torch.Tensor):
            return self._cluster_centers
        raise TypeError("Model has not been fit to a dataset")

    @property
    def cluster_assignments(self) -> torch.Tensor:
        """Return cluster labels assigned during the most recent ``fit`` call.

        Returns:
            A 1D tensor with shape ``(N,)``, where ``N`` is the number of
            samples given to :meth:`fit`. Each value is the cluster index
            nearest to the corresponding sample in the final centers, matching
            :meth:`predict` on the training data even when fitting stops early.

        Raises:
            TypeError: If ``fit`` has not been run yet.
        """
        if isinstance(self._final_cluster_assignments, torch.Tensor):
            return self._final_cluster_assignments
        raise TypeError("Model has not been fit to a dataset")

    @staticmethod
    def _work_dtype(*tensors: torch.Tensor) -> torch.dtype:
        """Dtype for distances and sums: the promoted dtype.

        Half types lift to float32. When every tensor is integer the work dtype is int64, which is exact (float32
        would merge integers above 2**24, and uint8 arithmetic wraps) while the squared distance stays below 2**63
        (a distance of about 3.0e9).
        """
        dtype = tensors[0].dtype
        for t in tensors[1:]:
            dtype = torch.promote_types(dtype, t.dtype)
        if dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        if not dtype.is_floating_point:
            return torch.int64
        return dtype

    def _initialise_cluster_centers(self, X: torch.Tensor, num_clusters: int) -> torch.Tensor:
        """Chooses num_cluster points from X as the initial cluster centers.

        Args:
            X: 2D input torch.Tensor to be clustered
            num_clusters: number of desired cluster centers

        Returns:
            2D torch.Tensor with num_cluster rows

        """
        num_samples: int = len(X)
        perm = torch.randperm(num_samples, device=X.device)
        idx = perm[:num_clusters]
        return X[idx]

    def _pairwise_euclidean_distance(self, data1: torch.Tensor, data2: torch.Tensor) -> torch.Tensor:
        """Compute pairwise distance between 2 sets of vectors.

        Floating-point vectors give the Euclidean distance; integer vectors give the exact squared distance in int64
        (same argmin).

        Args:
            data1: 2D torch.Tensor of shape N, D
            data2: 2D torch.Tensor of shape C, D

        Returns:
            2D torch.Tensor of shape N, C

        """
        # N*1*D
        A = data1[:, None, ...]
        # 1*C*D
        B = data2[None, ...]
        if not A.dtype.is_floating_point and not B.dtype.is_floating_point:
            # Integer vectors: the squared distance is exact in int64, whereas its square root would round to float32.
            # The caller only takes an argmin, which the square root does not change.
            return (A - B).pow(2).sum(dim=-1)
        return euclidean_distance(A, B)

    def fit(self, X: torch.Tensor) -> None:
        """Cluster the rows of ``X`` and store the final centres and assignments.

        Args:
            X: the ``(N, D)`` points to cluster, with the ``D`` of ``cluster_centers`` when those are given.

        Raises:
            BaseError: if ``X`` has no samples (or fewer than ``num_clusters`` when ``cluster_centers`` is ``None``).

        """
        # X should have only 2 dimensions and at least one sample: an empty input has no point to draw from.
        KORNIA_CHECK_SHAPE(X, ["N", "D"])
        KORNIA_CHECK(len(X) > 0, "X must have at least one sample.")

        if self._initial_cluster_centers is None:
            # The starting centres are distinct samples of X, so there must be at least num_clusters of them.
            KORNIA_CHECK(
                len(X) >= self.num_clusters,
                lambda: f"num_clusters={self.num_clusters} needs at least as many samples, but X has {len(X)}",
            )
            current_centers = self._initialise_cluster_centers(X, self.num_clusters)
        else:
            # X and cluster_centers should have same number of columns
            KORNIA_CHECK_SAME_SIZE(
                X,
                self._initial_cluster_centers,
                dim=1,
                msg="X and cluster_centers must have the same number of columns.",
            )
            current_centers = self._initial_cluster_centers

        # Distances and sums run in the promoted dtype, at least float32 for floating data (squared float16 distances
        # overflow past 255) and int64 for integer data.
        work_dtype = self._work_dtype(X, current_centers)
        X_work = X.to(work_dtype)

        previous_centers: torch.Tensor | None = None
        iteration: int = 0

        while True:
            # find distance between X and current_centers
            distance: torch.Tensor = self._pairwise_euclidean_distance(X_work, current_centers.to(work_dtype))

            cluster_assignment = distance.argmin(-1)

            previous_centers = current_centers.clone()

            # Vectorized per-cluster mean via a one-hot assignment matrix, instead of looping over
            # clusters with torch.nonzero/index_select (each iteration's dynamic output shape
            # forces a host sync). One-hot + matmul routes the reduction through a GEMM kernel;
            # scatter_add_ into the small (num_clusters, D) destination measured ~10x slower on
            # MPS for this shape (many threads racing to accumulate into few destination rows).
            #
            # Counts stay int64 (exact) and the sum accumulates in the work dtype (at least float32 for floating data,
            # int64 for integer data): X.dtype itself overflows to inf in float16 past 65504, and loses precision in
            # bfloat16, for perfectly ordinary inputs (e.g. float16 image color quantization).
            one_hot = torch.nn.functional.one_hot(cluster_assignment, num_classes=self.num_clusters)
            cluster_counts = one_hot.sum(0)
            if work_dtype.is_floating_point:
                with _autocast_disabled(X.device.type):
                    cluster_sums = one_hot.to(work_dtype).t() @ X_work
            else:
                # integer sums are exact with scatter_add_; MPS lacks integer matmul and index_add_ on torch 2.5
                index = cluster_assignment[:, None].expand(-1, X_work.shape[1])
                cluster_sums = X_work.new_zeros(self.num_clusters, X_work.shape[1]).scatter_add_(0, index, X_work)

            # Release the assignment buffer before the next iteration builds its distance tensors.
            del one_hot

            # edge case when a certain cluster centre has no points assigned to it:
            # just choose a random point as its update. A random index is drawn for every
            # cluster unconditionally and masked with torch.where, so the branch never depends
            # on a data-dependent Python bool (no host sync either way).
            empty_mask = (cluster_counts == 0).unsqueeze(1)
            safe_counts = cluster_counts.clamp(min=1).unsqueeze(1).to(work_dtype)
            if work_dtype.is_floating_point:
                means = cluster_sums / safe_counts
            else:
                # exact integer mean, rounded toward zero like the cast back to an integer X.dtype
                means = torch.div(cluster_sums, safe_counts, rounding_mode="trunc")
            random_points = X_work[torch.randint(len(X), (self.num_clusters,), device=X.device)]
            current_centers = torch.where(empty_mask, random_points, means).to(X.dtype)

            # sum of distance of how much the newly computed clusters have moved from their previous positions
            # (in the work dtype: subtracting and squaring in a narrow integer dtype wraps)
            shift = current_centers.to(work_dtype) - previous_centers.to(work_dtype)
            center_shift = torch.sum(torch.sqrt(torch.sum(shift**2, dim=1)))

            iteration = iteration + 1

            if self.tolerance is not None and center_shift**2 <= self.tolerance:
                break

            if self.max_iterations != 0 and iteration >= self.max_iterations:
                break

        self._final_cluster_centers = current_centers
        # The loop's assignments precede its last center update. Reassign once so labels use the returned centers.
        self._final_cluster_assignments = self.predict(X)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return the index of the nearest cluster centre for each row of ``x``.

        Args:
            x: the ``(M, D)`` points, with the ``D`` of :attr:`cluster_centers`.

        Returns:
            The ``(M,)`` ``int64`` cluster indices.

        """
        KORNIA_CHECK_SHAPE(x, ["N", "D"])
        # x and cluster_centers should have same number of columns
        KORNIA_CHECK_SAME_SIZE(
            x, self.cluster_centers, dim=1, msg="x and cluster_centers must have the same number of columns."
        )

        work_dtype = self._work_dtype(x, self.cluster_centers)
        distance = self._pairwise_euclidean_distance(x.to(work_dtype), self.cluster_centers.to(work_dtype))
        return distance.argmin(-1)

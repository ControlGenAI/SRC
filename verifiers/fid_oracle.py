import torch
import numpy as np
from typing import List, Tuple

from tools.calculate_fid import InceptionV3, calculate_frechet_distance


class FIDOracleVerifier:
    """
    Selects the best candidate batch by minimizing a staged FID against
    pre-computed ImageNet reference statistics.

    State is maintained across iterations via running sufficient statistics
    (sum and sum-of-outer-products of Inception pool-3 features), so no
    per-sample feature buffer needs to be stored.
    """

    def __init__(
        self,
        ref_stats_path: str,
        device: str = "cuda",
        warmup_samples: int = 1024,
        dims: int = 2048,
    ):
        with np.load(ref_stats_path) as f:
            self.ref_mu = f["mu"][:]
            self.ref_sigma = f["sigma"][:]

        self.device = torch.device(device)
        self.dims = dims
        self.warmup_samples = warmup_samples

        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
        self.inception = InceptionV3([block_idx]).to(self.device).eval()

        self.n_seen: int = 0
        self.running_sum = np.zeros(dims, dtype=np.float64)
        self.running_sum_sq = np.zeros((dims, dims), dtype=np.float64)

    @torch.no_grad()
    def _extract_features(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract Inception pool-3 features from a list of uint8 HWC numpy images.

        Returns an array of shape (n, dims).
        """
        # Stack to (n, H, W, C) uint8, then convert to (n, C, H, W) float in [0, 1]
        batch = np.stack(images, axis=0).astype(np.float32) / 255.0
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)

        pred = self.inception(tensor)[0]

        # Global spatial average pool if output is not scalar
        if pred.size(2) != 1 or pred.size(3) != 1:
            pred = torch.nn.functional.adaptive_avg_pool2d(pred, output_size=(1, 1))

        return pred.squeeze(3).squeeze(2).cpu().numpy().astype(np.float64)

    def _compute_staged_stats(
        self, batch_features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Combine the current running sufficient statistics with a candidate
        batch's features to produce staged (mu, sigma) without mutating state.

        Uses the identity:
            sigma_unbiased = (sum_sq - n * outer(mu, mu)) / (n - 1)
        """
        m = batch_features.shape[0]
        staged_n = self.n_seen + m
        staged_sum = self.running_sum + batch_features.sum(axis=0)
        staged_sum_sq = self.running_sum_sq + batch_features.T @ batch_features
        staged_mu = staged_sum / staged_n

        # Unbiased covariance: E[xx^T] - outer(mu, mu), scaled by n/(n-1)
        staged_sigma = (
            staged_sum_sq / (staged_n - 1)
            - (staged_n / (staged_n - 1)) * np.outer(staged_mu, staged_mu)
        )
        return staged_mu, staged_sigma

    def _update_running_stats(self, batch_features: np.ndarray) -> None:
        self.running_sum += batch_features.sum(axis=0)
        self.running_sum_sq += batch_features.T @ batch_features
        self.n_seen += batch_features.shape[0]

    def select_best_batch(self, candidate_batches: List[List[np.ndarray]]) -> int:
        """
        Given N candidate batches (each a list of n uint8 HWC numpy images),
        return the index of the batch that yields the lowest staged FID.

        During warmup (n_seen < warmup_samples) the first candidate is always
        selected to bootstrap the running statistics.
        """
        N = len(candidate_batches)

        if self.n_seen < self.warmup_samples or N == 1:
            best_idx = 0
            best_features = self._extract_features(candidate_batches[0])
        else:
            fid_scores = []
            all_features = []
            for batch in candidate_batches:
                features = self._extract_features(batch)
                all_features.append(features)
                staged_mu, staged_sigma = self._compute_staged_stats(features)
                fid_i = calculate_frechet_distance(
                    staged_mu, staged_sigma, self.ref_mu, self.ref_sigma
                )
                fid_scores.append(fid_i)

            best_idx = int(np.argmin(fid_scores))
            best_features = all_features[best_idx]

        self._update_running_stats(best_features)
        return best_idx

    def select_best_batch_index(self, candidate_batches: List[List[np.ndarray]]) -> int:
        """
        Same selection logic as `select_best_batch`, but WITHOUT mutating
        the running statistics. Use this when the images actually being
        selected between are not the ones that will ultimately be emitted
        (e.g. Setup B "refine-the-winner": selection happens on cheap/
        unrefined candidates, but only the later-refined winner should ever
        update the running stats -- see `update_stats`).

        During warmup (n_seen < warmup_samples) the first candidate is
        always selected, exactly as in `select_best_batch`.
        """
        N = len(candidate_batches)

        if self.n_seen < self.warmup_samples or N == 1:
            return 0

        fid_scores = []
        for batch in candidate_batches:
            features = self._extract_features(batch)
            staged_mu, staged_sigma = self._compute_staged_stats(features)
            fid_i = calculate_frechet_distance(
                staged_mu, staged_sigma, self.ref_mu, self.ref_sigma
            )
            fid_scores.append(fid_i)

        return int(np.argmin(fid_scores))

    def update_stats(self, images: List[np.ndarray]) -> None:
        """
        Explicitly update the running sufficient statistics with a batch of
        images (uint8 HWC numpy arrays), independent of any selection call.
        Pairs with `select_best_batch_index`: selection can happen on one
        set of images (e.g. cheap candidates) while the running stats get
        updated with a different, later set of images (e.g. the refined
        winner) that will actually be emitted.
        """
        features = self._extract_features(images)
        self._update_running_stats(features)

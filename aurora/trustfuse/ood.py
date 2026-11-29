"""Out-of-distribution detection: "I have never heard this before."

Mahalanobis distance to the nearest class mean under a shared, shrunk
covariance (Lee et al., 2018). A softmax classifier will happily put 0.9 on
*some* class for a sound it has never seen; the distance does not lie that way.
"""
from __future__ import annotations

import numpy as np


class MahalanobisOOD:
    def __init__(self, means: np.ndarray, precision: np.ndarray, threshold: float):
        self.means = means
        self.precision = precision
        self.threshold = threshold

    @classmethod
    def fit(cls, z: np.ndarray, y: np.ndarray, z_val: np.ndarray, quantile: float = 0.995,
            shrinkage: float = 0.1) -> "MahalanobisOOD":
        classes = np.unique(y)
        means = np.stack([z[y == c].mean(axis=0) for c in classes])
        centered = z - means[np.searchsorted(classes, y)]
        cov = np.cov(centered, rowvar=False)
        d = cov.shape[0]
        cov = (1 - shrinkage) * cov + shrinkage * np.trace(cov) / d * np.eye(d)
        precision = np.linalg.inv(cov)
        model = cls(means, precision, threshold=np.inf)
        model.threshold = float(np.quantile(model.score(z_val), quantile))
        return model

    def score(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        diffs = z[:, None, :] - self.means[None, :, :]
        d2 = np.einsum("nkd,de,nke->nk", diffs, self.precision, diffs)
        return np.sqrt(d2.min(axis=1))

    def is_ood(self, z: np.ndarray) -> np.ndarray:
        return self.score(z) > self.threshold


def auroc(scores_in: np.ndarray, scores_out: np.ndarray) -> float:
    """Probability a random OOD sample scores higher than a random in-dist one."""
    s = np.concatenate([scores_in, scores_out])
    ranks = s.argsort().argsort() + 1.0
    r_out = ranks[len(scores_in):].sum()
    n_in, n_out = len(scores_in), len(scores_out)
    return float((r_out - n_out * (n_out + 1) / 2) / (n_in * n_out))

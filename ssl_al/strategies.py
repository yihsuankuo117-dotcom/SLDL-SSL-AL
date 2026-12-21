"""Query strategies: the "query" axis of the 2x2.

Every strategy has the same signature

    strategy(probs, k, rng) -> indices into the pool (length k)

where `probs` [n_pool, C] are the current EMA model's softmax outputs on the *unlabeled* pool
(no augmentation). Random ignores them.
"""
import numpy as np


def _top_k(scores, k):
    """Indices of the k largest scores, largest first."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


def random_sampling(probs, k, rng):
    """Baseline: k pool images uniformly at random (does not look at the model)."""
    return rng.choice(len(probs), size=min(k, len(probs)), replace=False)


def least_confidence(probs, k, rng):
    """Uncertainty: 1 - max_c p(c|x) (Lewis & Gale, 1994)."""
    return _top_k(1.0 - probs.max(1), k)


def margin(probs, k, rng):
    """Uncertainty: small gap between the top-2 classes."""
    p = np.sort(probs, axis=1)
    return _top_k(-(p[:, -1] - p[:, -2]), k)


def entropy(probs, k, rng):
    """Uncertainty: Shannon entropy of the predicted distribution."""
    p = probs.astype(np.float64)
    return _top_k(-(p * np.log(np.clip(p, 1e-12, None))).sum(1), k)


def uncertainty_score(probs, kind="entropy"):
    """The score itself (higher = more uncertain), for plots."""
    p = probs.astype(np.float64)
    if kind == "entropy":
        return -(p * np.log(np.clip(p, 1e-12, None))).sum(1)
    if kind == "least_confidence":
        return 1.0 - p.max(1)
    if kind == "margin":
        s = np.sort(p, axis=1)
        return -(s[:, -1] - s[:, -2])
    raise ValueError(kind)


STRATEGIES = {
    "random": random_sampling,
    "entropy": entropy,
    "least_confidence": least_confidence,
    "margin": margin,
}

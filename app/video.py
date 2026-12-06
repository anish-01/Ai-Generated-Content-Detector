"""Shared video aggregation for the upload API and offline evaluation.

The mean of image scores is an aggregate frame score, not a calibrated video
probability. A pooling method must be selected using validation videos only.
"""

import math


def pool_scores(scores, method="mean", top_k=5):
    """Average all scores, or the highest k scores (all if fewer than k)."""
    values = [float(score) for score in scores]
    if not values:
        raise ValueError("At least one frame score is required")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in values):
        raise ValueError("Frame scores must be finite probabilities in [0, 1]")
    if method not in {"mean", "topk"}:
        raise ValueError("Pooling must be mean or topk")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 30:
        raise ValueError("top_k must be an integer between 1 and 30")
    selected = values if method == "mean" else sorted(values, reverse=True)[:top_k]
    return math.fsum(selected) / len(selected)

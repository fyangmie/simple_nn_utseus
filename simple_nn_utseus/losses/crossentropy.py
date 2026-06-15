"""Softmax and cross-entropy functions."""

from typing import Tuple

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert a two-dimensional logits array to class probabilities."""
    logits = np.asarray(logits)
    if logits.ndim != 2:
        raise ValueError("logits must be a two-dimensional array.")

    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def softmax_crossentropy_with_logits(
    logits: np.ndarray, labels: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Return mean softmax cross-entropy loss and its logits gradient."""
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=np.int64)

    if logits.ndim != 2:
        raise ValueError("logits must be a two-dimensional array.")
    if labels.ndim != 1 or len(labels) != len(logits):
        raise ValueError("labels must be one-dimensional and match the batch.")
    if len(logits) == 0:
        raise ValueError("logits and labels must not be empty.")
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("labels contain a class index outside logits.")

    probabilities = softmax(logits)
    batch_indices = np.arange(len(logits))
    loss = -np.mean(np.log(probabilities[batch_indices, labels] + 1e-9))

    grad = probabilities.copy()
    grad[batch_indices, labels] -= 1.0
    grad /= len(logits)

    return float(loss), grad

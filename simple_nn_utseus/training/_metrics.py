"""Internal training metrics."""

import numpy as np


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Return the fraction of matching predictions and labels."""
    if len(labels) == 0:
        return 0.0
    return float(np.mean(predictions == labels))

"""Internal preprocessing helpers for CSV datasets."""

from typing import Tuple

import numpy as np


def normalize_pixels(features: np.ndarray) -> np.ndarray:
    """Convert pixel values to float32 values in the range [0, 1]."""
    return features.astype(np.float32) / 255.0


def split_training_validation(
    features: np.ndarray,
    labels: np.ndarray,
    val_split: float,
    random_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays using the deterministic sampling behavior of the script."""
    if not 0.0 <= val_split < 1.0:
        raise ValueError("val_split must be in the range [0.0, 1.0).")

    validation_size = int(len(features) * val_split)
    random_state = np.random.RandomState(random_seed)
    validation_indices = random_state.choice(
        len(features), validation_size, replace=False
    )

    training_mask = np.ones(len(features), dtype=bool)
    training_mask[validation_indices] = False

    return (
        features[training_mask],
        labels[training_mask],
        features[validation_indices],
        labels[validation_indices],
    )

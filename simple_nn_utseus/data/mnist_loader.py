"""Load MNIST-style CSV files into NumPy arrays."""

from os import PathLike
from typing import Tuple, Union

import numpy as np
import pandas as pd

from ._preprocessing import normalize_pixels, split_training_validation

PathType = Union[str, PathLike]
DatasetSplit = Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


def load_mnist_from_csv(
    train_csv_path: PathType,
    test_csv_path: PathType,
    val_split: float = 0.1,
    random_seed: int = 42,
) -> DatasetSplit:
    """Load, normalize, and split MNIST CSV data.

    The first column is interpreted as the integer class label. All remaining
    columns are interpreted as pixel values and normalized by 255.
    """
    train_data = pd.read_csv(train_csv_path)
    test_data = pd.read_csv(test_csv_path)

    if train_data.shape[1] < 2 or test_data.shape[1] < 2:
        raise ValueError(
            "MNIST CSV files must contain a label column and feature columns."
        )

    y_train_full = train_data.iloc[:, 0].to_numpy(dtype=np.int64)
    x_train_full = normalize_pixels(train_data.iloc[:, 1:].to_numpy())

    y_test = test_data.iloc[:, 0].to_numpy(dtype=np.int64)
    x_test = normalize_pixels(test_data.iloc[:, 1:].to_numpy())

    x_train, y_train, x_val, y_val = split_training_validation(
        x_train_full,
        y_train_full,
        val_split=val_split,
        random_seed=random_seed,
    )

    return x_train, y_train, x_val, y_val, x_test, y_test

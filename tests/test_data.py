"""Tests for MNIST CSV loading."""

import numpy as np
import pandas as pd
import pytest

from simple_nn_utseus import load_mnist_from_csv


def test_load_mnist_from_csv_with_synthetic_data(tmp_path):
    train_frame = pd.DataFrame(
        {
            "label": [0, 1, 2, 3, 4],
            "pixel1": [0, 255, 128, 64, 32],
            "pixel2": [255, 0, 64, 128, 32],
        }
    )
    test_frame = pd.DataFrame(
        {
            "label": [5, 6],
            "pixel1": [255, 0],
            "pixel2": [0, 255],
        }
    )
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    train_frame.to_csv(train_path, index=False)
    test_frame.to_csv(test_path, index=False)

    x_train, y_train, x_val, y_val, x_test, y_test = load_mnist_from_csv(
        train_path, test_path, val_split=0.2, random_seed=42
    )

    assert x_train.shape == (4, 2)
    assert y_train.shape == (4,)
    assert x_val.shape == (1, 2)
    assert y_val.shape == (1,)
    assert x_test.shape == (2, 2)
    assert np.array_equal(y_test, np.array([5, 6]))
    assert x_train.dtype == np.float32
    assert np.min(x_train) >= 0.0
    assert np.max(x_train) <= 1.0


def test_load_mnist_rejects_invalid_validation_split(tmp_path):
    frame = pd.DataFrame({"label": [0], "pixel": [255]})
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    frame.to_csv(train_path, index=False)
    frame.to_csv(test_path, index=False)

    with pytest.raises(ValueError, match="val_split"):
        load_mnist_from_csv(train_path, test_path, val_split=1.0)

"""Internal layer initialization and validation helpers."""

import numpy as np


def validate_positive_integer(value: int, name: str) -> None:
    """Raise a clear error when a layer dimension is invalid."""
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def he_initialize(input_units: int, output_units: int) -> np.ndarray:
    """Return a He-initialized weight matrix."""
    return np.random.randn(input_units, output_units) * np.sqrt(
        2.0 / input_units
    )

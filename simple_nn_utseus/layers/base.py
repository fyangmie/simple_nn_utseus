"""Base layer interface."""

import numpy as np


class Layer:
    """Identity layer defining the minimal layer protocol."""

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Return input data unchanged."""
        return input_data

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Return the incoming gradient unchanged."""
        return grad_output

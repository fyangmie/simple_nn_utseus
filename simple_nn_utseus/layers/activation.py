"""Activation layers."""

import numpy as np

from .base import Layer


class ReLU(Layer):
    """Rectified linear unit activation."""

    def __init__(self) -> None:
        self.input: np.ndarray

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Set negative values to zero."""
        self.input = input_data
        return np.maximum(0, input_data)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Block gradients where the saved input was not positive."""
        if not hasattr(self, "input"):
            raise RuntimeError("forward() must be called before backward().")
        return grad_output * (self.input > 0)


class Sigmoid(Layer):
    """Element-wise logistic sigmoid activation."""

    def __init__(self) -> None:
        self.output: np.ndarray

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Apply a numerically stable sigmoid function."""
        positive = input_data >= 0
        negative = ~positive
        output = np.empty_like(input_data, dtype=np.float64)
        output[positive] = 1.0 / (1.0 + np.exp(-input_data[positive]))
        exp_values = np.exp(input_data[negative])
        output[negative] = exp_values / (1.0 + exp_values)
        self.output = output
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backpropagate through the sigmoid derivative."""
        if not hasattr(self, "output"):
            raise RuntimeError("forward() must be called before backward().")
        return grad_output * self.output * (1.0 - self.output)

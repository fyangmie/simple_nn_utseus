"""Fully connected neural network layer."""

import numpy as np

from ._utils import he_initialize, validate_positive_integer
from .base import Layer


class Dense(Layer):
    """A fully connected layer updated with gradient descent."""

    def __init__(
        self,
        input_units: int,
        output_units: int,
        learning_rate: float = 0.1,
    ) -> None:
        validate_positive_integer(input_units, "input_units")
        validate_positive_integer(output_units, "output_units")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        self.input_units = input_units
        self.output_units = output_units
        self.learning_rate = float(learning_rate)
        self.weights = he_initialize(input_units, output_units)
        self.biases = np.zeros(output_units)
        self.input: np.ndarray

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Compute the affine transformation for one batch."""
        self.input = input_data
        return np.dot(input_data, self.weights) + self.biases

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backpropagate a gradient and update weights and biases."""
        if not hasattr(self, "input"):
            raise RuntimeError("forward() must be called before backward().")

        grad_weights = np.dot(self.input.T, grad_output)
        grad_biases = np.sum(grad_output, axis=0)
        grad_input = np.dot(grad_output, self.weights.T)

        self.weights -= self.learning_rate * grad_weights
        self.biases -= self.learning_rate * grad_biases

        return grad_input

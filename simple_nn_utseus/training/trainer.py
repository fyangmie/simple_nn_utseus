"""Forward propagation, prediction, and training loops."""

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..layers.base import Layer
from ..losses.crossentropy import (
    softmax,
    softmax_crossentropy_with_logits,
)
from ._metrics import accuracy

TrainingRecord = Dict[str, float]


def _require_network(network: Sequence[Layer]) -> None:
    if not network:
        raise ValueError("network must contain at least one layer.")


def forward(
    network: Sequence[Layer], features: np.ndarray
) -> List[np.ndarray]:
    """Run a batch through every layer and return all activations."""
    _require_network(network)
    activations: List[np.ndarray] = []
    layer_input = features

    for layer in network:
        layer_input = layer.forward(layer_input)
        activations.append(layer_input)

    return activations


def predict(network: Sequence[Layer], features: np.ndarray) -> np.ndarray:
    """Predict the highest-probability class for each example."""
    logits = forward(network, features)[-1]
    probabilities = softmax(logits)
    return np.argmax(probabilities, axis=-1)


def train(
    network: Sequence[Layer],
    features: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Train the network on one full batch and return its loss."""
    logits = forward(network, features)[-1]
    loss, grad_output = softmax_crossentropy_with_logits(logits, labels)

    for layer in reversed(network):
        grad_output = layer.backward(grad_output)

    return loss


def train_network(
    network: Sequence[Layer],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    num_epochs: int = 200,
    verbose: bool = True,
) -> List[TrainingRecord]:
    """Train a network with full-batch gradient descent.

    Returns one metrics dictionary per epoch. Validation metrics are included
    when both validation arrays are supplied.
    """
    _require_network(network)
    if num_epochs <= 0:
        raise ValueError("num_epochs must be positive.")
    if (x_val is None) != (y_val is None):
        raise ValueError("x_val and y_val must be provided together.")

    history: List[TrainingRecord] = []

    for epoch in range(num_epochs):
        loss = train(network, x_train, y_train)
        record: TrainingRecord = {
            "epoch": float(epoch + 1),
            "loss": loss,
            "train_accuracy": accuracy(predict(network, x_train), y_train),
        }

        if x_val is not None and y_val is not None:
            record["val_accuracy"] = accuracy(predict(network, x_val), y_val)

        history.append(record)

        if verbose:
            message = (
                f"Epoch {epoch + 1}/{num_epochs} - Loss: {loss:.4f}, "
                f"Train Accuracy: {record['train_accuracy']:.4f}"
            )
            if "val_accuracy" in record:
                message += (
                    f", Validation Accuracy: " f"{record['val_accuracy']:.4f}"
                )
            print(message)

    return history

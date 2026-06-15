"""Reproducibility and network display helpers."""

from typing import Sequence

import numpy as np

from ..layers.base import Layer
from ..layers.dense import Dense


def set_random_seed(seed: int) -> None:
    """Set NumPy's global random seed."""
    np.random.seed(seed)


def print_network_architecture(network: Sequence[Layer]) -> None:
    """Print a compact, readable description of a network."""
    print("Network architecture:")
    for index, layer in enumerate(network):
        if isinstance(layer, Dense):
            print(
                f"Layer {index}: Dense "
                f"({layer.input_units} -> {layer.output_units})"
            )
        else:
            print(f"Layer {index}: {layer.__class__.__name__}")

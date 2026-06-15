# Simple Neural Network UTSEUS

Simple Neural Network UTSEUS is an educational NumPy neural network package.
It demonstrates how a single Python script can be reorganized into an
installable project with modules, subpackages, public APIs, private helpers,
type information, examples, and tests.

## Features

- Fully connected `Dense` layers with He initialization
- `ReLU` and `Sigmoid` activation layers
- Numerically stable softmax and cross-entropy loss
- Full-batch gradient descent training
- MNIST-style CSV loading and deterministic validation splitting
- A small, explicit top-level public API
- PEP 561 `py.typed` marker for type-checking tools

## Installation

Install the package in editable mode:

```bash
python -m pip install -e .
```

Install the development tools as well:

```bash
python -m pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np

from simple_nn_utseus import Dense, ReLU, predict, set_random_seed, train

set_random_seed(42)
network = [
    Dense(2, 8, learning_rate=0.05),
    ReLU(),
    Dense(8, 2, learning_rate=0.05),
]

x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0, 1, 1, 0])

for _ in range(100):
    loss = train(network, x, y)

print(f"Loss: {loss:.4f}")
print(predict(network, x))
```

## Package Structure

```text
simple_nn_utseus/
├── data/       # Public CSV loader and private preprocessing helpers
├── layers/     # Base, dense, and activation layers
├── losses/     # Softmax and cross-entropy
├── training/   # Forward, prediction, and training operations
├── utils/      # Reproducibility and architecture display helpers
└── py.typed    # PEP 561 typing marker
```

Modules beginning with `_`, such as `data._preprocessing`, are internal
implementation details and are not exported from their subpackages.

## API Overview

The complete public API is available from the package root:

```python
from simple_nn_utseus import (
    load_mnist_from_csv,
    Layer,
    Dense,
    ReLU,
    Sigmoid,
    softmax_crossentropy_with_logits,
    softmax,
    forward,
    predict,
    train,
    train_network,
    set_random_seed,
    print_network_architecture,
)
```

Subpackage imports are also supported, for example:

```python
from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.training import train_network
```

## Advanced Usage

Load MNIST CSV files whose first column contains labels:

```python
from simple_nn_utseus import load_mnist_from_csv

x_train, y_train, x_val, y_val, x_test, y_test = load_mnist_from_csv(
    "mnist_train.csv",
    "mnist_test.csv",
    val_split=0.1,
    random_seed=42,
)
```

The full MNIST example in `examples/train_mnist_example.py` builds a
`784 -> 64 -> 32 -> 10` network, prints its architecture, and trains it with
`train_network`.

## Development

```bash
black simple_nn_utseus tests examples
flake8 simple_nn_utseus tests examples
mypy simple_nn_utseus
pytest --cov=simple_nn_utseus tests/
```

## Testing

Run the test suite with:

```bash
pytest tests/
```

## License

This project is licensed under the MIT License. See `LICENSE`.

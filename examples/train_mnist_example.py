"""Train a small fully connected network on MNIST CSV files."""

from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    print_network_architecture,
    set_random_seed,
    train_network,
)


def main() -> None:
    """Load MNIST data, build a network, and train it."""
    set_random_seed(42)
    x_train, y_train, x_val, y_val, _, _ = load_mnist_from_csv(
        "mnist_train.csv",
        "mnist_test.csv",
        val_split=0.1,
    )

    network = [
        Dense(784, 64, learning_rate=0.1),
        ReLU(),
        Dense(64, 32, learning_rate=0.1),
        ReLU(),
        Dense(32, 10, learning_rate=0.1),
    ]

    print_network_architecture(network)
    train_network(
        network,
        x_train,
        y_train,
        x_val,
        y_val,
        num_epochs=20,
    )


if __name__ == "__main__":
    main()

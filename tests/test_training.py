"""Tests for losses and training operations."""

import numpy as np

from simple_nn_utseus import (
    Dense,
    ReLU,
    forward,
    predict,
    set_random_seed,
    softmax,
    softmax_crossentropy_with_logits,
    train,
    train_network,
)


def make_network():
    set_random_seed(11)
    return [
        Dense(2, 4, learning_rate=0.05),
        ReLU(),
        Dense(4, 2, learning_rate=0.05),
    ]


def test_softmax_and_crossentropy_shapes():
    logits = np.array([[1.0, 2.0], [2.0, 1.0]])
    labels = np.array([1, 0])

    probabilities = softmax(logits)
    loss, gradient = softmax_crossentropy_with_logits(logits, labels)

    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert loss > 0
    assert gradient.shape == logits.shape


def test_forward_returns_each_layer_activation():
    network = make_network()
    activations = forward(network, np.ones((3, 2)))

    assert len(activations) == 3
    assert activations[0].shape == (3, 4)
    assert activations[-1].shape == (3, 2)


def test_predict_returns_class_indices():
    predictions = predict(make_network(), np.ones((5, 2)))

    assert predictions.shape == (5,)
    assert np.issubdtype(predictions.dtype, np.integer)


def test_train_returns_loss_and_updates_dense_weights():
    network = make_network()
    features = np.array([[0.0, 0.0], [1.0, 1.0]])
    labels = np.array([0, 1])
    old_weights = network[-1].weights.copy()

    loss = train(network, features, labels)

    assert isinstance(loss, float)
    assert loss > 0
    assert not np.array_equal(network[-1].weights, old_weights)


def test_train_network_returns_epoch_history():
    network = make_network()
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    labels = np.array([0, 1, 1, 0])

    history = train_network(
        network,
        features,
        labels,
        features,
        labels,
        num_epochs=3,
        verbose=False,
    )

    assert len(history) == 3
    assert set(history[-1]) == {
        "epoch",
        "loss",
        "train_accuracy",
        "val_accuracy",
    }

"""Tests for neural network layers."""

import numpy as np

from simple_nn_utseus import Dense, Layer, ReLU, Sigmoid, set_random_seed


def test_base_layer_forward_and_backward_are_identity():
    layer = Layer()
    values = np.array([[-1.0, 2.0]])
    gradient = np.array([[0.5, -0.5]])

    assert layer.forward(values) is values
    assert layer.backward(gradient) is gradient


def test_dense_initialization_and_forward_shape():
    set_random_seed(7)
    layer = Dense(3, 2, learning_rate=0.05)
    output = layer.forward(np.ones((4, 3)))

    assert layer.weights.shape == (3, 2)
    assert layer.biases.shape == (2,)
    assert output.shape == (4, 2)
    assert np.allclose(layer.biases, 0.0)


def test_dense_backward_returns_input_gradient_and_updates_parameters():
    set_random_seed(3)
    layer = Dense(2, 3, learning_rate=0.1)
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    layer.forward(values)
    old_weights = layer.weights.copy()
    old_biases = layer.biases.copy()

    grad_input = layer.backward(np.ones((2, 3)))

    assert grad_input.shape == values.shape
    assert not np.array_equal(layer.weights, old_weights)
    assert not np.array_equal(layer.biases, old_biases)


def test_relu_forward_and_backward():
    layer = ReLU()
    values = np.array([[-2.0, 0.0, 3.0]])

    output = layer.forward(values)
    grad_input = layer.backward(np.ones_like(values))

    assert np.array_equal(output, np.array([[0.0, 0.0, 3.0]]))
    assert np.array_equal(grad_input, np.array([[0.0, 0.0, 1.0]]))


def test_sigmoid_forward_and_backward():
    layer = Sigmoid()
    output = layer.forward(np.array([[0.0]]))
    grad_input = layer.backward(np.array([[1.0]]))

    assert np.allclose(output, 0.5)
    assert np.allclose(grad_input, 0.25)

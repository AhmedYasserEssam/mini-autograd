"""Tests for primitive values and reverse-mode differentiation."""

import numpy as np
import pytest

from mini_autograd import Value


def test_addition_gradients() -> None:
    left = Value(2.0)
    right = Value(-3.0)

    (left + right).backward()

    assert left.grad == pytest.approx(1.0)
    assert right.grad == pytest.approx(1.0)


def test_multiplication_gradients() -> None:
    left = Value(2.0)
    right = Value(-3.0)

    (left * right).backward()

    assert left.grad == pytest.approx(-3.0)
    assert right.grad == pytest.approx(2.0)


def test_reused_value_accumulates_gradients_from_every_path() -> None:
    value = Value(3.0)
    output = value * value + 2.0 * value

    output.backward()

    assert value.grad == pytest.approx(8.0)


def test_numpy_broadcasting_gradients_reduce_to_operand_shapes() -> None:
    matrix = Value([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    scale = Value([0.5, 1.5, -2.0])

    (matrix * scale).sum().backward()

    np.testing.assert_allclose(
        matrix.grad,
        [[0.5, 1.5, -2.0], [0.5, 1.5, -2.0]],
    )
    np.testing.assert_allclose(scale.grad, [5.0, 7.0, 9.0])


def test_sum_axis_backward_expands_the_reduced_axis() -> None:
    value = Value(np.arange(6.0).reshape(2, 3))
    output = value.sum(axis=1)

    output.backward(np.array([2.0, -1.0]))

    np.testing.assert_allclose(value.grad, [[2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]])


def test_sigmoid_gradient_matches_finite_differences() -> None:
    point = np.array([-8.0, -0.4, 0.0, 1.2, 9.0])
    upstream = np.array([0.2, -0.7, 1.1, 2.0, -1.5])
    value = Value(point)
    value.sigmoid().backward(upstream)

    step = 1e-6

    def objective(data: np.ndarray) -> float:
        positive = data >= 0.0
        result = np.empty_like(data)
        result[positive] = 1.0 / (1.0 + np.exp(-data[positive]))
        exp_data = np.exp(data[~positive])
        result[~positive] = exp_data / (1.0 + exp_data)
        return float(np.dot(result, upstream))

    numerical = np.empty_like(point)
    for index in range(point.size):
        positive_point = point.copy()
        negative_point = point.copy()
        positive_point[index] += step
        negative_point[index] -= step
        numerical[index] = (
            objective(positive_point) - objective(negative_point)
        ) / (2.0 * step)

    np.testing.assert_allclose(value.grad, numerical, rtol=1e-6, atol=1e-8)


def test_softmax_vector_jacobian_product() -> None:
    logits = Value([[1.0, 2.0, -1.0], [0.5, -0.5, 3.0]])
    upstream = np.array([[0.2, -0.3, 1.1], [2.0, -1.0, 0.4]])
    probabilities = logits.softmax(axis=1)

    probabilities.backward(upstream)

    expected = probabilities.data * (
        upstream - np.sum(upstream * probabilities.data, axis=1, keepdims=True)
    )
    np.testing.assert_allclose(logits.grad, expected)


def test_vector_backward_requires_upstream_gradient() -> None:
    output = Value([1.0, 2.0]).tanh()

    with pytest.raises(ValueError, match="explicit gradient"):
        output.backward()


def test_reverse_operators_and_elementwise_operations() -> None:
    value = Value(2.0)
    output = 5 + value + (5 - value) + 5 * value + 8 / value
    output = output + (-value) + value**3

    output.backward()

    assert output.data == pytest.approx(30.0)
    assert value.grad == pytest.approx(14.0)


def test_exp_log_tanh_relu_mean_forward_and_backward() -> None:
    values = Value([0.5, 1.0, 2.0])
    output = (values.exp().log() + values.tanh() + values.relu()).mean()

    output.backward()

    expected = (1.0 + (1.0 - np.tanh(values.data) ** 2) + 1.0) / 3.0
    np.testing.assert_allclose(values.grad, expected)


def test_zero_grad_resets_the_entire_graph() -> None:
    value = Value(4.0)
    output = value**2
    output.backward()

    output.zero_grad()

    assert output.grad == 0.0
    assert value.grad == 0.0

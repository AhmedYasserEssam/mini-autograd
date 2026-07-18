"""Tests for neural-network modules and differentiable losses."""

import numpy as np
import pytest

from mini_autograd import MLP, Value, binary_cross_entropy, mse_loss


def test_complete_mlp_forward_and_backward_pass() -> None:
    model = MLP(
        input_size=2,
        layer_sizes=[3, 1],
        activations=["tanh", "sigmoid"],
        seed=42,
    )
    predictions = [model(sample)[0] for sample in [[0.0, 0.0], [1.0, 0.0]]]
    loss = binary_cross_entropy(predictions, [0.0, 1.0])

    model.zero_grad()
    loss.backward()

    assert np.ndim(loss.data) == 0
    assert len(model.parameters()) == 13
    assert all(np.isfinite(parameter.grad) for parameter in model.parameters())
    assert any(abs(float(parameter.grad)) > 0.0 for parameter in model.parameters())


def test_mlp_seed_is_reproducible() -> None:
    first = MLP(2, [2, 1], ["relu", "linear"], seed=123)
    second = MLP(2, [2, 1], ["relu", "linear"], seed=123)

    first_data = [parameter.data for parameter in first.parameters()]
    second_data = [parameter.data for parameter in second.parameters()]

    np.testing.assert_allclose(first_data, second_data)


def test_neuron_feature_count_is_validated() -> None:
    model = MLP(2, [1], ["linear"], seed=0)

    with pytest.raises(ValueError, match="expected 2 input features"):
        model([1.0])


def test_mse_loss_preserves_graph() -> None:
    prediction = Value(2.5)
    loss = mse_loss([prediction], [1.0])

    loss.backward()

    assert loss.data == pytest.approx(2.25)
    assert prediction.grad == pytest.approx(3.0)


@pytest.mark.parametrize("loss_function", [mse_loss, binary_cross_entropy])
def test_losses_reject_empty_predictions(loss_function) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        loss_function([], [])


def test_losses_validate_lengths_and_binary_targets() -> None:
    with pytest.raises(ValueError, match="same length"):
        mse_loss([Value(1.0)], [1.0, 2.0])
    with pytest.raises(ValueError, match="must be 0 or 1"):
        binary_cross_entropy([Value(0.5)], [0.25])

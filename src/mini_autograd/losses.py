"""Loss functions built only from differentiable ``Value`` operations."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .value import Value


def _validated_pairs(
    predictions: Iterable[Value | float],
    targets: Iterable[float],
) -> tuple[list[Value], list[float]]:
    prediction_values = [
        prediction if isinstance(prediction, Value) else Value(prediction)
        for prediction in predictions
    ]
    target_values = [float(target) for target in targets]
    if not prediction_values:
        raise ValueError("predictions must not be empty.")
    if len(prediction_values) != len(target_values):
        raise ValueError("predictions and targets must have the same length.")
    if any(np.ndim(prediction.data) != 0 for prediction in prediction_values):
        raise ValueError("each prediction must be scalar.")
    if not np.all(np.isfinite(target_values)):
        raise ValueError("targets must be finite numeric values.")
    return prediction_values, target_values


def mse_loss(
    predictions: Iterable[Value | float], targets: Iterable[float]
) -> Value:
    """Return mean squared error while preserving the prediction graphs."""

    prediction_values, target_values = _validated_pairs(predictions, targets)
    squared_errors = [
        (prediction - target) ** 2
        for prediction, target in zip(prediction_values, target_values, strict=True)
    ]
    return sum(squared_errors, Value(0.0)) / len(squared_errors)


def binary_cross_entropy(
    predictions: Iterable[Value | float], targets: Iterable[float]
) -> Value:
    """Return binary cross-entropy for probability predictions.

    A small epsilon keeps logarithms defined if a floating-point sigmoid rounds
    to exactly zero or one. Predictions outside the probability interval are
    rejected rather than silently clipped.
    """

    prediction_values, target_values = _validated_pairs(predictions, targets)
    if any(target not in (0.0, 1.0) for target in target_values):
        raise ValueError("binary cross-entropy targets must be 0 or 1.")
    if any(
        not 0.0 <= float(prediction.data) <= 1.0
        for prediction in prediction_values
    ):
        raise ValueError("binary cross-entropy predictions must be in [0, 1].")

    epsilon = 1e-12
    terms = [
        -(target * (prediction + epsilon).log()
          + (1.0 - target) * (1.0 - prediction + epsilon).log())
        for prediction, target in zip(prediction_values, target_values, strict=True)
    ]
    return sum(terms, Value(0.0)) / len(terms)

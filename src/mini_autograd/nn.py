"""Neural-network building blocks composed from :class:`mini_autograd.Value`."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .value import Value


SUPPORTED_ACTIVATIONS = {"linear", "tanh", "sigmoid", "relu"}


class Module:
    """Base class for objects that own trainable parameters."""

    def parameters(self) -> list[Value]:
        """Return all trainable values owned by this module."""

        return []

    def zero_grad(self) -> None:
        """Reset every parameter gradient to zero."""

        for parameter in self.parameters():
            parameter.zero_grad()


class Neuron(Module):
    """A fully connected neuron with a configurable activation."""

    def __init__(
        self,
        input_size: int,
        activation: str = "linear",
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not isinstance(input_size, int) or isinstance(input_size, bool):
            raise TypeError("input_size must be an integer.")
        if input_size <= 0:
            raise ValueError("input_size must be positive.")
        if activation not in SUPPORTED_ACTIVATIONS:
            choices = ", ".join(sorted(SUPPORTED_ACTIVATIONS))
            raise ValueError(f"activation must be one of: {choices}.")

        generator = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / input_size) if activation == "relu" else np.sqrt(
            1.0 / input_size
        )
        self.input_size = input_size
        self.activation = activation
        self.weights = [
            Value(weight) for weight in generator.normal(0.0, scale, input_size)
        ]
        self.bias = Value(0.0)

    @property
    def w(self) -> list[Value]:
        """Alias for the weight list, convenient in small educational examples."""

        return self.weights

    @property
    def b(self) -> Value:
        """Alias for the bias value."""

        return self.bias

    def __call__(self, inputs: Sequence[Value | float] | ArrayLike) -> Value:
        try:
            features = list(inputs)
        except TypeError as error:
            raise TypeError(
                "neuron inputs must be a one-dimensional collection."
            ) from error
        if len(features) != self.input_size:
            raise ValueError(
                f"expected {self.input_size} input features, got {len(features)}."
            )

        output = self.bias
        for weight, feature in zip(self.weights, features, strict=True):
            feature_value = feature if isinstance(feature, Value) else Value(feature)
            if np.ndim(feature_value.data) != 0:
                raise ValueError("each neuron input feature must be a scalar.")
            output = output + weight * feature_value

        if self.activation == "linear":
            return output
        return getattr(output, self.activation)()

    def parameters(self) -> list[Value]:
        return [*self.weights, self.bias]


class Layer(Module):
    """A collection of neurons sharing the same inputs and activation."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation: str = "linear",
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not isinstance(output_size, int) or isinstance(output_size, bool):
            raise TypeError("output_size must be an integer.")
        if output_size <= 0:
            raise ValueError("output_size must be positive.")
        generator = rng if rng is not None else np.random.default_rng()
        self.neurons = [
            Neuron(input_size, activation, rng=generator) for _ in range(output_size)
        ]

    def __call__(self, inputs: Sequence[Value | float] | ArrayLike) -> list[Value]:
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [
            parameter
            for neuron in self.neurons
            for parameter in neuron.parameters()
        ]


class MLP(Module):
    """A sequential multilayer perceptron."""

    def __init__(
        self,
        input_size: int,
        layer_sizes: Sequence[int],
        activations: Sequence[str],
        *,
        seed: int | None = None,
    ) -> None:
        sizes = list(layer_sizes)
        activation_names = list(activations)
        if not sizes:
            raise ValueError("layer_sizes must contain at least one layer.")
        if len(sizes) != len(activation_names):
            raise ValueError("provide exactly one activation for each layer.")
        if any(not isinstance(size, int) or isinstance(size, bool) for size in sizes):
            raise TypeError("all layer sizes must be integers.")
        if any(size <= 0 for size in sizes):
            raise ValueError("all layer sizes must be positive.")

        generator = np.random.default_rng(seed)
        all_sizes = [input_size, *sizes]
        self.layers = [
            Layer(
                all_sizes[index],
                all_sizes[index + 1],
                activation_names[index],
                rng=generator,
            )
            for index in range(len(sizes))
        ]

    def __call__(self, inputs: Sequence[Value | float] | ArrayLike) -> list[Value]:
        outputs: Sequence[Value | float] | ArrayLike = inputs
        for layer in self.layers:
            outputs = layer(outputs)
        return list(outputs)

    def parameters(self) -> list[Value]:
        return [
            parameter for layer in self.layers for parameter in layer.parameters()
        ]

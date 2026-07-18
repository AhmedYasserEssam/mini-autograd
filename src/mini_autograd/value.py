"""A small NumPy-backed reverse-mode automatic differentiation engine."""

from __future__ import annotations

from numbers import Real
from typing import Iterable, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray


NumericData: TypeAlias = float | NDArray[np.float64]
Axis: TypeAlias = int | tuple[int, ...] | None


class Value:
    """A number or array together with the graph needed to differentiate it.

    ``Value`` deliberately implements only a compact set of operations. Each
    operation stores a local backward function, while :meth:`backward` handles
    graph traversal and gradient accumulation.
    """

    __array_priority__ = 1000

    def __init__(
        self,
        data: ArrayLike | Real,
        _children: Iterable[Value] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = self._as_float_data(data)
        self.grad: NumericData = self._zeros_like(self.data)
        self._prev = tuple(_children)
        self._op = _op
        self.label = label
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data!r}, grad={self.grad!r})"

    @property
    def op(self) -> str:
        """Return the operation that created this value."""

        return self._op

    @staticmethod
    def _as_float_data(data: ArrayLike | Real) -> NumericData:
        if np.iscomplexobj(data):
            raise TypeError("Value does not support complex numbers.")
        try:
            array = np.asarray(data, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError("Value data must be numeric.") from error
        if array.ndim == 0:
            return float(array)
        return array.copy()

    @staticmethod
    def _ensure_value(other: Value | ArrayLike | Real) -> Value:
        return other if isinstance(other, Value) else Value(other)

    @staticmethod
    def _zeros_like(data: NumericData) -> NumericData:
        if np.ndim(data) == 0:
            return 0.0
        return np.zeros_like(data, dtype=float)

    @staticmethod
    def _ones_like(data: NumericData) -> NumericData:
        if np.ndim(data) == 0:
            return 1.0
        return np.ones_like(data, dtype=float)

    @staticmethod
    def _sum_to_shape(
        gradient: ArrayLike | Real, shape: tuple[int, ...]
    ) -> NumericData:
        """Reduce a broadcast gradient back to an operand's original shape."""

        reduced = np.asarray(gradient, dtype=float)
        if shape == ():
            return float(reduced.sum())

        while reduced.ndim > len(shape):
            reduced = reduced.sum(axis=0)
        for axis, size in enumerate(shape):
            if size == 1 and reduced.shape[axis] != 1:
                reduced = reduced.sum(axis=axis, keepdims=True)
        return np.asarray(reduced.reshape(shape), dtype=float)

    @staticmethod
    def _normalise_axes(axis: Axis, ndim: int) -> tuple[int, ...]:
        if axis is None:
            return tuple(range(ndim))
        raw_axes = (axis,) if isinstance(axis, int) else tuple(axis)
        normalised: list[int] = []
        for item in raw_axes:
            if not isinstance(item, int):
                raise TypeError("axis entries must be integers.")
            adjusted = item + ndim if item < 0 else item
            if adjusted < 0 or adjusted >= ndim:
                raise np.AxisError(item, ndim=ndim)
            if adjusted in normalised:
                raise ValueError("axis contains duplicate entries.")
            normalised.append(adjusted)
        return tuple(normalised)

    def _add_grad(self, gradient: ArrayLike | Real) -> None:
        self.grad = self.grad + self._sum_to_shape(gradient, np.shape(self.data))

    def __add__(self, other: Value | ArrayLike | Real) -> Value:
        other_value = self._ensure_value(other)
        out = Value(self.data + other_value.data, (self, other_value), "+")

        def _backward() -> None:
            self._add_grad(out.grad)
            other_value._add_grad(out.grad)

        out._backward = _backward
        return out

    def __radd__(self, other: Value | ArrayLike | Real) -> Value:
        return self + other

    def __sub__(self, other: Value | ArrayLike | Real) -> Value:
        other_value = self._ensure_value(other)
        out = Value(self.data - other_value.data, (self, other_value), "-")

        def _backward() -> None:
            self._add_grad(out.grad)
            other_value._add_grad(-np.asarray(out.grad))

        out._backward = _backward
        return out

    def __rsub__(self, other: Value | ArrayLike | Real) -> Value:
        return self._ensure_value(other) - self

    def __mul__(self, other: Value | ArrayLike | Real) -> Value:
        other_value = self._ensure_value(other)
        out = Value(self.data * other_value.data, (self, other_value), "*")

        def _backward() -> None:
            self._add_grad(np.asarray(other_value.data) * out.grad)
            other_value._add_grad(np.asarray(self.data) * out.grad)

        out._backward = _backward
        return out

    def __rmul__(self, other: Value | ArrayLike | Real) -> Value:
        return self * other

    def __truediv__(self, other: Value | ArrayLike | Real) -> Value:
        other_value = self._ensure_value(other)
        out = Value(self.data / other_value.data, (self, other_value), "/")

        def _backward() -> None:
            self._add_grad(out.grad / np.asarray(other_value.data))
            other_value._add_grad(
                -out.grad * np.asarray(self.data) / np.asarray(other_value.data) ** 2
            )

        out._backward = _backward
        return out

    def __rtruediv__(self, other: Value | ArrayLike | Real) -> Value:
        return self._ensure_value(other) / self

    def __neg__(self) -> Value:
        return self * -1.0

    def __pow__(self, exponent: Real) -> Value:
        if not isinstance(exponent, Real) or isinstance(exponent, bool):
            raise TypeError("Value powers require a real numeric exponent.")
        power = float(exponent)
        result = np.asarray(self.data) ** power
        out = Value(result, (self,), f"**{power:g}")

        def _backward() -> None:
            if power == 0.0:
                local_gradient = np.zeros_like(self.data, dtype=float)
            else:
                local_gradient = power * np.asarray(self.data) ** (power - 1.0)
            self._add_grad(local_gradient * out.grad)

        out._backward = _backward
        return out

    def sum(self, axis: Axis = None, keepdims: bool = False) -> Value:
        """Sum values over one or more axes."""

        axes = self._normalise_axes(axis, np.ndim(self.data))
        out = Value(
            np.sum(self.data, axis=axis, keepdims=keepdims),
            (self,),
            "sum",
        )

        def _backward() -> None:
            gradient = np.asarray(out.grad)
            if not keepdims:
                for reduced_axis in sorted(axes):
                    gradient = np.expand_dims(gradient, reduced_axis)
            self._add_grad(np.broadcast_to(gradient, np.shape(self.data)))

        out._backward = _backward
        return out

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Value:
        """Average values over one or more axes."""

        axes = self._normalise_axes(axis, np.ndim(self.data))
        divisor = int(np.prod([np.shape(self.data)[item] for item in axes]))
        if divisor == 0:
            raise ValueError("mean is undefined for an empty reduction.")
        return self.sum(axis=axis, keepdims=keepdims) / divisor

    def exp(self) -> Value:
        result = np.exp(self.data)
        out = Value(result, (self,), "exp")

        def _backward() -> None:
            self._add_grad(np.asarray(result) * out.grad)

        out._backward = _backward
        return out

    def log(self) -> Value:
        if np.any(np.asarray(self.data) <= 0.0):
            raise ValueError("log is defined only for positive values.")
        out = Value(np.log(self.data), (self,), "log")

        def _backward() -> None:
            self._add_grad(out.grad / np.asarray(self.data))

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        result = np.tanh(self.data)
        out = Value(result, (self,), "tanh")

        def _backward() -> None:
            self._add_grad((1.0 - np.asarray(result) ** 2) * out.grad)

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        """Apply a numerically stable logistic sigmoid elementwise."""

        data = np.asarray(self.data, dtype=float)
        result_array = np.empty_like(data)
        positive = data >= 0.0
        result_array[positive] = 1.0 / (1.0 + np.exp(-data[positive]))
        exp_data = np.exp(data[~positive])
        result_array[~positive] = exp_data / (1.0 + exp_data)
        result: NumericData = (
            float(result_array) if result_array.ndim == 0 else result_array
        )
        out = Value(result, (self,), "sigmoid")

        def _backward() -> None:
            result_data = np.asarray(result)
            self._add_grad(result_data * (1.0 - result_data) * out.grad)

        out._backward = _backward
        return out

    def relu(self) -> Value:
        result = np.maximum(0.0, self.data)
        out = Value(result, (self,), "relu")

        def _backward() -> None:
            self._add_grad((np.asarray(self.data) > 0.0) * out.grad)

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> Value:
        """Apply stable softmax and use an efficient vector-Jacobian product."""

        data = np.asarray(self.data, dtype=float)
        if data.ndim == 0:
            raise ValueError("softmax requires an array with at least one dimension.")
        (normalised_axis,) = self._normalise_axes(axis, data.ndim)
        shifted = data - np.max(data, axis=normalised_axis, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / np.sum(
            exponentials, axis=normalised_axis, keepdims=True
        )
        out = Value(probabilities, (self,), "softmax")

        def _backward() -> None:
            upstream = np.asarray(out.grad)
            projection = np.sum(
                upstream * probabilities,
                axis=normalised_axis,
                keepdims=True,
            )
            self._add_grad(probabilities * (upstream - projection))

        out._backward = _backward
        return out

    def _topological_order(self) -> list[Value]:
        order: list[Value] = []
        visited: set[Value] = set()

        def visit(node: Value) -> None:
            if node in visited:
                return
            visited.add(node)
            for parent in node._prev:
                visit(parent)
            order.append(node)

        visit(self)
        return order

    def backward(self, gradient: ArrayLike | Real | None = None) -> None:
        """Backpropagate from this value.

        Scalar outputs default to an upstream gradient of one. Array outputs,
        including length-one arrays, require an explicit gradient of the same
        shape.
        """

        if gradient is None:
            if np.ndim(self.data) != 0:
                raise ValueError(
                    "backward() requires an explicit gradient for non-scalar outputs."
                )
            upstream: NumericData = 1.0
        else:
            upstream = self._as_float_data(gradient)
            if np.shape(upstream) != np.shape(self.data):
                raise ValueError(
                    "upstream gradient shape must match the output shape: "
                    f"expected {np.shape(self.data)}, got {np.shape(upstream)}."
                )

        self.grad = upstream
        for node in reversed(self._topological_order()):
            node._backward()

    def zero_grad(self) -> None:
        """Reset gradients for this value and all its graph ancestors."""

        for node in self._topological_order():
            node.grad = self._zeros_like(node.data)

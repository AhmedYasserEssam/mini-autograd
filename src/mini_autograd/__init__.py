"""A compact educational neural-network and automatic-differentiation package."""

from .losses import binary_cross_entropy, mse_loss
from .nn import Layer, MLP, Module, Neuron
from .value import Value

__all__ = [
    "Layer",
    "MLP",
    "Module",
    "Neuron",
    "Value",
    "binary_cross_entropy",
    "mse_loss",
]

__version__ = "0.1.0"

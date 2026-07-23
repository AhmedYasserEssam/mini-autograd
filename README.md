# Mini Autograd

Mini Autograd is an educational reverse-mode automatic differentiation engine and neural-network library built from scratch with Python and NumPy.

It implements computation-graph construction, gradient accumulation, broadcasting-aware backpropagation, vector-Jacobian products, activation functions, losses, neurons, layers, and multilayer perceptrons without relying on PyTorch, TensorFlow, JAX, Keras, or another automatic differentiation framework.

## Features

* Scalar and NumPy-array values
* Reverse-mode automatic differentiation
* NumPy broadcasting support during backpropagation
* Topological computation-graph traversal
* Gradient accumulation across reused graph paths
* Explicit upstream gradients for non-scalar outputs
* Numerically stable sigmoid and softmax operations
* Efficient softmax vector-Jacobian products
* Neural-network modules, neurons, layers, and MLPs
* Mean squared error and binary cross-entropy losses
* Reproducible parameter initialization
* Automated tests with `pytest`
* Complete XOR training example

## Supported operations

### Arithmetic

* Addition
* Subtraction
* Multiplication
* Division
* Negation
* Numeric powers

### Reductions

* Sum
* Mean

### Mathematical functions

* Exponential
* Natural logarithm

### Activation functions

* ReLU
* Sigmoid
* Tanh
* Softmax

## Project structure

```text
mini_autograd_project/
├── examples/
│   └── train_xor.py
├── src/
│   └── mini_autograd/
│       ├── __init__.py
│       ├── losses.py
│       ├── nn.py
│       └── value.py
├── tests/
│   ├── test_nn.py
│   └── test_value.py
├── .gitignore
├── pyproject.toml
└── README.md
```

## Requirements

* Python 3.10 or later
* NumPy
* pandas and Matplotlib for the example
* pytest for testing

## Installation

Clone the repository:

```bash
git clone https://github.com/AhmedYasserEssam/mini-autograd.git
cd mini-autograd
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Upgrade `pip` and install the project:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[demo,dev]"
```

## Quick start

```python
from mini_autograd import Value

x = Value(2.0, label="x")
y = Value(3.0, label="y")

result = x * y + x
result.backward()

print(result.data)  # 8.0
print(x.grad)       # 4.0
print(y.grad)       # 2.0
```

The expression is:

```text
result = x × y + x
```

Its gradients are:

```text
d(result)/dx = y + 1 = 4
d(result)/dy = x     = 2
```

## Array example

```python
from mini_autograd import Value

values = Value([1.0, 2.0, 3.0])
weights = Value([0.5, -1.0, 2.0])

loss = (values * weights).sum()
loss.backward()

print(loss.data)
print(weights.grad)  # [1. 2. 3.]
```

## Non-scalar outputs

Scalar outputs automatically start backpropagation with an upstream gradient of `1`.

```python
loss.backward()
```

Array outputs require an explicit upstream gradient:

```python
from mini_autograd import Value

probabilities = Value([1.0, 2.0, 3.0]).softmax()

probabilities.backward(
    [0.2, -0.1, 0.7]
)

print(probabilities.grad)
```

This calculates a vector-Jacobian product rather than constructing the full softmax Jacobian matrix.

## Building a neural network

```python
from mini_autograd import MLP

model = MLP(
    nin=2,
    nouts=[4, 4, 1],
    activations=["tanh", "tanh", "sigmoid"],
    seed=42,
)

prediction = model([0.0, 1.0])[0]

print(prediction)
print(len(model.parameters()))
```

## Training step

```python
from mini_autograd import MLP, mse_loss

model = MLP(
    nin=2,
    nouts=[4, 4, 1],
    activations=["tanh", "tanh", "sigmoid"],
    seed=42,
)

inputs = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
]

targets = [0.0, 1.0, 1.0, 0.0]

predictions = [model(row)[0] for row in inputs]
loss = mse_loss(predictions, targets)

model.zero_grad()
loss.backward()

learning_rate = 0.1

for parameter in model.parameters():
    parameter.data -= learning_rate * parameter.grad
```

The training process follows four steps:

1. Run the forward pass.
2. Calculate the loss.
3. Run backpropagation.
4. Update the parameters using their gradients.

## XOR example

Run the complete example:

```bash
python examples/train_xor.py
```

The example trains this network:

```text
2 inputs
   ↓
4 tanh neurons
   ↓
4 tanh neurons
   ↓
1 sigmoid output
```

It learns the XOR mapping:

| Input 1 | Input 2 | Target |
| ------: | ------: | -----: |
|       0 |       0 |      0 |
|       0 |       1 |      1 |
|       1 |       0 |      1 |
|       1 |       1 |      0 |

After training, the script creates:

```text
examples/xor_predictions.csv
examples/xor_loss.png
```

## Running the tests

Run:

```bash
python -m pytest
```

The test suite covers:

* Scalar arithmetic gradients
* Values reused across multiple graph paths
* Gradient accumulation
* NumPy broadcasting
* Reduction operations
* Sigmoid finite-difference gradient checking
* Softmax vector-Jacobian products
* Validation for non-scalar backpropagation
* Complete MLP forward and backward passes
* Finite parameter gradients

## How backpropagation works

Each `Value` stores:

* Its numerical data
* Its gradient
* Its parent values
* The operation that created it
* A local backward function

During the forward pass, each operation creates a new `Value` and connects it to its inputs.

During the backward pass:

1. The engine builds a topological ordering of the graph.
2. The final output receives its initial upstream gradient.
3. Nodes are processed in reverse topological order.
4. Each node applies its local derivative.
5. Gradient contributions are accumulated in the parent nodes.

## Broadcasting-aware gradients

NumPy may expand values during forward operations.

For example:

```python
matrix + bias
```

A bias with shape `(3,)` may be broadcast across multiple rows.

During backpropagation, Mini Autograd sums the resulting gradient across the broadcast dimensions so the final bias gradient returns to shape `(3,)`.

## Numerical stability

The sigmoid implementation uses separate formulas for positive and negative values to reduce overflow risk.

Softmax subtracts the maximum input value before exponentiation:

```python
shifted = x - max(x)
```

Subtracting the same constant from every input does not change the final softmax probabilities, but it prevents unnecessarily large exponential values.

## Limitations

Mini Autograd is an educational project, not a production deep-learning framework.

It currently does not provide:

* GPU acceleration
* Matrix multiplication
* Convolutional layers
* Recurrent layers
* Automatic batching
* Optimizer classes
* Model serialization
* Dataset utilities
* Distributed training
* Production-level performance optimization


## Purpose

This project was created to apply and reinforce the concepts I learned from Andrej Karpathy’s educational material on neural networks, automatic differentiation, computation graphs, and backpropagation.

By implementing these components from scratch instead of relying on an existing deep-learning framework, I aimed to develop a clearer understanding of how neural-network training works internally.

The project focuses on:

* Computation graphs
* Reverse-mode automatic differentiation
* The chain rule
* Gradient accumulation
* Broadcasting
* Activation derivatives
* Neural-network forward passes
* Gradient-descent training

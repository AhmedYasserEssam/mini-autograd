"""Train a small multilayer perceptron to solve XOR."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mini_autograd_matplotlib")
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from mini_autograd import MLP, binary_cross_entropy


def main() -> None:
    """Train, report, and save results for the four XOR examples."""

    inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    targets = [0.0, 1.0, 1.0, 0.0]

    model = MLP(
        input_size=2,
        layer_sizes=[4, 1],
        activations=["tanh", "sigmoid"],
        seed=7,
    )
    learning_rate = 0.15
    epochs = 5_000
    losses: list[float] = []

    for epoch in range(1, epochs + 1):
        predictions = [model(features)[0] for features in inputs]
        loss = binary_cross_entropy(predictions, targets)

        model.zero_grad()
        loss.backward()
        for parameter in model.parameters():
            parameter.data -= learning_rate * parameter.grad

        losses.append(float(loss.data))
        if epoch == 1 or epoch % 500 == 0:
            print(f"epoch {epoch:4d} | loss {loss.data:.6f}")

    probabilities = [float(model(features)[0].data) for features in inputs]
    classes = [int(probability >= 0.5) for probability in probabilities]

    print("\nFinal XOR predictions")
    for features, probability, predicted_class in zip(
        inputs, probabilities, classes, strict=True
    ):
        print(
            f"{features} -> probability={probability:.6f}, "
            f"class={predicted_class}"
        )

    if classes != [int(target) for target in targets]:
        raise RuntimeError("training did not converge to a correct XOR classifier.")

    frame = pd.DataFrame(
        {
            "x1": [features[0] for features in inputs],
            "x2": [features[1] for features in inputs],
            "target": [int(target) for target in targets],
            "probability": probabilities,
            "predicted_class": classes,
        }
    )
    frame.to_csv("xor_predictions.csv", index=False)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(range(1, epochs + 1), losses)
    axis.set(title="XOR training loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig("xor_loss.png", dpi=150)
    plt.close(figure)

    print("\nSaved xor_predictions.csv and xor_loss.png")


if __name__ == "__main__":
    main()

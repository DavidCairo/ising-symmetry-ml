"""Day 3: train a classifier and estimate the critical temperature.

Usage
-----
Run the training script from the project root, for example::

    python scripts/03_train.py --model plain --L 16 --epochs 10 --seed 0

The script loads the training and test datasets, trains the selected CNN,
evaluates the mean predicted probability of the ordered phase at each test
temperature, and estimates T_c from the P(ordered) = 0.5 crossing.

The trained model weights, temperature predictions, training history, and
prediction figure are saved to the ``results/`` and ``figures/`` directories.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ising_ml.data import IsingDataset, load_dataset
from ising_ml.exact import critical_temperature
from ising_ml.models import PlainCNN, Z2InvariantCNN
from ising_ml.train import compute_test_metrics, get_device, set_seed, train_model

MODELS = {"plain": PlainCNN, "z2": Z2InvariantCNN}

PROJECT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    """Load data, train a CNN, evaluate its predictions, and save results."""
    parser = argparse.ArgumentParser(description="Train an Ising CNN.")
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="plain",
        help="CNN architecture to train.",
    )
    parser.add_argument("--L", type=int, default=16, help="Lattice size.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_name, L, seed = args.model, args.L, args.seed

    # Set the random seed before model construction to initialise weights reproducibly.
    set_seed(seed)
    device = get_device()
    print(f"Model: {model_name} | L = {L} | seed = {seed} | device: {device}")

    # Load the training and test datasets for the selected lattice size.
    data_dir = PROJECT_DIR / "data"
    train_dataset = IsingDataset(load_dataset(data_dir / f"train_L{L}.npz"))
    test_data = load_dataset(data_dir / f"test_L{L}.npz")
    test_dataset = IsingDataset(test_data)
    print(f"Training samples (incl. validation): {len(train_dataset)}, test samples: {len(test_dataset)}")

    # Build the selected architecture and train using the shared training routine.
    model = MODELS[model_name](channels=16, n_layers=2, kernel_size=3)
    model, history = train_model(
        model,
        train_dataset,
        epochs=args.epochs,
        device=device,
        seed=seed,
    )

    # Evaluate test accuracy and estimate T_c from the P(ordered) = 0.5 crossing.
    test_accuracy, estimated_Tc, temps, mean_p = compute_test_metrics(
        model,
        test_dataset,
        test_data,
        device,
    )
    exact_Tc = critical_temperature()

    if estimated_Tc is None:
        print("The prediction curve did not cross P(Ordered) = 0.5.")
    else:
        relative_error = abs(estimated_Tc - exact_Tc) / exact_Tc
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Estimated T_c: {estimated_Tc:.4f}")
        print(f"Exact T_c: {exact_Tc:.4f}")
        print(f"Relative error: {100 * relative_error:.2f}%")

    # Create output directories and save the model, predictions, and figure.
    results_dir = PROJECT_DIR / "results"
    figures_dir = PROJECT_DIR / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{model_name}_L{L}_seed{seed}"

    model_path = results_dir / f"{tag}.pt"
    torch.save(model.state_dict(), model_path)

    np.savez(
        results_dir / f"predictions_{tag}.npz",
        T=temps,
        p=mean_p,
        **{k: np.asarray(v) for k, v in history.items()},
    )

    # Plot the predicted ordered-phase probability and mark both critical temperatures.
    fig, ax = plt.subplots()
    ax.plot(temps, mean_p, marker="o", markersize=3, label=f"{model_name} CNN prediction")
    ax.axhline(0.5, linestyle="--", label="P(Ordered) = 0.5")
    ax.axvline(exact_Tc, linestyle=":", label=rf"Exact $T_c$ = {exact_Tc:.4f}")
    if estimated_Tc is not None:
        ax.axvline(
            estimated_Tc,
            linestyle="--",
            label=rf"Estimated $T_c$ = {estimated_Tc:.4f}",
        )
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Mean P(Ordered)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()

    figure_path = figures_dir / f"predictions_vs_T_{tag}.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    print(f"Saved model: {model_path}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()

"""Day 3: train a classifier and locate T_c from its output.

Usage idea:
  python scripts/03_train.py --model plain --L 16 --epochs 10 --seed 0

Steps:
  1. load data/train_L{L}.npz, split off ~10% as validation set
  2. build the model, Adam optimizer, BCEWithLogitsLoss
  3. train for a few epochs, printing train loss and val accuracy per epoch
  4. on the test set: average predicted P(ordered) per temperature
  5. estimate T_c as the temperature where that curve crosses 0.5
     (linear interpolation between the two neighbouring points is fine)
  6. save the model weights to results/ and the figure
     figures/prediction_vs_T_{model}_L{L}.png (with the exact T_c marked)

Write the estimated T_c and the relative error w.r.t. Onsager into the README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from ising_ml.data import IsingDataset, load_dataset
from ising_ml.exact import critical_temperature
from ising_ml.models import PlainCNN, Z2InvariantCNN
from ising_ml.train import evaluate, get_device, predict_proba, train_one_epoch

MODELS = {"plain": PlainCNN, "z2": Z2InvariantCNN}


def estimate_crossing(temperatures, probabilities):
    """Estimate  where P(Ordered) crosses 0.5 with a linear interpolation"""
    for i in range(len(temperatures) - 1):
        p1 = probabilities[i]
        p2 = probabilities[i + 1]

        if (p1 - 0.5) * (p2 - 0.5) <= 0 and p1 != p2:
            t1 = temperatures[i]
            t2 = temperatures[i + 1]

            return t1 + (0.5 - p1) * (t2 - t1) / (p2 - p1)
    return None


def main():
    parser = argparse.ArgumentParser(description="Train an Ising CNN.")
    parser.add_argument("--model", choices=MODELS, default="plain", help="CNN architecture to train.")
    parser.add_argument("--L", type=int, default=16, help="Lattice size.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_name = args.model
    L = args.L
    seed = args.seed
    n_epochs = args.epochs

    batch_size = 64

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"Model: {model_name}")
    print(f"random seed: {seed}")
    print(f"lattice size: {L}")

    device = get_device()
    print(f"using device: {device}")

    # ----
    # 1. Load datasets from 02_generate_data.py
    # ----
    data_dir = Path(__file__).resolve().parent.parent / "data"
    train_path = data_dir / f"train_L{L}.npz"
    test_path = data_dir / f"test_L{L}.npz"

    train_data = load_dataset(train_path)
    test_data = load_dataset(test_path)

    train_dataset = IsingDataset(train_data)
    test_dataset = IsingDataset(test_data)

    # ----
    # 2. Training data and validation subset split
    # ----
    n_val = int(0.1 * len(train_dataset))
    n_train = len(train_dataset) - n_val

    split_generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(train_dataset, [n_train, n_val], generator=split_generator)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    print(f"Training samples: {n_train}, Validation samples: {n_val}, Test samples: {len(test_dataset)}")

    # ----
    # 3. Initialise the CNN
    # ----

    model_class = MODELS[model_name]

    model = model_class(channels=16, n_layers=2, kernel_size=3).to(device)

    loss_fn = torch.nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ----
    # 4. Train the model
    # ----

    for epoch in range(n_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate(model, val_loader, loss_fn, device)

        print(
            f"Epoch {epoch + 1}/{n_epochs}: "
            f"Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {val_metrics['loss']:.4f}, "
            f"Validation Accuracy: {val_metrics['accuracy']:.4f}"
        )

    # ----
    # 5. Evaluate final model
    # ----

    probabilities = predict_proba(
        model,
        test_dataset.spins,
        device,
    ).numpy()

    test_temperatures = np.asarray(test_data["T"])

    unique_temperatures = np.unique(test_temperatures)

    mean_probabilities = np.array([probabilities[test_temperatures == T].mean() for T in unique_temperatures])

    estimated_Tc = estimate_crossing(unique_temperatures, mean_probabilities)
    exact_Tc = critical_temperature()

    if estimated_Tc is None:
        print("The prediction curve did not cross P(Ordered) = 0.5.")
    else:
        relative_error = abs(estimated_Tc - exact_Tc) / exact_Tc

        print(f"Estimated T_c: {estimated_Tc:.4f}")
        print(f"Exact T_c: {exact_Tc:.4f}")
        print(f"Relative error: {100 * relative_error:.2f}%")

    # ----
    # 6. Save model and create prediction figure
    # ----

    project_dir = Path(__file__).resolve().parent.parent
    results_dir = project_dir / "results"
    figures_dir = project_dir / "figures"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_path = results_dir / f"{model_name}_L{L}_seed{seed}.pt"
    torch.save(model.state_dict(), model_path)

    prediction_path = results_dir / f"predictions_{model_name}_L{L}_seed{seed}.npz"
    np.savez(
        prediction_path,
        T=unique_temperatures,
        p=mean_probabilities,
    )

    fig, ax = plt.subplots()

    ax.plot(
        unique_temperatures,
        mean_probabilities,
        marker="o",
        markersize=3,
        label=f"{model_name} CNN prediction",
    )
    ax.axhline(0.5, linestyle="--", label="P(Ordered) = 0.5")
    ax.axvline(exact_Tc, linestyle=":", label=rf"Exact $T_c$ = {exact_Tc:.4f}")

    if estimated_Tc is not None:
        ax.axvline(estimated_Tc, linestyle="--", label=rf"Estimated $T_c$ = {estimated_Tc:.4f}")

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Mean P(Ordered)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()

    figure_path = figures_dir / f"predictions_vs_T_{model_name}_L{L}_seed{seed}.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    print(f"Saved model: {model_path}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()

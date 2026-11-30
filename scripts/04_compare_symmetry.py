"""Day 4: Does building in the Z2 symmetry help?

Experiments
-----------
1. Data efficiency
   Train PlainCNN and Z2InvariantCNN on training sets of increasing size
   (e.g. 50, 100, 200, 500, 1000, and all configurations). For each size and
   model, repeat with 3-5 seeds and record test accuracy and the T_c estimate.
   Plot accuracy versus training-set size on a logarithmic x-axis, showing
   the mean and standard deviation over seeds.

2. Symmetry test
   Train PlainCNN only on configurations with m > 0, excluding ordered
   configurations with negative magnetization. Then evaluate on ordered
   configurations with m < 0. Compare the plain and Z2-invariant models:
   the plain network has never seen the other vacuum.

Save figures to ``figures/`` and summarise the results in the README in
3-4 sentences.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Subset

from ising_ml.data import IsingDataset, load_dataset
from ising_ml.exact import critical_temperature
from ising_ml.models import PlainCNN, Z2InvariantCNN
from ising_ml.train import (
    compute_test_metrics,
    epochs_for_min_steps,
    get_device,
    predict_proba,
    set_seed,
    train_model,
)

MODELS = {"plain": PlainCNN, "z2": Z2InvariantCNN}

SUBSET_SIZES = [50, 100, 200, 500, 1000]


def nested_temperature_subsets(
    temperatures: np.ndarray, sizes: list[int], seed: int
) -> dict[int, np.ndarray]:
    """Create nested, approximately temperature-balanced index subsets.

    Parameters
    ----------
    temperatures : array of shape (N,)
        Temperature associated with each configuration.
    sizes : list of int
        Requested subset sizes, in increasing order.
    seed : int
        Seed used to shuffle configurations at each temperature.

    Returns
    -------
    Dictionary mapping each requested size to an array of dataset indices.
    """
    rng = np.random.default_rng(seed)
    by_temperature = []

    for temperature in np.unique(temperatures):
        indices = np.flatnonzero(temperatures == temperature)
        rng.shuffle(indices)
        by_temperature.append(indices)

    # Interleave configurations from each temperature.
    ordered = []
    max_count = max(len(indices) for indices in by_temperature)

    for position in range(max_count):
        for indices in by_temperature:
            if position < len(indices):
                ordered.append(indices[position])

    ordered = np.asarray(ordered, dtype=np.int64)

    if max(sizes) > len(ordered):
        raise ValueError(f"Requested {max(sizes)} samples, only {len(ordered)} available.")

    # Use prefixes so every smaller subset is contained in the larger ones.
    return {size: ordered[:size] for size in sizes}


def fit_model(
    dataset: IsingDataset,
    selected_indices: np.ndarray,
    model_name: str,
    seed: int,
    epochs: int,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, list[float]]]:
    """Train one model on the selected configurations.

    The training function also creates the validation split.

    Parameters
    ----------
    dataset : IsingDataset
        Full training dataset.
    selected_indices : array of int
        Indices of configurations to use.
    model_name : str
        Key identifying the model architecture in ``MODELS``.
    seed : int
        Random seed for reproducibility.
    epochs : int
        Number of training epochs.
    device : torch.device
        Device on which to train the model.

    Returns
    -------
    Trained model and training history.
    """
    set_seed(seed)
    model = MODELS[model_name](channels=16, n_layers=2, kernel_size=3)
    subset = Subset(dataset, selected_indices.tolist())
    return train_model(model, subset, epochs=epochs, device=device, seed=seed, verbose=False)


def run_efficiency(
    train_data: dict,
    test_data: dict,
    train_dataset: IsingDataset,
    test_dataset: IsingDataset,
    results_dir: Path,
    figures_dir: Path,
    L: int,
    repeats: int,
    min_steps: int,
    epochs: int,
    device: torch.device,
) -> None:
    """Compare test accuracy and T_c error as training-set size increases.

    For each model, subset size, and repeat, train a model and evaluate it
    on the shared test dataset. Save the per-run results and summary figure.
    """
    temperatures = np.asarray(train_data["T"])
    n_total = len(temperatures)

    sizes = [size for size in SUBSET_SIZES if size <= n_total]
    if n_total not in sizes:
        sizes.append(n_total)

    exact_tc = critical_temperature()
    records = []

    for model_name in MODELS:
        for repeat in range(repeats):
            seed = 1000 + repeat
            subsets = nested_temperature_subsets(temperatures, sizes, seed)
            batch_size = 64

            for size in sizes:
                indices = subsets[size]

                epochs_for_size = epochs_for_min_steps(
                    epochs=epochs,
                    dataset_size=len(indices),
                    min_steps=min_steps,
                    batch_size=batch_size,
                    val_fraction=0.1,
                )

                print(
                    f"\nEfficiency: model={model_name}, "
                    f"size={size}, repeat={repeat + 1}/{repeats}, seed={seed}, "
                    f"epochs={epochs_for_size}"
                )

                model, _ = fit_model(train_dataset, subsets[size], model_name, seed, epochs_for_size, device)

                accuracy, estimated_tc, _, _ = compute_test_metrics(model, test_dataset, test_data, device)

                tc_error = abs(estimated_tc - exact_tc) if estimated_tc is not None else np.nan

                records.append((model_name, size, repeat, accuracy, estimated_tc, tc_error))

                print(f"test accuracy={accuracy:.4f}, T_c estimate={estimated_tc}, |T_c error| ={tc_error}")
    dtype = [
        ("model", "U8"),
        ("size", "i4"),
        ("repeat", "i4"),
        ("accuracy", "f8"),
        ("estimated_tc", "f8"),
        ("tc_abs_error", "f8"),
    ]
    results = np.array(records, dtype=dtype)

    results_path = results_dir / f"efficiency_L{L}.npz"
    np.savez(results_path, results=results, exact_tc=exact_tc)
    print(f"\nSaved efficiency results: {results_path}")

    # Plot the mean and standard deviation across repeats.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

    for model_name in MODELS:
        model_records = results[results["model"] == model_name]

        mean_accuracy = []
        std_accuracy = []
        mean_tc_error = []
        std_tc_error = []

        for size in sizes:
            group = model_records[model_records["size"] == size]
            mean_accuracy.append(group["accuracy"].mean())
            std_accuracy.append(group["accuracy"].std(ddof=1) if repeats > 1 else 0)

            errors = group["tc_abs_error"]
            errors = errors[np.isfinite(errors)]
            mean_tc_error.append(errors.mean() if len(errors) else np.nan)
            std_tc_error.append(errors.std(ddof=1) if len(errors) > 1 else 0)

        ax[0].errorbar(sizes, mean_accuracy, yerr=std_accuracy, marker="o", capsize=3, label=model_name)
        ax[1].errorbar(sizes, mean_tc_error, yerr=std_tc_error, marker="o", capsize=3, label=model_name)

    ax[0].set_xscale("log")
    ax[0].set_xlabel("Training subset size")
    ax[0].set_ylabel("Test accuracy")
    ax[0].set_title("Data efficiency")
    ax[0].legend()

    ax[1].set_xscale("log")
    ax[1].set_xlabel("Training subset size")
    ax[1].set_ylabel(r"Absolute $T_c$ error")
    ax[1].set_title(r"Critical temperature error")
    ax[1].legend()

    fig.tight_layout()
    figure_path = figures_dir / f"efficiency_L{L}.png"
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    print(f"Saved efficiency figure: {figure_path}")


def run_symmetry(
    train_data: dict,
    test_data: dict,
    train_dataset: IsingDataset,
    test_dataset: IsingDataset,
    results_dir: Path,
    figures_dir: Path,
    L: int,
    min_steps: int,
    epochs: int,
    device: torch.device,
    seeds: tuple[int, ...] = (2024, 2025, 2026),
) -> None:
    """Test generalisation to ordered configurations with negative magnetisation.

    Train using all disordered examples and only positive-magnetization
    ordered examples. Evaluate on both positive and negative ordered sectors,
    then measure the model's exact response to spin reversal.
    """

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Select the training and test configurations.

    train_labels = np.asarray(train_data["label"])
    train_spins = np.asarray(train_data["spins"])
    train_m = train_spins.mean(axis=(1, 2))

    # Keep all disordered examples and only positive-magnetization
    # configurations from the ordered phase.
    train_indices = np.flatnonzero((train_labels == 0) | ((train_labels == 1) & (train_m > 0)))

    test_labels = np.asarray(test_data["label"])
    test_spins = np.asarray(test_data["spins"])
    test_m = test_spins.mean(axis=(1, 2))

    # Separate ordered configurations by the sign of their magnetization.
    negative_ordered_indices = np.flatnonzero((test_labels == 1) & (test_m < 0) & (test_data["T"] <= 1.8))
    positive_ordered_indices = np.flatnonzero((test_labels == 1) & (test_m > 0) & (test_data["T"] <= 1.8))

    if len(positive_ordered_indices) == 0:
        raise ValueError("No positive-magnetization ordered configurations in test set.")
    if len(negative_ordered_indices) == 0:
        raise ValueError("No negative-magnetization ordered configurations in test set.")

    print(f"\nSymmetry experiment: {len(train_indices)} training examples")
    print(f"Seen positive sector: {len(positive_ordered_indices)} test examples")
    print(f"Unseen negative sector: {len(negative_ordered_indices)} test examples")
    print(f"Seeds: {seeds}")

    # Construct a dataset containing only the selected training examples.
    symmetry_train_dataset = Subset(
        train_dataset,
        train_indices.tolist(),
    )

    batch_size = 64

    epochs_for_size = epochs_for_min_steps(
        epochs=epochs,
        dataset_size=len(symmetry_train_dataset),
        min_steps=min_steps,
        batch_size=batch_size,
        val_fraction=0.1,
    )

    print(
        f"Symmetry training: {epochs_for_size} epochs "
        f"({batch_size} samples/batch, at least {min_steps} steps)"
    )

    # Train and evaluate each model over multiple seeds.

    records = []

    for model_name, model_class in MODELS.items():
        for seed in seeds:
            print(f"\nSymmetry: model={model_name}, seed={seed}")

            # Set the seed before initialising the model.
            set_seed(seed)

            model = model_class(
                channels=16,
                n_layers=2,
                kernel_size=3,
            ).to(device)

            # Train using the shared training function.
            model, history = train_model(
                model=model,
                dataset=symmetry_train_dataset,
                epochs=epochs_for_size,
                device=device,
                batch_size=64,
                seed=seed,
                verbose=False,
            )

            # Evaluate the positive-magnetization sector seen during training.

            positive_spins = test_dataset.spins[positive_ordered_indices]

            positive_probabilities = predict_proba(
                model,
                positive_spins,
                device,
            ).numpy()

            positive_accuracy = np.mean(positive_probabilities > 0.5)
            mean_positive_p_ordered = positive_probabilities.mean()

            # Evaluate the negative-magnetization sector excluded from training.

            negative_spins = test_dataset.spins[negative_ordered_indices]

            negative_probabilities = predict_proba(
                model,
                negative_spins,
                device,
            ).numpy()

            negative_accuracy = np.mean(negative_probabilities > 0.5)
            mean_negative_p_ordered = negative_probabilities.mean()

            # Compare predictions for each configuration and its spin reversal.

            paired_spins = positive_spins

            flipped_spins = -paired_spins

            paired_probabilities = predict_proba(
                model,
                torch.cat(
                    [paired_spins, flipped_spins],
                    dim=0,
                ),
                device,
            ).numpy()

            n_pairs = len(paired_spins)

            p_original = paired_probabilities[:n_pairs]
            p_flipped = paired_probabilities[n_pairs:]

            max_flip_difference = np.max(np.abs(p_original - p_flipped))

            # Store the metrics for this model and seed.

            records.append(
                (
                    model_name,
                    seed,
                    positive_accuracy,
                    mean_positive_p_ordered,
                    negative_accuracy,
                    mean_negative_p_ordered,
                    max_flip_difference,
                )
            )

            print(f"  seen sector accuracy: {positive_accuracy:.4f}")
            print(f"  seen sector mean P(ordered): {mean_positive_p_ordered:.4f}")
            print(f"  unseen sector accuracy: {negative_accuracy:.4f}")
            print(f"  unseen sector mean P(ordered): {mean_negative_p_ordered:.4f}")
            print(f"  max |P(x) - P(-x)|: {max_flip_difference:.3e}")

            # Save the trained model for this seed.
            model_path = results_dir / f"symmetry_{model_name}_L{L}_seed{seed}.pt"
            torch.save(model.state_dict(), model_path)

    # Save the results for each individual seed.

    symmetry_results = np.array(
        records,
        dtype=[
            ("model", "U16"),
            ("seed", "i4"),
            ("positive_accuracy", "f8"),
            ("mean_positive_p_ordered", "f8"),
            ("negative_accuracy", "f8"),
            ("mean_negative_p_ordered", "f8"),
            ("max_flip_difference", "f8"),
        ],
    )

    results_path = results_dir / f"symmetry_L{L}.npz"

    np.savez(
        results_path,
        results=symmetry_results,
    )

    print(f"\nSaved symmetry results: {results_path}")

    # Summarise results across seeds and create the grouped plot.

    model_names = list(MODELS)

    positive_means = []
    positive_stds = []
    negative_means = []
    negative_stds = []

    for model_name in model_names:
        model_results = symmetry_results[symmetry_results["model"] == model_name]

        positive_values = model_results["positive_accuracy"]
        negative_values = model_results["negative_accuracy"]

        positive_means.append(positive_values.mean())
        negative_means.append(negative_values.mean())

        # Use the sample standard deviation when multiple seeds are available.
        ddof = 1 if len(model_results) > 1 else 0

        positive_stds.append(positive_values.std(ddof=ddof))
        negative_stds.append(negative_values.std(ddof=ddof))

    # Plot seen and unseen sectors side by side for each architecture.
    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.bar(
        x - width / 2,
        positive_means,
        width,
        yerr=positive_stds,
        capsize=4,
        label=r"Seen sector ($m > 0$)",
    )

    ax.bar(
        x + width / 2,
        negative_means,
        width,
        yerr=negative_stds,
        capsize=4,
        label=r"Unseen sector ($m < 0$)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Generalisation to negative magnetization")
    ax.legend()

    fig.tight_layout()

    figure_path = figures_dir / f"symmetry_L{L}.png"

    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    print(f"Saved symmetry figure: {figure_path}")


def main():
    parser = argparse.ArgumentParser(description="Day 4 Ising CNN experiments.")
    parser.add_argument(
        "--experiment",
        choices=["efficiency", "symmetry", "all"],
        default="all",
    )
    parser.add_argument("--L", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"
    results_dir = project_dir / "results"
    figures_dir = project_dir / "figures"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_dataset(data_dir / f"train_L{args.L}.npz")
    test_data = load_dataset(data_dir / f"test_L{args.L}.npz")

    train_dataset = IsingDataset(train_data)
    test_dataset = IsingDataset(test_data)

    device = get_device()
    print(f"Device: {device}")
    print(f"Lattice size: {args.L}")
    print(f"Epochs: {args.epochs}")
    print(f"Repeats: {args.repeats}")

    if args.experiment in ("efficiency", "all"):
        run_efficiency(
            train_data,
            test_data,
            train_dataset,
            test_dataset,
            results_dir,
            figures_dir,
            args.L,
            args.repeats,
            args.min_steps,
            args.epochs,
            device,
        )

    if args.experiment in ("symmetry", "all"):
        run_symmetry(
            train_data,
            test_data,
            train_dataset,
            test_dataset,
            results_dir,
            figures_dir,
            args.L,
            args.min_steps,
            args.epochs,
            device,
        )


if __name__ == "__main__":
    main()

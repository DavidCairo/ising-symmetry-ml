"""Suggested set-up (adjust if it is too slow on your laptop):
  * L = 16 (later also 8, 24, 32)
  * training temperatures: e.g. 20 values in [1.0, 1.8] and 20 in [2.8, 3.6]
    -- deliberately leave a gap around T_c, so the network never sees
    critical configurations during training;
  * test temperatures: a fine grid over the whole range [1.0, 3.6];
  * a few hundred configurations per temperature.

Save with ising_ml.data.save_dataset to e.g. data/train_L16.npz and
data/test_L16.npz. data/ is git-ignored: datasets are regenerated from the
script, not committed. Use a fixed seed and print it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ising_ml.data import generate_dataset, save_dataset


def main():
    # ----
    # 1. Settings
    # ----
    parser = argparse.ArgumentParser(description="Generate Ising configuration datasets.")
    parser.add_argument("--L", type=int, default=16, help="Lattice size.")
    parser.add_argument(
        "--n-per-T",
        type=int,
        default=200,
        help="Number of configurations per temperature.",
    )
    args = parser.parse_args()

    L = args.L
    n_per_T = args.n_per_T
    seed = 42

    n_therm = 1000
    n_between = 10

    print(f"random seed: {seed}")
    print(f"lattice size: {L}")
    print(f"number of configurations per temperature: {n_per_T}")

    # ----
    # 2. Define training and test temperatures
    # ----

    # Training temperatures
    T_ordered = np.linspace(1.0, 1.8, 20)
    T_disordered = np.linspace(2.8, 3.6, 20)

    temperatures_train = np.concatenate([T_ordered, T_disordered])

    # Test temperatures
    temperatures_test = np.linspace(1.0, 3.6, 100)

    print(
        f"{len(temperatures_train)} training temperatures in "
        f"[{T_ordered.min():.2f}, {T_ordered.max():.2f}]"
        " and"
        f" [{T_disordered.min():.2f}, {T_disordered.max():.2f}]"
    )
    print(
        f"{len(temperatures_test)} test temperatures in "
        f"[{temperatures_test.min():.2f}, {temperatures_test.max():.2f}]"
    )

    # ----
    # 3. Generate datasets
    # ----

    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / f"train_L{L}.npz"
    test_path = data_dir / f"test_L{L}.npz"

    simulation_kwargs = {
        "n_therm": n_therm,
        "n_between": n_between,
    }

    print(f"Generating training dataset at {train_path}...")

    train_data = generate_dataset(
        L=L,
        temperatures=temperatures_train,
        n_per_T=n_per_T,
        seed=seed,
        **simulation_kwargs,
    )
    save_dataset(path=train_path, data=train_data)

    print(f"Training dataset saved to {train_path}.")

    print(f"Generating test dataset at {test_path}...")

    test_data = generate_dataset(
        L=L,
        temperatures=temperatures_test,
        n_per_T=n_per_T,
        seed=seed + 1,
        **simulation_kwargs,
    )
    save_dataset(path=test_path, data=test_data)

    print(f"Saved test dataset to {test_path}.")


if __name__ == "__main__":
    main()

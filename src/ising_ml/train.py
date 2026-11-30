"""Training and evaluation loops.

Keep these functions generic: they should work for any model in
``ising_ml.models`` and any DataLoader yielding (x, y) pairs.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from ising_ml.analysis import estimate_crossing, mean_prediction_per_T


def get_device() -> torch.device:
    """Use Apple-silicon GPU (mps) or CUDA when available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """One pass over ``loader``. Returns the mean training loss.

    The canonical loop: model.train(); for each batch: move to device,
    zero_grad, forward, loss, backward, step. Accumulate the loss weighted
    by batch size.
    """

    # Set the model to training mode
    model.train()

    total_loss = 0.0
    total_samples = 0

    # Iterate over the DataLoader
    for x, y in loader:
        # Move data to the specified device
        x, y = x.to(device), y.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(x)
        loss = loss_fn(logits, y.float())

        # Backward pass and optimization step
        loss.backward()
        optimizer.step()

        # Accumulate the total loss and sample count
        batch_size = x.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    # Return average loss
    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> dict[str, float]:
    """Return {"loss": mean loss, "accuracy": fraction correct} on ``loader``."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct_predictions = 0

    # Iterate over the DataLoader without computing gradients
    for x, y in loader:
        # Move data to the specified device
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits = model(x)

        # Compute the loss
        loss = loss_fn(logits, y)

        # Accumulate the total loss and sample count
        total_loss += loss.item() * x.size(0)

        # Accumulate total sample count
        total_samples += x.size(0)

        # Count correct predictions
        predictions = logits > 0
        correct = predictions == (y > 0.5)

        correct_predictions += correct.sum().item()

    return {
        "loss": total_loss / total_samples,
        "accuracy": correct_predictions / total_samples,
    }


@torch.no_grad()
def predict_proba(
    model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int = 512
) -> torch.Tensor:
    """Probability of "ordered" (sigmoid of the logit) for every sample in x, shape (N,)."""
    model.eval()

    probabilities = []

    for i in range(0, x.size(0), batch_size):
        # Get the current batch and move it to the specified device
        batch_x = x[i : i + batch_size].to(device)

        # Forward pass through the model
        logits = model(batch_x)

        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(logits)

        # Append the probabilities to the list
        probabilities.append(probs.cpu())

    # Combine all batches into one tensor
    return torch.cat(probabilities, dim=0)


def set_seed(seed: int) -> None:
    """Set random seeds for a reproducible training run."""
    np.random.seed(seed)  # noqa: NPY002 -- seeds any legacy np.random use in scripts
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: nn.Module,
    dataset: Dataset,
    epochs: int,
    device: torch.device,
    batch_size: int = 64,
    val_fraction: float = 0.1,
    seed: int = 42,
    learning_rate: float = 1e-3,
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train a model using a training/validation split.

    Args:
        model: Model to train.
        dataset: Dataset yielding (x, y) pairs.
        epochs: Number of training epochs.
        device: Device on which to train.
        batch_size: Batch size for training and validation.
        val_fraction: Fraction of the dataset used for validation.
        seed: Seed for the split and training-data shuffle.
        learning_rate: Learning rate for Adam.
        verbose: Whether to print epoch metrics.

    Returns:
        The trained model and a dictionary containing training history.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    model = model.to(device)

    n_val = int(val_fraction * len(dataset))
    n_train = len(dataset) - n_val
    if n_val == 0 or n_train == 0:
        raise ValueError("Dataset too small for this val_fraction.")

    train_subset, val_subset = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val = evaluate(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_accuracy"].append(val["accuracy"])

        if verbose:
            print(
                f"Epoch {epoch + 1}/{epochs}: train loss {train_loss:.4f}, "
                f"val loss {val['loss']:.4f}, val acc {val['accuracy']:.4f}"
            )

    return model, history


def compute_test_metrics(model, test_dataset, test_data, device):
    """Return test accuracy, estimated T_c, and the mean P(ordered) curve."""
    probabilities = predict_proba(model, test_dataset.spins, device).numpy()

    labels = np.asarray(test_data["label"])
    accuracy = float(np.mean((probabilities > 0.5) == (labels > 0.5)))

    temps, mean_p = mean_prediction_per_T(test_data["T"], probabilities)
    estimated_tc = estimate_crossing(temps, mean_p)

    return accuracy, estimated_tc, temps, mean_p


def epochs_for_min_steps(
    epochs: int,
    dataset_size: int,
    min_steps: int,
    batch_size: int = 64,
    val_fraction: float = 0.1,
) -> int:
    """Ensure training performs at least min_steps optimizer updates."""
    n_val = int(val_fraction * dataset_size)
    n_train = dataset_size - n_val

    if n_train <= 0:
        raise ValueError("Dataset must contain training samples.")

    batches_per_epoch = math.ceil(n_train / batch_size)

    return max(
        epochs,
        math.ceil(min_steps / batches_per_epoch),
    )

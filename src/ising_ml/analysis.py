"""Analysis utilities for Ising model experiments."""

from __future__ import annotations

import numpy as np


def estimate_crossing(
    temperatures: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> float | None:
    """Estimate the critical temperature from a probability crossing.

    Finds the temperature at which the predicted probability of belonging
    to the ordered phase crosses `threshold`, using linear interpolation
    between the two nearest temperature points.

    Args:
        temperatures: Array of temperatures, in ascending order.
        probabilities: Predicted probability of belonging to the ordered
            phase at each temperature.
        threshold: Probability at which to estimate the crossing.

    Returns:
        Estimated crossing temperature, or None if no crossing is found.
    """
    temperatures = np.asarray(temperatures)
    probabilities = np.asarray(probabilities)

    if temperatures.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Temperatures and probabilities must be 1D arrays.")

    if len(temperatures) != len(probabilities):
        raise ValueError("Temperatures and probabilities must have equal length.")

    if len(temperatures) < 2:
        return None

    for i in range(len(temperatures) - 1):
        p1 = probabilities[i]
        p2 = probabilities[i + 1]

        if (p1 - threshold) * (p2 - threshold) <= 0 and p1 != p2:
            t1 = temperatures[i]
            t2 = temperatures[i + 1]

            return t1 + (threshold - p1) * (t2 - t1) / (p2 - p1)
    return None


def mean_prediction_per_T(
    temperatures: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average the per-sample P(ordered) at each distinct temperature.

    Args:
        temperatures: Temperature of every sample, shape (N,).
        probabilities: Predicted P(ordered) of every sample, shape (N,).

    Returns:
        (sorted unique temperatures, mean probability at each of them).
    """
    temperatures = np.asarray(temperatures)
    probabilities = np.asarray(probabilities)
    if temperatures.shape != probabilities.shape:
        raise ValueError("temperatures and probabilities must have the same shape.")

    unique_T = np.unique(temperatures)
    means = np.array([probabilities[temperatures == T].mean() for T in unique_T])
    return unique_T, means

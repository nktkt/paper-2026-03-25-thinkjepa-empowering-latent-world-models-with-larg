"""Recursive rollout for long-horizon latent forecasting.

Implements the rollout strategy from Section 3.3:
  Eq. 3: F_hat_k^fut = g(F_k^past)
  Eq. 4: F_{k+1}^past <- F_hat_k^fut
  Eq. 5: With VLM guidance: F_hat^fut = g(F^past(v_d); phi(v_u), p)
"""

from __future__ import annotations

import torch

from .predictor import VJEPAPredictor


def recursive_rollout(
    predictor: VJEPAPredictor,
    initial_past: torch.Tensor,
    num_steps: int,
    num_future_per_step: int,
    film_params: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> list[torch.Tensor]:
    """Perform recursive rollout for long-horizon forecasting.

    At each step k:
      1. Predict future tokens from current past tokens (Eq. 3)
      2. Set past tokens for next step to predicted future (Eq. 4)

    Args:
        predictor: The V-JEPA predictor module.
        initial_past: Initial past tokens (B, T_p, P, D).
        num_steps: Number of rollout steps.
        num_future_per_step: T_f per step.
        film_params: Optional VLM guidance (same for all steps).

    Returns:
        List of predicted future token tensors, one per step.
        Each tensor has shape (B, T_f, P, D).
    """
    predictions = []
    current_past = initial_past

    for _ in range(num_steps):
        # Eq. 3 / Eq. 5: predict future from current past
        predicted_future = predictor(current_past, num_future_per_step, film_params)
        predictions.append(predicted_future)

        # Eq. 4: shift window for next step
        current_past = predicted_future

    return predictions


def rollout_to_sequence(
    predictions: list[torch.Tensor],
    initial_past: torch.Tensor | None = None,
) -> torch.Tensor:
    """Concatenate rollout predictions into a full-length sequence.

    Optionally prepends the initial past tokens to form the complete
    sequence for downstream prediction.

    Args:
        predictions: List of predicted future tokens from rollout.
        initial_past: Optional initial past tokens to prepend.

    Returns:
        Full sequence (B, T_total, P, D).
    """
    parts = []
    if initial_past is not None:
        parts.append(initial_past)
    parts.extend(predictions)
    return torch.cat(parts, dim=1)


def compute_rollout_metrics_at_horizons(
    predictions: list[torch.Tensor],
    targets: list[torch.Tensor],
    metric_fn: callable,
    horizons: list[int] | None = None,
) -> dict[int, float]:
    """Compute metrics at different rollout horizons.

    Args:
        predictions: List of predicted tokens per step.
        targets: List of target tokens per step.
        metric_fn: Function(pred, target) -> scalar.
        horizons: Cumulative horizon values to report at.
            Default: accumulate all steps.

    Returns:
        Dict mapping horizon -> metric value.
    """
    if horizons is None:
        horizons = list(range(1, len(predictions) + 1))

    # Concatenate predictions and targets up to each horizon
    results = {}
    for h in horizons:
        steps = min(h, len(predictions))
        pred_cat = torch.cat(predictions[:steps], dim=1)
        tgt_cat = torch.cat(targets[:steps], dim=1)
        results[h] = metric_fn(pred_cat, tgt_cat).item()

    return results

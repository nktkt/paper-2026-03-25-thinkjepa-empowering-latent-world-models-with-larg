"""Evaluation metrics for ThinkJEPA.

Section 4.2 defines:
  Trajectory metrics:
    - ADE (Average Displacement Error): mean Euclidean distance over all future frames and joints
    - FDE (Final Displacement Error): mean Euclidean distance on the final future frame
    - Accuracy: fraction of predicted joint positions with error < 0.05m

  Latent forecasting metrics:
    - FD (Feature Distance): L2 distance between predicted and target latents
    - SL1 (SmoothL1): SmoothL1 distance between predicted and target latents
    - CD (Cosine Distance): 1 - cos(pred, target)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average Displacement Error.

    Mean Euclidean distance over all future frames, joints, and batch.

    Args:
        pred: Predicted trajectories (B, T_f, J, 3).
        target: Ground truth trajectories (B, T_f, J, 3).

    Returns:
        Scalar ADE value.
    """
    return torch.norm(pred - target, dim=-1).mean()


def fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Final Displacement Error.

    Mean Euclidean distance on the final future frame.

    Args:
        pred: (B, T_f, J, 3).
        target: (B, T_f, J, 3).

    Returns:
        Scalar FDE value.
    """
    return torch.norm(pred[:, -1] - target[:, -1], dim=-1).mean()


def accuracy(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.05) -> torch.Tensor:
    """Trajectory accuracy.

    Fraction of predicted joint positions with Euclidean error below threshold.

    Args:
        pred: (B, T_f, J, 3).
        target: (B, T_f, J, 3).
        threshold: Distance threshold in meters (default 0.05m).

    Returns:
        Scalar accuracy in [0, 1].
    """
    errors = torch.norm(pred - target, dim=-1)  # (B, T_f, J)
    return (errors < threshold).float().mean()


def feature_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Feature Distance (FD): L2 distance between predicted and target latents.

    Args:
        pred: Predicted latents (B, T, P, D) or (B, T, D).
        target: Target latents, same shape.

    Returns:
        Scalar FD value.
    """
    return torch.norm(pred - target, dim=-1).mean()


def smooth_l1_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """SmoothL1 distance between predicted and target latents.

    Args:
        pred: Predicted latents.
        target: Target latents.

    Returns:
        Scalar SL1 value.
    """
    return F.smooth_l1_loss(pred, target, reduction="mean")


def cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cosine Distance: 1 - cos(pred, target).

    Args:
        pred: Predicted latents (..., D).
        target: Target latents (..., D).

    Returns:
        Scalar CD value.
    """
    # Flatten to 2D for cosine similarity
    pred_flat = pred.reshape(-1, pred.shape[-1])
    target_flat = target.reshape(-1, target.shape[-1])
    cos_sim = F.cosine_similarity(pred_flat, target_flat, dim=-1)
    return (1.0 - cos_sim).mean()


def compute_all_trajectory_metrics(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.05
) -> dict[str, float]:
    """Compute all trajectory metrics.

    Args:
        pred: (B, T_f, J, 3).
        target: (B, T_f, J, 3).
        threshold: Accuracy threshold.

    Returns:
        Dict with 'ade', 'fde', 'accuracy' keys.
    """
    return {
        "ade": ade(pred, target).item(),
        "fde": fde(pred, target).item(),
        "accuracy": accuracy(pred, target, threshold).item(),
    }


def compute_all_latent_metrics(
    pred: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    """Compute all latent forecasting metrics.

    Args:
        pred: Predicted latents.
        target: Target latents.

    Returns:
        Dict with 'fd', 'sl1', 'cd' keys.
    """
    return {
        "fd": feature_distance(pred, target).item(),
        "sl1": smooth_l1_distance(pred, target).item(),
        "cd": cosine_distance(pred, target).item(),
    }

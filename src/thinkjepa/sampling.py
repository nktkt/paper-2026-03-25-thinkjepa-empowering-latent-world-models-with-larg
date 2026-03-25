"""Dual-temporal perception field sampling.

Implements the two complementary sampling strategies from Section 3.2:
- Uniform sampling (Eq. 1) for the VLM thinker branch
- Dense sampling (Eq. 2) for the JEPA branch
"""

from __future__ import annotations

import math

import torch


def uniform_sample_indices(
    num_frames: int,
    num_samples: int,
) -> list[int]:
    """Compute uniformly sampled frame indices (Eq. 1).

    s_i = floor(1 + (i-1) * (N-1) / (N_u - 1))  for i = 1..N_u
    Converted to 0-indexed: s_i = floor((i) * (N-1) / (N_u - 1))

    Args:
        num_frames: Total number of frames N in the video.
        num_samples: Number of frames to sample N_u.

    Returns:
        List of 0-indexed frame indices.
    """
    if num_samples <= 0:
        return []
    if num_samples == 1:
        return [0]
    if num_samples >= num_frames:
        return list(range(num_frames))

    indices = []
    for i in range(num_samples):
        idx = math.floor(i * (num_frames - 1) / (num_samples - 1))
        indices.append(idx)
    return indices


def dense_sample_indices(
    start_index: int,
    num_dense: int,
    num_frames: int,
) -> list[int]:
    """Compute densely sampled frame indices (Eq. 2).

    v_d = {I_t} for t = t_0 .. t_0 + N_d - 1

    Args:
        start_index: Starting frame index t_0 (0-indexed).
        num_dense: Number of dense frames N_d.
        num_frames: Total frames (for clamping).

    Returns:
        List of 0-indexed frame indices.
    """
    end = min(start_index + num_dense, num_frames)
    return list(range(start_index, end))


def sample_frames(
    frames: torch.Tensor,
    indices: list[int],
) -> torch.Tensor:
    """Extract frames at given indices.

    Args:
        frames: Video tensor of shape (B, N, C, H, W) or (N, C, H, W).
        indices: Frame indices to extract.

    Returns:
        Sampled frames tensor.
    """
    idx = torch.tensor(indices, dtype=torch.long, device=frames.device)
    if frames.dim() == 5:
        return frames[:, idx]
    return frames[idx]


def split_past_future(
    tokens: torch.Tensor,
    num_past: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split latent tokens into past and future segments.

    Args:
        tokens: Latent tokens (B, T, P, D) or (B, T, D).
        num_past: Number of past frames T_p.

    Returns:
        Tuple of (past_tokens, future_tokens).
    """
    return tokens[:, :num_past], tokens[:, num_past:]

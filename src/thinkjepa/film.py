"""Feature-wise Linear Modulation (FiLM).

Implements Eq. 6: FiLM(z; gamma, beta) = gamma * z + beta

FiLM provides layer-wise, sample-specific conditioning that injects
semantic and knowledge cues from the VLM thinker into the JEPA predictor.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FiLM(nn.Module):
    """Feature-wise Linear Modulation layer.

    Applies affine transformation conditioned on external signal:
        output = gamma * input + beta

    Args:
        feature_dim: Dimension of the features to modulate.
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Apply FiLM modulation.

        Args:
            x: Input features (..., feature_dim).
            gamma: Scale parameters, broadcastable to x.
            beta: Shift parameters, broadcastable to x.

        Returns:
            Modulated features, same shape as x.
        """
        return gamma * x + beta


class FiLMGenerator(nn.Module):
    """Generate FiLM parameters (gamma, beta) from conditioning features.

    Maps a conditioning vector to per-layer FiLM parameters using
    lightweight MLP adapters.

    Args:
        cond_dim: Dimension of the conditioning input.
        feature_dim: Dimension of features to modulate (D_p).
        num_layers: Number of predictor layers to generate params for.
    """

    def __init__(
        self,
        cond_dim: int,
        feature_dim: int,
        num_layers: int,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.feature_dim = feature_dim

        # One MLP adapter per predictor layer
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cond_dim, cond_dim),
                nn.GELU(),
                nn.Linear(cond_dim, feature_dim * 2),  # gamma + beta
            )
            for _ in range(num_layers)
        ])

    def forward(self, conditioning: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Generate FiLM parameters for each predictor layer.

        Args:
            conditioning: Conditioning features (B, cond_dim).

        Returns:
            List of (gamma, beta) tuples, one per predictor layer.
            Each gamma/beta has shape (B, 1, feature_dim) for broadcasting.
        """
        params = []
        for adapter in self.adapters:
            out = adapter(conditioning)  # (B, feature_dim * 2)
            gamma, beta = out.chunk(2, dim=-1)  # each (B, feature_dim)
            # Initialize near identity: gamma ~ 1, beta ~ 0
            gamma = gamma + 1.0
            # Add broadcasting dim for spatial/temporal tokens
            params.append((gamma.unsqueeze(1), beta.unsqueeze(1)))
        return params

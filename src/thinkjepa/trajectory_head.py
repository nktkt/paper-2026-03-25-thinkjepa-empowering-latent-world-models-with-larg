"""Trajectory regression head.

Converts predicted V-JEPA latent tokens into 3D hand trajectories.
Architecture (from Section 3.5):
  1. Attention pooling: aggregate spatial tokens per frame with learnable query
  2. Temporal MLP blocks: model cross-frame dependencies
  3. Stride-2 temporal downsampling
  4. Linear projection to 3D trajectories (T_f x J x 3)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    """Aggregate spatial tokens into a per-frame representation using a learnable query.

    Args:
        input_dim: Dimension of input tokens.
        num_heads: Number of attention heads.
    """

    def __init__(self, input_dim: int, num_heads: int = 8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, input_dim) * 0.02)
        self.attn = nn.MultiheadAttention(input_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool spatial tokens per frame.

        Args:
            x: Input tokens (B, T, P, D).

        Returns:
            Per-frame features (B, T, D).
        """
        B, T, P, D = x.shape
        x_flat = x.reshape(B * T, P, D)
        query = self.query.expand(B * T, -1, -1)  # (B*T, 1, D)
        out, _ = self.attn(query, x_flat, x_flat)  # (B*T, 1, D)
        out = self.norm(out.squeeze(1))  # (B*T, D)
        return out.reshape(B, T, D)


class TemporalMLPBlock(nn.Module):
    """MLP block for temporal mixing across frames.

    Args:
        num_frames: Number of temporal positions.
        feature_dim: Feature dimension.
    """

    def __init__(self, num_frames: int, feature_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.temporal_mlp = nn.Sequential(
            nn.Linear(num_frames, num_frames * 2),
            nn.GELU(),
            nn.Linear(num_frames * 2, num_frames),
        )
        self.channel_mlp = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim * 2),
            nn.GELU(),
            nn.Linear(feature_dim * 2, feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply temporal and channel mixing.

        Args:
            x: (B, T, D).

        Returns:
            (B, T, D).
        """
        # Temporal mixing
        h = self.norm(x)
        h = h.transpose(1, 2)  # (B, D, T)
        h = self.temporal_mlp(h)
        h = h.transpose(1, 2)  # (B, T, D)
        x = x + h

        # Channel mixing
        x = x + self.channel_mlp(x)

        return x


class TrajectoryHead(nn.Module):
    """Trajectory regression head for 3D hand trajectory prediction.

    Args:
        input_dim: Input feature dimension (D, backbone dim).
        num_future_frames: Number of future frames in input T_f.
        num_joints: Number of joints J (52 = 21*2 + 10 for hands).
        spatial_dim: Spatial dimension per joint (3 for 3D).
        num_temporal_blocks: Number of temporal MLP blocks.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        num_future_frames: int = 32,
        num_joints: int = 52,
        spatial_dim: int = 3,
        num_temporal_blocks: int = 2,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.spatial_dim = spatial_dim

        # 1. Attention pooling: (B, T, P, D) -> (B, T, D)
        self.attn_pool = AttentionPooling(input_dim)

        # 2. Temporal MLP blocks
        self.temporal_blocks = nn.ModuleList([
            TemporalMLPBlock(num_future_frames, input_dim)
            for _ in range(num_temporal_blocks)
        ])

        # 3. Stride-2 temporal downsampling
        self.temporal_downsample = nn.Conv1d(
            input_dim, input_dim, kernel_size=3, stride=2, padding=1
        )
        self.downsample_norm = nn.LayerNorm(input_dim)

        # 4. Linear projection to trajectories
        self.proj = nn.Linear(input_dim, num_joints * spatial_dim)

    def forward(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        """Predict 3D trajectories from latent tokens.

        Args:
            latent_tokens: Predicted future latent tokens (B, T_f, P, D).

        Returns:
            3D trajectories (B, T_out, J, 3) where T_out = ceil(T_f / 2).
        """
        # 1. Attention pooling
        x = self.attn_pool(latent_tokens)  # (B, T_f, D)

        # 2. Temporal MLP blocks
        for block in self.temporal_blocks:
            x = block(x)

        # 3. Stride-2 temporal downsampling
        x = x.transpose(1, 2)  # (B, D, T_f)
        x = self.temporal_downsample(x)  # (B, D, T_out)
        x = x.transpose(1, 2)  # (B, T_out, D)
        x = self.downsample_norm(x)

        # 4. Linear projection
        x = self.proj(x)  # (B, T_out, J*3)
        B, T_out, _ = x.shape
        return x.reshape(B, T_out, self.num_joints, self.spatial_dim)

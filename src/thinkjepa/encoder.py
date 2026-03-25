"""V-JEPA-style visual encoder.

In the full system, this is a V-JEPA-L backbone (vit_large_rope) with D=1024.
This module provides a lightweight stand-in for architecture testing.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbedding3D(nn.Module):
    """Extract patch embeddings from video frames.

    Converts (B, T, C, H, W) video to (B, T, P, D) patch tokens
    where P = (H/patch_size) * (W/patch_size).

    Args:
        in_channels: Number of input channels (3 for RGB).
        patch_size: Spatial patch size.
        embed_dim: Embedding dimension D.
    """

    def __init__(self, in_channels: int = 3, patch_size: int = 16, embed_dim: int = 1024):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract patch tokens.

        Args:
            x: Video frames (B, T, C, H, W).

        Returns:
            Patch tokens (B, T, P, D).
        """
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        x = self.proj(x)  # (B*T, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B*T, P, D)
        P = x.shape[1]
        return x.reshape(B, T, P, -1)


class VJEPAEncoder(nn.Module):
    """Lightweight V-JEPA-style encoder.

    Encodes video frames into per-frame spatial patch tokens.
    In the full system, this would be a pretrained ViT-Large with RoPE.

    Args:
        in_channels: Input channels (3).
        patch_size: Spatial patch size (16).
        embed_dim: Latent dimension D (1024 in paper).
        num_layers: Number of transformer layers (simplified).
        image_size: Input image resolution.
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        embed_dim: int = 1024,
        num_layers: int = 4,
        image_size: int = 224,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = (image_size // patch_size) ** 2

        self.patch_embed = PatchEmbedding3D(in_channels, patch_size, embed_dim)

        # Positional embedding
        self.pos_embed = nn.Parameter(torch.randn(1, 1, self.num_patches, embed_dim) * 0.02)

        # Simplified transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode video frames to patch tokens.

        Args:
            x: Video frames (B, T, C, H, W).

        Returns:
            Latent patch tokens F (B, T, P, D).
        """
        B, T = x.shape[:2]
        tokens = self.patch_embed(x)  # (B, T, P, D)
        tokens = tokens + self.pos_embed

        # Process each frame through transformer
        tokens_flat = tokens.reshape(B * T, tokens.shape[2], tokens.shape[3])
        tokens_flat = self.layers(tokens_flat)
        return tokens_flat.reshape(B, T, -1, self.embed_dim)

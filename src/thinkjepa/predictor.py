"""V-JEPA-style transformer predictor with FiLM conditioning.

The predictor forecasts future latent tokens from past tokens,
optionally conditioned on VLM guidance via FiLM modulation (Eq. 6).
Operates in an internal dimension D_p=384 (paper specification).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .film import FiLM


class FiLMTransformerBlock(nn.Module):
    """Transformer block with FiLM conditioning.

    Standard transformer encoder block augmented with FiLM modulation
    after the self-attention layer.

    Args:
        d_model: Model dimension (D_p).
        nhead: Number of attention heads.
        dim_feedforward: FFN hidden dimension.
    """

    def __init__(self, d_model: int = 384, nhead: int = 6, dim_feedforward: int = 1536):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.film = FiLM(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with optional FiLM conditioning.

        Args:
            x: Input tokens (B, L, D_p).
            gamma: FiLM scale (B, 1, D_p) or None.
            beta: FiLM shift (B, 1, D_p) or None.

        Returns:
            Output tokens (B, L, D_p).
        """
        # Self-attention with residual
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h

        # FiLM conditioning
        if gamma is not None and beta is not None:
            x = self.film(x, gamma, beta)

        # FFN with residual
        h = self.norm2(x)
        h = self.ffn(h)
        x = x + h

        return x


class VJEPAPredictor(nn.Module):
    """V-JEPA-style masked-token transformer predictor.

    Takes past latent tokens and predicts future latent tokens.
    Each transformer block can be conditioned via FiLM parameters
    from the VLM thinker guidance.

    The predictor operates in an internal dimension D_p and projects
    its outputs back to the backbone latent space of dimension D.

    Args:
        backbone_dim: Backbone latent dimension D (1024).
        predictor_dim: Internal predictor dimension D_p (384).
        num_blocks: Number of transformer blocks.
        nhead: Number of attention heads.
        num_future_tokens: Number of future temporal slots T_f to predict.
    """

    def __init__(
        self,
        backbone_dim: int = 1024,
        predictor_dim: int = 384,
        num_blocks: int = 6,
        nhead: int = 6,
        num_future_tokens: int = 32,
    ):
        super().__init__()
        self.backbone_dim = backbone_dim
        self.predictor_dim = predictor_dim
        self.num_blocks = num_blocks

        # Project from backbone space to predictor space
        self.input_proj = nn.Linear(backbone_dim, predictor_dim)

        # Learnable mask tokens for future prediction
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, predictor_dim) * 0.02)

        # Temporal position embeddings
        self.temporal_embed_past = nn.Parameter(torch.randn(1, 256, 1, predictor_dim) * 0.02)
        self.temporal_embed_fut = nn.Parameter(torch.randn(1, 256, 1, predictor_dim) * 0.02)

        # Auto-adjust nhead to be divisible by predictor_dim
        if predictor_dim % nhead != 0:
            for candidate in [8, 4, 2, 1]:
                if predictor_dim % candidate == 0:
                    nhead = candidate
                    break

        # Transformer blocks
        self.blocks = nn.ModuleList([
            FiLMTransformerBlock(predictor_dim, nhead, predictor_dim * 4)
            for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(predictor_dim)

        # Project back to backbone space
        self.output_proj = nn.Linear(predictor_dim, backbone_dim)

    def forward(
        self,
        past_tokens: torch.Tensor,
        num_future: int,
        film_params: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Predict future latent tokens from past tokens.

        Args:
            past_tokens: Past latent tokens (B, T_p, P, D).
            num_future: Number of future frames T_f to predict.
            film_params: Optional list of (gamma, beta) per block from VLM guidance.

        Returns:
            Predicted future tokens (B, T_f, P, D).
        """
        B, T_p, P, D = past_tokens.shape

        # Project to predictor dimension
        past = self.input_proj(past_tokens)  # (B, T_p, P, D_p)

        # Create mask tokens for future
        mask = self.mask_token.expand(B, num_future, P, -1)  # (B, T_f, P, D_p)

        # Add temporal position embeddings
        past = past + self.temporal_embed_past[:, :T_p, :, :]
        mask = mask + self.temporal_embed_fut[:, :num_future, :, :]

        # Concatenate past and future tokens
        tokens = torch.cat([past, mask], dim=1)  # (B, T_p+T_f, P, D_p)

        # Flatten temporal and spatial dims for transformer
        B_t, T_total, P_t, D_p = tokens.shape
        tokens = tokens.reshape(B_t, T_total * P_t, D_p)

        # Apply transformer blocks with optional FiLM
        for i, block in enumerate(self.blocks):
            gamma, beta = None, None
            if film_params is not None and i < len(film_params):
                gamma, beta = film_params[i]
            tokens = block(tokens, gamma, beta)

        tokens = self.norm(tokens)

        # Reshape and extract future predictions
        tokens = tokens.reshape(B_t, T_total, P_t, D_p)
        future_tokens = tokens[:, T_p:]  # (B, T_f, P, D_p)

        # Project back to backbone dimension
        return self.output_proj(future_tokens)  # (B, T_f, P, D)

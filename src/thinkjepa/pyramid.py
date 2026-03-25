"""Hierarchical Pyramid Representation Extraction.

Aggregates multi-layer VLM representations into guidance features
compatible with the JEPA predictor. Combines:
  (i) Visual tokens from the VLM visual encoder (ViT tokenizer)
  (ii) Intermediate hidden states from selected language-model layers

These multi-depth features are pooled and projected into FiLM
parameters for layer-wise guidance injection.

Paper Section 3.4.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .film import FiLMGenerator


class PyramidRepresentationExtractor(nn.Module):
    """Extract hierarchical features from VLM representations.

    Aggregates features from multiple VLM layers into a single
    conditioning vector, then generates FiLM parameters for each
    predictor block.

    Args:
        encoder_token_dim: Dimension of VLM encoder (ViT) tokens.
        ar_token_dim: Dimension of VLM autoregressive (LLM) tokens.
        predictor_dim: Predictor internal dimension D_p.
        num_predictor_blocks: Number of predictor blocks to condition.
        num_vlm_layers: Number of VLM layers to extract from.
            Paper uses L={0,4,8,12,16,20,24,27} -> 8 layers.
    """

    def __init__(
        self,
        encoder_token_dim: int = 1024,
        ar_token_dim: int = 3584,
        predictor_dim: int = 384,
        num_predictor_blocks: int = 6,
        num_vlm_layers: int = 8,
    ):
        super().__init__()
        self.predictor_dim = predictor_dim

        # Project encoder tokens to predictor dim
        self.encoder_proj = nn.Linear(encoder_token_dim, predictor_dim)

        # Project each VLM layer's hidden states to predictor dim
        self.layer_projs = nn.ModuleList([
            nn.Linear(ar_token_dim, predictor_dim)
            for _ in range(num_vlm_layers)
        ])

        # Learnable weights for combining multi-layer features
        self.layer_weights = nn.Parameter(torch.ones(num_vlm_layers + 1) / (num_vlm_layers + 1))

        # Pool spatial/sequence dims
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Generate FiLM parameters
        self.film_gen = FiLMGenerator(
            cond_dim=predictor_dim,
            feature_dim=predictor_dim,
            num_layers=num_predictor_blocks,
        )

    def forward(
        self,
        encoder_tokens: torch.Tensor,
        layer_hidden_states: list[torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Extract pyramid features and generate FiLM parameters.

        Args:
            encoder_tokens: VLM visual encoder tokens (B, N_enc, D_enc).
            layer_hidden_states: List of hidden states from selected VLM layers,
                each of shape (B, N_ar, D_ar).

        Returns:
            List of (gamma, beta) tuples for each predictor block.
        """
        B = encoder_tokens.shape[0]

        # Project encoder tokens
        enc_proj = self.encoder_proj(encoder_tokens)  # (B, N_enc, D_p)

        # Project each layer's hidden states
        layer_projs = []
        for i, (proj, hidden) in enumerate(zip(self.layer_projs, layer_hidden_states)):
            layer_projs.append(proj(hidden))  # (B, N_ar, D_p)

        # Pool each source to a single vector
        enc_pooled = self.pool(enc_proj.transpose(1, 2)).squeeze(-1)  # (B, D_p)

        layer_pooled = []
        for lp in layer_projs:
            pooled = self.pool(lp.transpose(1, 2)).squeeze(-1)  # (B, D_p)
            layer_pooled.append(pooled)

        # Weighted combination
        weights = torch.softmax(self.layer_weights, dim=0)
        all_features = [enc_pooled] + layer_pooled

        combined = torch.zeros(B, self.predictor_dim, device=encoder_tokens.device)
        for w, feat in zip(weights, all_features):
            combined = combined + w * feat

        # Generate FiLM parameters
        return self.film_gen(combined)

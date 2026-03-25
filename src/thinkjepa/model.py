"""Full ThinkJEPA model.

Combines all components into the unified framework:
  - V-JEPA encoder (dense branch)
  - VLM thinker with pyramid representation extraction
  - FiLM-conditioned JEPA predictor
  - Trajectory regression head
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import VJEPAEncoder
from .predictor import VJEPAPredictor
from .pyramid import PyramidRepresentationExtractor
from .sampling import dense_sample_indices, sample_frames, split_past_future
from .trajectory_head import TrajectoryHead


class ThinkJEPA(nn.Module):
    """ThinkJEPA: VLM-guided JEPA-style latent world model.

    Dual-temporal pathway:
      1. Dense JEPA branch: encodes densely sampled frames, predicts future latents
      2. VLM thinker branch: extracts semantic guidance from uniformly sampled frames

    The VLM guidance is injected into the JEPA predictor via FiLM modulation.

    Args:
        backbone_dim: V-JEPA backbone latent dimension D (1024).
        predictor_dim: Predictor internal dimension D_p (384).
        num_predictor_blocks: Number of transformer blocks in predictor.
        num_past: Number of past frames T_p.
        num_future: Number of future frames T_f.
        num_joints: Number of trajectory joints J.
        encoder_config: Optional config for V-JEPA encoder.
        vlm_encoder_dim: VLM encoder token dimension.
        vlm_ar_dim: VLM autoregressive token dimension.
        num_vlm_layers: Number of VLM layers for pyramid extraction.
    """

    def __init__(
        self,
        backbone_dim: int = 1024,
        predictor_dim: int = 384,
        num_predictor_blocks: int = 6,
        num_past: int = 32,
        num_future: int = 32,
        num_joints: int = 52,
        encoder_config: dict | None = None,
        vlm_encoder_dim: int = 1024,
        vlm_ar_dim: int = 3584,
        num_vlm_layers: int = 8,
    ):
        super().__init__()
        self.backbone_dim = backbone_dim
        self.num_past = num_past
        self.num_future = num_future

        # V-JEPA encoder (dense branch)
        enc_cfg = encoder_config or {}
        self.encoder = VJEPAEncoder(embed_dim=backbone_dim, **enc_cfg)

        # V-JEPA predictor with FiLM
        self.predictor = VJEPAPredictor(
            backbone_dim=backbone_dim,
            predictor_dim=predictor_dim,
            num_blocks=num_predictor_blocks,
            num_future_tokens=num_future,
        )

        # Pyramid representation extraction (VLM thinker guidance)
        self.pyramid = PyramidRepresentationExtractor(
            encoder_token_dim=vlm_encoder_dim,
            ar_token_dim=vlm_ar_dim,
            predictor_dim=predictor_dim,
            num_predictor_blocks=num_predictor_blocks,
            num_vlm_layers=num_vlm_layers,
        )

        # Trajectory head
        self.trajectory_head = TrajectoryHead(
            input_dim=backbone_dim,
            num_future_frames=num_future,
            num_joints=num_joints,
        )

    def forward(
        self,
        dense_frames: torch.Tensor,
        vlm_encoder_tokens: torch.Tensor | None = None,
        vlm_hidden_states: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full forward pass.

        Args:
            dense_frames: Densely sampled video (B, T_p+T_f, C, H, W).
            vlm_encoder_tokens: VLM visual encoder tokens (B, N_enc, D_enc).
                None to disable VLM guidance.
            vlm_hidden_states: List of VLM hidden states from selected layers.
                None to disable VLM guidance.

        Returns:
            Dict with:
                - 'pred_latents': Predicted future latent tokens (B, T_f, P, D)
                - 'target_latents': Target future latent tokens (B, T_f, P, D)
                - 'trajectories': Predicted 3D trajectories (B, T_out, J, 3)
        """
        # Encode all frames
        all_tokens = self.encoder(dense_frames)  # (B, T, P, D)

        # Split into past and future
        past_tokens, target_tokens = split_past_future(all_tokens, self.num_past)

        # Generate FiLM params from VLM guidance (if available)
        film_params = None
        if vlm_encoder_tokens is not None and vlm_hidden_states is not None:
            film_params = self.pyramid(vlm_encoder_tokens, vlm_hidden_states)

        # Predict future latents
        pred_tokens = self.predictor(past_tokens, self.num_future, film_params)

        # Predict trajectories from predicted future tokens
        trajectories = self.trajectory_head(pred_tokens)

        return {
            "pred_latents": pred_tokens,
            "target_latents": target_tokens,
            "trajectories": trajectories,
        }

    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        target_trajectories: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute training losses.

        Args:
            outputs: Dict from forward().
            target_trajectories: Ground truth 3D trajectories (B, T_out, J, 3).

        Returns:
            Dict with 'latent_loss', 'trajectory_loss', 'total_loss'.
        """
        # Latent prediction loss (SmoothL1)
        latent_loss = F.smooth_l1_loss(
            outputs["pred_latents"], outputs["target_latents"].detach()
        )

        losses = {"latent_loss": latent_loss, "total_loss": latent_loss}

        # Trajectory loss (if ground truth provided)
        if target_trajectories is not None:
            traj_loss = F.smooth_l1_loss(outputs["trajectories"], target_trajectories)
            losses["trajectory_loss"] = traj_loss
            losses["total_loss"] = latent_loss + traj_loss

        return losses


class ThinkJEPAInference:
    """Inference wrapper for ThinkJEPA with dual-temporal sampling.

    Handles the full inference pipeline including frame sampling,
    VLM feature caching, and optional recursive rollout.

    Args:
        model: ThinkJEPA model.
        num_uniform_samples: N_u for VLM thinker branch.
    """

    def __init__(self, model: ThinkJEPA, num_uniform_samples: int = 8):
        self.model = model
        self.num_uniform_samples = num_uniform_samples

    @torch.no_grad()
    def predict(
        self,
        video: torch.Tensor,
        start_index: int = 0,
        vlm_encoder_tokens: torch.Tensor | None = None,
        vlm_hidden_states: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run inference on a video clip.

        Args:
            video: Full video (B, N, C, H, W).
            start_index: Starting frame for dense sampling.
            vlm_encoder_tokens: Optional cached VLM encoder tokens.
            vlm_hidden_states: Optional cached VLM hidden states.

        Returns:
            Model outputs dict.
        """
        self.model.eval()
        N = video.shape[1]
        num_dense = self.model.num_past + self.model.num_future

        # Dense sampling for JEPA branch
        dense_indices = dense_sample_indices(start_index, num_dense, N)
        dense_frames = sample_frames(video, dense_indices)

        return self.model(dense_frames, vlm_encoder_tokens, vlm_hidden_states)

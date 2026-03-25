"""Integration tests for the full ThinkJEPA model."""

import torch

from thinkjepa.model import ThinkJEPA


class TestThinkJEPA:
    def _make_model(self):
        return ThinkJEPA(
            backbone_dim=64,
            predictor_dim=48,
            num_predictor_blocks=1,
            num_past=4,
            num_future=4,
            num_joints=10,
            encoder_config={"patch_size": 8, "num_layers": 1, "image_size": 32},
            vlm_encoder_dim=64,
            vlm_ar_dim=128,
            num_vlm_layers=2,
        )

    def test_forward_without_vlm(self):
        model = self._make_model()
        video = torch.randn(2, 8, 3, 32, 32)
        outputs = model(video)
        assert "pred_latents" in outputs
        assert "target_latents" in outputs
        assert "trajectories" in outputs
        assert outputs["pred_latents"].shape[1] == 4
        assert outputs["target_latents"].shape[1] == 4

    def test_forward_with_vlm(self):
        model = self._make_model()
        video = torch.randn(2, 8, 3, 32, 32)
        enc = torch.randn(2, 20, 64)
        hidden = [torch.randn(2, 10, 128) for _ in range(2)]
        outputs = model(video, enc, hidden)
        assert outputs["pred_latents"].shape[1] == 4

    def test_loss_computation(self):
        model = self._make_model()
        video = torch.randn(1, 8, 3, 32, 32)
        outputs = model(video)
        losses = model.compute_loss(outputs)
        assert "latent_loss" in losses
        assert "total_loss" in losses
        assert losses["total_loss"].requires_grad

    def test_loss_with_trajectories(self):
        model = self._make_model()
        video = torch.randn(1, 8, 3, 32, 32)
        outputs = model(video)
        target_traj = torch.randn_like(outputs["trajectories"])
        losses = model.compute_loss(outputs, target_traj)
        assert "trajectory_loss" in losses
        assert losses["total_loss"].requires_grad

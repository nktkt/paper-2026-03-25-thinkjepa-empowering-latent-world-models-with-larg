"""Tests for trajectory regression head."""

import torch

from thinkjepa.trajectory_head import AttentionPooling, TemporalMLPBlock, TrajectoryHead


class TestAttentionPooling:
    def test_output_shape(self):
        pool = AttentionPooling(input_dim=64, num_heads=4)
        x = torch.randn(2, 8, 16, 64)
        out = pool(x)
        assert out.shape == (2, 8, 64)


class TestTemporalMLPBlock:
    def test_output_shape(self):
        block = TemporalMLPBlock(num_frames=8, feature_dim=64)
        x = torch.randn(2, 8, 64)
        out = block(x)
        assert out.shape == x.shape


class TestTrajectoryHead:
    def test_output_shape(self):
        head = TrajectoryHead(
            input_dim=128, num_future_frames=8, num_joints=21, spatial_dim=3,
            num_temporal_blocks=1,
        )
        x = torch.randn(2, 8, 16, 128)
        out = head(x)
        assert out.shape[0] == 2
        assert out.shape[2] == 21
        assert out.shape[3] == 3
        # T_out = ceil(8 / 2) = 4
        assert out.shape[1] == 4

    def test_gradient_flow(self):
        head = TrajectoryHead(
            input_dim=64, num_future_frames=4, num_joints=10, spatial_dim=3,
            num_temporal_blocks=1,
        )
        x = torch.randn(1, 4, 8, 64, requires_grad=True)
        out = head(x)
        out.sum().backward()
        assert x.grad is not None

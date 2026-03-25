"""Tests for hierarchical pyramid representation extraction."""

import torch

from thinkjepa.pyramid import PyramidRepresentationExtractor


class TestPyramidExtractor:
    def test_output_count(self):
        ext = PyramidRepresentationExtractor(
            encoder_token_dim=128, ar_token_dim=256,
            predictor_dim=64, num_predictor_blocks=4, num_vlm_layers=3,
        )
        enc = torch.randn(2, 50, 128)
        hidden = [torch.randn(2, 30, 256) for _ in range(3)]
        params = ext(enc, hidden)
        assert len(params) == 4

    def test_output_shapes(self):
        ext = PyramidRepresentationExtractor(
            encoder_token_dim=128, ar_token_dim=256,
            predictor_dim=64, num_predictor_blocks=3, num_vlm_layers=2,
        )
        enc = torch.randn(2, 50, 128)
        hidden = [torch.randn(2, 30, 256) for _ in range(2)]
        params = ext(enc, hidden)
        for gamma, beta in params:
            assert gamma.shape == (2, 1, 64)
            assert beta.shape == (2, 1, 64)

    def test_gradient_flow(self):
        ext = PyramidRepresentationExtractor(
            encoder_token_dim=64, ar_token_dim=128,
            predictor_dim=32, num_predictor_blocks=2, num_vlm_layers=2,
        )
        enc = torch.randn(1, 10, 64, requires_grad=True)
        hidden = [torch.randn(1, 5, 128, requires_grad=True) for _ in range(2)]
        params = ext(enc, hidden)
        loss = sum(g.sum() + b.sum() for g, b in params)
        loss.backward()
        assert enc.grad is not None
        assert hidden[0].grad is not None

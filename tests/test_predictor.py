"""Tests for V-JEPA predictor."""

import torch

from thinkjepa.predictor import FiLMTransformerBlock, VJEPAPredictor


class TestFiLMTransformerBlock:
    def test_shape(self):
        block = FiLMTransformerBlock(d_model=64, nhead=4)
        x = torch.randn(2, 20, 64)
        out = block(x)
        assert out.shape == x.shape

    def test_with_film(self):
        block = FiLMTransformerBlock(d_model=64, nhead=4)
        x = torch.randn(2, 20, 64)
        gamma = torch.ones(2, 1, 64) * 1.1
        beta = torch.zeros(2, 1, 64)
        out = block(x, gamma, beta)
        assert out.shape == x.shape

    def test_without_film(self):
        block = FiLMTransformerBlock(d_model=64, nhead=4)
        x = torch.randn(2, 20, 64)
        out = block(x, None, None)
        assert out.shape == x.shape


class TestVJEPAPredictor:
    def test_output_shape(self):
        pred = VJEPAPredictor(
            backbone_dim=128, predictor_dim=64, num_blocks=2, nhead=4,
        )
        past = torch.randn(2, 4, 16, 128)
        out = pred(past, num_future=4)
        assert out.shape == (2, 4, 16, 128)

    def test_with_film(self):
        pred = VJEPAPredictor(
            backbone_dim=128, predictor_dim=64, num_blocks=2, nhead=4,
        )
        past = torch.randn(2, 4, 16, 128)
        film_params = [
            (torch.ones(2, 1, 64), torch.zeros(2, 1, 64))
            for _ in range(2)
        ]
        out = pred(past, num_future=4, film_params=film_params)
        assert out.shape == (2, 4, 16, 128)

    def test_different_future_lengths(self):
        pred = VJEPAPredictor(
            backbone_dim=64, predictor_dim=32, num_blocks=1, nhead=4,
        )
        past = torch.randn(1, 4, 8, 64)
        for tf in [1, 4, 8]:
            out = pred(past, num_future=tf)
            assert out.shape == (1, tf, 8, 64)

    def test_gradient_flow(self):
        pred = VJEPAPredictor(
            backbone_dim=64, predictor_dim=32, num_blocks=1, nhead=4,
        )
        past = torch.randn(1, 2, 8, 64, requires_grad=True)
        out = pred(past, num_future=2)
        out.sum().backward()
        assert past.grad is not None

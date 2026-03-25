"""Tests for FiLM modulation."""

import torch

from thinkjepa.film import FiLM, FiLMGenerator


class TestFiLM:
    def test_identity(self):
        film = FiLM(64)
        x = torch.randn(2, 10, 64)
        gamma = torch.ones(2, 1, 64)
        beta = torch.zeros(2, 1, 64)
        out = film(x, gamma, beta)
        assert torch.allclose(out, x)

    def test_shape_preserved(self):
        film = FiLM(64)
        x = torch.randn(2, 10, 64)
        gamma = torch.randn(2, 1, 64)
        beta = torch.randn(2, 1, 64)
        assert film(x, gamma, beta).shape == x.shape

    def test_scaling(self):
        film = FiLM(4)
        x = torch.ones(1, 1, 4)
        gamma = torch.full((1, 1, 4), 2.0)
        beta = torch.full((1, 1, 4), 3.0)
        out = film(x, gamma, beta)
        assert torch.allclose(out, torch.full((1, 1, 4), 5.0))


class TestFiLMGenerator:
    def test_output_count(self):
        gen = FiLMGenerator(cond_dim=64, feature_dim=32, num_layers=6)
        cond = torch.randn(2, 64)
        params = gen(cond)
        assert len(params) == 6

    def test_output_shapes(self):
        gen = FiLMGenerator(cond_dim=64, feature_dim=32, num_layers=4)
        cond = torch.randn(2, 64)
        params = gen(cond)
        for gamma, beta in params:
            assert gamma.shape == (2, 1, 32)
            assert beta.shape == (2, 1, 32)

    def test_gradient_flow(self):
        gen = FiLMGenerator(cond_dim=32, feature_dim=16, num_layers=2)
        cond = torch.randn(1, 32, requires_grad=True)
        params = gen(cond)
        loss = sum(g.sum() + b.sum() for g, b in params)
        loss.backward()
        assert cond.grad is not None

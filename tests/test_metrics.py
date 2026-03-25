"""Tests for evaluation metrics."""

import pytest
import torch

from thinkjepa.metrics import (
    accuracy,
    ade,
    compute_all_latent_metrics,
    compute_all_trajectory_metrics,
    cosine_distance,
    fde,
    feature_distance,
    smooth_l1_distance,
)


class TestADE:
    def test_zero(self):
        t = torch.randn(2, 8, 21, 3)
        assert ade(t, t).item() == pytest.approx(0.0, abs=1e-6)

    def test_positive(self):
        pred = torch.zeros(1, 4, 10, 3)
        target = torch.ones(1, 4, 10, 3)
        assert ade(pred, target).item() > 0


class TestFDE:
    def test_zero(self):
        t = torch.randn(2, 8, 21, 3)
        assert fde(t, t).item() == pytest.approx(0.0, abs=1e-6)

    def test_last_frame_only(self):
        pred = torch.zeros(1, 4, 10, 3)
        target = torch.zeros(1, 4, 10, 3)
        target[:, -1] = 1.0  # only last frame differs
        assert fde(pred, target).item() > 0


class TestAccuracy:
    def test_perfect(self):
        t = torch.randn(2, 8, 21, 3)
        assert accuracy(t, t).item() == pytest.approx(1.0, abs=1e-6)

    def test_threshold(self):
        pred = torch.zeros(1, 1, 1, 3)
        target = torch.tensor([[[[0.04, 0.0, 0.0]]]])  # norm=0.04, within 0.05m
        assert accuracy(pred, target, threshold=0.05).item() > 0.99

        target2 = torch.full((1, 1, 1, 3), 0.1)  # outside 0.05m
        assert accuracy(pred, target2, threshold=0.05).item() < 0.01


class TestFeatureDistance:
    def test_zero(self):
        t = torch.randn(2, 8, 64)
        assert feature_distance(t, t).item() == pytest.approx(0.0, abs=1e-6)


class TestSmoothL1:
    def test_zero(self):
        t = torch.randn(2, 8, 64)
        assert smooth_l1_distance(t, t).item() == pytest.approx(0.0, abs=1e-6)


class TestCosineDistance:
    def test_identical(self):
        t = torch.randn(2, 8, 64)
        assert cosine_distance(t, t).item() == pytest.approx(0.0, abs=1e-4)

    def test_orthogonal(self):
        a = torch.zeros(1, 1, 4)
        b = torch.zeros(1, 1, 4)
        a[0, 0, 0] = 1.0
        b[0, 0, 1] = 1.0
        assert cosine_distance(a, b).item() == pytest.approx(1.0, abs=1e-6)


class TestComputeAll:
    def test_trajectory_metrics(self):
        pred = torch.randn(2, 8, 21, 3)
        target = torch.randn(2, 8, 21, 3)
        m = compute_all_trajectory_metrics(pred, target)
        assert "ade" in m
        assert "fde" in m
        assert "accuracy" in m

    def test_latent_metrics(self):
        pred = torch.randn(2, 8, 64)
        target = torch.randn(2, 8, 64)
        m = compute_all_latent_metrics(pred, target)
        assert "fd" in m
        assert "sl1" in m
        assert "cd" in m

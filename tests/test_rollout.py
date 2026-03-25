"""Tests for recursive rollout."""

import torch

from thinkjepa.predictor import VJEPAPredictor
from thinkjepa.rollout import recursive_rollout, rollout_to_sequence


class TestRecursiveRollout:
    def test_basic(self):
        pred = VJEPAPredictor(
            backbone_dim=64, predictor_dim=32, num_blocks=1, nhead=4,
        )
        past = torch.randn(1, 4, 8, 64)
        predictions = recursive_rollout(pred, past, num_steps=3, num_future_per_step=4)
        assert len(predictions) == 3
        for p in predictions:
            assert p.shape == (1, 4, 8, 64)

    def test_with_film(self):
        pred = VJEPAPredictor(
            backbone_dim=64, predictor_dim=32, num_blocks=1, nhead=4,
        )
        past = torch.randn(1, 4, 8, 64)
        film = [(torch.ones(1, 1, 32), torch.zeros(1, 1, 32))]
        predictions = recursive_rollout(
            pred, past, num_steps=2, num_future_per_step=4, film_params=film,
        )
        assert len(predictions) == 2


class TestRolloutToSequence:
    def test_without_past(self):
        preds = [torch.randn(1, 4, 8, 64) for _ in range(3)]
        seq = rollout_to_sequence(preds)
        assert seq.shape == (1, 12, 8, 64)

    def test_with_past(self):
        past = torch.randn(1, 4, 8, 64)
        preds = [torch.randn(1, 4, 8, 64) for _ in range(2)]
        seq = rollout_to_sequence(preds, past)
        assert seq.shape == (1, 12, 8, 64)

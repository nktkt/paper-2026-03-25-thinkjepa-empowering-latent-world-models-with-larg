"""Tests for dual-temporal sampling."""

import torch

from thinkjepa.sampling import (
    dense_sample_indices,
    sample_frames,
    split_past_future,
    uniform_sample_indices,
)


class TestUniformSampling:
    def test_basic(self):
        indices = uniform_sample_indices(100, 5)
        assert len(indices) == 5
        assert indices[0] == 0
        assert indices[-1] == 99

    def test_two_samples(self):
        indices = uniform_sample_indices(10, 2)
        assert indices == [0, 9]

    def test_single_sample(self):
        assert uniform_sample_indices(10, 1) == [0]

    def test_all_frames(self):
        indices = uniform_sample_indices(5, 5)
        assert indices == [0, 1, 2, 3, 4]

    def test_more_samples_than_frames(self):
        indices = uniform_sample_indices(3, 10)
        assert indices == [0, 1, 2]

    def test_empty(self):
        assert uniform_sample_indices(10, 0) == []

    def test_monotonic(self):
        indices = uniform_sample_indices(100, 8)
        for i in range(len(indices) - 1):
            assert indices[i] < indices[i + 1]


class TestDenseSampling:
    def test_basic(self):
        indices = dense_sample_indices(0, 8, 100)
        assert indices == list(range(8))

    def test_offset(self):
        indices = dense_sample_indices(10, 5, 100)
        assert indices == [10, 11, 12, 13, 14]

    def test_clamp(self):
        indices = dense_sample_indices(95, 10, 100)
        assert indices == [95, 96, 97, 98, 99]
        assert len(indices) == 5


class TestSampleFrames:
    def test_batched(self):
        frames = torch.randn(2, 10, 3, 8, 8)
        sampled = sample_frames(frames, [0, 5, 9])
        assert sampled.shape == (2, 3, 3, 8, 8)

    def test_unbatched(self):
        frames = torch.randn(10, 3, 8, 8)
        sampled = sample_frames(frames, [0, 5, 9])
        assert sampled.shape == (3, 3, 8, 8)


class TestSplitPastFuture:
    def test_basic(self):
        tokens = torch.randn(2, 8, 16, 64)
        past, future = split_past_future(tokens, 4)
        assert past.shape == (2, 4, 16, 64)
        assert future.shape == (2, 4, 16, 64)

    def test_3d(self):
        tokens = torch.randn(2, 8, 64)
        past, future = split_past_future(tokens, 3)
        assert past.shape == (2, 3, 64)
        assert future.shape == (2, 5, 64)

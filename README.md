# ThinkJEPA: Empowering Latent World Models with Large Vision-Language Reasoning Model

**Unofficial MVP implementation** of the paper:

> Haichao Zhang, Yijiang Li, Shwai He, Tushar Nagarajan, Mingfei Chen, Jianglin Lu, Ang Li, Yun Fu.
> "ThinkJEPA: Empowering Latent World Models with Large Vision-Language Reasoning Model."
> arXiv:2603.22281, March 2026.
>
> [Paper](https://arxiv.org/abs/2603.22281)

## What This Project Implements

ThinkJEPA combines dense-frame JEPA-style latent world modeling with long-horizon semantic guidance from a VLM (Vision-Language Model) thinker via a dual-temporal pathway design. This implementation provides all core algorithmic components.

### Implemented Components

| Component | Paper Section | Status |
|-----------|--------------|--------|
| Dual-temporal perception field sampling | Sec 3.2, Eq. 1-2 | Fully implemented |
| V-JEPA-style encoder and latent tokenization | Sec 3.3 | Architecture implemented |
| FiLM-conditioned transformer predictor | Sec 3.3, Eq. 6 | Fully implemented |
| Hierarchical pyramid representation extraction | Sec 3.4 | Fully implemented |
| Layer-wise FiLM guidance injection | Sec 3.4 | Fully implemented |
| Recursive rollout for long-horizon forecasting | Sec 3.3, Eq. 3-5 | Fully implemented |
| Trajectory regression head | Sec 3.5 | Fully implemented |
| All evaluation metrics (ADE, FDE, Acc, FD, SL1, CD) | Sec 4.2 | Fully implemented |

### Intentionally Omitted

- **V-JEPA-L backbone** (vit_large_rope, D=1024): Requires pretrained weights
- **Qwen3-VL (Thinking)**: VLM reasoning requires the full model
- **EgoDex / EgoExo4D datasets**: Not included
- **Full training pipeline**: Requires GPU cluster and datasets

## Project Structure

```
src/thinkjepa/
    sampling.py             # Dual-temporal sampling (Eq. 1-2)
    encoder.py              # V-JEPA-style visual encoder
    predictor.py            # FiLM-conditioned transformer predictor
    film.py                 # FiLM modulation layer + parameter generator
    pyramid.py              # Hierarchical pyramid representation extraction
    trajectory_head.py      # Attention pooling + temporal MLP + projection
    metrics.py              # ADE, FDE, Accuracy, FD, SL1, CD
    rollout.py              # Recursive rollout (Eq. 3-5)
    model.py                # Full ThinkJEPA model + inference wrapper
tests/                      # 54 unit and integration tests
examples/
    demo.py                 # End-to-end demo with synthetic data
docs/
    plan.md                 # Implementation plan
    assumptions.md          # Assumptions and limitations
    review.md               # Quality review
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- numpy >= 1.24

## Installation

```bash
git clone https://github.com/<user>/paper-2026-03-25-thinkjepa-empowering-latent-world-models-with-larg.git
cd paper-2026-03-25-thinkjepa-empowering-latent-world-models-with-larg
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

### Full Model

```python
import torch
from thinkjepa.model import ThinkJEPA

model = ThinkJEPA(
    backbone_dim=1024,
    predictor_dim=384,
    num_predictor_blocks=6,
    num_past=32,
    num_future=32,
)

# Dense frames for JEPA branch
dense_frames = torch.randn(1, 64, 3, 224, 224)

# VLM guidance (from Qwen3-VL in full system)
vlm_enc = torch.randn(1, 256, 1024)
vlm_hidden = [torch.randn(1, 128, 3584) for _ in range(8)]

outputs = model(dense_frames, vlm_enc, vlm_hidden)
print(outputs["trajectories"].shape)  # (1, 16, 52, 3)
```

### Dual-Temporal Sampling

```python
from thinkjepa.sampling import uniform_sample_indices, dense_sample_indices

# Eq. 1: Uniform sampling for VLM thinker
uniform_idx = uniform_sample_indices(num_frames=300, num_samples=8)

# Eq. 2: Dense sampling for JEPA branch
dense_idx = dense_sample_indices(start_index=0, num_dense=64, num_frames=300)
```

### Recursive Rollout

```python
from thinkjepa.rollout import recursive_rollout

predictions = recursive_rollout(
    predictor=model.predictor,
    initial_past=past_tokens,
    num_steps=8,
    num_future_per_step=4,
    film_params=film_params,
)
```

### Metrics

```python
from thinkjepa.metrics import compute_all_trajectory_metrics, compute_all_latent_metrics

traj_metrics = compute_all_trajectory_metrics(pred_traj, gt_traj)
# {'ade': 0.061, 'fde': 0.056, 'accuracy': 0.596}

latent_metrics = compute_all_latent_metrics(pred_latents, target_latents)
# {'fd': 74.032, 'sl1': 1.248, 'cd': 0.315}
```

## Example

```bash
# Full demo with VLM guidance
python examples/demo.py

# Without VLM guidance (JEPA-only)
python examples/demo.py --no-vlm

# With more rollout steps
python examples/demo.py --rollout-steps 8
```

## Testing

```bash
python -m pytest tests/ -v
ruff check src/ tests/
```

## Limitations

1. **No pretrained weights**: V-JEPA-L and Qwen3-VL require large-scale pretraining
   that is beyond the scope of this implementation.

2. **No VLM reasoning**: The "thinking" capability requires Qwen3-VL (Thinking)
   inference. This MVP simulates the feature extraction pipeline.

3. **Simplified encoder**: Uses a lightweight ViT instead of V-JEPA-L with RoPE.

4. **No real data**: EgoDex and EgoExo4D datasets not included.

## Future Work

- Integrate with pretrained V-JEPA-L backbone
- Add Qwen3-VL (Thinking) for actual VLM guidance
- Implement EgoDex/EgoExo4D data loading pipeline
- Full training loop with the paper's hyperparameters
- Benchmark reproduction on trajectory prediction

## Disclaimer

This is an **unofficial implementation** created for educational and research purposes.
It is not affiliated with Northeastern University, UCSD, University of Maryland,
UT Austin, University of Washington, or the original authors.

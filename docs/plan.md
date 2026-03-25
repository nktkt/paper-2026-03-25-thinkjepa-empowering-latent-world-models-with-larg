# ThinkJEPA MVP Implementation Plan

## Summary

ThinkJEPA is a VLM-guided JEPA-style latent world modeling framework that combines
dense-frame dynamics modeling with long-horizon semantic guidance via a dual-temporal
pathway design. Key contributions:

1. **Dual-temporal perception field**: Dense JEPA branch for fine-grained motion +
   uniformly sampled VLM thinker branch for long-horizon semantics.
2. **Hierarchical pyramid representation extraction**: Aggregates multi-layer VLM
   representations (ViT encoder tokens + LLM intermediate hidden states) into
   FiLM conditioning parameters for the JEPA predictor.
3. **FiLM-modulated JEPA predictor**: Transformer predictor (D_p=384) that receives
   VLM guidance via layer-wise feature-wise linear modulation.
4. **Trajectory regression head**: Attention pooling + temporal MLP + stride-2
   downsampling + linear projection to 3D trajectories.

Paper: arXiv:2603.22281, Zhang et al., 2026.

## MVP Scope

### In Scope
- Dual-temporal sampling (Eq. 1: uniform, Eq. 2: dense)
- V-JEPA-style latent tokenization and masked-token transformer predictor
- FiLM conditioning mechanism (Eq. 6)
- Hierarchical pyramid representation extraction module
- Recursive rollout for long-horizon forecasting (Eq. 3-5)
- Trajectory regression head (attention pooling + temporal MLP)
- All evaluation metrics: ADE, FDE, Accuracy, FD, SL1, CD
- End-to-end pipeline with synthetic data demo
- Unit and integration tests

### Explicit Non-goals
- V-JEPA-L backbone (vit_large_rope, D=1024) training/loading
- Qwen3-VL (Thinking) inference or fine-tuning
- EgoDex / EgoExo4D dataset processing
- Full training pipeline on real datasets
- Downstream robotic simulation

## Architecture

```
Input Video (N frames)
    |
    +-- [Uniform Sampling] -> v_u (N_u frames) -> [VLM Thinker]
    |       |                                         |
    |       |    ViT encoder tokens + AR tokens        |
    |       |    + intermediate hidden states           |
    |       +-> [Pyramid Representation Extraction]
    |               |
    |               v
    |           FiLM params (gamma, beta) per predictor block
    |
    +-- [Dense Sampling] -> v_d (N_d frames) -> [V-JEPA Encoder]
            |
            v
        F^past (B, T_p, P, D)
            |
            v
        [V-JEPA Predictor + FiLM] -> F_hat^fut (B, T_f, P, D)
            |
            v
        [Trajectory Head] -> 3D trajectories (B, T_f, J, 3)
```

## Key Equations

- Eq. 1: Uniform sampling s_i = floor(1 + (i-1)*(N-1)/(N_u-1))
- Eq. 2: Dense sampling v_d = {I_t} for t=t_0..t_0+N_d-1
- Eq. 3: Rollout F_hat_k^fut = g(F_k^past)
- Eq. 4: F_{k+1}^past <- F_hat_k^fut
- Eq. 5: With VLM guidance F_hat^fut = g(F^past(v_d); phi(v_u), p)
- Eq. 6: FiLM(z; gamma, beta) = gamma * z + beta

## File Plan

```
src/thinkjepa/
    __init__.py
    sampling.py             # Dual-temporal sampling (Eq. 1-2)
    encoder.py              # V-JEPA-style visual encoder (stub + lightweight)
    predictor.py            # Transformer predictor with FiLM (Eq. 6)
    film.py                 # FiLM modulation layer
    pyramid.py              # Hierarchical pyramid representation extraction
    trajectory_head.py      # Attention pooling + temporal MLP
    metrics.py              # ADE, FDE, Accuracy, FD, SL1, CD
    rollout.py              # Recursive rollout (Eq. 3-5)
    model.py                # Full ThinkJEPA model
tests/
    test_sampling.py
    test_predictor.py
    test_film.py
    test_pyramid.py
    test_trajectory_head.py
    test_metrics.py
    test_rollout.py
    test_model.py
examples/
    demo.py                 # End-to-end demo with synthetic data
docs/
    plan.md
    assumptions.md
    review.md
```

## Test Plan

1. **Sampling**: Uniform/dense index computation, edge cases, known sequences
2. **FiLM**: Output shape, identity modulation, gradient flow
3. **Predictor**: Shape consistency, FiLM integration, masked tokens
4. **Pyramid**: Multi-layer aggregation, projection dimensions
5. **Trajectory head**: Attention pooling, temporal downsampling, output shape
6. **Metrics**: Perfect/known-error cases for all 6 metrics
7. **Rollout**: Multi-step recursive rollout, horizon tracking
8. **Model**: End-to-end forward pass, loss computation

## Risks

1. **V-JEPA backbone**: Without pretrained weights, encoder outputs are random.
   Architecture correctness verified via shape/gradient tests.
2. **VLM features**: Without Qwen3-VL, pyramid extraction uses synthetic features.
3. **Exact predictor architecture**: Transformer block count not specified;
   we use a standard configuration matching D_p=384.

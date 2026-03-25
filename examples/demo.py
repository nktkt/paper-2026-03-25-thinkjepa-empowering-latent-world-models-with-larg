#!/usr/bin/env python3
"""Demo: End-to-end ThinkJEPA pipeline with synthetic data.

Demonstrates:
1. Dual-temporal sampling (uniform + dense)
2. V-JEPA encoding
3. VLM pyramid representation extraction
4. FiLM-conditioned prediction
5. Trajectory regression
6. Recursive rollout
7. Metric computation

Usage:
    python examples/demo.py [--no-vlm] [--rollout-steps N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from thinkjepa.metrics import compute_all_latent_metrics, compute_all_trajectory_metrics
from thinkjepa.model import ThinkJEPA
from thinkjepa.rollout import recursive_rollout, rollout_to_sequence
from thinkjepa.sampling import dense_sample_indices, uniform_sample_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="ThinkJEPA demo")
    parser.add_argument("--no-vlm", action="store_true", help="Disable VLM guidance")
    parser.add_argument("--rollout-steps", type=int, default=3, help="Recursive rollout steps")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cpu"

    print("=== ThinkJEPA Demo ===\n")

    # Config (small for demo)
    B = 2
    N = 64  # total video frames
    C, H, W = 3, 64, 64  # small resolution for demo
    T_p, T_f = 4, 4  # small past/future window
    D = 128  # small backbone dim
    D_p = 64  # small predictor dim
    N_u = 8  # uniform samples for VLM
    J = 21  # joints (single hand)

    # 1. Dual-temporal sampling
    print("1. Dual-temporal sampling")
    uniform_idx = uniform_sample_indices(N, N_u)
    dense_idx = dense_sample_indices(0, T_p + T_f, N)
    print(f"   Uniform indices (N_u={N_u}): {uniform_idx}")
    print(f"   Dense indices (T_p+T_f={T_p + T_f}): {dense_idx}")

    # 2. Create synthetic video
    print("\n2. Creating synthetic video")
    video = torch.randn(B, T_p + T_f, C, H, W, device=device)
    print(f"   Dense clip shape: {video.shape}")

    # 3. Create model
    print("\n3. Creating ThinkJEPA model")
    model = ThinkJEPA(
        backbone_dim=D,
        predictor_dim=D_p,
        num_predictor_blocks=2,
        num_past=T_p,
        num_future=T_f,
        num_joints=J,
        encoder_config={"patch_size": 8, "num_layers": 1, "image_size": H},
        vlm_encoder_dim=D,
        vlm_ar_dim=256,
        num_vlm_layers=4,
    ).to(device)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {param_count:,}")

    # 4. Forward pass
    print("\n4. Forward pass")
    vlm_enc = None
    vlm_hidden = None
    if not args.no_vlm:
        vlm_enc = torch.randn(B, 50, D, device=device)
        vlm_hidden = [torch.randn(B, 30, 256, device=device) for _ in range(4)]
        print("   VLM guidance: enabled")
    else:
        print("   VLM guidance: disabled")

    with torch.no_grad():
        outputs = model(video, vlm_enc, vlm_hidden)

    print(f"   Predicted latents: {outputs['pred_latents'].shape}")
    print(f"   Target latents:    {outputs['target_latents'].shape}")
    print(f"   Trajectories:      {outputs['trajectories'].shape}")

    # 5. Metrics
    print("\n5. Metrics")
    latent_metrics = compute_all_latent_metrics(
        outputs["pred_latents"], outputs["target_latents"]
    )
    print(f"   Latent - FD: {latent_metrics['fd']:.4f}, "
          f"SL1: {latent_metrics['sl1']:.4f}, "
          f"CD: {latent_metrics['cd']:.4f}")

    # Synthetic target trajectories for metric demo
    target_traj = torch.randn_like(outputs["trajectories"])
    traj_metrics = compute_all_trajectory_metrics(outputs["trajectories"], target_traj)
    print(f"   Trajectory - ADE: {traj_metrics['ade']:.4f}, "
          f"FDE: {traj_metrics['fde']:.4f}, "
          f"Acc: {traj_metrics['accuracy']:.4f}")

    # 6. Loss computation
    print("\n6. Loss computation")
    losses = model.compute_loss(outputs, target_traj)
    for k, v in losses.items():
        print(f"   {k}: {v.item():.4f}")

    # 7. Recursive rollout
    print(f"\n7. Recursive rollout ({args.rollout_steps} steps)")
    with torch.no_grad():
        # Encode initial past
        past_video = video[:, :T_p]
        past_tokens = model.encoder(past_video)

        # Generate FiLM params
        film_params = None
        if not args.no_vlm:
            film_params = model.pyramid(vlm_enc, vlm_hidden)

        predictions = recursive_rollout(
            model.predictor,
            past_tokens,
            num_steps=args.rollout_steps,
            num_future_per_step=T_f,
            film_params=film_params,
        )

        full_seq = rollout_to_sequence(predictions, past_tokens)
        print(f"   Predictions per step: {[p.shape for p in predictions]}")
        print(f"   Full rollout sequence: {full_seq.shape}")
        total_frames = T_p + T_f * args.rollout_steps
        print(f"   Total horizon: {total_frames} frames "
              f"(T_p={T_p} + {args.rollout_steps}*T_f={T_f})")

    print("\n=== Demo complete ===")


if __name__ == "__main__":
    main()

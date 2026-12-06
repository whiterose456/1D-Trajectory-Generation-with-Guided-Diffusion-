"""Quantitative benchmark for the 1D guided-diffusion trajectory model."""
import argparse
import csv
import os
import numpy as np
import torch

from src.checkpoint import load_model_checkpoint
from src.diffusion import GaussianDiffusion1D
from src.model import Unet1D

STYLE_NAMES = {0: "linear", 1: "s_curve", 2: "parabolic"}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate guided 1D diffusion trajectory generation.")
    parser.add_argument("--checkpoint", default="checkpoints/guided_diffusion_1d.pt")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--goal", type=float, default=0.75)
    parser.add_argument("--cfg-scale", type=float, default=3.5)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="evaluation_results.csv")
    return parser.parse_args()


def trajectory_metrics(trajectories, goal):
    """Compute endpoint, smoothness, diversity, and numerical-validity metrics."""
    if trajectories.ndim != 3 or trajectories.shape[1] != 1 or trajectories.shape[0] < 2:
        raise ValueError("trajectories must have shape (N, 1, T), with N >= 2.")
    positions = trajectories[:, 0, :]
    endpoint_error = (positions[:, -1] - goal).abs()
    velocity = positions[:, 1:] - positions[:, :-1]
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    jerk = acceleration[:, 1:] - acceleration[:, :-1]
    return {
        "endpoint_mae": endpoint_error.mean().item(),
        "endpoint_error_std": endpoint_error.std(unbiased=False).item(),
        "acceleration_rms": acceleration.square().mean().sqrt().item(),
        "jerk_rms": jerk.square().mean().sqrt().item(),
        "mean_abs_velocity": velocity.abs().mean().item(),
        "diversity": positions.std(dim=0, unbiased=False).mean().item(),
        "finite_fraction": torch.isfinite(trajectories).float().mean().item(),
    }


def main():
    args = parse_args()
    if args.samples < 2:
        raise SystemExit("--samples must be at least 2 to measure diversity.")
    if not -1.0 <= args.goal <= 1.0:
        raise SystemExit("--goal must be between -1 and 1.")
    if args.cfg_scale < 0:
        raise SystemExit("--cfg-scale must be non-negative.")
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Train with python train.py first.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Unet1D(in_dim=1, base_channels=64, channel_mults=(1, 2, 4)).to(device)
    checkpoint = load_model_checkpoint(model, args.checkpoint, device)
    config = checkpoint.get("config", {}) if checkpoint else {}
    timesteps = config.get("diffusion_timesteps", 500)
    seq_len = config.get("sequence_length", 64)
    if not 1 <= args.ddim_steps <= timesteps:
        raise SystemExit(f"--ddim-steps must be between 1 and {timesteps}.")
    diffusion = GaussianDiffusion1D(model, timesteps=timesteps, device=device).to(device)

    rows = []
    with torch.inference_mode():
        for condition, style_name in STYLE_NAMES.items():
            conditions = torch.full((args.samples,), condition, dtype=torch.long, device=device)
            goals = torch.full((args.samples, 1), args.goal, dtype=torch.float32, device=device)
            generated = diffusion.sample(
                (args.samples, 1, seq_len), cond=conditions, goal=goals,
                cfg_scale=args.cfg_scale, ddim=True, ddim_steps=args.ddim_steps,
            )
            rows.append({
                "style": style_name, "condition_id": condition, "samples": args.samples,
                "goal": args.goal, "cfg_scale": args.cfg_scale, "sampler": "DDIM",
                "ddim_steps": args.ddim_steps, **trajectory_metrics(generated, args.goal),
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluation complete on {device}. Results saved to {args.output}")
    print(f"{'Style':<12} {'Endpoint MAE':>14} {'Accel RMS':>12} {'Jerk RMS':>12} {'Diversity':>12}")
    for row in rows:
        print(
            f"{row['style']:<12} {row['endpoint_mae']:>14.5f} "
            f"{row['acceleration_rms']:>12.5f} {row['jerk_rms']:>12.5f} "
            f"{row['diversity']:>12.5f}"
        )


if __name__ == "__main__":
    main()

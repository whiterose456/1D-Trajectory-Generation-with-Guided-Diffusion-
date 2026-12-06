"""Sample trajectories from a trained checkpoint."""
import argparse
import os
import matplotlib.pyplot as plt
import torch

from src.checkpoint import load_model_checkpoint
from src.diffusion import GaussianDiffusion1D
from src.model import Unet1D
from src.utils import plot_trajectories


def main():
    parser = argparse.ArgumentParser(description="Sample 1D trajectories using guided diffusion.")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--condition", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--goal", type=float, default=0.75)
    parser.add_argument("--cfg_scale", type=float, default=3.5)
    parser.add_argument("--ddim", action="store_true")
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--checkpoint", default="checkpoints/guided_diffusion_1d.pt")
    parser.add_argument("--output", default="generated_sample.png")
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num_samples must be positive.")
    if not -1.0 <= args.goal <= 1.0:
        parser.error("--goal must be between -1 and 1.")
    if args.cfg_scale < 0:
        parser.error("--cfg_scale must be non-negative.")
    if not os.path.isfile(args.checkpoint):
        parser.error(f"Checkpoint not found: {args.checkpoint}. Train first with python train.py.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Unet1D(in_dim=1, base_channels=64, channel_mults=(1, 2, 4)).to(device)
    checkpoint = load_model_checkpoint(model, args.checkpoint, device)
    config = checkpoint.get("config", {}) if checkpoint else {}
    timesteps = config.get("diffusion_timesteps", 500)
    seq_len = config.get("sequence_length", 64)
    diffusion = GaussianDiffusion1D(model, timesteps=timesteps, device=device).to(device)
    if args.ddim and not 1 <= args.ddim_steps <= timesteps:
        parser.error(f"--ddim_steps must be between 1 and {timesteps}.")

    conditions = torch.full((args.num_samples,), args.condition, dtype=torch.long, device=device)
    goals = torch.full((args.num_samples, 1), args.goal, dtype=torch.float32, device=device)
    trajectories = diffusion.sample(
        (args.num_samples, 1, seq_len), cond=conditions, goal=goals,
        cfg_scale=args.cfg_scale, ddim=args.ddim, ddim_steps=args.ddim_steps,
    )
    figure = plot_trajectories(
        trajectories, conditions=conditions, goals=goals, save_path=args.output,
        title=f"1D Trajectory Generation (CFG={args.cfg_scale}, goal={args.goal:.2f})",
    )
    plt.close(figure)
    print(f"Saved generated plot to {args.output}")


if __name__ == "__main__":
    main()

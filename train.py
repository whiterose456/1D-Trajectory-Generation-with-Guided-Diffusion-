"""Train the conditional 1D trajectory diffusion model."""
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import TrajectoryDataset1D
from src.diffusion import GaussianDiffusion1D
from src.model import Unet1D
from src.utils import plot_trajectories


def train(epochs=15, batch_size=64, lr=1e-3, num_samples=3000, seq_len=64,
          timesteps=500, save_dir="checkpoints", seed=42, cfg_dropout=0.15):
    if epochs < 1 or batch_size < 1 or num_samples < 1:
        raise ValueError("epochs, batch_size, and num_samples must be positive.")
    if not 0.0 <= cfg_dropout < 1.0:
        raise ValueError("cfg_dropout must be in [0, 1).")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    dataset = TrajectoryDataset1D(num_samples=num_samples, seq_len=seq_len)
    generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator,
                            pin_memory=device.type == "cuda")
    model = Unet1D(in_dim=1, base_channels=64, channel_mults=(1, 2, 4)).to(device)
    diffusion = GaussianDiffusion1D(model, timesteps=timesteps, device=device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    os.makedirs(save_dir, exist_ok=True)

    loss_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}")
        total_loss = 0.0
        for batch in progress:
            trajectories = batch["trajectory"].to(device, non_blocking=True)
            conditions = batch["condition"].to(device, non_blocking=True).clone()
            goals = batch["goal"].to(device, non_blocking=True).clone()
            # Drop style and goal independently per example, not for the entire batch.
            dropped = torch.rand(conditions.shape[0], device=device) < cfg_dropout
            conditions[dropped] = 3  # Unconditional embedding index.
            goals[dropped] = 0.0
            steps = torch.randint(0, timesteps, (trajectories.shape[0],), device=device)
            loss = diffusion.p_losses(trajectories, steps, cond=conditions, goal=goals)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        average_loss = total_loss / max(1, len(dataloader))
        loss_history.append(average_loss)
        print(f"Epoch {epoch} complete - average loss: {average_loss:.6f}")

    checkpoint_path = os.path.join(save_dir, "guided_diffusion_1d.pt")
    temporary_path = checkpoint_path + ".tmp"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epochs,
        "loss_history": loss_history,
        "config": {
            "epochs": epochs, "batch_size": batch_size, "learning_rate": lr,
            "num_samples": num_samples, "sequence_length": seq_len,
            "diffusion_timesteps": timesteps, "cfg_dropout": cfg_dropout, "seed": seed,
        },
    }, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")

    val_conditions = torch.tensor([0, 1, 2, 0, 1, 2], device=device)
    val_goals = torch.tensor([[-0.8], [0.5], [0.9], [-0.5], [0.2], [-0.9]], device=device)
    samples = diffusion.sample((6, 1, seq_len), cond=val_conditions, goal=val_goals,
                               cfg_scale=3.0, ddim=True, ddim_steps=min(50, timesteps))
    figure = plot_trajectories(samples, conditions=val_conditions, goals=val_goals,
                               save_path="val_trajectories.png",
                               title="Guided Diffusion 1D Trajectories")
    import matplotlib.pyplot as plt
    plt.close(figure)
    print("Validation plot saved to val_trajectories.png")


if __name__ == "__main__":
    train(epochs=10, batch_size=64, num_samples=2000)

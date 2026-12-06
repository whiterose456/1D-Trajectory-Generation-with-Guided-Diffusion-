"""Plotting helpers for generated 1D trajectories."""
import os
import matplotlib.pyplot as plt
import numpy as np
import torch

STYLE_NAMES = ("Linear-like", "S-Curve Oscillatory", "Parabolic Arc")
STYLE_COLORS = ("#2ca02c", "#1f77b4", "#ff7f0e")


def plot_trajectories(trajectories, conditions=None, goals=None, save_path=None, title="Generated 1D Trajectories"):
    """Plot (B, T) or (B, 1, T) trajectories and return the Matplotlib figure."""
    if isinstance(trajectories, torch.Tensor):
        trajectories = trajectories.detach().cpu().numpy()
    trajectories = np.asarray(trajectories)
    if trajectories.ndim == 3 and trajectories.shape[1] == 1:
        trajectories = trajectories[:, 0, :]
    if trajectories.ndim != 2 or not trajectories.shape[0] or not trajectories.shape[1]:
        raise ValueError("trajectories must have non-empty shape (B, T) or (B, 1, T).")
    batch_size, seq_len = trajectories.shape

    if conditions is None:
        labels = np.zeros(batch_size, dtype=int)
    elif isinstance(conditions, torch.Tensor):
        labels = conditions.detach().cpu().numpy().reshape(-1)
    else:
        labels = np.asarray(conditions).reshape(-1)
    if len(labels) != batch_size:
        raise ValueError("conditions must contain one label per trajectory.")
    if np.any((labels < 0) | (labels >= len(STYLE_NAMES))):
        raise ValueError("condition labels must be 0, 1, or 2.")

    if goals is None:
        targets = None
    elif isinstance(goals, torch.Tensor):
        targets = goals.detach().cpu().numpy().reshape(-1)
    else:
        targets = np.asarray(goals).reshape(-1)
    if targets is not None and len(targets) != batch_size:
        raise ValueError("goals must contain one scalar per trajectory.")

    fig, ax = plt.subplots(figsize=(9, 5))
    seen = set()
    for index, trajectory in enumerate(trajectories):
        label_id = int(labels[index])
        legend_label = STYLE_NAMES[label_id] if label_id not in seen else None
        seen.add(label_id)
        ax.plot(range(seq_len), trajectory, color=STYLE_COLORS[label_id], alpha=0.75,
                linewidth=2, label=legend_label)
        if targets is not None:
            ax.plot(seq_len - 1, targets[index], "ro", markersize=5,
                    label="Requested goal" if index == 0 else None)
    ax.set_xlabel("Time Step (t)")
    ax.set_ylabel("1D Position (x)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(legend_labels, handles))
        ax.legend(unique.values(), unique.keys(), loc="best")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig

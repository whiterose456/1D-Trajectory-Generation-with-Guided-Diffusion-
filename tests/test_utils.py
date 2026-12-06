import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from src.utils import plot_trajectories


def test_plot_saves_to_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    figure = plot_trajectories(
        torch.zeros(2, 1, 8),
        conditions=torch.tensor([0, 0]),
        goals=torch.tensor([[0.2], [0.4]]),
        save_path="trajectory.png",
    )
    assert (tmp_path / "trajectory.png").is_file()
    plt.close(figure)


def test_plot_rejects_mismatched_conditions():
    import pytest
    with pytest.raises(ValueError, match="conditions"):
        plot_trajectories(torch.zeros(2, 1, 8), conditions=torch.tensor([0]))

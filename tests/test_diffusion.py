import pytest
import torch
import torch.nn as nn

from src.diffusion import GaussianDiffusion1D
from src.model import Unet1D


class ZeroDenoiser(nn.Module):
    def forward(self, x, t, cond=None, goal=None):
        return torch.zeros_like(x)


def test_q_sample_matches_closed_form():
    diffusion = GaussianDiffusion1D(ZeroDenoiser(), timesteps=4)
    x_start = torch.ones(2, 1, 5)
    noise = torch.full_like(x_start, 2.0)
    timesteps = torch.tensor([0, 3])
    actual = diffusion.q_sample(x_start, timesteps, noise=noise)
    expected = (
        diffusion.sqrt_alphas_cumprod[timesteps].view(2, 1, 1) * x_start
        + diffusion.sqrt_one_minus_alphas_cumprod[timesteps].view(2, 1, 1) * noise
    )
    assert torch.allclose(actual, expected)


def test_ddim_sampling_shape_and_finite_values():
    diffusion = GaussianDiffusion1D(ZeroDenoiser(), timesteps=8)
    samples = diffusion.sample((3, 1, 17), ddim=True, ddim_steps=4)
    assert samples.shape == (3, 1, 17)
    assert torch.isfinite(samples).all()


def test_ddpm_sampling_shape():
    diffusion = GaussianDiffusion1D(ZeroDenoiser(), timesteps=4)
    assert diffusion.sample((2, 1, 9)).shape == (2, 1, 9)


def test_ddim_rejects_more_steps_than_schedule():
    diffusion = GaussianDiffusion1D(ZeroDenoiser(), timesteps=4)
    with pytest.raises(ValueError, match="ddim_steps"):
        diffusion.sample((1, 1, 8), ddim=True, ddim_steps=5)


def test_diffusion_rejects_invalid_timestep():
    diffusion = GaussianDiffusion1D(ZeroDenoiser(), timesteps=4)
    with pytest.raises(ValueError, match="timestep"):
        diffusion.q_sample(torch.zeros(1, 1, 4), torch.tensor([4]))


def test_unet_supports_odd_sequence_lengths():
    model = Unet1D(base_channels=8)
    x = torch.randn(2, 1, 65)
    t = torch.tensor([1, 2])
    cond = torch.tensor([0, 2])
    goal = torch.tensor([[0.2], [-0.4]])
    assert model(x, t, cond, goal).shape == x.shape

"""Gaussian diffusion utilities for one-dimensional trajectory sequences."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianDiffusion1D(nn.Module):
    """DDPM training and DDPM/DDIM sampling for tensors shaped (B, C, T).

    Guidance scale convention: 0 = unconditional, 1 = conditional, >1 = stronger.
    """
    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02, device=None):
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2.")
        if not (0.0 < beta_start < beta_end < 1.0):
            raise ValueError("Require 0 < beta_start < beta_end < 1.")
        self.model = model
        self.timesteps = int(timesteps)
        schedule_device = torch.device(device) if device is not None else torch.device("cpu")
        betas = torch.linspace(beta_start, beta_end, self.timesteps, device=schedule_device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alpha_bar)
        self.register_buffer("alphas_cumprod_prev", alpha_bar_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alpha_bar))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar),
        )

    @property
    def device(self):
        return self.betas.device

    @staticmethod
    def _extract(values, timesteps, target):
        selected = values.gather(0, timesteps.to(values.device))
        return selected.reshape(target.shape[0], *([1] * (target.ndim - 1)))

    def q_sample(self, x_start, t, noise=None):
        """Sample x_t directly from q(x_t | x_0)."""
        if x_start.ndim != 3:
            raise ValueError("x_start must have shape (batch, channels, sequence_length).")
        if t.ndim != 1 or t.shape[0] != x_start.shape[0]:
            raise ValueError("t must have shape (batch,).")
        if torch.any((t < 0) | (t >= self.timesteps)):
            raise ValueError(f"timestep indices must be in [0, {self.timesteps - 1}].")
        if noise is None:
            noise = torch.randn_like(x_start)
        if noise.shape != x_start.shape:
            raise ValueError("noise must have the same shape as x_start.")
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x_start) * x_start
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start) * noise
        )

    def p_losses(self, x_start, t, cond=None, goal=None, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        noisy = self.q_sample(x_start, t, noise)
        predicted = self.model(noisy, t, cond=cond, goal=goal)
        if predicted.shape != noise.shape:
            raise ValueError("Denoiser output shape must match the input noise.")
        return F.mse_loss(predicted, noise)

    def _predict_noise(self, image, t_batch, cond, goal, cfg_scale):
        if cond is None and goal is None:
            return self.model(image, t_batch, cond=None, goal=None)
        conditional = self.model(image, t_batch, cond=cond, goal=goal)
        unconditional = self.model(image, t_batch, cond=None, goal=None)
        return unconditional + cfg_scale * (conditional - unconditional)

    @torch.no_grad()
    def sample(self, shape, cond=None, goal=None, cfg_scale=3.0, ddim=False, ddim_steps=50):
        """Generate sequences with ancestral DDPM or deterministic eta=0 DDIM."""
        if len(shape) != 3 or any(int(dim) <= 0 for dim in shape):
            raise ValueError("shape must contain positive (batch, channels, sequence_length) dimensions.")
        if cfg_scale < 0:
            raise ValueError("cfg_scale must be non-negative.")
        if cond is not None and cond.shape[0] != shape[0]:
            raise ValueError("cond batch size must match shape[0].")
        if goal is not None and goal.shape[0] != shape[0]:
            raise ValueError("goal batch size must match shape[0].")
        if ddim and not 1 <= ddim_steps <= self.timesteps:
            raise ValueError(f"ddim_steps must be between 1 and {self.timesteps}.")

        batch_size = shape[0]
        image = torch.randn(tuple(shape), device=self.device)
        was_training = self.model.training
        self.model.eval()
        try:
            if ddim:
                times = torch.linspace(
                    self.timesteps - 1, 0, ddim_steps, dtype=torch.float64
                ).round().long().tolist()
                for index, timestep in enumerate(times):
                    previous = times[index + 1] if index + 1 < len(times) else -1
                    t_batch = torch.full((batch_size,), timestep, device=self.device, dtype=torch.long)
                    predicted_noise = self._predict_noise(image, t_batch, cond, goal, cfg_scale)
                    alpha_bar = self.alphas_cumprod[timestep]
                    alpha_previous = (
                        self.alphas_cumprod[previous]
                        if previous >= 0 else self.alphas_cumprod.new_tensor(1.0)
                    )
                    predicted_x0 = (
                        image - torch.sqrt(1.0 - alpha_bar) * predicted_noise
                    ) / torch.sqrt(alpha_bar)
                    image = (
                        torch.sqrt(alpha_previous) * predicted_x0
                        + torch.sqrt(1.0 - alpha_previous) * predicted_noise
                    )
            else:
                for timestep in reversed(range(self.timesteps)):
                    t_batch = torch.full((batch_size,), timestep, device=self.device, dtype=torch.long)
                    predicted_noise = self._predict_noise(image, t_batch, cond, goal, cfg_scale)
                    mean = (
                        image
                        - self.betas[timestep] / self.sqrt_one_minus_alphas_cumprod[timestep]
                        * predicted_noise
                    ) / torch.sqrt(self.alphas[timestep])
                    if timestep > 0:
                        image = mean + torch.sqrt(self.posterior_variance[timestep]) * torch.randn_like(image)
                    else:
                        image = mean
        finally:
            if was_training:
                self.model.train()
        return image

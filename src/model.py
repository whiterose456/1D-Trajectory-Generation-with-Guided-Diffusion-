"""A compact temporal U-Net denoiser for 1D trajectory diffusion."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError("Timestep embedding dimension must be even and at least 4.")
        self.dim = dim

    def forward(self, timesteps):
        half_dim = self.dim // 2
        scale = math.log(10000) / (half_dim - 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * -scale
        )
        angles = timesteps.float()[:, None] * frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim):
        super().__init__()
        if out_channels % 8:
            raise ValueError("Residual block channels must be divisible by 8 for GroupNorm.")
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.gn2 = nn.GroupNorm(8, out_channels)

    def forward(self, x, embedding):
        hidden = F.silu(self.gn1(self.conv1(x)))
        hidden = hidden + self.emb_proj(embedding).unsqueeze(-1)
        return F.silu(self.gn2(self.conv2(hidden))) + self.shortcut(x)


class Unet1D(nn.Module):
    """1D temporal U-Net. The extra class index num_conditions denotes CFG null."""
    def __init__(self, in_dim=1, base_channels=64, channel_mults=(1, 2, 4), num_conditions=3, cond_dim=32):
        super().__init__()
        if base_channels % 8:
            raise ValueError("base_channels must be divisible by 8.")
        if len(channel_mults) != 3 or any(mult <= 0 for mult in channel_mults):
            raise ValueError("channel_mults must contain three positive multipliers.")
        self.num_conditions = num_conditions
        emb_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_channels),
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.cond_emb = nn.Embedding(num_conditions + 1, cond_dim)
        self.goal_mlp = nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.cond_proj = nn.Linear(cond_dim * 2, emb_dim)
        channels = [base_channels * multiplier for multiplier in channel_mults]
        self.init_conv = nn.Conv1d(in_dim, base_channels, 3, padding=1)
        self.down1 = ResidualBlock1D(base_channels, channels[0], emb_dim)
        self.downsample1 = nn.Conv1d(channels[0], channels[0], 3, stride=2, padding=1)
        self.down2 = ResidualBlock1D(channels[0], channels[1], emb_dim)
        self.downsample2 = nn.Conv1d(channels[1], channels[1], 3, stride=2, padding=1)
        self.mid = ResidualBlock1D(channels[1], channels[2], emb_dim)
        self.upsample2 = nn.ConvTranspose1d(channels[2], channels[1], 4, stride=2, padding=1)
        self.up2 = ResidualBlock1D(channels[1] * 2, channels[1], emb_dim)
        self.upsample1 = nn.ConvTranspose1d(channels[1], channels[0], 4, stride=2, padding=1)
        self.up1 = ResidualBlock1D(channels[0] * 2, channels[0], emb_dim)
        self.final_conv = nn.Sequential(
            nn.Conv1d(channels[0], base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv1d(base_channels, in_dim, 1),
        )

    def forward(self, x, t, cond=None, goal=None):
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, channels, sequence_length).")
        batch_size, device = x.shape[0], x.device
        if t.ndim != 1 or t.shape[0] != batch_size:
            raise ValueError("t must have shape (batch,).")
        if cond is None:
            cond = torch.full((batch_size,), self.num_conditions, dtype=torch.long, device=device)
        else:
            cond = cond.to(device=device, dtype=torch.long).reshape(batch_size)
        if goal is None:
            goal = torch.zeros((batch_size, 1), dtype=x.dtype, device=device)
        else:
            goal = goal.to(device=device, dtype=x.dtype).reshape(batch_size, 1)

        timestep_emb = self.time_mlp(t)
        class_emb = self.cond_emb(cond)
        goal_emb = self.goal_mlp(goal)
        embedding = timestep_emb + self.cond_proj(torch.cat((class_emb, goal_emb), dim=-1))

        x0 = self.init_conv(x)
        x1 = self.down1(x0, embedding)
        x2 = self.down2(self.downsample1(x1), embedding)
        middle = self.mid(self.downsample2(x2), embedding)
        up2 = self.upsample2(middle)
        if up2.shape[-1] != x2.shape[-1]:
            up2 = F.interpolate(up2, size=x2.shape[-1], mode="nearest")
        up2 = self.up2(torch.cat((up2, x2), dim=1), embedding)
        up1 = self.upsample1(up2)
        if up1.shape[-1] != x1.shape[-1]:
            up1 = F.interpolate(up1, size=x1.shape[-1], mode="nearest")
        up1 = self.up1(torch.cat((up1, x1), dim=1), embedding)
        return self.final_conv(up1)


if __name__ == "__main__":
    network = Unet1D()
    sample = torch.randn(4, 1, 65)
    steps = torch.randint(0, 1000, (4,))
    print(f"Output shape: {network(sample, steps).shape}")

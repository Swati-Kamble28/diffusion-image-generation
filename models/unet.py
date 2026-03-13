import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        emb_factor = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_factor)
        emb = time[:, None].float() * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.act = nn.SiLU()
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)

        time_emb = self.time_mlp(t)
        h = h + time_emb[:, :, None, None]

        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)
        return h + self.residual_conv(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SimpleUNet(nn.Module):
    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 64,
        channel_mults: List[int] = None,
        time_emb_dim: int = 256,
    ):
        super().__init__()
        if channel_mults is None:
            channel_mults = [1, 2, 4]

        self.time_embedding = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.init_conv = nn.Conv2d(image_channels, base_channels, kernel_size=3, padding=1)

        channels = [base_channels * mult for mult in channel_mults]
        in_out = list(zip([base_channels] + channels[:-1], channels))

        self.down_blocks = nn.ModuleList()
        for idx, (in_ch, out_ch) in enumerate(in_out):
            self.down_blocks.append(
                nn.ModuleList(
                    [
                        ResidualBlock(in_ch, out_ch, time_emb_dim),
                        ResidualBlock(out_ch, out_ch, time_emb_dim),
                        Downsample(out_ch) if idx < len(in_out) - 1 else nn.Identity(),
                    ]
                )
            )

        mid_channels = channels[-1]
        self.mid_block1 = ResidualBlock(mid_channels, mid_channels, time_emb_dim)
        self.mid_block2 = ResidualBlock(mid_channels, mid_channels, time_emb_dim)

        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(channels))
        prev_ch = reversed_channels[0]
        for idx, out_ch in enumerate(reversed_channels[1:] + [base_channels]):
            skip_ch = reversed_channels[idx]
            self.up_blocks.append(
                nn.ModuleList(
                    [
                        ResidualBlock(prev_ch + skip_ch, out_ch, time_emb_dim),
                        ResidualBlock(out_ch, out_ch, time_emb_dim),
                        Upsample(out_ch) if idx < len(reversed_channels) - 1 else nn.Identity(),
                    ]
                )
            )
            prev_ch = out_ch

        self.final_block = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, image_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t = self.time_embedding(timesteps)
        x = self.init_conv(x)

        skips = []
        for block1, block2, downsample in self.down_blocks:
            x = block1(x, t)
            x = block2(x, t)
            skips.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_block2(x, t)

        for block1, block2, upsample in self.up_blocks:
            skip = skips.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = upsample(x)

        return self.final_block(x)

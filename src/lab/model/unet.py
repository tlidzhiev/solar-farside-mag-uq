import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from .base import BaseModel


def _zero_init[ModuleT: nn.Conv2d | nn.Linear](module: ModuleT) -> ModuleT:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, embed_dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        exponent = torch.arange(half, device=t.device, dtype=torch.float32) / half
        freqs = torch.exp(-math.log(self.max_period) * exponent)
        args = 1000.0 * t.float()[:, None] * freqs[None]
        return self.mlp(torch.cat([args.cos(), args.sin()], dim=-1))


class ResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_dim: int | None,
        dropout: float,
        norm_groups: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(norm_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb_proj = (
            None if embed_dim is None else _zero_init(nn.Linear(embed_dim, 2 * out_channels))
        )
        self.norm2 = nn.GroupNorm(norm_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = _zero_init(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.emb_proj is not None:
            assert emb is not None
            scale, shift = self.emb_proj(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    def __init__(self, channels: int, head_dim: int, norm_groups: int) -> None:
        super().__init__()
        if channels % head_dim != 0:
            raise ValueError(f'{channels} channels are not divisible by head_dim={head_dim}.')
        self.head_dim = head_dim
        self.norm = nn.GroupNorm(norm_groups, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, kernel_size=1)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.proj = _zero_init(nn.Conv2d(channels, channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, c // self.head_dim, self.head_dim, -1)
        q, k, v = qkv.transpose(-1, -2).unbind(dim=1)
        h = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        return x + self.proj(h.transpose(-1, -2).reshape(b, c, height, width))


class Stage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_dim: int | None,
        dropout: float,
        norm_groups: int,
        head_dim: int | None,
    ) -> None:
        super().__init__()
        self.block = ResBlock(in_channels, out_channels, embed_dim, dropout, norm_groups)
        self.attention = (
            nn.Identity()
            if head_dim is None
            else SelfAttention(out_channels, head_dim, norm_groups)
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        return self.attention(self.block(x, emb))


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode='nearest'))


def disk_coordinates(b0_deg: torch.Tensor, height: int, width: int, radius: float) -> torch.Tensor:
    """
    Sine of the heliographic latitude, horizontal position and mu of each pixel, (B, 3, H, W);
    zeros outside the disk. The disk is centered, row 0 is the south.

    Parameters
    ----------
    b0_deg : torch.Tensor
        Heliographic latitude of the disk center (B,), in degrees.
    radius : float
        Disk radius as a fraction of the image side.
    """
    b0 = torch.deg2rad(b0_deg.float())[:, None, None]
    y = (torch.arange(height, device=b0.device) - (height - 1) / 2) / (radius * height)
    x = (torch.arange(width, device=b0.device) - (width - 1) / 2) / (radius * width)
    y, x = torch.meshgrid(y, x, indexing='ij')
    on_disk = x**2 + y**2 <= 1
    mu = (1 - x**2 - y**2).clamp(min=0).sqrt()
    sin_lat = y * b0.cos() + mu * b0.sin()
    return torch.stack([sin_lat, x.expand_as(sin_lat), mu.expand_as(sin_lat)], dim=1) * on_disk


class UNet(BaseModel):
    def __init__(
        self,
        euv_channels: int = 3,
        out_channels: int = 1,
        noisy_channels: int = 0,
        base_channels: int = 64,
        channel_mults: list[int] | tuple[int, ...] = (1, 1, 2, 4, 4),
        num_blocks: int = 2,
        attention_levels: list[int] | tuple[int, ...] = (4,),
        head_dim: int = 64,
        dropout: float = 0.0,
        norm_groups: int = 32,
        use_coords: bool = True,
        cycle_sign_mode: Literal['output', 'input'] | None = 'output',
        disk_radius: float = 450 / 1024,
    ) -> None:
        super().__init__()
        if cycle_sign_mode not in ('output', 'input', None):
            raise ValueError(f'Unknown cycle_sign_mode: {cycle_sign_mode!r}.')
        channels = [base_channels * mult for mult in channel_mults]
        levels = range(len(channels))
        if not channels:
            raise ValueError('channel_mults must not be empty.')
        if unknown := set(attention_levels) - set(levels):
            raise ValueError(f'No levels {sorted(unknown)}: there are {len(channels)} levels.')

        self.euv_channels = euv_channels
        self.noisy_channels = noisy_channels
        self.use_coords = use_coords
        self.cycle_sign_mode = cycle_sign_mode
        self.disk_radius = disk_radius
        self.downsample_factor = 2 ** (len(channels) - 1)

        embed_dim = 4 * base_channels if noisy_channels > 0 else None
        self.time_embedding = None if embed_dim is None else TimeEmbedding(base_channels, embed_dim)

        def make_stage(in_ch: int, out_ch: int, attention: bool) -> Stage:
            return Stage(
                in_channels=in_ch,
                out_channels=out_ch,
                embed_dim=embed_dim,
                dropout=dropout,
                norm_groups=norm_groups,
                head_dim=head_dim if attention else None,
            )

        in_channels = 2 * euv_channels + noisy_channels + 3 * use_coords
        in_channels += cycle_sign_mode == 'input'
        self.conv_in = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        self.encoder = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels = [channels[0]]
        current = channels[0]
        for level in levels:
            stages = nn.ModuleList()
            for _ in range(num_blocks):
                stages.append(make_stage(current, channels[level], level in attention_levels))
                current = channels[level]
                skip_channels.append(current)
            self.encoder.append(stages)
            if level < len(channels) - 1:
                self.downsamples.append(Downsample(current))
                skip_channels.append(current)

        self.middle = nn.ModuleList(
            [make_stage(current, current, True), make_stage(current, current, False)]
        )

        self.decoder = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(levels):
            stages = nn.ModuleList()
            for _ in range(num_blocks + 1):
                in_ch = current + skip_channels.pop()
                stages.append(make_stage(in_ch, channels[level], level in attention_levels))
                current = channels[level]
            self.decoder.append(stages)
            if level > 0:
                self.upsamples.append(Upsample(current))

        self.norm_out = nn.GroupNorm(norm_groups, current)
        self.conv_out = _zero_init(nn.Conv2d(current, out_channels, kernel_size=3, padding=1))

    def forward(
        self,
        euv: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
        noisy_mag: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        b0_deg: torch.Tensor | None = None,
        cycle_sign: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        sign = None
        if self.cycle_sign_mode is not None:
            if cycle_sign is None:
                raise ValueError(
                    f"The model with cycle_sign_mode='{self.cycle_sign_mode}' requires 'cycle_sign'."
                )
            sign = cycle_sign.to(euv.dtype).reshape(-1, 1, 1, 1)
        x = self._prepare_input(euv, channel_mask, noisy_mag, b0_deg, sign)
        emb = None
        if self.time_embedding is not None:
            if t is None:
                raise ValueError("The model with noisy_channels > 0 requires 't'.")
            emb = self.time_embedding(t)

        x = self.conv_in(x)
        skips = [x]
        for level, stages in enumerate(self.encoder):
            for stage in stages:  # ty: ignore[not-iterable]
                x = stage(x, emb)
                skips.append(x)
            if level < len(self.downsamples):
                x = self.downsamples[level](x)
                skips.append(x)

        for stage in self.middle:
            x = stage(x, emb)

        for index, stages in enumerate(self.decoder):
            for stage in stages:  # ty: ignore[not-iterable]
                x = stage(torch.cat([x, skips.pop()], dim=1), emb)
            if index < len(self.upsamples):
                x = self.upsamples[index](x)

        pred = self.conv_out(F.silu(self.norm_out(x)))
        if self.cycle_sign_mode == 'output':
            pred = pred * sign
        return {'pred': pred}

    def _prepare_input(
        self,
        euv: torch.Tensor,
        channel_mask: torch.Tensor | None,
        noisy_mag: torch.Tensor | None,
        b0_deg: torch.Tensor | None,
        sign: torch.Tensor | None,
    ) -> torch.Tensor:
        b, c, height, width = euv.shape
        if c != self.euv_channels:
            raise ValueError(f'Expected {self.euv_channels} EUV channels, got {c}.')
        if height % self.downsample_factor or width % self.downsample_factor:
            raise ValueError(
                f'The image size {height}x{width} must be divisible by {self.downsample_factor}.'
            )

        if channel_mask is None:
            mask = euv.new_ones(b, c, 1, 1)
        else:
            mask = channel_mask.to(euv.dtype).reshape(b, c, 1, 1)
        inputs = [euv * mask, mask.expand(b, c, height, width)]

        if self.noisy_channels > 0:
            if noisy_mag is None:
                raise ValueError("The model with noisy_channels > 0 requires 'noisy_mag'.")
            if self.cycle_sign_mode == 'output':
                assert sign is not None
                noisy_mag = noisy_mag * sign
            inputs.append(noisy_mag)

        if self.use_coords:
            if b0_deg is None:
                raise ValueError("The model with use_coords=True requires 'b0_deg'.")
            coords = disk_coordinates(b0_deg, height, width, self.disk_radius)
            inputs.append(coords.to(euv.dtype))

        if self.cycle_sign_mode == 'input':
            assert sign is not None
            inputs.append(sign.expand(b, 1, height, width))

        return torch.cat(inputs, dim=1)

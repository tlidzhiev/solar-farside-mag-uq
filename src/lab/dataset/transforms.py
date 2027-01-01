from collections.abc import Sequence
from typing import Any

import torch
from torch import nn


class NormalizeEUV(nn.Module):
    """
    log(1 + x) of the EUV images (..., C, H, W), standardized by channel.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        mean: list[float] | tuple[float, ...],
        std: list[float] | tuple[float, ...],
    ) -> None:
        super().__init__()
        self.register_buffer('mean', torch.tensor(list(mean))[:, None, None])
        self.register_buffer('std', torch.tensor(list(std))[:, None, None])

    def forward(self, euv: torch.Tensor) -> torch.Tensor:
        return (torch.log1p(euv.clamp(min=0)) - self.mean) / self.std


class AsinhField(nn.Module):
    """
    asinh(B / scale): linear for weak fields, logarithmic for strong ones, keeps the sign.
    """

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, mag: torch.Tensor) -> torch.Tensor:
        return torch.asinh(mag / self.scale)

    def inverse(self, mag: torch.Tensor) -> torch.Tensor:
        """
        Back to Gauss.
        """
        return torch.sinh(mag) * self.scale


class ChannelDropout(nn.Module):
    """
    Randomly mark EUV channels as missing in 'channel_mask' (B, C); the model zeroes them.
    A sample that would lose all its channels keeps its original mask.
    """

    probs: torch.Tensor

    def __init__(self, probs: Sequence[float]) -> None:
        super().__init__()
        self.register_buffer('probs', torch.tensor(list(probs)))

    def forward(self, channel_mask: torch.Tensor) -> torch.Tensor:
        keep = torch.rand(channel_mask.shape, device=channel_mask.device) >= self.probs
        dropped = channel_mask & keep
        return torch.where(dropped.any(dim=1, keepdim=True), dropped, channel_mask)


class ChannelPatternDropout(nn.Module):
    """
    Mark EUV channels as missing in 'channel_mask' (B, C) by patterns: for each sample one set of
    channels to remove is drawn. The samples that already lack a channel keep their mask, so the
    model never gets fewer channels than a real instrument has.
    """

    keep: torch.Tensor
    probs: torch.Tensor

    def __init__(
        self,
        patterns: Sequence[Sequence[int]],
        probs: Sequence[float],
        num_channels: int = 3,
    ) -> None:
        """
        Parameters
        ----------
        patterns : Sequence[Sequence[int]]
            Channels removed by each pattern, [] to remove nothing.
        probs : Sequence[float]
            Probability of each pattern, 1 in total.
        num_channels : int
            Number of EUV channels.
        """
        super().__init__()
        if len(patterns) != len(probs):
            raise ValueError(f'Got {len(patterns)} patterns but {len(probs)} probabilities.')
        if min(probs) < 0 or abs(sum(probs) - 1) > 1e-6:
            raise ValueError(f'The probabilities must be >= 0 and add up to 1, got {list(probs)}.')
        keep = torch.ones(len(patterns), num_channels, dtype=torch.bool)
        for row, channels in zip(keep, patterns, strict=True):
            row[list(channels)] = False
        if not keep.any(dim=1).all():
            raise ValueError('A pattern must not remove all the channels.')
        self.register_buffer('keep', keep)
        self.register_buffer('probs', torch.tensor(list(probs)))

    def forward(self, channel_mask: torch.Tensor) -> torch.Tensor:
        index = torch.multinomial(self.probs, len(channel_mask), replacement=True)
        complete = channel_mask.bool().all(dim=1, keepdim=True)
        return torch.where(complete, channel_mask & self.keep[index], channel_mask)


class RemoveChannels(nn.Module):
    """
    Mark the given EUV channels as missing in 'channel_mask' (..., C); the model zeroes them.
    """

    def __init__(self, channels: Sequence[int]) -> None:
        super().__init__()
        self.channels = list(channels)

    def forward(self, channel_mask: torch.Tensor) -> torch.Tensor:
        channel_mask = channel_mask.clone()
        channel_mask[..., self.channels] = False
        return channel_mask


class SolarSymmetry(nn.Module):
    """
    Random symmetries of the magnetic field for a whole batch (dict), chosen for each sample:

    - north-south reflection: the images are flipped, the field also changes its sign (it is an
      axial vector) and so does 'b0_deg';
    - polarity inversion: the field and 'cycle_sign' change their signs.

    Both keep the polarity (Hale) and the tilt (Joy) rules of the active regions. An east-west
    flip or a rotation would break the tilt rule.
    """

    def __init__(self, flip_prob: float = 0.5, invert_prob: float = 0.5) -> None:
        super().__init__()
        self.flip_prob = flip_prob
        self.invert_prob = invert_prob

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        batch = dict(batch)
        mag, b0_deg, cycle_sign = batch['mag'], batch['b0_deg'], batch['cycle_sign']
        flip = torch.rand(len(mag), device=mag.device) < self.flip_prob
        invert = torch.rand(len(mag), device=mag.device) < self.invert_prob

        for name in ('euv', 'mag', 'valid'):
            image = batch[name]
            batch[name] = torch.where(flip[:, None, None, None], image.flip(-2), image)
        mag = batch['mag']
        batch['mag'] = torch.where((flip ^ invert)[:, None, None, None], -mag, mag)
        batch['b0_deg'] = torch.where(flip, -b0_deg, b0_deg)
        batch['cycle_sign'] = torch.where(invert, -cycle_sign, cycle_sign)
        return batch


class EUVJitter(nn.Module):
    """
    Random errors of the intensity calibration for the EUV images of a whole batch (dict), before
    the normalization. In log(1 + x), independently for each sample and channel: a gain, a
    contrast around the image mean and a smooth field (a slope and vignetting).
    """

    def __init__(self, gain: float = 0.1, contrast: float = 0.05, field: float = 0.05) -> None:
        """
        Parameters
        ----------
        gain : float
            Standard deviation of the log of the gain (0.1 is about 10%).
        contrast : float
            Standard deviation of the log of the contrast.
        field : float
            Standard deviation of each coefficient of the smooth field at the image edge.
        """
        super().__init__()
        self.gain = gain
        self.contrast = contrast
        self.field = field

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        euv = batch['euv']
        height, width = euv.shape[-2:]
        noise = torch.randn(5, *euv.shape[:2], 1, 1, device=euv.device)
        gain, contrast = self.gain * noise[0], (self.contrast * noise[1]).exp()
        slope_y, slope_x, vignetting = self.field * noise[2:]

        y = torch.linspace(-1, 1, height, device=euv.device)[:, None]
        x = torch.linspace(-1, 1, width, device=euv.device)
        field = slope_y * y + slope_x * x + vignetting * (x**2 + y**2)

        log = torch.log1p(euv.clamp(min=0))
        mean = log.mean(dim=(-2, -1), keepdim=True)
        log = mean + contrast * (log - mean) + gain + field
        return {**batch, 'euv': torch.expm1(log).clamp(min=0)}

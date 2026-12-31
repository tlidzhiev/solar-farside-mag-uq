import torch
import torch.nn.functional as F

from .base import BaseMetric


def active_regions(
    mag: torch.Tensor,
    valid: torch.Tensor,
    threshold: float,
    kernel_size: int = 9,
) -> torch.Tensor:
    """
    Valid pixels where the local mean of the true |B| exceeds the threshold in Gauss. The mean
    is over the valid pixels of a 'kernel_size' window.
    """
    mask = valid.float()
    weight = F.avg_pool2d(mask, kernel_size, stride=1, padding=kernel_size // 2)
    mean = F.avg_pool2d(mag.abs() * mask, kernel_size, stride=1, padding=kernel_size // 2)
    return valid & (mean > threshold * weight)


def bin_field(field: torch.Tensor, valid: torch.Tensor, size: int) -> torch.Tensor:
    """
    Mean of the valid pixels in blocks of 'size' x 'size' (0 if there are none).
    """
    mask = valid.float()
    return F.avg_pool2d(field * mask, size) / F.avg_pool2d(mask, size).clamp(min=1e-6)


class FieldMetric(BaseMetric):
    """
    Base class for the magnetogram metrics in Gauss over the valid pixels: a running average.
    A subclass returns the sum and the count of a batch in '_measure'.
    """

    def __init__(self, scale: float, name: str | None = None) -> None:
        """
        Parameters
        ----------
        scale : float
            Scale of the 'AsinhField' transform of the field, to undo it.
        name : str or None
            Metric name.
        """
        super().__init__(name=name)
        self.scale = scale
        self.reset()

    def reset(self) -> None:
        """
        Reset the accumulated state.
        """
        self._sum: float | torch.Tensor = 0.0
        self._count: float | torch.Tensor = 0.0

    @torch.no_grad()
    def update(  # ty:ignore[incompatible-method-override]
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor, **kwargs
    ) -> None:
        """
        Accumulate a batch: 'pred' and 'mag' are transformed fields (B, 1, H, W).
        """
        pred, mag = (torch.sinh(x.float()) * self.scale for x in (pred, mag))
        total, count = self._measure(pred, mag, valid)
        self._sum = self._sum + total
        self._count = self._count + count

    def compute(self) -> torch.Tensor:
        """
        Average since the last reset (nan if there was nothing to average): a 0-dim tensor on
        the device of the data, so there is no host sync.
        """
        return torch.as_tensor(self._sum) / torch.as_tensor(self._count)

    def __call__(self, **kwargs) -> torch.Tensor:
        """
        Compute the metric of a batch.
        """
        self.reset()
        self.update(**kwargs)
        value = self.compute()
        self.reset()
        return value

    def _measure(
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sum and count of a batch: fields in Gauss and the bool mask, all (B, 1, H, W).
        """
        raise NotImplementedError(f'{type(self).__name__} must implement _measure method.')


class MAEMetric(FieldMetric):
    """
    Mean absolute error in Gauss, averaged over the images. With 'active_threshold', only over
    the active regions (see 'active_regions') of the images that have them.
    """

    def __init__(
        self, scale: float, active_threshold: float | None = None, name: str | None = None
    ) -> None:
        super().__init__(scale=scale, name=name)
        self.active_threshold = active_threshold

    def _measure(
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.active_threshold is not None:
            valid = active_regions(mag, valid, self.active_threshold)
        pixels = valid.flatten(1).sum(dim=1)
        error = ((pred - mag).abs() * valid).flatten(1).sum(dim=1) / pixels.clamp(min=1)
        return error.sum(), (pixels > 0).sum()


class CorrelationMetric(FieldMetric):
    """
    Pearson correlation over the pixels of each image, averaged over the images. A constant
    prediction has correlation 0.
    """

    def __init__(
        self,
        scale: float,
        active_threshold: float | None = None,
        bin_size: int = 1,
        name: str | None = None,
    ) -> None:
        """
        Parameters
        ----------
        scale : float
            Scale of the 'AsinhField' transform of the field, to undo it.
        active_threshold : float or None
            If set, use only the active regions (see 'active_regions').
        bin_size : int
            Average the fields in blocks of this size first; the blocks that are at least half
            valid are used.
        name : str or None
            Metric name.
        """
        super().__init__(scale=scale, name=name)
        if active_threshold is not None and bin_size > 1:
            raise ValueError('Set only one of active_threshold and bin_size.')
        self.active_threshold = active_threshold
        self.bin_size = bin_size

    def _measure(
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.active_threshold is not None:
            valid = active_regions(mag, valid, self.active_threshold)
        if self.bin_size > 1:
            pred, mag = (bin_field(x, valid, self.bin_size) for x in (pred, mag))
            valid = F.avg_pool2d(valid.float(), self.bin_size) >= 0.5

        pred, mag, valid = pred.flatten(1), mag.flatten(1), valid.flatten(1)
        pixels = valid.sum(dim=1, keepdim=True)
        pred, mag = (
            (x - (x * valid).sum(dim=1, keepdim=True) / pixels.clamp(min=1)) * valid
            for x in (pred, mag)
        )
        norm = pred.norm(dim=1) * mag.norm(dim=1)
        corr = (pred * mag).sum(dim=1) / norm.clamp(min=1e-6)
        return corr.sum(), (pixels > 0).sum()


class FluxRatioMetric(FieldMetric):
    """
    Predicted over true unsigned flux of each image, averaged over the images. 1 is ideal, a
    smoothed prediction is below 1.
    """

    def _measure(
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_flux, flux = ((x.abs() * valid).flatten(1).sum(dim=1) for x in (pred, mag))
        return (pred_flux / flux.clamp(min=1e-6)).sum(), (flux > 0).sum()


class PowerRatioMetric(FieldMetric):
    """
    Predicted over true spectral power of each image in a band of wavelengths, averaged over the
    images. 1 is ideal; below 1 the prediction lacks structure of this size. The position and
    the sign of the structures do not matter.
    """

    def __init__(
        self,
        scale: float,
        min_wavelength: float = 0.0,
        max_wavelength: float = float('inf'),
        name: str | None = None,
    ) -> None:
        """
        Parameters
        ----------
        scale : float
            Scale of the 'AsinhField' transform of the field, to undo it.
        min_wavelength, max_wavelength : float
            Band [min, max) in pixels. The mean field is never included.
        name : str or None
            Metric name.
        """
        super().__init__(scale=scale, name=name)
        self.min_wavelength = min_wavelength
        self.max_wavelength = max_wavelength

    def _measure(
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = mag.shape[-2:]
        fy = torch.fft.fftfreq(height, device=mag.device)[:, None]
        fx = torch.fft.fftfreq(width, device=mag.device)[None]
        wavelength = 1 / (fy.square() + fx.square()).sqrt()  # inf for the mean field
        band = (wavelength >= self.min_wavelength) & (wavelength < self.max_wavelength)
        pred_power, power = (
            (torch.fft.fft2(x * valid, norm='ortho').abs().square() * band).flatten(1).sum(dim=1)
            for x in (pred, mag)
        )
        return (pred_power / power.clamp(min=1e-6)).sum(), (power > 0).sum()


class SignAccuracyMetric(FieldMetric):
    """
    Fraction of the pixels with the correct polarity among those with |B| > threshold, pooled
    over all images. Random signs give 0.5.
    """

    def __init__(self, scale: float, threshold: float = 100.0, name: str | None = None) -> None:
        super().__init__(scale=scale, name=name)
        self.threshold = threshold

    def _measure(
        self, pred: torch.Tensor, mag: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        strong = valid & (mag.abs() > self.threshold)
        return ((pred * mag > 0) & strong).sum(), strong.sum()

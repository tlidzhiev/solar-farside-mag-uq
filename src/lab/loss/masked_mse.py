import torch

from .base import BaseLoss


class MaskedMSELoss(BaseLoss):
    """
    Mean squared error over the pixels with ground truth, in the units of the transformed field.
    """

    def __init__(self) -> None:
        super().__init__()
        self.loss_names = ['loss']

    def forward(
        self,
        pred: torch.Tensor,
        mag: torch.Tensor,
        valid: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        Compute the loss, returned under the 'loss' key.
        """
        error = (pred.float() - mag.float()).square() * valid
        return {'loss': error.sum() / valid.sum().clamp(min=1)}

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.v2.functional import pil_to_tensor, to_pil_image
from torchvision.utils import make_grid

# Columns of 'prediction_grid'; the second wavelength is of STEREO (195) or Solar Orbiter (174)
COLUMN_LABELS = ('EUV 304 A', 'EUV 193/195 A', 'EUV 171/174 A', 'True B', 'Predicted B')


def magnetogram_panel(
    euv: torch.Tensor,
    channel_mask: torch.Tensor,
    mag: torch.Tensor,
    pred: torch.Tensor,
    valid: torch.Tensor,
    samples: torch.Tensor | None = None,
    field_limit: float = 3.0,
    std_limit: float = 1.5,
) -> torch.Tensor:
    """
    Row of gray images (3, H / 2, (C + 2) W / 2) in [0, 1]: the C EUV channels, the true and the
    predicted field, north up; with 'samples', also their average and standard deviation. The channels the model does not see are black. White is the
    positive polarity; pixels without ground truth are mid-gray in both fields.

    Parameters
    ----------
    euv : torch.Tensor
        Standardized EUV channels (C, H, W).
    channel_mask : torch.Tensor
        Channels given to the model (C,).
    mag, pred, valid : torch.Tensor
        Transformed fields and their mask (1, H, W).
    samples : torch.Tensor or None
        Samples of the transformed field (S, H, W), S > 1.
    field_limit : float
        Transformed field shown as black / white (3 is 100 G for the scale of 10 G).
    std_limit : float
        Standard deviation of the transformed field shown as white, 0 is black.
    """
    channels = (euv.float() + 2) / 6 * channel_mask[:, None, None]
    fields = [mag, pred]
    if samples is not None:
        fields.append(samples.float().mean(dim=0, keepdim=True))
    fields = [(x.float() * valid / field_limit + 1) / 2 for x in fields]
    if samples is not None:
        fields.append(samples.float().std(dim=0, keepdim=True) * valid / std_limit)
    panel = torch.cat([*channels.split(1), *fields], dim=-1).clamp(0, 1).flip(-2)
    return F.avg_pool2d(panel[None], kernel_size=2)[0].expand(3, -1, -1).cpu()


def add_column_labels(
    image: torch.Tensor,
    labels: list[str] | tuple[str, ...],
    height: int = 28,
) -> torch.Tensor:
    """
    Add a white bar with a centered label above each of the equal columns of an image.

    Parameters
    ----------
    image : torch.Tensor
        Image (3, H, W) in [0, 1].
    labels : Sequence[str]
        Label of each column.
    height : int
        Height of the bar in pixels.

    Returns
    -------
    torch.Tensor
        uint8 image (3, H + height, W).
    """
    source = to_pil_image(image)
    canvas = Image.new('RGB', (source.width, source.height + height), 'white')
    canvas.paste(source, (0, height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for i, label in enumerate(labels):
        x = (i + 0.5) * source.width / len(labels)
        draw.text((x, height / 2), label, fill='black', font=font, anchor='mm')
    return pil_to_tensor(canvas)


def prediction_grid(batch: dict[str, Any], num_images: int) -> np.ndarray:
    """
    Labeled uint8 image (H, W, 3) of the first images of a batch with predictions, a row for
    each: EUV channels (black if the model does not see the channel), true and predicted field.
    """
    samples = batch.get('samples')
    if samples is not None and samples.shape[1] < 2:
        samples = None
    rows = [
        magnetogram_panel(
            euv=batch['euv'][i],
            channel_mask=batch['channel_mask'][i],
            mag=batch['mag'][i],
            pred=batch['pred'][i],
            valid=batch['valid'][i],
            samples=None if samples is None else samples[i],
        )
        for i in range(num_images)
    ]
    grid = make_grid(rows, nrow=1, padding=2, pad_value=1.0)
    labels = COLUMN_LABELS if samples is None else (*COLUMN_LABELS, 'Mean B', 'Std')
    return add_column_labels(grid, labels).permute(1, 2, 0).numpy()

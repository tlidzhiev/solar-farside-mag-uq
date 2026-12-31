import logging
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig
from torch import nn

from lab.metrics.base import BaseMetric
from lab.model.base import BaseModel

logger = logging.getLogger(__name__)


class BaseRunner:
    """
    Base class of the trainer and the inferencer: a model run on batches on a device.

    Provides the batch preparation, weights loading and compilation they share. Mixed precision
    is set by each of them.
    """

    def __init__(
        self,
        device: str,
        model: BaseModel,
        metrics: dict[str, list[BaseMetric]],
        batch_transforms: dict[str, dict[str, nn.Sequential]],
        device_tensors: list[str],
    ) -> None:
        """
        Parameters
        ----------
        device : str
            Device for tensors and model.
        model : BaseModel
            PyTorch model.
        metrics : dict[str, list[BaseMetric]]
            Metrics for training ('train') and inference ('inference').
        batch_transforms : dict[str, dict[str, nn.Sequential]]
            Transforms applied to the whole batch, by tensor name ('batch' for all tensors).
        device_tensors : list[str]
            Names of the batch entries to move to the device.
        """
        self.device = device
        self.model = model
        self.metrics = metrics
        self.batch_transforms = batch_transforms
        self.device_tensors = device_tensors

    def prepare_batch(self, batch: dict[str, Any], is_train: bool) -> dict[str, Any]:
        """
        Move the batch tensors to the device and apply the batch transforms on it ('train'
        or 'inference' ones depending on 'is_train'). Transforming on the device is faster
        than instance transforms, especially on GPU.

        The transform named 'batch' takes and returns the whole batch, for the changes that must
        agree between the tensors. It is applied before the transforms of single tensors.
        """
        for key in self.device_tensors:
            if key not in batch:
                continue
            value = batch[key]
            if isinstance(value, (list, tuple)):
                batch[key] = [t.to(self.device, non_blocking=True) for t in value]
            else:
                batch[key] = value.to(self.device, non_blocking=True)

        transforms = self.batch_transforms.get('train' if is_train else 'inference')
        if transforms is not None:
            if 'batch' in transforms:
                batch = transforms['batch'](batch)
            for name, transform in transforms.items():
                if name != 'batch' and name in batch:
                    batch[name] = transform(batch[name])
        return batch

    def load_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """
        Load a checkpoint from disk onto the device.

        The config is stored as a plain container, so the safe 'weights_only' mode is enough.
        """
        return torch.load(path, map_location=self.device, weights_only=True)

    def load_weights(self, path: Path | str, use_ema: bool = False) -> None:
        """
        Init the model with weights from a .pth file (a checkpoint or a bare state dict).

        With 'use_ema', the EMA weights of the checkpoint are loaded instead of the raw ones.

        Raises
        ------
        RuntimeError
            If 'use_ema' is True but the checkpoint has no EMA state.
        """
        logger.info(f'Loading {"EMA" if use_ema else "model"} weights from: {path}...')
        checkpoint = self.load_checkpoint(path)
        if not use_ema:
            self.model.load_state_dict(checkpoint.get('state_dict', checkpoint))
            return

        if 'ema' not in checkpoint:
            raise RuntimeError(
                f'use_ema=True but no EMA state found in checkpoint: {path}. '
                'The model was likely trained without EMA.'
            )
        prefix = 'module.'  # AveragedModel stores the averaged model as 'module'
        self._ema_module().load_state_dict(
            {
                key.removeprefix(prefix): value
                for key, value in checkpoint['ema'].items()
                if key.startswith(prefix)
            }
        )

    def _ema_module(self) -> nn.Module:
        """
        The module averaged by EMA (the whole model by default): the EMA weights of a
        checkpoint are loaded into it. Override if only a part of the model is averaged.
        """
        return self.model

    def compile_model(self, compile_cfg: DictConfig | dict[str, Any] | None) -> None:
        """
        Compile the model in place with 'torch.compile'; no-op if 'compile_cfg' is None.

        'nn.Module.compile' keeps the module object and its state_dict keys unchanged
        (unlike wrapping with 'torch.compile'), so checkpoints and EMA work as before.
        The config entries are passed to it as keyword arguments (e.g. 'mode', 'fullgraph').
        """
        if compile_cfg is None:
            return
        logger.info(f'Compiling model with options: {compile_cfg}')
        self.model.compile(**dict(compile_cfg))

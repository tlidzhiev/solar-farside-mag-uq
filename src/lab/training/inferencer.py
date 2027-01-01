import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lab.logger.image import prediction_grid
from lab.metrics.base import BaseMetric
from lab.metrics.tracker import MetricTracker
from lab.model.base import BaseModel
from lab.utils.amp import get_amp_dtype
from lab.utils.io import get_root, write_json

from .runner import BaseRunner

logger = logging.getLogger(__name__)


class Inferencer(BaseRunner):
    """
    Evaluates the model on each partition, without optimizers and writers. Saves the metrics
    ('metrics.json'), a picture of the first predictions ('{partition}/examples.png') and, with
    'save_predictions', all the predicted fields ('{partition}/predictions/*.npz').
    """

    def __init__(
        self,
        config: DictConfig,
        device: str,
        model: BaseModel,
        dataloaders: dict[str, DataLoader],
        metrics: dict[str, list[BaseMetric]],
        save_path: Path | str,
        batch_transforms: dict[str, dict[str, nn.Sequential]],
        skip_model_load: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        config : DictConfig
            Experiment config with the 'inferencer' section.
        device : str
            Device for tensors and model.
        model : BaseModel
            PyTorch model.
        dataloaders : dict[str, DataLoader]
            Dataloader of each partition.
        metrics : dict[str, list[BaseMetric]]
            Metrics for inference ('inference').
        save_path : Path or str
            Directory to save predictions to.
        batch_transforms : dict[str, dict[str, nn.Sequential]]
            Transforms applied to the whole batch, by tensor name.
        skip_model_load : bool, optional
            Skip loading model weights from the checkpoint.
        """
        assert skip_model_load or config.inferencer.get('from_pretrained') is not None, (
            'Provide checkpoint or set skip_model_load=True'
        )

        self.config = config
        self.cfg_inferencer = self.config.inferencer
        super().__init__(
            device=device,
            model=model,
            metrics=metrics,
            batch_transforms=batch_transforms,
            device_tensors=list(self.cfg_inferencer.device_tensors),
        )
        self.amp_dtype = get_amp_dtype(self.cfg_inferencer.get('mixed_precision', 'no'))
        if self.amp_dtype is not None:
            logger.info(f'AMP enabled with dtype={self.amp_dtype}')

        self.eval_dataloaders = {k: v for k, v in dataloaders.items() if k != 'train'}
        self._sample_offset = 0  # index of the next saved sample in the current partition

        # Path definition
        self.save_path = get_root() / save_path

        # Define metrics
        self.eval_metric_tracker = MetricTracker(
            *[m.name for m in self.metrics['inference']],
        )

        if not skip_model_load:
            # inferencer.use_ema loads the EMA (shadow) weights of the checkpoint
            self.load_weights(
                path=self.cfg_inferencer.from_pretrained,
                use_ema=self.cfg_inferencer.get('use_ema', False),
            )

        self.compile_model(self.cfg_inferencer.get('compile'))

    def run_inference(self) -> dict[str, Any]:
        """
        Run inference on each partition.

        Returns
        -------
        dict[str, Any]
            Metrics of each partition.
        """
        part_logs = {}
        for part, dataloader in self.eval_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
            # After each partition, so as not to lose the finished ones
            write_json(part_logs, self.save_path / 'metrics.json')
        return part_logs

    @torch.no_grad()
    def _inference_part(self, part: str, dataloader: DataLoader) -> dict[str, Any]:
        """
        Run inference on a partition and save predictions.

        Returns
        -------
        dict[str, Any]
            Metrics of the partition.
        """
        self.model.eval()
        self.eval_metric_tracker.reset()

        self._sample_offset = 0

        # Create save dir
        (self.save_path / part).mkdir(exist_ok=True, parents=True)

        for batch in tqdm(dataloader, desc=part):
            self.process_batch(batch=batch, part=part)

        for met in self.metrics['inference']:
            self.eval_metric_tracker.update(met.name, met.compute())
            met.reset()

        return self.eval_metric_tracker.result()

    def autocast(self) -> torch.autocast:
        """
        Autocast context for the forward pass (a no-op without AMP).
        """
        return torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=self.amp_dtype,
            enabled=self.amp_dtype is not None,
        )

    def process_batch(self, batch: dict[str, Any], part: str) -> dict[str, Any]:
        """
        Run a batch through the model, update metrics and save predictions to disk.
        """
        batch = self.prepare_batch(batch, is_train=False)

        with self.autocast():
            outputs = self.model(**batch)
        batch.update(outputs)

        for met in self.metrics['inference']:
            met.update(**batch)

        if self._sample_offset == 0:
            num_images = min(self.cfg_inferencer.get('save_images', 0), len(batch['pred']))
            if num_images > 0:
                image = Image.fromarray(prediction_grid(batch, num_images))
                image.save(self.save_path / part / 'examples.png')
        if self.cfg_inferencer.get('save_predictions', False):
            self._save_predictions(batch, part)
        self._sample_offset += len(batch['pred'])

        return batch

    def _save_predictions(self, batch: dict[str, Any], part: str) -> None:
        """
        Save the predicted field of each image in Gauss (float32, H x W, row 0 is the south) with
        its timestamp, numbered in the order of the partition.
        """
        save_dir = self.save_path / part / 'predictions'
        save_dir.mkdir(exist_ok=True)
        pred = torch.sinh(batch['pred'].float()) * self.cfg_inferencer.field_scale
        for i, field in enumerate(pred[:, 0].cpu().numpy()):
            np.savez_compressed(
                save_dir / f'{self._sample_offset + i:05d}.npz',
                pred=field,
                timestamp=batch['timestamp'][i] if 'timestamp' in batch else '',
            )

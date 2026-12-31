import logging
import math
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
import yaml
from accelerate import Accelerator
from accelerate.data_loader import DataLoaderShard
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.utils import broadcast
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.optim.swa_utils import AveragedModel
from tqdm.auto import tqdm

from lab.dataset.utils import inf_loop
from lab.logger.base import BaseWriter
from lab.loss.base import BaseLoss
from lab.metrics.base import BaseMetric
from lab.metrics.tracker import MetricTracker
from lab.utils.io import get_root

from .config import TrainerConfig
from .runner import BaseRunner
from .utils import EarlyStopping, StepTimer

logger = logging.getLogger(__name__)

# fp16: each skipped step halves the loss scale (65536 at the start), so after so many steps in a
# row the scale is not the reason of non-finite gradients
MAX_CONSECUTIVE_OVERFLOWS = 30

TensorList = list[torch.Tensor] | tuple[torch.Tensor, ...]


def ema_multi_avg_fn(
    decay: float = 0.999,
    warmup_steps: int = 0,
    step_fn: Callable[[], int] | None = None,
) -> Callable[[TensorList, TensorList, torch.Tensor | int], None]:
    """
    'multi_avg_fn' for 'AveragedModel': EMA with the decay linearly increasing during the
    first 'warmup_steps' optimizer steps. The step count is read from 'step_fn' (a Python
    int) to avoid GPU-CPU synchronization on 'num_averaged'. Non-float buffers
    ('num_batches_tracked') are copied.

    'AveragedModel' groups the tensors by device and dtype and calls the function once per
    group, so a group is either all floating point or all not.
    """

    @torch.no_grad()
    def update(
        ema_params: TensorList,
        model_params: TensorList,
        num_averaged: torch.Tensor | int,
    ) -> None:
        current_decay = decay
        if warmup_steps > 0 and step_fn is not None:
            current_decay = decay * min(1.0, step_fn() / warmup_steps)

        if ema_params[0].is_floating_point():
            torch._foreach_lerp_(ema_params, model_params, 1 - current_decay)
        else:
            torch._foreach_copy_(ema_params, model_params)

    return update


class BaseTrainer(BaseRunner):
    """
    Base class for all trainers.

    Provides step management, metric tracking, checkpointing and evaluation.

    In distributed training (DDP) every process runs the same loop on its part of the data.
    'self.model' is always the original model: it is used for evaluation, EMA and checkpoints.
    The training forward pass must go through 'self.train_model', the same model wrapped in
    DDP: gradients are synchronized between the processes only this way. Metrics are averaged
    over the processes; only the main process saves checkpoints and logs.

    The model, dataloaders, optimizers and lr_schedulers must be already prepared by the
    accelerator (see 'train.py').
    """

    config_cls: ClassVar[type[TrainerConfig]] = TrainerConfig  # the 'trainer' section schema

    def __init__(
        self,
        config: DictConfig,
        accelerator: Accelerator,
        dataloaders: dict[str, DataLoaderShard],
        model: nn.Module,
        criterion: BaseLoss,
        metrics: dict[str, list[BaseMetric]],
        optimizers: dict[str, AcceleratedOptimizer],
        lr_schedulers: dict[str, AcceleratedScheduler],
        writer: BaseWriter | None,
        batch_transforms: dict[str, dict[str, nn.Sequential]],
    ) -> None:
        """
        Parameters
        ----------
        config : DictConfig
            Experiment config.
        accelerator : Accelerator
            Device, processes and DDP (see 'get_accelerator').
        dataloaders : dict[str, DataLoaderShard]
            Dataloader of each partition.
        model : nn.Module
            Prepared model: wrapped in DDP in distributed training.
        criterion : BaseLoss
            Loss function.
        metrics : dict[str, list[BaseMetric]]
            Metrics for training ('train') and inference ('inference').
        optimizers : dict[str, AcceleratedOptimizer]
            Prepared optimizers by name.
        lr_schedulers : dict[str, AcceleratedScheduler]
            Prepared learning rate scheduler of each optimizer, with the same names.
        writer : BaseWriter or None
            Experiment tracker (None on all processes except the main one).
        batch_transforms : dict[str, dict[str, nn.Sequential]]
            Transforms applied to the whole batch, by tensor name.
        """
        self.config = config
        self.cfg_trainer = self.config_cls.from_config(config.trainer)
        cfg = self.cfg_trainer

        self.accelerator = accelerator
        self.is_main_process = accelerator.is_main_process
        self.is_distributed = accelerator.num_processes > 1
        device = str(accelerator.device)
        super().__init__(
            device=device,
            model=accelerator.unwrap_model(model),
            metrics=metrics,
            batch_transforms=batch_transforms,
            device_tensors=cfg.device_tensors,
        )
        # The same model (not a copy): wrapped in DDP in distributed training, 'self.model' itself
        # otherwise
        self.train_model = model
        self.timer = StepTimer(enabled=cfg.debug, device=device)
        # clip_grad_norm_ with an infinite threshold only measures the norm
        self.max_grad_norm = cfg.max_grad_norm or math.inf
        if self.max_grad_norm != math.inf:
            logger.info(f'Gradient clipping enabled with max_grad_norm={self.max_grad_norm}')

        self.skip_oom = cfg.skip_oom
        if self.is_distributed and cfg.skip_oom:
            # If one process skipped a step, the others would wait for its gradients forever
            logger.info('trainer.skip_oom is not supported in distributed training: disabled.')
            self.skip_oom = False

        if not optimizers:
            raise ValueError('At least one optimizer is required.')
        if optimizers.keys() != lr_schedulers.keys():
            raise ValueError(
                f'optimizers and lr_schedulers must have the same names, got '
                f'{list(optimizers)} and {list(lr_schedulers)}.'
            )
        self.criterion = criterion
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers

        # Define metrics
        self.train_metric_tracker = MetricTracker(
            *self.criterion.loss_names,
            *[self._grad_norm_name(name) for name in self.optimizers],
            *self.timer.metric_names,
            *[m.name for m in self.metrics['train']],
            accelerator=accelerator,
        )
        self.eval_metric_tracker = MetricTracker(
            *self.criterion.loss_names,
            *[m.name for m in self.metrics['inference']],
            accelerator=accelerator,
        )

        # Define dataloaders
        self.train_loader = dataloaders['train']
        if len(self.train_loader) == 0:
            raise ValueError(
                'The train dataset is too small: it must have at least batch_size * '
                f'num_processes samples ({accelerator.num_processes} processes).'
            )
        # 'test' has no ground truth: it is only for inference
        self.eval_dataloaders = {k: v for k, v in dataloaders.items() if k != 'train'}

        self.global_step = 0  # optimizer steps done
        self._batches_seen = 0  # train batches fetched (several per step with accumulation)
        self._consecutive_oom = 0
        self._consecutive_overflows = 0
        # Reference point of the 'steps_per_sec' of the train logs
        self._last_log_step = 0
        self._last_log_time = time.perf_counter()

        self.writer = writer
        self.early_stopping = EarlyStopping(
            mode=cfg.monitor_mode,
            metric=cfg.monitor_metric,
            patience=cfg.early_stop,
        )
        if cfg.monitor_metric is not None:
            available_metrics = {
                *(f'train_{name}' for name in self.train_metric_tracker),
                *(
                    f'{part}_{name}'
                    for part in self.eval_dataloaders
                    for name in self.eval_metric_tracker
                ),
            }
            if cfg.monitor_metric not in available_metrics:
                available = ', '.join(sorted(available_metrics))
                raise ValueError(
                    f'trainer.monitor metric {cfg.monitor_metric!r} is not tracked. '
                    f'Available metrics: {available}.'
                )
        self.checkpoint_dir = get_root() / cfg.checkpoint_dir

        resume_checkpoint: dict[str, Any] | None = None
        if cfg.resume_from is not None:
            resume_checkpoint = self._resume_from(self.checkpoint_dir / cfg.resume_from)
        if cfg.from_pretrained is not None:
            self.load_weights(cfg.from_pretrained)

        # Keep one iterator so evaluation windows do not restart the training sampler. Created
        # after resuming to continue from the first unused batch
        self._train_iter = inf_loop(self.train_loader, start_batch=self._batches_seen)

        self.ema: AveragedModel | None = None
        if cfg.ema is not None:
            self.ema_update_every = cfg.ema.update_every
            self.ema = AveragedModel(
                model=self._ema_module(),
                multi_avg_fn=ema_multi_avg_fn(
                    decay=cfg.ema.decay,
                    warmup_steps=cfg.ema.warmup_steps,
                    step_fn=lambda: self.global_step,
                ),
                use_buffers=True,
            )
            if resume_checkpoint is not None and 'ema' in resume_checkpoint:
                self.ema.load_state_dict(resume_checkpoint['ema'])
            else:
                # EMA already holds the initial / pretrained weights (W_0), so the first
                # update averages with W_0 instead of overwriting it
                self.ema.n_averaged.fill_(1)
            logger.info(f'EMA enabled: {cfg.ema}')

        self.compile_model(cfg.compile)
        if self.ema is not None and cfg.compile is not None:
            self.ema.module.compile(**cfg.compile)  # evaluation runs on the EMA copy

    def train(self) -> None:
        """
        Wrapper around training process to save model on keyboard interrupt and always
        close the writer (if any).
        """
        try:
            self._train_process()
        except KeyboardInterrupt:
            logger.info('Saving model on keyboard interrupt.')
            self._save_checkpoint('interrupted')
            raise
        finally:
            if self.writer is not None:
                self.writer.close()

    def _train_process(self) -> None:
        """
        Train for a fixed number of optimizer steps, evaluate after each window, and monitor
        performance (early stopping and the best checkpoint).
        """
        cfg = self.cfg_trainer
        while self.global_step < cfg.total_steps:
            # Windows end on multiples of 'eval_every_steps', so after resuming from a step
            # inside a window, the evaluations and checkpoints stay on the same steps
            steps_to_eval = cfg.eval_every_steps - self.global_step % cfg.eval_every_steps
            window_steps = min(steps_to_eval, cfg.total_steps - self.global_step)
            train_logs = self._train_window(window_steps)
            logs = {
                'step': self.global_step,
                'data_passes': self._batches_seen / len(self.train_loader),
                **train_logs,
                **self._evaluate(),
            }
            logger.info(f'\nMetrics:\n{yaml.dump(logs)}')

            if self.early_stopping.update(logs):
                self._save_checkpoint('best')

            if not cfg.only_best and self.global_step % cfg.checkpoint_every_steps == 0:
                self._save_checkpoint()
            if self.early_stopping.should_stop:
                logger.info(
                    f"Validation performance didn't improve for "
                    f'{self.early_stopping.patience} '
                    'evaluations. Training stops.'
                )
                break

        # Always keep the final state (unless it was just saved by the periodic checkpoint)
        if cfg.only_best or self.global_step % cfg.checkpoint_every_steps != 0:
            self._save_checkpoint()

        if self.writer is not None and not self.writer.log_checkpoints:
            self._upload_checkpoints(self.writer)

    def _upload_checkpoints(self, writer: BaseWriter) -> None:
        """
        Upload saved checkpoints to the experiment tracker at the end of training.
        """
        save_dir = str(self.checkpoint_dir.parent)
        for path in sorted(self.checkpoint_dir.glob('*.pth')):
            writer.add_checkpoint(str(path), save_dir)

    def _train_window(self, steps: int) -> dict[str, Any]:
        """
        Train for a window of 'steps' optimizer steps and return the train metrics averaged
        over the last logging interval of the window (about 'log_step' steps, not the whole
        window).
        """
        self.model.train()
        self.train_metric_tracker.reset()

        start_step = self.global_step
        target_step = start_step + steps
        if self.writer is not None:
            self.writer.set_step(start_step)
        self._last_log_step, self._last_log_time = start_step, time.perf_counter()

        last_train_metrics: dict[str, Any] = {}
        with tqdm(
            total=steps,
            desc=f'Train Steps {start_step}–{target_step}',
            disable=not self.is_main_process,
        ) as pbar:
            # Skipped steps (OOM, fp16 overflow) are not counted, so the window always ends on 'target_step'
            while self.global_step < target_step:
                batch = self._train_step()
                if batch is None:  # skipped
                    continue
                pbar.update()
                if self.global_step % self.cfg_trainer.log_step == 0:
                    last_train_metrics = self._log_train(batch)

        # Steps after the last logging point have not been averaged yet
        if self.global_step != self._last_log_step:
            last_train_metrics = self.train_metric_tracker.result()

        return {f'train_{name}': value for name, value in last_train_metrics.items()}

    def _train_step(self) -> dict[str, Any] | None:
        """
        Do an optimizer step and the bookkeeping after it: step counter, EMA, timing and the
        periodic checkpoint.

        Returns
        -------
        dict[str, Any] or None
            The last micro-batch after 'process_batch', or None if the step was skipped
            because of OOM (with 'skip_oom') or non-finite gradients (with fp16).

        Raises
        ------
        FloatingPointError
            If the gradients are non-finite for 'MAX_CONSECUTIVE_OVERFLOWS' steps in a row.
        """
        self.timer.start_step()
        try:
            batch = self._accumulate_and_step()
        except torch.cuda.OutOfMemoryError:
            if not self.skip_oom:
                raise
            self._consecutive_oom += 1
            self._zero_grad()  # Drop the partially accumulated gradients
            torch.cuda.empty_cache()  # Free some memory
            if self._consecutive_oom >= self.cfg_trainer.max_consecutive_oom:
                logger.error(
                    f'OOM occurred {self._consecutive_oom} times in a row '
                    '(trainer.max_consecutive_oom reached). Stopping training.'
                )
                raise
            # The unfetched batches of the step go to the next steps
            logger.warning(
                f'OOM on batch ({self._consecutive_oom}/{self.cfg_trainer.max_consecutive_oom}). '
                'Skipping optimizer step.'
            )
            return None

        self._consecutive_oom = 0
        if all(optimizer.step_was_skipped for optimizer in self.optimizers.values()):
            self._on_overflow()
            return None

        self._consecutive_overflows = 0
        self.global_step += 1
        if self.ema is not None and self.global_step % self.ema_update_every == 0:
            self.ema.update_parameters(self._ema_module())

        self.timer.end_step(self.train_metric_tracker)
        return batch

    def _on_overflow(self) -> None:
        """
        Handle a step skipped by the fp16 loss scaler because of non-finite gradients: normal in
        the first steps and rare later, while the scaler adjusts the scale.

        The gradients are already synchronized, so all processes skip the same steps.
        """
        self._consecutive_overflows += 1
        scaler = self.accelerator.scaler
        assert scaler is not None  # only the scaler skips steps
        logger.info(
            f'Non-finite fp16 gradients after step {self.global_step}: optimizer step skipped, '
            f'loss scale decreased to {scaler.get_scale():g}.'
        )
        if self._consecutive_overflows >= MAX_CONSECUTIVE_OVERFLOWS:
            raise FloatingPointError(
                f'The gradients are non-finite for {self._consecutive_overflows} steps in a row: '
                'the training diverged.'
            )

    def _accumulate_and_step(self) -> dict[str, Any]:
        """
        Accumulate the gradients over the micro-batches of the step, do an optimizer step,
        and return the last micro-batch after 'process_batch'.

        The micro-batches are fetched one at a time, so loading the next one overlaps with
        the asynchronous (CUDA) computation of the current one.

        In distributed training the gradients are synchronized only on the last micro-batch.
        """
        if len(self.optimizers) != 1:
            raise NotImplementedError(
                f'{type(self).__name__} has {len(self.optimizers)} optimizers and must '
                'implement _accumulate_and_step method.'
            )
        (name,) = self.optimizers
        self._zero_grad(name)
        batch: dict[str, Any] = {}
        accum_steps = self.cfg_trainer.grad_accum_steps
        for micro_step in range(1, accum_steps + 1):
            is_last = micro_step == accum_steps
            with nullcontext() if is_last else self.accelerator.no_sync(self.train_model):
                # Rebinding releases the processed batch (it holds device tensors and outputs)
                batch = self.process_batch(self._next_batch(), 'train')
        self._optimizer_step(name)
        return batch

    def _log_train(self, batch: dict[str, Any]) -> dict[str, Any]:
        """
        Log the train metrics averaged since the previous logging point (and reset them),
        the learning rate, speed and the batch. Returns the logged metrics.
        """
        now = time.perf_counter()
        steps_per_sec = (self.global_step - self._last_log_step) / (now - self._last_log_time)
        self._last_log_step, self._last_log_time = self.global_step, now

        # Synchronizes the processes, so it is called on all of them, with or without a writer
        metrics = self.train_metric_tracker.result()
        self.train_metric_tracker.reset()

        if self.writer is not None:
            self.writer.set_step(self.global_step)
            self.writer.add_scalars(self._learning_rates())
            self.writer.add_scalar('steps_per_sec', steps_per_sec)
            self.writer.add_scalars(metrics)
            if self.timer.enabled:
                data_time, step_time = metrics['data_time'], metrics['step_time']
                self.writer.add_scalar('data_wait_ratio', data_time / (data_time + step_time))
            self._log_batch(batch, 'train', self.writer)
        return metrics

    def _evaluate(self) -> dict[str, Any]:
        """
        Evaluate on all eval dataloaders (with EMA weights if available); the logs are
        prefixed with the dataloader name.
        """
        logs: dict[str, Any] = {}
        with self._ema_scope():
            self._sync_buffers()
            for part, dataloader in self.eval_dataloaders.items():
                part_logs = self._evaluate_part(part, dataloader)
                logs.update({f'{part}_{name}': value for name, value in part_logs.items()})
        return logs

    @torch.no_grad()
    def _sync_buffers(self) -> None:
        """
        Copy the buffers of the evaluated model (e.g. BatchNorm statistics) from the main
        process: they are computed on different data, but all processes must evaluate the model
        that is saved in the checkpoint.
        """
        if self.is_distributed:
            for buffer in self.model.buffers():
                buffer.copy_(broadcast(buffer))

    @contextmanager
    def _ema_scope(self) -> Generator[None]:
        """
        Temporarily swap the averaged module ('_ema_module') for its EMA copy (no-op without
        EMA).

        '.eval()' is not needed here: '_evaluate_part' calls it on whatever
        'self.model' points to.
        """
        if self.ema is None:
            yield
            return

        logger.info('Switching to EMA model...')
        original = self._swap_ema_module(self.ema.module)
        try:
            yield
        finally:
            self._swap_ema_module(original)

    @torch.no_grad()
    def _evaluate_part(self, part: str, dataloader: DataLoaderShard) -> dict[str, Any]:
        """
        Evaluate the model on a partition and return its logs.
        """
        self.model.eval()
        self.eval_metric_tracker.reset()

        batch = None
        start_time = time.perf_counter()
        for batch in tqdm(
            dataloader,
            desc=f'{part.capitalize()} Step {self.global_step}',
            total=len(dataloader),
            disable=not self.is_main_process,
        ):
            batch = self.process_batch(batch, part)

        for met in self.metrics['inference']:
            self.eval_metric_tracker.update(met.name, met.compute())
            met.reset()
        elapsed = time.perf_counter() - start_time

        # Synchronizes the processes, so it is called on all of them, with or without a writer
        logs = self.eval_metric_tracker.result()
        if self.writer is not None:
            self.writer.set_step(self.global_step, part)
            self.writer.add_scalars(logs)
            self.writer.add_scalar('steps_per_sec', len(dataloader) / elapsed)
            if batch is not None:
                self._log_batch(batch, part, self.writer)
        return logs

    def _swap_ema_module(self, module: nn.Module) -> nn.Module:
        """
        Put 'module' in place of the averaged one ('_ema_module') and return the replaced
        module. Override together with '_ema_module' if it is not the whole model.
        """
        original = self.model
        self.model = module
        return original

    def _next_batch(self) -> dict[str, Any]:
        """
        Fetch the next train batch, timing the wait for it.
        """
        with self.timer.data():
            batch = next(self._train_iter)
        self._batches_seen += 1
        return batch

    def _zero_grad(self, *names: str) -> None:
        """
        Reset the gradients of the optimizers with the 'names' (all by default).
        """
        for name in names or self.optimizers:
            self.optimizers[name].zero_grad(set_to_none=True)

    def _grad_norm_name(self, name: str) -> str:
        """
        Metric name of the gradient norm of an optimizer.
        """
        return 'grad_norm' if len(self.optimizers) == 1 else f'grad_norm_{name}'

    def _learning_rates(self) -> dict[str, float]:
        """
        Current learning rates to log, by name.
        """
        if len(self.lr_schedulers) == 1:
            (scheduler,) = self.lr_schedulers.values()
            return {'lr': float(scheduler.get_last_lr()[0])}
        return {
            f'lr_{name}': float(scheduler.get_last_lr()[0])
            for name, scheduler in self.lr_schedulers.items()
        }

    def _optim_state_dict(self) -> dict[str, Any]:
        """
        State of the optimizers and LR schedulers (and anything else trainable besides the
        model) to save in the checkpoint.
        """
        return {
            'optimizers': {name: opt.state_dict() for name, opt in self.optimizers.items()},
            'lr_schedulers': {
                name: sched.state_dict() for name, sched in self.lr_schedulers.items()
            },
        }

    def _load_optim_state_dict(self, checkpoint: dict[str, Any]) -> None:
        """
        Restore the state saved by '_optim_state_dict' from the checkpoint.
        """
        for name, opt in self.optimizers.items():
            opt.load_state_dict(checkpoint['optimizers'][name])
        for name, sched in self.lr_schedulers.items():
            sched.load_state_dict(checkpoint['lr_schedulers'][name])

    def autocast(self) -> AbstractContextManager[None]:
        """
        Autocast context of the accelerator for the forward pass and loss (a no-op without AMP).

        The forward pass of the prepared model is already autocast by Accelerate, which returns
        its outputs in float32; this context also covers the loss.
        """
        return self.accelerator.autocast()

    def backward(self, loss: torch.Tensor) -> None:
        """
        Backpropagate the loss of a micro-batch, accumulating its gradients.

        The loss is divided by the number of micro-batches, so the accumulated gradient is
        the mean over them. With fp16 the accelerator also scales the loss.
        """
        self.accelerator.backward(loss / self.cfg_trainer.grad_accum_steps)

    def _optimizer_step(self, name: str) -> None:
        """
        Clip the accumulated gradients of the parameters of an optimizer, step it and its
        lr_scheduler.

        With fp16 the step is skipped if the gradients are non-finite. 'clip_grad_norm_' of the
        accelerator unscales the gradients of all optimizers, not only of this one. So with
        several optimizers reset all gradients ('self._zero_grad()') before the 'backward' of each
        one, and call it only after the step of the previous one: otherwise the gradients are
        silently unscaled twice.
        """
        optimizer = self.optimizers[name]
        params = [p for group in optimizer.param_groups for p in group['params']]
        # Unscales the gradients (with fp16) and returns the total norm before clipping
        grad_norm = self.accelerator.clip_grad_norm_(params, self.max_grad_norm)
        optimizer.step()
        if optimizer.step_was_skipped:
            return
        self.train_metric_tracker.update(self._grad_norm_name(name), grad_norm.detach())
        self.lr_schedulers[name].step()

    def process_batch(self, batch: dict[str, Any], part: str) -> dict[str, Any]:
        """
        Run a batch through the model, compute loss and metrics, and backpropagate the loss
        with 'self.backward' (in train mode; the optimizer step is done in '_accumulate_and_step').

        In train mode the model must be called as 'self.train_model', otherwise as 'self.model'
        (see the class docstring).

        The criterion must aggregate all losses into a single 'loss' key. The metrics are
        tracked with 'self.train_metric_tracker' for the 'train' partition and with
        'self.eval_metric_tracker' otherwise.

        Parameters
        ----------
        batch : dict[str, Any]
            Dict-based batch from the dataloader.
        part : str
            Partition name ('train' in train mode).

        Returns
        -------
        dict[str, Any]
            The (transformed) batch with model outputs and losses.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement process_batch method.')

    def _log_batch(self, batch: dict[str, Any], part: str, writer: BaseWriter) -> None:
        """
        Log data from a batch (after 'process_batch') to the experiment tracker via
        writer.add_*; the writer step is already set to the current step and 'part'.

        Called only on the process with a writer (the main one), so it must not synchronize the processes.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement _log_batch method.')

    def _save_checkpoint(self, kind: Literal['step', 'best', 'interrupted'] = 'step') -> None:
        """
        Save the training state of the current step: model, optimizer, lr_scheduler, EMA, fp16
        loss scaler, monitor. Only the main process saves it, the state is the same in the others.
        """
        if not self.is_main_process:
            return
        filenames = {
            'step': f'checkpoint-step-{self.global_step}.pth',
            'best': 'model-best.pth',
            'interrupted': 'checkpoint-interrupted.pth',
        }
        path = self.checkpoint_dir / filenames[kind]
        logger.info(f'Saving {kind} checkpoint: {path}...')
        state = {
            'arch': type(self.model).__name__,
            'step': self.global_step,
            'batches_seen': self._batches_seen,
            'batches_per_epoch': len(self.train_loader),
            'state_dict': self.model.state_dict(),
            **self._optim_state_dict(),
            'early_stopping': self.early_stopping.state_dict(),
            'config': OmegaConf.to_container(self.config, resolve=True),
        }
        if self.ema is not None:
            state['ema'] = self.ema.state_dict()
        if self.accelerator.scaler is not None:
            state['scaler'] = self.accelerator.scaler.state_dict()

        # Write to a temporary file first, so an interruption never leaves a truncated checkpoint
        tmp_path = path.with_name(path.name + '.tmp')
        torch.save(state, tmp_path)
        tmp_path.replace(path)
        if self.writer is not None and self.writer.log_checkpoints:
            self.writer.add_checkpoint(str(path), str(self.checkpoint_dir.parent))

    def _resume_from(self, path: Path) -> dict[str, Any]:
        """
        Restore the training state saved by '_save_checkpoint' in place and return the
        loaded checkpoint dictionary.

        Raises
        ------
        RuntimeError
            If the model, optimizer or lr_scheduler config differs from the checkpoint one.
        """
        checkpoint = self.load_checkpoint(path)

        saved, current = checkpoint['config'], OmegaConf.to_container(self.config, resolve=True)
        assert isinstance(current, dict)
        if saved['model'] != current['model']:
            raise RuntimeError(
                'Architecture configuration given in the config file is different '
                'from that of the checkpoint.'
            )
        if (
            saved['optimizer'] != current['optimizer']
            or saved['lr_scheduler'] != current['lr_scheduler']
        ):
            raise RuntimeError(
                'Optimizer or lr_scheduler given in the config file is different '
                'from that of the checkpoint. Cannot resume optimizer and scheduler states.'
            )

        self.model.load_state_dict(checkpoint['state_dict'])
        self._load_optim_state_dict(checkpoint)
        if self.accelerator.scaler is not None and 'scaler' in checkpoint:
            self.accelerator.scaler.load_state_dict(checkpoint['scaler'])
        self.early_stopping.load_state_dict(checkpoint['early_stopping'])
        self.global_step = checkpoint['step']
        # An epoch has a different number of batches if the batch size or the number of processes
        # has changed: keep the position in the data. Old checkpoints have no 'batches_per_epoch'
        batches_per_epoch = len(self.train_loader)
        saved_batches_per_epoch = checkpoint.get('batches_per_epoch', batches_per_epoch)
        self._batches_seen = round(
            checkpoint['batches_seen'] * batches_per_epoch / saved_batches_per_epoch
        )
        logger.info(f'Resuming from optimizer step {self.global_step}')
        return checkpoint

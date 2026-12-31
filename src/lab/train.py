import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from lab.dataset.utils import get_dataloaders
from lab.training.trainer import Trainer
from lab.utils.distributed import get_accelerator
from lab.utils.init import set_random_seed, set_tf32, setup_saving_and_logging
from lab.utils.io import get_root
from lab.utils.optim import get_optimizers_and_schedulers


@hydra.main(
    version_base='1.3',
    config_path=str(get_root() / 'src/lab/configs'),
    config_name='train',
)
def main(config: DictConfig) -> None:
    """
    Train the model: instantiate everything from the config and run Trainer.

    Parameters
    ----------
    config : DictConfig
        Hydra experiment config.
    """
    set_random_seed(config.trainer.seed)
    set_tf32(config.trainer.use_tf32)
    # Waits for all processes, so the main one does not override the run directory while
    # Hydra still writes to it in the others
    accelerator = get_accelerator(
        device=config.trainer.device,
        seed=config.trainer.seed,
        mixed_precision=config.trainer.mixed_precision,
    )
    is_main_process = accelerator.is_main_process
    if is_main_process:
        logger = setup_saving_and_logging(config)
        project_config = OmegaConf.to_container(config, resolve=True)
        writer = instantiate(config.writer, project_config)
    else:
        logger = logging.getLogger('train')
        logging.getLogger().setLevel(logging.WARNING)  # do not repeat the logs of the main process
        writer = None

    logger.info(f'Config:\n{OmegaConf.to_yaml(config, resolve=True)}')
    device = str(accelerator.device)
    logger.info(
        f'Using device: {device}, processes: {accelerator.num_processes}, '
        f'mixed precision: {accelerator.mixed_precision}'
    )

    # The main process prepares the data on disk (if needed), then the others read it
    with accelerator.main_process_first():
        dataloaders, batch_transforms = get_dataloaders(config, device)

    model = instantiate(config.model).to(device)
    logger.info(f'Model:\n{model}')
    if not is_main_process:
        # The model is initialized in the same way everywhere, but dropout and augmentations
        # must differ between the processes
        set_random_seed(config.trainer.seed + accelerator.process_index)

    optimizers, lr_schedulers = get_optimizers_and_schedulers(
        optimizer_config=config.optimizer,
        lr_scheduler_config=config.lr_scheduler,
        model=model,
        total_steps=config.trainer.total_steps,
    )
    for name, optimizer in optimizers.items():
        logger.info(f'Optimizer ({name}):\n{optimizer}')
    for name, lr_scheduler in lr_schedulers.items():
        logger.info(f'LR Scheduler ({name}): {lr_scheduler}')

    # DDP for the model (the optimizers are created before it from the original parameter names)
    # and its own batches for each process ('batch_size' of the config is per process).
    # 'prepare' ignores dicts, so it is called for each item; lr_schedulers go after optimizers
    model = accelerator.prepare(model)
    dataloaders = {k: accelerator.prepare(v) for k, v in dataloaders.items()}
    optimizers = {k: accelerator.prepare(v) for k, v in optimizers.items()}
    lr_schedulers = {k: accelerator.prepare(v) for k, v in lr_schedulers.items()}

    criterion = instantiate(config.criterion).to(device)
    logger.info(f'Criterion: {criterion}')
    metrics = instantiate(config.metrics)
    logger.info(f'Metrics: {metrics}')

    trainer = Trainer(
        config=config,
        accelerator=accelerator,
        dataloaders=dataloaders,
        model=model,
        criterion=criterion,
        metrics=metrics,
        optimizers=optimizers,
        lr_schedulers=lr_schedulers,
        writer=writer,
        batch_transforms=batch_transforms,
    )
    trainer.train()
    accelerator.end_training()


if __name__ == '__main__':
    main()

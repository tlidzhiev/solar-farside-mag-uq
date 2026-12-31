from collections.abc import Callable, Mapping
from math import cos, pi

from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from lab.model.base import BaseModel

_SCHEDULER_NAMES = ('constant', 'constant_warmup', 'cosine', 'cosine_warmup')


def get_lr_scheduler(
    config: DictConfig,
    optimizer: Optimizer,
    total_steps: int,
) -> LRScheduler:
    """
    Get a learning rate scheduler from config.

    Supported schedulers:
        - 'constant':        constant LR.
        - 'constant_warmup': linear warmup, then constant LR.
        - 'cosine':          cosine decay from the initial LR to min_lr.
        - 'cosine_warmup':   linear warmup, then cosine decay to min_lr.

    Config fields (the 'lr_scheduler' section, or one sub-section of it per optimizer):
        name : str
            One of the names above.
        warmup_ratio : float | None, default None
            Fraction of total steps used for warmup, in [0, 1).
        warmup_steps : int | None, default None
            Number of warmup steps, in [0, total_steps).
            Exactly one of 'warmup_ratio' / 'warmup_steps' must be set
            for '*_warmup' schedulers (both are ignored by the others).
        warmup_start_lr : float, default 0.0
            LR at step 0 of the warmup, in [0, initial LR of every param group].
            Used only by '*_warmup' schedulers.
        min_lr : float, default 0.0
            Final LR of the cosine decay. Used only by 'cosine*' schedulers.

    Parameters
    ----------
    config : DictConfig
        LR scheduler config section (e.g. 'config.lr_scheduler').
    optimizer : Optimizer
        PyTorch optimizer.
    total_steps : int
        Total number of optimizer steps.

    Returns
    -------
    LRScheduler
        Learning rate scheduler.
    """
    scheduler_name = config.name

    if scheduler_name not in _SCHEDULER_NAMES:
        raise ValueError(
            f'Unknown LR scheduler: {scheduler_name}. Supported: {", ".join(_SCHEDULER_NAMES)}.'
        )

    if total_steps <= 0:
        raise ValueError('The number of training steps must be positive.')

    use_warmup = scheduler_name.endswith('_warmup')
    use_cosine = scheduler_name.startswith('cosine')

    # Warmup
    num_warmup_steps = 0
    warmup_start_lr = 0.0
    base_lrs = [float(param_group['lr']) for param_group in optimizer.param_groups]
    if use_warmup:
        warmup_ratio = config.get('warmup_ratio', None)
        warmup_steps = config.get('warmup_steps', None)

        if warmup_ratio is not None and warmup_steps is not None:
            raise ValueError('Specify only one of warmup_ratio or warmup_steps, not both.')
        if warmup_ratio is None and warmup_steps is None:
            raise ValueError(f"'{scheduler_name}' requires either warmup_ratio or warmup_steps.")

        if warmup_ratio is not None:
            warmup_ratio = float(warmup_ratio)
            if not 0.0 <= warmup_ratio < 1.0:
                raise ValueError('warmup_ratio must be in the range [0, 1).')
            num_warmup_steps = min(round(total_steps * warmup_ratio), total_steps - 1)
        else:
            num_warmup_steps = int(warmup_steps)
            if not 0 <= num_warmup_steps < total_steps:
                raise ValueError('warmup_steps must be in the range [0, total_steps).')

        warmup_start_lr = float(config.get('warmup_start_lr', 0.0))
        if warmup_start_lr < 0.0:
            raise ValueError('warmup_start_lr must be non-negative.')
        if any(warmup_start_lr > base_lr for base_lr in base_lrs):
            raise ValueError(
                'warmup_start_lr must not exceed the initial LR of any parameter group.'
            )

    # Cosine decay
    min_lr = 0.0
    if use_cosine:
        min_lr = float(config.get('min_lr', 0.0))
        if min_lr < 0.0:
            raise ValueError('min_lr must be non-negative.')
        if any(min_lr > base_lr for base_lr in base_lrs):
            raise ValueError('min_lr must not exceed the initial LR of any parameter group.')

    def make_lr_lambda(base_lr: float) -> Callable[[int], float]:
        min_lr_ratio = min_lr / base_lr if base_lr > 0.0 else 0.0
        start_lr_ratio = warmup_start_lr / base_lr if base_lr > 0.0 else 0.0

        def lr_lambda(current_step: int) -> float:
            if current_step < num_warmup_steps:
                warmup_progress = current_step / num_warmup_steps
                return start_lr_ratio + (1.0 - start_lr_ratio) * warmup_progress

            if not use_cosine:
                return 1.0

            progress = (current_step - num_warmup_steps) / max(1, total_steps - num_warmup_steps)
            progress = min(progress, 1.0)
            cosine_ratio = 0.5 * (1.0 + cos(pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_ratio

        return lr_lambda

    return LambdaLR(
        optimizer,
        lr_lambda=[make_lr_lambda(base_lr) for base_lr in base_lrs],
    )


def _build_optimizer_and_scheduler(
    optimizer_config: DictConfig,
    lr_scheduler_config: DictConfig,
    module: BaseModel,
    total_steps: int,
) -> tuple[Optimizer, LRScheduler]:
    # _convert_='all' turns lists (e.g. Adam betas) into plain lists, so the optimizer state
    # is saved without omegaconf objects (checkpoints are loaded with weights_only=True)
    optimizer = instantiate(optimizer_config, _partial_=True, _convert_='all')(
        module.get_param_groups()
    )
    lr_scheduler = get_lr_scheduler(lr_scheduler_config, optimizer, total_steps)
    return optimizer, lr_scheduler


def get_optimizers_and_schedulers(
    optimizer_config: DictConfig,
    lr_scheduler_config: DictConfig,
    model: BaseModel,
    total_steps: int,
) -> tuple[dict[str, Optimizer], dict[str, LRScheduler]]:
    """
    Get optimizers and LR schedulers for a single model or for each submodule of a
    multi-module model (e.g. 'generator' and 'discriminator' of a GAN).

    Supports two config layouts:
        - Single model: 'optimizer_config' has '_target_' at the top level and
          'lr_scheduler_config' has 'name' at the top level. Returns dicts keyed by 'model'.
        - Multi-module (e.g. GAN): 'optimizer_config' and 'lr_scheduler_config' have one
          sub-section per submodule name of 'model'.

    Parameters
    ----------
    optimizer_config : DictConfig
        Single optimizer config or mapping of submodule names to optimizer configs.
    lr_scheduler_config : DictConfig
        Single LR scheduler config or mapping of submodule names to LR scheduler configs.
    model : BaseModel
        Model (single module or container with named submodules, which are also 'BaseModel').
        The parameter groups are from its (or their) 'get_param_groups'.
    total_steps : int
        Total number of optimizer steps.

    Returns
    -------
    tuple[dict[str, Optimizer], dict[str, LRScheduler]]
        Optimizers and LR schedulers keyed by 'model' or by submodule name.
    """
    if '_target_' in optimizer_config:
        if 'name' not in lr_scheduler_config:
            raise ValueError("Single-model lr_scheduler config must specify 'name'.")
        if isinstance(total_steps, Mapping):
            if set(total_steps) != {'model'}:
                raise ValueError(
                    "Single-model total_steps must be an int or {'model': int}, "
                    f'got {dict(total_steps)}.'
                )
            steps = total_steps['model']
        else:
            steps = total_steps

        optimizer, lr_scheduler = _build_optimizer_and_scheduler(
            optimizer_config, lr_scheduler_config, model, steps
        )
        return {'model': optimizer}, {'model': lr_scheduler}

    if not optimizer_config:
        raise ValueError('optimizer config must not be empty.')

    if isinstance(total_steps, Mapping):
        steps_by_name = {str(k): v for k, v in total_steps.items()}
    else:
        steps_by_name = {str(k): total_steps for k in optimizer_config}

    opt_keys = {str(k) for k in optimizer_config}
    sched_keys = {str(k) for k in lr_scheduler_config}
    if opt_keys != sched_keys or opt_keys != steps_by_name.keys():
        raise ValueError(
            'optimizer, lr_scheduler and total_steps must have the same names, got '
            f'{list(optimizer_config)}, {list(lr_scheduler_config)} and {list(steps_by_name)}.'
        )

    optimizers: dict[str, Optimizer] = {}
    lr_schedulers: dict[str, LRScheduler] = {}
    for key, sub_opt_config in optimizer_config.items():
        name = str(key)
        sub_lr_config = lr_scheduler_config[name]
        if not isinstance(sub_opt_config, Mapping) or '_target_' not in sub_opt_config:
            raise ValueError(
                f"Optimizer config for '{name}' must be a mapping with '_target_', "
                f'got {sub_opt_config!r}.'
            )
        if not isinstance(sub_lr_config, Mapping) or 'name' not in sub_lr_config:
            raise ValueError(
                f"LR scheduler config for '{name}' must be a mapping with 'name', "
                f'got {sub_lr_config!r}.'
            )
        if not hasattr(model, name):
            raise ValueError(f"Model {type(model).__name__} has no submodule '{name}'.")
        submodule = getattr(model, name)
        if not isinstance(submodule, BaseModel):
            raise TypeError(
                f"Submodule '{name}' of {type(model).__name__} must be a BaseModel, "
                f'got {type(submodule).__name__}.'
            )

        optimizers[name], lr_schedulers[name] = _build_optimizer_and_scheduler(
            sub_opt_config,
            sub_lr_config,
            submodule,
            steps_by_name[name],
        )
    return optimizers, lr_schedulers

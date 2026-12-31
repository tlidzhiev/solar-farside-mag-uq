import os

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DistributedType

from .amp import get_amp_dtype


def get_accelerator(device: str, seed: int, mixed_precision: str = 'no') -> Accelerator:
    """
    Create the Accelerator: a single process by default, or one process per GPU (DDP) if the
    script is started by 'accelerate launch --multi_gpu' or 'torchrun'.

    Mixed precision, gradient accumulation and compilation are set in the Hydra config, so the
    corresponding options of 'accelerate launch' have no effect.

    Parameters
    ----------
    device : str
        Device name or 'auto' (CUDA if available). With several processes each one takes its
        own GPU, so the name must have no index.
    seed : int
        Seed of the order of the train samples, the same for all processes.
    mixed_precision : {'no', 'bf16', 'fp16'}, optional
        Mixed precision mode; 'fp16' also enables the loss scaling.

    Returns
    -------
    Accelerator
        Accelerator with the device of the current process in 'accelerator.device'.

    Raises
    ------
    ValueError
        If the device, the mixed precision mode or the type of the distributed training is not
        supported.
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    get_amp_dtype(mixed_precision)  # validates the mode
    if mixed_precision == 'fp16' and device == 'cpu':
        # Accelerate would silently train in fp32
        raise ValueError("mixed_precision='fp16' is not supported on CPU, use 'bf16' or 'no'.")

    is_distributed = 'LOCAL_RANK' in os.environ
    if is_distributed and device not in ('cuda', 'cpu'):
        raise ValueError(
            f"The device must be 'auto', 'cuda' or 'cpu' in distributed training, got {device!r}."
        )
    if not is_distributed or device == 'cpu':
        # Otherwise Accelerate chooses the device itself: it ignores e.g. 'cuda:1' and names the
        # CPU 'cpu:0', which 'torch.load' does not accept
        os.environ['ACCELERATE_TORCH_DEVICE'] = device

    accelerator = Accelerator(
        cpu=device == 'cpu',
        # Always explicit: None would take the value of 'accelerate launch' or 'accelerate config'
        mixed_precision=mixed_precision,
        # 'prepare_batch' moves only 'device_tensors' of the batch to the device
        device_placement=False,
        # Otherwise lr_schedulers are stepped 'num_processes' times per optimizer step
        step_scheduler_with_optimizer=False,
        dataloader_config=DataLoaderConfiguration(
            # Do not repeat samples to equalize the processes: it would distort the eval metrics
            even_batches=False,
            # Shuffle by the seed and the epoch only, so resuming continues the same order
            use_seedable_sampler=True,
            data_seed=seed,
        ),
    )
    supported = (DistributedType.NO, DistributedType.MULTI_GPU, DistributedType.MULTI_CPU)
    if accelerator.distributed_type not in supported:
        raise ValueError(
            f'Only DDP is supported, got distributed_type={accelerator.distributed_type}.'
        )
    return accelerator

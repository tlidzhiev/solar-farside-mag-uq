import torch

_AMP_DTYPES: dict[str, torch.dtype | None] = {
    'no': None,
    'bf16': torch.bfloat16,
    'fp16': torch.float16,
}


def get_amp_dtype(mixed_precision: str) -> torch.dtype | None:
    """
    Get the autocast dtype by the name of the mixed precision mode (None without AMP).

    Raises
    ------
    ValueError
        If the mode is not 'no', 'bf16' or 'fp16'.
    """
    if mixed_precision not in _AMP_DTYPES:
        raise ValueError(
            f'mixed_precision must be one of {list(_AMP_DTYPES)}, got {mixed_precision!r} '
            '(quote "no" in yaml: without quotes it may be read as False).'
        )
    return _AMP_DTYPES[mixed_precision]

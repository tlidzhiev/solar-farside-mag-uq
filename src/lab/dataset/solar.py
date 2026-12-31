import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict, load_dataset, load_from_disk
from torch.utils.data import Dataset

from lab.utils.io import get_root

logger = logging.getLogger(__name__)


class SolarMagnetogramDataset(Dataset):
    REPO: ClassVar[str] = 'tlidzhiev/solar-farside-magnetograms'

    def __init__(
        self,
        name: str = 'sdo_512',
        split: Literal['train', 'validation', 'test'] = 'train',
        local_path: Path | str | None = None,
        columns: list[str] | tuple[str, ...] | None = None,
        leak_free_only: bool = False,
        limit: int | None = None,
        shuffle_index: bool = False,
        instance_transforms: dict[str, Callable] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        name : str
            Dataset configuration, e.g. 'sdo_512' or 'stereo_512'.
        split : {'train', 'validation', 'test'}
            Dataset split.
        local_path : Path or str or None
            Directory the configuration was saved to with 'save_to_disk', absolute or relative
            to the project root. If None, the dataset is loaded from the Hub.
        columns : list[str] or tuple[str, ...] or None
            Columns to read and return, e.g. ['euv', 'mag', 'valid']. If None, all of them.
        leak_free_only : bool
            Keep only the rows with 'leak_free'. For the test split: the flag is not meant for
            the training rows.
        limit : int or None
            Limit the number of samples.
        shuffle_index : bool, optional
            Whether to shuffle the index.
        instance_transforms : dict[str, Callable] or None, optional
            Instance transforms to apply.
        """
        if local_path is None:
            logger.info(f'Loading {name} ({split}) from the Hugging Face Hub: {self.REPO}...')
            data = load_dataset(path=self.REPO, name=name, split=split)
            assert isinstance(data, HFDataset)
        else:
            data = self._load_local(get_root() / local_path, name, split)

        available = data.column_names
        columns = available if columns is None else list(columns)
        if unknown := set(columns) - set(available):
            raise ValueError(f'Unknown columns {sorted(unknown)}. Available: {available}.')

        if leak_free_only:
            flags = np.asarray(data.with_format('numpy')['leak_free'][:], dtype=bool)
            data = data.select(np.flatnonzero(flags))
        if limit is not None and limit < len(data):
            data = data.select(np.linspace(0, len(data) - 1, limit).round().astype(int))
        if len(data) == 0:
            raise ValueError(f'No rows left in {name} ({split}).')
        logger.info(f'Loaded {len(data)} rows of {name} ({split}).')

        if shuffle_index:
            data = data.shuffle(seed=42)

        self._data = data.select_columns(columns).with_format('numpy')
        self.instance_transforms = instance_transforms

    def _load_local(self, path: Path, name: str, split: str) -> HFDataset:
        """
        Load a split of a 'DatasetDict' saved with 'save_to_disk'.
        """
        if not path.exists():
            raise FileNotFoundError(
                f"No dataset in '{path}'. Save it there with "
                f"load_dataset('{self.REPO}', name='{name}').save_to_disk('{path}'), "
                'or set local_path to None to load it from the Hub.'
            )
        logger.info(f'Loading {name} ({split}) from {path}...')
        data = load_from_disk(str(path))
        if not isinstance(data, DatasetDict) or split not in data:
            found = list(data) if isinstance(data, DatasetDict) else 'a single split'
            raise ValueError(f"'{path}' must have the split '{split}', found {found}.")
        saved_name = data[split].info.config_name
        if saved_name is not None and saved_name != name:
            raise ValueError(f"'{path}' has the configuration '{saved_name}', not '{name}'.")
        return data[split]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """
        Load an element, preprocess it, and combine it into a dict.
        """
        sample: dict[str, Any] = {
            key: self._convert(value) for key, value in self._data[index].items()
        }

        if 'mag' in sample:
            sample['mag'] = sample['mag'][None]
        if 'valid' in sample:
            sample['valid'] = sample['valid'][None].bool()

        if self.instance_transforms is not None:
            for name, transform in self.instance_transforms.items():
                if name in sample:
                    sample[name] = transform(sample[name])
        return sample

    @staticmethod
    def _convert(value: Any) -> torch.Tensor | str:
        """
        Convert a value to a tensor (float32 for all floats), or to a string if not numeric.
        """
        array = np.asarray(value)
        if array.dtype.kind == 'M':
            return str(np.datetime_as_string(array, unit='s'))
        if array.dtype.kind == 'f':
            return torch.from_numpy(array.astype(np.float32))  # copies, so it is writable
        if array.dtype.kind in 'iub':
            return torch.from_numpy(array.copy())
        return str(value)

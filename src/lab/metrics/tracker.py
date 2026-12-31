from collections.abc import Iterator

import torch
from accelerate import Accelerator


class MetricTracker:
    """
    Aggregates metrics from many batches as running averages.
    """

    def __init__(self, *keys: str, accelerator: Accelerator | None = None) -> None:
        """
        Create a tracker for the metric names (including loss names).

        With 'accelerator', 'result' averages the metrics over all processes.
        """
        self._accelerator = accelerator
        # Totals and counts may be 0-dim tensors, so a device is synced only when a result is read
        self._totals: dict[str, float | torch.Tensor] = dict.fromkeys(keys, 0.0)
        self._counts: dict[str, int | torch.Tensor] = dict.fromkeys(keys, 0)

    def reset(self) -> None:
        """
        Reset all metrics.
        """
        for key in self._totals:
            self._totals[key] = 0.0
            self._counts[key] = 0

    def update(self, key: str, value: float | torch.Tensor, n: int | torch.Tensor = 1) -> None:
        """
        Add a batch value to the running average of the metric, weighted by 'n'.

        Tensors are accumulated on their device without a host sync; 'value' must be detached.
        'n' may be a 0-dim tensor, e.g. the number of unmasked elements ('mask.sum()').
        """
        self._totals[key] += value * n
        self._counts[key] += n

    def __getitem__(self, key: str) -> float:
        """
        Return the average of the metric in this process (0.0 if it was never updated).
        """
        count = self._counts[key]
        return float(self._totals[key] / count) if count > 0 else 0.0

    def result(self) -> dict[str, float]:
        """
        Return the average of each metric.

        In distributed training the averages are over all processes, so it must be called on
        every process, not only on the main one.
        """
        if self._accelerator is not None and self._accelerator.num_processes > 1:
            return self._global_result(self._accelerator)
        return {key: self[key] for key in self._totals}

    def _global_result(self, accelerator: Accelerator) -> dict[str, float]:
        """
        Return the average of each metric over all processes, using a single reduction.
        """
        stats = torch.stack(
            [
                torch.as_tensor(value, dtype=torch.float64, device=accelerator.device)
                for value in (*self._totals.values(), *self._counts.values())
            ]
        )
        totals, counts = accelerator.reduce(stats, reduction='sum').chunk(2)
        averages = torch.where(counts > 0, totals / counts, 0.0).tolist()
        return dict(zip(self._totals, averages, strict=True))

    def __iter__(self) -> Iterator[str]:
        """
        Iterate over tracked metric names.
        """
        return iter(self._totals)

    def keys(self) -> list[str]:
        """
        Return all metric names.
        """
        return list(self._totals)

from typing import Any

from torch import nn


class BaseModel(nn.Module):
    """
    Base class for all models.
    """

    def get_param_groups(self) -> list[dict[str, Any]]:
        """
        Trainable parameters as optimizer groups. The options of a group (e.g. 'weight_decay' or
        'lr') override those of the optimizer config. Override to set them for a model.

        By default the biases and the scales of the normalization layers (all the parameters with
        less than 2 dimensions) have no weight decay.
        """
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {'params': [p for p in params if p.ndim >= 2]},
            {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0},
        ]
        return [group for group in groups if group['params']]

    def __str__(self) -> str:
        """
        Model prints with the number of parameters.
        """

        def format_number(num: int) -> str:
            if abs(num) >= 1_000_000:
                return f'{num / 1_000_000:.2f}M'
            elif abs(num) >= 1_000:
                return f'{num / 1_000:.2f}K'
            else:
                return str(num)

        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum([p.numel() for p in self.parameters() if p.requires_grad])

        result_info = super().__str__()
        result_info += f'\nAll parameters: {format_number(all_parameters)}'
        result_info += f'\nTrainable parameters: {format_number(trainable_parameters)}'
        return result_info

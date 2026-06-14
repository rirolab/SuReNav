"""AdamW optimizer + cosine-with-warmup scheduler."""

import math
from dataclasses import dataclass
from typing import Iterator

import torch.optim as optim
from torch.nn import Parameter
from torch.optim import AdamW, Optimizer
from torch_geometric.graphgym.optim import SchedulerConfig
import torch_geometric.graphgym.register as register


@dataclass
class ExtendedSchedulerConfig(SchedulerConfig):
    reduce_factor: float = 0.5
    schedule_patience: int = 15
    min_lr: float = 1e-6
    num_warmup_epochs: int = 10
    train_mode: str = 'custom'
    eval_period: int = 1


@register.register_optimizer('adamW')
def adamW_optimizer(params: Iterator[Parameter], base_lr: float,
                    weight_decay: float) -> AdamW:
    return AdamW(params, lr=base_lr, weight_decay=weight_decay)


@register.register_scheduler('cosine_with_warmup')
def cosine_with_warmup_scheduler(optimizer: Optimizer,
                                 num_warmup_epochs: int, max_epoch: int):
    return _cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_epochs,
        num_training_steps=max_epoch,
    )


def _cosine_schedule_with_warmup(optimizer: Optimizer, num_warmup_steps: int,
                                 num_training_steps: int,
                                 num_cycles: float = 0.5,
                                 last_epoch: int = -1):
    """Linear warm-up then half-cosine decay to 0. Mirrors HuggingFace."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return max(1e-6, float(current_step) / float(max(1, num_warmup_steps)))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps))
        return max(0.0,
                   0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)

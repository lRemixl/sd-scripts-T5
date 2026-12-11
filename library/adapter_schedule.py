from typing import Sequence
from torch.optim import Optimizer
import math
import torch

class AdapterHealingLRScheduler:

    def __init__(self, base_scheduler, optimizer: Optimizer, adapter_group_indices: Sequence[int], warmup_steps: int, decay_steps: int, min_lr_ratio: float, decay_type: str):
        self.base_scheduler = base_scheduler
        self.optimizer = optimizer
        self.adapter_group_indices = list(adapter_group_indices)
        self.warmup_steps = max(0, int(warmup_steps))
        self.decay_steps = max(0, int(decay_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        if not math.isfinite(self.min_lr_ratio) or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Adapter healing minimum LR ratio must be in [0, 1]")
        self.decay_type = decay_type
        self._last_lr = [group['lr'] for group in self.optimizer.param_groups]
        self._apply_adapter_lrs()

    def _adapter_lr_factor(self, current_step: int) -> float:
        current_step = max(0, int(current_step))
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            return float(current_step) / float(self.warmup_steps)
        decay_step = current_step - self.warmup_steps
        if self.decay_steps <= 0 or decay_step >= self.decay_steps:
            return self.min_lr_ratio
        progress = float(decay_step) / float(self.decay_steps)
        if self.decay_type == 'cosine':
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - progress)

    def _apply_adapter_lrs(self):
        current_step = getattr(self.base_scheduler, 'last_epoch', 0)
        factor = self._adapter_lr_factor(current_step)
        for group_index in self.adapter_group_indices:
            group = self.optimizer.param_groups[group_index]
            group['lr'] = group['initial_lr'] * factor
        self._last_lr = [group['lr'] for group in self.optimizer.param_groups]

    def step(self, *args, **kwargs):
        result = self.base_scheduler.step(*args, **kwargs)
        self._apply_adapter_lrs()
        return result

    def get_last_lr(self):
        return self._last_lr

    def state_dict(self):
        return {'base_scheduler': self.base_scheduler.state_dict(), 'adapter_group_indices': self.adapter_group_indices, 'warmup_steps': self.warmup_steps, 'decay_steps': self.decay_steps, 'min_lr_ratio': self.min_lr_ratio, 'decay_type': self.decay_type}

    def load_state_dict(self, state_dict):
        base_state = state_dict.get('base_scheduler', state_dict)
        self.base_scheduler.load_state_dict(base_state)
        self.adapter_group_indices = state_dict.get('adapter_group_indices', self.adapter_group_indices)
        self.warmup_steps = state_dict.get('warmup_steps', self.warmup_steps)
        self.decay_steps = state_dict.get('decay_steps', self.decay_steps)
        self.min_lr_ratio = state_dict.get('min_lr_ratio', self.min_lr_ratio)
        self.decay_type = state_dict.get('decay_type', self.decay_type)
        self._apply_adapter_lrs()

    def __getattr__(self, name):
        return getattr(self.base_scheduler, name)

"""Training-only interventions for the V5 optical co-design experiments."""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class V5Config:
    decay_start: float = 0.2
    decay_end: float = 0.7
    kd_decay_start: float = 0.7
    kd_decay_end: float = 0.9
    local_channels: int = 16
    local_input_gain: float = 100.0
    local_weight: Optional[float] = None
    local_grad_ratio: float = 0.075
    calibration_interval: int = 500
    max_local_weight: float = 1.0

    def __post_init__(self):
        if not 0 <= self.decay_start < self.decay_end <= 1:
            raise ValueError("V5 requires 0 <= decay_start < decay_end <= 1.")
        if not 0 <= self.kd_decay_start < self.kd_decay_end <= 1:
            raise ValueError("V5_4 requires 0 <= kd_decay_start < kd_decay_end <= 1.")
        for key in ("local_channels", "calibration_interval"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"V5 {key} must be a positive integer.")
        for key in ("local_input_gain", "local_grad_ratio", "max_local_weight", "local_weight"):
            value = getattr(self, key)
            if key == "local_weight" and value is None:
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"V5 {key} must be positive and finite.")

    def teacher_scale(self, step, total):
        return _linear_decay(step / total, self.decay_start, self.decay_end)

    def kd_scale(self, step, total):
        return _linear_decay(step / total, self.kd_decay_start, self.kd_decay_end)


def _linear_decay(progress, start, end):
    if progress <= start:
        return 1.0
    if progress >= end:
        return 0.0
    return (end - progress) / (end - start)


def v5_config(cfg):
    return V5Config(**getattr(cfg, "V5_CONFIG", {}))


def v5_checkpoint_config(cfg, mode):
    # Keep the original V5_1–3 checkpoint format, including for a V5_1 branch.
    options = vars(v5_config(cfg)).copy()
    if mode != "teacher_student_v5_4":
        del options["kd_decay_start"], options["kd_decay_end"]
    return options


def scale_teacher_gradient(field, alpha):
    """Preserve the field and teacher weight gradients, scale only the upstream derivative."""
    if alpha == 1:
        return field
    return field.detach() + alpha * (field - field.detach())


class LocalSupervision(nn.Module):
    """Intensity-only 7x7 readout. No global pooling or image-wise normalization."""

    def __init__(self, options):
        super().__init__()
        self.options = options
        c = options.local_channels
        self.readout = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, 1, 3, padding=1),
        )
        # Checkpoint the calibrated coefficient between updates, including on resume.
        self.register_buffer("weight", torch.tensor(float(options.local_weight or 0.0)))
        self.last_calibration = None

    def calibrate(self, main, local, encoder):
        # autograd.grad leaves accumulated .grad intact. Only the ordinary backward
        # updates parameters. Combine per-rank gradients before measuring norms.
        params = tuple(p for p in encoder.parameters() if p.requires_grad)
        vectors = []
        for loss in (main, local):
            grads = torch.autograd.grad(loss, params, retain_graph=True)
            vectors.append(torch.cat([g.detach().flatten() for g in grads]))
        gradients = torch.stack(vectors)
        if dist.is_initialized():
            dist.all_reduce(gradients)
        student_norm, local_norm = gradients.norm(dim=1)
        ratio = self.options.local_grad_ratio * student_norm / local_norm.clamp_min(1e-12)
        self.weight.copy_(ratio.clamp(max=self.options.max_local_weight))

    def forward(self, energy, student, target, encoder, step):
        prediction = self.readout(energy * self.options.local_input_gain)
        local = F.mse_loss(prediction, target)
        if (self.options.local_weight is None and torch.is_grad_enabled()
                and step % self.options.calibration_interval == 0 and self.last_calibration != step):
            self.calibrate(F.mse_loss(student, target), local, encoder)
            self.last_calibration = step
        return local, self.weight.clone()

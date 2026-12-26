"""Patch interactions for V2 intensity correction and V3 late feature fusion."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PatchConfig:
    grid: int = 10
    patch_size: int = 10
    dim: int = 32
    center_strength: float = 1.0
    center_sigma: float = 0.45
    local_sigma: float = 1.5
    global_mix: float = 0.5
    temperature: float = 0.5

    def __post_init__(self):
        for key in ("grid", "patch_size", "dim"):
            value = getattr(self, key)
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"Interaction {key} must be an integer >= 2.")
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Interaction settings must be finite.")
        if self.center_sigma <= 0 or self.local_sigma <= 0 or self.temperature < 0.05:
            raise ValueError("Use positive spatial sigmas and temperature >= 0.05.")
        if not 0 <= self.global_mix <= 1 or self.center_strength < 0:
            raise ValueError("Use global_mix in [0, 1] and nonnegative center strength.")


@dataclass(frozen=True)
class InteractionConfig(PatchConfig):
    residual_scale: float = 0.25
    relation_weight: float = 0.01
    stage_relation_weight: float = 0.005

    def __post_init__(self):
        super().__post_init__()
        if min(self.residual_scale, self.relation_weight, self.stage_relation_weight) < 0:
            raise ValueError("Use nonnegative V2 residual and loss weights.")


def interaction_config(cfg):
    # Server configs created before v2 only need the new mode name.
    return InteractionConfig(**getattr(cfg, "V2_CONFIG", {}))


def v3_config(cfg):
    return PatchConfig(**getattr(cfg, "V3_CONFIG", {}))


def spatial_prior(options):
    """Symmetric edge weights in sensor coordinates. No dataset or checkpoint statistics."""
    g = options.grid
    xy = torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij"), -1)
    xy = xy.reshape(-1, 2).float()
    radius2 = ((xy + 0.5) * (2 / g) - 1).square().sum(-1)
    center = 1 + options.center_strength * torch.exp(-radius2 / (2 * options.center_sigma**2))
    dist2 = (xy[:, None] - xy[None, :]).square().sum(-1)
    off_diag = 1 - torch.eye(g * g)
    # Normalize both kernels before mixing so global_mix controls total mass.
    local = torch.exp((1 - dist2).clamp_max(0) / (2 * options.local_sigma**2)) * off_diag
    prior = (1 - options.global_mix) * local / local.sum() + options.global_mix * off_diag / off_diag.sum()
    prior = prior * center[:, None] * center[None, :]
    return prior / prior.sum()


class PatchInteraction(nn.Module):
    """Learn signed patch affinities and use them to modulate within-patch detail."""
    def __init__(self, options):
        super().__init__()
        self.options = options
        self.register_buffer("prior", spatial_prior(options), persistent=False)
        area, dim = options.patch_size ** 2, options.dim
        self.embed = nn.Sequential(nn.Linear(area, dim), nn.LayerNorm(dim), nn.GELU())
        self.query = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim)

    def patches(self, x):
        # Keep pixel offsets within a patch. No padding from the decoder enters the grid.
        g, k = self.options.grid, self.options.patch_size
        if x.shape[-2:] != (g * k, g * k):
            x = F.interpolate(x, size=(g * k, g * k), mode="bilinear", align_corners=False)
        return F.pixel_unshuffle(x, k).flatten(2).transpose(1, 2).reshape(x.size(0), g*g, x.size(1), k*k)

    @staticmethod
    def correlation(tokens):
        unit = F.normalize(tokens.float(), dim=-1, eps=1e-6)
        return unit @ unit.transpose(1, 2)

    def interact(self, energy):
        if energy.ndim != 4 or energy.shape[1] != 1:
            raise ValueError("Latent interaction expects [B, 1, H, W] camera intensity.")
        # Always form tokens from the unpadded sensor image, never from decoder padding.
        scale = (energy.float().square().mean((2, 3), keepdim=True) + 1e-12).sqrt()
        patches = self.patches(energy / scale).squeeze(2)
        tokens = self.embed(patches - patches.mean(-1, keepdim=True))
        relation = self.correlation(self.query(tokens))
        weights = self.prior * torch.exp(relation / self.options.temperature)
        weights = weights / weights.sum(-1, keepdim=True)
        values = self.value(tokens)
        return values * (weights @ values), relation, scale

    def to_sensor(self, response, size):
        opt = self.options
        grid = response.transpose(1, 2).reshape(response.size(0), -1, opt.grid, opt.grid)
        result = F.pixel_shuffle(grid, opt.patch_size)
        if result.shape[-2:] != size:
            result = F.interpolate(result, size=size, mode="bilinear", align_corners=False)
        return result


class LatentInteraction(PatchInteraction):
    """V2: predict a scalar intensity residual and supervise the patch relations."""
    def __init__(self, options):
        super().__init__(options)
        self.readout = nn.Linear(options.dim, options.patch_size ** 2, bias=False)
        nn.init.zeros_(self.readout.weight)

    @torch.no_grad()
    def field_target(self, field):
        # Real part of the normalized complex inner product after patch-mean removal.
        # Invariant to a common phase rotation. No wrapped-angle subtraction.
        z = self.patches(torch.cat((field.real, field.imag), dim=1))
        return self.correlation((z - z.mean(-1, keepdim=True)).flatten(2))

    def relation_loss(self, relation, target):
        error = relation - target.detach()
        return (self.prior * error.square()).sum((1, 2)).mean()

    def stage_graph(self, features, sensor_size, padded_size):
        # Exclude the center padding introduced by each backbone, scaled to this stage.
        h, w = features.shape[-2:]
        # Round both margins equally so a 7x7 bottleneck does not shift by half a cell.
        y, x = [round(n * (p - s) / (2 * p)) for n, s, p in zip((h, w), sensor_size, padded_size)]
        valid = features[..., y:h-y, x:w-x]
        grid = self.options.grid
        if min(valid.shape[-2:]) < grid:
            pooled = F.interpolate(valid, (grid, grid), mode="bilinear", align_corners=False)
        else:
            pooled = F.adaptive_avg_pool2d(valid, (grid, grid))
        tokens = pooled.flatten(2).transpose(1, 2).float()
        # Suppress spatially constant channel biases before comparing patch directions.
        return self.correlation(tokens - tokens.mean(dim=1, keepdim=True))

    def stage_loss(self, student, teacher, sensor_size):
        # Compare graphs before 1x1 projection. Their sizes do not depend on channel count.
        if not student or student.keys() != teacher.keys():
            raise RuntimeError("Missing matched stages for spatial relation distillation.")
        s_size = next(iter(student.values())).shape[-2:]
        t_size = next(iter(teacher.values())).shape[-2:]
        losses = []
        for name, feature in student.items():
            prediction = self.stage_graph(feature, sensor_size, s_size)
            target = self.stage_graph(teacher[name].detach(), sensor_size, t_size)
            losses.append(self.relation_loss(prediction, target))
        return torch.stack(losses).mean()

    def forward(self, energy):
        context, relation, scale = self.interact(energy)
        response = self.readout(context).tanh()
        response = response - response.mean(-1, keepdim=True)
        residual = self.to_sensor(response, energy.shape[-2:])
        return energy + self.options.residual_scale * scale * residual, relation


class InteractionStudent(nn.Module):
    """A camera measurement can be passed directly to the wrapped decoder."""
    def __init__(self, decoder, options):
        super().__init__()
        self.decoder = decoder
        self.interaction = LatentInteraction(options)

    def forward(self, energy, *, return_relation=False):
        if not return_relation and not self.interaction.options.residual_scale:
            return self.decoder(energy)
        adapted, relation = self.interaction(energy)
        output = self.decoder(adapted)
        return (output, relation) if return_relation else output


class FeatureInteraction(PatchInteraction):
    """V3: project each patch directly to the last decoder's feature channels."""
    def __init__(self, options, channels):
        super().__init__(options)
        # Only the gate starts at zero. A zero readout too would block both gradients.
        self.readout = nn.Linear(options.dim, channels * options.patch_size ** 2, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, energy):
        context, _, _ = self.interact(energy)
        features = self.to_sensor(self.readout(context).tanh(), energy.shape[-2:])
        return self.gamma * features


class LateFusionStudent(nn.Module):
    """Keep the original intensity in both NAFNet's input and its global skip."""
    def __init__(self, decoder, options):
        super().__init__()
        self.decoder = decoder
        self.interaction = FeatureInteraction(options, decoder.backbone.ending.in_channels)

    def forward(self, energy):
        return self.decoder(energy, ending_residual=self.interaction(energy))

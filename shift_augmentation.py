"""V6_1 object-space shifts and matched validation before optical propagation."""
import torch
import torch.distributed as dist

from model.model_factory import shift_tensor_zero_fill
from shared_training_utils import psnr


AXES = ((0, 1), (0, -1), (1, 0), (-1, 0))
SHIFT_KEYS = ("shift/clean_PSNR", "shift/1px_PSNR", "shift/2px_PSNR",
              "shift/right1_PSNR", "shift/right1_follow_pct")


def check_shift_settings(options):
    if not 0 <= options["shift_probability"] <= 1:
        raise ValueError("shift_probability must be in [0, 1].")
    for key, minimum in (("shift_val_interval", 0), ("shift_val_samples", 1),
                         ("shift_val_seed", 0), ("shift_val_batch_size", 1)):
        if type(options[key]) is not int or options[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")


def shift_generator(device, seed, start_step):
    # Checkpoints are taken at epoch boundaries. Keep the loader RNG unchanged.
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    return torch.Generator(device=device).manual_seed((seed or 0) + start_step * world + rank)


def random_shift(images, probability, generator):
    """Select one of five integer translations independently for each image."""
    if probability == 0:
        return images
    n = images.shape[0]
    move = torch.rand(n, device=images.device, generator=generator) < probability
    direction = torch.randint(1, 5, (n,), device=images.device, generator=generator)
    views = torch.stack([images] + [shift_tensor_zero_fill(images, *axis) for axis in AXES])
    return views[direction * move, torch.arange(n, device=images.device)]


def validation_subset(dataset, samples, seed):
    """Match the pilot's seeded order. Both radii must retain all foreground."""
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
    images = []
    for index in order.tolist():
        image = dataset[index][0]
        if image.sum() == image[..., 2:-2, 2:-2].sum():
            images.append(image)
            if len(images) == samples:
                return torch.stack(images)
    raise ValueError(f"Only {len(images)} validation images have clear 2 px margins. "
                     f"Reduce shift_val_samples from {samples} or set shift_val_interval=0.")


@torch.no_grad()
def validate_shifts(model, subset, batch_size, device):
    """Pool squared errors over images, pixels and directions before converting to dB."""
    model.eval()
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    pixels = subset.numel()
    starts = range(0, len(subset), batch_size)
    if dist.is_initialized():
        # Preserve the pilot's batch composition even when the world size changes.
        starts = starts[dist.get_rank()::dist.get_world_size()]
    for start in starts:
        images = subset[start:start + batch_size].to(device)
        for radius in (0, 1, 2):
            for dy, dx in (AXES if radius else [(0, 0)]):
                target = shift_tensor_zero_fill(images, radius * dy, radius * dx) if radius else images
                prediction = model(target)["output"]
                error = (prediction - target).square().sum()
                totals[radius] += error
                if radius == 1 and dx == 1:
                    totals[3] += error
                    changed = images != target
                    follows = (prediction > 0.5) == (target > 0.5)
                    totals[4] += (changed & follows).sum()
                    totals[5] += changed.sum()
    if dist.is_initialized():
        dist.all_reduce(totals)
    clean, one, two, right, followed, changed = totals.tolist()
    return dict(zip(SHIFT_KEYS, (
        psnr(clean / pixels), psnr(one / (4 * pixels)), psnr(two / (4 * pixels)),
        psnr(right / pixels), 100 * followed / changed if changed else None,
    )))

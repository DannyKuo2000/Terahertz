"""Trace short, single-device standard runs without saving weights or experiment logs."""
import argparse
import csv
import math
import os
import sys
from contextlib import ExitStack, nullcontext

import numpy as np
import torch

from checkpoints import resume
from dataset import get_dataloaders
from experiment import load_config
from loss import build_criterion
from model.model_factory import build_model
from train import build_scheduler, train_epoch


def grad_norm(module):
    norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    if not norms:
        return next(module.parameters()).new_tensor(float("nan"))
    return torch.stack(norms).norm()


def trace(cfg, steps, seed, stream):
    settings = cfg.TRAINING_CONFIG
    if cfg.MODEL_CONFIG["training_mode"] != "standard" or settings.get("use_shift_consistency"):
        raise ValueError("Use standard mode with use_shift_consistency=False for this comparison.")
    if settings["optimizer"] != "AdamW" or settings.get("grad_accum_steps", 1) != 1:
        raise ValueError("This diagnostic requires AdamW and one batch per optimizer step.")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Run the diagnostic in one process.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(seed)  # MaterialLayer initializes phase with NumPy.
    torch.manual_seed(seed)
    model = build_model(cfg).to(device)
    if model.encoder is None or model.decoder is None:
        raise ValueError("The diagnostic needs both the ONN and decoder.")
    criterion = build_criterion(cfg)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=settings["learning_rate"], **settings["optimizer_params"])
    scheduler = build_scheduler(optimizer, settings)
    loader, _, _ = get_dataloaders(cfg.DATASET_CONFIG, settings["global_batch_size"],
                                   settings["num_workers"], distributed=False)
    step = 0
    if settings.get("resume_training"):
        _, step, _ = resume(cfg, model, optimizer, scheduler)
        if settings.get("reset_scheduler_on_resume"):
            scheduler = build_scheduler(optimizer, settings)

    # Read detached metrics from the real training loop before each update.
    metrics = {}
    writer = csv.writer(stream)
    peak_loss = 0.0
    start = step

    @torch.no_grad()
    def decoder_input(module, inputs):
        latent = inputs[0]
        metrics.update(onn_mean=latent.mean(), onn_abs_max=latent.abs().amax())

    @torch.no_grad()
    def stages(module, inputs, outputs):
        # Upstream MPRNet returns padded stage 3, 2, 1 predictions, in that order.
        if isinstance(outputs, list):
            for i, image in enumerate(reversed(outputs), 1):
                metrics[f"stage{i}_abs_max"] = image.abs().amax()

    @torch.no_grad()
    def reconstruction(module, inputs, loss):
        pred, target = inputs
        metrics.update(pred_min=pred.amin(), pred_max=pred.amax(), loss=loss.detach(),
                       l1=(pred - target).abs().mean(), zero_l1=target.abs().mean())

    def before_update(opt, args, kwargs):
        nonlocal step, peak_loss
        metrics.update(onn_grad=grad_norm(model.encoder), decoder_grad=grad_norm(model.decoder))
        row = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
        if step == start:
            writer.writerow(["step", "lr", *metrics])
        step += 1
        writer.writerow([step, opt.param_groups[0]["lr"], *row.values()])
        stream.flush()
        invalid = [key for key, value in row.items() if not math.isfinite(value)]
        if invalid:
            raise FloatingPointError(f"Step {step}, non-finite {invalid}. Stopped before optimizer.step().")
        peak_loss = max(peak_loss, row["loss"])

    cfg.TRAINING_CONFIG = dict(settings, max_iterations=start + min(steps, len(loader)))
    print(f"[Trace] {cfg.MODEL_CONFIG['model_name']} {device} seed={seed} "
          f"batch={loader.batch_size} steps={min(steps, len(loader))}")
    with ExitStack() as hooks:
        hooks.enter_context(model.decoder.register_forward_pre_hook(decoder_input))
        if hasattr(model.decoder, "backbone"):
            hooks.enter_context(model.decoder.backbone.register_forward_hook(stages))
        hooks.enter_context(criterion.register_forward_hook(reconstruction))
        hooks.enter_context(optimizer.register_step_pre_hook(before_update))
        (mean_loss, _), _ = train_epoch(cfg, model, loader, criterion, optimizer, scheduler,
                                        device, start, main_rank=False)
    print(f"[Trace] mean loss={mean_loss:.6g}, peak loss={peak_loss:.6g}. No weights saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.py")
    parser.add_argument("--model", choices=["MPRNet", "NAFNet"], help="Override model for a fresh comparison")
    parser.add_argument("--steps", type=int, default=20, help="Maximum updates, capped at one epoch")
    parser.add_argument("--batch-size", type=int, help="Default is the config's global batch size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", help="New file for per-step measurements, never overwritten")
    args = parser.parse_args()
    if args.steps < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("Steps and batch size must be positive.")
    cfg = load_config(args.config)
    if args.model:
        cfg.MODEL_CONFIG["model_name"] = args.model
        cfg.TRAINING_CONFIG["resume_training"] = False
    if args.batch_size:
        cfg.TRAINING_CONFIG["global_batch_size"] = args.batch_size
    with (open(args.csv, "x", newline="", encoding="utf-8") if args.csv else nullcontext(sys.stdout)) as stream:
        trace(cfg, args.steps, args.seed, stream)


if __name__ == "__main__":
    main()

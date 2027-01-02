"""Shared training entry point. Select the architecture and mode in config.py."""
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from tqdm import tqdm

from checkpoints import fixed_mode, initialize_teacher, resume, resume_path, save_epoch
from dataset import get_dataloaders
from experiment import (DISTILLATION_MODES, OPTICAL_METRICS, OPTICAL_MODES, V6_1,
                        parse_config, save_config, teacher_model_name)
from loss import build_criterion, compute_loss, loss_names
from model.model_factory import build_model, teacher_config
from shared_training_utils import init_distributed, log_epoch, psnr
from shift_augmentation import (SHIFT_KEYS, check_shift_settings, random_shift, shift_generator,
                                validate_shifts, validation_subset)


def setup_device(settings):
    distributed = settings.get("distributed", False)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1 and not distributed:
        raise ValueError("Set distributed=True for multi-process torchrun.")
    if distributed and "LOCAL_RANK" not in os.environ:
        raise ValueError("Use torchrun with distributed=True or set distributed=False.")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if distributed:
        init_distributed(settings, device)
    return device


def build_scheduler(optimizer, settings, *, completed_steps=0):
    if not settings.get("use_scheduler"):
        return None
    schedulers = {c.__name__: c for c in (ReduceLROnPlateau, StepLR, CosineAnnealingLR)}
    name = settings["scheduler_type"]
    if name not in schedulers:
        raise ValueError(f"Unknown scheduler: {name}")
    params = dict(settings["scheduler_params"])
    if name == "CosineAnnealingLR":
        if params.get("T_max") == "auto":
            params["T_max"] = settings["max_iterations"] - completed_steps
        if type(params.get("T_max")) is not int or params["T_max"] <= 0:
            raise ValueError("T_max must be a positive integer or 'auto' with max_iterations > global_step.")
    return schedulers[name](optimizer, **params)


def prepare_training(cfg, model, optimizer):
    """Continue the saved schedule, or start a new one after loading the optimizer."""
    settings = cfg.TRAINING_CONFIG
    restarting = settings.get("resume_training") and settings.get("reset_scheduler_on_resume")
    scheduler = None if restarting else build_scheduler(optimizer, settings)
    start, step, best = 0, 0, float("inf")
    if settings.get("resume_training"):
        start, step, best = resume(cfg, model, optimizer, scheduler)
        if step >= settings["max_iterations"] or start >= settings["epochs"]:
            raise ValueError(f"Checkpoint already completed {start} epochs and {step} updates. "
                             "Set epochs and max_iterations above these cumulative counts.")
        if restarting:
            scheduler = build_scheduler(optimizer, settings, completed_steps=step)
    return start, step, best, scheduler


def tensorboard_purge_step(settings, start):
    if not settings.get("resume_training"):
        return None
    value = settings.get("tensorboard_purge_step")
    if value == "auto":
        # add_scalar / add_image use zero-based epochs, not optimizer updates.
        # Never hide another experiment's history when branching from its checkpoint.
        root = Path(settings["checkpoints_weights_save_dir"]).resolve()
        if resume_path(settings).resolve().parent not in (root, root / "checkpoints"):
            return None
        return start if any(Path(settings["writer_save_path"]).glob("events.out.tfevents.*")) else None
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("tensorboard_purge_step must be 'auto', None or a nonnegative integer.")
    return value


def summarize(totals):
    if dist.is_initialized():
        dist.all_reduce(totals)
    loss, batches, squared_error, pixels, *extra = totals.tolist()
    if not batches:
        raise ValueError("Empty dataset split. Check dataset size and valid_ratio.")
    return (loss / batches, squared_error / pixels, *(value / batches for value in extra))


def accumulate(totals, loss, prediction, target):
    totals[0] += loss.detach()
    totals[1] += 1
    totals[2] += (prediction.detach() - target).square().sum()
    totals[3] += target.numel()


def train_epoch(cfg, model, loader, criterion, optimizer, scheduler, device, step, main_rank):
    model.train()
    settings = cfg.TRAINING_CONFIG
    window = settings.get("grad_accum_steps", 1)
    if window < 1:
        raise ValueError("grad_accum_steps must be positive")
    mode = cfg.MODEL_CONFIG["training_mode"]
    optical = mode in OPTICAL_MODES
    if mode == V6_1:
        generator = shift_generator(device, settings.get("model_seed"), step)
    extras = ()
    if mode == "teacher_student_v2":
        extras = ("relation_loss", "stage_relation_loss")
    elif optical:
        extras = OPTICAL_METRICS[mode]
    totals = torch.zeros(4 + len(extras), device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    batches = min(len(loader), (settings["max_iterations"] - step) * window)
    pending = 0
    with tqdm(total=batches, disable=not main_rank) as progress:
        for batch, (images, _) in enumerate(loader, 1):
            images = images.to(device)
            if mode == V6_1:
                # One shared tensor for the optical input, both GT losses and train PSNR.
                images = random_shift(images, cfg.V6_CONFIG["shift_probability"], generator)
            outputs = model(images, step=step) if optical else model(images)
            loss = compute_loss(outputs, images, criterion, cfg)
            loss.backward()
            accumulate(totals, loss, outputs["output"], outputs.get("target", images))
            with torch.no_grad():
                for index, key in enumerate(extras, 4):
                    totals[index] += outputs[key]
            pending += 1
            if pending == window or batch == batches:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.div_(pending)
                optimizer.step()
                step += 1
                if scheduler is not None and not isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0

            if batch == batches:  # Use the existing epoch reduction for the final display.
                break
            # Reuse pixel totals. Read back only at display intervals, on rank zero.
            if batch == 1 or batch % 20 == 0:
                counts = totals[2:4]
                if dist.is_initialized():
                    counts = counts.clone()  # all_reduce is in-place; keep local totals intact.
                    dist.all_reduce(counts)
                if main_rank:
                    error, pixels = counts.tolist()
                    progress.set_postfix_str(f"train_PSNR={psnr(error / pixels):.2f} dB", refresh=False)
            progress.update()
        stats = summarize(totals)
        if main_rank:
            progress.set_postfix_str(f"train_PSNR={psnr(stats[1]):.2f} dB", refresh=False)
        progress.update()
    return stats, step


@torch.no_grad()
def validate(model, loader, criterion, device, example_count):
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    examples = None
    for images, _ in loader:
        images = images.to(device)
        prediction = model(images)["output"]
        if prediction.shape != images.shape:
            raise ValueError(f"Validation shape mismatch: {prediction.shape} vs {images.shape}")
        accumulate(totals, criterion(prediction, images), prediction, images)
        if examples is None and example_count > 0:
            examples = images[:example_count], prediction[:example_count]
    return summarize(totals), examples


def dry_run(cfg, model, criterion, device, step=0):
    # Exercise the configured optical model and gradient paths without writing a run.
    size = cfg.DATASET_CONFIG.get("center_crop") or cfg.DATASET_CONFIG["resize"]
    shape = (size, size) if isinstance(size, int) else size
    images = torch.rand(1, 1, *shape, device=device)
    mode = cfg.MODEL_CONFIG["training_mode"]
    if mode == V6_1:
        generator = shift_generator(device, cfg.TRAINING_CONFIG.get("model_seed"), step)
        images = random_shift(images, cfg.V6_CONFIG["shift_probability"], generator)
    outputs = model(images, step=step) if mode in OPTICAL_MODES else model(images)
    loss = compute_loss(outputs, images, criterion, cfg)
    loss.backward()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
            raise RuntimeError(f"Missing or non-finite gradient: {name}")
    print(f"[Dry run] output={tuple(outputs['output'].shape)} loss={loss.item():.6f} backward OK")


def run(cfg, device):
    settings = cfg.TRAINING_CONFIG
    mode = cfg.MODEL_CONFIG["training_mode"]
    version = "V6_1" if mode == V6_1 else "V5"
    if mode == V6_1:
        check_shift_settings(cfg.V6_CONFIG)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if rank == 0:
        print(f"[Experiment] {cfg.source} | {cfg.MODEL_CONFIG}")
        print(f"[Output] {settings['checkpoints_weights_save_dir']}")
        print("[Loss]", " ".join(f"{key}={name}" for key, name in loss_names(cfg).items()))
    seed = settings.get("model_seed")
    if seed is not None:
        # Seed optical phases (NumPy) and shared network weights before adding any readout.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    criterion = build_criterion(cfg)
    core = build_model(cfg).to(device)
    if rank == 0 and cfg.MODEL_CONFIG["training_mode"] in DISTILLATION_MODES:
        weights = teacher_config(cfg)
        feature_weight = weights.get("feature_distillation_weight", 0.05)
        count = len(core.decoder.teacher_feature_projections) if feature_weight else 0
        print(f"[Distillation] teacher={teacher_model_name(cfg.MODEL_CONFIG)} "
              f"student={cfg.MODEL_CONFIG['model_name']} feature_pairs={count} "
              f"feature_weight={feature_weight} output_weight={weights.get('distillation_loss_weight', 0.05)}")
        block = getattr(core.decoder.student, "interaction", None)
        if block is not None:
            version = cfg.MODEL_CONFIG["training_mode"].split("_")[-1].upper()
            print(f"[{version}] {block.options} | extra student params={sum(p.numel() for p in block.parameters()):,}")
        if core.v5:
            print(f"[{version}] model_seed={seed} schedule_teacher={core.schedule_teacher} schedule_kd={core.schedule_kd} "
                  f"local_readout={core.local is not None} | {core.v5}")
    if fixed_mode(cfg) and not settings.get("resume_training"):
        initialize_teacher(core, cfg)
    if rank == 0:
        for name, module in [*core.named_children(), ("total", core)]:
            if name == "moduleList":  # Aliases kept for old standard checkpoints.
                continue
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            print(f"[Params] {name}: {total:,} total, {trainable:,} trainable")
    if settings["optimizer"] != "AdamW":
        raise ValueError(f"Unsupported optimizer: {settings['optimizer']}")
    optimizer = torch.optim.AdamW((p for p in core.parameters() if p.requires_grad),
                                  lr=settings["learning_rate"], **settings["optimizer_params"])
    if dist.is_initialized():
        model = DDP(core, device_ids=[device.index] if device.type == "cuda" else None)
    else:
        model = core
    batch = settings["global_batch_size"]
    if batch < world or batch % world:
        raise ValueError("global_batch_size must be positive and divisible by world size")
    if not cfg.dry_run:
        train_loader, valid_loader, _ = get_dataloaders(
            cfg.DATASET_CONFIG, batch // world, settings["num_workers"], distributed=world > 1)
    start, step, best, scheduler = prepare_training(cfg, core, optimizer)
    purge = tensorboard_purge_step(settings, start)
    if rank == 0:
        remaining = settings["max_iterations"] - step
        if mode == V6_1:
            accumulation = settings.get("grad_accum_steps", 1)
            print(f"[V6_1] {cfg.V6_CONFIG} | global_batch={batch} accumulation={accumulation} "
                  f"effective_batch={batch * accumulation}")
        print(f"[Training] next_epoch={start + 1} | step={step}/{settings['max_iterations']} "
              f"| remaining_updates={remaining} | lr={optimizer.param_groups[0]['lr']:.10g} "
              f"| scheduler={type(scheduler).__name__ if scheduler else 'off'} "
              f"| T_max={getattr(scheduler, 'T_max', None)} | tensorboard_purge_step={purge}")
    if cfg.dry_run:
        return dry_run(cfg, model, criterion, device, step)

    shift_subset = None
    if mode == V6_1 and cfg.V6_CONFIG["shift_val_interval"]:
        shift_subset = validation_subset(valid_loader.dataset, cfg.V6_CONFIG["shift_val_samples"],
                                         cfg.V6_CONFIG["shift_val_seed"])

    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        root = Path(settings["checkpoints_weights_save_dir"])
        root.mkdir(parents=True, exist_ok=True)
        snapshot = root / ("resume_config.py" if settings.get("resume_training") else "config.py")
        save_config(cfg, snapshot)
        writer = SummaryWriter(settings["writer_save_path"], purge_step=purge)

    try:
        for epoch in range(start, settings["epochs"]):
            if step >= settings["max_iterations"]:
                break
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            before = time.perf_counter()
            train, step = train_epoch(cfg, model, train_loader, criterion, optimizer,
                                      scheduler, device, step, rank == 0)
            seconds = time.perf_counter() - before
            interval = settings.get("tb_log_recon_every_n_epochs", 5)
            log_images = rank == 0 and interval > 0 and (epoch + 1) % interval == 0
            count = settings.get("tb_log_recon_num_images", 8) if log_images else 0
            val, examples = validate(core, valid_loader, criterion, device, count)
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val[0])
            improved = val[0] < best
            best = min(best, val[0])
            shift_metrics = None
            if mode == V6_1:
                shift_metrics = dict.fromkeys(SHIFT_KEYS)
                final = step >= settings["max_iterations"] or epoch + 1 == settings["epochs"]
                if shift_subset is not None and (final or (epoch + 1) % cfg.V6_CONFIG["shift_val_interval"] == 0):
                    shift_metrics = validate_shifts(core, shift_subset, cfg.V6_CONFIG["shift_val_batch_size"], device)
                    if rank == 0:
                        print("[Shift Val]", " ".join(f"{k}={v:.4f}" for k, v in shift_metrics.items()
                                                      if v is not None))
            if rank == 0:
                lr = optimizer.param_groups[0]["lr"]
                if mode in OPTICAL_MODES:
                    print(f"[{version}]", " ".join(f"{k}={v:.6g}" for k, v in zip(core.v5_metrics, train[2:])))
                elif len(train) > 2:
                    print(f"[V2] relation_mse={train[2]:.6f} stage_relation_mse={train[3]:.6f}")
                print(f"Epoch {epoch+1} | step={step}/{settings['max_iterations']} | "
                      f"loss={train[0]:.6f} val={val[0]:.6f} MSE={val[1]:.6e} "
                      f"train_PSNR={psnr(train[1]):.4f} dB val_PSNR={psnr(val[1]):.4f} dB LR={lr:.12e}")
                log_epoch(writer, settings, epoch, train, val, seconds, lr, device, examples, core, shift_metrics)
                save_epoch(cfg, core, optimizer, scheduler, epoch, step, val[0], best, improved)
    finally:
        if writer is not None:
            writer.close()


def main(argv=None, **config_options):
    cfg = parse_config(argv, training=True, **config_options)
    if cfg.dry_run and cfg.TRAINING_CONFIG.get("distributed") and "LOCAL_RANK" not in os.environ:
        print("[Dry run] No torchrun launcher. Checking this configuration on one device.")
        cfg.TRAINING_CONFIG["distributed"] = False
    device = setup_device(cfg.TRAINING_CONFIG)
    try:
        run(cfg, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

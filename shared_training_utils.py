"""Shared, model-agnostic training helpers for baseline and 261106 runs."""

import csv
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torchvision.utils import make_grid


def init_distributed(settings, device):
    default = "nccl" if device.type == "cuda" and os.name != "nt" else "gloo"
    kwargs = {}
    # FileStore supports local Windows builds where TCPStore is unavailable.
    if settings.get("ddp_store_path"):
        world = int(os.environ["WORLD_SIZE"])
        path = str(Path(settings["ddp_store_path"]).resolve())
        kwargs.update(store=dist.FileStore(path, world), world_size=world, rank=int(os.environ["RANK"]))
    dist.init_process_group(backend=settings.get("backend", default), **kwargs)


def capture_rng_state():
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state):
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("torch") is not None:
        torch.set_rng_state(torch.as_tensor(state["torch"], dtype=torch.uint8, device="cpu").contiguous())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        # Server checkpoints may contain RNG states for more GPUs than are visible here.
        visible = state["cuda"][:torch.cuda.device_count()]
        torch.cuda.set_rng_state_all([torch.as_tensor(rng, dtype=torch.uint8, device="cpu").contiguous()
                                      for rng in visible])


def save_training_checkpoint(path, state):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    checkpoint = dict(state)
    checkpoint["rng_state"] = capture_rng_state()
    torch.save(checkpoint, path)


def load_training_checkpoint(path, device="cuda"):
    return torch.load(path, map_location=device)


def restore_training_state(checkpoint, model=None, optimizer=None, scheduler=None):
    if model is not None and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    restore_rng_state(checkpoint.get("rng_state"))
    return (
        checkpoint.get("epoch", -1) + 1,
        checkpoint.get("global_step", 0),
        checkpoint.get("best_loss", float("inf")),
    )


def psnr(mse):
    return -10 * math.log10(mse) if mse > 0 else float("inf")


def log_epoch(writer, settings, epoch, train, val, seconds, lr, device, examples, model, shift_metrics=None):
    train_loss, train_mse = train[:2]
    val_loss, val_mse = val
    allocated = reserved = 0
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 1024**2
        reserved = torch.cuda.max_memory_reserved(device) / 1024**2
    values = {
        "train/loss": train_loss, "val/loss": val_loss,
        "train/MSE": train_mse, "val/MSE": val_mse,
        "train/PSNR": psnr(train_mse), "val/PSNR": psnr(val_mse),
    }
    if getattr(model, "v5", None):
        prefix = "v6" if shift_metrics is not None else "v5"
        values.update({f"{prefix}/{key}": value for key, value in zip(model.v5_metrics, train[2:])})
    elif len(train) > 2:
        values["train/relation_mse"] = train[2]
        values["train/stage_relation_mse"] = train[3]
    if shift_metrics is not None:
        values.update(shift_metrics)
    if settings.get("csv_log_enabled", True):
        path = Path(settings.get("csv_log_path") or
                    Path(settings["checkpoints_weights_save_dir"]) / "training_log.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", newline="") as handle:
            csv_log = csv.writer(handle)
            if handle.tell() == 0:
                csv_log.writerow(["epoch", *(k.replace("/", "_") for k in values), "lr",
                                  "epoch_time_sec", "gpu_mem_allocated_mb", "gpu_mem_reserved_mb", "timestamp"])
            csv_log.writerow([epoch + 1, *values.values(), lr, seconds, allocated, reserved,
                              time.strftime("%Y-%m-%d %H:%M:%S")])
    if settings.get("tb_log_lr", True):
        values["lr"] = lr
    if settings.get("tb_log_epoch_time", True):
        values["time/epoch_sec"] = seconds
    if settings.get("tb_log_gpu_memory", True) and device.type == "cuda":
        values.update({"gpu/memory_allocated_mb": allocated, "gpu/memory_reserved_mb": reserved})
    decoder = getattr(model, "decoder", None)
    decoder = getattr(decoder, "student", decoder)
    interaction = getattr(decoder, "interaction", None)
    gate = getattr(interaction, "gamma", None)
    if gate is not None:
        values[f"{interaction.version}/gamma_abs_mean"] = gate.detach().abs().mean().item()
    for i, gamma in enumerate(getattr(decoder, "refinement_recovery_gammas", ())):
        values[f"hf_recovery/gamma_{i+1}"] = gamma.item()
    for key, value in values.items():
        if value is not None:
            writer.add_scalar(key, value, epoch)
    if examples is not None:
        for key, batch in zip(("input", "output"), examples):
            grid = make_grid(batch.detach().cpu(), normalize=True, scale_each=True)
            writer.add_image(f"reconstruction/{key}", grid, epoch)
    writer.flush()

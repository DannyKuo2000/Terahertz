"""Checkpoint formats used by the standard and optical teacher experiments."""
import time
from pathlib import Path

from shared_training_utils import capture_rng_state, restore_training_state

import torch

from experiment import DISTILLATION_MODES, OPTICAL_MODES, V6_1, teacher_model_name
from model.optical_supervision import v5_checkpoint_config
from model.latent_interaction import interaction_config, v3_config, v4_config
from loss import loss_names
from model.model_factory import build_student, teacher_config


def _remove_prefix(state_dict, prefix):
    return {
        key[len(prefix):] if key.startswith(prefix) else key: value
        for key, value in state_dict.items()
    }


def load_student_checkpoint(checkpoint, encoder, decoder):
    """Load both legacy split checkpoints and train261106 full checkpoints."""
    # `last_model.pth` / `best_model.pth` may be a raw state_dict rather than
    # a checkpoint dictionary containing model_state_dict.
    if "model_state_dict" not in checkpoint and "encoder_state_dict" not in checkpoint:
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            checkpoint = {"model_state_dict": checkpoint}

    if encoder is None:
        # A physical camera has already performed the optical measurement.
        pass
    elif "encoder_state_dict" in checkpoint:
        encoder.load_state_dict(_remove_prefix(checkpoint["encoder_state_dict"], "module."), strict=True)
    elif "model_state_dict" in checkpoint:
        state = _remove_prefix(checkpoint["model_state_dict"], "module.")
        encoder_state = {
            key[len("encoder."):]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        # Optical chains without material layers can have no parameters or persistent buffers.
        if not encoder_state and encoder.state_dict():
            raise KeyError("No encoder.* parameters found in model_state_dict")
        encoder.load_state_dict(encoder_state, strict=True)
    else:
        raise KeyError("Checkpoint has neither encoder_state_dict nor model_state_dict")

    if "student_state_dict" in checkpoint:
        student_state = checkpoint["student_state_dict"]
    elif "decoder_state_dict" in checkpoint:
        student_state = checkpoint["decoder_state_dict"]
    elif "model_state_dict" in checkpoint:
        state = _remove_prefix(checkpoint["model_state_dict"], "module.")
        student_state = {
            key[len("decoder.student."):]: value
            for key, value in state.items()
            if key.startswith("decoder.student.")
        }
        if not student_state:
            raise KeyError("No decoder.student.* parameters found in model_state_dict")
    else:
        raise KeyError("Checkpoint has no student/decoder state")

    student_state = _remove_prefix(student_state, "module.")
    if any(key.startswith("student.") for key in student_state):
        student_state = {key[len("student."):]: value for key, value in student_state.items()
                         if key.startswith("student.")}
    student = getattr(decoder, "student", decoder)
    for key in ("v3_config", "v4_config"):
        if key in checkpoint and hasattr(student, "interaction"):
            if checkpoint[key] != vars(student.interaction.options):
                raise ValueError(f"Checkpoint {key.upper()} does not match the selected decoder.")
    if "v2_config" in checkpoint and hasattr(student, "interaction"):
        options = vars(student.interaction.options)
        for key, value in checkpoint["v2_config"].items():
            if key not in ("relation_weight", "stage_relation_weight") and options.get(key) != value:
                raise ValueError(f"Checkpoint V2_CONFIG.{key} does not match the selected decoder.")
    student.load_state_dict(student_state, strict=True)


def read_checkpoint(path):
    # Only use trusted local checkpoints. Historic runs can contain NumPy RNG data.
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def load_intensity_decoder(cfg, path, device="cpu"):
    """Restore a distilled decoder for measured [B, 1, H, W] intensity, without ONN or teacher."""
    if cfg.MODEL_CONFIG["training_mode"] not in DISTILLATION_MODES:
        raise ValueError(f"An intensity decoder requires one of {DISTILLATION_MODES}.")
    decoder = build_student(cfg)
    load_student_checkpoint(read_checkpoint(path), None, decoder)
    return decoder.to(device).eval()


def load_inference(model, path, cfg):
    checkpoint = read_checkpoint(path)
    if cfg.MODEL_CONFIG["training_mode"] in DISTILLATION_MODES:
        load_student_checkpoint(checkpoint, model.encoder, model.decoder)
    else:
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(_remove_prefix(state, "module."), strict=True)


def initialize_teacher(model, cfg):
    path = teacher_config(cfg)["teacher_checkpoint_path"]
    checkpoint = read_checkpoint(path)
    state = _remove_prefix(checkpoint.get("model_state_dict", checkpoint), "module.")
    for prefix, module in (("encoder.", model.encoder), ("teacher.", model.decoder.teacher),
                           ("teacher_output_projection.", model.decoder.teacher_output_projection)):
        weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        try:
            module.load_state_dict(weights, strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Teacher-only checkpoint {path} does not match {prefix} "
                             "Check the ONN, teacher_model_name and teacher architecture settings.") from exc
    print(f"[Teacher] Loaded frozen ONN and teacher from {path}")


def fixed_mode(cfg):
    return (cfg.MODEL_CONFIG["training_mode"] in DISTILLATION_MODES
            and cfg.MODEL_CONFIG.get("fixed_teacher_and_onn", False))


def resume_path(settings):
    """Accept a run-local alias, a full path, or a path relative to checkpoints_weights."""
    root = Path(settings["checkpoints_weights_save_dir"])
    source = settings.get("resume_checkpoint_path", "last")
    if source in ("last", "best"):
        return root / settings.get(f"{source}_checkpoint_name", f"{source}_checkpoint.pth")
    path = Path(source)
    if not path.is_absolute() and not path.is_file() and (root.parent / path).is_file():
        return root.parent / path
    return path


def resume(cfg, model, optimizer, scheduler):
    settings = cfg.TRAINING_CONFIG
    path = resume_path(settings)
    checkpoint = read_checkpoint(path)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Resume requires a full checkpoint, e.g. last_checkpoint.pth")
    if settings.get("tensorboard_purge_step") == "auto" and "epoch" not in checkpoint:
        raise ValueError("Automatic TensorBoard purge requires a checkpoint with epoch.")
    if (settings.get("use_scheduler") and settings.get("reset_scheduler_on_resume")
            and settings.get("scheduler_params", {}).get("T_max") == "auto" and "global_step" not in checkpoint):
        raise ValueError("Automatic T_max on restart requires a checkpoint with global_step.")
    if checkpoint.get("fixed_teacher_and_onn", False) != fixed_mode(cfg):
        raise ValueError("Cannot resume across frozen/joint modes. For stage 2 use teacher_checkpoint_path.")
    previous = checkpoint.get("model_config", {})
    mode = cfg.MODEL_CONFIG["training_mode"]
    source_mode = previous.get("training_mode", mode)
    branch = source_mode == "teacher_student_v5_1" and mode == "teacher_student_v5_4"
    if branch:
        if "global_step" not in checkpoint or "optimizer_state_dict" not in checkpoint:
            raise ValueError("V5_4 branching requires a full V5_1 checkpoint with global_step and optimizer state.")
        if settings.get("use_scheduler") and not settings.get("reset_scheduler_on_resume") and "scheduler_state_dict" not in checkpoint:
            raise ValueError("V5_1 checkpoint is missing scheduler state.")
        if Path(settings["checkpoints_weights_save_dir"]).resolve() in path.resolve().parents:
            raise ValueError("Choose a separate V5_4 output directory to preserve V5_1.")
    for key in ("training_mode", "model_name"):
        if key == "training_mode" and branch:
            continue
        if key == "model_name" and mode == "teacher_only":
            continue  # The student setting has no effect on this checkpoint.
        if key in previous and previous[key].lower() != cfg.MODEL_CONFIG[key].lower():
            raise ValueError(f"Checkpoint {key} does not match the selected experiment")
    if mode == "teacher_student_v2" and checkpoint.get("v2_config") != vars(interaction_config(cfg)):
        raise ValueError("Checkpoint V2_CONFIG does not match this experiment.")
    if mode == "teacher_student_v3" and checkpoint.get("v3_config") != vars(v3_config(cfg)):
        raise ValueError("Checkpoint V3_CONFIG does not match this experiment.")
    if mode == "teacher_student_v4" and checkpoint.get("v4_config") != vars(v4_config(cfg)):
        raise ValueError("Checkpoint V4_CONFIG does not match this experiment.")
    if mode in OPTICAL_MODES and checkpoint.get("v5_config") != v5_checkpoint_config(cfg, source_mode):
        raise ValueError("Checkpoint V5_CONFIG does not match this experiment.")
    if mode == V6_1 and checkpoint.get("v6_config", {}).get("shift_probability") != cfg.V6_CONFIG["shift_probability"]:
        raise ValueError("Checkpoint shift_probability does not match this V6_1 experiment.")
    if previous and (mode in DISTILLATION_MODES or mode == "teacher_only"):
        if teacher_model_name(previous) != teacher_model_name(cfg.MODEL_CONFIG):
            raise ValueError("Checkpoint teacher_model_name does not match the selected experiment")
    checkpoint["model_state_dict"] = _remove_prefix(checkpoint["model_state_dict"], "module.")
    reset = settings.get("reset_scheduler_on_resume", False)
    progress = restore_training_state(checkpoint, model, optimizer, None if reset else scheduler)
    if branch:
        # V5_1's best model lives in a separate run. Save a new best for this branch.
        progress = (*progress[:2], float("inf"))
        print("[Resume] V5_1 -> V5_4. Keeping global_step and starting a new best-loss comparison.")
    previous_losses = checkpoint.get("loss_config")
    if previous_losses:
        key = "student_loss" if mode in DISTILLATION_MODES else "teacher_loss" if mode == "teacher_only" else "loss"
        if previous_losses[key] != loss_names(cfg)[key]:
            print("[Resume] Validation loss changed. Starting a new best-loss comparison.")
            progress = (*progress[:2], float("inf"))
    override = settings.get("resume_learning_rate")
    for group in optimizer.param_groups:
        if override is not None:
            group["lr"] = float(override)
        if reset:
            group["initial_lr"] = group["lr"]
    print(f"[Resume] {path} | completed_epochs={progress[0]} | step={progress[1]}")
    return progress


def save_epoch(cfg, model, optimizer, scheduler, epoch, step, val_loss, best_loss, improved):
    settings = cfg.TRAINING_CONFIG
    root = Path(settings["checkpoints_weights_save_dir"])
    root.mkdir(parents=True, exist_ok=True)
    weights = model.state_dict()
    checkpoint = dict(model_state_dict=weights, optimizer_state_dict=optimizer.state_dict(),
                      rng_state=capture_rng_state(), model_config=cfg.MODEL_CONFIG, loss_config=loss_names(cfg),
                      fixed_teacher_and_onn=fixed_mode(cfg), epoch=epoch, global_step=step,
                      val_loss=val_loss, best_loss=best_loss)
    if cfg.MODEL_CONFIG["training_mode"] == "teacher_student_v2":
        checkpoint["v2_config"] = vars(interaction_config(cfg))
    if cfg.MODEL_CONFIG["training_mode"] == "teacher_student_v3":
        checkpoint["v3_config"] = vars(v3_config(cfg))
    if cfg.MODEL_CONFIG["training_mode"] == "teacher_student_v4":
        checkpoint["v4_config"] = vars(v4_config(cfg))
    if cfg.MODEL_CONFIG["training_mode"] in OPTICAL_MODES:
        checkpoint["v5_config"] = v5_checkpoint_config(cfg, cfg.MODEL_CONFIG["training_mode"])
    if cfg.MODEL_CONFIG["training_mode"] == V6_1:
        checkpoint["v6_config"] = cfg.V6_CONFIG
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if improved and settings.get("save_best_history", True):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"epoch{epoch+1}_loss{val_loss:.4f}_{stamp}.pth"
        for folder, data in (("weights", weights), ("checkpoints", checkpoint)):
            (root / folder).mkdir(exist_ok=True)
            torch.save(data, root / folder / filename)
    for tag in (("best", "last") if improved else ("last",)):
        torch.save(weights, root / settings.get(f"{tag}_model_name", f"{tag}_model.pth"))
        torch.save(checkpoint, root / settings.get(f"{tag}_checkpoint_name", f"{tag}_checkpoint.pth"))

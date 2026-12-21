"""Compare a trusted teacher/student checkpoint against an all-black prediction.

Run on one device from the project root. No files are written. With --steps,
each branch starts from the same weights and AdamW state, fits one training
batch at a constant LR and evaluates on the same held-out images.
"""
import argparse
import copy
import os
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from checkpoints import fixed_mode, read_checkpoint
from dataset import get_dataloaders
from experiment import load_config, teacher_model_name
from loss import build_criterion, compute_loss, loss_names
from model.model_factory import build_model, field_input, resize_like, teacher_config
from shared_training_utils import psnr


@torch.no_grad()
def report(model, batches, label):
    model.eval()
    targets, students, teachers, energies = [], [], [], []
    for x in batches:
        energy = model.encoder(x)
        if isinstance(energy, (list, tuple)):
            energy = energy[0]
        field = field_input(model.encoder, model.teacher_use_energy)
        student, teacher = model.decoder(energy, field, return_teacher=True)
        targets.append(x)
        students.append(student)
        teachers.append(resize_like(teacher, x))
        energies.append(energy)
    x, s, t, e = map(torch.cat, (targets, students, teachers, energies))
    fg = x > 0.5
    if not fg.any() or fg.all():
        raise ValueError("This diagnostic expects both foreground and background pixels.")
    if not all(v.isfinite().all() for v in (s, t, e)):
        raise FloatingPointError(f"{label}: non-finite model output or sensor input")
    print(f"{label:24} n={len(x)} black={psnr(x.square().mean().item()):.3f} "
          f"student={psnr(F.mse_loss(s, x).item()):.3f} teacher={psnr(F.mse_loss(t, x).item()):.3f} "
          f"student_fg={s[fg].mean().item():.5f} student_bg={s[~fg].mean().item():.5f} "
          f"energy_std_across_images={e.std(dim=0, unbiased=False).mean().item():.4g}", flush=True)


def probe(cfg, checkpoint, device, train_batch, validation, steps, branch):
    torch.manual_seed(42)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params)
    # CPU optimizer tensors may otherwise alias the checkpoint across branches.
    optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer_state_dict"]))
    if branch == "lower_lr":
        for group in optimizer.param_groups:
            group["lr"] /= 5
    if branch == "detach_teacher_input":
        # Keep training the teacher but stop its reconstruction gradient at the field.
        model.decoder.teacher_input_projection.register_forward_pre_hook(
            lambda module, args: (args[0].detach(),))
    if branch in ("student_mse", "both_mse"):
        cfg = copy.copy(cfg)
        cfg.TRAINING_CONFIG = dict(cfg.TRAINING_CONFIG, student_loss="MSE")
        if branch == "both_mse":
            cfg.TRAINING_CONFIG["teacher_loss"] = "MSE"
    criterion = build_criterion(cfg)
    if branch == "baseline":
        report(model, validation, "initial/val")
        if not steps:
            return
        report(model, [train_batch], "initial/train")
    model.train()
    print(f"[{branch}] lr={optimizer.param_groups[0]['lr']:.6g} steps={steps}", flush=True)
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(train_batch)
        if branch == "no_features":
            outputs["features"] = {}
        loss = compute_loss(outputs, train_batch, criterion, cfg)
        if not torch.isfinite(loss):
            print(f"{branch}: non-finite loss at step {i + 1}")
            return
        loss.backward()
        optimizer.step()
    report(model, [train_batch], branch + "/train")
    report(model, validation, branch + "/val")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Experiment directory with config.py and last_checkpoint.pth")
    parser.add_argument("--steps", type=int, default=0, help="Updates per branch. Default only measures the checkpoint.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batches", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 0 or args.batch_size < 2 or args.val_batches < 1:
        parser.error("Use steps >= 0, batch-size >= 2 and val-batches >= 1.")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        parser.error("Use python on a single device, without torchrun.")
    root = args.run.resolve()
    cfg = load_config(root / "config.py")
    settings = cfg.TRAINING_CONFIG
    ckpt = read_checkpoint(root / settings.get("last_checkpoint_name", "last_checkpoint.pth"))
    saved = ckpt["model_config"]
    if (saved["training_mode"] != "teacher_student" or saved["model_name"].lower() != "nafnet"
            or teacher_model_name(saved) != "NAFNet" or settings["optimizer"] != "AdamW"):
        parser.error("Expected a NAFNet teacher/student experiment with AdamW.")
    cfg.MODEL_CONFIG = saved
    if fixed_mode(cfg) != ckpt["fixed_teacher_and_onn"]:
        parser.error("Inconsistent frozen mode in checkpoint.")
    weights = teacher_config(cfg)
    settings.update(ckpt.get("loss_config", {}))
    names = loss_names(cfg)
    print(f"epoch={ckpt['epoch'] + 1} step={ckpt['global_step']} fixed={fixed_mode(cfg)} "
          f"lr={ckpt['optimizer_state_dict']['param_groups'][0]['lr']:.6g} losses={names} "
          f"feature_weight={weights.get('feature_distillation_weight', 0.05)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, _ = get_dataloaders(cfg.DATASET_CONFIG, args.batch_size, 0, distributed=False)
    batch = next(iter(train))[0].to(device)
    validation = [x.to(device) for x, _ in islice(val, args.val_batches)]
    branches = ["baseline"]
    if args.steps:
        branches.append("lower_lr")
        if names["student_loss"] == "L1":
            branches.append("student_mse")
        if not fixed_mode(cfg) and names["teacher_loss"] == "L1":
            branches.append("both_mse")
        if weights.get("feature_distillation_weight", 0.05):
            branches.append("no_features")
        if not fixed_mode(cfg):
            branches.append("detach_teacher_input")
    for branch in branches:
        probe(cfg, ckpt, device, batch, validation, args.steps, branch)


if __name__ == "__main__":
    main()

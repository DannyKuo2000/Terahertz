"""Read-only NAFNet V1/V3 ablation on the validation split. Run from the project root."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dataset import get_dataloaders
from experiment import load_config
from loss import build_criterion, compute_loss
from model.model_factory import build_model, field_input
from shared_training_utils import psnr


def measurement(model, x):
    raw = model.encoder(x)
    return raw[0] if isinstance(raw, (list, tuple)) else raw


def restore(root, cfg, tag, device):
    path = root / (f"{tag}_model.pth" if tag in ("best", "last") else f"weights/{tag}")
    net = build_model(cfg)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def mse(x):
    return x.square().flatten(1).mean(1)


def project(student, energy):
    """Project LIM through the final affine head without adding its bias twice."""
    head = student.decoder.backbone.ending
    multiple = student.decoder.multiple
    h, w = energy.shape[-2:]
    dh, dw = -h % multiple, -w % multiple
    top, left = dh // 2, dw // 2
    residual = F.pad(student.interaction(energy), (left, dw-left, top, dh-top), "reflect")
    projected = F.conv2d(residual, head.weight, padding=head.padding)
    return projected[..., top:top+h, left:left+w]


@torch.inference_mode()
def score(net, batches, device):
    student = net.decoder.student
    samples = []
    for data in batches:
        x = data.to(device)
        energy = measurement(net, x)
        field = field_input(net.encoder, net.teacher_use_energy)
        teacher = net.decoder.teacher_output_projection(net.decoder.teacher(field))
        pred = student(energy)
        stats = dict(student=mse(pred - x), teacher=mse(teacher - x), power=mse(energy),
                     binary=mse((pred >= 0.5).float() - x), foreground=x.flatten(1).mean(1))
        if hasattr(student, "interaction"):
            # Fused and unfused share the same measurement, backbone and global skip.
            bypass = student.decoder(energy)
            delta = pred - bypass
            # Ending convolution is affine. Verify the projected residual independently.
            if not samples:
                torch.testing.assert_close(delta, project(student, energy), atol=1e-5, rtol=1e-5)
            stats.update(bypass=mse(bypass-x), half=mse(bypass+0.5*delta-x), delta=mse(delta),
                         rolled=mse(bypass+delta.roll(1, 0)-x))
        samples.append(torch.stack(list(stats.values()), dim=1).cpu())
    rows = torch.cat(samples).double().numpy()
    return dict(zip(stats, rows.T))


def report(label, results):
    print(label, len(results["student"]), {k: round(psnr(v.mean()), 5) for k, v in results.items()
                                           if k not in ("power", "foreground", "delta")})
    if "delta" in results:
        a, b, d = (results[k].mean() for k in ("student", "bypass", "delta"))
        print("LIM output RMS", d ** 0.5, "least-squares scale on this split", (b+d-a)/(2*d) if d else None,
              "fraction helped", (results["student"] < results["bypass"]).mean())


def history(root, epochs):
    """Select the latest saved improvement up to each requested epoch."""
    files = {}
    for path in sorted((root / "weights").glob("epoch*_*.pth")):
        epoch = int(path.name.split("_")[0][5:])
        # V1 has several restarts from epoch 1. Keep the most recent timestamp.
        if epoch not in files or path.name[-19:] > files[epoch][-19:]:
            files[epoch] = path.name
    return [(k, files[k]) for k in sorted({max(e for e in files if e <= i) for i in epochs})]


@torch.inference_mode()
def ablate(net, batches, device):
    """Swap corrections, remove learned affinities, and measure the shared component."""
    s = net.decoder.student
    errors, corrections, fixed_prior, saturation = [], [], [], []
    for data in batches:
        x = data.to(device)
        e = measurement(net, x)
        errors.append((s.decoder(e) - x).cpu())
        with s.interaction.readout.register_forward_hook(
            lambda m, args, y: saturation.append((y.tanh().abs() > 0.99).float().mean((1, 2)).cpu())
        ):
            corrections.append(project(s, e).cpu())
        # Zero queries make every cosine similarity zero. Keep values and spatial weights.
        with s.interaction.query.register_forward_hook(lambda m, args, y: torch.zeros_like(y)):
            fixed_prior.append(project(s, e).cpu())
    err = torch.cat(errors)
    delta = torch.cat(corrections)
    shared = delta.mean(0, keepdim=True)
    power = delta.square().mean().item()

    def quality(offset):
        return psnr(mse(err + offset).double().mean().item())

    return dict(active=quality(delta), bypass=quality(0), swapped=quality(delta.roll(1, 0)),
                prior_only=quality(torch.cat(fixed_prior)), shared_map=quality(shared),
                scalar=quality(shared.mean()), rms=power**0.5, mean=shared.mean().item(),
                shared_fraction=shared.square().mean().item()/power if power else 0,
                saturated_fraction=torch.cat(saturation).mean().item(), n=len(delta))


def run_ablation(path, root, cfg, batches, device):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for epoch, file in history(root, (1, 5, 10, 25, 50, 102, 150, 200, 336, 814)):
            net = restore(root, cfg, file, device)
            row = dict(epoch=epoch, **ablate(net, batches, device))
            if f.tell() == 0:
                writer.writerow(row)
            writer.writerow(row.values())
            f.flush()
            print(epoch, " ".join(f"{k}={v:.7g}" for k, v in row.items()))
            del net


def run_gradients(path, root, cfg, device):
    """Compare full-loss gradients at fixed weights. No optimizer steps."""
    from contextlib import nullcontext
    from itertools import islice

    train, _, _ = get_dataloaders(cfg.DATASET_CONFIG, 200, 0, distributed=False)
    batches = [x for x, _ in islice(train, 4)]
    criterion = build_criterion(cfg)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for epoch, file in history(root, (1, 5, 10, 25, 102, 200, 336, 814)):
            net = restore(root, cfg, file, device).train()
            student = net.decoder.student
            branch = student.interaction
            groups = dict(onn=net.encoder, backbone=student.decoder)
            for i, batch in enumerate(batches):
                for mode in ("active", "detach", "bypass", "prior_only"):
                    hook = nullcontext()
                    if mode == "detach":
                        hook = branch.register_forward_hook(lambda m, args, y: y.detach())
                    if mode == "bypass":
                        hook = branch.register_forward_hook(lambda m, args, y: torch.zeros_like(y))
                    if mode == "prior_only":
                        hook = branch.query.register_forward_hook(lambda m, args, y: torch.zeros_like(y))
                    net.zero_grad(set_to_none=True)
                    with hook:
                        for part in batch.split(40):
                            x = part.to(device)
                            (compute_loss(net(x), x, criterion, cfg) * (len(part)/len(batch))).backward()
                    vectors = {k: torch.cat([p.grad.flatten() for p in group.parameters()])
                               for k, group in groups.items()}
                    if mode == "active":
                        reference = vectors
                        continue
                    row = dict(epoch=epoch, batch=i, mode=mode)
                    for k, v in vectors.items():
                        ref = reference[k]
                        row[k+"_relative_change"] = ((v-ref).norm()/ref.norm()).item()
                        row[k+"_cosine"] = F.cosine_similarity(v, ref, dim=0).item()
                    if f.tell() == 0:
                        writer.writerow(row)
                    writer.writerow(row.values())
            print("Gradient comparison", epoch)
            f.flush()
            del net


def sensitivity(net, x):
    """Split the Student MSE gradient on ONN phase at a common residual."""
    e = measurement(net, x)
    s = net.decoder.student
    model_v3 = hasattr(s, "interaction")
    params = tuple(net.encoder.parameters())
    active = s(e)
    base = s.decoder(e) if model_v3 else active
    diff = active - base
    residual = active.detach() - x
    grad = 2 * residual / x.numel()
    def vector(y):
        return torch.cat([v.flatten() for v in torch.autograd.grad(y, params, grad, retain_graph=True)])
    full_grad = vector(active)
    main_grad = vector(base) if model_v3 else full_grad
    other = full_grad - main_grad
    denominator = main_grad.norm().clamp_min(1e-20)
    with torch.no_grad():
        model_teacher = net.decoder.teacher(field_input(net.encoder, net.teacher_use_energy))
        teacher = net.decoder.teacher_output_projection(model_teacher)
        kd = torch.stack([F.l1_loss(net.decoder._student_features[k], project(net.decoder._teacher_features[k]))
                          for k, project in net.decoder.teacher_feature_projections.items()]).mean()
        return torch.stack([mse(residual).mean(), mse(base-x).mean(), mse(teacher-x).mean(),
                            mse(diff).mean(), mse(diff-diff.mean(0,keepdim=True)).mean(),
                            other.norm()/denominator, F.cosine_similarity(main_grad, other, dim=0), kd])


def trace(root, cfg, training, validation, device):
    model = build_model(cfg).to(device).eval()
    selected = history(root, (1, 5, 10, 25, 50, 102, 150, 200, 250, 300, 336, 337, 400, 501, 602, 714, 814))
    selected.append((933, "last_model.pth"))
    for epoch, file in selected:
        path = root / file if file == "last_model.pth" else root / "weights" / file
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        branch = getattr(model.decoder.student, "interaction", None)
        gate = branch.gamma.detach().abs().mean().item() if branch else 0
        for split, batches in (("train", training), ("val", validation)):
            values = torch.stack([sensitivity(model, data.to(device)) for data in batches]).cpu().numpy()
            a, b, t, d, varying, ratio, cosine, kd = values.mean(axis=0).tolist()
            row = dict(mode=cfg.MODEL_CONFIG["training_mode"], epoch=epoch, split=split, gamma=gate,
                       student=psnr(a), bypass=psnr(b), teacher=psnr(t), delta_rms=np.sqrt(d),
                       varying_rms=np.sqrt(varying), mean_grad_ratio=ratio, median_grad_ratio=np.median(values[:,5]),
                       cosine=cosine, feature_l1=kd)
            print(epoch, split, " ".join(f"{v:.5g}" for v in list(row.values())[3:]))
            yield row


def run_trace(args, roots, cfgs, device):
    from itertools import islice
    train, val, _ = get_dataloaders(cfgs[0].DATASET_CONFIG, 16, 0, distributed=False)
    batches = [[x for x, _ in islice(loader, 8)] for loader in (train, val)]
    with args.trace.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for root, cfg in zip(roots, cfgs):
            for row in trace(root, cfg, *batches, device):
                if f.tell() == 0:
                    writer.writerow(row)
                writer.writerow(row.values())
                f.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=Path("checkpoints_weights/NAFNet_teacher_student_NAFNetTeacher_ONN_v1"))
    parser.add_argument("--v3", type=Path, default=Path("checkpoints_weights/NAFNet_teacher_student_v3_NAFNetTeacher_ONN_v1"))
    parser.add_argument("--batch", type=int, default=40)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trace", type=Path, help="Trace the saved weights of these two 933-epoch runs.")
    group.add_argument("--csv", type=Path, help="New validation metrics file. Existing files are preserved.")
    group.add_argument("--ablate", type=Path, help="V3 full validation ablations at saved epochs.")
    group.add_argument("--gradients", type=Path, help="V3 full-loss gradient comparison on fixed training batches.")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    roots = [args.v1, args.v3]
    cfgs = [load_config(r/("resume_config.py" if (r/"resume_config.py").exists() else "config.py")) for r in roots]
    if cfgs[0].DATASET_CONFIG != cfgs[1].DATASET_CONFIG:
        raise ValueError("Different dataset settings. Check the split before comparing.")
    if args.trace:
        return run_trace(args, roots, cfgs, device)
    if args.gradients:
        return run_gradients(args.gradients, roots[1], cfgs[1], device)
    _, valid, _ = get_dataloaders(cfgs[0].DATASET_CONFIG, args.batch, 0, distributed=False)
    batches = [x for x, _ in valid]
    if args.ablate:
        return run_ablation(args.ablate, roots[1], cfgs[1], batches, device)
    table = dict(index=valid.dataset.indices)
    for prefix, root, cfg in zip(("v1", "v3"), roots, cfgs):
        for tag in ("best", "last"):
            key = f"{prefix}_{tag}"
            model = restore(root, cfg, tag, device)
            results = score(model, batches, device)
            report(key, results)
            table.update({f"{key}_{k}": v for k, v in results.items()})
            del model
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(table)
            writer.writerows(zip(*table.values()))


if __name__ == "__main__":
    main()

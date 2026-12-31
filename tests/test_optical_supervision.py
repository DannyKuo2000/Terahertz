"""V5 ablations, optimizer-step schedule and training-only local supervision."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from checkpoints import load_inference, resume, save_epoch
from experiment import load_config
from loss import build_criterion, compute_loss
from model.model_factory import build_model
from model.optical_supervision import LocalSupervision, V5Config, scale_teacher_gradient
from shared_training_utils import log_epoch
from train import build_scheduler, prepare_training, train_epoch


def config(number):
    return load_config(f"config_lists/NAFNet_V5_{number}_config.py")


class OpticalSupervisionTests(unittest.TestCase):
    def test_kd_decay_and_gradients(self):
        cfg = config(4)
        cfg.TEACHER_CONFIG["feature_distillation_weight"] = 0.08
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(cfg).to(device)
        images = torch.rand(1, 1, 100, 100, device=device)
        criterion = build_criterion(cfg)
        for step, expected in [(0, 0.08), (350000, 0.08), (400000, 0.04), (450000, 0), (499999, 0)]:
            out = model(images, step=step)
            self.assertAlmostEqual(out["kd_weight"], expected)
            if step >= 350000:
                self.assertEqual(out["teacher_alpha"], 0)
            rec = F.mse_loss(out["output"], images)
            kd = torch.stack([F.l1_loss(*p) for p in out["features"].values()]).mean()
            loss = compute_loss(out, images, criterion, cfg)
            feature = next(iter(out["features"].values()))[0]
            actual, = torch.autograd.grad(loss, feature, retain_graph=True)
            reference, = torch.autograd.grad(rec + expected * kd, feature, retain_graph=True)
            torch.testing.assert_close(actual, reference)
            if step == 450000:
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_branch_from_v5_1_keeps_scheduler_and_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = config(1)
            root = Path(tmp) / "v5_1"
            source.TRAINING_CONFIG.update(checkpoints_weights_save_dir=root, max_iterations=10)
            model = nn.Linear(1, 1)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            scheduler = build_scheduler(opt, source.TRAINING_CONFIG)
            for _ in range(7):
                opt.zero_grad()
                model(torch.ones(1, 1)).sum().backward()
                opt.step()
                scheduler.step()
            save_epoch(source, model, opt, scheduler, 3, 7, 0.2, 0.1, False)
            cfg = config(4)
            cfg.TRAINING_CONFIG.update(checkpoints_weights_save_dir=Path(tmp) / "v5_4", max_iterations=10,
                                       resume_training=True, resume_checkpoint_path=root / "last_checkpoint.pth")
            restored = nn.Linear(1, 1)
            optimizer = torch.optim.AdamW(restored.parameters(), lr=1.0)
            start, step, best, sched = prepare_training(cfg, restored, optimizer)
            self.assertEqual((start, step, best), (4, 7, float("inf")))
            self.assertEqual(sched.state_dict(), scheduler.state_dict())
            self.assertEqual(optimizer.param_groups[0]["lr"], opt.param_groups[0]["lr"])
            self.assertEqual(optimizer.state[restored.weight]["step"].item(), 7)
            torch.testing.assert_close(restored.weight, model.weight)
            cfg.MODEL_CONFIG["training_mode"] = "teacher_student_v5_3"
            with self.assertRaisesRegex(ValueError, "training_mode"):
                prepare_training(cfg, restored, optimizer)

    def test_teacher_scale_only_changes_input_gradient(self):
        cfg = V5Config()
        x = torch.randn(2, 3, requires_grad=True)
        teacher = nn.Linear(3, 1)
        for step, scale in [(0, 1), (20, 1), (45, 0.5), (70, 0), (99, 0)]:
            alpha = cfg.teacher_scale(step, 100)
            self.assertAlmostEqual(alpha, scale)
            y = teacher(scale_teacher_gradient(x, alpha))
            torch.testing.assert_close(y, teacher(x), rtol=0, atol=0)
            dx, dw = torch.autograd.grad(y.sum(), (x, teacher.weight))
            torch.testing.assert_close(dx, scale * teacher.weight.expand_as(x))
            torch.testing.assert_close(dw, x.sum(0, keepdim=True))

    def test_local_weight_and_accumulation(self):
        torch.manual_seed(42)
        encoder = nn.Conv2d(1, 1, 1)
        options = V5Config(local_input_gain=1, calibration_interval=3, max_local_weight=1000)
        head = LocalSupervision(options)
        x = torch.rand(3, 1, 12, 12)
        energy = encoder(x)
        student = energy * 0.3
        local, weight = head(energy, student, x, encoder, 0)
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))

        def norm(loss):
            grads = torch.autograd.grad(loss, tuple(encoder.parameters()), retain_graph=True)
            return torch.cat([g.flatten() for g in grads]).norm()

        ratio = norm(local * weight) / norm(F.mse_loss(student, x))
        self.assertAlmostEqual(ratio.item(), options.local_grad_ratio, places=5)
        for step in (0, 1, 2):
            _, unchanged = head(energy, student * 2, x, encoder, step)
            torch.testing.assert_close(unchanged, weight)
        _, changed = head(energy, student * 2, x, encoder, 3)
        self.assertNotEqual(weight.item(), changed.item())
        fixed = LocalSupervision(V5Config(local_weight=0.01))
        self.assertAlmostEqual(fixed(energy, student, x, encoder, 0)[1].item(), 0.01)
        self.assertIsNone(fixed.last_calibration)

    def test_all_variants_and_resume(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        images = torch.rand(2, 1, 100, 100, device=device)
        paths = set()
        for n in (1, 2, 3, 4):
            with self.subTest(variant=n), tempfile.TemporaryDirectory() as tmp:
                cfg = config(n)
                settings = cfg.TRAINING_CONFIG
                paths.add(settings["checkpoints_weights_save_dir"])
                settings.update(checkpoints_weights_save_dir=tmp, max_iterations=10, grad_accum_steps=2)
                torch.manual_seed(settings["model_seed"])
                np.random.seed(settings["model_seed"])
                model = build_model(cfg).to(device)
                criterion = build_criterion(cfg)
                self.assertFalse(hasattr(model.decoder.student, "interaction"))
                self.assertEqual(model.local is not None, n in (2, 3))
                out = model(images, step=0)
                if n == 1:
                    reference = out["output"].detach()
                torch.testing.assert_close(out["output"], reference)
                self.assertEqual(len(out["features"]), 9)
                base = F.mse_loss(out["output"], images) + F.mse_loss(out["teacher"], images)
                base += 0.05 * torch.stack([F.l1_loss(*p) for p in out["features"].values()]).mean()
                if n in (2, 3):
                    self.assertEqual(sum(p.numel() for p in model.local.parameters()), 2625)
                    self.assertGreater(out["local_weight"], 0)
                    base += out["local_weight"] * out["local_mse"]
                torch.testing.assert_close(compute_loss(out, images, criterion, cfg), base)
                del out, base

                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                stats, step = train_epoch(cfg, model, [(images, None)] * 4, criterion,
                                          optimizer, None, device, 6, False)
                self.assertEqual(step, 8)
                # Completed steps 6 and 7 have scales 0.2 and 0.0, each repeated twice.
                self.assertAlmostEqual(stats[2], 1 if n == 2 else 0.1)
                self.assertTrue(np.isfinite(stats).all())
                if n == 4:
                    stats, step = train_epoch(cfg, model, [(images, None)] * 4, criterion,
                                              optimizer, None, device, step, False)
                    self.assertAlmostEqual(stats[3], 0.0125)
                    writer = Mock()
                    settings["csv_log_path"] = Path(tmp) / "training_log.csv"
                    log_epoch(writer, settings, 0, stats, (0.1, 0.1), 1, 1e-4, device, None, model)
                    with settings["csv_log_path"].open() as log:
                        self.assertAlmostEqual(float(next(csv.DictReader(log))["v5_kd_weight"]), 0.0125)
                    writer.add_scalar.assert_any_call("v5/kd_weight", stats[3], 0)
                save_epoch(cfg, model, optimizer, None, 0, step, 0.1, 0.1, True)
                restored = build_model(cfg).to(device)
                opt = torch.optim.AdamW(restored.parameters(), lr=1e-4)
                self.assertEqual(resume(cfg, restored, opt, None), (1, step, 0.1))
                if n in (2, 3):
                    torch.testing.assert_close(restored.local.weight, model.local.weight)
                infer = build_model(cfg, inference=True).to(device).eval()
                self.assertFalse(hasattr(infer, "local"))
                load_inference(infer, Path(tmp) / "best_model.pth", cfg)
                with torch.no_grad():
                    expected = model.eval()(images)
                    self.assertEqual(set(expected), {"output"})
                    torch.testing.assert_close(infer(images), expected)
                cfg.V5_CONFIG["kd_decay_end" if n == 4 else "decay_end"] = 0.95
                with self.assertRaisesRegex(ValueError, "V5_CONFIG"):
                    resume(cfg, restored, opt, None)
        self.assertEqual(len(paths), 4)

    def test_rejects_frozen_optics_and_invalid_settings(self):
        cfg = config(3)
        cfg.MODEL_CONFIG["fixed_teacher_and_onn"] = True
        with self.assertRaisesRegex(ValueError, "trainable ONN"):
            build_model(cfg)
        for args in (dict(decay_start=0.8), dict(kd_decay_start=0.95), dict(kd_decay_end=1.1),
                     dict(local_weight=-1), dict(calibration_interval=0)):
            with self.assertRaises(ValueError):
                V5Config(**args)

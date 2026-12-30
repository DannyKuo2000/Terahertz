"""V5 ablations, optimizer-step schedule and training-only local supervision."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from checkpoints import load_inference, resume, save_epoch
from experiment import load_config
from loss import build_criterion, compute_loss
from model.model_factory import build_model
from model.optical_supervision import LocalSupervision, V5Config, scale_teacher_gradient
from train import train_epoch


def config(number):
    return load_config(f"config_lists/NAFNet_V5_{number}_config.py")


class OpticalSupervisionTests(unittest.TestCase):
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
        for n in (1, 2, 3):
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
                if n != 1:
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
                save_epoch(cfg, model, optimizer, None, 0, step, 0.1, 0.1, True)
                restored = build_model(cfg).to(device)
                opt = torch.optim.AdamW(restored.parameters(), lr=1e-4)
                self.assertEqual(resume(cfg, restored, opt, None), (1, 8, 0.1))
                if n != 1:
                    torch.testing.assert_close(restored.local.weight, model.local.weight)
                infer = build_model(cfg, inference=True).to(device).eval()
                self.assertFalse(hasattr(infer, "local"))
                load_inference(infer, Path(tmp) / "best_model.pth", cfg)
                with torch.no_grad():
                    expected = model.eval()(images)
                    self.assertEqual(set(expected), {"output"})
                    torch.testing.assert_close(infer(images), expected)
                cfg.V5_CONFIG["decay_end"] = 0.9
                with self.assertRaisesRegex(ValueError, "V5_CONFIG"):
                    resume(cfg, restored, opt, None)
        self.assertEqual(len(paths), 3)

    def test_rejects_frozen_optics_and_invalid_settings(self):
        cfg = config(3)
        cfg.MODEL_CONFIG["fixed_teacher_and_onn"] = True
        with self.assertRaisesRegex(ValueError, "trainable ONN"):
            build_model(cfg)
        for args in (dict(decay_start=0.8), dict(local_weight=-1), dict(calibration_interval=0)):
            with self.assertRaises(ValueError):
                V5Config(**args)

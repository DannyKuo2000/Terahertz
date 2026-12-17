"""Run with python -m unittest discover -s tests -p test_experiments.py."""
import tempfile
import unittest
from pathlib import Path

import torch

from checkpoints import initialize_teacher, load_inference, resume, save_epoch
from experiment import load_config, run_paths, save_config
from loss import build_criterion, compute_loss
from model.model_factory import build_model
from train import build_scheduler


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg.MODEL_CONFIG.update(model_name="Restormer", training_mode="standard",
                                     fixed_teacher_and_onn=False)
        self.cfg.TRAINING_CONFIG.update(use_shift_consistency=False, resume_training=False)
        self.cfg.TEACHER_CONFIG.update(feature_distillation_weight=0.05, distillation_loss_weight=0.0)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg.TRAINING_CONFIG.update(checkpoints_weights_save_dir=str(self.root),
                                        resume_checkpoint_path=str(self.root / "last_checkpoint.pth"))
        self.images = torch.rand(1, 1, 100, 100)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.images = self.images.to(self.device)

    def model(self, inference=False):
        return build_model(self.cfg, inference=inference).to(self.device)

    def test_paths_and_snapshot(self):
        directories = set()
        for mode, fixed in [("standard", False), ("teacher_only", False),
                            ("teacher_student", False), ("teacher_student", True)]:
            options = dict(self.cfg.MODEL_CONFIG, training_mode=mode, fixed_teacher_and_onn=fixed)
            training, testing = run_paths(options)
            self.assertEqual(training["checkpoints_weights_save_dir"], testing["weight_save_dir"])
            directories.add(testing["weight_save_dir"])
        self.assertEqual(len(directories), 4)
        cfg = load_config(force_mode="teacher_student")
        path = self.root / "snapshot.py"
        save_config(cfg, path)
        restored = load_config(path)
        self.assertEqual(restored.MODEL_CONFIG, cfg.MODEL_CONFIG)
        self.assertEqual(restored.TESTING_CONFIG, cfg.TESTING_CONFIG)

    def test_standard_models(self):
        for name in ("Restormer", "NAFNet", "SwinIR", "MPRNet", "FFTformer"):
            with self.subTest(name=name):
                self.cfg.MODEL_CONFIG.update(model_name=name)
                model = self.model()
                outputs = model(self.images)
                loss = compute_loss(outputs, self.images, build_criterion(self.cfg), self.cfg)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(outputs["output"].shape, self.images.shape)
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_frozen_teacher_and_resume(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(training_mode="teacher_only")
        teacher = self.model()
        teacher_path = self.root / "teacher.pth"
        torch.save(teacher.state_dict(), teacher_path)
        cfg.TEACHER_CONFIG["teacher_checkpoint_path"] = str(teacher_path)
        cfg.MODEL_CONFIG.update(training_mode="teacher_student", fixed_teacher_and_onn=True)
        model = self.model()
        initialize_teacher(model, cfg)
        model.train()
        self.assertFalse(model.decoder.teacher.training)
        outputs = model(self.images)
        self.assertEqual(len(outputs["features"]), 8)
        for feature, aligned in outputs["features"].values():
            self.assertEqual(feature.shape, aligned.shape)
        optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        scheduler = build_scheduler(optimizer, cfg.TRAINING_CONFIG)
        compute_loss(outputs, self.images, build_criterion(cfg), cfg).backward()
        self.assertTrue(all(p.grad is None for m in model.frozen_modules() for p in m.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.decoder.teacher_feature_projections.parameters()))
        optimizer.step()
        save_epoch(cfg, model, optimizer, scheduler, 0, 1, 0.2, 0.2, True)
        restored = self.model()
        self.assertEqual(resume(cfg, restored, optimizer, scheduler), (1, 1, 0.2))
        student = self.model(inference=True)
        load_inference(student, self.root / "best_model.pth", cfg)
        self.assertFalse(hasattr(student.decoder, "teacher"))
        with torch.no_grad():
            expected = model.eval()(self.images)["output"]
            torch.testing.assert_close(restored.eval()(self.images)["output"], expected)
            torch.testing.assert_close(student.eval()(self.images)["output"], expected)

    def test_output_only_distillation(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(model_name="NAFNet", training_mode="teacher_student")
        with self.assertRaisesRegex(ValueError, "feature_distillation_weight"):
            self.model()
        cfg.TEACHER_CONFIG.update(feature_distillation_weight=0.0, distillation_loss_weight=0.2)
        model = self.model()
        outputs = model(self.images)
        self.assertFalse(outputs["features"])
        compute_loss(outputs, self.images, build_criterion(cfg), cfg).backward()
        self.assertTrue(any(p.grad is not None for p in model.decoder.teacher.parameters()))

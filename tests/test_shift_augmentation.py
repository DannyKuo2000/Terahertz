import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch
from torch import nn
from torch.utils.data import TensorDataset

from checkpoints import resume, save_epoch
from experiment import load_config
from loss import build_criterion
from model.model_factory import build_model
from shared_training_utils import log_epoch
from shift_augmentation import (SHIFT_KEYS, check_shift_settings, random_shift, shift_generator,
                                validate_shifts, validation_subset)
from train import train_epoch


class Echo(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, step=0):
        self.seen = x
        y = self.scale * x
        return dict(output=y, teacher=y, teacher_alpha=1.0, features={})


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("config_lists/NAFNet_V6_1_config.py")
        self.x = torch.zeros(64, 1, 9, 9)
        self.x[:, :, 4, 4] = 1
        self.device = torch.device("cpu")

    def test_recipe(self):
        cfg = self.cfg
        ref = load_config("config_lists/NAFNet_V5_1_config.py")
        for key in ("NAFNET_CONFIG", "V5_CONFIG", "TEACHER_CONFIG", "ENCODER_CONFIG", "DATASET_CONFIG"):
            self.assertEqual(getattr(cfg, key), getattr(ref, key))
        self.assertNotEqual(cfg.TRAINING_CONFIG["writer_save_path"], ref.TRAINING_CONFIG["writer_save_path"])
        self.assertFalse(cfg.TRAINING_CONFIG["resume_training"])
        self.assertEqual(cfg.TRAINING_CONFIG["global_batch_size"] * cfg.TRAINING_CONFIG["grad_accum_steps"], 200)
        model = build_model(cfg)
        self.assertTrue(model.schedule_teacher)
        self.assertFalse(model.schedule_kd)
        self.assertIsNone(model.local)
        self.assertEqual(model.feature_weight, 0.05)
        with self.assertRaisesRegex(ValueError, "shift_probability"):
            check_shift_settings(dict(cfg.V6_CONFIG, shift_probability=1.1))

    def test_independent_shifts_no_wrap_and_separate_rng(self):
        state = torch.get_rng_state()
        def sample(step):
            return random_shift(self.x, 0.5, shift_generator(self.device, 42, step))
        y = sample(10)
        self.assertTrue(torch.equal(y, sample(10)))
        self.assertFalse(torch.equal(y, sample(11)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(set(map(tuple, y.nonzero()[:, 2:].tolist())),
                         {(4, 4), (4, 3), (4, 5), (3, 4), (5, 4)})
        self.assertTrue(torch.equal(y.sum((1, 2, 3)), torch.ones(len(y))))
        edges = torch.zeros_like(self.x)
        edges[:, :, 0, 0] = 1
        moved = random_shift(edges, 1, shift_generator(self.device, 42, 0))
        self.assertFalse(moved[..., -1, :].any() or moved[..., -1].any())

    def test_training_shifts_both_targets_and_psnr(self):
        self.cfg.V6_CONFIG["shift_probability"] = 1
        model = Echo()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        stats, step = train_epoch(self.cfg, model, [(self.x, None)], build_criterion(self.cfg),
                                  opt, None, self.device, 0, False)
        self.assertEqual(step, 1)
        self.assertEqual(stats, (0, 0, 1))
        self.assertFalse(model.seen[:, :, 4, 4].any())
        self.assertTrue(self.x[:, :, 4, 4].all())

    def test_fixed_subset_and_changed_pixels(self):
        self.x[0, 0, 1, 2] = 1
        ds = TensorDataset(self.x)
        subset = validation_subset(ds, 63, 122)
        self.assertTrue(torch.equal(subset, self.x[1:]))
        with self.assertRaisesRegex(ValueError, "clear"):
            validation_subset(ds, 64, 122)
        model = Echo()
        scores = validate_shifts(model, subset, 20, self.device)
        self.assertEqual(scores["shift/right1_follow_pct"], 100)
        self.assertEqual(scores["shift/2px_PSNR"], math.inf)
        model.scale.data.zero_()
        scores = validate_shifts(model, subset, 20, self.device)
        self.assertEqual(scores["shift/right1_follow_pct"], 50)
        for key in SHIFT_KEYS[:-1]:
            self.assertAlmostEqual(scores[key], 10 * math.log10(81))

    def test_sparse_logs_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = self.cfg.TRAINING_CONFIG
            path = Path(tmp) / "log.csv"
            settings.update(csv_log_path=path, checkpoints_weights_save_dir=tmp)
            writer, model = Mock(), Echo()
            for epoch, value in enumerate([None, 15.0]):
                log_epoch(writer, settings, epoch, (1, 1), (1, 1), 1, 0.1, self.device, None,
                          model, dict.fromkeys(SHIFT_KEYS, value))
            with path.open() as f:
                self.assertEqual([r["shift_1px_PSNR"] for r in csv.DictReader(f)], ["", "15.0"])
            self.assertEqual([c.args[1:] for c in writer.add_scalar.call_args_list
                              if c.args[0] == "shift/1px_PSNR"], [(15.0, 1)])
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            save_epoch(self.cfg, model, optimizer, None, 1, 10, 0.2, 0.1, False)
            self.assertEqual(resume(self.cfg, model, optimizer, None), (2, 10, 0.1))
            self.cfg.V6_CONFIG["shift_probability"] = 0
            with self.assertRaisesRegex(ValueError, "shift_probability"):
                resume(self.cfg, model, optimizer, None)

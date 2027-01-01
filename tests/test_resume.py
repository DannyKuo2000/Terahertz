"""Exercise resume decisions with tiny checkpoints and isolated log directories."""
import tempfile
import unittest
from pathlib import Path

import torch

from checkpoints import resume_path, save_epoch
from experiment import load_config
from train import build_scheduler, prepare_training, tensorboard_purge_step


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "original"
        self.cfg = load_config()
        self.cfg.MODEL_CONFIG.update(training_mode="standard", fixed_teacher_and_onn=False)
        self.settings = self.cfg.TRAINING_CONFIG
        self.settings.update(
            checkpoints_weights_save_dir=str(self.root), writer_save_path=str(self.root / "runs"),
            resume_training=True, resume_checkpoint_path="last", resume_learning_rate=None,
            reset_scheduler_on_resume=False, tensorboard_purge_step="auto", max_iterations=12,
            epochs=20, scheduler_type="CosineAnnealingLR", use_scheduler=True,
            scheduler_params=dict(T_max="auto", eta_min=1e-6),
        )
        self.model = torch.nn.Linear(1, 1)
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        scheduler = build_scheduler(opt, self.settings)
        self.assertEqual(scheduler.T_max, 12)
        for _ in range(5):
            opt.zero_grad()
            self.model(torch.ones(1, 1)).sum().backward()
            opt.step()
            scheduler.step()
        self.lr = opt.param_groups[0]["lr"]
        save_epoch(self.cfg, self.model, opt, scheduler, 2, 5, 0.1, 0.1, True)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.009)

    def test_continue_original_schedule(self):
        start, step, best, scheduler = prepare_training(self.cfg, self.model, self.opt)
        self.assertEqual((start, step, best), (3, 5, 0.1))
        self.assertEqual((scheduler.T_max, scheduler.last_epoch), (12, 5))
        self.assertEqual(self.opt.param_groups[0]["lr"], self.lr)
        self.assertEqual(self.opt.state[self.model.weight]["step"].item(), 5)

    def test_disable_history_keeps_best_and_last(self):
        root = self.root.parent / "size_comparison"
        self.settings.update(checkpoints_weights_save_dir=str(root), save_best_history=False)
        save_epoch(self.cfg, self.model, self.opt, None, 2, 5, 0.1, 0.1, True)
        save_epoch(self.cfg, self.model, self.opt, None, 3, 6, 0.2, 0.1, False)
        self.assertEqual({p.name for p in root.iterdir()}, {
            "best_model.pth", "best_checkpoint.pth", "last_model.pth", "last_checkpoint.pth"})
        for tag, step in [("best", 5), ("last", 6)]:
            state = torch.load(root / f"{tag}_checkpoint.pth", map_location="cpu", weights_only=False)
            self.assertEqual(state["global_step"], step)

    def test_restart_at_override_lr_until_cumulative_limit(self):
        self.settings.update(resume_checkpoint_path="best", max_iterations=15,
                             reset_scheduler_on_resume=True, resume_learning_rate=0.0003)
        self.assertEqual(resume_path(self.settings), self.root / "best_checkpoint.pth")
        start, step, _, scheduler = prepare_training(self.cfg, self.model, self.opt)
        self.assertEqual((start, step, scheduler.T_max, scheduler.last_epoch), (3, 5, 10, 0))
        self.assertEqual(scheduler.base_lrs, [0.0003])
        self.assertEqual(self.settings["scheduler_params"]["T_max"], "auto")
        self.assertEqual(self.opt.state[self.model.weight]["step"].item(), 5)
        for _ in range(10):
            self.opt.step()
            scheduler.step()
        self.assertAlmostEqual(self.opt.param_groups[0]["lr"], 1e-6)

    def test_manual_period_and_no_scheduler(self):
        self.settings["reset_scheduler_on_resume"] = True
        self.settings["scheduler_params"]["T_max"] = 6
        _, _, _, scheduler = prepare_training(self.cfg, self.model, self.opt)
        self.assertEqual(scheduler.T_max, 6)
        self.assertEqual(scheduler.base_lrs, [self.lr])
        self.settings["use_scheduler"] = False
        self.assertIsNone(prepare_training(self.cfg, self.model, self.opt)[3])

    def test_completed_run_stops_before_logging(self):
        self.settings.update(max_iterations=5, reset_scheduler_on_resume=True)
        with self.assertRaisesRegex(ValueError, "max_iterations"):
            prepare_training(self.cfg, self.model, self.opt)
        self.assertFalse(Path(self.settings["writer_save_path"]).exists())

    def test_purge_boundary_and_branch(self):
        log = Path(self.settings["writer_save_path"])
        self.assertIsNone(tensorboard_purge_step(self.settings, 336))
        log.mkdir()
        (log / "events.out.tfevents.old").touch()
        self.assertEqual(tensorboard_purge_step(self.settings, 336), 336)
        checkpoint = next((self.root / "checkpoints").glob("*.pth"))
        self.settings["resume_checkpoint_path"] = str(checkpoint.relative_to(self.root.parent))
        self.assertEqual(resume_path(self.settings), checkpoint)
        self.assertEqual(tensorboard_purge_step(self.settings, 336), 336)
        self.settings["checkpoints_weights_save_dir"] = str(self.root.parent / "new_run")
        self.assertIsNone(tensorboard_purge_step(self.settings, 336))
        self.settings["tensorboard_purge_step"] = 0
        self.assertEqual(tensorboard_purge_step(self.settings, 336), 0)
        self.settings["tensorboard_purge_step"] = None
        self.assertIsNone(tensorboard_purge_step(self.settings, 336))
        self.settings["tensorboard_purge_step"] = -1
        with self.assertRaisesRegex(ValueError, "tensorboard_purge_step"):
            tensorboard_purge_step(self.settings, 336)
        self.settings["resume_training"] = False
        self.assertIsNone(tensorboard_purge_step(self.settings, 0))

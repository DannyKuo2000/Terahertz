"""Run with python -m unittest discover -s tests -p test_experiments.py."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import torch

from checkpoints import (initialize_teacher, load_inference, load_intensity_decoder, load_student_checkpoint,
                         resume, save_epoch)
from experiment import load_config, run_name, run_paths, save_config
from loss import build_criterion, compute_loss, loss_names
from model.model_factory import build_model
from train import build_scheduler, train_epoch


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg.MODEL_CONFIG.update(model_name="Restormer", teacher_model_name="auto", training_mode="standard",
                                     fixed_teacher_and_onn=False)
        self.cfg.TRAINING_CONFIG.update(use_shift_consistency=False, resume_training=False)
        self.cfg.TRAINING_CONFIG.update(loss="L1", student_loss="MSE", teacher_loss="MSE",
                                        feature_distillation_loss="L1", output_distillation_loss="L1")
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
                            ("teacher_student", False), ("teacher_student", True),
                            ("teacher_student_v2", False), ("teacher_student_v2", True),
                            ("teacher_student_v3", False), ("teacher_student_v3", True),
                            ("teacher_student_v4", False), ("teacher_student_v4", True)]:
            options = dict(self.cfg.MODEL_CONFIG, training_mode=mode, fixed_teacher_and_onn=fixed)
            training, testing = run_paths(options)
            self.assertEqual(training["checkpoints_weights_save_dir"], testing["weight_save_dir"])
            directories.add(testing["weight_save_dir"])
        self.assertEqual(len(directories), 10)
        options = dict(self.cfg.MODEL_CONFIG, model_name="NAFNet", training_mode="teacher_student")
        legacy = dict(options)
        del legacy["teacher_model_name"]
        self.assertEqual(run_name(legacy), run_name(dict(options, teacher_model_name="Restormer")))
        self.assertNotEqual(run_name(legacy), run_name(options))
        self.assertTrue(run_name(dict(options, training_mode="teacher_only")).startswith("NAFNet_teacher_only_"))
        cfg = load_config(force_mode="teacher_student")
        path = self.root / "snapshot.py"
        save_config(cfg, path)
        restored = load_config(path)
        self.assertEqual(restored.MODEL_CONFIG, cfg.MODEL_CONFIG)
        self.assertEqual(restored.TESTING_CONFIG, cfg.TESTING_CONFIG)

    def test_server_config_without_decoder_settings(self):
        import runpy
        from model.model_factory import build_decoder

        path = self.root / "server.py"
        snapshot = self.root / "saved.py"
        for name, count in (("concertormer", 460187), ("aclnet", 460316)):
            with self.subTest(name=name):
                path.write_text(f"MODEL_CONFIG = dict(model_name={name!r}, training_mode='standard')\n",
                                encoding="utf-8")
                cfg = load_config(path)
                net = build_decoder(cfg)
                self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), count)
                save_config(cfg, snapshot)
                key = name.upper() + "_CONFIG"
                self.assertEqual(runpy.run_path(str(snapshot))[key], getattr(cfg, key))
                path.write_text(path.read_text(encoding="utf-8") + f"{key} = dict(custom=True)\n",
                                encoding="utf-8")
                self.assertEqual(getattr(load_config(path), key), dict(custom=True))

    def test_standard_models(self):
        for name in ("Restormer", "NAFNet", "SwinIR", "MPRNet", "FFTformer", "Concertormer", "ACLNet"):
            with self.subTest(name=name):
                self.cfg.MODEL_CONFIG.update(model_name=name)
                model = self.model()
                outputs = model(self.images)
                loss = compute_loss(outputs, self.images, build_criterion(self.cfg), self.cfg)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(outputs["output"].shape, self.images.shape)
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    @torch.no_grad()
    def test_recent_decoders_padding_and_reload(self):
        from model.model_factory import build_decoder

        for name in ("Concertormer", "ACLNet"):
            with self.subTest(name=name):
                self.cfg.MODEL_CONFIG.update(model_name=name)
                decoder = build_decoder(self.cfg).eval()
                # Swap axes without changing the number of attention windows.
                for h, w in ((61, 110), (110, 61), (3, 3)):
                    x = torch.rand(1, 1, h, w)
                    y = decoder(x)
                    self.assertEqual(y.shape, x.shape)
                    fresh = build_decoder(self.cfg).eval()
                    fresh.load_state_dict(decoder.state_dict())
                    torch.testing.assert_close(fresh(x), y)

    def test_frozen_teacher_and_resume(self):
        self.check_frozen_teacher_and_resume(8)

    def test_missing_optical_weights_only_for_stateless_encoder(self):
        decoder = torch.nn.Linear(2, 1)
        state = {"decoder.student." + key: value for key, value in decoder.state_dict().items()}
        load_student_checkpoint(state, torch.nn.Identity(), decoder)
        with self.assertRaisesRegex(KeyError, "encoder"):
            load_student_checkpoint(state, torch.nn.Linear(2, 2), decoder)

    def test_frozen_nafnet_and_resume(self):
        self.cfg.MODEL_CONFIG.update(model_name="NAFNet")
        self.check_frozen_teacher_and_resume(9)

    def test_frozen_nafnet_v2_and_resume(self):
        self.cfg.MODEL_CONFIG.update(model_name="NAFNet")
        self.check_frozen_teacher_and_resume(9, "teacher_student_v2")

    def test_frozen_nafnet_v3_and_resume(self):
        self.cfg.MODEL_CONFIG.update(model_name="NAFNet")
        self.cfg.V3_CONFIG = {}
        self.check_frozen_teacher_and_resume(9, "teacher_student_v3")

    def test_frozen_nafnet_v4_and_resume(self):
        self.cfg.MODEL_CONFIG.update(model_name="NAFNet")
        self.cfg.V4_CONFIG = {}
        self.check_frozen_teacher_and_resume(9, "teacher_student_v4")

    def check_frozen_teacher_and_resume(self, stage_count, mode="teacher_student"):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(training_mode="teacher_only")
        teacher = self.model()
        teacher_path = self.root / "teacher.pth"
        torch.save(teacher.state_dict(), teacher_path)
        cfg.TEACHER_CONFIG["teacher_checkpoint_path"] = str(teacher_path)
        cfg.MODEL_CONFIG.update(training_mode=mode, fixed_teacher_and_onn=True)
        model = self.model()
        initialize_teacher(model, cfg)
        model.train()
        self.assertFalse(model.decoder.teacher.training)
        outputs = model(self.images)
        self.assertEqual(len(outputs["features"]), stage_count)
        with torch.no_grad():
            torch.testing.assert_close(outputs["teacher"], teacher.eval()(self.images)["output"])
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
        if stage_count == 9:
            cfg.TRAINING_CONFIG["student_loss"] = "L1"
            self.assertEqual(resume(cfg, restored, optimizer, scheduler), (1, 1, float("inf")))
            cfg.TRAINING_CONFIG["student_loss"] = "MSE"
            cfg.MODEL_CONFIG["teacher_model_name"] = "Restormer"
            with self.assertRaisesRegex(ValueError, "teacher_model_name"):
                resume(cfg, restored, optimizer, scheduler)
            cfg.MODEL_CONFIG["teacher_model_name"] = "auto"
        student = self.model(inference=True)
        load_inference(student, self.root / "best_model.pth", cfg)
        self.assertFalse(hasattr(student.decoder, "teacher"))
        with torch.no_grad():
            expected = model.eval()(self.images)["output"]
            torch.testing.assert_close(restored.eval()(self.images)["output"], expected)
            torch.testing.assert_close(student.eval()(self.images)["output"], expected)
            if mode in ("teacher_student_v2", "teacher_student_v3", "teacher_student_v4"):
                from latent_occlusion_analysis import ModelAdapter
                path = self.root / "last_checkpoint.pth"
                adapter = ModelAdapter(cfg, path, self.device, {"model_type": "student"})
                intensity = adapter.encode(self.images)
                torch.testing.assert_close(adapter.decode(intensity), expected)
                decoder = load_intensity_decoder(cfg, path, self.device)
                self.assertFalse(hasattr(decoder, "encoder"))
                torch.testing.assert_close(decoder(intensity), expected)
                key = mode.split("_")[-1].upper() + "_CONFIG"
                getattr(cfg, key)["center_strength"] = 2.0
                with self.assertRaisesRegex(ValueError, key):
                    load_intensity_decoder(cfg, path)
                with self.assertRaisesRegex(ValueError, key):
                    resume(cfg, restored, optimizer, scheduler)

    def test_v3_late_fusion_preserves_v1_distillation(self):
        cfg = load_config("config_lists/NAFNet_V3_config.py")
        torch.manual_seed(42)
        model = build_model(cfg).to(self.device)
        student = model.decoder.student
        branch = student.interaction
        self.assertFalse(hasattr(model.decoder.teacher, "interaction"))
        self.assertEqual(branch.gamma.count_nonzero(), 0)
        self.assertGreater(branch.readout.weight.norm(), 0)

        # Use the same optical phase initialization (NumPy) and shared torch weights.
        original = load_config("config_lists/NAFNet_V3_config.py")
        original.MODEL_CONFIG["training_mode"] = "teacher_student"
        torch.manual_seed(42)
        v1 = build_model(original).to(self.device)
        v1.encoder.load_state_dict(model.encoder.state_dict())
        with torch.no_grad():
            reference = v1(self.images)
            expected = compute_loss(reference, self.images, build_criterion(original), original)
        outputs = model(self.images)
        self.assertEqual(outputs.keys(), reference.keys())
        self.assertEqual(len(outputs["features"]), 9)
        torch.testing.assert_close(outputs["output"], reference["output"])
        torch.testing.assert_close(outputs["teacher"], reference["teacher"])
        loss = compute_loss(outputs, self.images, build_criterion(cfg), cfg)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(branch.gamma.grad.norm(), 0)
        self.assertEqual(branch.readout.weight.grad.count_nonzero(), 0)
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                            for p in model.parameters() if p.requires_grad))

        # Change only gamma. Neither the nine captured tensors nor their targets may change.
        with torch.no_grad():
            branch.gamma.fill_(0.1)
        model.zero_grad(set_to_none=True)
        fused = model(self.images)
        self.assertGreater((fused["output"] - reference["output"]).abs().max(), 0)
        for name, pair in fused["features"].items():
            torch.testing.assert_close(pair, reference["features"][name])
        compute_loss(fused, self.images, build_criterion(cfg), cfg).backward()
        for p in (branch.readout.weight, branch.query.weight, branch.value.weight):
            self.assertGreater(p.grad.norm(), 0)

        # Zeroing the final convolution leaves exactly the untouched global skip.
        with torch.no_grad():
            ending = student.decoder.backbone.ending
            ending.weight.zero_()
            ending.bias.zero_()
            x = torch.rand(2, 1, 97, 103, device=self.device)
            torch.testing.assert_close(student(x), x, rtol=0, atol=0)

    def test_v3_requires_nafnet_and_has_independent_defaults(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(training_mode="teacher_student_v3")
        with self.assertRaisesRegex(ValueError, "NAFNet Student"):
            self.model(inference=True)
        cfg.MODEL_CONFIG.update(model_name="NAFNet")
        cfg.NAFNET_CONFIG.update(width=4)
        vars(cfg).pop("V3_CONFIG", None)
        cfg.V2_CONFIG.update(dim=16)
        branch = self.model(inference=True).decoder.interaction
        self.assertEqual(branch.options.dim, 32)
        self.assertEqual(branch.gamma.shape, (1, 4, 1, 1))

    def test_v4_fusion_and_distillation(self):
        cfg = load_config("config_lists/NAFNet_V4_config.py")
        torch.manual_seed(42)
        model = build_model(cfg).to(self.device)
        branch = model.decoder.student.interaction
        self.assertEqual(sum(p.numel() for p in branch.parameters()), 8256)
        self.assertFalse(hasattr(model.decoder.teacher, "interaction"))
        original = load_config("config_lists/NAFNet_V4_config.py", force_mode="teacher_student")
        torch.manual_seed(42)
        v1 = build_model(original).to(self.device)
        v1.encoder.load_state_dict(model.encoder.state_dict())
        with torch.no_grad():
            reference = v1(self.images)
        out = model(self.images)
        self.assertEqual(len(out["features"]), 9)
        torch.testing.assert_close(out, reference)
        compute_loss(out, self.images, build_criterion(cfg), cfg).backward()
        self.assertGreater(branch.gamma.grad.norm(), 0)
        self.assertEqual(branch.optical.weight.grad.count_nonzero(), 0)
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                            for p in model.parameters() if p.requires_grad))

        with torch.no_grad():
            branch.gamma.fill_(0.01)
        fused = model(self.images)
        for i in (1, 2, 3):
            key = f"encoder_level{i}"
            torch.testing.assert_close(fused["features"][key], reference["features"][key])
        s, t = fused["features"]["encoder_level4"]
        self.assertEqual(s.shape[1:], (64, 14, 14))
        self.assertGreater((s - reference["features"]["encoder_level4"][0]).abs().max(), 0)
        torch.testing.assert_close(t, reference["features"]["encoder_level4"][1])
        for objective in ((s-t).abs().mean(), (fused["output"]-self.images).square().mean()):
            grads = torch.autograd.grad(objective, tuple(branch.parameters()), retain_graph=True)
            for grad in grads:
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm(), 0)

    def test_v4_requires_e4(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(training_mode="teacher_student_v4")
        with self.assertRaisesRegex(ValueError, "NAFNet Student"):
            self.model(inference=True)
        cfg.MODEL_CONFIG.update(model_name="NAFNet")
        cfg.NAFNET_CONFIG.update(enc_blk_nums=[1, 2, 2, 1])
        with self.assertRaisesRegex(ValueError, "two blocks"):
            self.model(inference=True)

    def test_joint_v2_cross_architecture(self):
        del self.cfg.V2_CONFIG  # A server config can opt in with just the mode.
        for name in ("MPRNet", "Concertormer", "ACLNet"):
            with self.subTest(name=name):
                self.check_joint_v2_cross_architecture(name)

    def check_joint_v2_cross_architecture(self, name):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(model_name=name, training_mode="teacher_student_v2")
        model = self.model()
        outputs = model(self.images)
        self.assertEqual(list(outputs["features"]), ["full_resolution"])
        s, t = outputs["features"]["full_resolution"]
        self.assertEqual(s.shape, t.shape)
        self.assertEqual(s.shape[-2:], self.images.shape[-2:])
        criterion = build_criterion(cfg)
        expected = (outputs["output"] - self.images).square().mean() + (outputs["teacher"] - self.images).square().mean()
        expected += 0.05 * (s - t).abs().mean()
        expected += 0.01 * outputs["relation_loss"] + 0.005 * outputs["stage_relation_loss"]
        loss = compute_loss(outputs, self.images, criterion, cfg)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                            for p in model.parameters() if p.requires_grad))

    def test_v2_stage_supervision_without_projections(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(model_name="NAFNet", training_mode="teacher_student_v2")
        cfg.TEACHER_CONFIG.update(feature_distillation_weight=0)
        cfg.V2_CONFIG = dict(residual_scale=0., relation_weight=0.)
        cfg.TRAINING_CONFIG.update(grad_accum_steps=1, max_iterations=2)
        model = self.model()
        self.assertFalse(model.decoder.teacher_feature_projections)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        stats, step = train_epoch(cfg, model, [(self.images, None)] * 2,
                                  build_criterion(cfg), optimizer, None, self.device, 0, False)
        self.assertEqual(step, 2)
        self.assertEqual(stats[2], 0)
        self.assertGreater(stats[3], 0)
        self.assertTrue(torch.isfinite(torch.tensor(stats)).all())

    def test_progress_psnr_uses_running_pixel_mse(self):
        class ZeroModel(torch.nn.Linear):
            def forward(self, x):
                return {"output": super().forward(x)}

        model = ZeroModel(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        # Uneven batches, L1 loss and an iteration cap. The final batch must be skipped.
        loader = [(torch.tensor([[0.5], [0.5]]), None), (torch.ones(1, 1), None)] * 2
        self.cfg.TRAINING_CONFIG.update(grad_accum_steps=2, max_iterations=11)
        stream = io.StringIO()
        with redirect_stderr(stream):
            stats, step = train_epoch(self.cfg, model, loader, build_criterion(self.cfg),
                                      optimizer, None, torch.device("cpu"), 10, True)
        self.assertEqual(step, 11)
        self.assertEqual(stats[1], 0.5)
        self.assertIn("2/2", stream.getvalue())
        self.assertIn("train_PSNR=3.01 dB", stream.getvalue())

    def test_nafnet_feature_distillation(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(model_name="NAFNet", training_mode="teacher_student")
        cfg.TEACHER_CONFIG.update(teacher_nafnet=dict(width=12, middle_blk_num=1))
        model = self.model()
        decoder = model.decoder
        self.assertEqual(decoder.teacher.backbone.intro.in_channels, 3)
        self.assertEqual(decoder.student.backbone.intro.in_channels, 1)
        self.assertEqual(decoder.teacher_feature_projections["middle_blks"].in_channels, 12 * 16)
        outputs = model(self.images)
        pairs = outputs["features"]
        self.assertEqual(list(pairs), ["encoder_level1", "encoder_level2", "encoder_level3",
                                      "encoder_level4", "middle_blks", "decoder_level4",
                                      "decoder_level3", "decoder_level2", "decoder_level1"])
        criterion = build_criterion(cfg)
        feature_loss = sum((s - t).abs().mean() for s, t in pairs.values()) / len(pairs)
        loss = compute_loss(outputs, self.images, criterion, cfg)
        torch.testing.assert_close(loss, (outputs["output"] - self.images).square().mean()
                                   + (outputs["teacher"] - self.images).square().mean() + 0.05 * feature_loss)
        feature_loss.backward(retain_graph=True)
        self.assertIsNone(decoder.teacher.backbone.intro.weight.grad)
        self.assertGreater(decoder.student.backbone.intro.weight.grad.abs().sum().item(), 0)
        for project in decoder.teacher_feature_projections.values():
            self.assertGreater(project.weight.grad.abs().sum().item(), 0)
        model.zero_grad(set_to_none=True)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))

    def test_nafnet_stage_count_mismatch(self):
        self.cfg.MODEL_CONFIG.update(model_name="NAFNet", training_mode="teacher_student")
        self.cfg.TEACHER_CONFIG.update(teacher_nafnet=dict(enc_blk_nums=[1, 1], dec_blk_nums=[1, 1]))
        with self.assertRaisesRegex(ValueError, "same number"):
            self.model()

    def test_independent_distillation_losses(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(training_mode="teacher_student")
        cfg.TEACHER_CONFIG.update(teacher_loss_weight=2, feature_distillation_weight=3,
                                  distillation_loss_weight=4)
        student = torch.tensor([2.], requires_grad=True)
        teacher = torch.tensor([5.], requires_grad=True)
        target = torch.zeros_like(student)
        outputs = dict(output=student, teacher=teacher, features={"stage": (student, torch.tensor([6.]))})
        # Absolute errors for student, teacher, feature, output are 2, 5, 4, 3.
        for key, delta in [("student_loss", 2), ("teacher_loss", 40),
                           ("feature_distillation_loss", 36), ("output_distillation_loss", 24)]:
            with self.subTest(key=key):
                for name in loss_names(cfg):
                    cfg.TRAINING_CONFIG[name] = "MSE" if name == key else "L1"
                criterion = build_criterion(cfg)
                self.assertEqual(criterion(student, target).item(), 4 if key == "student_loss" else 2)
                self.assertEqual(compute_loss(outputs, target, criterion, cfg).item(), 36 + delta)
        cfg.MODEL_CONFIG["fixed_teacher_and_onn"] = True
        loss = compute_loss(outputs, target, criterion, cfg)
        self.assertEqual(loss.item(), 50)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNotNone(student.grad)

    def test_legacy_and_single_model_losses(self):
        cfg = self.cfg
        self.assertIsInstance(build_criterion(cfg), torch.nn.L1Loss)
        cfg.MODEL_CONFIG.update(training_mode="teacher_only")
        self.assertIsInstance(build_criterion(cfg), torch.nn.MSELoss)
        cfg.MODEL_CONFIG.update(training_mode="teacher_student")
        cfg.TRAINING_CONFIG["feature_distillation_loss"] = "invalid"
        with self.assertRaisesRegex(ValueError, "feature_distillation_loss"):
            build_criterion(cfg)
        for name in ("student_loss", "teacher_loss", "feature_distillation_loss", "output_distillation_loss"):
            cfg.TRAINING_CONFIG.pop(name)
        self.assertEqual(set(loss_names(cfg).values()), {"L1"})
        cfg.TRAINING_CONFIG.update(loss="MSE", teacher_loss="L1")
        self.assertEqual(loss_names(cfg), dict(student_loss="MSE", teacher_loss="L1",
                                               feature_distillation_loss="MSE", output_distillation_loss="MSE"))

    def test_explicit_nafnet_teacher_with_restormer_student(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(teacher_model_name="NAFNet", training_mode="teacher_student")
        with self.assertRaisesRegex(ValueError, "feature_distillation_weight"):
            self.model()
        cfg.TEACHER_CONFIG.update(feature_distillation_weight=0.0, distillation_loss_weight=0.05)
        model = self.model()
        self.assertEqual(model.decoder.teacher.backbone.intro.in_channels, 3)
        outputs = model(self.images)
        self.assertFalse(outputs["features"])
        compute_loss(outputs, self.images, build_criterion(cfg), cfg).backward()
        self.assertIsNotNone(model.decoder.teacher.backbone.intro.weight.grad)

    def test_output_only_distillation(self):
        cfg = self.cfg
        cfg.MODEL_CONFIG.update(model_name="NAFNet", training_mode="teacher_student")
        del cfg.MODEL_CONFIG["teacher_model_name"]  # Archived runs used a Restormer teacher.
        with self.assertRaisesRegex(ValueError, "feature_distillation_weight"):
            self.model()
        cfg.TEACHER_CONFIG.update(feature_distillation_weight=0.0, distillation_loss_weight=0.2)
        model = self.model()
        outputs = model(self.images)
        self.assertFalse(outputs["features"])
        compute_loss(outputs, self.images, build_criterion(cfg), cfg).backward()
        self.assertTrue(any(p.grad is not None for p in model.decoder.teacher.parameters()))

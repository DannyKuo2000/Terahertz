"""Run python -m unittest discover -s tests -p test_update_experiments.py."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from update_experiments import ROOT, Workbook, main, test_scores as read_scores, training_stats


class ExperimentSyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = SimpleNamespace(TRAINING_CONFIG={})

    def test_restart_replaces_superseded_epochs(self):
        path = self.root / "training_log.csv"
        path.write_text(
            "epoch,val_loss,epoch_time_sec,gpu_mem_allocated_mb,timestamp\n"
            "1,0.3,1200,1024,2026-12-01 10:00:00\n"
            "2,0.01,1200,4096,2026-12-01 10:20:00\n"
            "3,0.02,1200,4096,2026-12-01 10:40:00\n"
            "2,0.2,2400,2048,2026-12-01 11:30:00\n", encoding="utf-8")
        stats = training_stats(path)
        self.assertEqual(stats["最佳 Epoch"], 2)
        self.assertEqual(stats["總 Epoch"], 2)
        self.assertEqual(stats["訓練時間 (h)"], 1)
        self.assertEqual(stats["峰值顯存 (GiB)"], 2)
        self.assertNotIn("Best PSNR (dB)", stats)

    def test_metrics_and_checkpoint(self):
        legacy = self.root / "best_model.pth_metrics.json"
        legacy.write_text('{"MSE":0}', encoding="utf-8")
        self.assertEqual(read_scores(self.root, self.cfg), {"MSE": 0})
        path = self.root / "metrics.json"
        path.write_text('{"checkpoint":"last_model.pth","MSE":0.2}', encoding="utf-8")
        with self.assertRaises(ValueError):
            read_scores(self.root, self.cfg)
        path.write_text('{"PSNR":Infinity}', encoding="utf-8")
        with self.assertRaises(ValueError):
            read_scores(self.root, self.cfg)

    def sync(self, *args):
        with redirect_stdout(io.StringIO()):
            main(["--root", str(self.root), *args])

    @unittest.skipUnless((ROOT / "ExperimentsRecord_v2.xlsx").exists(), "local v2 workbook required")
    def test_new_backbone_and_expansion(self):
        book = Workbook((ROOT / "ExperimentsRecord_v2.xlsx").read_bytes())
        if "ACLNet" in book.sheets:
            self.skipTest("needs original four-backbone layout")
        summary_end = book.summary.last
        sheet = book.add_backbone("ACLNet")
        first = sheet.last + 1
        sheet.grow(20)
        book.summary.add_links(sheet, first)
        sheet.put(first, 2, "TEST001")
        sheet.put(first, 3, "New experiment")
        book.summary.promote(sheet, first)
        dest = self.root / "extended.xlsx"
        book.save(dest)
        new = Workbook(dest.read_bytes())
        self.assertEqual(new.summary.last, summary_end + first - 1 + 20 - 6)
        self.assertEqual(new.sheets["ACLNet"].read("H6"), "base_channel")
        self.assertEqual(new.sheets["ACLNet"].read(f"B{first}"), "TEST001")
        self.assertIn(f"$B${new.summary.last}".encode(), new.parts[new.summary.path])
        self.assertIn(b"<Types xmlns=", new.parts["[Content_Types].xml"])
        self.assertIn(b"<Relationships xmlns=", new.parts["xl/_rels/workbook.xml.rels"])

    @unittest.skipUnless((ROOT / "ExperimentsRecord_v2.xlsx").exists(), "local v2 workbook required")
    def test_workbook_round_trip(self):
        dest = self.root / "ExperimentsRecord_v2.xlsx"
        source = (ROOT / dest.name).read_bytes()
        dest.write_bytes(source)
        folder = self.root / "checkpoints_weights" / "NAFNet_unit_test"
        folder.mkdir(parents=True)
        config = ("MODEL_CONFIG = dict(model_name='NAFNet', training_mode='standard')\n"
                  "TRAINING_CONFIG = dict(global_batch_size=10, grad_accum_steps=2)\n"
                  "NAFNET_CONFIG = dict(width=8)\n")
        (folder / "config.py").write_text(config, encoding="utf-8")
        (folder / "resume_config.py").write_text(config.replace("width=8", "width=16"), encoding="utf-8")
        result = self.root / "results" / folder.name
        result.mkdir(parents=True)
        metrics = result / "metrics.json"
        metrics.write_text(json.dumps({"PSNR": 29.1, "SSIM": 0.95, "MSE": 0.01}))
        self.sync("--dry-run")
        self.assertEqual(source, dest.read_bytes())
        self.assertFalse((self.root / "experiment_backups").exists())
        lock = dest.with_name("~$" + dest.name)
        lock.touch()
        with self.assertRaises(PermissionError):
            self.sync()
        lock.unlink()
        self.sync()
        backup, = (self.root / "experiment_backups").glob("*.xlsx")
        self.assertEqual(source, backup.read_bytes())
        book = Workbook(dest.read_bytes())
        sheet = book.sheets["NAFNet"]
        row, = [i for i in sheet.rows if sheet.read(f"C{i}") == folder.name]
        identity = sheet.read(f"B{row}")
        self.assertEqual(sheet.read(f"H{row}"), "16")
        self.assertEqual(sheet.read(f"AU{row}"), "20")
        self.assertEqual(sheet.read(f"Q{row}"), "29.1")
        sheet.put(row, sheet.headers["結論"], "保留實驗結論")
        book.save(dest)
        metrics.write_text('{"PSNR":31.4}')
        self.sync()
        updated = dest.read_bytes()
        checked = Workbook(updated)
        sheet = checked.sheets["NAFNet"]
        self.assertEqual(sheet.read(f"B{row}"), identity)
        self.assertEqual(sheet.read(f"Q{row}"), "31.4")
        self.assertEqual(sheet.read(f"R{row}"), "0.95")
        self.assertEqual(sheet.read(f"AF{row}"), "保留實驗結論")
        self.assertEqual(checked.parts["xl/drawings/drawing1.xml"], book.parts["xl/drawings/drawing1.xml"])
        self.sync()
        self.assertEqual(updated, dest.read_bytes())


if __name__ == "__main__":
    unittest.main()


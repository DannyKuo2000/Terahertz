"""Common evaluation entry point for current and archived experiments."""
from functools import partial

import matplotlib
matplotlib.use("Agg")

from checkpoints import load_inference
from experiment import DISTILLATION_MODES, parse_config
from model.model_factory import build_model
from testing_analysis import run_model_test


def main(argv=None, **config_options):
    cfg = parse_config(argv, **config_options)
    mode = cfg.MODEL_CONFIG["training_mode"]
    label = "Student" if mode in DISTILLATION_MODES else (
        "Teacher" if mode == "teacher_only" else cfg.MODEL_CONFIG["model_name"])
    settings = dict(cfg.TESTING_CONFIG)
    if mode != "teacher_only":
        settings["show_teacher_input_channels"] = False
    if mode == "standard" and not cfg.AUTOENCODER_CONFIG.get("use_encoder", True):
        settings.update(save_latent_panel=False, save_frequency_domain_panels=False, onn_debug=False)
    print(f"[Test] {cfg.source} | {cfg.MODEL_CONFIG} | {settings['weight_save_dir']}")

    def load(model, path, device):
        load_inference(model, path, cfg)

    run_model_test(partial(build_model, cfg, inference=True), load,
                   cfg.DATASET_CONFIG, settings, label)


if __name__ == "__main__":
    main()

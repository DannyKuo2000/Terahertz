"""Load current or archived experiment settings without starting a training job."""
import argparse
import runpy
from pathlib import Path
from types import SimpleNamespace


V5_METRICS = {
    "teacher_student_v5_1": ("teacher_alpha",),
    "teacher_student_v5_2": ("teacher_alpha", "local_mse", "local_weight"),
    "teacher_student_v5_3": ("teacher_alpha", "local_mse", "local_weight"),
    "teacher_student_v5_4": ("teacher_alpha", "kd_weight"),
}
V5_MODES = tuple(V5_METRICS)
V6_1 = "teacher_student_v6_1"
# V6_1 keeps the V5_1 optical objective and changes only the training images.
OPTICAL_METRICS = {**V5_METRICS, V6_1: V5_METRICS["teacher_student_v5_1"]}
OPTICAL_MODES = tuple(OPTICAL_METRICS)
DISTILLATION_MODES = ("teacher_student", "teacher_student_v2", "teacher_student_v3", "teacher_student_v4", *OPTICAL_MODES)


def concertormer_defaults():
    return dict(width=8, ffn_expansion_factor=2, middle_blk_num=2, middle_heads=4,
                enc_blk_nums=[2, 1, 1], enc_heads=[1, 2, 2], dec_blk_nums=[1, 1, 1], dec_heads=[2, 2, 1])


def aclnet_defaults():
    return dict(base_channel=12, num_res=[3, 2, 4])


# Older server configs may name these decoders without defining their settings.
DECODER_DEFAULTS = {"CONCERTORMER_CONFIG": concertormer_defaults, "ACLNET_CONFIG": aclnet_defaults}


def teacher_model_name(options):
    # Archived configs without this option always used a Restormer teacher.
    name = options.get("teacher_model_name", "Restormer").lower()
    if name == "auto":
        name = "nafnet" if options["model_name"].lower() == "nafnet" else "restormer"
    names = {"restormer": "Restormer", "nafnet": "NAFNet"}
    if name not in names:
        raise ValueError("teacher_model_name must be auto, Restormer or NAFNet")
    return names[name]


def run_name(options):
    mode = options["training_mode"]
    name = options["model_name"]
    if mode == "teacher_only":
        name = teacher_model_name(options)
    elif mode in DISTILLATION_MODES:
        teacher = teacher_model_name(options)
        if teacher != "Restormer":  # Keep existing Restormer teacher paths.
            mode += f"_{teacher}Teacher"
        if options.get("fixed_teacher_and_onn"):
            mode += "_fixed"
    return f"{name}_{mode}_{options['experiment_name']}"


def run_paths(options):
    name = run_name(options)
    root = f"./checkpoints_weights/{name}"
    training = dict(checkpoints_weights_save_dir=root, writer_save_path=f"runs/{name}",
                    csv_log_path=f"{root}/training_log.csv",
                    resume_checkpoint_path=f"{root}/last_checkpoint.pth")
    testing = dict(weight_save_dir=root, results_save_dir=f"./results/{name}")
    return training, testing


def load_config(path="config.py", *, force_mode=None):
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    if path.suffix != ".py":
        raise ValueError(f"Expected a Python config file, got {path}")
    module = runpy.run_path(str(path))
    cfg = SimpleNamespace(**{k: v for k, v in module.items() if k.isupper()})
    cfg.source = path
    for key, defaults in DECODER_DEFAULTS.items():
        if not hasattr(cfg, key):
            setattr(cfg, key, defaults())
    if not hasattr(cfg, "MODEL_CONFIG"):
        # Some standard archives also contain a dormant 261106 settings block.
        mode = "standard"
        if hasattr(cfg, "TEACHER_ONLY_CONFIG"):
            mode = "teacher_only"
        elif "_TS_" in path.stem or "_TS_" in str(cfg.TESTING_CONFIG["weight_save_dir"]):
            mode = "teacher_student"
        ts = getattr(cfg, "RESTORMER_261106_CONFIG", {})
        cfg.MODEL_CONFIG = dict(model_name="Restormer", training_mode=mode,
                                fixed_teacher_and_onn=ts.get("fixed_teacher_and_onn", False))
    cfg.mode_override = force_mode and cfg.MODEL_CONFIG["training_mode"] != force_mode
    if cfg.mode_override:
        if "MODEL_CONFIG" not in module:
            raise ValueError(f"{path} is not a {force_mode} configuration")
        cfg.MODEL_CONFIG = dict(cfg.MODEL_CONFIG, training_mode=force_mode)
        train, test = run_paths(cfg.MODEL_CONFIG)
        cfg.TRAINING_CONFIG.update(train)
        cfg.TESTING_CONFIG.update(test)
    return cfg


def save_config(cfg, path):
    """Keep the actual mode and paths when a legacy command overrides the file."""
    if cfg.source.resolve() == path.resolve():
        return
    source = cfg.source.read_text(encoding="utf-8-sig")
    # Pin resolved sizes so a later change in defaults cannot change a saved run.
    key = cfg.MODEL_CONFIG["model_name"].upper() + "_CONFIG"
    if key in DECODER_DEFAULTS:
        source += f"\n{key} = {getattr(cfg, key)!r}\n"
    if cfg.mode_override:
        source += f"\nMODEL_CONFIG = {cfg.MODEL_CONFIG!r}\n"
        source += "TRAIN_PATHS, TEST_PATHS = run_paths(MODEL_CONFIG)\n"
        source += "TRAINING_CONFIG.update(TRAIN_PATHS)\nTESTING_CONFIG.update(TEST_PATHS)\n"
    path.write_text(source, encoding="utf-8")


def parse_config(argv=None, *, training=False, force_mode=None, default="config.py"):
    parser = argparse.ArgumentParser(description="Run a THz reconstruction experiment")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", default=default, help="Python config file")
    source.add_argument("--config-name", help="Name in config_lists without _config.py")
    if training:
        parser.add_argument("--dry-run", action="store_true",
                            help="One synthetic forward/backward pass, no optimizer update or files")
    args = parser.parse_args(argv)
    path = f"config_lists/{args.config_name}_config.py" if args.config_name else args.config
    cfg = load_config(path, force_mode=force_mode)
    cfg.dry_run = getattr(args, "dry_run", False)
    return cfg

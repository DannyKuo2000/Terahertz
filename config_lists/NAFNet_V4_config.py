"""NAFNet V4 with the archived NAFNet teacher, optics and data split."""
import os

from config_lists import NAFNet_TS_NAFNetT_ONN_v1_config as base
from experiment import run_name, run_paths


MODEL_CONFIG = dict(model_name="NAFNet", teacher_model_name="NAFNet", training_mode="teacher_student_v4",
                    fixed_teacher_and_onn=False, experiment_name="ONN_v1")
TRAIN_PATHS, TEST_PATHS = run_paths(MODEL_CONFIG)
DATASET_CONFIG = base.DATASET_CONFIG
ENCODER_CONFIG = base.ENCODER_CONFIG
NAFNET_CONFIG = base.NAFNET_CONFIG
RESTORMER_CONFIG = base.RESTORMER_CONFIG
AUTOENCODER_CONFIG = base.AUTOENCODER_CONFIG
TEACHER_RUN = run_name(dict(MODEL_CONFIG, training_mode="teacher_only"))
TEACHER_CONFIG = dict(base.TEACHER_CONFIG, teacher_checkpoint_path=f"./checkpoints_weights/{TEACHER_RUN}/best_model.pth",
                      feature_distillation_weight=0.05, distillation_loss_weight=0.0)
# One token per E4 position. Reflection padding is excluded from optical affinities.
V4_CONFIG = dict(grid=14, patch_size=8, dim=32, center_strength=1.0, center_sigma=0.45,
                 local_sigma=1.875, global_mix=0.5, temperature=0.5, optical_mix=0.5)

# Effective batch 200. On one device split it into five smaller batches.
distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
TRAINING_CONFIG = {
    **base.TRAINING_CONFIG, **TRAIN_PATHS,
    "resume_training": False,
    "resume_checkpoint_path": "last",
    "tensorboard_purge_step": "auto",
    "distributed": distributed,
    "global_batch_size": 200 if distributed else 40,
    "grad_accum_steps": 1 if distributed else 5,
    "max_iterations": 500_000,
    "learning_rate": (200 / 40) ** 0.5 * 3e-4,
    "scheduler_params": {"T_max": "auto", "eta_min": 1e-6},
}
TESTING_CONFIG = {**base.TESTING_CONFIG, **TEST_PATHS, "distributed": distributed}

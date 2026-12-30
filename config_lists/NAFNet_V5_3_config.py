"""V5_3 / C: both teacher gradient scheduling and local intensity supervision."""
import os

from config_lists import NAFNet_TS_NAFNetT_ONN_v1_config as base
from experiment import run_paths

MODEL_CONFIG = dict(model_name="NAFNet", teacher_model_name="NAFNet", training_mode="teacher_student_v5_3",
                    fixed_teacher_and_onn=False, experiment_name="v1")
TRAIN_PATHS, TEST_PATHS = run_paths(MODEL_CONFIG)
DATASET_CONFIG = base.DATASET_CONFIG
ENCODER_CONFIG = base.ENCODER_CONFIG
NAFNET_CONFIG = base.NAFNET_CONFIG
RESTORMER_CONFIG = base.RESTORMER_CONFIG
AUTOENCODER_CONFIG = base.AUTOENCODER_CONFIG
TEACHER_CONFIG = base.TEACHER_CONFIG

# A/C use decay_start and decay_end. B/C use the local readout options.
V5_CONFIG = dict(decay_start=0.20, decay_end=0.70, local_channels=16, local_input_gain=100.0,
                 local_weight=None, local_grad_ratio=0.075, calibration_interval=500, max_local_weight=1.0)

distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
TRAINING_CONFIG = {
    **base.TRAINING_CONFIG, **TRAIN_PATHS,
    "model_seed": 42,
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

"""V5_4 / D uses the V5_1 recipe and fades feature KD after optical supervision."""
from config_lists import NAFNet_V5_1_config as base
from experiment import run_paths

MODEL_CONFIG = dict(base.MODEL_CONFIG, training_mode="teacher_student_v5_4")
TRAIN_PATHS, TEST_PATHS = run_paths(MODEL_CONFIG)
DATASET_CONFIG = base.DATASET_CONFIG
ENCODER_CONFIG = base.ENCODER_CONFIG
NAFNET_CONFIG = base.NAFNET_CONFIG
RESTORMER_CONFIG = base.RESTORMER_CONFIG
AUTOENCODER_CONFIG = base.AUTOENCODER_CONFIG
TEACHER_CONFIG = dict(base.TEACHER_CONFIG)
V5_CONFIG = dict(base.V5_CONFIG, kd_decay_start=0.70, kd_decay_end=0.90)
TRAINING_CONFIG = {
    **base.TRAINING_CONFIG, **TRAIN_PATHS,
    "resume_training": False,
    "resume_checkpoint_path": "last",
    "reset_scheduler_on_resume": False,
    "resume_learning_rate": None,
}
TESTING_CONFIG = {**base.TESTING_CONFIG, **TEST_PATHS}

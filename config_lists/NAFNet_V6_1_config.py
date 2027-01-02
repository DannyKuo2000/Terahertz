"""V6_1 uses V5_1 with paired one-pixel object and target shifts."""
from experiment import V6_1, load_config, run_paths

# Re-evaluate the V5_1 batch settings for the current WORLD_SIZE on every load.
base = load_config("config_lists/NAFNet_V5_1_config.py")

MODEL_CONFIG = dict(base.MODEL_CONFIG, training_mode=V6_1, experiment_name="ONN_v1")
TRAIN_PATHS, TEST_PATHS = run_paths(MODEL_CONFIG)
DATASET_CONFIG = base.DATASET_CONFIG
ENCODER_CONFIG = base.ENCODER_CONFIG
NAFNET_CONFIG = base.NAFNET_CONFIG
RESTORMER_CONFIG = base.RESTORMER_CONFIG
AUTOENCODER_CONFIG = base.AUTOENCODER_CONFIG
TEACHER_CONFIG = dict(base.TEACHER_CONFIG)
V5_CONFIG = dict(base.V5_CONFIG)
V6_CONFIG = dict(shift_probability=0.5, shift_val_interval=10, shift_val_samples=768,
                 shift_val_seed=122, shift_val_batch_size=64)
TRAINING_CONFIG = {
    **base.TRAINING_CONFIG, **TRAIN_PATHS,
    "resume_training": False,
    "resume_checkpoint_path": "last",
    "reset_scheduler_on_resume": False,
    "resume_learning_rate": None,
}
TESTING_CONFIG = {**base.TESTING_CONFIG, **TEST_PATHS}

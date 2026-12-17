"""
Shared protocol for latent_occlusion_analysis.py. Paths are relative to the project.

Use each experiment's ORIGINAL training config, including its optical layer order.
For historical checkpoints trained without OPTICAL_CHAIN, explicitly use legacy.
All enabled models must use the same DATASET_CONFIG and sample indices.
"""

ANALYSIS_CONFIG = {
    "output_dir": "latent_analysis/occlusion_comparison",
    "distributed": True,  # Plain python also works; torchrun distributes samples.
    "batch_size": 128,  # TOTAL across all GPUs, before expanding masked variants.
    "num_workers": 0,
    "sample_seed": 42,
    "sample_count": None,  # None means the entire test set.
    "sample_indices": None,  # Optional explicit original test-set indices.
    "grid_rows": 10,
    "grid_cols": 10,
    "fill_modes": ["zero", "patch_mean"],
    # patch_mean replaces each patch by its own per-channel spatial mean.
    # For complex fields this is a complex mean, not an intensity mean.
    "patches_per_forward": 4,  # Actual decoder batch <= per-GPU batch * this.
    "save_sample_count": 20,

    # Reuse single-patch predictions: no additional decoder forwards.
    "patch_to_output_enabled": True,
    "influence_region_ids": None,  # None = all latent patches.
    "influence_relative_threshold": 0.10,  # Affected pixel: change > max(abs floor, fraction * peak).
    "influence_absolute_threshold": 1e-6,
    "influence_save_region_maps": True,  # Dataset-average output map for every analyzed patch.

    # Additional joint-mask forwards; SAME pairs/images across models.
    "pairwise_enabled": True,
    "pairwise_sample_count": 500,  # None = all selected analysis images.
    "pairwise_seed": 1234,  # fixed at 1234
    "pairwise_pairs": None, 
    # "pairwise_pairs": [[0, 55], [2, 55], [4, 55], [6, 55], [8, 55], [11, 55], [13, 55], [15, 55], [17, 55], [19, 55],
    #                     [20, 55], [22, 55], [24, 55], [26, 55], [28, 55], [31, 55], [33, 55], [35, 55], [37, 55], [39, 55],
    #                     [40, 55], [42, 55], [44, 55], [46, 55], [48, 55], [50, 55], [52, 55], [54, 55], [56, 55], [58, 55],
    #                     [60, 55], [62, 55], [64, 55], [66, 55], [68, 55], [70, 55], [72, 55], [74, 55], [76, 55], [78, 55],
    #                     [80, 55], [82, 55], [84, 55], [86, 55], [88, 55], [90, 55], [92, 55], [94, 55], [96, 55], [98, 55]],  # Explicit IDs, e.g. [[12, 13], [12, 87]].
    "pairwise_pair_count": 4950,  # Used when pairs=None: mix neighbors and distant pairs.
    "pairwise_save_sample_count": 4,
    "pairwise_save_pair_count": 10,  # Panels for first N selected pairs per fill.
    "interaction_zero_tolerance": 1e-10,  # Sign fractions only; raw metrics are not clipped.
}

MODELS = [
    {
        "name": "TS_v4",
        "model_type": "student",
        "config_path": "config_lists/Restormer_ONN8LBlock_TS_v4_config.py",
        "checkpoint": "checkpoints_weights/Restormer_ONN8LBlock_TS_v4/best_model.pth",
        "optical_chain_mode": "from_config",
    },

    # Add further entries to compare models in ONE execution, for example:
    # {
    #     "name": "baseline",
    #     "model_type": "baseline",
    #     "config_path": "config_lists/your_baseline_config.py",
    #     "checkpoint": "checkpoints_weights/your_baseline/best_model.pth",
    #     "optical_chain_mode": "from_config",
    #     "decoder_module": "model.RestormerOfficial",
    #     # For HF models: "model.Restormer261021" (must match training).
    # },
    # {
    #     "name": "teacher",
    #     "model_type": "teacher",
    #     "config_path": "config_teacher_only.py",
    #     "checkpoint": "checkpoints_weights/your_teacher/best_model.pth",
    #     "optical_chain_mode": "from_config",
    # },
]

# Optional per-model extension for a different architecture/interface:
# "adapter_factory": "your_module:build_adapter"
# build_adapter(config_module, checkpoint_path, device, model_spec) must return
# an eval-mode object with encode(images), decode(latent), and latent_kind.
# It is responsible for strict checkpoint loading; no training scripts are imported.

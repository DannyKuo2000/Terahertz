"""
This is a special version of config.py for training the teacher model only, without the student model.
"""

# --------------------------------------------------
# Real Dataset Configuration
# --------------------------------------------------
DATASET_CONFIG = {
    # "dataset_name": "MNIST+EMNIST",   #! Options: "MNIST" | "FashionMNIST" | "EMNIST" | "Custom" | "MNIST+EMNIST"
    "dataset_name": "Custom",  #! Options: "MNIST" | "FashionMNIST" | "EMNIST" | "Custom" | "MNIST+EMNIST"
    # "dataset_name": "EMNIST",

    "emnist_split": "balanced",  #! dataset type of EMNIST: byclass, balanced, letter (only available in EMNIST or MNIST+EMNIST)
    "mnist_size": int(60000),  # size of mnist for training (only available in MNIST+EMNIST)
    "emnist_size": int(15000),  # size for emnist training (only available in MNIST+EMNIST)
    "emnist_test_ratio": 0.25,  # propotion of EMNIST dataset joined in test (only available in MNIST+EMNIST)
    "mnist_test_size": None,  # spare parameter
    "emnist_test_size": None,  # spare parameter
    "seed": 42,  # seed (only available in MNIST+EMNIST), using 42 as default
    "root": "./data/EMNIST_sample/100pixels_connected_PNG",  # Training/validation images for "Custom"
    "test_root": "./data/EMNIST_sample/100pixels_connected_test_PNG",
    # Optional independent testing images for "Custom".  This can be either an
    # image directory or one image file.  Set to None to retain the legacy
    # behavior of testing on ``root`` (not recommended, because it overlaps
    # with the training/validation source).
    
    
    "valid_ratio": 0.05,   #! propotion of validation
    "test_ratio": None ,    #! Currently unused; use test_root for an independent Custom test set
    "resize": 100, # resize shortest side to 128. e.g. 267 or None
    "center_crop": None, #(400, 400), # e.g. (400, 400) or None
    #! [未接上] dataset.py 未讀取此區塊；下列 rotation/affine 開關與參數目前不生效。
    "augmentation": {
        "use_random_rotation": False,
        "rotation_degrees": 0,
        "use_random_affine": False,
        "translate_ratio": (0, 0)
    }
}

# --------------------------------------------------
# Optical Encoder Configuration
# --------------------------------------------------
# Basic calculation: 
# ONN size: 0.00075 (m)
# simulation pixel size: 0.00075/4 (m) = 0.0001875 (m) (each ONN neuron used 4*4 simulation pixels)
# ONN size: 0.00075m = 0.75mm = 750um
# Camera pixel size: 0.000035 = 35um
# 35um * 384 = 0.01344m
# 35um * 288 = 0.01008m
ENCODER_CONFIG = {
    #====== Transformation for input image ======
    "transform_configs": [
        {
            "name": "InputTransform",
            "crop_size": None,  # crop size, e.g., (H, W)
            "resize_size": (100, 100),  # resize size, e.g., (H, W)

            "binary": False,  #! crop/resize 後是否二值化；ToTensor() 後使用 0~1
            "binary_threshold": 0.5,  # 約等同原始 0~255 灰階的 128

            "displace_size": (0, 0),#(int(30*3483/400), int(100*3483/400)),  # displace size, e.g., (H, W), down & right are positive
            "pad_size": (384, 384),  # pad size, e.g., (H, W)
        },
    ],


    #====== SourceLayer ======: length: 0.03m, size: 160, dx: 0.0001875
    "use_input": False,  # use input source
    "input": "other_data/NVLab260608/MultiSnap_2026-06-08_10-59-23_0265_0000.bmp",  # input source path
    "mode_source": "white",  # default source mode, e.g., "white" or "gaussian"
    "created_size": (512, 512),  # size of gaussian beam
    "source_is_intensity": True,
    "return_phases": False,  # Return phase tensors from material layers for phase-based losses

    "sigma": 0.3,  # sigma of gaussian
    "amplitude": 1.0,  # amplitude of gaussian, range: [0, 1]
    "center": (0.0, 0.0),  # center of gaussian(pixel)
    "rotation": 0.0,  # rotation of gaussian(angle)
    "aspect_ratio": 1.0,  # oval ratio

    "crop_size_source": None,
    "resize_size_source": (267, int(267*384/288)),
    "displace_size_source": None,
    "pad_size_source": (384, 384),


    #====== DiffractiveLayer ======
    # Ordered propagation segments between optical elements
    "diffractive_configs": [
        {
            "name": "ObjectToMaterial1",
            "z": 0.06,                  # distance (m)
            "dx": 0.00025,           # spatial resolution (m)
            "num_size": 384,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        {
            "name": "Material1ToMaterial2",
            "z": 0.06,                  # distance (m)
            "dx": 0.00025,           # spatial resolution (m)
            "num_size": 384,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        {
            "name": "Material2ToMaterial3",
            "z": 0.06,                  # distance (m)
            "dx": 0.00025,           # spatial resolution (m)
            "num_size": 384,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        {
            "name": "Material3ToLens1",
            "z": 0.306,                  # distance (m)
            "dx": 0.00025,           # spatial resolution (m)
            "num_size": 384,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        {
            "name": "Lens1ToLens2",
            "z": 0.408,
            "dx": 0.00025,
            "num_size": 384,
            "frequency": 0.2004e12,
            "refractive_index": 1,
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        {
            "name": "Lens2ToCamera",
            "z": 0.102,
            "dx": 0.00025,
            "num_size": 384,
            "frequency": 0.2004e12,
            "refractive_index": 1,
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
    ],
    
    #====== MaterialLayer ======
    "num_layers": 0,  #! [未使用] 不控制 material 層數；目前由 OPTICAL_CHAIN 指定，實際為 3 層。
    "material_configs": [
        {
            "name": "Material1",
            "num_size": 128*3,  # number of (ONN neurons * block_size)
            "block_size": (3, 3),  # simulation range of one ONN neuron
            "return_phases": False,  # Switch: return phases for manufacture loss calculation
            "attach_after_diffractive_index": 0,  # Insert after diffractive layer 0 (object -> material1)
        },
        {
            "name": "Material2",
            "num_size": 128*3,
            "block_size": (3, 3),
            "return_phases": False,
            "attach_after_diffractive_index": 1,  # Insert after diffractive layer 1 (material1 -> material2)
        },
        {
            "name": "Material3",
            "num_size": 128*3,
            "block_size": (3, 3),
            "return_phases": False,
            "attach_after_diffractive_index": 2,  # Insert after diffractive layer 2 (material2 -> material3)
        },
    ],

    # ====== Virtual CNN layer ======
    # A standard CNN preprocessor for comparison with phase-only ONN layers.
    "virtual_cnn_configs": [
        {
            "name": "VirtualCNN1",
            "in_channels": 1,
            "hidden_channels": 8,
            "out_channels": 1,
            "num_layers": 3,
            "kernel_size": 3,
            "bias": True,
        },
    ],

    #====== LensLayer ======
    # Each lens needs its own config because a 4F system can use different focal lengths/apertures.
    # The lens grid must match the propagated field grid: num_size_lens == num_size_diffractive.
    "wavelength": 2.998e8 / 0.2004e12,
    "lens_configs": [
        {   # simulation range: dx * num_size
            "name": "Lens1",
            "focal_length": 0.306,
            "dx": 0.00025,
            "num_size": 384,
            "pupil_type": "circular",
            "pupil_radius": 0.0508, # 0.05 # radius usually in inches
            "pupil_width": None,
            "phase_model": "exact", # high NA: exact, NA ~ sin(arctan(r/f))
            "mode": "forward",
            "outside": "zero",
            "frame": False,
            "frame_inner": None,
            "frame_outer": None,
        },
        {
            "name": "Lens2",
            "focal_length": 0.102,
            "dx": 0.00025,
            "num_size": 384, 
            "pupil_type": "circular",
            "pupil_radius": 0.0508, # 0.025 # radius usually in inches
            "pupil_width": None,
            "phase_model": "exact",
            "mode": "forward",
            "outside": "zero",
            "frame": False,
            "frame_inner": None,
            "frame_outer": None,
        },
    ],


    #====== SensorLayer ======
    "active_sensor": True, # switch

    "crop_size": (33.3333, 33.3333), #(67.2, 67.2), #(288*2, 384*2),
    "sensor_displacement": (0, 0),

    "sensor_psf_enabled": False, # switch, PSF (thermal diffusion)
    "sensor_psf_sigma": 1.0,
    "sensor_psf_kernel_size": 9, 

    "use_target_resize": 100,  # force resize to target size after cropping, if None, would use the pitch ratio below
    "simulation_pitch": 150,  # in um (micrometer)
    "target_pitch": 35,  # in um (micrometer)

    "bin_size": 1,
    "flip": True,

    #====== SensorNoiseLayer ======
    "active_sensor_noise": False, # Switch
    "blur_kernel_size": 15,
    "blur_sigma": 5,
    "gray_mean": 0.6,     # background gray mean
    "gray_sigma": 0.02,   # background gray std
    "gray_ratio": 0.55,   # background mixed ratio
    "noise_std": 10/255,  # Gaussian noise std


    #====== Final Process ====== simulate as Brightness and Contrast
    #! [實際行為] ONN.forward 在每一個 layer 後套用 gain/bias，並非只套用最終輸出。
    "gain": 1, 
    "bias": 0/255, # should between 0 ~ 1, e.g. 0.001, 1/255
    "noise_level": 0,  #! [未接上] ONN 只儲存此值，forward 未使用；SensorNoiseLayer 另用 noise_std。
}


# --------------------------------------------------
# Optical Chain Configuration
# --------------------------------------------------
# This chain controls the execution order of the optical simulation.
# You can reorder, insert, or remove layers here without changing model code.
OPTICAL_CHAIN = [
    # {"type": "source", "name": "SourceLayer"},
    # {"type": "diffractive", "name": "ObjectToLens1", "index": 0},
    # {"type": "lens", "name": "Lens1", "index": 0},
    # {"type": "diffractive", "name": "Lens1ToLens2", "index": 1},
    # {"type": "lens", "name": "Lens2", "index": 1},
    # {"type": "diffractive", "name": "Lens2ToCamera", "index": 2},
    # {"type": "sensor", "name": "SensorLayer"},
    {"type": "source", "name": "SourceLayer"},
    {"type": "diffractive", "name": "ObjectToMaterial1", "index": 0},
    {"type": "material", "name": "Material1", "index": 0},
    {"type": "diffractive", "name": "Material1ToMaterial2", "index": 1},
    {"type": "material", "name": "Material2", "index": 1},
    {"type": "diffractive", "name": "Material2ToMaterial3", "index": 2},
    {"type": "material", "name": "Material3", "index": 2},
    {"type": "diffractive", "name": "Material3ToLens1", "index": 3},
    {"type": "lens", "name": "Lens1", "index": 0},
    {"type": "diffractive", "name": "Lens1ToLens2", "index": 4},
    {"type": "lens", "name": "Lens2", "index": 1},
    {"type": "diffractive", "name": "Lens2ToCamera", "index": 5},
    {"type": "sensor", "name": "SensorLayer"},
]
ENCODER_CONFIG["OPTICAL_CHAIN"] = OPTICAL_CHAIN  #! Make the declarative chain available to ONN(config=ENCODER_CONFIG).

# --------------------------------------------------
# Restormer Configuration
# --------------------------------------------------
#! Important: need to change the right Restormer model in train.py and test.py
RESTORMER_CONFIG = {
    # alignment and downsampling padding
    "padding_factor": 8,
    "use_input_padding": True,   # Pad input only when the spatial size is not divisible by padding_factor
    "output_crop_size": 100,     # Center-crop the final output to this size; set to None to disable
    
    # I/O
    "inp_channels": 1,               # input channel number（gray=1，RGB=3）
    "out_channels": 1,               # output channel number

    # Embedding & Blocks
    "dim": 8,                 # initial dim
    # "dim": 48,
    # "num_blocks": [4, 6, 6, 8],      # number of each RestormerBlock
    "num_blocks": [2, 3, 3, 4],
    "num_refinement_blocks": 3,
    "heads":  [1, 2, 4, 8],      # number of Multi-head Attention of each RestormerBlock

    # Feed-forward setup
    "ffn_expansion_factor": 2.66,    # GDFN expansion factor
    "bias": False,
    "LayerNorm_type": "WithBias",  # "WithBias" or "BiasFree"
    "dual_pixel_task": False,

    # Training Stability
    # "layerscale_init": 1e-2,         # LayerScale initail value（stable in small value）
    # "with_global_residual": True,    # switch of global residual (input+output)
    # Normalization
    # "eps": 1e-6                      # LayerNorm2d epsilon
}

# --------------------------------------------------
# Autoencoder Configuration
# --------------------------------------------------
#! [未接上] train_teacher_only.py 雖 import 此區塊，但 TeacherOnlyAutoencoder 未讀取其中開關。
AUTOENCODER_CONFIG = {
    "use_encoder": True, # switch
    "use_decoder": True, # switch
    "return_phases": True, #! [未使用] 不會控制 teacher-only 的回傳格式，也不會啟用 phase loss。
}

#! [TEACHER-STUDENT-261106] Begin: Integrated teacher/student configuration
RESTORMER_261106_CONFIG = dict(RESTORMER_CONFIG)
RESTORMER_261106_CONFIG.update({
    "teacher_use_energy": True,  # False: amplitude; True: intensity=amplitude**2. Phase channels stay unchanged.
    "teacher_dim": 8,  #! dim in each layer: teacher_dim, teacher_dim*2, teacher_dim*4, teacher_dim*8
    # Attention heads for teacher at levels 1/2/3/latent.
    # Each value must divide the corresponding teacher channel count.
    "teacher_heads": [1, 2, 4, 8],  #! each head should be factors of teacher_dim, teacher_dim*2, teacher_dim*4, teacher_dim*8
    "teacher_num_blocks": [4, 6, 6, 8],
    "teacher_num_refinement_blocks": 3,
    #! [未使用於 teacher-only] 下列 loss 權重供 teacher/student 流程使用；
    #! train_teacher_only.py 直接令 loss = teacher_loss，未讀取這三欄。
    "teacher_loss_weight": 1.0,
    "distillation_loss_weight": 0.0,
    "feature_distillation_weight": 0.05,
})
#! [TEACHER-STUDENT-261106] End: Integrated teacher/student configuration

#! [TEACHER-ONLY] Configuration consumed by train_teacher_only.py.
TEACHER_ONLY_CONFIG = dict(RESTORMER_261106_CONFIG)
TEACHER_ONLY_CONFIG.update({
    "teacher_only": True,  #! [識別欄位] train_teacher_only.py 未讀取；改 False 不會切換成 teacher/student 訓練。
})

# --------------------------------------------------
# Training Configuration
# --------------------------------------------------
TRAINING_CONFIG = {    
    # ====== Save path & model setting ======
    "checkpoints_weights_save_dir": "./checkpoints_weights/TeacherOnly_v2",  #! check before training. e.g. ./checkpoints_weights/{run_file_name}
    "writer_save_path": "runs/TeacherOnly_v2",  #! check before training. TensorBoard save path, e.g. runs/{run_file_name}
    "csv_log_enabled": True,  # Enable CSV logging for per-epoch metrics  #! close to improve training speed
    "csv_log_path": "./checkpoints_weights/TeacherOnly_v2/training_log.csv",  #! check before trainging. CSV log file path
    "best_model_name": "best_model.pth",  # Filename for the best model weights
    "last_model_name": "last_model.pth",  # Filename for the latest model weights
    "best_checkpoint_name": "best_checkpoint.pth",  # Filename for the best full checkpoint
    "last_checkpoint_name": "last_checkpoint.pth",  # Filename for the latest full checkpoint
    
    # ====== TensorBoard setting ======  #! close or reduce to improve training speed
    "tb_log_lr": True,  # Log learning rate to TensorBoard  
    "tb_log_epoch_time": True,  # Log epoch duration to TensorBoard  
    "tb_log_gpu_memory": True,  # Log GPU memory usage to TensorBoard  
    "tb_log_recon_every_n_epochs": 10,  # Log reconstruction images every N epochs
    "tb_log_recon_num_images": 8,  # Number of images to log for reconstruction visualization


    # ====== Resume training ======
    "resume_training": False,  #! switch, if want to start trainging from checkpoint
    "resume_checkpoint_path": "./checkpoints_weights/TeacherOnly_v2/checkpoints/epoch460_loss0.0034_20261115_020058.pth",  #! full checkpoint
    
    "reset_scheduler_on_resume": False,  #! restart scheduler from resume_learning_rate
    "resume_learning_rate": 1e-7,  # override checkpoint LR after loading
    "tensorboard_purge_step": 461,  # checkpoint epoch367 resumes at epoch368
    
    # ====== Experiments hyperparameters ======
    # === Debug ===
    #! [未接上] train_teacher_only.py 的 profiling 程式碼被註解；下列兩欄目前不生效。
    "enable_profiling": False,  # extra info: para number, runtime  #! This would consume a lot of computation
    "profile_steps": 0,  # how many iteration to print out extra info

    # === Parallel ===
    "distributed": True,  #!
    "num_workers": 3,  # using 0 in single GPU
    
    # === Memory and Time Optimization ===
    #! [未接上] train_teacher_only.py 未啟用 AMP；use_amp=True 也不會啟用 autocast/GradScaler。
    "use_amp": False,  #! Automatic Mixed Precision (AMP): for reduction calculation cost and memory. This may cause training error in optical simulation
    "grad_accum_steps": 1,  # number of mini batches  #!
    
    # === Training hyperparameters ===
    "global_batch_size": 200,  #!
    "epochs": 5000,
    "max_iterations": 650_000,  #! Warning: need to change T_max in scheduler_params below if you change this value
    # "max_iterations": 1_500_000,  #! Warning: need to change T_max in scheduler_params below if you change this value

    # loss
    "loss": "L1",

    # Optimizer
    "optimizer": "AdamW",
    "learning_rate": 3*3e-4,  # original learning rate: 3e-4
    "optimizer_params": {  # params for AdamW
        "betas": (0.9, 0.999),
        "weight_decay": 1e-4,
    },

    # Scheduler
    "use_scheduler": True,
    "scheduler_type": "CosineAnnealingLR",
    "scheduler_params": {
        # "T_max": 1_500_000,  # how many scheduler.step() to reach "eta_min"
        "T_max": 650_000,
        "eta_min": 5*1e-8,  # original eta_min: 1e-6,
    },

    # ====== Phase Local Contrast loss =======
    #! [未接上] train_teacher_only.py 未呼叫 local_contrast_loss 或將其加入總 loss。
    #! 此區塊的 return_phases/plc_loss_weight/plc_sigma/use_weight/loss_mode 目前全部不生效。
    #! 此處 return_phases 不同於 ENCODER_CONFIG 的回傳格式開關。
    "return_phases": False,  # add Phase local contrast loss. Switch
    "plc_loss_weight": 1e-4,  # loss weight of phase local contrast loss
    "plc_sigma": 100,  # std
    "use_weight": True,
    "loss_mode": "margin",  # "margin": Margin-based Gradient Loss, "mean"
    #"margin":  # for margin mode only

    #! Small input translation robustness training
    #! [未接上] train_teacher_only.py 未讀取此區塊；下列三個 shift 欄位目前全部不生效。
    "use_shift_consistency": False,  #! Switch
    "shift_consistency_max_pixels": 5,
    "shift_consistency_target": "shifted_ground_truth",  #! [未使用] 此欄位不會改變訓練目標。
}

# --------------------------------------------------
# Testing Configuration
# --------------------------------------------------
TESTING_CONFIG = {    
    # === Parallel ===
    "distributed": True,  # Multi-GPU with torchrun; plain python uses one device.
    "num_workers": 0,  # using 0 in single GPU
    "batch_size": 128,  # Global total across all GPUs; must divide evenly by GPU count.

    # === Binary-output evaluation ===
    #!  When enabled, reconstruction output is thresholded before MSE/PSNR/SSIM.
    "binary_output_for_metrics": False,  
    "binary_threshold": 0.5,

    # # load config
    "weight_save_dir": './checkpoints_weights/TeacherOnly_v2',  # Used by test_teacher_only.py
    "weight_save_name": 'best_model.pth',

    # Model input shift test: (vertical, horizontal), in pixels.
    # Set both values to 0 to keep the normal test behavior.
    "input_shift": (0, 0),  #! translate the ONN input image

    # save config
    "results_save_dir": './results/TeacherOnly_v2',  # Used by test_teacher_only.py
    # "results_save_dir": './results/Restormer_TeacherOnly_v2_analysis',  #! check before testing.
    "results_save_name_suffix": '_metrics.json',
    "save_first_n_reconstructions": 10,
    "save_frequency_domain_panels": True,  # save frequency domain comparison
    "fixed_comparison_seed": 42,
    "fixed_comparison_count": 10,
    "save_mse_ranked_panels": True,  # generate MSE-ranked panels for the best, middle, and worst reconstructions
    "save_mse_best_panel": True,  
    "save_mse_middle_panel": True,
    "save_mse_bottom_panel": True,
    "mse_panel_size": 30,  # maximum number of images to include in each MSE-ranked panel
    "mse_best_quantile_range": [0.0, 0.1],
    "mse_middle_quantile_range": [0.45, 0.55],
    "mse_bottom_quantile_range": [0.9, 1.0],
    "save_mse_ranked_csv": True,
    "save_psnr_distribution_table": True,
    "save_psnr_distribution_histogram": True,
    "psnr_bin_edges": [10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35, 37.5, 40, 42.5, 45, 47.5, 50, 52.5, 55],
    "psnr_quantile_points": [0.1, 0.25, 0.5, 0.75, 0.9],

    # ONN debug
    "onn_debug": True, # print each layer of encoder (including ONN). Switch
    "ONN_input_select": "fix",  # fix or random
    "ONN_input_idx": 0,  # if fixxed select, input the image number
    "seed": None,  # if randomly select, choose a seed
}

# --------------------------------------------------
# Latent Analysis Configuration
# --------------------------------------------------
LATENT_ANALYSIS_CONFIG = {    
    # === Parallel ===
    "distributed": False,
    "num_workers": 0,  # using 0 in single GPU
    "batch_size": 128,

    # load config
    "weight_save_dir": './checkpoints_weights/TeacherOnly_v2',  #! check before analyzing. e.g.: ./checkpoints_weights/{run_name}/weights
    "weight_save_name": 'best_model.pth',

    # save config
    "results_save_dir": './latent_analysis/TeacherOnly_v2_analysis1',  #! check before analyzing.
    "results_save_name_suffix": '_metrics.json',

    # latent analysis modes
    "analysis_modes": [
        # "mask_outer",
        # "mask_center",
        "ring_by_ring",
        # "random_mask",
    ],

    # shared mask ratios for mask_outer / mask_center / random_mask
    "mask_ratios": [
        # 0.01,
        # 0.02,
        # 0.03,
        # 0.04,
        # 0.05,
        # 0.06,
        # 0.07,
        # 0.08,
        # 0.09,
        # 0.10,
        # 0.111,
        # 0.112,
        # 0.113,
        # 0.114,
        # 0.115,
        # 0.116,
        # 0.117,
        0.1180,
        0.1185,
        0.1190,
        0.1195,
        0.1200,
        0.1205,  
        0.1210,
        0.1215,
        0.1220,
        0.1225,
        0.1230,
        0.1235,
        0.1240,
        0.1245,
        0.1250,
        0.1255,
        0.126,
        # 0.127,
        # 0.128,
        # 0.129,
        # 0.130,
        # 0.131,
        # 0.132,
        # 0.133,
        # 0.134,
        # 0.135,
        # 0.136,
        # 0.137,
        # 0.138,
        # 0.139,
        # 0.140,
        # 0.141,
        # 0.142,
        # 0.143,
        # 0.144,
        # 0.145,
        # 0.146,
        # 0.147,
        # 0.148,
        # 0.149, 
        # 0.150,
        # 0.151,
        # 0.152,
        # 0.153,
        # 0.154,
        # 0.155,
        # 0.156,
        # 0.157,
        # 0.158,
        # 0.159,
        # 0.160,
    ],

    # ring-by-ring settings
    # larger ring number means outer ring, smaller ring number means inner ring.
    "ring_num": 60,
    "ring_mask_steps": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                        21, 22, 23, 24, 25, 26, 27, 28, 29, 30], # ring numbers to be masked in each step
    
    # Optional explicit ring combinations, e.g. [[7], [6, 7], [5, 6, 7]]
    # If None, the code uses cumulative outer-ring masking from ring_mask_steps.
    "ring_mask_patterns": None, #[[15, 16, 17], [16, 17], [17]],  # None,

    # random mask control
    "mask_seed": 1234,

    # visualization control
    "visualize_samples": 20,
    "save_sample_panels": True,
    "save_mask_previews": True,
    "save_metric_curves": True,
}


# --------------------------------------------------
# Latent Analysis V2 Configuration
# --------------------------------------------------
LATENT_ANALYSIS_V2_CONFIG = {
    **LATENT_ANALYSIS_CONFIG,

    # analysis name
    "analysis_name": "region_heatmap",

    # latent space partition
    "region_rows": 8,
    "region_cols": 8,

    # If None, analyze all regions.
    # If provided, only these region ids will be analyzed.
    # Region ids are assigned in row-major order.
    "region_ids_to_analyze": None,

    # heatmap metrics to save
    # supported: delta_psnr, delta_mse, relative_mse, delta_ssim, masked_psnr,
    # masked_mse, masked_ssim, recon_diff_l1, recon_diff_mse
    "heatmap_metrics": [
        "delta_psnr",
        "delta_mse",
        "relative_mse",
        "recon_diff_l1",
    ],

    # visualization control
    "annotate_heatmap": False,
    "save_baseline_panel": True,
    "save_region_previews": True,
    "preview_region_limit": 6,
    "preview_region_ids": None,
    "save_output_diff_maps": True,
    "save_output_diff_maps_limit": 6,

    # whether to save per-region JSON files
    "save_region_json": True,
}

'''
| Training Details | Restormer | NAFNet | SwinIR | MPRNet | FFTformer |
|---|---|---|---|---|---|
| Optimizer | AdamW | Adam | Adam | Adam | Adam |
| Initial LR | 3e-4 | 1e-3 | 2e-4 | 2e-4 | 1e-3 |
| Minimum LR | 1e-6 | 1e-6 | 1.25e-5 | 1e-6 | 1e-7 |
| Scheduler | Cosine | Cosine | MultiStep | Cosine | Cosine |
| Batch size | 64 → 8 | 64 | 8 | 16 | 16 |
| Iterations | 300K | 400K | 1,600K | 400K | 600K |
| Patch size | 128 → 384 | 256 | 128 | 256 | 256 |
| Progressive learning | ✅ | ❌ | ❌ | ❌ | ❌ |
'''
import os
from copy import deepcopy
from math import gcd

from experiment import OPTICAL_MODES, V6_1, run_name, run_paths

# 改這裡即可切換 train.py 和 test.py。不同模型與模式自動分開存檔。
MODEL_CONFIG = {
    "model_name": "NAFNet",           # Restormer | NAFNet | SwinIR | MPRNet | FFTformer
    # standard | teacher_only | teacher_student | teacher_student_v2/v3/v4
    # 直接填 "v5_1" / "v5_2" / "v5_3" / "v5_4" / "v6_1"，然後執行 python train.py
    "training_mode": "v6_1",
    "teacher_model_name": "NAFNet",     # auto | Restormer | NAFNet，auto 在 model_name 為 NAFNet 時用 NAFNet，其餘用 Restormer
    "fixed_teacher_and_onn": False,    # 兩種蒸餾模式共用，第二階段才開啟
    "experiment_name": "ONN_v1",  # 同模型重跑新實驗請改版本
}
if "teacher_student_" + MODEL_CONFIG["training_mode"] in OPTICAL_MODES:
    MODEL_CONFIG["training_mode"] = "teacher_student_" + MODEL_CONFIG["training_mode"]
_v5 = MODEL_CONFIG["training_mode"] in OPTICAL_MODES  # V6_1 共用 V5 的光學與訓練設定
_v5_single = _v5 and int(os.environ.get("WORLD_SIZE", 1)) == 1
_v5_4 = MODEL_CONFIG["training_mode"] == "teacher_student_v5_4"
_v6_1 = MODEL_CONFIG["training_mode"] == V6_1

# 只有 V6_1 使用。每張圖在進 ONN 前平移，平移後的圖同時作為 GT。
V6_CONFIG = {
    "shift_probability": 0.5,  # 其餘保留原圖。平移時上、下、左、右各等機率 1 px，空白補零
    "shift_val_interval": 10,  # 每 N 個 epoch 和最後一輪額外驗證。0 關閉
    "shift_val_samples": 768,  # 固定驗證子集，四周各留 2 px 空白
    "shift_val_seed": 122,
    "shift_val_batch_size": 64,  # 沿用位移診斷的推論批次，與訓練 batch 無關
}

# V5 尺寸對照。首次請從頭訓練，測試時使用相同的兩個選項。
NAFNET_SIZE = "small"  # small | SIDD32 | SIDD64 | GoPro32 | GoPro64
NAFNET_SCALE_TEACHER = False  # False 只放大 Student，True 兩邊一起放大
_small_nafnet = dict(width=8, middle_blk_num=2, enc_blk_nums=[1, 2, 2, 2], dec_blk_nums=[1, 2, 1, 1])
NAFNET_CONFIG = _small_nafnet.copy()
_large_nafnet = NAFNET_SIZE != "small"
if _large_nafnet:
    if not _v5 or MODEL_CONFIG["model_name"] != "NAFNet":
        raise ValueError("Use a NAFNet V5 training mode for the NAFNet size comparison.")
    # 官方 options/train 下的寬度與各階段深度。保留 THz 的輸入、padding 和 pooling。
    if NAFNET_SIZE in ("SIDD32", "SIDD64"):
        NAFNET_CONFIG = dict(width=int(NAFNET_SIZE[-2:]), middle_blk_num=12,
                             enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])
    elif NAFNET_SIZE in ("GoPro32", "GoPro64"):
        NAFNET_CONFIG = dict(width=int(NAFNET_SIZE[-2:]), middle_blk_num=1,
                             enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
    else:
        raise ValueError("NAFNET_SIZE must be small, SIDD32, SIDD64, GoPro32 or GoPro64.")
    _scope = "both" if NAFNET_SCALE_TEACHER else "student"
    MODEL_CONFIG["experiment_name"] += f"_{NAFNET_SIZE}_{_scope}"
TRAIN_PATHS, TEST_PATHS = run_paths(MODEL_CONFIG)

# V5 / V6_1 共用 V1 的 NAFNet 與蒸餾，無 LIM。
V5_USE_V1_ONN = True  # True 載入 V1 三層可訓練材料，False 使用下方自訂的 ENCODER_CONFIG
V5_CONFIG = {
    "decay_start": 0.20,  # A/C/D：Teacher → ONN 梯度在 20% 到 70% 更新步數間線性降到 0
    "decay_end": 0.70,
    "kd_decay_start": 0.70,  # 只有 v5_4：從 feature_distillation_weight 線性降至 0
    "kd_decay_end": 0.90,
    "local_channels": 16,  # B/C：三層 3×3 CNN，僅訓練時使用
    "local_input_gain": 100.0,  # 只縮放局部 CNN 的輸入，不改變 Student / Teacher
    "local_weight": None,  # None 自動校準；填正數則用固定的局部 MSE 權重
    "local_grad_ratio": 0.075,  # 局部與 Student 重建 loss 的 ONN 梯度範數目標比
    "calibration_interval": 500,  # 單位是 optimizer updates
    "max_local_weight": 1.0,
}

# 僅 teacher_student_v2 使用。以相機強度圖為座標，推論不需 Teacher 或相位。
V2_CONFIG = {
    "grid": 10,              # 每邊 patch 數，10×10 對應 4,950 個不重複配對
    "patch_size": 10,        # 100×100 量測圖中每個 patch 的邊長
    "dim": 32,
    "center_strength": 1.0,  # 設 0 取消中心偏重，保留距離權重
    "center_sigma": 0.45,    # 座標範圍 [-1, 1]
    "local_sigma": 1.5,      # 單位為 patch 間距
    "global_mix": 0.5,       # 距離核與全域均勻核的混合比例
    "temperature": 0.5,
    "residual_scale": 0.25,  # 設 0 關閉送入 decoder 的互動修正
    "relation_weight": 0.01,       # 設 0 取消複數光場關係監督
    "stage_relation_weight": 0.005, # 設 0 取消各層的區塊關係蒸餾
}

# 其餘 baseline 的灰階 decoder 約 46 萬個可訓練參數。
SWINIR_CONFIG = dict(img_size=104, window_size=8, embed_dim=64, depths=[2] * 4, num_heads=[4] * 4, mlp_ratio=2)
MPRNET_CONFIG = dict(n_feat=20, scale_unetfeats=4, scale_orsnetfeats=8, num_cab=2)
FFTFORMER_CONFIG = dict(dim=12, num_blocks=[2, 2, 3], num_refinement_blocks=4)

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
        # {
        #     "name": "ObjectToLens1",
        #     "z": 0.306,                  # distance (m)
        #     "dx": 0.00025,           # spatial resolution (m)
        #     "num_size": 384,           # size of each layer
        #     "frequency": 0.2004e12,     
        #     "refractive_index": 1,      # refractive index
        #     "pad_factor": 1,
        #     "window": "hann",
        #     "mask_evanescent": False,
        #     "reverse_z": False,
        # },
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
if _v5 and V5_USE_V1_ONN:
    from config_lists import NAFNet_TS_NAFNetT_ONN_v1_config as _v1
    ENCODER_CONFIG = deepcopy(_v1.ENCODER_CONFIG)
    OPTICAL_CHAIN = ENCODER_CONFIG["OPTICAL_CHAIN"]

# --------------------------------------------------
# Restormer Configuration
# --------------------------------------------------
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
# standard 模式的 Autoencoder 開關
AUTOENCODER_CONFIG = {
    "use_encoder": True, # switch
    "use_decoder": True, # switch
    "return_phases": True, # 控制回傳 (output, phase_list) 的格式；不會自行啟用 phase loss。
}

# teacher_only 和 teacher_student 共用 Teacher 的架構與光場輸入設定。
TEACHER_RUN = run_name(dict(MODEL_CONFIG, training_mode="teacher_only"))
TEACHER_CONFIG = {
    "teacher_checkpoint_path": f"./checkpoints_weights/{TEACHER_RUN}/best_model.pth",
    "teacher_use_energy": True,  # False: [amplitude, sin(phase), cos(phase)], True:  [energy=amplitude**2, sin(phase), cos(phase)]
    "teacher_nafnet": _small_nafnet.copy() if _large_nafnet and not NAFNET_SCALE_TEACHER else {},
    # 以下 dim、heads 和 block 設定僅供 Restormer Teacher 使用。
    "teacher_dim": 16,  #! dim in each layer: teacher_dim, teacher_dim*2, teacher_dim*4, teacher_dim*8
    # Attention heads for teacher at levels 1/2/3/latent.
    # Each value must divide the corresponding teacher channel count.
    "teacher_heads": [1, 2, 4, 8],  #! each head should be factors of teacher_dim, teacher_dim*2, teacher_dim*4, teacher_dim*8
    "teacher_num_blocks": [1, 1, 1, 1],
    "teacher_num_refinement_blocks": 1,
    "teacher_loss_weight": 1.0,
    "distillation_loss_weight": 0.0,       # v1 跨架構 Student 須設為正數
    "feature_distillation_weight": 0.05,   # Restormer 8 組、NAFNet 預設 9 組。跨架構 v1 須設 0，v2 對齊 1 組
}
# 保留給 261106 分析程式。
RESTORMER_261106_CONFIG = {**RESTORMER_CONFIG, **TEACHER_CONFIG, "fixed_teacher_and_onn": MODEL_CONFIG["fixed_teacher_and_onn"]}

# --------------------------------------------------
# Training Configuration
# --------------------------------------------------
_batch_size, _accum_steps = 200, 1
if _v5_single:
    _batch_size, _accum_steps = 100, (2 if _v5_4 else 1)
    if _v6_1:
        _batch_size, _accum_steps = 40, 5  # 與 server 上 V5_1 的單卡設定一致
TRAINING_CONFIG = {    
    # ====== Save path & model setting ======
    **TRAIN_PATHS,  # 權重、TensorBoard、CSV 和續訓路徑
    "csv_log_enabled": True,  # Enable CSV logging for per-epoch metrics  #! close to improve training speed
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
    # 一般中斷後繼續：只改 resume_training=True，保留下面四個預設值即可。
    # 保留原實驗再重跑：改 experiment_name，指定原 checkpoint，保持模型、Teacher、訓練及凍結模式一致。
    "resume_training": False,  # True 自動讀取已完成的 epoch、更新次數及 optimizer 狀態
    "resume_checkpoint_path": "last" if _v5 else "best",  # "last" 最新、"best" 最佳，也可填 .pth 路徑
    # v5_4 從 v5_1 分支時設 resume_training=True，將上一行的 "last" 換成下方路徑。之後續跑 v5_4 改回 "last"。
    # "resume_checkpoint_path": "./checkpoints_weights/NAFNet_teacher_student_v5_1_NAFNetTeacher_ONN_v1/last_checkpoint.pth",
    # "resume_checkpoint_path": "./checkpoints_weights/NAFNet_teacher_student_NAFNetTeacher_ONN_v1/checkpoints/epoch336_loss0.0010_20261222_045451.pth",  # 取代上一行，可省略 ./checkpoints_weights/
    "reset_scheduler_on_resume": not _v5,  # V5 預設接續原排程
    "resume_learning_rate": None,  # None 沿用 checkpoint 的 LR。指定新值可填 3e-4 或 (200 / 40)**0.5 * 3e-4
    "tensorboard_purge_step": "auto",  # 舊實驗自動隱藏重跑區段，新實驗不清理。None 關閉，336 從第 337 輪起隱藏
    # purge 只影響 TensorBoard，CSV 仍會追加。啟動前用 python train.py --dry-run 核對續訓進度。

    # === Parallel ===
    "distributed": not _v5_single,  # V5 自動依照 torchrun 的 WORLD_SIZE 切換
    "model_seed": 42 if _v5 else None,  # V5 的 ONN 和網路初始化。資料切分 seed 另設。
    "ddp_store_path": None,  # 預設 torchrun。Windows 可填所有 rank 共用的全新暫存檔路徑。
    "num_workers": 3,  # using 0 in single GPU
    
    # === Memory and Time Optimization ===
    "grad_accum_steps": _accum_steps,
    
    # === Training hyperparameters ===
    "global_batch_size": _batch_size,
    "epochs": 5000,
    "max_iterations": 500_000,  # 累計更新上限（含已跑步數）。例如總共跑 500K 就填 500_000

    # Loss 可選 "L1" 或 "MSE"。standard 使用 loss，舊設定缺少下列欄位時也沿用 loss。
    "loss": "L1",
    "student_loss": "MSE",              # Student 對 GT，也是 teacher_student 的驗證 loss
    "teacher_loss": "MSE",              # Teacher 對 GT，含 teacher_only。凍結時不計算
    "feature_distillation_loss": "L1",  # 各階段對齊後的特徵
    "output_distillation_loss": "L1",   # Student 對 Teacher 輸出。權重仍在 TEACHER_CONFIG

    # Optimizer
    "optimizer": "AdamW",
    "learning_rate": (200 / 40)**0.5 * 3e-4,
    "optimizer_params": {  # params for AdamW
        "betas": (0.9, 0.999),
        "weight_decay": 1e-4,
    },

    # Scheduler
    "use_scheduler": True,
    "scheduler_type": "CosineAnnealingLR",
    "scheduler_params": {
        "T_max": "auto",  # 新訓練用 max_iterations，重啟用 max_iterations - global_step。手動指定可填 250_000
        "eta_min": 1e-6,  # original eta_min: 1e-6,
    },

    # standard 模式的 latent 平移訓練
    "use_shift_consistency": False,  #! Switch
    "shift_consistency_max_pixels": 5,
}

if _large_nafnet:
    # 每次更新仍使用 200 張。多卡時 global_batch_size 需能被 WORLD_SIZE 整除。
    _per_gpu = 20 if NAFNET_CONFIG["width"] == 32 else 5
    _world = int(os.environ.get("WORLD_SIZE", 1))
    if 200 % _world:
        raise ValueError("For an effective batch of 200, WORLD_SIZE must divide 200.")
    _batch = gcd(200, _per_gpu * _world)
    TRAINING_CONFIG.update(global_batch_size=_batch, grad_accum_steps=200 // _batch,
                           save_best_history=False)  # 保留 best 和 last，避免大量歷史權重占滿磁碟

# --------------------------------------------------
# Testing Configuration
# --------------------------------------------------
TESTING_CONFIG = {    
    # === Parallel ===
    "distributed": False,
    "ddp_store_path": None,
    "num_workers": 0,  # using 0 in single GPU
    "batch_size": 20 if _large_nafnet else 128,

    # === Binary-output evaluation ===
    #!  When enabled, reconstruction output is thresholded before MSE/PSNR/SSIM.
    "binary_output_for_metrics": False,  
    "binary_threshold": 0.5,

    # # load config
    **TEST_PATHS,  # 權重讀取與測試結果資料夾
    "weight_save_name": 'best_model.pth',

    # Model input shift test: (vertical, horizontal), in pixels.
    # Set both values to 0 to keep the normal test behavior.
    "input_shift": (0, 0),  #! translate the ONN input image

    # save config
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
    "weight_save_dir": './checkpoints_weights/Restormer_ONN8LBlock_TS_v5',  #! check before analyzing. e.g.: ./checkpoints_weights/{run_name}/weights
    "weight_save_name": 'best_model.pth',

    # save config
    "results_save_dir": './latent_analysis/Restormer_ONN8LBlock_TS_v5_analysis1',  #! check before analyzing.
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

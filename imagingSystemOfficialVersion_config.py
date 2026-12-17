# --------------------------------------------------
# Optical Encoder Configuration
# --------------------------------------------------
# Basic calculation: 
# ONN size: 0.00075 (m)
# simulation pixel size: 0.00075/4 (m) = 0.0001875 (m) (每個ONN element 用4*4的模擬去跑)
# image length = 0.03 (m) => 0.03/0.0001875 = 160 pixels


from math import pi


ENCODER_CONFIG = {  # input could be image or file
    "image_extensions": (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),

    # "image_path": "data/GroundTruth-800-v1/004.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s01_00_cross.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s10_10_upper_B.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s11_20_lower_b.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s20_30_upper_D.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s21_40_upper_D.png",
    # "image_path": "other_data/GeneratedObjects/center_square.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s13_22_lower_b.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s07_13_lower_a.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s09_11_upper_B.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s17_33_lower_C.png",
    # "image_path": "data/GroundTruthNew/Plate4_sample/Plate4_s19_31_lower_C.png",
    # "image_path": "data/GroundTruthNew/GeoPlate",
    # "image_path": "data/GroundTruthNew/Plate1_sample",
    # "image_path": "data/dataset_59_GT/plate_01",
    "image_path": "data/dataset_first9_GT/GeoPlate",  # input image path or directory
    
    "save_path": "data/dataset_first9_imaging/GeoPlate",
    # "save_path": "results/OpticalExp260908/GroundTruth-800-v1/004",
    # "save_path": "results/OpticalExp260908/Plate4_s01_00_cross",
    # "save_path": "results/OpticalExp260908/Plate4_s10_10_upper_B",
    # "save_path": "results/OpticalExp260908/Plate4_s11_20_lower_b",
    # "save_path": "results/OpticalExp260908/Plate4_s20_30_upper_D",
    # "save_path": "results/OpticalExp260908/Plate4_s21_40_upper_D",
    # "save_path": "results/OpticalExp260915/Plate4_s01_00_cross",
    # "save_path": "results/GeneratedObjects/center_square",
    # "save_path": "results/OpticalExp260921/Plate4_s07_13_lower_a",
    # "save_path": "results/OpticalExp260921/Plate4_s09_11_upper_B",
    # "save_path": "results/OpticalExp260921/Plate4_s17_33_lower_C",
    # "save_path": "results/OpticalExp260921/Plate4_s19_31_lower_C",
    # "save_path": "results/ImagingGroundTruth/GeoPlate",
    # "save_path": "results/dataset_59_GT/plate_01",
    

    #====== Transformation for input image ======
    "transform_configs": [
        {
            "name": "InputTransform",
            "crop_size": None,  # crop size, e.g., (H, W)
            "resize_size": (160, 160),#(1143, 1143),  # resize size, e.g., (H, W)

            "binary": True,  # crop/resize 後是否二值化；ToTensor() 後使用 0~1
            "binary_threshold": 0.5,  # 約等同原始 0~255 灰階的 128
            
            "displace_size": (0, 0),#(int(30*3483/400), int(100*3483/400)),  # displace size, e.g., (H, W), down & right are positive
            "pad_size": (384, 384),#(4096, 4096),  # pad size, e.g., (H, W)
            
        },
    ],


    #====== SourceLayer ======: length: 0.03m, size: 160, dx: 0.0001875
    "use_input": False,  # use input source
    "input": "other_data/NVLab260909/NVLab260909_4_fixed/reconstructed.png",  # input source path
    "mode_source": "white",  # default source mode, e.g., "white" or "gaussian"
    "created_size": (160, 160),  # size of gaussian beam
    "source_is_intensity": True,
    
    # only for gaussian source
    "sigma": 0.01,  # sigma of gaussian
    "amplitude": 1.0,  # amplitude of gaussian, range: [0, 1]
    "center": (0.0, 0.0),  # center of gaussian(pixel)
    "rotation": 0.0,  # rotation of gaussian(angle)
    "aspect_ratio": 1.0,  # oval ratio

    "crop_size_source": None,  # 0.03024 / 250um = 120.96, 0.04032 / 250um = 161.28
    "resize_size_source": (160, 160),#(1143, 1143),
    "displace_size_source": None,
    "pad_size_source": (384, 384),

    # Built-in source phase; strength is in radians.
    # Modes: none, constant, linear_x, linear_y, linear_angle, quadratic, random
    "source_phase_mode": "none",
    "source_phase_strength": 7 * pi,
    "source_phase_angle_deg": 95.0,  # direction used by linear_angle
    "source_phase_center": (0.0, 0.0),  # normalized (x, y), normally in [-1, 1]
    "source_phase_seed": 1,

    #====== DiffractiveLayer ======
    # 4F layout: object -> f1 -> lens1 -> f1 + f2 -> lens2 -> f2 -> image plane
    "diffractive_configs": [
        {
            "name": "ObjectToLens1",
            # "z": 0.296,
            "z": 0.306,                  # distance (m)
            "dx": 0.00025,#0.000035,           # spatial resolution (m)
            "num_size": 384,#4096,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        {
            "name": "Lens1ToLens2",
            "z": 0.408,                  # distance (m)
            "dx": 0.00025, #0.000035,           # spatial resolution (m)
            "num_size": 384, #4096,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        # {
        #     "name": "Lens1ToLens2_1",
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
        # {
        #     "name": "Lens1ToLens2_2",
        #     "z": 0.102,                  # distance (m)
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
            "name": "Lens2ToSensor",
            "z": 0.102,                  # distance (m)
            "dx": 0.00025, #0.000035,           # spatial resolution (m)
            "num_size": 384, #4096,           # size of each layer
            "frequency": 0.2004e12,     
            "refractive_index": 1,      # refractive index
            "pad_factor": 1,
            "window": "hann",
            "mask_evanescent": False,
            "reverse_z": False,
        },
        # {
        #     "name": "SensorToLens3",
        #     # "z": 0.296,
        #     "z": 0.102,                  # distance (m)
        #     "dx": 0.00025,           # spatial resolution (m)
        #     "num_size": 384,           # size of each layer
        #     "frequency": 0.2004e12,     
        #     "refractive_index": 1,      # refractive index
        #     "pad_factor": 1,
        #     "window": "hann",
        #     "mask_evanescent": False,
        #     "reverse_z": True,
        # },
        # {
        #     "name": "Lens3ToLens4",
        #     "z": 0.408,                  # distance (m)
        #     "dx": 0.00025,           # spatial resolution (m)
        #     "num_size": 384,           # size of each layer
        #     "frequency": 0.2004e12,     
        #     "refractive_index": 1,      # refractive index
        #     "pad_factor": 1,
        #     "window": "hann",
        #     "mask_evanescent": False,
        #     "reverse_z": True,
        # },
        # {
        #     "name": "Lens4ToObject",
        #     "z": 0.306,                  # distance (m)
        #     "dx": 0.00025,           # spatial resolution (m)
        #     "num_size": 384,           # size of each layer
        #     "frequency": 0.2004e12,     
        #     "refractive_index": 1,      # refractive index
        #     "pad_factor": 1,
        #     "window": "hann",
        #     "mask_evanescent": False,
        #     "reverse_z": True,
        # },
        
    ],
    
    #====== MaterialLayer ======
    "num_layers": 0,          # Number of ONN layers
    "material_configs": [
        # {
        #     "name": "Material1",
        #     "num_size": 128,
        #     "block_size": (2, 2),
        #     "mode": "default",  # e.g. "default", "border"
        #     "border_width": None,  # only valid when mode is "border"
        #     "return_phases": False,  # Switch: return phases for manufacture loss calculation
        # },
        # {
        #     "name": "Material2",
        #     "num_size": 128,
        #     "block_size": (2, 2),
        #     "mode": "default",  # e.g. "default", "border"
        #     "border_width": None,  # only valid when mode is "border"
        #     "return_phase": False,
        # },
    ],


    #====== LensLayer ======
    # Each lens needs its own config because a 4F system can use different focal lengths/apertures.
    # The lens grid must match the propagated field grid: num_size_lens == num_size_diffractive.
    "wavelength": 2.998e8 / 0.2004e12,
    "lens_configs": [
        {   # simulation range: dx * num_size
            "name": "Lens1",
            "focal_length": 0.306,
            "dx": 0.00025, #0.000035,
            "num_size": 384, #4096,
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
            "dx": 0.00025, #0.000035,
            "num_size": 384, #4096,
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
        # {   # simulation range: dx * num_size
        #     "name": "Lens3",
        #     "focal_length": 0.102,
        #     "dx": 0.00025,
        #     "num_size": 384,
        #     "pupil_type": "circular",
        #     "pupil_radius": 0.0508, # 0.05 # radius usually in inches
        #     "pupil_width": None,
        #     "phase_model": "exact", # high NA: exact, NA ~ sin(arctan(r/f))
        #     "mode": "forward",
        #     "outside": "zero",
        #     "frame": False,
        #     "frame_inner": None,
        #     "frame_outer": None,
        # },
        # {
        #     "name": "Lens4",
        #     "focal_length": 0.306,
        #     "dx": 0.00025,
        #     "num_size": 384, 
        #     "pupil_type": "circular",
        #     "pupil_radius": 0.0508, # 0.025 # radius usually in inches
        #     "pupil_width": None,
        #     "phase_model": "exact",
        #     "mode": "forward",
        #     "outside": "zero",
        #     "frame": False,
        #     "frame_inner": None,
        #     "frame_outer": None,
        # },
    ],


    #====== SensorLayer ======
    "active_sensor": True, # switch

    "crop_size": (53.3333, 53.3333),#(288, 288), #(67.2, 67.2), #(288*2, 384*2),
    "sensor_displacement": (0, 0),

    "sensor_psf_enabled": False, # switch, PSF (thermal diffusion)
    "sensor_psf_sigma": 1.0,
    "sensor_psf_kernel_size": 9, 

    "use_target_resize": 160,#288,  # force resize to target size after cropping, if None, would use the pitch ratio below
    "simulation_pitch": 35,  # in um (micrometer)
    "target_pitch": 35,  # in um (micrometer)

    "bin_size": 1,
    "flip": True,

    #====== SensorNoiseLayer ======
    "active_sensor_noise": False, # Switch
    "blur_kernel_size": 10,
    "blur_sigma": 5,
    "gray_mean": 0,#0.6,     # background gray mean
    "gray_sigma": 0,#0.02,   # background gray std
    "gray_ratio": 0,#0.55,   # background mixed ratio
    "noise_std": 0,#10/255,  # Gaussian noise std


    #====== Final Process ====== simulate as Brightness and Contrast
    "gain": 1,#0.4,#0.1, 
    "bias": 0/255,#80/255,#80/255, # should between 0 ~ 1, e.g. 0.001, 1/255
    "noise_level": 0,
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
    # {"type": "diffractive", "name": "Lens1ToLens2_1", "index": 1},
    # {"type": "diffractive", "name": "Lens1ToLens2_2", "index": 2},
    # {"type": "lens", "name": "Lens2", "index": 1},
    # {"type": "diffractive", "name": "Lens2ToSensor", "index": 3},
    # {"type": "diffractive", "name": "SensorToLens3", "index": 3},
    # {"type": "lens", "name": "Lens3", "index": 2},
    # {"type": "diffractive", "name": "Lens3ToLens4", "index": 4},
    # {"type": "lens", "name": "Lens4", "index": 3},
    # {"type": "diffractive", "name": "Lens4ToObject", "index": 5},
    # {"type": "sensor", "name": "SensorLayer"},

    {"type": "source", "name": "SourceLayer"},
    {"type": "diffractive", "name": "ObjectToLens1", "index": 0},
    {"type": "lens", "name": "Lens1", "index": 0},
    {"type": "diffractive", "name": "Lens1ToLens2", "index": 1},
    {"type": "lens", "name": "Lens2", "index": 1},
    {"type": "diffractive", "name": "Lens2ToSensor", "index": 2},
    {"type": "sensor", "name": "SensorLayer"},

    # {"type": "source", "name": "SourceLayer"},
    # {"type": "diffractive", "name": "ObjectToLens1", "index": 0},
    # {"type": "lens", "name": "Lens1", "index": 0},
    # {"type": "diffractive", "name": "Lens1ToLens2_1", "index": 1},
    # {"type": "diffractive", "name": "Lens1ToLens2_2", "index": 2},
    # {"type": "lens", "name": "Lens2", "index": 1},
    # {"type": "diffractive", "name": "Lens2ToSensor", "index": 3},
    # {"type": "diffractive", "name": "SensorToLens3", "index": 3},
]

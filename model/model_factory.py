"""Build a reconstruction model while keeping legacy checkpoint key names."""
import torch
from torch import nn
from torch.nn import functional as F

from experiment import teacher_model_name
from .autoencoder import Autoencoder
from .opticalSimulation import ONN
from .RestormerOfficial import Restormer
from .Restormer261106 import Restormer as TeacherStudentDecoder, build_teacher


def build_decoder(cfg):
    name = cfg.MODEL_CONFIG["model_name"]
    if name.lower() == "restormer":
        return Restormer(cfg.RESTORMER_CONFIG)
    from .baselines import build_baseline
    params = getattr(cfg, f"{name.upper()}_CONFIG", None)
    if params is None:
        raise ValueError(f"Unknown model or missing architecture settings: {name}")
    return build_baseline(name, params=params)


def teacher_config(cfg):
    if hasattr(cfg, "TEACHER_CONFIG"):
        settings = {**cfg.RESTORMER_CONFIG, **cfg.TEACHER_CONFIG}
        settings["teacher_model_name"] = teacher_model_name(cfg.MODEL_CONFIG)
        if settings["teacher_model_name"] == "NAFNet":
            settings["teacher_nafnet"] = {**cfg.NAFNET_CONFIG, **settings.get("teacher_nafnet", {})}
        return settings
    if hasattr(cfg, "TEACHER_ONLY_CONFIG"):
        return cfg.TEACHER_ONLY_CONFIG
    return cfg.RESTORMER_261106_CONFIG


def field_input(encoder, use_energy):
    for layer in encoder.layers:
        field = getattr(layer, "last_field", None)
        if field is not None:
            phase = field.angle()
            magnitude = field.abs()
            if use_energy:
                magnitude = magnitude.square()
            return torch.cat([magnitude, phase.sin(), phase.cos()], dim=1)
    raise RuntimeError("Teacher requires an active SensorLayer with last_field.")


def resize_like(image, reference):
    if image.shape[-2:] != reference.shape[-2:]:
        return F.interpolate(image, size=reference.shape[-2:], mode="bilinear", align_corners=False)
    return image


def shift_tensor_zero_fill(x, dy, dx):
    result = torch.zeros_like(x)
    height, width = x.shape[-2:]
    y0, y1 = max(0, -dy), min(height, height - dy)
    x0, x1 = max(0, -dx), min(width, width - dx)
    if y1 > y0 and x1 > x0:
        result[..., y0 + dy:y1 + dy, x0 + dx:x1 + dx] = x[..., y0:y1, x0:x1]
    return result


class StandardModel(Autoencoder):
    def __init__(self, cfg):
        super().__init__(ONN(cfg.ENCODER_CONFIG), build_decoder(cfg), cfg.AUTOENCODER_CONFIG)
        self.max_shift = None
        if cfg.TRAINING_CONFIG.get("use_shift_consistency", False):
            if self.encoder is None or self.decoder is None:
                raise ValueError("Latent shift requires both the ONN and decoder.")
            self.max_shift = int(cfg.TRAINING_CONFIG.get("shift_consistency_max_pixels", 1))

    def forward(self, x):
        if self.training and self.max_shift is not None:
            # Keep the shifted forward inside DDP so gradients synchronize.
            latent = self.encoder(x)
            if isinstance(latent, (tuple, list)):
                latent = latent[0]
            dy, dx = torch.randint(-self.max_shift, self.max_shift + 1, (2,), device=x.device).tolist()
            return {"output": self.decoder(shift_tensor_zero_fill(latent, dy, dx)),
                    "target": shift_tensor_zero_fill(x, dy, dx),
                    "mask": shift_tensor_zero_fill(torch.ones_like(x), dy, dx)}
        result = super().forward(x)
        if isinstance(result, (tuple, list)):
            return {"output": result[0], "phases": result[1]}
        return {"output": result}


class TeacherOnlyModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        settings = teacher_config(cfg)
        self.encoder = ONN(cfg.ENCODER_CONFIG)
        self.teacher = build_teacher(settings)
        self.teacher_output_projection = nn.Conv2d(3, settings["out_channels"], 1)
        self.teacher_use_energy = settings.get("teacher_use_energy", False)

    def forward(self, x):
        self.encoder(x)
        field = field_input(self.encoder, self.teacher_use_energy)
        output = self.teacher_output_projection(self.teacher(field))
        return {"output": resize_like(output, x)}


class StudentModel(nn.Module):
    """Inference only. Never needs phase, teacher weights or feature hooks."""
    def __init__(self, cfg):
        super().__init__()
        self.encoder = ONN(cfg.ENCODER_CONFIG)
        self.decoder = build_decoder(cfg)

    def forward(self, x):
        energy = self.encoder(x)
        if isinstance(energy, (tuple, list)):
            energy = energy[0]
        return {"output": self.decoder(energy)}


class TeacherStudentModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        settings = teacher_config(cfg)
        self.encoder = ONN(cfg.ENCODER_CONFIG)
        student = None
        if cfg.MODEL_CONFIG["model_name"].lower() != "restormer":
            student = build_decoder(cfg)
        self.decoder = TeacherStudentDecoder(settings, student=student)
        self.teacher_use_energy = settings.get("teacher_use_energy", False)
        self.fixed = cfg.MODEL_CONFIG.get("fixed_teacher_and_onn", False)
        if self.fixed:
            self.decoder.fixed_teacher = True
            for module in self.frozen_modules():
                module.requires_grad_(False).eval()

    def frozen_modules(self):
        return (self.encoder, self.decoder.teacher, self.decoder.teacher_input_projection,
                self.decoder.teacher_output_projection)

    def train(self, mode=True):
        super().train(mode)
        if self.fixed:
            for module in self.frozen_modules():
                module.eval()
        return self

    def forward(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.fixed):
            energy = self.encoder(x)
        if isinstance(energy, (tuple, list)):
            energy = energy[0]
        if not self.training:
            return {"output": self.decoder.student(energy)}
        field = field_input(self.encoder, self.teacher_use_energy)
        student, teacher, student_feats, teacher_feats = self.decoder.forward_teacher_student(energy, field)
        # Detach before projecting: adapters learn, teacher targets do not.
        pairs = {}
        for name, project in self.decoder.teacher_feature_projections.items():
            feature = student_feats[name]
            aligned = resize_like(project(teacher_feats[name].detach()), feature)
            pairs[name] = (feature, aligned)
        return {"output": student, "teacher": resize_like(teacher, x), "features": pairs}


# Modes can choose a different inference model without branching in the epoch loop.
MODELS = {
    "standard": (StandardModel, StandardModel),
    "teacher_only": (TeacherOnlyModel, TeacherOnlyModel),
    "teacher_student": (TeacherStudentModel, StudentModel),
}


def build_model(cfg, *, inference=False):
    options = cfg.MODEL_CONFIG
    mode = options["training_mode"]
    if mode not in MODELS:
        raise ValueError(f"Unknown training_mode {mode!r}. Choose from {tuple(MODELS)}")
    if mode != "standard" and cfg.TRAINING_CONFIG.get("use_shift_consistency"):
        raise ValueError("use_shift_consistency is supported in standard mode only.")
    if mode == "teacher_student" and not inference:
        settings = teacher_config(cfg)
        teacher = settings.get("teacher_model_name", "Restormer")
        student = options["model_name"]
        feature_weight = settings.get("feature_distillation_weight", 0.05)
        output_weight = settings.get("distillation_loss_weight", 0.05)
        if teacher.lower() != student.lower() and (feature_weight != 0 or output_weight <= 0):
            raise ValueError(f"{teacher} teacher and {student} student require "
                             "feature_distillation_weight=0 and distillation_loss_weight>0. "
                             "For NAFNet feature distillation set both model_name and teacher_model_name to NAFNet.")
        if teacher == "NAFNet" and (min(feature_weight, output_weight) < 0 or max(feature_weight, output_weight) == 0):
            raise ValueError("NAFNet distillation weights must be nonnegative with at least one positive weight.")
    train_model, test_model = MODELS[mode]
    return (test_model if inference else train_model)(cfg)

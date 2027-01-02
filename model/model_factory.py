"""Build a reconstruction model while keeping legacy checkpoint key names."""
import torch
from torch import nn
from torch.nn import functional as F

from experiment import DISTILLATION_MODES, OPTICAL_METRICS, OPTICAL_MODES, V6_1, teacher_model_name
from .autoencoder import Autoencoder
from .latent_interaction import (EncoderFusionStudent, InteractionStudent, LateFusionStudent,
                                 interaction_config, v3_config, v4_config)
from .opticalSimulation import ONN
from .optical_supervision import LocalSupervision, scale_teacher_gradient, v5_config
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


def sensor_field(encoder):
    for layer in encoder.layers:
        field = getattr(layer, "last_field", None)
        if field is not None:
            return field
    raise RuntimeError("Teacher requires an active SensorLayer with last_field.")


def field_input(encoder, use_energy):
    field = sensor_field(encoder)
    phase = field.angle()
    magnitude = field.abs()
    if use_energy:
        magnitude = magnitude.square()
    return torch.cat([magnitude, phase.sin(), phase.cos()], dim=1)


def wrap_student(cfg, decoder):
    mode = cfg.MODEL_CONFIG["training_mode"]
    if mode == "teacher_student_v2":
        return InteractionStudent(decoder, interaction_config(cfg))
    if mode in ("teacher_student_v3", "teacher_student_v4"):
        if cfg.MODEL_CONFIG["model_name"].lower() != "nafnet":
            raise ValueError(f"{mode} requires a NAFNet Student (model_name='NAFNet').")
        if mode == "teacher_student_v4":
            return EncoderFusionStudent(decoder, v4_config(cfg))
        return LateFusionStudent(decoder, v3_config(cfg))
    return decoder


def build_student(cfg):
    return wrap_student(cfg, build_decoder(cfg))


def crop_sensor(feature, energy):
    # Backbones center-pad to different multiples (e.g. 8, 16, 32).
    h, w = energy.shape[-2:]
    top = (feature.size(-2) - h) // 2
    left = (feature.size(-1) - w) // 2
    if min(top, left) < 0:
        raise ValueError("Full-resolution feature is smaller than the measurement.")
    return feature[..., top:top+h, left:left+w]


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
        self.decoder = build_student(cfg)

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
        self.v2 = cfg.MODEL_CONFIG["training_mode"] == "teacher_student_v2"
        if self.v2:
            options = interaction_config(cfg)
            settings["collect_stage_relations"] = options.stage_relation_weight > 0
            settings["align_full_resolution"] = (
                cfg.MODEL_CONFIG["model_name"].lower() != teacher_model_name(cfg.MODEL_CONFIG).lower()
            )
        self.decoder = TeacherStudentDecoder(settings, student=student)
        # Install the branch after V1's feature hooks and all shared parameters are initialized.
        self.decoder.student = wrap_student(cfg, self.decoder.student)
        self.teacher_use_energy = settings.get("teacher_use_energy", False)
        self.fixed = cfg.MODEL_CONFIG.get("fixed_teacher_and_onn", False)
        mode = cfg.MODEL_CONFIG["training_mode"]
        self.v5 = v5_config(cfg) if mode in OPTICAL_MODES else None
        if self.v5:
            if self.fixed or not any(p.requires_grad for p in self.encoder.parameters()):
                raise ValueError("V5 needs a trainable ONN. Enable material layers and set fixed_teacher_and_onn=False.")
            self.v5_metrics = OPTICAL_METRICS[mode]
            self.schedule_teacher = mode in ("teacher_student_v5_1", "teacher_student_v5_3", "teacher_student_v5_4", V6_1)
            self.schedule_kd = mode == "teacher_student_v5_4"
            self.feature_weight = settings.get("feature_distillation_weight", 0.05)
            self.total_steps = cfg.TRAINING_CONFIG["max_iterations"]
            self.local = LocalSupervision(self.v5) if mode in ("teacher_student_v5_2", "teacher_student_v5_3") else None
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

    def forward(self, x, *, step=0):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.fixed):
            energy = self.encoder(x)
        if isinstance(energy, (tuple, list)):
            energy = energy[0]
        if not self.training:
            return {"output": self.decoder.student(energy)}
        field = field_input(self.encoder, self.teacher_use_energy)
        if self.v5:
            alpha = self.v5.teacher_scale(step, self.total_steps) if self.schedule_teacher else 1.0
            field = scale_teacher_gradient(field, alpha)
        kwargs = {"return_relation": True} if self.v2 else {}
        student, teacher, student_feats, teacher_feats = self.decoder.forward_teacher_student(energy, field, **kwargs)
        outputs = {}
        if self.v5:
            outputs["teacher_alpha"] = alpha
            if self.schedule_kd:
                outputs["kd_weight"] = self.feature_weight * self.v5.kd_scale(step, self.total_steps)
            if self.local is not None:
                outputs["local_mse"], outputs["local_weight"] = self.local(energy, student, x, self.encoder, step)
        if self.v2:
            student, relation = student
            interaction = self.decoder.student.interaction
            outputs["relation_loss"] = relation.new_zeros(())
            outputs["stage_relation_loss"] = relation.new_zeros(())
            if interaction.options.relation_weight:
                target = interaction.field_target(sensor_field(self.encoder))
                outputs["relation_loss"] = interaction.relation_loss(relation, target)
            if interaction.options.stage_relation_weight:
                outputs["stage_relation_loss"] = interaction.stage_loss(student_feats, teacher_feats, energy.shape[-2:])
        # Detach before projecting: adapters learn, teacher targets do not.
        pairs = {}
        for name, project in self.decoder.teacher_feature_projections.items():
            feature = student_feats[name]
            target = teacher_feats[name].detach()
            if name == "full_resolution":
                feature = crop_sensor(feature, energy)
                target = crop_sensor(target, energy)
            aligned = resize_like(project(target), feature)
            pairs[name] = (feature, aligned)
        return dict(outputs, output=student, teacher=resize_like(teacher, x), features=pairs)


# Modes can choose a different inference model without branching in the epoch loop.
MODELS = {
    "standard": (StandardModel, StandardModel),
    "teacher_only": (TeacherOnlyModel, TeacherOnlyModel),
    **{mode: (TeacherStudentModel, StudentModel) for mode in DISTILLATION_MODES},
}


def build_model(cfg, *, inference=False):
    options = cfg.MODEL_CONFIG
    mode = options["training_mode"]
    if mode not in MODELS:
        raise ValueError(f"Unknown training_mode {mode!r}. Choose from {tuple(MODELS)}")
    if mode != "standard" and cfg.TRAINING_CONFIG.get("use_shift_consistency"):
        raise ValueError("use_shift_consistency is supported in standard mode only.")
    if mode in DISTILLATION_MODES and not inference:
        settings = teacher_config(cfg)
        teacher = settings.get("teacher_model_name", "Restormer")
        student = options["model_name"]
        feature_weight = settings.get("feature_distillation_weight", 0.05)
        output_weight = settings.get("distillation_loss_weight", 0.05)
        if mode in OPTICAL_MODES:
            if student.lower() != "nafnet" or teacher.lower() != "nafnet":
                raise ValueError("V5 requires NAFNet Student and Teacher.")
            if cfg.TRAINING_CONFIG.get("student_loss", cfg.TRAINING_CONFIG["loss"]) != "MSE":
                raise ValueError("Use student_loss='MSE' for V5 optical gradient calibration.")
        if mode == "teacher_student_v2":
            v2 = interaction_config(cfg)
            weights = (feature_weight, output_weight, v2.relation_weight, v2.stage_relation_weight)
            if min(weights) < 0 or max(weights) <= 0:
                raise ValueError("Use nonnegative weights and at least one positive v2 distillation weight.")
        elif teacher.lower() != student.lower() and (feature_weight != 0 or output_weight <= 0):
            raise ValueError(f"{teacher} teacher and {student} student require "
                             "feature_distillation_weight=0 and distillation_loss_weight>0. "
                             "For NAFNet feature distillation set both model_name and teacher_model_name to NAFNet.")
        elif teacher == "NAFNet" and (min(feature_weight, output_weight) < 0 or max(feature_weight, output_weight) == 0):
            raise ValueError("NAFNet distillation weights must be nonnegative with at least one positive weight.")
    train_model, test_model = MODELS[mode]
    return (test_model if inference else train_model)(cfg)

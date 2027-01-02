"""Mode-specific objectives. Validation always measures the main output."""
from torch import nn

from experiment import DISTILLATION_MODES, OPTICAL_MODES
from model.latent_interaction import interaction_config
from model.model_factory import teacher_config


LOSSES = {"L1": nn.L1Loss, "MSE": nn.MSELoss}


def loss_names(cfg):
    """Resolve the active mode's criteria, including single-loss archived configs."""
    settings = cfg.TRAINING_CONFIG
    mode = cfg.MODEL_CONFIG["training_mode"]
    if mode in DISTILLATION_MODES:
        keys = ("student_loss", "teacher_loss", "feature_distillation_loss", "output_distillation_loss")
    elif mode == "teacher_only":
        keys = ("teacher_loss",)
    else:
        keys = ("loss",)
    names = {key: settings.get(key, settings["loss"]) for key in keys}
    for key, name in names.items():
        if name not in LOSSES:
            raise ValueError(f"Unsupported {key}={name!r}. Choose L1 or MSE.")
    return names


class DistillationCriterion(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.student = LOSSES[names["student_loss"]]()
        self.teacher = LOSSES[names["teacher_loss"]]()
        self.feature = LOSSES[names["feature_distillation_loss"]]()
        self.output = LOSSES[names["output_distillation_loss"]]()

    def forward(self, prediction, target):
        # Validation and best-checkpoint selection use only the deployed student.
        return self.student(prediction, target)


def build_criterion(cfg):
    names = loss_names(cfg)
    if "student_loss" in names:
        criterion = DistillationCriterion(names)
        if cfg.MODEL_CONFIG["training_mode"] == "teacher_student_v2":
            options = interaction_config(cfg)
            criterion.relation_weight = options.relation_weight
            criterion.stage_relation_weight = options.stage_relation_weight
        return criterion
    return LOSSES[next(iter(names.values()))]()


def reconstruction(outputs, target, criterion, cfg):
    if "mask" in outputs:
        mask = outputs["mask"]
        return ((outputs["output"] - target).abs() * mask).sum() / mask.sum().clamp_min(1)
    return criterion(outputs["output"], target)


def distillation(outputs, target, criterion, cfg):
    settings = teacher_config(cfg)
    student, teacher = outputs["output"], outputs["teacher"]
    loss = criterion.student(student, target)
    if not cfg.MODEL_CONFIG.get("fixed_teacher_and_onn"):
        loss = loss + settings.get("teacher_loss_weight", 1.0) * criterion.teacher(teacher, target)
    loss = loss + settings.get("distillation_loss_weight", 0.05) * criterion.output(student, teacher.detach())
    pairs = outputs["features"]
    if pairs:
        feature_loss = sum(criterion.feature(s, t) for s, t in pairs.values()) / len(pairs)
        # Keep the adapters in the DDP graph even when the scheduled weight reaches zero.
        weight = outputs.get("kd_weight", settings.get("feature_distillation_weight", 0.05))
        loss = loss + weight * feature_loss
    if "local_mse" in outputs:
        loss = loss + outputs["local_weight"] * outputs["local_mse"]
    return loss


def interaction_distillation(outputs, target, criterion, cfg):
    return (distillation(outputs, target, criterion, cfg)
            + criterion.relation_weight * outputs["relation_loss"]
            + criterion.stage_relation_weight * outputs["stage_relation_loss"])


OBJECTIVES = {
    "standard": reconstruction,
    "teacher_only": reconstruction,
    "teacher_student": distillation,
    "teacher_student_v2": interaction_distillation,
    "teacher_student_v3": distillation,
    "teacher_student_v4": distillation,
    **{mode: distillation for mode in OPTICAL_MODES},
}


def compute_loss(outputs, images, criterion, cfg):
    target = outputs.get("target", images)
    if outputs["output"].shape != target.shape:
        raise ValueError(f"Prediction/target shape mismatch: {outputs['output'].shape} vs {target.shape}")
    objective = OBJECTIVES[cfg.MODEL_CONFIG["training_mode"]]
    return objective(outputs, target, criterion, cfg)

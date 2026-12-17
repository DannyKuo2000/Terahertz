"""Mode-specific objectives. Validation always measures the main output."""
from torch import nn

from model.model_factory import teacher_config


def reconstruction(outputs, target, criterion, cfg):
    if "mask" in outputs:
        mask = outputs["mask"]
        return ((outputs["output"] - target).abs() * mask).sum() / mask.sum().clamp_min(1)
    return criterion(outputs["output"], target)


def distillation(outputs, target, criterion, cfg):
    settings = teacher_config(cfg)
    student, teacher = outputs["output"], outputs["teacher"]
    loss = criterion(student, target)
    if not cfg.MODEL_CONFIG.get("fixed_teacher_and_onn"):
        loss = loss + settings.get("teacher_loss_weight", 1.0) * criterion(teacher, target)
    loss = loss + settings.get("distillation_loss_weight", 0.05) * criterion(student, teacher.detach())
    pairs = outputs["features"]
    if pairs:
        feature_loss = sum(criterion(s, t) for s, t in pairs.values()) / len(pairs)
        loss = loss + settings.get("feature_distillation_weight", 0.05) * feature_loss
    return loss


OBJECTIVES = {
    "standard": reconstruction,
    "teacher_only": reconstruction,
    "teacher_student": distillation,
}


def build_criterion(cfg):
    name = cfg.TRAINING_CONFIG["loss"]
    losses = {"L1": nn.L1Loss, "MSE": nn.MSELoss}
    if name not in losses:
        raise ValueError(f"Unsupported reconstruction loss: {name}")
    return losses[name]()


def compute_loss(outputs, images, criterion, cfg):
    target = outputs.get("target", images)
    if outputs["output"].shape != target.shape:
        raise ValueError(f"Prediction/target shape mismatch: {outputs['output'].shape} vs {target.shape}")
    objective = OBJECTIVES[cfg.MODEL_CONFIG["training_mode"]]
    return objective(outputs, target, criterion, cfg)

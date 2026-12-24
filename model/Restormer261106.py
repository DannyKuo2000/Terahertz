"""
Teacher/student decoder. Keep the original class name for existing experiments.

The teacher takes a three-channel optical field. Match whole stages so
teacher and student may have different block counts and channel widths.
"""

import torch
import torch.nn as nn

from model.RestormerOfficial import Restormer as OfficialRestormer


def teacher_settings(config):
    """Per-stage widths and depths can differ from those of the student."""
    return dict(config, inp_channels=3, dim=config.get("teacher_dim", 16),
                num_blocks=config.get("teacher_num_blocks", [1, 2, 2, 2]),
                heads=config.get("teacher_heads", [1, 2, 4, 8]),
                num_refinement_blocks=config.get("teacher_num_refinement_blocks", 2))


def build_teacher(config):
    if config.get("teacher_model_name") == "NAFNet":
        from .baselines import build_baseline
        # Keep the shared 3 -> 1 projection outside the residual backbone.
        return build_baseline("NAFNet", inp_channels=3, out_channels=3, params=config["teacher_nafnet"])
    return OfficialRestormer(teacher_settings(config))


def restormer_stages(net):
    multipliers = {
        "encoder_level1": 1, "encoder_level2": 2, "encoder_level3": 4,
        "latent": 8, "decoder_level3": 4, "decoder_level2": 2,
        "decoder_level1": 2, "refinement": 2,
    }
    return {name: (getattr(net, name), net.dim * scale) for name, scale in multipliers.items()}


def nafnet_stages(net):
    stages = {}
    channels = net.intro.out_channels
    for level, (encoder, down) in enumerate(zip(net.encoders, net.downs), 1):
        stages[f"encoder_level{level}"] = (encoder, channels)
        channels = down.out_channels
    stages["middle_blks"] = (net.middle_blks, channels)
    # Each decoder adds the skip connection from its matching encoder.
    for index, decoder in enumerate(net.decoders):
        level = len(net.encoders) - index
        stages[f"decoder_level{level}"] = (decoder, net.downs[level - 1].in_channels)
    return stages


def full_resolution_stage(model):
    """One spatial feature map for cross-architecture v2 supervision."""
    if isinstance(model, OfficialRestormer):
        return model.encoder_level1, model.dim
    net = model.backbone
    if hasattr(net, "encoders"):  # NAFNet or Concertormer
        return net.encoders[0], net.intro.out_channels
    if hasattr(net, "DEM"):  # ACLNet, after restoring the spatial layout
        return net.DEM[0], net.base_channel
    if hasattr(net, "shallow_feat3"):  # MPRNet, after rejoining the quadrants
        return net.shallow_feat3, net.shallow_feat3[0].out_channels
    if hasattr(net, "conv_first"):  # SwinIR
        return net.conv_first, net.conv_first.out_channels
    if hasattr(net, "encoder_level1"):  # FFTformer
        return net.encoder_level1, net.patch_embed.proj.out_channels
    raise ValueError("No full-resolution feature mapping for this decoder.")


class Restormer(nn.Module):
    #! [TEACHER-STUDENT-261106] Begin: Student/teacher wrapper
    def __init__(self, config, *, student=None):
        super().__init__()
        self.student = OfficialRestormer(config) if student is None else student
        # Kept as a named module for checkpoint/interface compatibility.
        self.teacher_input_projection = nn.Identity()
        self.teacher = build_teacher(config)
        # Both backbones keep three channels through the residual connection.
        self.teacher_output_projection = nn.Conv2d(
            3, config["out_channels"], kernel_size=1
        )
        #! [TEACHER-STUDENT-261106] Added: Intermediate feature capture and alignment
        self._student_features = {}
        self._teacher_features = {}
        self._feature_hooks = []
        self.teacher_feature_projections = nn.ModuleDict()
        match_features = config.get("feature_distillation_weight", 0.05)
        collect = match_features or config.get("collect_stage_relations", False)
        if config.get("align_full_resolution"):
            if not collect:
                return
            student_stages = {"full_resolution": full_resolution_stage(self.student)}
            teacher_stages = {"full_resolution": full_resolution_stage(self.teacher)}
        elif student is None and isinstance(self.teacher, OfficialRestormer):
            # Preserve the original adapter keys and order for Restormer checkpoints.
            student_stages = restormer_stages(self.student)
            teacher_stages = restormer_stages(self.teacher)
        elif config.get("teacher_model_name") == "NAFNet" and collect:
            student_stages = nafnet_stages(self.student.backbone)
            teacher_stages = nafnet_stages(self.teacher.backbone)
        else:
            return
        if student_stages.keys() != teacher_stages.keys():
            raise ValueError("NAFNet feature distillation requires the same number of encoder and decoder "
                             "stages in both models. Check enc_blk_nums and dec_blk_nums.")
        for name, (student_layer, student_channels) in student_stages.items():
            teacher_layer, teacher_channels = teacher_stages[name]
            self._feature_hooks.append(
                student_layer.register_forward_hook(
                    self._make_feature_hook(self._student_features, name)
                )
            )
            self._feature_hooks.append(
                teacher_layer.register_forward_hook(
                    self._make_feature_hook(self._teacher_features, name)
                )
            )
            if match_features or "collect_stage_relations" not in config:
                self.teacher_feature_projections[name] = nn.Conv2d(teacher_channels, student_channels, 1)

    @staticmethod
    def _make_feature_hook(storage, name):
        def hook(_module, _inputs, output):
            storage[name] = output
        return hook

    def forward(self, x, teacher_input=None, return_teacher=False):
        student_output = self.student(x)
        if teacher_input is None or not return_teacher:
            return student_output

        teacher_input = self.teacher_input_projection(teacher_input)
        teacher_output = self.teacher(teacher_input)
        teacher_output = self.teacher_output_projection(teacher_output)
        return student_output, teacher_output

    def forward_teacher_student(self, student_input, teacher_input, **student_kwargs):
        #! [TEACHER-STUDENT-261106] Added: Joint output and feature forward
        self._student_features.clear()
        self._teacher_features.clear()
        student_output = self.student(student_input, **student_kwargs)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not getattr(self, "fixed_teacher", False)):
            teacher_output = self.teacher(self.teacher_input_projection(teacher_input))
            teacher_output = self.teacher_output_projection(teacher_output)
        return (
            student_output,
            teacher_output,
            dict(self._student_features),
            dict(self._teacher_features),
        )

    #! [TEACHER-STUDENT-261106] End: Student/teacher wrapper

    def student_state_dict(self):
        return self.student.state_dict()

    def load_student_state_dict(self, state_dict, strict=True):
        return self.student.load_state_dict(state_dict, strict=strict)

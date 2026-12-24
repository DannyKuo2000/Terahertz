"""Run from the project root with python -m model.baselines.smoke_test."""

import torch

from . import build_baseline


def check(name, channels):
    net = build_baseline(name, inp_channels=channels)
    x = torch.rand(1, channels, 100, 100, requires_grad=True)
    y = net(x)
    assert y.shape == (1, 1, 100, 100), (name, y.shape)
    assert torch.isfinite(y).all(), name
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all(), name
    count = 0
    for key, param in net.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), (name, key)
            count += param.numel()
    print(f"{name:10} {channels}->1  {count:,} trainable parameters  OK")


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for name in ("NAFNet", "SwinIR", "MPRNet", "FFTformer", "Concertormer", "ACLNet"):
        for channels in (1, 3):
            check(name, channels)

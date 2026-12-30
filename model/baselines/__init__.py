"""Small restoration decoders for the THz experiments."""

from torch import nn
from torch.nn import functional as F

from .aclnet.model import ACLNet
from .concertormer.Concertormer_arch import Concertormer
from .fftformer.fftformer_arch import fftformer
from .mprnet.MPRNet import MPRNet
from .nafnet.NAFNet_arch import NAFNet
from .swinir.network_swinir import SwinIR


class _RestorationDecoder(nn.Module):
    """Center-pad to a valid size and return one reconstruction per input."""

    def __init__(self, backbone, multiple, in_channels, out_channels, min_size=1):
        super().__init__()
        self.backbone = backbone
        self.multiple = multiple
        self.min_size = min_size
        self.projection = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, *, ending_residual=None, e4_transform=None):
        h, w = x.shape[-2:]
        dh = max(-h % self.multiple, self.min_size - h)
        dw = max(-w % self.multiple, self.min_size - w)
        top, left = dh // 2, dw // 2
        if dh or dw:
            pad = (left, dw - left, top, dh - top)
            mode = "reflect" if dw - left < w and dh - top < h else "replicate"
            x = F.pad(x, pad, mode=mode)
            if ending_residual is not None:
                ending_residual = F.pad(ending_residual, pad, mode=mode)
        if e4_transform is not None:
            y = self.backbone(x, e4_transform=e4_transform)
        elif ending_residual is None:
            y = self.backbone(x)
        else:
            y = self.backbone(x, ending_residual=ending_residual)
        if isinstance(y, list):  # MPRNet returns stages 3, 2, 1.
            y = y[0]
        return self.projection(y[..., top:top + h, left:left + w])


def build_baseline(name, *, inp_channels=1, out_channels=1, params=None):
    """Build a randomly initialized, same-resolution decoder (~460k parameters).

    Use inp_channels=3 for magnitude/sin(phase)/cos(phase) sensor fields.
    The backbone keeps all input channels through its residual connections.
    """
    if params is None:
        import config
        params = getattr(config, f"{name.upper()}_CONFIG", {})
    name = name.lower()
    min_size = 1
    if name == "nafnet":
        if len(params.get("enc_blk_nums", [])) != len(params.get("dec_blk_nums", [])):
            raise ValueError("NAFNet requires enc_blk_nums and dec_blk_nums to have equal lengths.")
        net = NAFNet(img_channel=inp_channels, **params)
        multiple = net.padder_size
    elif name == "swinir":
        net = SwinIR(in_chans=inp_channels, upscale=1, upsampler="", **params)
        net.mean.zero_()  # Phase channels do not have the RGB training-set mean.
        multiple = net.window_size
    elif name == "mprnet":
        net = MPRNet(in_c=inp_channels, out_c=inp_channels, **params)
        multiple = 8  # Split into quadrants, then downsample twice.
    elif name == "fftformer":
        net = fftformer(inp_channels=inp_channels, out_channels=inp_channels, **params)
        # Upstream defines this convolution but never calls it in forward.
        net.reduce_chan_level2.requires_grad_(False)
        multiple = 32  # 8x8 FFT patches at quarter resolution.
    elif name == "concertormer":
        net = Concertormer(img_channel=inp_channels, **params)
        multiple = net.padder_size
    elif name == "aclnet":
        net = ACLNet(img_channel=inp_channels, **params)
        multiple = 4
        min_size = 8  # InstanceNorm needs more than one pixel at quarter scale.
    else:
        raise ValueError(f"Unknown baseline {name!r}. Choose nafnet, swinir, mprnet, fftformer, concertormer or aclnet.")
    return _RestorationDecoder(net, multiple, inp_channels, out_channels, min_size)

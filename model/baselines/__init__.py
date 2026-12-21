"""Small restoration decoders for the THz experiments."""

from torch import nn
from torch.nn import functional as F

from .fftformer.fftformer_arch import fftformer
from .mprnet.MPRNet import MPRNet
from .nafnet.NAFNet_arch import NAFNet
from .swinir.network_swinir import SwinIR


class _RestorationDecoder(nn.Module):
    """Center-pad to a valid size and return one reconstruction per input."""

    def __init__(self, backbone, multiple, in_channels, out_channels):
        super().__init__()
        self.backbone = backbone
        self.multiple = multiple
        self.projection = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        dh, dw = -h % self.multiple, -w % self.multiple
        top, left = dh // 2, dw // 2
        if dh or dw:
            pad = (left, dw - left, top, dh - top)
            mode = "reflect" if dw - left < w and dh - top < h else "replicate"
            x = F.pad(x, pad, mode=mode)
        y = self.backbone(x)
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
    else:
        raise ValueError(f"Unknown baseline {name!r}. Choose nafnet, swinir, mprnet or fftformer.")
    return _RestorationDecoder(net, multiple, inp_channels, out_channels)

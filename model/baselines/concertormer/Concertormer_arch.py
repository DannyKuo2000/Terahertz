# Adapted from setsunil/Concertormer (ICCV 2025). See LICENSE and ../README.md.
# Use the shared LayerNorm2d, validate widths, cache by shape, and retain only
# full-image execution with the final reconstruction head.
"""
Efficient Concertormer for Image Deblurring and Beyond

@article{kuo2024efficient,
  title={Efficient Concertormer for Image Deblurring and Beyond},
  author={Kuo, Pin-Hung and Pan, Jinshan and Chien, Shao-Yi and Yang, Ming-Hsuan},
  journal={arXiv preprint arXiv:2404.06135},
  year={2024}
}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..nafnet.arch_util import LayerNorm2d
from einops import rearrange
import math


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    x = rearrange(x, "b (h kh) (w kw) c -> (b h w c) (kh kw)", kh=window_size, kw=window_size)

    return x


class CSAttention(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, shift):
        super(CSAttention, self).__init__()
        h_dim = int(ffn_expansion_factor * dim)
        self.dim = dim
        self.h_dim = h_dim
        self.shift = shift
        self.num_heads = num_heads
        self.ffn_expansion_factor = ffn_expansion_factor
        self.ks = 8
        if h_dim <= 0 or num_heads <= 0 or h_dim % (4 * num_heads):
            raise ValueError("Expanded width must be divisible by four times the head count.")
        self.register_buffer("attn_mask", None, persistent=False)
        self.mask_size = None

        self.bias = bias
        self.temperature = nn.Parameter(torch.ones(4, num_heads, 1, 1, 1))
        self.r_talking = nn.Parameter(
            torch.empty(num_heads, h_dim // num_heads // 4, h_dim // num_heads // 4, num_heads)
        )
        self.g_talking = nn.Parameter(torch.empty(num_heads, self.ks**2, self.ks**2, num_heads))
        nn.init.kaiming_normal_(self.r_talking, a=math.sqrt(5))
        nn.init.kaiming_normal_(self.g_talking, a=math.sqrt(5))
        self.b_talking = nn.Conv3d(num_heads, num_heads, (3, 3, 1), padding="same", bias=bias)
        self.l_talking = nn.Conv3d(num_heads, num_heads, (3, 3, 1), padding="same", bias=bias)

        self.shift_size = self.ks // 2

        self.to_quz = nn.Conv2d(dim, h_dim * 3, kernel_size=1, bias=bias)
        self.to_kv = nn.Conv2d(dim, h_dim * 2, kernel_size=1, bias=bias)

        self.dw_u = nn.Conv2d(h_dim, h_dim, 3, padding=1, groups=h_dim, bias=bias)

        self.project = nn.Conv2d(h_dim, h_dim, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(h_dim, dim, kernel_size=1, bias=bias)

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels=h_dim, out_channels=h_dim, kernel_size=1, padding=0, stride=1, groups=1, bias=True
            ),
        )

    def forward(self, x, y=None):
        b, c, h, w = x.shape

        k, v = self.to_kv(y).chunk(2, dim=1) if y is not None else self.to_kv(x).chunk(2, dim=1)
        q, u, z = self.to_quz(x).chunk(3, dim=1)

        if self.shift:
            q, k, v = map(
                lambda t: torch.roll(t, shifts=(-self.shift_size, -self.shift_size), dims=(-1, -2)), (q, k, v)
            )
        q, k, v = map(
            lambda t: rearrange(
                t,
                "b (head c) (h kh) (w kw) -> b head (h w) (kh kw) c",
                head=self.num_heads,
                kh=self.ks,
                kw=self.ks,
            ),
            (q, k, v),
        )
        # b:cs / l:cc / g:rc / r:rs
        qb, ql, qg, qr = q.chunk(4, dim=-1)
        kb, kl, kg, kr = k.chunk(4, dim=-1)
        vb, vl, vg, vr = v.chunk(4, dim=-1)

        qb, kb = map(lambda t: torch.nn.functional.normalize(t, dim=-1), (qb, kb))
        ql, kl = map(lambda t: torch.nn.functional.normalize(t, dim=-2), (ql, kl))
        qr, qg, kr, kg = map(lambda t: torch.nn.functional.normalize(t, dim=-3), (qr, qg, kr, kg))

        attn_b = torch.matmul(qb, kb.permute(0, 1, 2, 4, 3)) * self.temperature[0]  # b head hw k k
        attn_l = torch.matmul(ql.permute(0, 1, 2, 4, 3), kl) * self.temperature[1]  # b head hw c c
        attn_g = (
            torch.matmul(qg.permute(0, 1, 3, 4, 2), kg.permute(0, 1, 3, 2, 4)) * self.temperature[2]
        )  # b head k c c
        attn_r = (
            torch.matmul(qr.permute(0, 1, 4, 3, 2), kr.permute(0, 1, 4, 2, 3)) * self.temperature[3]
        )  # b head c k k

        attn_b = rearrange(
            self.b_talking(rearrange(attn_b, "b head (h w) k1 k2 -> b head h w (k1 k2)", h=h // self.ks)),
            "b head h w (k1 k2) -> b head (h w) k1 k2",
            k1=self.ks**2,
        )
        attn_l = rearrange(
            self.l_talking(rearrange(attn_l, "b head (h w) c1 c2 -> b head h w (c1 c2)", h=h // self.ks)),
            "b head h w (c1 c2) -> b head (h w) c1 c2",
            c1=self.h_dim // self.num_heads // 4,
        )
        attn_g = torch.einsum("hklt, bhk... -> btl...", self.g_talking, attn_g)
        attn_r = torch.einsum("hcdt, bhc... -> btd...", self.r_talking, attn_r)

        if self.shift:
            if self.mask_size != (h, w):
                self.attn_mask = self.calculate_mask(h, w).to(q)
                self.mask_size = (h, w)
            attn_b = attn_b + self.attn_mask[None, None, ...]

        attn_b, attn_l, attn_g, attn_r = map(
            lambda t: torch.softmax(t, dim=-1), (attn_b, attn_l, attn_g, attn_r)
        )

        out_b = rearrange(
            torch.matmul(attn_b, vb),
            "b head (h w) (kh kw) c -> b (head c) (h kh) (w kw)",
            b=b,
            h=h // self.ks,
            kh=self.ks,
        )
        out_l = rearrange(
            torch.matmul(attn_l, vl.transpose(-1, -2)),
            "b head (h w) c (kh kw) -> b (head c) (h kh) (w kw)",
            b=b,
            h=h // self.ks,
            kh=self.ks,
        )
        out_g = rearrange(
            torch.matmul(attn_g, vg.permute(0, 1, 3, 4, 2)),
            "b head (kh kw) c (h w) -> b (head c) (h kh) (w kw)",
            b=b,
            h=h // self.ks,
            kh=self.ks,
        )
        out_r = rearrange(
            torch.matmul(attn_r, vr.transpose(-1, -3)),
            "b head c (kh kw) (h w) -> b (head c) (h kh) (w kw)",
            b=b,
            h=h // self.ks,
            kh=self.ks,
        )

        out = torch.cat([out_b, out_l, out_g, out_r], dim=1)

        if self.shift:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(-1, -2))

        out = self.project(out * self.sca(out)) + self.dw_u(u)
        out = self.project_out(out * z)

        return out

    def calculate_mask(self, H, W):
        # calculate attention mask for SW-MSA
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
        h_slices = (slice(0, -self.ks), slice(-self.ks, -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.ks), slice(-self.ks, -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.ks)  # nW, window_size, window_size, 1
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
            attn_mask == 0, float(0.0)
        )

        return attn_mask


class CSABlock(nn.Module):
    def __init__(self, dim, head, ffn_expansion_factor, idx, cross=False) -> None:
        super().__init__()
        self.cross = cross
        shift = idx % 2

        if self.cross:
            self.norm1 = LayerNorm2d(dim)
            self.norm2 = LayerNorm2d(dim)
        else:
            self.norm = LayerNorm2d(dim)

        self.m = CSAttention(
            dim, num_heads=head, ffn_expansion_factor=ffn_expansion_factor, bias=False, shift=shift
        )

    def forward(self, x):
        if self.cross:
            x, y = x.chunk(2, dim=1)
            x = x + self.m(self.norm1(x), self.norm2(y))
        else:
            x = x + self.m(self.norm(x))

        return x


class Concertormer(nn.Module):
    def __init__(
        self,
        img_channel=3,
        width=16,
        middle_blk_num=1,
        ffn_expansion_factor=1,
        enc_blk_nums=(1, 1, 1),
        dec_blk_nums=(1, 1, 1),
        enc_heads=(1, 1, 1),
        middle_heads=1,
        dec_heads=(1, 1, 1),
    ):
        super().__init__()

        self.intro = nn.Conv2d(
            in_channels=img_channel,
            out_channels=width,
            kernel_size=3,
            padding=1,
            stride=1,
            groups=1,
            bias=True,
        )
        self.ending = nn.Conv2d(
            in_channels=width,
            out_channels=img_channel,
            kernel_size=3,
            padding=1,
            stride=1,
            groups=1,
            bias=True,
        )

        self.intros = nn.ModuleList()

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        self.n_layer = len(enc_blk_nums)
        if not (self.n_layer == len(dec_blk_nums) == len(enc_heads) == len(dec_heads)):
            raise ValueError("Concertormer needs matching encoder/decoder stage and head counts.")
        if not self.n_layer or min(*enc_blk_nums, *dec_blk_nums, middle_blk_num) < 1:
            raise ValueError("Each Concertormer stage needs at least one block.")
        for i in range(self.n_layer):
            self.intros.append(
                nn.Conv2d(
                    in_channels=img_channel,
                    out_channels=width * (2 ** (i + 1)),
                    kernel_size=3,
                    padding=1,
                    stride=1,
                    groups=1,
                    bias=True,
                )
            )
        chan = width
        for num, head in zip(enc_blk_nums, enc_heads):
            self.encoders.append(
                nn.Sequential(
                    *[
                        CSABlock(chan, head, ffn_expansion_factor, i, cross=(i == 0 and len(self.encoders) > 0))
                        for i in range(num)
                    ]
                )
            )
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan = chan * 2

        self.middle_blks = nn.Sequential(
            *[
                CSABlock(chan, middle_heads, ffn_expansion_factor, i, cross=(i == 0))
                for i in range(middle_blk_num)
            ]
        )

        for num, head in zip(dec_blk_nums, dec_heads):
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan = chan // 2
            self.decoders.append(
                nn.Sequential(
                    *[CSABlock(chan, head, ffn_expansion_factor, i, cross=(i == 0)) for i in range(num)]
                )
            )

        self.padder_size = 2 ** (len(self.encoders) + 3)

    def forward(self, inp):
        H, W = inp.shape[-2:]
        inp = self.check_image_size(inp)

        x = self.intro(inp)

        encs = []
        for encoder, down, intro in zip(self.encoders, self.downs, self.intros):
            x = encoder(x)
            encs.append(x)
            x = down(x)
            resized = F.interpolate(inp, size=x.shape[-2:], mode="bilinear")
            x = torch.cat([x, intro(resized)], dim=1)

        x = self.middle_blks(x)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = torch.cat([x, enc_skip], dim=1)
            x = decoder(x)

        x = self.ending(x)
        x = x + inp

        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        if not (mod_pad_h or mod_pad_w):
            return x
        mode = "reflect" if mod_pad_h < h and mod_pad_w < w else "replicate"
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode)

# Adapted from ClimBin/ACLNet (CVPR 2025). See LICENSE and ../README.md.
# Configurable image channels and width, local imports, final output only.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from .layers import BasicConv, DetailEnhancerBlock, ResBlock, to_3d, to_4d


class EncBlock(nn.Module):
    def __init__(self, out_channel, num_head, depths=8, mlp_ratio=4, qkv_bias=False, norm_layer=nn.LayerNorm):
        super(EncBlock, self).__init__()

        self.layers = ResBlock(
            embed_dim=out_channel,
            depths=depths,
            num_heads=num_head,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
        )

    def forward(self, x, x_shape):
        return self.layers(x, x_shape)


class DecBlock(nn.Module):
    def __init__(self, out_channel, num_head, depths=8, mlp_ratio=4, qkv_bias=False, norm_layer=nn.LayerNorm):
        super(DecBlock, self).__init__()
        self.layers = ResBlock(
            embed_dim=out_channel,
            depths=depths,
            num_heads=num_head,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
        )

    def forward(self, x, x_shape):
        return self.layers(x, x_shape)


class SCM(nn.Module):
    def __init__(self, out_plane, img_channel):
        super(SCM, self).__init__()

        self.main = nn.Sequential(
            BasicConv(img_channel, out_plane // 4, kernel_size=3, stride=1, relu=True, bias=False, norm=True),
            BasicConv(
                out_plane // 4, out_plane // 2, kernel_size=1, stride=1, relu=True, bias=False, norm=True
            ),
            BasicConv(
                out_plane // 2, out_plane // 2, kernel_size=3, stride=1, relu=True, bias=False, norm=True
            ),
            BasicConv(out_plane // 2, out_plane, kernel_size=1, stride=1, relu=False),
            nn.InstanceNorm2d(out_plane, affine=True),
        )

    def forward(self, x):
        x = self.main(x)
        return x


class FAM(nn.Module):
    def __init__(self, channel):
        super(FAM, self).__init__()

        self.merge = BasicConv(channel * 2, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], dim=1))


class ACLNet(nn.Module):
    def __init__(self, img_channel=3, base_channel=32, num_res=(6, 6, 6)):
        super().__init__()

        if base_channel < 2 or base_channel % 2:
            raise ValueError("ACLNet base_channel must be a positive even number.")
        if len(num_res) != 3 or min(num_res) < 1:
            raise ValueError("ACLNet requires three positive stage depths.")
        self.base_channel = base_channel
        self.Encoder = nn.ModuleList(
            [
                EncBlock(base_channel, num_head=2, depths=num_res[0], mlp_ratio=4),
                EncBlock(base_channel * 2, num_head=4, depths=num_res[1], mlp_ratio=4),
                EncBlock(base_channel * 4, num_head=8, depths=num_res[2], mlp_ratio=4),
            ]
        )

        self.feat_extract = nn.ModuleList(
            [
                BasicConv(
                    img_channel, base_channel, kernel_size=3, relu=True, stride=1, bias=False, norm=True
                ),
                BasicConv(
                    base_channel, base_channel * 2, kernel_size=3, relu=True, stride=2, bias=False, norm=True
                ),
                BasicConv(
                    base_channel * 2,
                    base_channel * 4,
                    kernel_size=3,
                    relu=True,
                    stride=2,
                    bias=False,
                    norm=True,
                ),
                BasicConv(
                    base_channel * 4,
                    base_channel * 2,
                    kernel_size=4,
                    relu=True,
                    stride=2,
                    transpose=True,
                    bias=False,
                    norm=True,
                ),
                BasicConv(
                    base_channel * 2,
                    base_channel,
                    kernel_size=4,
                    relu=True,
                    stride=2,
                    transpose=True,
                    bias=False,
                    norm=True,
                ),
                BasicConv(
                    base_channel, img_channel, kernel_size=3, relu=False, stride=1, bias=False, norm=True
                ),
            ]
        )

        self.DEM = nn.ModuleList(
            [
                DetailEnhancerBlock(base_channel, kernel_size1=3, kernel_size2=5),
                DetailEnhancerBlock(base_channel * 2, kernel_size1=3, kernel_size2=5),
                DetailEnhancerBlock(base_channel * 2, kernel_size1=3, kernel_size2=5),
                DetailEnhancerBlock(base_channel, kernel_size1=3, kernel_size2=5),
            ]
        )

        self.Decoder = nn.ModuleList(
            [
                DecBlock(base_channel * 4, num_head=8, depths=num_res[2], mlp_ratio=4),
                DecBlock(base_channel * 2, num_head=4, depths=num_res[1], mlp_ratio=4),
                DecBlock(base_channel, num_head=2, depths=num_res[0], mlp_ratio=4),
            ]
        )

        self.Convs = nn.ModuleList(
            [
                BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
                BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
            ]
        )

        self.FAM1 = FAM(base_channel * 4)
        self.SCM1 = SCM(base_channel * 4, img_channel)
        self.FAM2 = FAM(base_channel * 2)
        self.SCM2 = SCM(base_channel * 2, img_channel)

        self.apply(self._init_weights)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)

        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)

        x_ = self.feat_extract[0](x)
        x_shape = x_.shape
        x_ = to_3d(x_)
        res1 = self.Encoder[0](x_, x_shape)
        res1 = to_4d(res1, x_shape[2], x_shape[3])

        res1 = self.DEM[0](res1)

        z = self.feat_extract[1](res1)
        z = self.FAM2(z, z2)
        z_shape = z.shape
        z = to_3d(z)
        res2 = self.Encoder[1](z, z_shape)
        res2 = to_4d(res2, z_shape[2], z_shape[3])
        res2 = self.DEM[1](res2)

        z = self.feat_extract[2](res2)
        z = self.FAM1(z, z4)
        z_shape = z.shape
        z = to_3d(z)
        z = self.Encoder[2](z, z_shape)
        z = to_4d(z, z_shape[2], z_shape[3])

        z_shape = z.shape
        z = to_3d(z)
        z = self.Decoder[0](z, z_shape)
        z = to_4d(z, z_shape[2], z_shape[3])

        z = self.feat_extract[3](z)

        z = torch.cat([z, res2], dim=1)
        z = self.Convs[0](z)
        z_shape = z.shape
        z = to_3d(z)
        z = self.Decoder[1](z, z_shape)
        z = to_4d(z, z_shape[2], z_shape[3])
        z = self.DEM[2](z)

        z = self.feat_extract[4](z)

        z = torch.cat([z, res1], dim=1)
        z = self.Convs[1](z)
        z_shape = z.shape
        z = to_3d(z)
        z = self.Decoder[2](z, z_shape)
        z = to_4d(z, z_shape[2], z_shape[3])
        z = self.DEM[3](z)
        z = self.feat_extract[5](z)

        return z + x

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

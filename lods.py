"""LoDS with three down- and up-projection branches for SAM2 Hiera Large."""

import torch
from torch import nn

from dsconv import get_coordinate_map_2D, get_interpolated_feature


class SpatialConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.GroupNorm(1, out_channels)
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class SnakeConv(nn.Module):
    def __init__(self, in_channels, out_channels, morph):
        super().__init__()
        kernel_size = 9
        self.morph = morph
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size, 3, padding=1)
        self.offset_norm = nn.GroupNorm(kernel_size, 2 * kernel_size)
        shape = (kernel_size, 1) if morph == 0 else (1, kernel_size)
        self.conv = nn.Conv2d(in_channels, out_channels, shape, stride=shape)
        self.norm = nn.GroupNorm(1, out_channels)
        self.activation = nn.ReLU()

    def forward(self, x):
        offset = self.offset_norm(self.offset_conv(x)).tanh()
        y, x_coords = get_coordinate_map_2D(offset, self.morph, 1.0, device=x.device)
        sampled = get_interpolated_feature(x, y, x_coords)
        return self.activation(self.norm(self.conv(sampled)))


class ThreeBranchUp(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        width = out_channels // 3
        self.dsconv_x = SnakeConv(in_channels, width, morph=1)
        self.dsconv_y = SnakeConv(in_channels, width, morph=0)
        self.conv = SpatialConv(in_channels, width)
        # The up-projection must support both positive and negative corrections.
        for branch in (self.dsconv_x, self.dsconv_y, self.conv):
            branch.activation = nn.Identity()

    def forward(self, x):
        return torch.cat((self.dsconv_x(x), self.dsconv_y(x), self.conv(x)), dim=1)


class ThreeUpLoDS(nn.Module):
    """Project NHWC features to rank 24 and back without adding the residual."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        if out_channels % 3:
            raise ValueError("LoDS24 requires an output width divisible by three")
        self.dsconv_x = SnakeConv(in_channels, 8, morph=1)
        self.dsconv_y = SnakeConv(in_channels, 8, morph=0)
        self.conv = SpatialConv(in_channels, 8)
        self.fusion = SpatialConv(24, 24)
        self.up = ThreeBranchUp(24, out_channels)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        features = torch.cat((self.conv(x), self.dsconv_x(x), self.dsconv_y(x)), dim=1)
        return self.up(self.fusion(features)).permute(0, 2, 3, 1)

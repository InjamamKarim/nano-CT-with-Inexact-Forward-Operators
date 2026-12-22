"""Slice-wise 2D, 2.5D, and 3D U-Net architectures for volumetric nano-CT."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(4, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet2D(nn.Module):
    """Compact residual 2D U-Net used for slice-wise and 2.5D post-processing."""

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        base_ch: int = 16,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.enc1 = _ConvBlock2D(in_ch, base_ch)
        self.enc2 = _ConvBlock2D(base_ch, base_ch * 2)
        self.bot = _ConvBlock2D(base_ch * 2, base_ch * 4)
        self.dec2 = _ConvBlock2D(base_ch * 6, base_ch * 2)
        self.dec1 = _ConvBlock2D(base_ch * 3, base_ch)
        self.head = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        out = self.head(d1)
        if self.residual and x.shape[1] >= 1:
            center_ch = x.shape[1] // 2
            out = x[:, center_ch : center_ch + out.shape[1]] + out
        return out


class SliceWise2DWrapper(nn.Module):
    """Apply a 2D post-processing network slice by slice to a 3D volume ``(B, 1, D, H, W)``."""

    def __init__(self, model_2d: nn.Module) -> None:
        super().__init__()
        self.model_2d = model_2d

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = vol.shape
        slices = vol.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        out = self.model_2d(slices)
        return out.reshape(b, d, out.shape[1], h, w).permute(0, 2, 1, 3, 4)


class UNet25D(nn.Module):
    """2.5D post-processing network feeding ``2*context + 1`` adjacent slices as channels."""

    def __init__(
        self,
        context: int = 1,
        base_ch: int = 16,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.context = context
        self.net = UNet2D(
            in_ch=2 * context + 1, out_ch=1, base_ch=base_ch, residual=residual
        )

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = vol.shape
        if c != 1:
            raise ValueError(f"UNet25D expects single-channel volume (B, 1, D, H, W), got {vol.shape}.")
        # Edge-pad along the depth axis
        padded = F.pad(vol.squeeze(1), (0, 0, 0, 0, self.context, self.context), mode="replicate")
        stacks = torch.stack(
            [padded[:, z : z + 2 * self.context + 1] for z in range(d)],
            dim=1,
        )  # (B, D, 2k+1, H, W)
        stacks = stacks.reshape(b * d, 2 * self.context + 1, h, w)
        out = self.net(stacks)
        return out.reshape(b, d, 1, h, w).permute(0, 2, 1, 3, 4)


class _ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(4, out_ch)
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet3D(nn.Module):
    """Compact residual 3D U-Net for volumetric nano-CT post-processing."""

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        base_ch: int = 8,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.enc1 = _ConvBlock3D(in_ch, base_ch)
        self.enc2 = _ConvBlock3D(base_ch, base_ch * 2)
        self.bot = _ConvBlock3D(base_ch * 2, base_ch * 4)
        self.dec2 = _ConvBlock3D(base_ch * 6, base_ch * 2)
        self.dec1 = _ConvBlock3D(base_ch * 3, base_ch)
        self.head = nn.Conv3d(base_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool3d(e1, 2))
        b = self.bot(F.avg_pool3d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        out = self.head(d1)
        if self.residual and x.shape[1] == out.shape[1]:
            out = x + out
        return out

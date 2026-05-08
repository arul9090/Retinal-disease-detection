"""
Retinal ESRGAN — Enhanced Super-Resolution GAN for Retinal Fundus Images
=========================================================================
Architecture: RRDB (Residual-in-Residual Dense Block) Network
  • Generator : 23 RRDB blocks, feature channels = 64, growth channels = 32
  • Scale     : 4× (upsampling retinal images for fine-detail analysis)
  • Tailored for retinal features: vascular networks, optic disc, macula

Reference: Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks"
           ECCVW 2018 — adapted for medical retinal imaging.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Union


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------

class DenseLayer(nn.Module):
    """Single dense layer with LeakyReLU — used inside DenseBlock."""
    def __init__(self, in_channels: int, growth_channels: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, growth_channels,
                              kernel_size=3, stride=1, padding=1, bias=True)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lrelu(self.conv(x))


class ResidualDenseBlock(nn.Module):
    """
    Residual Dense Block (RDB) with 5 dense layers.
    Each layer receives all previous feature maps as input (dense connections).
    """
    def __init__(self, num_features: int = 64, growth_channels: int = 32,
                 residual_scale: float = 0.2):
        super().__init__()
        self.residual_scale = residual_scale

        self.layers = nn.ModuleList()
        for i in range(5):
            in_ch = num_features + i * growth_channels
            out_ch = growth_channels if i < 4 else num_features
            layer = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=True),
                nn.LeakyReLU(0.2, inplace=True) if i < 4 else nn.Identity()
            )
            self.layers.append(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inputs = [x]
        for i, layer in enumerate(self.layers):
            out = layer(torch.cat(inputs, dim=1))
            inputs.append(out)
        return inputs[-1] * self.residual_scale + x


class RRDB(nn.Module):
    """
    Residual-in-Residual Dense Block (RRDB):
    Three stacked RDBs with a residual skip connection.
    Core building block of ESRGAN.
    """
    def __init__(self, num_features: int = 64, growth_channels: int = 32,
                 residual_scale: float = 0.2):
        super().__init__()
        self.residual_scale = residual_scale
        self.rdb1 = ResidualDenseBlock(num_features, growth_channels, residual_scale)
        self.rdb2 = ResidualDenseBlock(num_features, growth_channels, residual_scale)
        self.rdb3 = ResidualDenseBlock(num_features, growth_channels, residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * self.residual_scale + x


# ---------------------------------------------------------------------------
# ESRGAN Generator (RRDB-Net)
# ---------------------------------------------------------------------------

class RetinalESRGAN(nn.Module):
    """
    ESRGAN Generator (RRDB-Net) adapted for retinal fundus images.

    Architecture:
        Conv → N × RRDB → Conv → Upsample(×2) → Upsample(×2) → Conv → Conv

    Default scale = 4×: a 128×128 input becomes 512×512,
    or a 512×512 input is enhanced with super-resolved fine details.

    For retinal images we keep scale=4 and run inference on the raw image
    (before classifier normalization) so the ESRGAN sees [0, 1] pixel values.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 64,
        num_rrdb: int = 23,
        growth_channels: int = 32,
        scale: int = 4,
    ):
        super().__init__()
        self.scale = scale

        # First convolution
        self.conv_first = nn.Conv2d(in_channels, num_features, 3, 1, 1, bias=True)

        # RRDB trunk
        trunk = [RRDB(num_features, growth_channels) for _ in range(num_rrdb)]
        self.trunk = nn.Sequential(*trunk)
        self.conv_after_trunk = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)

        # Upsampling (pixel-shuffle free — use nearest + conv for stability)
        num_up = int(math.log2(scale))      # 4× → 2 stages
        up_layers = []
        for _ in range(num_up):
            up_layers += [
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*up_layers)

        # Output head
        self.conv_hr = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(num_features, out_channels, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        trunk = self.conv_after_trunk(self.trunk(feat))
        feat = feat + trunk                     # global residual
        feat = self.upsample(feat)
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return torch.clamp(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Lightweight variant for CPU / low-VRAM inference
# ---------------------------------------------------------------------------

class RetinalESRGANLite(nn.Module):
    """
    Lightweight ESRGAN for CPU / real-time inference.
    Uses 6 RRDB blocks (instead of 23) and 32 feature channels.
    Still provides meaningful retinal detail enhancement.
    Scale = 2× (sufficient for improving diagnostic quality).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3,
                 num_features: int = 32, num_rrdb: int = 6,
                 growth_channels: int = 16, scale: int = 2):
        super().__init__()
        self.scale = scale

        self.conv_first = nn.Conv2d(in_channels, num_features, 3, 1, 1)

        trunk = [RRDB(num_features, growth_channels, residual_scale=0.2)
                 for _ in range(num_rrdb)]
        self.trunk = nn.Sequential(*trunk)
        self.conv_after_trunk = nn.Conv2d(num_features, num_features, 3, 1, 1)

        num_up = int(math.log2(scale))
        up_layers = []
        for _ in range(num_up):
            up_layers += [
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(num_features, num_features, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*up_layers)

        self.conv_hr   = nn.Conv2d(num_features, num_features, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_features, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        trunk = self.conv_after_trunk(self.trunk(feat))
        feat = feat + trunk
        feat = self.upsample(feat)
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return torch.clamp(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_esrgan(
    lite: bool = False,
    pretrained_path: Optional[Path] = None,
    device: Union[str, torch.device] = 'cpu',
) -> nn.Module:
    """
    Build a RetinalESRGAN (or Lite) model and optionally load weights.

    Args:
        lite           : Use the lightweight 6-RRDB version (CPU-friendly).
        pretrained_path: Path to a .pth checkpoint. If None the model is
                         randomly initialised (still useful for testing the
                         pipeline shape; weights can be fine-tuned later).
        device         : Target device.

    Returns:
        model in eval mode on the requested device.
    """
    if lite:
        model = RetinalESRGANLite()
    else:
        model = RetinalESRGAN()

    if pretrained_path is not None and Path(pretrained_path).exists():
        state = torch.load(pretrained_path, map_location=device)
        # Support both raw state-dicts and checkpoint dicts
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        if isinstance(state, dict) and 'params_ema' in state:
            state = state['params_ema']          # BasicSR-style checkpoints
        model.load_state_dict(state, strict=False)

    model = model.to(device)
    model.eval()
    return model


if __name__ == '__main__':
    # Quick shape check
    dev = torch.device('cpu')
    g = create_esrgan(lite=True, device=dev)
    x = torch.rand(1, 3, 256, 256)
    y = g(x)
    print(f'Input : {x.shape}')   # [1,3,256,256]
    print(f'Output: {y.shape}')   # [1,3,512,512]
    print('ESRGAN Lite OK')

    g2 = create_esrgan(lite=False, device=dev)
    x2 = torch.rand(1, 3, 128, 128)
    y2 = g2(x2)
    print(f'Input : {x2.shape}')  # [1,3,128,128]
    print(f'Output: {y2.shape}')  # [1,3,512,512]
    print('ESRGAN Full OK')

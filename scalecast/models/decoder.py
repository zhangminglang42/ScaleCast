"""Shared spatial upsampling with a separate low-rank adapter per variable."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..data import REGIONAL_VARS


class VariableHead(nn.Module):
    """Parameters for one output channel, applied in a batch by the decoder."""

    def __init__(self, width: int, rank: int, patch: int):
        super().__init__()
        kernel = nn.Conv2d(width // 2, 1, kernel_size=3)
        self.weight = kernel.weight
        self.bias = kernel.bias
        self.down = nn.Conv2d(width, rank, kernel_size=1)
        self.up = nn.Conv2d(rank, patch * patch, kernel_size=1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)


class RegionalDecoder(nn.Module):
    def __init__(self, width: int, patch: int, rank: int, gain: float):
        super().__init__()
        self.patch = patch
        self.gain = gain
        self.upsample = nn.ConvTranspose2d(width, width // 2, kernel_size=patch, stride=patch)
        self.heads = nn.ModuleDict(
            {name: VariableHead(width, rank, patch) for name in REGIONAL_VARS}
        )

    def forward(self, field: Tensor) -> Tensor:
        heads = self.heads.values()
        # A single high-resolution feature map feeds all nine spatial filters.
        features = F.gelu(self.upsample(field))
        smooth = F.conv2d(
            features,
            torch.cat([h.weight for h in heads]),
            torch.cat([h.bias for h in heads]),
            padding=1,
        )

        # The low-rank branch works directly on the 64 x 64 token grid.
        # Grouping keeps each variable's patch projection independent.
        down = F.conv2d(
            field,
            torch.cat([h.down.weight for h in heads]),
            torch.cat([h.down.bias for h in heads]),
        )
        patches = F.conv2d(
            F.gelu(down),
            torch.cat([h.up.weight for h in heads]),
            torch.cat([h.up.bias for h in heads]),
            groups=len(self.heads),
        )
        return smooth + self.gain * F.pixel_shuffle(patches, self.patch)

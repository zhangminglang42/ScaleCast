"""Three-hour ScaleCast inference on the central CERRA domain."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from ..data import COARSE_SHAPE, COARSE_VARS, REGIONAL_SHAPE, REGIONAL_VARS
from .attention import GatedBlock, RegionalAttention
from .decoder import RegionalDecoder


class ScaleCast(nn.Module):
    """Predict the next normalized regional state from one pair of inputs.

    Use `load_model` to populate the learned parameters, terrain and fixed
    positional encodings. All three are part of the inference checkpoint.
    """

    def __init__(self):
        super().__init__()
        width, depth, heads = 384, 6, 8
        coarse_patch, regional_patch = 4, 8
        coarse_tokens = (COARSE_SHAPE[0] // coarse_patch) * (COARSE_SHAPE[1] // coarse_patch)
        self.grid = (REGIONAL_SHAPE[0] // regional_patch, REGIONAL_SHAPE[1] // regional_patch)
        regional_tokens = self.grid[0] * self.grid[1]

        self.embed_global = nn.Conv2d(len(COARSE_VARS), width, coarse_patch, stride=coarse_patch)
        self.embed_reg = nn.Conv2d(len(REGIONAL_VARS) + 1, width, regional_patch, stride=regional_patch)
        # Keep the exact stored sine/cosine tables and min-max scaled terrain.
        self.register_buffer("topography", torch.zeros(1, 1, *REGIONAL_SHAPE))
        self.register_buffer("pos_embed_global", torch.zeros(1, coarse_tokens, width))
        self.register_buffer("pos_embed_reg", torch.zeros(1, regional_tokens, width))
        self.blocks = nn.ModuleList(
            GatedBlock(width, RegionalAttention(width, heads, self.grid, coarse_tokens, window=4))
            for _ in range(depth)
        )
        self.unpatchify = RegionalDecoder(width, regional_patch, rank=8, gain=0.1)

    def forward(self, coarse: Tensor, regional: Tensor) -> Tensor:
        """Use forcing at t + 3 h and regional state at t, both in NCHW order."""
        if coarse.shape[1:] != (len(COARSE_VARS), *COARSE_SHAPE):
            raise ValueError(f"Expected coarse [B, 24, 128, 208], got {tuple(coarse.shape)}")
        if regional.shape[1:] != (len(REGIONAL_VARS), *REGIONAL_SHAPE):
            raise ValueError(f"Expected regional [B, 9, 512, 512], got {tuple(regional.shape)}")
        batch = regional.shape[0]
        if batch != coarse.shape[0] or batch == 0:
            raise ValueError("Coarse and regional batches must have the same positive size")

        forcing = self.embed_global(coarse).flatten(2).transpose(1, 2) + self.pos_embed_global
        terrain = self.topography.expand(batch, -1, -1, -1)
        fields = torch.cat((regional, terrain), dim=1)
        state = self.embed_reg(fields).flatten(2).transpose(1, 2) + self.pos_embed_reg
        for block in self.blocks:
            state = block(state, forcing)
        grid = state.transpose(1, 2).reshape(batch, -1, *self.grid)
        return regional + self.unpatchify(grid)


def load_model(weights_path: str | Path, device: str | torch.device = "cpu") -> ScaleCast:
    """Load a complete local safetensors checkpoint in evaluation mode."""
    # Build only the tensor shapes, avoiding a second full-sized set of weights.
    with torch.device("meta"):
        model = ScaleCast()
    weights = load_file(str(weights_path), device="cpu")
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device).eval()

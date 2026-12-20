"""Dense global-to-regional token mixing and windowed regional attention."""

import torch
from torch import Tensor, nn


def _partition(x: Tensor, side: int) -> Tensor:
    """Split [B, H, W, heads, dim] into row-major square windows."""
    batch, height, width, heads, dim = x.shape
    rows, cols = height // side, width // side
    x = x.reshape(batch, rows, side, cols, side, heads, dim)
    return x.transpose(2, 3).reshape(batch, rows, cols, side * side, heads, dim)


def _gather_context(windows: Tensor) -> Tensor:
    """Gather the nine ordered key/value groups used by the trained model.

    Both extra rows and both extra columns go at the beginning of their
    respective axes. The (2, 2) slice therefore repeats the original window.
    Symmetric padding or deduplication would change the forecast.
    """
    rows, cols = windows.shape[1:3]
    padded = torch.cat((windows[:, -2:-1], windows[:, :1], windows), dim=1)
    padded = torch.cat((padded[:, :, -2:-1], padded[:, :, :1], padded), dim=2)
    starts = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    context = [padded[:, i : i + rows, j : j + cols] for i, j in starts]
    return torch.cat([windows, *context], dim=3)


class RegionalAttention(nn.Module):
    """Mix the full coarse and regional grids, then attend within local groups."""

    def __init__(
        self,
        width: int,
        heads: int,
        grid: tuple[int, int],
        coarse_tokens: int,
        window: int,
    ):
        super().__init__()
        self.grid = grid
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim**-0.5
        self.window = window

        # Spatial indices are the channels of this convolution. Each feature
        # shares the same learned map from 5,760 positions to 4,096 positions.
        count = grid[0] * grid[1]
        self.GRConv = nn.Conv1d(count + coarse_tokens, count, kernel_size=1)
        self.GRnorm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.re_pos_embed = nn.Parameter(torch.zeros(9, heads, self.head_dim))
        self.proj = nn.Linear(width, width)

    def forward(self, regional: Tensor, coarse: Tensor) -> Tensor:
        batch, count, width = regional.shape
        combined = torch.cat((regional, coarse), dim=1)
        mixed = regional + self.GRnorm(self.GRConv(combined))
        height, grid_width = self.grid
        side = self.window
        qkv = self.qkv(mixed.reshape(batch, height, grid_width, width))
        qkv = qkv.reshape(batch, height, grid_width, 3, self.heads, self.head_dim)
        query, key, value = (_partition(t, side) for t in qkv.unbind(dim=3))

        # One batch element per window, with 16 queries and 144 keys/values.
        query = query.flatten(0, 2)
        key = _gather_context(key).flatten(0, 2)
        value = _gather_context(value).flatten(0, 2)
        # Cycle through the nine learned offsets in the original token order.
        key = key + self.re_pos_embed.repeat(side * side, 1, 1).unsqueeze(0)
        query = query.transpose(1, 2) * self.scale
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scores = query @ key.transpose(-2, -1)
        attended = scores.softmax(dim=-1) @ value

        windows = attended.transpose(1, 2).contiguous()
        windows = windows.reshape(batch, height // side, grid_width // side, side, side, width)
        tokens = windows.transpose(2, 3).reshape(batch, count, width)
        return self.proj(tokens)


class FeedForward(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class GatedBlock(nn.Module):
    """Compute each residual gate from the state before its own branch."""

    def __init__(self, width: int, attention: RegionalAttention):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = FeedForward(width)
        self.attention = attention
        self.attention_gate = nn.Linear(width, width)
        self.mlp_gate = nn.Linear(width, width)
        for gate in (self.attention_gate, self.mlp_gate):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, 2.0)

    def forward(self, x: Tensor, coarse: Tensor) -> Tensor:
        gate = self.attention_gate(x).sigmoid()
        x = x + gate * self.attention(self.norm1(x), coarse)
        gate = self.mlp_gate(x).sigmoid()
        return x + gate * self.mlp(self.norm2(x))

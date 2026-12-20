"""Check the ScaleCast architecture without downloading a model checkpoint."""

import pytest
import torch
from safetensors.torch import save_file

from scalecast.data import REGIONAL_VARS
from scalecast.models import ScaleCast, load_model
from scalecast.models.attention import _gather_context, _partition
from scalecast.models.scalecast import RelativeHumidityBounds


def test_rh_bounds_in_normalized_space():
    bounds = RelativeHumidityBounds()
    values = torch.tensor([-20., -1., 0., 1., 20., torch.nan, -torch.inf, torch.inf])
    state = values.repeat(2, len(REGIONAL_VARS), 1, 1)
    bounded = bounds(state)
    for index, name in enumerate(REGIONAL_VARS):
        expected = values.clone()
        if name in ("r2", "r_500", "r_850"):
            mean, std = RelativeHumidityBounds._defaults[name]
            expected[[0, 4]] = (torch.tensor([0., 100.]) - mean) / std
            physical = bounded[:, index, :, :5] * std + mean
            assert physical.min() >= 0 and physical.max() <= 100
        torch.testing.assert_close(bounded[:, index], expected.expand(2, 1, -1), equal_nan=True)
    torch.testing.assert_close(state[0, 0, 0], values, equal_nan=True)


def test_bound_after_residual_addition(monkeypatch):
    with torch.device("meta"):
        model = ScaleCast()
    monkeypatch.setattr(model, "_increment", lambda coarse, state: torch.full_like(state, -2.0))
    state = torch.ones(1, 9, 512, 512)
    next_state = model(torch.zeros(1, 24, 128, 208), state)
    # A negative change may exceed the lower bound while the updated state is in range.
    assert torch.all(next_state == -1.0)
    assert torch.all(state == 1.0)


def test_model_shapes_and_state():
    with torch.device("meta"):
        model = ScaleCast().eval()
        forecast = model(torch.empty(2, 24, 128, 208), torch.empty(2, 9, 512, 512))
    assert forecast.shape == (2, 9, 512, 512)
    assert len(model.blocks) == 6
    assert len(model.state_dict()) == 183
    assert sum(t.numel() for t in model.parameters()) == 159_182_865
    assert {k: tuple(v.shape) for k, v in model.named_buffers()} == {
        "pos_embed_global": (1, 1664, 384),
        "pos_embed_reg": (1, 4096, 384),
        "topography": (1, 1, 512, 512),
    }
    assert tuple(model.unpatchify.heads.keys()) == tuple(REGIONAL_VARS)
    for block in model.blocks:
        assert block.attention.GRConv.weight.shape == (4096, 5760, 1)
        assert block.attention.re_pos_embed.shape == (9, 8, 48)


@pytest.mark.parametrize(
    "coarse,regional",
    [
        ((1, 24, 128, 128), (1, 9, 512, 512)),
        ((1, 24, 128, 208), (1, 10, 512, 512)),
        ((1, 24, 128, 208), (2, 9, 512, 512)),
        ((24, 128, 208), (1, 9, 512, 512)),
        ((0, 24, 128, 208), (0, 9, 512, 512)),
    ],
)
def test_invalid_inputs(coarse, regional):
    with torch.device("meta"), pytest.raises(ValueError):
        ScaleCast()(torch.empty(coarse), torch.empty(regional))


def test_attention_order():
    """Preserve the learned key order at the first and last windows."""
    matrix = torch.arange(16 * 16).reshape(1, 16, 16, 1, 1)
    windows = _partition(matrix, 4)
    assert windows.shape == (1, 4, 4, 16, 1, 1)
    assert torch.equal(windows[0, 2, 3].flatten(), matrix[0, 8:12, 12:16].flatten())
    context = _gather_context(windows).reshape(4, 4, 9, 16)
    assert context[0, 0, :, 0].tolist() == [0, 136, 128, 128, 0, 0, 0, 8, 8]
    assert context[3, 3, :, 0].tolist() == [204, 68, 72, 76, 140, 204, 200, 196, 132]


def test_strict_loading(tmp_path):
    path = tmp_path / "broken.safetensors"
    save_file({"topography": torch.zeros(1, 1, 512, 512)}, str(path))
    with pytest.raises(RuntimeError, match="Missing key"):
        load_model(path)

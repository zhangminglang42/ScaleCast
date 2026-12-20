"""Check normalization and recurrence without a model download or GPU."""

import json

import numpy as np
import pytest
import torch

from scalecast.data import COARSE_VARS, REGIONAL_VARS, read_fields, write_fields, write_static
from scalecast.data.normalization import load_statistics
from scalecast.inference import rollout
from scalecast.models import ScaleCast


@pytest.mark.parametrize("options", [{}, {"rh_policy": "raw"}], ids=["default", "raw"])
def test_recursive_state_precision_and_no_verification_dependency(tmp_path, monkeypatch, options):
    # Exercise the real forward and state update without allocating the backbone weights.
    steps = []

    def increment(self, forcing, state):
        assert not torch.is_grad_enabled()
        assert forcing.dtype == state.dtype == torch.float32
        rh = state[0, REGIONAL_VARS.index("r2"), 0, 0].item()
        steps.append((forcing[0, 0, 0, 0].item(), state[0, 0, 0, 0].item(), rh))
        return torch.full_like(state, forcing[0, 0, 0, 0].item(), dtype=torch.bfloat16)

    def load_stub(path, device, **kwargs):
        with torch.device("meta"):
            return ScaleCast(**kwargs)

    monkeypatch.setattr(ScaleCast, "_increment", increment)
    monkeypatch.setattr(rollout, "load_model", load_stub)
    (tmp_path / "model.safetensors").write_bytes(b"test double")
    stats = {
        "coarse": {name: {"mean": 10, "std": 2} for name in COARSE_VARS},
        "regional": {name: {"mean": 100, "std": 4} for name in REGIONAL_VARS},
    }
    (tmp_path / "normalization.json").write_text(json.dumps(stats))
    lat, lon = np.meshgrid(np.linspace(61, 36, 512), np.linspace(-10, 31, 512), indexing="ij")
    cy, cx = 65.25 - 0.25 * np.arange(128), (-17.75 + 0.25 * np.arange(208)) % 360
    write_static(tmp_path / "static_fields.nc", cy, cx, lat, lon)
    start = tmp_path / "initial.nc"
    source = tmp_path / "forcing.nc"
    output = tmp_path / "forecast.nc"
    write_fields(start, kind="initial", initialization="2022110600", lead_hours=[0],
                 latitude=lat, longitude=lon, fields=[np.full((9, 512, 512), 104)])
    write_fields(source, kind="forcing", initialization="2022110600", lead_hours=[0, 6],
                 latitude=cy, longitude=cx, fields=[np.full((24, 128, 208), v) for v in (10, 14)],
                 driver="hres")
    rollout.run_forecast(model_dir=tmp_path, initial=start, forcing=source, driver="hres",
                         max_lead=6, output=output, device="cpu", **options)
    raw = options.get("rh_policy") == "raw"
    # At +6 h the model receives 100% (normalized 0) or 108% (normalized 2) from +3 h.
    assert steps == [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0 if raw else 0.0)]
    with read_fields(output, kind="forecast") as result:
        assert result.precision == "fp32" and result.forcing_interval_hours == 6
        assert result.driver == "hres" and result.initialization == "2022110600"
        assert result.lead_hours == (3, 6)
        assert result.rh_policy == ("raw" if raw else "state_clip")
        for lead, value in ((3, 108.0), (6, 116.0)):
            for name, data in zip(REGIONAL_VARS, result.at(lead)):
                limit = not raw and name in ("r2", "r_500", "r_850")
                np.testing.assert_array_equal(data, 100.0 if limit else value)


def test_invalid_rh_policy(tmp_path):
    with pytest.raises(ValueError, match="rh_policy"):
        rollout.run_forecast(model_dir=tmp_path, initial=None, forcing=None, driver="pangu",
                             device="cpu", rh_policy="unknown", output=tmp_path / "out.nc")


@pytest.mark.parametrize("std", [0.0, -1.0, float("inf")])
def test_invalid_normalization(tmp_path, std):
    path = tmp_path / "normalization.json"
    path.write_text(json.dumps({"coarse": {key: {"mean": 0, "std": std} for key in COARSE_VARS}}))
    with pytest.raises(ValueError, match="standard deviation"):
        load_statistics(path)


def test_no_cpu_bf16_fallback(tmp_path):
    with pytest.raises(ValueError, match="Use fp32 on CPU"):
        rollout.run_forecast(model_dir=tmp_path, initial=None, forcing=None, driver="pangu",
                             device="cpu", precision="bf16", output=tmp_path / "out.nc")

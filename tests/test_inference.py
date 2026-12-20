"""Check normalization and recurrence without a model download or GPU."""

import json

import numpy as np
import pytest
import torch

from scalecast.data import COARSE_VARS, REGIONAL_VARS, read_fields, write_fields, write_static
from scalecast.inference import rollout


@pytest.mark.parametrize("options", [{}, {"rh_policy": "raw"}], ids=["default", "raw"])
def test_recursive_state_precision_and_no_verification_dependency(tmp_path, monkeypatch, options):
    # The small test module returns BF16 so that the FP32 state conversion is observable.
    class TestStep:
        def __init__(self):
            self.steps = []

        def __call__(self, forcing, state):
            assert not torch.is_grad_enabled()
            assert forcing.dtype == torch.float32
            assert state.dtype == torch.float32
            # Even after a bounded export, the next step must see the full normalized state.
            assert torch.all(state == len(self.steps) + 1)
            self.steps.append((forcing[0, 0, 0, 0].item(), state[0, 0, 0, 0].item()))
            return (state + forcing[0, 0, 0, 0]).to(torch.bfloat16)

    step = TestStep()
    monkeypatch.setattr(rollout, "load_model", lambda path, device: step)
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
    assert step.steps == [(1.0, 1.0), (2.0, 2.0)]
    with read_fields(output, kind="forecast") as result:
        assert result.precision == "fp32" and result.forcing_interval_hours == 6
        assert result.driver == "hres" and result.initialization == "2022110600"
        assert result.lead_hours == (3, 6)
        assert result.rh_policy == options.get("rh_policy", "clip")
        for lead, value in ((3, 108.0), (6, 116.0)):
            for name, data in zip(REGIONAL_VARS, result.at(lead)):
                limit = result.rh_policy == "clip" and name in ("r2", "r_500", "r_850")
                np.testing.assert_array_equal(data, 100.0 if limit else value)


def test_rh_bounds_preserve_other_fields_and_nonfinite_values():
    values = np.array([-6.9, 0, 0.25, 78, 100, 117, np.nan, -np.inf, np.inf], dtype=np.float32)
    frame = np.tile(values, (len(REGIONAL_VARS), 1, 1))
    rollout._clip_relative_humidity(frame)
    for name, data in zip(REGIONAL_VARS, frame):
        expected = values.copy()
        if name in ("r2", "r_500", "r_850"):
            expected[0], expected[5] = 0, 100
        np.testing.assert_array_equal(data[0], expected)


def test_invalid_rh_policy(tmp_path):
    with pytest.raises(ValueError, match="rh_policy"):
        rollout.run_forecast(model_dir=tmp_path, initial=None, forcing=None, driver="pangu",
                             device="cpu", rh_policy="unknown", output=tmp_path / "out.nc")


@pytest.mark.parametrize("std", [0.0, -1.0, float("inf")])
def test_invalid_normalization(tmp_path, std):
    path = tmp_path / "normalization.json"
    path.write_text(json.dumps({"coarse": {key: {"mean": 0, "std": std} for key in COARSE_VARS}}))
    with pytest.raises(ValueError, match="standard deviation"):
        rollout._load_statistics(path)


def test_no_cpu_bf16_fallback(tmp_path):
    with pytest.raises(ValueError, match="Use fp32 on CPU"):
        rollout.run_forecast(model_dir=tmp_path, initial=None, forcing=None, driver="pangu",
                             device="cpu", precision="bf16", output=tmp_path / "out.nc")

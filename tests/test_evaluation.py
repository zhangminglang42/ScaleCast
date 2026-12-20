"""Known errors and numerically distinct pooled vs mean-of-leads scores."""

from collections import defaultdict
import csv
import json
import math

import numpy as np
import pytest

from scalecast.data import REGIONAL_VARS, write_fields
from scalecast.evaluation import evaluate, write_report
from scalecast.evaluation.metrics import Errors, summarize


def test_windows_units_and_denominators():
    totals = defaultdict(Errors)
    leads = range(3, 73, 3)
    errors = np.arange(1, 25)
    for lead, value in zip(leads, errors):
        for name in REGIONAL_VARS:
            scale = 98.0665 if name.startswith("z_") else 1
            totals[lead, name].update(np.array([value * scale, 999.0]), np.array([0.0, np.nan]))
    rows, windows = summarize(totals, leads, cases=1)
    assert len(rows) == 216
    assert len(windows) == 18
    assert [r["unit"] for r in rows[:9]] == [
        "Pa", "K", "percentage points", "K", "K", "dam", "dam", "percentage points", "percentage points",
    ]
    for row in windows[:9]:
        assert row["window"] == "3-30" and row["aggregation"] == "pooled"
        assert row["rmse"] == pytest.approx(math.sqrt(38.5))
        assert row["mae"] == pytest.approx(5.5)
        assert row["pixels"] == 10
    for row in windows[9:]:
        assert row["window"] == "33-72" and row["aggregation"] == "mean_of_leads"
        assert row["rmse"] == pytest.approx(17.5)
        assert row["bias"] == pytest.approx(17.5)
        assert row["pixels"] == 14
    assert summarize(totals, [3], cases=1)[1] == []


def test_nonfinite_prediction_fails_even_outside_truth_mask():
    with pytest.raises(ValueError, match="nonfinite"):
        Errors().update(np.array([0, np.nan]), np.array([0, np.nan]))
    with pytest.raises(ValueError, match="Empty"):
        Errors().update(np.array([0]), np.array([np.nan]))


def test_pair_by_timestamp_pool_by_pixels_and_save(tmp_path):
    lat, lon = np.meshgrid(np.linspace(61, 36, 512), np.linspace(-10, 31, 512), indexing="ij")
    attrs = dict(lead_hours=[3], latitude=lat, longitude=lon)
    forecasts, truths = [], []
    for case, stamp in enumerate(("2022010100", "2022010200")):
        forecasts.append(tmp_path / f"pred-{stamp}.nc")
        truths.append(tmp_path / f"ref-{stamp}.nc")
        reference = np.full((9, 512, 512), np.nan, dtype=np.float32)
        reference[:, 0, :case + 1] = 0
        prediction = np.full_like(reference, 3 if case else -1)
        write_fields(forecasts[-1], kind="forecast", initialization=stamp,
                     fields=[prediction], driver="hres", **attrs)
        write_fields(truths[-1], kind="truth", initialization=stamp, fields=[reference], **attrs)
    result = evaluate(forecasts, truths[::-1])
    assert result["rh_policy"] is None  # Files without an explicit export policy remain readable.
    assert result["initializations"] == ["2022010100", "2022010200"]
    row = result["per_lead"][0]
    assert row["pixels"] == 3 and row["cases"] == 2
    assert row["rmse"] == pytest.approx(math.sqrt(19/3))
    assert row["mae"] == pytest.approx(7/3)
    assert row["bias"] == pytest.approx(5/3)
    out = tmp_path / "scores"
    write_report(out, result)
    with pytest.raises(FileExistsError, match="new score"):
        write_report(out, result)
    assert json.loads((out / "metrics.json").read_text()) == result
    with (out / "per_lead.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 9
    with (out / "summary.csv").open() as stream:
        assert list(csv.DictReader(stream)) == []
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(forecasts * 2, truths)
    with pytest.raises(ValueError, match="Unpaired"):
        evaluate(forecasts[:1], truths[1:])
    with pytest.raises(ValueError, match="Missing forecast"):
        evaluate(forecasts, truths, max_lead=6)


@pytest.mark.parametrize("other_policy", ["raw", "clip"])
def test_evaluation_keeps_truth_and_separates_rh_policies(tmp_path, other_policy):
    lat, lon = np.meshgrid(np.linspace(61, 36, 512), np.linspace(-10, 31, 512), indexing="ij")
    forecasts, truths = [], []
    for stamp, policy in (("2022010100", "state_clip"), ("2022010200", other_policy)):
        grid = dict(initialization=stamp, lead_hours=[3], latitude=lat, longitude=lon)
        forecasts.append(tmp_path / f"pred-{stamp}.nc")
        truths.append(tmp_path / f"ref-{stamp}.nc")
        write_fields(forecasts[-1], kind="forecast", driver="pangu", attrs={"rh_policy": policy},
                     fields=[np.full((9, 512, 512), 100.0)], **grid)
        write_fields(truths[-1], kind="truth", fields=[np.full((9, 512, 512), 100.125)], **grid)
    report = evaluate(forecasts[:1], truths[:1])
    assert report["rh_policy"] == "state_clip"
    assert report["per_lead"][REGIONAL_VARS.index("r_500")]["bias"] == -0.125
    with pytest.raises(ValueError, match="RH policy"):
        evaluate(forecasts, truths)

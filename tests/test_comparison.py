"""The animated comparison is a separate, time-aligned verification step."""

from types import SimpleNamespace

import numpy as np
import pytest

from scalecast.data import REGIONAL_VARS
from scalecast.visualization.render import (
    _comparison_scales, _isobar_field, _matched_fields, visualize,
)


def _sample(*, truth=False):
    def read(lead):
        frame = np.zeros((len(REGIONAL_VARS), 4, 4), dtype=float)
        frame[REGIONAL_VARS.index("msl")] = 101200 + lead * 10 + (100 if truth else 0)
        t = frame[REGIONAL_VARS.index("t2m")]
        t[:] = 278.15 + lead - (2 if truth else 0)
        if truth:
            t[0, 0] = np.nan
        return frame

    return SimpleNamespace(initialization="2022110600", lead_hours=(3, 6),
                           latitude=np.ones((4, 4)), longitude=np.ones((4, 4)), at=read)


def test_synchronized_display_values_and_errors():
    rows = _matched_fields(_sample(), _sample(truth=True))
    assert list(rows) == [3, 6]
    assert all(np.isnan(panel[0, 0]) for panel in rows[3][0])
    np.testing.assert_allclose([x[2, 2] for x in rows[3][0]], [8, 6, 2])
    np.testing.assert_allclose([x[2, 2] for x in rows[6][1]], [1012.6, 1013.6, -1])
    scales = _comparison_scales(rows)
    for idx, (scale, errors) in enumerate(scales):
        assert errors[-1] == -errors[0] and errors[2] == 0
        for frame in rows.values():
            assert scale[0] <= np.nanmin(frame[idx][:2]) <= np.nanmax(frame[idx][:2]) <= scale[-1]


@pytest.mark.parametrize("attr,value", [("initialization", "2022110612"), ("lead_hours", (3,)),
                                       ("longitude", np.zeros((4, 4)))])
def test_invalid_reference_fails_before_rendering(attr, value):
    target = _sample(truth=True)
    setattr(target, attr, value)
    with pytest.raises(ValueError):
        _matched_fields(_sample(), target)


def test_missing_pressure_hole_is_not_filled_or_treated_as_zero():
    pressure = np.full((32, 32), 1008.)
    pressure[11:13, 9:11] = np.nan
    np.testing.assert_allclose(_isobar_field(pressure), pressure, equal_nan=True)


def test_compare_requires_an_explicit_target(tmp_path):
    with pytest.raises(ValueError, match="--truth"):
        visualize("forecast.nc", tmp_path / "pair.png", lead=24, compare=True)

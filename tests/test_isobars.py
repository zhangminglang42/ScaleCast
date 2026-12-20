"""Spatial filtering applies to the pressure overlay alone."""

import numpy as np

from scalecast.visualization.render import _isobar_field


def test_uniform_pressure_at_edges():
    pressure = np.full((48, 56), 1012.75)
    np.testing.assert_allclose(_isobar_field(pressure), pressure, atol=1e-10, rtol=0)


def test_preserve_source_and_remove_grid_noise():
    y, x = np.indices((48, 56))
    pressure = 1012.0 + 0.04 * x + 0.5 * (-1.) ** (x + y)
    original = pressure.copy()
    lines = _isobar_field(pressure)
    np.testing.assert_array_equal(pressure, original)
    np.testing.assert_allclose(lines[12:-12, 12:-12], 1012.0 + 0.04 * x[12:-12, 12:-12],
                               atol=1e-4, rtol=0)


def test_isobars_do_not_wrap_at_grid_edges():
    pressure = np.full((48, 56), 1000.0)
    pressure[0, 0] = 1005
    lines = _isobar_field(pressure)
    assert 1000 < lines[0, 0] < 1005
    np.testing.assert_allclose(lines[-1, :], 1000, atol=1e-10, rtol=0)
    np.testing.assert_allclose(lines[:, -1], 1000, atol=1e-10, rtol=0)

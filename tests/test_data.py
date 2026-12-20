"""Small deterministic fixtures for the NetCDF contract and driver adapters."""

from types import SimpleNamespace

from netCDF4 import Dataset
import numpy as np
import pytest

from scalecast.data import (
    COARSE_SHAPE, COARSE_VARS, DRIVERS, REGIONAL_SHAPE, REGIONAL_VARS,
    read_fields, read_static, write_fields, write_static,
)
from scalecast.data.drivers import Driver
from scalecast.data.schema import match_grid, validate_timeline


def grids():
    global_lat = 65.25 - 0.25 * np.arange(128)
    global_lon = (-17.75 + 0.25 * np.arange(208)) % 360
    lat, lon = np.meshgrid(np.linspace(61, 36, 512), np.linspace(-10, 31, 512), indexing="ij")
    return global_lat, global_lon, lat, lon


def test_roundtrip_grid_and_named_channels(tmp_path):
    cy, cx, y, x = grids()
    static = tmp_path / "static_fields.nc"
    write_static(static, cy, cx, y, x)
    coarse, regional = read_static(static)
    np.testing.assert_array_equal(coarse.longitude, cx)
    np.testing.assert_array_equal(regional.latitude, y)
    frame = np.broadcast_to(np.arange(24)[:, None, None], (24, *COARSE_SHAPE))
    path = tmp_path / "forcing.nc"
    write_fields(path, kind="forcing", initialization="2022022821", lead_hours=[3],
                 latitude=cy, longitude=cx, fields=[frame], driver="pangu")
    with read_fields(path, kind="forcing") as data:
        match_grid(data, coarse)
        assert data.variables == COARSE_VARS
        assert data.driver == "pangu"
        np.testing.assert_array_equal(data.at(3), frame)
    with Dataset(path) as nc:
        assert nc["q_50"][0, 0, 0] == 23
        assert nc["z_1000"].units == "m2 s-2"
        assert nc["valid_time"][0] == int(np.datetime64("2022-03-01T00", "h").astype(int))


@pytest.mark.parametrize("driver", DRIVERS)
@pytest.mark.parametrize("leads", [(0, 6, 12), (0, 3, 6, 9), (3, 6, 9)])
def test_fixed_cycle_endpoints_and_partial_horizon(driver, leads):
    accessed = []

    def at(h):
        assert h in leads
        accessed.append(h)
        return np.array([2 * h - 1], dtype=np.float32)

    source = SimpleNamespace(kind="forcing", initialization="2022010100", driver=driver, lead_hours=leads, at=at)
    frames = list(Driver(source, driver, source.initialization, 9))
    assert [h for h, _ in frames] == [3, 6, 9]
    assert [field.item() for _, field in frames] == [5, 11, 17]
    assert accessed == ([0, 6, 12] if 3 not in leads else [3, 6, 9])
    with pytest.raises(ValueError, match="extrapolation"):
        Driver(source, driver, source.initialization, 15)
    with pytest.raises(ValueError, match="initialization"):
        Driver(source, driver, "2022123100", 3)
    with pytest.raises(ValueError, match="forcing"):
        Driver(source, "hres" if driver == "pangu" else "pangu", source.initialization, 3)


@pytest.mark.parametrize("leads", [[6, 12], [0, 6, 9], [3, 3], [3, 9], [3.5], [0], [0, 75]])
def test_reject_incomplete_forcing(leads):
    with pytest.raises(ValueError):
        validate_timeline("forcing", "2022010100", leads, "hres")


def test_no_partial_output_and_no_missing_recursion_values(tmp_path):
    cy, cx, y, x = grids()
    path = tmp_path / "initial.nc"
    fields = np.zeros((1, len(REGIONAL_VARS), *REGIONAL_SHAPE), dtype=np.float32)
    fields[0, -1, 10, 20] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        write_fields(path, kind="initial", initialization="2022010100", lead_hours=[0],
                     latitude=y, longitude=x, fields=fields)
    assert not path.exists()
    with pytest.raises(ValueError, match="global crop"):
        write_static(path, cy[::-1], cx, y, x)
    assert not path.exists()


def test_validate_role_time_units_and_grid(tmp_path):
    cy, cx, y, x = grids()
    path = tmp_path / "inputs.nc"
    write_fields(path, kind="forcing", initialization="2022010100", lead_hours=[3],
                 latitude=cy, longitude=cx, fields=[np.zeros((24, *COARSE_SHAPE))], driver="graphcast")
    with pytest.raises(ValueError, match="Expected kind=initial"), read_fields(path, kind="initial"):
        pass
    with Dataset(path, "r+") as nc:
        nc["valid_time"][0] += 1
    with pytest.raises(ValueError, match="valid_time"), read_fields(path):
        pass
    with Dataset(path, "r+") as nc:
        nc["valid_time"][0] -= 1
        nc["msl"].units = "hPa"
    with pytest.raises(ValueError, match="Pa"), read_fields(path):
        pass
    first = SimpleNamespace(latitude=y, longitude=x)
    second = SimpleNamespace(latitude=y[::-1], longitude=x)
    with pytest.raises(ValueError, match="Grid latitude mismatch"):
        match_grid(first, second)

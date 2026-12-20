"""Stream one initialization at a time, in physical units on the training grids."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from netCDF4 import Dataset
import numpy as np

from .schema import (
    COARSE_SHAPE, COARSE_VARS, REGIONAL_SHAPE, REGIONAL_VARS, TIME_UNITS, UNITS,
    check_grid, validate_timeline,
)


@dataclass(frozen=True)
class Grid:
    latitude: np.ndarray
    longitude: np.ndarray


@contextmanager
def _new_file(path):
    """Never expose a partial forecast if an input or model step fails."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new output path. File exists at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / "fields.nc"
        with Dataset(temp, "w", format="NETCDF4") as nc:
            yield nc
        temp.replace(path)


def _write_grid(nc, latitude, longitude, *, coarse=False, prefix=""):
    lat, lon = check_grid(latitude, longitude, coarse)
    names = (prefix + "latitude", prefix + "longitude")
    dims = names if coarse else ("y", "x")
    for dim, size in zip(dims, COARSE_SHAPE if coarse else REGIONAL_SHAPE):
        nc.createDimension(dim, size)
    for name, values, unit in zip(names, (lat, lon), ("degrees_north", "degrees_east")):
        var = nc.createVariable(name, "f8", (name,) if coarse else dims, zlib=True, complevel=1)
        var.units = unit
        var.standard_name = name.removeprefix(prefix)
        var[:] = values
    return dims


def _variable(nc, name, dimensions, units):
    if name not in nc.variables:
        raise ValueError(f"Missing NetCDF variable {name}")
    var = nc.variables[name]
    if var.dimensions != dimensions:
        raise ValueError(f"{name} requires dimensions {dimensions}, got {var.dimensions}")
    if getattr(var, "units", None) != units:
        raise ValueError(f"{name} requires units {units!r}")
    return var


def _values(var):
    values = var[:]
    if np.ma.is_masked(values):
        raise ValueError(f"Missing values in coordinate {var.name}")
    return np.asarray(values)


def _read_grid(nc, *, coarse=False, prefix=""):
    coords = []
    for name, unit in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        var = _variable(nc, prefix + name, (prefix + name,) if coarse else ("y", "x"), unit)
        coords.append(_values(var))
    return Grid(*check_grid(*coords, coarse))


def write_static(path, coarse_latitude, coarse_longitude, latitude, longitude):
    """Store the original grid coordinates. Terrain is embedded in the model weights."""
    with _new_file(path) as nc:
        _write_grid(nc, coarse_latitude, coarse_longitude, coarse=True, prefix="coarse_")
        _write_grid(nc, latitude, longitude)


def read_static(path):
    """Return the global and regional grids in that order."""
    with Dataset(path) as nc:
        return _read_grid(nc, coarse=True, prefix="coarse_"), _read_grid(nc)


def _check_frame(frame, kind, lead):
    shape = (len(COARSE_VARS), *COARSE_SHAPE) if kind == "forcing" else (len(REGIONAL_VARS), *REGIONAL_SHAPE)
    if frame.shape != shape:
        raise ValueError(f"Expected {kind} shape {shape}, got {frame.shape} at +{lead} h")
    valid = np.isfinite(frame)
    if kind == "truth":
        if not valid.any(axis=(1, 2)).all():
            raise ValueError(f"Empty truth mask for at least one variable at +{lead} h")
    elif not valid.all():
        raise ValueError(f"Nonfinite {kind} values at +{lead} h")


def write_fields(path, *, kind, initialization, lead_hours, latitude, longitude, fields,
                 driver=None, attrs=None):
    """Write [lead, channel, row, column] or an iterable of [channel, row, column]."""
    leads = tuple(lead_hours)
    valid = validate_timeline(kind, initialization, leads, driver)
    coarse = kind == "forcing"
    names = COARSE_VARS if coarse else REGIONAL_VARS
    with _new_file(path) as nc:
        if attrs:
            if set(attrs).intersection({"kind", "initialization", "driver"}):
                raise ValueError("Pass kind, initialization and driver as named arguments")
            nc.setncatts(attrs)
        nc.kind = kind
        nc.initialization = initialization
        if driver is not None:
            nc.driver = driver
        nc.createDimension("lead_hours", len(leads))
        lead_var = nc.createVariable("lead_hours", "i4", ("lead_hours",))
        lead_var.units = "h"
        lead_var.long_name = "Hours since initialization"
        lead_var[:] = leads
        time_var = nc.createVariable("valid_time", "i8", ("lead_hours",))
        time_var.units = TIME_UNITS
        time_var.standard_name = "time"
        time_var.calendar = "proleptic_gregorian"
        time_var[:] = valid
        dims = _write_grid(nc, latitude, longitude, coarse=coarse)
        channels = []
        for name in names:
            var = nc.createVariable(
                name, "f4", ("lead_hours", *dims), zlib=True, complevel=1,
                chunksizes=(1, *(COARSE_SHAPE if coarse else REGIONAL_SHAPE)),
                fill_value=np.float32(np.nan),
            )
            var.units = UNITS[name]
            var.coordinates = "valid_time" if coarse else "valid_time latitude longitude"
            channels.append(var)
        for i, (lead, values) in enumerate(zip(leads, fields, strict=True)):
            frame = np.ma.asarray(values, dtype=np.float32).filled(np.nan)
            _check_frame(frame, kind, lead)
            for variable, data in zip(channels, frame):
                variable[i] = data


class Fields:
    """NetCDF-backed sequence. Only read the frame requested by at()."""

    def __init__(self, nc, kind):
        self.kind = getattr(nc, "kind", None)
        if kind is not None and self.kind != kind:
            raise ValueError(f"Expected kind={kind}, got {self.kind!r}")
        self.initialization = getattr(nc, "initialization", None)
        self.driver = getattr(nc, "driver", None)
        self.precision = getattr(nc, "precision", None)
        self.rh_policy = getattr(nc, "rh_policy", None)
        self.device = getattr(nc, "device", None)
        self.model_sha256 = getattr(nc, "model_sha256", None)
        self.normalization_sha256 = getattr(nc, "normalization_sha256", None)
        self.grid_sha256 = getattr(nc, "grid_sha256", None)
        cadence = getattr(nc, "forcing_interval_hours", None)
        self.forcing_interval_hours = int(cadence) if cadence is not None else None
        self.lead_hours = tuple(_values(_variable(nc, "lead_hours", ("lead_hours",), "h")).tolist())
        valid = validate_timeline(self.kind, self.initialization, self.lead_hours, self.driver)
        times = _variable(nc, "valid_time", ("lead_hours",), TIME_UNITS)
        if getattr(times, "calendar", "standard") not in ("standard", "gregorian", "proleptic_gregorian"):
            raise ValueError("A Gregorian UTC calendar is required")
        if not np.array_equal(_values(times), valid):
            raise ValueError("valid_time does not match initialization + lead_hours")
        coarse = self.kind == "forcing"
        grid = _read_grid(nc, coarse=coarse)
        self.latitude, self.longitude = grid.latitude, grid.longitude
        self.variables = COARSE_VARS if coarse else REGIONAL_VARS
        dims = ("latitude", "longitude") if coarse else ("y", "x")
        self._channels = []
        for name in self.variables:
            var = _variable(nc, name, ("lead_hours", *dims), UNITS[name])
            if var.dtype.kind != "f" or var.dtype.itemsize != 4:
                raise ValueError(f"{name} must contain float32 physical values")
            self._channels.append(var)

    def at(self, lead):
        if lead not in self.lead_hours:
            raise ValueError(f"{self.kind} file lacks +{lead} h")
        i = self.lead_hours.index(lead)
        frame = np.stack([np.ma.filled(var[i], np.nan) for var in self._channels]).astype(np.float32, copy=False)
        _check_frame(frame, self.kind, lead)
        return frame


@contextmanager
def read_fields(path, *, kind=None):
    """Open a sequence for use inside a with block, optionally checking its role."""
    with Dataset(path) as nc:
        yield Fields(nc, kind)

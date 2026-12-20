"""Physical channel order, units, spatial grids and valid times for ScaleCast-CERRA."""

from datetime import datetime, timezone
from numbers import Integral

import numpy as np


COARSE_SHAPE = (128, 208)
REGIONAL_SHAPE = (512, 512)
PRESSURE_LEVELS = (1000, 850, 500, 50)
COARSE_VARS = ("t2m", "msl", "u10", "v10") + tuple(
    f"{name}_{level}" for name in ("t", "z", "u", "v", "q") for level in PRESSURE_LEVELS
)
REGIONAL_VARS = ("msl", "t2m", "r2", "t_500", "t_850", "z_500", "z_850", "r_500", "r_850")
DRIVERS = ("pangu", "graphcast", "hres")
KINDS = ("initial", "forcing", "forecast", "truth")
_FAMILY_UNITS = {
    "msl": "Pa", "t2m": "K", "u10": "m s-1", "v10": "m s-1", "r2": "%",
    "t": "K", "z": "m2 s-2", "u": "m s-1", "v": "m s-1", "q": "kg kg-1", "r": "%",
}
UNITS = {name: _FAMILY_UNITS[name.split("_")[0]] for name in COARSE_VARS + REGIONAL_VARS}
TIME_UNITS = "hours since 1970-01-01 00:00:00"


def validate_timeline(kind, initialization, lead_hours, driver):
    """Return valid times as integer hours since the Unix epoch (UTC)."""
    if kind not in KINDS:
        raise ValueError(f"Expected one of {KINDS}, got {kind!r}")
    if kind in ("forcing", "forecast"):
        if driver not in DRIVERS:
            raise ValueError(f"Expected driver in {DRIVERS}, got {driver!r}")
    elif driver is not None:
        raise ValueError(f"{kind} must be independent of the driver")
    if not isinstance(initialization, str) or len(initialization) != 10 or not initialization.isdigit():
        raise ValueError("initialization must be a UTC string in YYYYMMDDHH format")
    start = datetime.strptime(initialization, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    leads = tuple(lead_hours)
    if not leads or any(isinstance(h, bool) or not isinstance(h, Integral) for h in leads):
        raise ValueError("lead_hours must be a nonempty vector of integer hours")
    last = int(leads[-1])
    if kind == "initial":
        if leads != (0,):
            raise ValueError("The regional initial state must contain only lead 0")
    else:
        if not 3 <= last <= 72 or last % 3:
            raise ValueError("Final lead must be a multiple of 3 in [3, 72]")
        allowed = [tuple(range(3, last + 1, 3))]
        if kind == "forcing":
            allowed.extend([tuple(range(0, last + 1, 3)), tuple(range(0, last + 1, 6))])
        if leads not in allowed:
            raise ValueError(f"Invalid {kind} leads. Use 3-hour steps or forcing endpoints at 0, 6, ...")
    return int(start.timestamp() // 3600) + np.asarray(leads, dtype=np.int64)


def check_grid(latitude, longitude, coarse):
    lat, lon = np.asarray(latitude, dtype=np.float64), np.asarray(longitude, dtype=np.float64)
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Grid coordinates must be finite")
    if coarse:
        expected_lat = 65.25 - 0.25 * np.arange(128)
        expected_lon = (-17.75 + 0.25 * np.arange(208)) % 360
        if not np.array_equal(lat, expected_lat) or not np.array_equal(lon, expected_lon):
            raise ValueError("Expected the 128 x 208 global crop in training order, longitude modulo 360")
    else:
        if lat.shape != REGIONAL_SHAPE or lon.shape != REGIONAL_SHAPE:
            raise ValueError("Regional latitude and longitude must be 512 x 512 meshes")
        signed_lon = (lon + 180) % 360 - 180
        if lat.min() < 33.5 or lat.max() > 65.25 or signed_lon.min() < -17.75 or signed_lon.max() > 34:
            raise ValueError("Regional coordinates extend outside the global crop")
    return lat, lon


def match_grid(first, second):
    """Compare corresponding pixel centers, allowing for float32 coordinate rounding."""
    for name in ("latitude", "longitude"):
        a, b = getattr(first, name), getattr(second, name)
        if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=2e-5):
            raise ValueError(f"Grid {name} mismatch. Check the crop, convention and orientation")

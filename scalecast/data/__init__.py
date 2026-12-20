"""Data contracts and NetCDF helpers."""

from .netcdf import read_fields, read_static, write_fields, write_static
from .schema import COARSE_SHAPE, COARSE_VARS, DRIVERS, REGIONAL_SHAPE, REGIONAL_VARS, UNITS

__all__ = [
    "COARSE_SHAPE", "COARSE_VARS", "DRIVERS", "REGIONAL_SHAPE", "REGIONAL_VARS", "UNITS",
    "read_fields", "read_static", "write_fields", "write_static",
]

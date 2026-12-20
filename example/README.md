# ScaleCast-CERRA · A 72-hour forecast

**Initialization** 6 November 2022, 00 UTC · **Last valid time** 9 November 2022, 00 UTC

The example follows a low-pressure system west of Ireland. ScaleCast starts from a single CERRA analysis and uses Pangu-Weather forecasts at three-hour intervals.

| File | Size | Purpose |
| --- | ---: | --- |
| [cerra_initial.nc](cerra_initial.nc) | 6.1 MiB | Required · nine regional fields at initialization |
| [pangu_forecast.nc](pangu_forecast.nc) | 38.8 MiB | Required · 24 global forecast steps on the cropped grid |
| [cerra_target.nc](cerra_target.nc) | 81.4 MiB | Optional · 24 matching CERRA analyses for verification only |

Follow the [quick start](../README.md#quick-start) from the repository root to download the ScaleCast-CERRA weights and run the forecast. Use `cerra_target.nc` only after inference to compute scores or draw comparison maps.

[NetCDF format](../docs/data_format.md) · [Checksums](SHA256SUMS) · [Data sources and attribution](DATA_SOURCES.md)

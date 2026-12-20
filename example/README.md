# ScaleCast-CERRA · A 72-hour forecast

**Initialization** 6 November 2022, 00 UTC · **Last valid time** 9 November 2022, 00 UTC

The example follows a low-pressure system west of Ireland. ScaleCast starts from a single CERRA analysis and uses Pangu-Weather forecasts at three-hour intervals.

Follow the [quick start](../README.md#quick-start) to download the model and both forecast inputs with the `hf` command. For manual downloads, save the files from [Hugging Face](https://huggingface.co/zhangming12/ScaleCast-CERRA/tree/main/example) in this `example/` directory with the names shown below.

| File | Size | Purpose |
| --- | ---: | --- |
| [cerra_initial.nc](https://huggingface.co/zhangming12/ScaleCast-CERRA/resolve/main/example/cerra_initial.nc) | 6.1 MiB | Required · nine regional fields at initialization |
| [pangu_forecast.nc](https://huggingface.co/zhangming12/ScaleCast-CERRA/resolve/main/example/pangu_forecast.nc) | 38.8 MiB | Required · 24 global forecast steps on the cropped grid |
| [cerra_target.nc](https://huggingface.co/zhangming12/ScaleCast-CERRA/resolve/main/example/cerra_target.nc) | 81.4 MiB | Optional · 24 matching CERRA analyses for verification only |

Run `python verify.py` from the repository root before inference. To compute scores or draw comparison maps, download `cerra_target.nc` after inference and run `python verify.py --evaluation`.

[NetCDF format](../docs/data_format.md) · [Checksums](SHA256SUMS) · [Data sources and attribution](DATA_SOURCES.md)

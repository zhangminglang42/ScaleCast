# ScaleCast-CERRA data format

A forecast uses one CERRA initial state, one global forecast cycle and a local model directory. Inference and forecast-only visualization never read later CERRA analyses. Evaluation, comparison plots and optional verification checks use the target file.

## Run one cycle

Follow steps 1–4 of the [quick start](../README.md#quick-start) to download and verify the model and the two [forecast inputs](../example/README.md). Run the forecast from the repository root. The example starts at 00 UTC on 6 November 2022.

```bash
python inference.py \
  --model-dir ScaleCast-CERRA \
  --initial example/cerra_initial.nc \
  --forcing example/pangu_forecast.nc \
  --driver pangu --max-lead 72 \
  --output runs/pangu/forecast.nc
```

On CUDA the model uses BF16 autocast and keeps the recurrent state in FP32. Use `--device cpu` or `--device cuda --precision fp32` for FP32 inference. To run a single step, use `--max-lead 3`. Choose a new output path for each run.

### Optional evaluation

After inference, download the matching CERRA analyses to score the forecast or [draw comparison maps](#compare-a-forecast-with-cerra).

```bash
hf download zhangming12/ScaleCast-CERRA example/cerra_target.nc --local-dir .
python verify.py --evaluation
python evaluate.py \
  --forecast runs/pangu/forecast.nc \
  --truth example/cerra_target.nc \
  --output runs/pangu/scores
```

## NetCDF files

Each file describes one initialization. Use one float32 variable per named field, in physical units. The reader stacks variables by **name** in the order given below. The order in which NetCDF stores those variables is immaterial.

| File | Global attribute `kind` | Hours from initialization | Dimensions of each field |
| --- | --- | --- | --- |
| Regional initial state | `initial` | 0 only | `(lead_hours, y, x)` |
| Global forecast | `forcing` | 3, 6, … or 0, 3, 6, … or 0, 6, 12, … | `(lead_hours, latitude, longitude)` |
| Regional forecast | `forecast` | 3, 6, … | `(lead_hours, y, x)` |
| Regional verification | `truth` | 3, 6, … | `(lead_hours, y, x)` |

Every file carries a string attribute `initialization` in UTC `YYYYMMDDHH` format, for example `2022110600`. The `forcing` and `forecast` files also carry `driver`, one of `pangu`, `graphcast`, `hres`. The CLI checks this label against `--driver`. The regional initial state and verification files have no driver label.

- `lead_hours(lead_hours)` has integer values with units `h`. Use complete sequences ending at or before +72 h.
- `valid_time(lead_hours)` equals initialization plus each lead. Use `hours since 1970-01-01 00:00:00` with a Gregorian calendar.
- `latitude` and `longitude` have units `degrees_north` and `degrees_east`. Global coordinates are vectors. Regional coordinates are two-dimensional meshes on `(y, x)`.
- All inputs to the network and all predicted fields must be finite. Verification permits missing pixels when each variable at each lead has at least one finite value.

### Global channels

The global crop has 128 rows and 208 columns on a 0.25° grid. Latitude is `65.25 - 0.25 * arange(128)`. Longitude is `(-17.75 + 0.25 * arange(208)) % 360`. Keep this column order across the Greenwich meridian. Sorting the wrapped longitudes changes the location of the fields.

| Channels, in tensor order | Quantity | Units |
| --- | --- | --- |
| `t2m`, `msl`, `u10`, `v10` | 2 m temperature, mean sea-level pressure, 10 m eastward and northward wind | `K`, `Pa`, `m s-1`, `m s-1` |
| `t_1000`, `t_850`, `t_500`, `t_50` | Temperature | `K` |
| `z_1000`, `z_850`, `z_500`, `z_50` | Geopotential | `m2 s-2` |
| `u_1000`, `u_850`, `u_500`, `u_50` | Eastward wind | `m s-1` |
| `v_1000`, `v_850`, `v_500`, `v_50` | Northward wind | `m s-1` |
| `q_1000`, `q_850`, `q_500`, `q_50` | Specific humidity | `kg kg-1` |

Pressure-level suffixes are in hPa. For each of the three drivers, obtain forecasts from a **single initialization**, select the stated levels, convert units and align all fields to the global crop before writing. For example, multiply geopotential height in metres by 9.80665 to obtain geopotential. The driver interface accepts prepared fields. Running global models, decoding provider-specific files and horizontal regridding take place upstream.

For 3 h input, step +3 uses the field at +3 directly. A +0 global field is optional. For 6 h input, provide +0 from the same driver and all bracketing endpoints. At +3 the adapter averages the +0 and +6 physical fields. At +6 it uses the +6 endpoint. This pattern repeats through the requested horizon. The adapter rejects missing endpoints and never extrapolates. Keep later regional analyses out of the global trajectory.

### Regional channels

Use the 512 × 512 central CERRA grid at approximately 5.5 km spacing. Copy the two coordinate meshes from the model package after confirming that your source fields occupy those exact pixels. A rectangular latitude–longitude grid with the same dimensions would misplace the fields.

| Channels, in tensor order | Quantity | NetCDF units | Error units |
| --- | --- | --- | --- |
| `msl` | Mean sea-level pressure | `Pa` | Pa |
| `t2m` | 2 m temperature | `K` | K |
| `r2` | 2 m relative humidity | `%` | Percentage points |
| `t_500`, `t_850` | Temperature | `K` | K |
| `z_500`, `z_850` | Geopotential | `m2 s-2` | Geopotential height in dam |
| `r_500`, `r_850` | Relative humidity | `%` | Percentage points |

Relative humidity uses the percentage scale, so 80% is encoded as 80. Store geopotential in native units. Only the evaluator converts its errors to decametres by dividing by 98.0665.

### Relative humidity in forecasts

With `--rh-policy clip` (default), `ScaleCast.forward` bounds `r2`, `r_500` and `r_850` to 0–100% after adding the decoder increment. The returned state feeds the next forecast. The NetCDF writer stores its denormalized values directly. To reproduce the unconstrained trajectory, use `--rh-policy raw` or `run_forecast(..., rh_policy="raw")`. Both modes reject nonfinite forecasts and leave the initial analysis, global forcing and verification data unchanged.

The NetCDF attribute `rh_policy` records `state_clip` for bounded feedback and `raw` for unconstrained feedback. The evaluator scores the stored values directly, copies the policy to `metrics.json` and requires the same policy across initializations. Files without the attribute can be scored together in a separate run with `rh_policy` recorded as `null`.

## Model files

| File | Contents |
| --- | --- |
| `model.safetensors` | Network weights, fixed positional encodings and the original terrain buffer |
| `normalization.json` | Training means and standard deviations indexed by domain (`coarse` or `regional`), variable name and `mean` or `std` |
| `static_fields.nc` | `coarse_latitude(coarse_latitude)`, `coarse_longitude(coarse_longitude)`, `latitude(y, x)`, `longitude(y, x)` |

The global vectors must match the crop exactly. The regional coordinate check allows up to 0.00002° per coordinate for float32 rounding. Each step normalizes its global forcing with the fixed training statistics. The network advances the normalized regional state by three hours. Only a copy of the output is converted back to physical units for storage. Forecast attributes include the model, normalization and grid file hashes, driver interval, precision and device.

## Python access

The example below reads a single field and shows how to export a new file from a stream of aligned frames. `at` takes a lead in hours. Each frame is a NumPy array with axes `(channel, row, column)`.

```python
from scalecast.data import COARSE_VARS, REGIONAL_VARS, read_fields, write_fields

with read_fields("example/cerra_initial.nc", kind="initial") as state:
    temperature = state.at(0)[REGIONAL_VARS.index("t2m")]

with read_fields("example/pangu_forecast.nc", kind="forcing") as src:
    assert src.variables == COARSE_VARS
    write_fields(
        "runs/forcing_12h.nc",
        kind="forcing", initialization=src.initialization, driver=src.driver,
        latitude=src.latitude, longitude=src.longitude,
        lead_hours=[3, 6, 9, 12],
        fields=(src.at(h) for h in (3, 6, 9, 12)),
    )
```

The writer also accepts a single array with axes `(lead, channel, row, column)`. Keep the lead dimension even for a single initial state.

## Independent evaluation

Supply one or more files after each of `--forecast` and `--truth`. The evaluator matches the two lists by UTC initialization. Duplicates and unpaired starts fail. All forecasts must use one driver, interval, precision, device type, model package and grid. By default they must end at the same lead and the verification must cover every forecast lead. Set `--max-lead 30`, for example, to evaluate a common shorter horizon.

At each lead and for each variable, the evaluator pools all finite verification pixels across supplied initializations, using float64 sums. It computes RMSE from the mean squared error, MAE from the mean absolute error and bias from the mean signed error (forecast minus verification). Each pixel has equal weight.

| Report | Interpretation |
| --- | --- |
| `per_lead.csv` | One row per lead and variable with units, RMSE, MAE, bias, valid pixel count and case count |
| `summary.csv` | One row per complete window and variable. The +3 to +30 h window pools pixel errors across all ten leads before computing the scores. The +33 to +72 h window averages the fourteen per-lead scores with equal weight. |
| `metrics.json` | Both tables, initialization inventory, lead hours and forecast metadata |

For forecasts shorter than 30 h, use `per_lead.csv`. Choose a new directory for each evaluation.

## Compare a forecast with CERRA

After inference, [download the verification file](#optional-evaluation) and run `python visualize.py --forecast runs/pangu/forecast.nc --truth example/cerra_target.nc --output runs/compare.gif`. For an individual image, add `--compare --lead 24` and select a PNG output. Omit `--truth` for a forecast-only animation or snapshot. For a single-variable PNG, pass `--truth`, `--variable` and `--lead` together.

For the two-variable comparison, the grid and initialization must match and the reanalysis must cover every forecast lead. Both absolute maps share one scale per variable across the sequence. T2m appears in °C, with differences in K. Pressure and its differences appear in hPa. White isobars are traced at 4 hPa intervals on separately smoothed pressure fields (Gaussian σ = 4 cells, about 22 km). The shading, differences and spatial RMSE use unsmoothed values on the common valid mask.

The right column shows forecast minus CERRA. Arrowheads indicate saturation outside each symmetric color range, set from the 99.5th percentile of absolute errors across all leads and rounded up to even units. All valid errors contribute to RMSE, including values beyond the color limits.

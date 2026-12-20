<h1 align="center">[ICLR 2027] ScaleCast</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2610.12401"><img src="https://img.shields.io/badge/ScaleCast-arXiv-red" alt="ScaleCast arXiv"></a>
  <a href="https://openreview.net/forum?id=Y8YqOzxVNl"><img src="https://img.shields.io/badge/ScaleCast-Paper-yellow" alt="ScaleCast Paper"></a>
  <a href="https://huggingface.co/zhangming12/ScaleCast-CERRA"><img src="https://img.shields.io/badge/Hugging%20Face-Model-blue?logo=huggingface" alt="Hugging Face Model"></a>
</p>

<p align="center"><strong>Learning Kilometer-Scale Weather Prediction with Global-Regional Alignment</strong></p>

<p align="center">Guowen Li<sup>∗</sup>, Yang Liu<sup>∗</sup>, Yujie Wang, Qiuyan Sun, Haoyuan Liang, Juepeng Zheng<sup>†</sup>, Hong Cheng, Haohuan Fu<sup>†</sup></p>

<p align="center"><sup>∗</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding authors</p>

<p align="center"><a href="#quick-start">Quick start</a> &nbsp; · &nbsp; <a href="example/README.md">Example</a></p>

ScaleCast combines global forecasts with a regional initial state to predict **nine atmospheric fields over Europe** every three hours. The model runs on a 5.5 km grid and forecasts up to 72 hours ahead.

![ScaleCast forecast, CERRA reanalysis and signed errors for 2 m temperature and mean sea level pressure](assets/compare.gif)

**North Atlantic low, 6–9 November 2022.** The forecast starts at 00 UTC on 6 November and uses Pangu-Weather guidance. The right column shows ScaleCast minus CERRA. Red indicates positive errors and blue indicates negative errors.

[+24 h comparison](assets/compare_24h.png) · [+72 h comparison](assets/compare_72h.png) · [Forecast only](assets/forecast.gif)

## News

- **December 2026** · ScaleCast was accepted at ICLR 2027.
- **October 2026** · The [preprint](https://arxiv.org/abs/2610.12401) appeared on arXiv.

## Architecture

![ScaleCast training pipeline, global–regional conversion and window attention](assets/architecture.png)

At each step, ScaleCast combines the current regional state and terrain with a global forecast valid three hours later. Each of the six GRAD blocks uses GRConv to align global and regional features, then applies local attention. The decoder predicts an increment for each regional field. The model adds these increments to the current state and bounds relative humidity before feeding the new state into the next step.

See the [architecture guide](docs/architecture.md) for tensor shapes and the implementation of each module.

## Quick start

### 1. Clone the repository

GitHub hosts the code and documentation. The [model](https://huggingface.co/zhangming12/ScaleCast-CERRA) and [example data](https://huggingface.co/zhangming12/ScaleCast-CERRA/tree/main/example) are on Hugging Face.

```bash
git clone --depth 1 https://github.com/zhangminglang42/ScaleCast.git
cd ScaleCast
```

### 2. Set up the environment

Run the remaining commands from the repository root with Python 3.11. The `huggingface_hub` package provides the `hf` command. For GPU inference, use a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your CUDA driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install huggingface_hub
```

### 3. Download the model

Download the weights, normalization statistics and grid coordinates into `ScaleCast-CERRA/`. The files are public and can be downloaded without signing in.

```bash
hf download zhangming12/ScaleCast-CERRA model.safetensors normalization.json static_fields.nc --local-dir ScaleCast-CERRA
```

### 4. Download and verify the forecast inputs

The [72-hour example](example/README.md) needs one CERRA initial state and 24 Pangu-Weather forecast steps (44.9 MiB total). The `hf` command preserves the `example/` path under the current directory. The verification script checks the SHA-256 hashes of both inputs and all three model files.

```bash
hf download zhangming12/ScaleCast-CERRA example/cerra_initial.nc example/pangu_forecast.nc --local-dir .
python verify.py
```

### 5. Forecast and visualize

```bash
python inference.py \
  --model-dir ScaleCast-CERRA \
  --initial example/cerra_initial.nc \
  --forcing example/pangu_forecast.nc \
  --driver pangu --device cuda --max-lead 72 \
  --output runs/forecast.nc

python visualize.py --forecast runs/forecast.nc --output runs/forecast.gif
```

Use `--device cpu` for CPU inference. The NetCDF output contains 24 forecasts from +3 to +72 h.

By default, the model bounds relative humidity at 2 m, 500 hPa and 850 hPa to 0–100% at every step. The bounded state feeds the next forecast, so later predictions of other variables can also change. To reproduce the unconstrained trajectory used for the example maps above, add `--rh-policy raw` to the CUDA command.

### 6. Compare with CERRA (optional)

Only the initial regional analysis enters the forecast. After inference, download the 24 matching CERRA analyses (81.4 MiB) to compute errors and generate the comparison animation.

```bash
hf download zhangming12/ScaleCast-CERRA example/cerra_target.nc --local-dir .
python verify.py --evaluation
python evaluate.py --forecast runs/forecast.nc --truth example/cerra_target.nc --output runs/scores
python visualize.py --forecast runs/forecast.nc --truth example/cerra_target.nc --output runs/compare.gif
```

## Tests

Run the tests on CPU without downloading model weights.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Global drivers

The model accepts 24 global fields on a 128 × 208 grid. Each forecast uses one initialization time throughout the rollout.

| Driver | Input schedule | Example data |
| --- | --- | --- |
| `pangu` | Supply forecasts every 3 h from +3 to +72 h. | [Hugging Face](https://huggingface.co/zhangming12/ScaleCast-CERRA/tree/main/example) |
| `graphcast` | Supply fields every 6 h from 0 to +72 h. ScaleCast interpolates intermediate steps linearly. | User supplied |
| `hres` | Select every third hour from the hourly forecast. | User supplied |

See the [NetCDF guide](docs/data_format.md) for field names, units, grid coordinates and evaluation commands. The code and weights are available for [non-commercial use](LICENSE). See [data sources and attribution](docs/data_sources.md) for the terms that apply to the example.

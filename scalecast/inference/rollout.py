"""Autoregressive ScaleCast-CERRA inference with fixed training normalization."""

from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..data import read_fields, read_static, write_fields
from ..data.drivers import Driver
from ..data.normalization import load_statistics
from ..data.schema import match_grid
from ..models import load_model


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _predict(model, initial, trajectory, statistics, device, precision):
    (global_mean, global_std), regional = statistics
    mean, std = (torch.from_numpy(v).to(device)[None] for v in regional)
    state = (torch.from_numpy(initial).to(device)[None] - mean) / std
    start = monotonic()
    total = len(trajectory.leads)
    for step, (lead, physical) in enumerate(trajectory, 1):
        normalized = np.ascontiguousarray((physical - global_mean) / global_std)
        forcing = torch.from_numpy(normalized).to(device)[None]
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with torch.inference_mode():
            with autocast:
                state = model(forcing, state).float()
            # The normalized state, in FP32, continues to the next lead.
            prediction = (state * std + mean)[0].cpu().numpy()
        yield prediction
        elapsed = monotonic() - start
        print(
            f"Forecast +{lead:02d} h | {step}/{total} ({step/total:.0%}) | "
            f"{step/elapsed:.3f} leads/s | ETA {elapsed*(total-step)/step:.0f} s",
            flush=True,
        )


def run_forecast(*, model_dir, initial, forcing, driver, output, max_lead=72, device="cuda",
                 precision=None, rh_policy="clip"):
    """Forecast from t0 and global guidance. The model bounds RH before feedback unless rh_policy is raw."""
    model_dir = Path(model_dir)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new forecast path. File exists at {output}")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if rh_policy not in ("clip", "raw"):
        raise ValueError("rh_policy must be clip or raw")
    precision = precision or ("bf16" if device == "cuda" else "fp32")
    if precision not in ("bf16", "fp32") or (device == "cpu" and precision != "fp32"):
        raise ValueError("Use fp32 on CPU, or bf16 or fp32 on CUDA")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. For a CPU run specify --device cpu")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is unavailable. Use --precision fp32 for a separate FP32 run")
    model_path = model_dir / "model.safetensors"
    stats_path = model_dir / "normalization.json"
    grids_path = model_dir / "static_fields.nc"
    coarse, regional = read_static(grids_path)
    statistics = load_statistics(stats_path)
    with read_fields(initial, kind="initial") as start, read_fields(forcing, kind="forcing") as source:
        match_grid(start, regional)
        match_grid(source, coarse)
        trajectory = Driver(source, driver, start.initialization, max_lead)
        initial_state = start.at(0)
        print(
            f"Loading ScaleCast-CERRA | {driver} {trajectory.cadence} h | "
            f"{start.initialization} UTC | {device} {precision} | +{max_lead} h | RH state: {rh_policy}",
            flush=True,
        )
        model = load_model(model_path, device=device, regional_stats=statistics[1], rh_policy=rh_policy)
        attrs = {
            "model_sha256": _digest(model_path),
            "normalization_sha256": _digest(stats_path),
            "grid_sha256": _digest(grids_path),
            "forcing_interval_hours": trajectory.cadence,
            "precision": precision,
            "rh_policy": "state_clip" if rh_policy == "clip" else "raw",
            "recurrent_state": "fp32",
            "device": device,
        }
        write_fields(
            output, kind="forecast", driver=driver, initialization=start.initialization,
            latitude=regional.latitude, longitude=regional.longitude, lead_hours=trajectory.leads,
            fields=_predict(model, initial_state, trajectory, statistics, device, precision),
            attrs=attrs,
        )
    print(f"Saved forecast to {output}", flush=True)
    return output

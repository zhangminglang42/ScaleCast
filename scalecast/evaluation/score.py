"""Score paired forecast and verification files independently of the model."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from time import monotonic

from ..data import REGIONAL_VARS, read_fields
from ..data.netcdf import Grid
from ..data.schema import match_grid
from .metrics import Errors, summarize


def _index(paths, kind):
    result = {}
    for path in paths:
        with read_fields(path, kind=kind) as data:
            if data.initialization in result:
                raise ValueError(f"Duplicate {kind} initialization {data.initialization}")
            result[data.initialization] = path
    if not result:
        raise ValueError(f"No {kind} files supplied")
    return result


def _protocol(data):
    keys = ("driver", "forcing_interval_hours", "precision", "device", "rh_policy",
            "model_sha256", "normalization_sha256", "grid_sha256")
    return {key: getattr(data, key) for key in keys}


def evaluate(forecast, truth, max_lead=None):
    """Pool matching initializations, then apply each window's aggregation rule."""
    if max_lead is not None and max_lead not in range(3, 73, 3):
        raise ValueError("max_lead must be a multiple of 3 in [3, 72]")
    forecasts = _index(forecast, "forecast")
    targets = _index(truth, "truth")
    if forecasts.keys() != targets.keys():
        missing = sorted(forecasts.keys() ^ targets.keys())
        raise ValueError(f"Unpaired initializations {missing}")
    start = monotonic()
    totals = defaultdict(Errors)
    protocol = None
    for case, init in enumerate(sorted(forecasts)):
        with read_fields(forecasts[init], kind="forecast") as pred, read_fields(targets[init], kind="truth") as ref:
            match_grid(pred, ref)
            if protocol is None:
                protocol = _protocol(pred)
                grid = Grid(pred.latitude, pred.longitude)
                leads = pred.lead_hours if max_lead is None else tuple(range(3, max_lead + 1, 3))
            match_grid(pred, grid)
            if _protocol(pred) != protocol:
                raise ValueError("Use a single driver, cadence, model, normalization, grid, device, "
                                 "precision and RH policy per evaluation")
            if max_lead is None and pred.lead_hours != leads:
                raise ValueError("Forecast horizons differ. Specify --max-lead for a common horizon")
            if min(pred.lead_hours[-1], ref.lead_hours[-1]) < leads[-1]:
                raise ValueError(f"Missing forecast or verification leads through +{leads[-1]} h at {init}")
            for i, lead in enumerate(leads, 1):
                prediction, target = pred.at(lead), ref.at(lead)
                for j, name in enumerate(REGIONAL_VARS):
                    totals[lead, name].update(prediction[j], target[j])
                elapsed = monotonic() - start
                done = case * len(leads) + i
                total = len(forecasts) * len(leads)
                print(
                    f"Score {init} +{lead:02d} h | {done}/{total} ({done/total:.0%}) | "
                    f"{done/elapsed:.3f} leads/s | ETA {elapsed*(total-done)/done:.0f} s",
                    flush=True,
                )
    per_lead, summary = summarize(totals, leads, len(forecasts))
    return {
        **protocol, "initializations": sorted(forecasts), "lead_hours": list(leads),
        "mask": "finite verification pixels", "bias": "forecast minus verification",
        "per_lead": per_lead, "summary": summary,
    }


def write_report(output, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("metrics.json", "per_lead.csv", "summary.csv"):
        path = output / filename
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose a new score directory. File exists at {path}")
    shared = ["variable", "unit", "rmse", "mae", "bias", "pixels", "cases"]
    for key, columns in (("per_lead", ["lead_hours"]), ("summary", ["window", "aggregation"])):
        with (output / f"{key}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns + shared)
            writer.writeheader()
            writer.writerows(report[key])
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved per_lead.csv, summary.csv and metrics.json to {output}", flush=True)

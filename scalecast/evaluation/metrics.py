"""Float64 error accumulation and the two reported forecast windows."""

from dataclasses import dataclass
import math

import numpy as np

from ..data import REGIONAL_VARS

UNITS = {
    "msl": "Pa", "t2m": "K", "r2": "percentage points",
    "t_500": "K", "t_850": "K", "z_500": "dam", "z_850": "dam",
    "r_500": "percentage points", "r_850": "percentage points",
}


@dataclass
class Errors:
    """Sums in native units. A truth-only mask fixes the denominator."""

    squared: float = 0.0
    absolute: float = 0.0
    signed: float = 0.0
    pixels: int = 0

    def update(self, prediction, truth):
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError("Forecast shape mismatch or nonfinite prediction")
        mask = np.isfinite(truth)
        if not mask.any():
            raise ValueError("Empty verification mask")
        error = prediction[mask].astype(np.float64) - truth[mask].astype(np.float64)
        self.squared += float(np.square(error).sum())
        self.absolute += float(np.abs(error).sum())
        self.signed += float(error.sum())
        self.pixels += error.size

    def scores(self, name):
        scale = 1 / 98.0665 if name.startswith("z_") else 1.0
        return {
            "rmse": math.sqrt(self.squared / self.pixels) * scale,
            "mae": self.absolute / self.pixels * scale,
            "bias": self.signed / self.pixels * scale,
            "pixels": self.pixels,
        }


def _window_scores(entries, name, mode):
    if mode == "pooled":
        total = Errors(
            squared=sum(e.squared for e in entries),
            absolute=sum(e.absolute for e in entries),
            signed=sum(e.signed for e in entries),
            pixels=sum(e.pixels for e in entries),
        )
        return total.scores(name)
    scores = [e.scores(name) for e in entries]
    result = {key: sum(s[key] for s in scores) / len(scores) for key in ("rmse", "mae", "bias")}
    result["pixels"] = sum(e.pixels for e in entries)
    return result


def summarize(totals, leads, cases):
    per_lead = [
        {"lead_hours": lead, "variable": name, "unit": UNITS[name],
         **totals[lead, name].scores(name), "cases": cases}
        for lead in leads for name in REGIONAL_VARS
    ]
    summary = []
    for first, last, mode in ((3, 30, "pooled"), (33, 72, "mean_of_leads")):
        window = range(first, last + 1, 3)
        if not set(window).issubset(leads):
            continue
        for name in REGIONAL_VARS:
            scores = _window_scores([totals[h, name] for h in window], name, mode)
            summary.append({
                "window": f"{first}-{last}", "aggregation": mode, "variable": name,
                "unit": UNITS[name], **scores, "cases": cases,
            })
    return per_lead, summary

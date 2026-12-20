"""Render native-grid forecast maps without a GIS runtime or a network connection."""

from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
import numpy as np
from PIL import Image, ImageColor

from ..data import read_fields
from ..data.schema import match_grid
from .fields import ERROR, VARIABLES, error_ticks, field, ticks


INK = "#102E42"
MUTED = "#466271"
ACCENT = "#006885"
FORECAST_PAIR = ("t2m", "msl")
ISOBAR_STEP_HPA = 4
ISOBAR_SIGMA_CELLS = 4.0
DRIVER = {"pangu": "Pangu-Weather", "graphcast": "GraphCast", "hres": "ECMWF HRES"}


def _outlines(data):
    # The bundled Natural Earth coastlines and borders are already in native grid pixels.
    # Refuse a different grid instead of drawing shifted geography.
    path = Path(__file__).resolve().parents[2] / "assets" / "boundaries.json"
    layers = json.loads(path.read_text(encoding="utf-8"))
    for x, y, lon, lat in layers["grid_samples"]:
        df = (data.longitude[y, x] - lon + 180) % 360 - 180
        if abs(df) > 2e-5 or abs(data.latitude[y, x] - lat) > 2e-5:
            raise ValueError("The supplied grid does not match the ScaleCast-CERRA map boundaries")
    return layers


def _labels(data, lead):
    initial = datetime.strptime(data.initialization, "%Y%m%d%H")
    valid = initial + timedelta(hours=lead)
    # The two-digit UTC hour has no timezone conversion and does not depend on user locale.
    return f"Init   {initial:%Y-%m-%d  %H} UTC", f"Valid   {valid:%Y-%m-%d  %H} UTC"


def _canvas(width, height, dpi):
    fig = Figure(figsize=(width / 100, height / 100), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _box(fig, x, y, w, h):
    """Coordinates in hundredths of an inch from the upper left of the canvas."""
    width, height = 100 * fig.get_size_inches()
    return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])


def _text(fig, x, y, text, size=12, *, weight="normal", color=INK, ha="left"):
    width, height = 100 * fig.get_size_inches()
    fig.text(x / width, 1 - y / height, text, fontsize=size, color=color, fontweight=weight,
             ha=ha, va="center", fontfamily="DejaVu Sans")


def _isobar_field(pressure, sigma=ISOBAR_SIGMA_CELLS):
    """Smooth one pressure field for contour tracing only. Keep the color field intact."""
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    result = np.asarray(pressure, dtype=np.float64)
    if not np.isfinite(result).all():
        mask = np.isfinite(result)
        weights = _isobar_field(mask.astype(float), sigma)
        filtered = _isobar_field(np.where(mask, result, 0.0), sigma)
        return np.divide(filtered, weights, where=mask & (weights > 0),
                         out=np.full_like(filtered, np.nan))
    # Separable Gaussian with reflected edges, no wrapping or temporal smoothing.
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(result, pad, mode="symmetric")
        strips = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=axis)
        result = np.einsum("ijk,k->ij", strips, kernel)
    return result


def _field_panel(fig, x, y, side, values, scale, palette, layers, contours=False):
    axes = _box(fig, x, y, side, side)
    axes.set_axis_off()
    image = axes.imshow(values, cmap=palette, vmin=scale[0], vmax=scale[-1], origin="upper",
                        interpolation="nearest")
    if contours:
        axes.contour(_isobar_field(values), levels=scale, colors="white", linewidths=0.94,
                     alpha=0.8, antialiased=True)
    for name, width, opacity in (("borders", 0.50, 0.66), ("coast", 0.64, 0.88)):
        axes.add_collection(LineCollection(layers[name], colors=INK, linewidths=width,
                                           alpha=opacity, joinstyle="round", capstyle="round"))
    axes.set_xlim(-0.5, 511.5)
    axes.set_ylim(511.5, -0.5)
    return image


def _map(fig, x, y, side, title, unit, values, scale, palette, layers, *, contours=False, error=False):
    _text(fig, x, y - 25, title, 15.5, weight="bold")
    _text(fig, x + side, y - 25, unit, 15, color=MUTED, ha="right")
    image = _field_panel(fig, x, y, side, values, scale, palette, layers, contours)
    tick_marks = scale
    if contours and len(scale) > 6:
        stride = (len(scale) - 1 + 4) // 5
        tick_marks = np.append(scale[:-1:stride], scale[-1])
        if tick_marks[-1] - tick_marks[-2] < stride * ISOBAR_STEP_HPA * 0.6:
            tick_marks = np.delete(tick_marks, -2)
    elif len(scale) > 6 and (np.max(np.abs(scale)) >= 1000 or not np.allclose(scale, np.round(scale))):
        tick_marks = np.linspace(scale[0], scale[-1], 5)
    bar = fig.colorbar(image, cax=_box(fig, x, y + side + 15, side, 12), orientation="horizontal",
                       ticks=tick_marks, extend="both" if error else "neither", extendfrac=.024)
    bar.outline.set_visible(False)
    bar.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    bar.ax.tick_params(colors=MUTED, length=3, width=.7, labelsize=11.6, pad=4)
    # Keep long pressure and negative temperature labels inside each panel.
    if not error:
        labels = bar.ax.get_xticklabels()
        labels[0].set_ha("left")
        labels[-1].set_ha("right")


def _timeline(fig, leads, lead, *, x=36, y=728, width=1060):
    axes = _box(fig, x, y, width, 35)
    axes.set_axis_off()
    axes.set_xlim(0, leads[-1])
    axes.set_ylim(-1, 1)
    axes.plot([0, leads[-1]], [0, 0], lw=2.3, color="#DAE5EA", solid_capstyle="round")
    axes.plot([0, lead], [0, 0], lw=2.3, color=ACCENT, solid_capstyle="round")
    for h in (0, *leads):
        axes.plot(h, 0, marker="o", color=ACCENT if h <= lead else "#B6C9D1",
                  ms=4.5 if h % 12 == 0 else 3, clip_on=False)
        if h in (0, leads[-1]) or (h % 12 == 0 and leads[-1] - h >= 6):
            axes.text(h, -.57, f"{h} h", color=INK if h <= lead else MUTED, ha="center", va="top", fontsize=11)
    axes.plot(lead, 0, marker="o", ms=9.6, color=ACCENT, markeredgecolor="white", markeredgewidth=1.3, clip_on=False)


def _snapshot(pred, lead, fields, scales, layers, dpi):
    fig = _canvas(1132, 830, dpi)
    init, valid = _labels(pred, lead)
    _text(fig, 36, 33, "ScaleCast-CERRA", 20, weight="bold")
    _text(fig, 36, 69, f"{DRIVER[pred.driver]} guidance", 13, color=MUTED)
    _text(fig, 492, 33, init, 13, color=MUTED)
    _text(fig, 492, 69, valid, 14.5, weight="bold")
    _text(fig, 1096, 50, f"+{lead:02d} h", 28, weight="bold", color=ACCENT, ha="right")
    for x, name, values, scale in zip((36, 584), FORECAST_PAIR, fields, scales):
        var = VARIABLES[name]
        _map(fig, x, 146, 512, var.title, var.unit, values, scale, var.palette, layers, contours=name == "msl")
    _timeline(fig, pred.lead_hours, lead)
    _text(fig, 36, 805, "CERRA grid  ·  5.5 km", 10.4, color=MUTED)
    interval = scales[1][1] - scales[1][0]
    _text(fig, 566, 805, f"Smoothed isobars every {interval:g} hPa", 10.4, ha="center", color=MUTED)
    _text(fig, 1096, 805, layers["credit"], 10.4, ha="right", color=MUTED)
    return _image(fig)


def _comparison(pred, truth_path, name, lead, layers):
    if name not in VARIABLES:
        raise ValueError(f"Unknown variable {name}")
    var = VARIABLES[name]
    with read_fields(truth_path, kind="truth") as ref:
        if ref.initialization != pred.initialization:
            raise ValueError("Forecast and reference initialization times must match")
        match_grid(pred, ref)
        target = field(ref.at(lead), name)
    target[~np.isfinite(target)] = np.nan
    forecast = field(pred.at(lead), name)
    error = forecast - target
    rmse = np.sqrt(np.nanmean(error**2))
    bias = np.nanmean(error)
    scale = ticks([forecast, target])
    fig = _canvas(1680, 790, 160)
    init, valid = _labels(pred, lead)
    _text(fig, 36, 38, var.title, 22, weight="bold")
    _text(fig, 36, 76, f"ScaleCast-CERRA  ·  {DRIVER[pred.driver]} guidance", 14, color=MUTED)
    _text(fig, 907, 39, init, 14, color=MUTED)
    _text(fig, 907, 76, valid, 16, weight="bold")
    _text(fig, 1644, 56, f"+{lead:02d} h", 30, weight="bold", color=ACCENT, ha="right")
    for x, title, values in ((36, "Forecast", forecast), (584, "CERRA reanalysis", target)):
        _map(fig, x, 151, 512, title, var.unit, values, scale, var.palette, layers)
    _map(fig, 1132, 151, 512, "Forecast − CERRA", var.error_unit, error, error_ticks(error),
         ERROR, layers, error=True)
    _text(fig, 36, 753, f"CERRA grid  ·  5.5 km     /     {layers['credit']}", 12, color=MUTED)
    _text(fig, 1644, 753, f"RMSE   {rmse:.3f} {var.error_unit}       Bias   {bias:+.3f} {var.error_unit}",
          14, ha="right", weight="bold", color=ACCENT)
    return _image(fig)


def _image(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    fig.clear()
    return image


def _save_gif(images, output, *, comparison=False):
    # One palette for the whole run avoids flicker over static labels and slowly moving fields.
    if comparison:
        ramps = [cmap(np.linspace(0, 1, n), bytes=True)[:, :3]
                 for cmap, n in ((VARIABLES['t2m'].palette, 74),
                                 (VARIABLES['msl'].palette, 74), (ERROR, 75))]
    else:
        ramps = [VARIABLES[v].palette(np.linspace(0, 1, 112), bytes=True)[:, :3] for v in FORECAST_PAIR]
    neutral = np.array([ImageColor.getrgb(color) for color in (INK, MUTED, ACCENT, "#DAE5EA", "#B6C9D1")])
    shades = np.linspace(neutral[0], [255, 255, 255], num=28 if comparison else 27)
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.vstack([*ramps, neutral, shades]).astype("uint8").tobytes())
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    delay = 620 if comparison else 360
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0, optimize=False,
                   duration=[delay] * (len(images) - 1) + [1300])


def _absolute_scales(pairs):
    temperatures, pressures = zip(*pairs)
    step = ISOBAR_STEP_HPA
    lo = np.floor(np.nanmin(pressures) / step) * step
    hi = np.ceil(np.nanmax(pressures) / step) * step
    return ticks(temperatures), np.arange(lo, max(hi, lo + step) + step, step)


def _matched_fields(pred, ref):
    """Read forecast and verification by lead on a single, validated cycle and grid."""
    if pred.initialization != ref.initialization:
        raise ValueError("Forecast and reference initialization times must match")
    match_grid(pred, ref)
    if not set(pred.lead_hours).issubset(ref.lead_hours):
        raise ValueError("Reference must cover all forecast hours for this animation")
    pairs = {}
    for lead in pred.lead_hours:
        forecast, target = pred.at(lead), ref.at(lead)
        rows = []
        for name in FORECAST_PAIR:
            actual = field(target, name)
            mask = np.isfinite(actual)
            actual[~mask] = np.nan
            estimate = np.where(mask, field(forecast, name), np.nan)
            rows.append((estimate, actual, estimate - actual))
        pairs[lead] = rows
    return pairs


def _comparison_scales(pairs):
    absolute = _absolute_scales(tuple(row[i] for row in rows)
                                for rows in pairs.values() for i in (0, 1))
    # Symmetric, robust limits spanning the full animation. Arrows mark saturated colors.
    errors = []
    for i in range(2):
        limit = error_ticks([rows[i][2] for rows in pairs.values()])[-1]
        errors.append(np.arange(-2, 3) * np.ceil(limit / 2))
    return tuple(zip(absolute, errors))


def _comparison_bar(fig, image, x, y, width, levels, *, error=False):
    labels = levels
    if not error and (len(labels) > 10 or np.max(np.abs(levels)) >= 1000):
        stride = int(np.ceil((len(levels) - 1) / 4))
        labels = np.append(levels[:-1:stride], levels[-1])
        if len(labels) > 2 and labels[-1] - labels[-2] < .6 * (labels[1] - labels[0]):
            labels = np.delete(labels, -2)
    bar = fig.colorbar(image, cax=_box(fig, x, y, width, 12), orientation="horizontal",
                       ticks=labels, extend="both" if error else "neither", extendfrac=.032)
    bar.outline.set_visible(False)
    bar.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    bar.ax.tick_params(colors=MUTED, length=3, width=.7, labelsize=12.4, pad=4)
    if not error and np.max(np.abs(levels)) >= 1000:
        ticks_text = bar.ax.get_xticklabels()
        ticks_text[0].set_ha("left")
        ticks_text[-1].set_ha("right")


def _verification_snapshot(pred, lead, rows, scales, layers, dpi):
    """One synchronized frame, with absolute fields and unsmoothed signed errors."""
    fig = _canvas(1312, 1170, dpi)
    init, valid = _labels(pred, lead)
    _text(fig, 32, 34, "ScaleCast", 23, weight="bold")
    _text(fig, 278, 34, init, 15, color=MUTED)
    _text(fig, 690, 34, valid, 16, weight="bold")
    _text(fig, 1280, 34, f"+{lead:02d} h", 26, weight="bold", color=ACCENT, ha="right")
    for x, label in zip((232, 656, 1080), ("ScaleCast forecast", "CERRA reanalysis", "Forecast − CERRA")):
        _text(fig, x, 90, label, 17, weight="bold", ha="center")
    for name, y, row, (limits, delta) in zip(FORECAST_PAIR, (119, 611), rows, scales):
        var = VARIABLES[name]
        for x, values in zip((32, 456), row[:2]):
            image = _field_panel(fig, x, y, 400, values, limits, var.palette, layers, name == "msl")
        difference = _field_panel(fig, 880, y, 400, row[2], delta, ERROR, layers)
        _text(fig, 32, y + 428, f"{var.title} ({var.unit})", 14.8, weight="bold")
        rmse = np.sqrt(np.nanmean(row[2] ** 2))
        _text(fig, 32, y + 455, f"RMSE   {rmse:.2f} {var.error_unit}", 13.5, color=MUTED)
        _comparison_bar(fig, image, 400, y + 418, 456, limits)
        _text(fig, 880, y + 431, f"Δ ({var.error_unit})", 13.8, weight="bold")
        _comparison_bar(fig, difference, 978, y + 418, 302, delta, error=True)
    _timeline(fig, pred.lead_hours, lead, x=32, y=1078, width=1248)
    _text(fig, 32, 1147, f"{DRIVER[pred.driver]} guidance  ·  5.5 km grid", 12, color=MUTED)
    _text(fig, 656, 1147, f"Smoothed isobars every {ISOBAR_STEP_HPA} hPa",
          12, ha="center", color=MUTED)
    _text(fig, 1280, 1147, layers["credit"], 12, ha="right", color=MUTED)
    return _image(fig)


def _paired_maps(pred, output, lead, layers, truth=None):
    # Still frames share limits with the full sequence. Only verification opens the target.
    if truth is None:
        fields = {}
        for hour in pred.lead_hours:
            frame = pred.at(hour)
            fields[hour] = tuple(field(frame, v) for v in FORECAST_PAIR)
        scales = _absolute_scales(fields.values())
        snapshot = _snapshot
    else:
        with read_fields(truth, kind="truth") as ref:
            fields = _matched_fields(pred, ref)
        scales = _comparison_scales(fields)
        snapshot = _verification_snapshot
    if lead is not None:
        snapshot(pred, lead, fields[lead], scales, layers, dpi=200).save(output)
        return
    start = monotonic()
    images = []
    for n, (hour, pair) in enumerate(fields.items(), 1):
        images.append(snapshot(pred, hour, pair, scales, layers, dpi=92 if truth is not None else 100))
        elapsed = monotonic() - start
        print(f"Frame {n}/{len(fields)}  +{hour:02d} h  |  {n/len(fields):.0%}  |  "
              f"{n/elapsed:.1f} frames/s  |  ETA {elapsed*(len(fields)-n)/n:.1f} s", flush=True)
    _save_gif(images, output, comparison=truth is not None)


def visualize(forecast, output, *, truth=None, lead=None, variable=None, compare=False):
    """Write a forecast GIF, a paired PNG or a comparison PNG with signed errors."""
    output = Path(output)
    extension = output.suffix.lower()
    if extension not in (".png", ".gif"):
        raise ValueError("Output must end in .gif or .png")
    if extension == ".gif" and (lead is not None or variable is not None):
        raise ValueError("GIF output uses all leads and both variables")
    if compare and (truth is None or variable is not None):
        raise ValueError("--compare requires --truth and shows both variables")
    if extension == ".png" and lead is None:
        raise ValueError("PNG output requires --lead")
    if variable is not None and truth is None:
        raise ValueError("--variable requires --truth")
    if output.exists():
        raise FileExistsError(f"Choose a new output path. File exists at {output}")
    with read_fields(forecast, kind="forecast") as pred:
        if lead is not None and lead not in pred.lead_hours:
            raise ValueError(f"No forecast for +{lead} h")
        layers = _outlines(pred)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            temp = Path(directory) / ("image" + extension)
            if truth is not None and extension == ".png" and not compare:
                _comparison(pred, truth, variable or "t2m", lead, layers).save(temp)
            else:
                _paired_maps(pred, temp, lead, layers, truth)
            temp.replace(output)
    print(f"Saved {output}", flush=True)

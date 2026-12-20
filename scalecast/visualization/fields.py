"""Display units, field ranges and colormaps shared by all frames."""

from dataclasses import dataclass
import math

from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from ..data import REGIONAL_VARS


def _ramp(name, colors):
    return LinearSegmentedColormap.from_list(name, colors.split(), N=512)


TEMPERATURE = _ramp(
    "temperature",
    "#3a2464 #3e50a6 #398aca #50b9d3 #afe4db #faf1ae #ffc55b #ed7832 #c5383c #761434",
)
HEIGHT = _ramp(
    "height",
    "#35225d #425196 #397fb7 #45a6b2 #83ccb0 #cde3a0 #f7e888 #f9b653 #df663e #912648",
)
HUMIDITY = _ramp(
    "humidity",
    "#8b4828 #d7904f #f5d68c #f8efd3 #baeddd #68c9c4 #3193af #335992 #362556",
)
ERROR = _ramp("error", "#19396d #3478b8 #88c1e4 #f8f8f5 #efae93 #d85f46 #891933")


@dataclass(frozen=True)
class Variable:
    title: str
    unit: str
    error_unit: str
    palette: LinearSegmentedColormap
    divisor: float = 1.0
    offset: float = 0.0

    def display(self, values):
        return np.asarray(values, dtype=np.float64) / self.divisor + self.offset


VARIABLES = {
    "msl": Variable("Mean sea level pressure", "hPa", "hPa", HEIGHT, 100),
    "t2m": Variable("2 m temperature", "°C", "K", TEMPERATURE, offset=-273.15),
    "r2": Variable("2 m relative humidity", "%", "pp", HUMIDITY),
}
for level in (500, 850):
    VARIABLES[f"t_{level}"] = Variable(
        f"{level} hPa temperature", "°C", "K", TEMPERATURE, offset=-273.15
    )
    VARIABLES[f"z_{level}"] = Variable(
        f"{level} hPa geopotential height", "dam", "dam", HEIGHT, 98.0665
    )
    VARIABLES[f"r_{level}"] = Variable(
        f"{level} hPa relative humidity", "%", "pp", HUMIDITY
    )


def field(frame, name):
    return VARIABLES[name].display(frame[REGIONAL_VARS.index(name)])


def ticks(values):
    """Cover all finite data with 5 to 8 roughly evenly spaced intervals."""
    low, high = np.nanmin(values), np.nanmax(values)
    if low == high:
        low, high = low - 1, high + 1
    step = (high - low) / 7
    decade = 10.0 ** math.floor(math.log10(step))
    step = min((1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10), key=lambda x: abs(step - x * decade)) * decade
    return np.arange(math.floor(low / step), math.ceil(high / step) + 1) * step


def error_ticks(values):
    """A symmetric range. Outliers are shown using the colorbar extensions."""
    q = np.nanpercentile(np.abs(values), 99.5)
    if q == 0:
        q = np.nanmax(np.abs(values)) or 1.0
    decade = 10.0 ** math.floor(math.log10(q))
    limit = math.ceil(q * 2 / decade) * decade / 2
    return np.arange(-2, 3) * (limit / 2)

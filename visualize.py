"""Plot 2 m temperature and mean sea level pressure (GIF or PNG), or compare a variable with CERRA."""

import argparse
from pathlib import Path

from scalecast.data import REGIONAL_VARS
from scalecast.visualization import visualize


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--forecast", type=Path, required=True, help="ScaleCast forecast NetCDF file")
    cli.add_argument("--output", type=Path, required=True, help="New .gif animation or .png snapshot")
    cli.add_argument("--lead", type=int, help="Forecast hour for a PNG, e.g. 24")
    cli.add_argument("--truth", type=Path, help="Matching CERRA reanalysis for verification after forecasting")
    cli.add_argument("--compare", action="store_true", help="Compare T2m and MSL in one PNG or GIF with --truth")
    cli.add_argument("--variable", choices=REGIONAL_VARS, help="Comparison variable, defaults to t2m with --truth")
    args = cli.parse_args()
    try:
        visualize(**vars(args))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

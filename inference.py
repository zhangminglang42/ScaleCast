"""Run one recursive ScaleCast-CERRA forecast with a fixed-initialization driver."""

import argparse
from pathlib import Path

from scalecast.data import DRIVERS
from scalecast.inference import run_forecast


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-dir", type=Path, required=True, help="Local model directory, e.g. ScaleCast-CERRA")
    cli.add_argument("--initial", type=Path, required=True, help="Regional t0 state, e.g. example/cerra_initial.nc")
    cli.add_argument("--forcing", type=Path, required=True, help="Global forecast, e.g. example/pangu_forecast.nc")
    cli.add_argument("--driver", choices=DRIVERS, required=True)
    cli.add_argument("--output", type=Path, required=True, help="New forecast .nc file")
    cli.add_argument("--max-lead", type=int, default=72, help="Final lead in hours, 3 to 72 by 3 (default 72)")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Default cuda")
    cli.add_argument("--precision", choices=("bf16", "fp32"), help="Default bf16 on CUDA and fp32 on CPU")
    cli.add_argument("--rh-policy", choices=("clip", "raw"), default="clip",
                     help="Limit exported relative humidity to 0–100%% (default) or keep raw values. "
                          "Neither option changes the recurrent state.")
    args = cli.parse_args()
    try:
        run_forecast(**vars(args))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

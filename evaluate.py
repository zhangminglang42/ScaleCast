"""Evaluate saved ScaleCast-CERRA forecasts against matching regional analyses."""

import argparse
from pathlib import Path

from scalecast.evaluation import evaluate, write_report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--forecast", nargs="+", type=Path, required=True, help="One or more forecast .nc files")
    cli.add_argument("--truth", nargs="+", type=Path, required=True, help="Verification files, e.g. example/cerra_target.nc")
    cli.add_argument("--output", type=Path, required=True, help="Output directory for CSV and JSON scores")
    cli.add_argument("--max-lead", type=int, help="Optional common horizon in hours, 3 to 72 by 3")
    args = cli.parse_args()
    try:
        report = evaluate(args.forecast, args.truth, args.max_lead)
        write_report(args.output, report)
    except (OSError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

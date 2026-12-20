"""Verify the ScaleCast-CERRA model and example data using SHA-256."""

import argparse
import hashlib
from pathlib import Path
import sys


# Only the files required by inference belong in these first two groups.
MODEL = {
    "model.safetensors": "abeb24710a7ce64f0f7125d3a964a33af536ebe0389a263d07c091426150c557",
    "normalization.json": "c8633257ef6ec1063d46a868c6ef8992a97e857b31d3e4c83550581750b5a69f",
    "static_fields.nc": "fb53950dac1ad91cb22fb51da8358685daf9de94d29d0f0fe2399edf8358c656",
}
INPUTS = {
    "cerra_initial.nc": "cf33f93c4d0bc2ee4023694a50aaeac391f65b82d65a6f42db25486c630f9b3a",
    "pangu_forecast.nc": "60fa54cd6fe837c09c705d47c56f56e5400db0c438590139f9ce00e4abc63979",
}
EVALUATION = {
    "cerra_target.nc": "739352d3b8d6aa2aaaa5af2bbc7c44df813116408b44e0f4438adf9d127d2602",
}


def verify_files(directory, hashes):
    for name, expected in hashes.items():
        path = directory / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Restore the file from the ScaleCast distribution.")
        print(f"OK  {path}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--model-dir", type=Path, default=Path("ScaleCast-CERRA"),
                     help="Local model files (default ScaleCast-CERRA)")
    cli.add_argument("--example-dir", type=Path, default=Path("example"),
                     help="Local example files (default example)")
    cli.add_argument("--evaluation", action="store_true", help="Also verify cerra_target.nc")
    args = cli.parse_args()

    try:
        print("Verifying ScaleCast-CERRA files using SHA-256.", flush=True)
        verify_files(args.model_dir, MODEL)
        verify_files(args.example_dir, INPUTS)
        if args.evaluation:
            verify_files(args.example_dir, EVALUATION)
    except (OSError, ValueError) as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    print("PASS  All requested checks succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

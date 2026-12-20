"""Load the fixed normalization used for both model bounds and field conversion."""

import json

import numpy as np

from .schema import COARSE_VARS, REGIONAL_VARS


def load_statistics(path):
    metadata = json.loads(path.read_text(encoding="utf-8"))

    def vectors(domain, names):
        channels = metadata.get(domain, {})
        if set(channels) != set(names):
            raise ValueError(f"Expected normalization for all {domain} channels {names}")
        mean, std = (
            np.array([channels[name][key] for name in names], dtype=np.float32)
            for key in ("mean", "std")
        )
        if mean.shape != (len(names),) or std.shape != mean.shape:
            raise ValueError(f"Expected scalar {domain} normalization statistics")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError(f"Invalid {domain} mean or standard deviation")
        return mean[:, None, None], std[:, None, None]

    return vectors("coarse", COARSE_VARS), vectors("regional", REGIONAL_VARS)

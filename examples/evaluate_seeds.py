"""Evaluate reproducibility across seeds using the default synthetic scenario."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from evaluate_filter import DEFAULT_CONFIG, compute_metrics, run_filter, run_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[*range(10), 42])
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    simulation = {**DEFAULT_CONFIG["simulation"], "duration": args.duration}
    for seed in args.seeds:
        config = {**DEFAULT_CONFIG, "simulation": simulation, "seed": seed}
        sim = run_simulation(**simulation, seed=seed)
        hist = run_filter(sim, config)
        runs.append(
            {
                "seed": seed,
                "peak_angular_rate_rad_s": float(np.linalg.norm(sim["w_body"], axis=1).max()),
                **compute_metrics(sim, hist, config["tail_fraction"])["summary"],
            }
        )
    output = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "config": {**DEFAULT_CONFIG, "simulation": simulation, "seeds": args.seeds},
        "runs": runs,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

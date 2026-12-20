"""Run the seeded OTC XVA screens and persist a compact JSON manifest."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from otcxva.experiments import run_research_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=512, help="Base Monte Carlo path count")
    parser.add_argument("--seed", type=int, default=2026, help="NumPy random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/results/first_pass.json"),
        help="Destination JSON path",
    )
    args = parser.parse_args()
    if args.paths < 128:
        parser.error("--paths must be at least 128 for the experiment ladder")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    suite = run_research_suite(base_paths=args.paths, seed=args.seed)
    local_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    payload = {
        "metadata": {
            "run_date": local_now.date().isoformat(),
            "created_at": local_now.isoformat(),
            "base_paths": args.paths,
            "seed": args.seed,
            "scope": "synthetic OTC IRS portfolio; exploratory screens only",
            "interpretation": (
                "Single-seed hypothesis screens, not calibrated estimates or statistical conclusions. "
                "Confidence intervals and independent-seed replication remain outstanding."
            ),
        },
        "experiments": {
            name: frame.to_dict(orient="records") for name, frame in suite.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote reproducible experiment manifest to {args.output}")


if __name__ == "__main__":
    main()

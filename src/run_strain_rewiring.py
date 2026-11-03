"""Stage-1 strain accessory-to-core feasibility.

Run from the repository root with the gnn environment:

  python src/run_strain_rewiring.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from strain_rewiring.pipeline import run_stage1  # noqa: E402
from strain_rewiring.simulate import DEFAULT_ECOLI  # noqa: E402

LOGGER_CONFIGURATION = {
    "format": "%(asctime)s %(levelname)-8s %(funcName)s %(message)s",
    "datefmt": "%d %h %Y %H:%M:%S",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results/strain_rewiring_feasibility"))
    parser.add_argument("--fasta", type=Path, default=DEFAULT_ECOLI)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, **LOGGER_CONFIGURATION)
    summary = run_stage1(args.outdir, args.fasta, args.seed)
    print(json.dumps({"decision": summary["decision"], "reason": summary["reason"]}, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate saved gene-function models, including the background sweep."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gene_function.engine import evaluate_saved


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results/gene_function"))
    return parser.parse_args()


def main() -> None:
    args = get_args()
    if not (args.outdir / "cohort.pkl").exists():
        raise SystemExit(f"no cohort at {args.outdir}; run src/train_gene_function.py first")
    evaluate_saved(args.outdir)


if __name__ == "__main__":
    main()

"""Train every gene-function ablation on the synthetic genome-holdout cohort."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gene_function.data import GenerateConfig
from gene_function.engine import train_and_save


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results/gene_function"))
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated training seeds")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Adam learning rate. 0.01 matches the repository GCN default; 0.001 was still climbing at epoch 40")
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=8)
    parser.add_argument("--n-val", type=int, default=2)
    parser.add_argument("--n-test", type=int, default=2)
    parser.add_argument("--genes-per-genome", type=int, default=6)
    parser.add_argument("--gene-length", type=int, default=90)
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--read-length", type=int, default=36)
    parser.add_argument("--coverage", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = get_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise SystemExit("pass at least one seed")
    if min(args.n_train, args.n_val, args.n_test) < 1:
        raise SystemExit("train, validation, and test each need at least one genome")
    config = GenerateConfig(
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        genes_per_genome=args.genes_per_genome,
        gene_length=args.gene_length,
        k=args.k,
        read_length=args.read_length,
        coverage=args.coverage,
        seed=args.data_seed,
    )
    train_and_save(args.outdir, config, seeds, args.epochs, args.lr, args.hidden)


if __name__ == "__main__":
    main()

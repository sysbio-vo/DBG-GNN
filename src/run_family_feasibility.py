"""Prepare genes and score family-assignment baselines.

Run from the repository root with the environment that has pyrodigal, scikit-learn,
and torch:

  python src/run_family_feasibility.py prepare --genomes-dir /tmp/family_feasibility/genomes \\
      --kyiv /path/to/contigs.fasta --outdir /tmp/family_feasibility/work
  python src/run_family_feasibility.py analyze --workdir /tmp/family_feasibility/work \\
      --outdir results/family_feasibility
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from family_feasibility.catalog import (  # noqa: E402
    load_cutoffs_table,
    parse_clans,
    parse_domtblout,
    parse_hmm_cutoffs,
    write_cutoffs_table,
)
from family_feasibility.pipeline import analyze, prepare, window_from_fasta, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--genomes-dir", type=Path, required=True)
    prep.add_argument("--kyiv", type=Path, default=None)
    prep.add_argument("--outdir", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=20261028)

    cut = sub.add_parser("cutoffs")
    cut.add_argument("--hmm", type=Path, required=True)
    cut.add_argument("--out", type=Path, required=True)

    ann = sub.add_parser("analyze")
    ann.add_argument("--workdir", type=Path, required=True)
    ann.add_argument("--outdir", type=Path, required=True)
    ann.add_argument("--hits", type=Path, default=None)
    ann.add_argument("--clans", type=Path, default=Path("/tmp/family_feasibility/db/Pfam-A.clans.tsv.gz"))
    ann.add_argument("--cutoffs", type=Path, default=None)
    ann.add_argument("--hmm", type=Path, default=None)
    ann.add_argument("--homologs", type=Path, default=None)
    ann.add_argument("--window-fasta", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "prepare":
        summary = prepare(args.genomes_dir, args.kyiv, args.outdir, seed=args.seed)
        print(json.dumps({key: summary[key] for key in summary if key != "organisms"}, indent=2))
        return
    if args.command == "cutoffs":
        write_cutoffs_table(parse_hmm_cutoffs(args.hmm), args.out)
        print(f"wrote {args.out}")
        return

    hits_path = args.hits or (args.workdir / "hits.domtbl")
    cutoffs_path = args.cutoffs or (args.workdir / "cutoffs.tsv")
    if cutoffs_path.exists():
        cutoffs = load_cutoffs_table(cutoffs_path)
    elif args.hmm is not None:
        cutoffs = parse_hmm_cutoffs(args.hmm)
        write_cutoffs_table(cutoffs, cutoffs_path)
    else:
        raise SystemExit(f"missing cutoffs table {cutoffs_path}")
    clans = parse_clans(args.clans)
    print(f"parsing {hits_path}", flush=True)
    hits = parse_domtblout(hits_path, cutoffs, clans)
    print(f"proteins with hits: {len(hits)}", flush=True)
    window = window_from_fasta(args.window_fasta) if args.window_fasta else None
    homologs = args.homologs if args.homologs is not None else args.workdir / "homologs.tsv"
    payload = analyze(args.workdir, hits, clans, args.outdir, homolog_path=homologs, nucleotide_window=window)
    summary_path = args.workdir / "prepare_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    write_report(payload, summary, args.outdir / "REPORT.md")
    print(payload["decision"]["label"])
    print(payload["decision"]["reason"])


if __name__ == "__main__":
    main()

"""STRING/GO fragment annotation pilot.

Run from the repository root with the gnn environment:

  python src/run_function_pilot.py fetch
  python src/run_function_pilot.py audit --outdir results/function_pilot
  python src/run_function_pilot.py prepare
  python src/run_function_pilot.py evaluate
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

from function_pilot.audit import audit_dataset  # noqa: E402
from function_pilot.candidate_pipeline import (  # noqa: E402
    run_graph,
    run_predict,
    run_recover,
    run_retrieve,
    write_candidate_report,
)
from function_pilot.catalog import run_catalog  # noqa: E402
from function_pilot.config import (  # noqa: E402
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_CANDIDATE_RESULTS,
    DEFAULT_CATALOG_DIR,
    DEFAULT_CATALOG_RESULTS,
    DEFAULT_PFAM_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_REPR_DIR,
    DEFAULT_REPR_RESULTS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STRING_DIR,
    DEFAULT_WORK_DIR,
    SEED,
)
from function_pilot.pipeline import evaluate, fetch_files, prepare  # noqa: E402
from function_pilot.representation import run_representation  # noqa: E402
from function_pilot.splits import find_mmseqs  # noqa: E402

LOGGER_CONFIGURATION = {
    "format": "%(asctime)s %(levelname)-8s %(funcName)s %(message)s",
    "datefmt": "%d %h %Y %H:%M:%S",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch")
    fetch.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)

    aud = sub.add_parser("audit")
    aud.add_argument("--string-dir", type=Path, default=DEFAULT_STRING_DIR)
    aud.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    aud.add_argument("--outdir", type=Path, default=DEFAULT_RESULTS_DIR)

    prep = sub.add_parser("prepare")
    prep.add_argument("--string-dir", type=Path, default=DEFAULT_STRING_DIR)
    prep.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    prep.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    prep.add_argument("--seed", type=int, default=SEED)
    prep.add_argument("--mmseqs", type=Path, default=None)
    prep.add_argument("--threads", type=int, default=4)

    ev = sub.add_parser("evaluate")
    ev.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    ev.add_argument("--outdir", type=Path, default=DEFAULT_RESULTS_DIR)
    ev.add_argument("--seeds", type=int, nargs="+", default=[SEED, SEED + 1, SEED + 2])
    ev.add_argument("--mmseqs", type=Path, default=None)
    ev.add_argument("--threads", type=int, default=4)

    ret = sub.add_parser("retrieve")
    ret.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    ret.add_argument("--outdir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    ret.add_argument("--mmseqs", type=Path, default=None)
    ret.add_argument("--threads", type=int, default=8)
    ret.add_argument("--seed", type=int, default=SEED)

    graph_p = sub.add_parser("graph")
    graph_p.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    graph_p.add_argument("--canddir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    graph_p.add_argument("--seed", type=int, default=SEED)

    rec = sub.add_parser("recover")
    rec.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    rec.add_argument("--canddir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    rec.add_argument("--outdir", type=Path, default=DEFAULT_CANDIDATE_RESULTS)
    rec.add_argument("--seed", type=int, default=SEED)

    pred = sub.add_parser("predict")
    pred.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    pred.add_argument("--canddir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    pred.add_argument("--outdir", type=Path, default=DEFAULT_CANDIDATE_RESULTS)
    pred.add_argument("--seed", type=int, default=SEED)

    cat = sub.add_parser("catalog")
    cat.add_argument("--workdir", type=Path, default=DEFAULT_CATALOG_DIR)
    cat.add_argument("--outdir", type=Path, default=DEFAULT_CATALOG_RESULTS)
    cat.add_argument("--mmseqs", type=Path, default=None)
    cat.add_argument("--threads", type=int, default=8)
    cat.add_argument("--seed", type=int, default=SEED)
    cat.add_argument("--contigs", type=Path, default=None)
    cat.add_argument("--skip-assemble", action="store_true")

    repr_p = sub.add_parser("representation")
    repr_p.add_argument("--workdir", type=Path, default=DEFAULT_WORK_DIR)
    repr_p.add_argument("--outdir", type=Path, default=DEFAULT_REPR_RESULTS)
    repr_p.add_argument("--repr-dir", type=Path, default=DEFAULT_REPR_DIR)
    repr_p.add_argument("--pfam-dir", type=Path, default=DEFAULT_PFAM_DIR)
    repr_p.add_argument("--mmseqs", type=Path, default=None)
    repr_p.add_argument("--threads", type=int, default=8)
    repr_p.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, **LOGGER_CONFIGURATION)

    if args.command == "fetch":
        downloaded = fetch_files(args.raw_dir)
        print(json.dumps({"downloaded": downloaded, "raw_dir": str(args.raw_dir)}, indent=2))
        return
    if args.command == "audit":
        report = audit_dataset(args.string_dir, args.raw_dir)
        args.outdir.mkdir(parents=True, exist_ok=True)
        out = args.outdir / "audit.json"
        out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("labeled_fraction", "proceed", "blockers", "mapping") if k in report}, indent=2))
        print(f"wrote {out}")
        return
    if args.command == "prepare":
        mmseqs = args.mmseqs or find_mmseqs()
        summary = prepare(args.string_dir, args.raw_dir, args.workdir, args.seed, mmseqs, args.threads)
        print(json.dumps(summary, indent=2))
        return
    if args.command == "evaluate":
        mmseqs = args.mmseqs or find_mmseqs()
        summary = evaluate(args.workdir, args.outdir, tuple(args.seeds), mmseqs, args.threads)
        print(json.dumps({"decision": summary["decision"], "reason": summary["reason"], "seconds": summary["seconds"]}, indent=2))
        return
    if args.command == "retrieve":
        mmseqs = args.mmseqs or find_mmseqs()
        summary = run_retrieve(args.workdir, args.outdir, mmseqs, args.threads, args.seed)
        print(json.dumps(summary, indent=2))
        return
    if args.command == "graph":
        summary = run_graph(args.workdir, args.canddir, args.seed)
        print(json.dumps(summary, indent=2))
        return
    if args.command == "recover":
        summary = run_recover(args.workdir, args.canddir, args.outdir, args.seed)
        print(json.dumps({"gate_passed": summary["gate_passed"], "gate_reason": summary["gate_reason"]}, indent=2))
        return
    if args.command == "catalog":
        mmseqs = args.mmseqs or find_mmseqs()
        summary = run_catalog(
            args.workdir,
            args.outdir,
            mmseqs=mmseqs,
            threads=args.threads,
            seed=args.seed,
            skip_assemble=args.skip_assemble,
            contigs=args.contigs,
        )
        print(json.dumps({"decision": summary["decision"], "reason": summary["reason"]}, indent=2))
        return
    if args.command == "representation":
        mmseqs = args.mmseqs or find_mmseqs()
        summary = run_representation(
            args.workdir,
            args.outdir,
            args.repr_dir,
            args.pfam_dir,
            mmseqs=mmseqs,
            threads=args.threads,
            seed=args.seed,
        )
        print(json.dumps({"decision": summary["decision"], "reason": summary["reason"]}, indent=2))
        return

    summary = run_predict(args.workdir, args.canddir, args.outdir, args.seed)
    retrieve = json.loads((args.canddir / "retrieve.json").read_text())
    graph = json.loads((args.canddir / "graph.json").read_text())
    recover = json.loads((args.canddir / "recover.json").read_text())
    write_candidate_report(args.outdir, retrieve, graph, recover, summary)
    print(json.dumps({"decision": summary["decision"], "reason": summary["reason"]}, indent=2))


if __name__ == "__main__":
    main()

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
from function_pilot.config import (  # noqa: E402
    DEFAULT_RAW_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STRING_DIR,
    DEFAULT_WORK_DIR,
    SEED,
)
from function_pilot.pipeline import evaluate, fetch_files, prepare  # noqa: E402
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

    mmseqs = args.mmseqs or find_mmseqs()
    summary = evaluate(args.workdir, args.outdir, tuple(args.seeds), mmseqs, args.threads)
    print(json.dumps({"decision": summary["decision"], "reason": summary["reason"], "seconds": summary["seconds"]}, indent=2))


if __name__ == "__main__":
    main()

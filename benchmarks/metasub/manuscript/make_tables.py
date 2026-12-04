"""Tables 1 and 2 of the manuscript, from the saved outputs of the trimmed benchmark only.

Usage: python benchmarks/metasub/manuscript/make_tables.py [TABLE_DIR] [OUTPUT_DIR]
Writes Table-1-cohort.csv and Table-2-correct-predictions.csv (default: manuscript/tables/) and
prints both as Markdown. OUTPUT_DIR defaults to the committed trimmed/output.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tables"
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "trimmed" / "output"


def rows(path):
    with open(OUT_DIR / path, newline="") as handle:
        return list(csv.DictReader(handle))


def by_model(path, column="correct", **where):
    return {r["model"]: int(r[column]) for r in rows(path) if all(r[k] == v for k, v in where.items())}


def same(values, label):
    """Several equivalent fits are summarised by one number; refuse to hide a disagreement."""
    values = set(values)
    if len(values) != 1:
        raise ValueError(f"{label}: fits disagree {sorted(values)}")
    return values.pop()


def table1():
    cohort = rows("data/cohort.csv")
    out = []
    for city in sorted({r["city"] for r in cohort}):
        rs = [r for r in cohort if r["city"] == city]
        folds = Counter(int(r["fold"]) for r in rs)
        out.append({"City": city, "Samples": len(rs), "Stations": len({r["site"] for r in rs}),
                    "Flowcells": len({r["flowcell"] for r in rs}),
                    "Samples in folds 0–4": ", ".join(str(folds[f]) for f in range(5))})
    return out


def table2():
    published = by_model("results/metrics.csv")
    tuned = by_model("large_k_baselines/metrics.csv", classifier="klr")
    flow = by_model("within_flowcell/metrics.csv")
    grid = by_model("penalty_grid/metrics.csv", column="flowcell_old_correct")  # the grid used throughout
    fixed = json.loads((OUT_DIR / "dbg_gcn_fixed/summary.json").read_text())["summary"]
    mini = by_model("minimizer_gnn_m6w10_identity/metrics.csv")
    k31 = json.loads((OUT_DIR / "kmer31_full/summary.json").read_text())
    pooled = by_model("pooled_dbg/metrics.csv")
    links = json.loads((OUT_DIR / "pairlink_dbg/summary.json").read_text())

    smooth = defaultdict(list)  # smoothing strength chosen by inner cross-validation
    smooth["bench_real"].append(pooled["sgc_cv"])
    smooth["bench_perm"].append(pooled["sgc_perm_cv"])
    smooth["flow_real"].append(flow["sgc_r1"])
    smooth["flow_perm"].append(flow["sgc_perm_r1"])
    for kind in ("pairlink", "covlink", "both"):
        for split, part in (("bench", "benchmark"), ("flow", "flowcell")):
            smooth[f"{split}_real"].append(links[part][f"{kind}_cv"]["correct"])
            smooth[f"{split}_perm"].append(links[part][f"{kind}_perm_cv"]["correct"])
    s = {key: same(v, key) for key, v in smooth.items()}

    def ens(name):
        return fixed[name]["ensemble_correct"]

    b, w = k31["benchmark"], k31["within_flowcell"]
    return [
        ("5-mer counts, published / tuned", f"{published['counts_5mer']} / {tuned['counts_5']}", f"– / {grid['counts_5']}"),
        ("6-mer counts, tuned", tuned["counts_6"], flow["counts_6"]),
        ("12-mer counts / presence (k = 11 topology)", f"{tuned['counts_12']} / {tuned['presence_12']}",
         f"{flow['counts_12']} / {flow['presence_12']}"),
        ("21-mer sketch, cosine / Jaccard", f"{tuned['cosine_21']} / {tuned['jaccard_21']}",
         f"{flow['cosine_21']} / {flow['jaccard_21']}"),
        ("Primary GCN (k = 4, sub-k = 2)", published["gcn_k4_s2"], "–"),
        ("GCN, standardised inputs (k = 5): real / permuted / no edges",
         f"{ens('gcn_real_k5')} / {ens('gcn_perm_k5')} / {ens('gcn_noedge_k5')}", "–"),
        ("Minimizer GCN: real / permuted / no edges",
         f"{mini['gcn_real/ensemble']} / {mini['gcn_shuffled/ensemble']} / {mini['gcn_noedge/ensemble']}", "–"),
        ("All 31-mers / unitig coverage / random 31-mer groups",
         f"{b['kmer31_full']['correct']} / {b['unitig']['correct']} / {b['random_groups']['correct']}",
         f"{w['kmer31_full']['correct']} / {w['unitig']['correct']} / {w['random_groups']['correct']}"),
        ("Smoothed unitigs, any links: real / permuted", f"{s['bench_real']} / {s['bench_perm']}",
         f"{s['flow_real']} / {s['flow_perm']}"),
        ("Graph components / random groups of equal size", f"{pooled['component']} / {pooled['component_rand']}",
         f"{flow['component']} / {flow['component_rand']}"),
    ]


def markdown(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(lines)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    t1 = table1()
    with open(TABLES / "Table-1-cohort.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(t1[0]))
        writer.writeheader()
        writer.writerows(t1)
    t2 = table2()
    header2 = ("Representation", "Of 64", "Of 27")
    with open(TABLES / "Table-2-correct-predictions.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header2)
        writer.writerows(t2)
    print("Table 1\n" + markdown(list(t1[0]), [list(r.values()) for r in t1]))
    print("\nTable 2\n" + markdown(header2, t2))


if __name__ == "__main__":
    main()

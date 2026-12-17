"""How far is the swabbed surface confounded with the city, and does the city signal survive holding it fixed?

The cohort's surfaces differ by city (ticketing machines in Berlin, kiosks in New York and Sacramento,
handrails in Santiago), so a model could separate cities by surface rather than by place. This script
quantifies that, using the curated MetaSUB metadata (`surface`, `surface_material`) and the cohort's own
folds, in which stations are held out:

  1. Association between city and each nuisance variable: Cramer's V with a permutation null (labels
     shuffled across samples) and the uncertainty coefficient U(city | X) = I(city; X) / H(city).
  2. What that variable alone can do: majority city per level, fitted on the training folds and scored on
     the held-out fold, with a paired site-within-city bootstrap (seed 2020, 10,000 resamples) as elsewhere.
     Comparable with the sequence models, which identify 26/64 (primary GCN) to 57/64 (unitig coverage).
  3. Within-surface control: restricted to one surface type shared by two cities, do the published
     representations still identify the city? Models are those already fitted on the full benchmark and are
     only re-scored on the subset, so this asks whether their calls survive with the surface held constant.

Writes `output/surface_confounding/summary.json` and prints the same numbers.
"""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BENCH = HERE.parent
OUT = HERE / "output"
SEED, N_RESAMPLE = 2020, 10000
NUISANCE = ("surface", "material", "surface+material", "flowcell")
# Models to re-score within a surface stratum: prediction file -> models (None = every model in the file).
SCORED = (("large_k_baselines/predictions.csv", {"counts_5", "counts_6", "counts_12", "presence_12",
                                                 "cosine_21", "jaccard_21"}),
          ("pooled_dbg/predictions.csv", {"unitig", "kmer31", "random_groups"}),
          ("dbg_gcn_fixed/predictions.csv", None),
          ("results/predictions.csv", {"counts_5mer", "counts_6mer", "gcn_k4_s2"}))


def load_cohort():
    cohort = list(csv.DictReader(open(BENCH / "cohort.csv")))
    wanted = {r["uuid"] for r in cohort}
    meta = {r["uuid"]: r for r in csv.DictReader(open(BENCH / "metadata" / "complete_metadata.csv"))
            if r["uuid"] in wanted}
    if len(meta) != len(wanted):
        raise SystemExit(f"metadata covers {len(meta)} of {len(wanted)} cohort samples")
    for r in cohort:
        m = meta[r["uuid"]]
        # 'surface' holds entries such as "ticketing machine;ticketing_machine_": the part before ';' is
        # the curated label, and it is already case-normalised, unlike cohort.csv's object_swabbed.
        r["surface"] = (m["surface"] or "unrecorded").split(";")[0].strip().lower()
        r["material"] = (m["surface_material"] or "unrecorded").strip().lower()
        r["surface+material"] = f"{r['surface']} / {r['material']}"
    return cohort


def contingency(rows, key):
    t = defaultdict(Counter)
    for r in rows:
        t[r[key]][r["city"]] += 1
    return t


def cramers_v(rows, key):
    n = len(rows)
    cities, levels = Counter(r["city"] for r in rows), Counter(r[key] for r in rows)
    t = contingency(rows, key)
    chi2 = sum((t[lv][city] - n_lv * n_city / n) ** 2 / (n_lv * n_city / n)
               for lv, n_lv in levels.items() for city, n_city in cities.items())
    return math.sqrt(chi2 / (n * (min(len(cities), len(levels)) - 1)))


def cramers_v_corrected(rows, key):
    """Bergsma (2013) bias correction: with 64 swabs over 12 surfaces the mean expected cell count is 1.3,
    so the plain V is inflated (shuffled labels already give about 0.42)."""
    n = len(rows)
    r, c = len({x["city"] for x in rows}), len({x[key] for x in rows})
    phi2 = cramers_v(rows, key) ** 2 * (min(r, c) - 1)
    phi2_tilde = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_t, c_t = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    return math.sqrt(phi2_tilde / min(r_t - 1, c_t - 1))


def uncertainty_coefficient(rows, key):
    n = len(rows)
    h_city = -sum(c / n * math.log(c / n) for c in Counter(r["city"] for r in rows).values())
    h_cond = 0.0
    for counts in contingency(rows, key).values():
        m = sum(counts.values())
        h_cond += m / n * -sum(c / m * math.log(c / m) for c in counts.values())
    return (h_city - h_cond) / h_city


def permutation_null(rows, key, observed, n_perm=N_RESAMPLE):
    """One-sided p plus the null mean of V, which is well above zero for a sparse table."""
    rng = random.Random(SEED)
    labels = [r[key] for r in rows]
    shuffled = [dict(r) for r in rows]
    at_least, draws = 0, []
    for _ in range(n_perm):
        rng.shuffle(labels)
        for r, lab in zip(shuffled, labels):
            r[key] = lab
        v = cramers_v(shuffled, key)
        draws.append(v)
        at_least += v >= observed
    return (at_least + 1) / (n_perm + 1), sum(draws) / len(draws)


def level_only_predictions(rows, key):
    """Majority city per level, fitted on the training folds. Returns run_id -> correct (0/1)."""
    correct = {}
    for fold in sorted({r["fold"] for r in rows}):
        train = [r for r in rows if r["fold"] != fold]
        majority = {lv: c.most_common(1)[0][0] for lv, c in contingency(train, key).items()}
        fallback = Counter(r["city"] for r in train).most_common(1)[0][0]
        for r in (r for r in rows if r["fold"] == fold):
            correct[r["run_id"]] = int(majority.get(r[key], fallback) == r["city"])
    return correct


def bootstrap_intervals(rows, correct_by_key):
    """Paired site-within-city bootstrap, the interval used throughout the benchmark."""
    sites = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sites[r["city"]][r["site"]].append(r["run_id"])
    rng = random.Random(SEED)
    draws = {k: [] for k in correct_by_key}
    for _ in range(N_RESAMPLE):
        drawn = []
        for city_sites in sites.values():
            names = list(city_sites)
            for name in (rng.choice(names) for _ in names):
                drawn += city_sites[name]
        for key, correct in correct_by_key.items():
            draws[key].append(100 * sum(correct[rid] for rid in drawn) / len(drawn))
    out = {}
    for key, d in draws.items():
        d.sort()
        out[key] = [round(d[int(0.025 * len(d))], 1), round(d[int(0.975 * len(d))], 1)]
    return out


def score_subset(runs, cities):
    """Re-score already-fitted models on a subset of samples."""
    scores = {}
    for rel, models in SCORED:
        path = OUT / rel
        if not path.exists():
            continue
        for row in csv.DictReader(open(path)):
            if row["run_id"] not in runs or (models and row["model"] not in models):
                continue
            probs = {c[2:]: float(v) for c, v in row.items() if c.startswith("p_")}
            if len(probs) == 1:  # within-flowcell files hold one probability for the second city
                other = (set(cities) - set(probs)).pop()
                probs[other] = 1 - next(iter(probs.values()))
            pred = row.get("predicted") or max(probs, key=probs.get)
            hit, total = scores.get(row["model"], (0, 0))
            scores[row["model"]] = (hit + (pred == row["city"]), total + 1)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-stratum", type=int, default=10,
                    help="smallest shared-surface stratum to re-score models on")
    args = ap.parse_args()
    rows = load_cohort()
    report = {"n_samples": len(rows), "n_stations": len({r["site"] for r in rows}),
              "resamples": N_RESAMPLE, "seed": SEED, "nuisance": {}}

    correct_by_key = {k: level_only_predictions(rows, k) for k in NUISANCE}
    intervals = bootstrap_intervals(rows, correct_by_key)
    for key in NUISANCE:
        v = cramers_v(rows, key)
        p_value, null_v = permutation_null(rows, key, v)
        shared = {lv: dict(c) for lv, c in contingency(rows, key).items() if len(c) > 1}
        n_shared = sum(sum(c.values()) for c in shared.values())
        hits = sum(correct_by_key[key].values())
        report["nuisance"][key] = {
            "levels": len({r[key] for r in rows}), "cramers_v": round(v, 3),
            "cramers_v_bias_corrected": round(cramers_v_corrected(rows, key), 3),
            "permutation_p": p_value, "cramers_v_permutation_mean": round(null_v, 3),
            "uncertainty_coefficient": round(uncertainty_coefficient(rows, key), 3),
            "samples_in_city_exclusive_levels": len(rows) - n_shared,
            "levels_shared_by_cities": shared,
            "level_only_correct": hits, "level_only_percent": round(100 * hits / len(rows), 1),
            "level_only_ci": intervals[key]}
        r = report["nuisance"][key]
        print(f"== city vs {key} ({r['levels']} levels)\n"
              f"   Cramer's V {r['cramers_v']:.3f} (bias-corrected {r['cramers_v_bias_corrected']:.3f}, "
              f"shuffled mean {r['cramers_v_permutation_mean']:.3f}, permutation p = {r['permutation_p']:.4f}), "
              f"U(city | {key}) {r['uncertainty_coefficient']:.3f}\n"
              f"   {r['samples_in_city_exclusive_levels']}/{len(rows)} samples in levels seen in one city only\n"
              f"   {key} alone: {hits}/{len(rows)} correct ({r['level_only_percent']}%, "
              f"95% CI {r['level_only_ci'][0]}-{r['level_only_ci'][1]})\n")

    report["within_surface"] = {}
    for lv, counts in sorted(contingency(rows, "surface").items(), key=lambda kv: -sum(kv[1].values())):
        runs = {r["run_id"] for r in rows if r["surface"] == lv}
        if len(counts) < 2 or len(runs) < args.min_stratum:
            continue
        scores = score_subset(runs, sorted(counts))
        entry = {"cities": dict(counts), "n": len(runs), "majority_baseline": max(counts.values()),
                 "models": {m: {"correct": h, "scored": t, "seeds": t // len(runs),
                                "per_sample": round(h / (t // len(runs)), 1)}
                            for m, (h, t) in sorted(scores.items())}}
        report["within_surface"][lv] = entry
        print(f"== within '{lv}' only: {dict(counts)}; guessing its commonest city gives "
              f"{entry['majority_baseline']}/{len(runs)}")
        for m, e in entry["models"].items():
            seeds = f" ({e['seeds']} seeds, {e['per_sample']}/{len(runs)} per seed)" if e["seeds"] > 1 else ""
            print(f"   {m:24s} {e['correct']}/{e['scored']}{seeds}")
        print()

    # The stratum that would hold surface and batch fixed at once.
    flow = Counter(r["flowcell"] for r in rows).most_common(1)[0][0]
    in_flow = [r for r in rows if r["flowcell"] == flow]
    shared_surfaces = {lv for lv, c in contingency(in_flow, "surface").items() if len(c) > 1}
    both = [r for r in in_flow if r["surface"] in shared_surfaces]
    report["surface_and_flowcell_fixed"] = {
        "flowcell": flow, "n": len(both), "cities": dict(Counter(r["city"] for r in both)),
        "majority_baseline": max(Counter(r["city"] for r in both).values())}
    print(f"== surface and flowcell both fixed ({flow}): {report['surface_and_flowcell_fixed']['cities']}, "
          f"{len(both)} samples, majority baseline "
          f"{report['surface_and_flowcell_fixed']['majority_baseline']}/{len(both)} -> too small to inform")

    dest = OUT / "surface_confounding"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"\nwrote {dest / 'summary.json'}")


if __name__ == "__main__":
    main()

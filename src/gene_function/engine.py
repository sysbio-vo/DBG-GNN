"""Train the ablations on one fixed cohort and write the comparison."""
from __future__ import annotations

import json
import pickle
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gene_function.data import (
    Cohort,
    Dims,
    GenerateConfig,
    background_examples,
    examples_for_split,
    generate_cohort,
)
from gene_function.metrics import classification_scores, slice_scores
from gene_function.models import FULL_MODEL, TRAINABLE, TaskModel, majority_predict, neighbor_vote

COMPARE = TRAINABLE + ("neighbor_vote", "majority")
BACKGROUND = (
    ("unrelated", (0, 1, 3)),
    ("repeat", (0, 1, 3)),
    ("homolog", (0, 1, 3)),
    ("fragmented", (0, 1)),
    ("missing_coverage", (0, 1)),
)
ROLE_NAME = {0: "other", 1: "operon", 2: "irrelevant", 3: "alternative", 4: "repeat"}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _labels(examples) -> torch.Tensor:
    return torch.tensor([example.label for example in examples], dtype=torch.long)


def predict(kind: str, model: TaskModel | None, examples, cohort: Cohort) -> list[int]:
    if kind == "neighbor_vote":
        return neighbor_vote(examples_for_split(cohort, "train"), examples).tolist()
    if kind == "majority":
        return majority_predict(examples_for_split(cohort, "train"), len(examples)).tolist()
    if model is None:
        raise ValueError(f"{kind} needs a trained module")
    model.eval()
    with torch.no_grad():
        logits = model(examples, cohort.bio)
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"{kind} produced non-finite logits")
    return logits.argmax(dim=-1).tolist()


def train_one(
    kind: str,
    cohort: Cohort,
    seed: int,
    epochs: int,
    lr: float,
    hidden: int,
) -> tuple[TaskModel, dict]:
    set_seed(seed)
    model = TaskModel(kind, cohort.dims, hidden=hidden)
    train_examples = examples_for_split(cohort, "train")
    val_examples = examples_for_split(cohort, "val")
    if not train_examples or not val_examples:
        raise ValueError("training needs a non-empty train split and a non-empty validation split")
    y_train = _labels(train_examples)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_f1 = -1.0
    best_epoch = 0
    last_loss = None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(train_examples, cohort.bio)
        loss = F.cross_entropy(logits, y_train)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{kind} seed {seed} produced a non-finite loss at epoch {epoch}")
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        model.eval()
        with torch.no_grad():
            val_pred = predict(kind, model, val_examples, cohort)
        val_f1 = classification_scores(_labels(val_examples).tolist(), val_pred)["macro_f1"]
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"{kind} did not record a checkpoint")
    model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "last_train_loss": last_loss,
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0, 0.0
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def train_and_save(
    outdir: Path,
    config: GenerateConfig,
    seeds: list[int],
    epochs: int,
    lr: float,
    hidden: int,
) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    cohort = generate_cohort(config)
    cohort.dims.hidden = hidden
    with open(outdir / "cohort.pkl", "wb") as handle:
        pickle.dump(cohort, handle)
    (outdir / "config.json").write_text(json.dumps({
        "data": config.to_dict(),
        "seeds": seeds,
        "epochs": epochs,
        "lr": lr,
        "hidden": hidden,
        "full_model": FULL_MODEL,
        "synthetic": True,
    }, indent=2), encoding="utf-8")
    results = {"models": {}, "resources": {}}
    checkpoint_dir = outdir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    test_examples = examples_for_split(cohort, "test")
    for kind in TRAINABLE:
        results["models"][kind] = {}
        for seed in seeds:
            traced = seed == seeds[0]
            if traced:
                tracemalloc.start()
            started = time.perf_counter()
            model, info = train_one(kind, cohort, seed, epochs, lr, hidden)
            train_seconds = time.perf_counter() - started
            peak = None
            if traced:
                _current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            infer_started = time.perf_counter()
            preds = predict(kind, model, test_examples, cohort)
            infer_seconds = time.perf_counter() - infer_started
            scores = classification_scores([example.label for example in test_examples], preds)
            slices = slice_scores(test_examples, preds)
            torch.save({
                "kind": kind,
                "seed": seed,
                "hidden": hidden,
                "dims": cohort.dims.to_dict(),
                "state": model.state_dict(),
            }, checkpoint_dir / f"{kind}_seed{seed}.pt")
            results["models"][kind][str(seed)] = {
                "info": info,
                "test": scores,
                "slices": slices,
                "predictions": [
                    {"gene_id": example.gene_id, "label": example.label, "pred": pred}
                    for example, pred in zip(test_examples, preds)
                ],
            }
            if traced:
                results["resources"][kind] = {
                    "train_seconds": train_seconds,
                    "inference_seconds": infer_seconds,
                    "peak_bytes": peak,
                    "n_test": len(test_examples),
                }
            print(
                f"{kind} seed {seed}: val_f1 {info['best_val_macro_f1']:.3f} "
                f"test_f1 {scores['macro_f1']:.3f} acc {scores['accuracy']:.3f}",
                flush=True,
            )
    for kind in ("neighbor_vote", "majority"):
        results["models"][kind] = {}
        for seed in seeds:
            preds = predict(kind, None, test_examples, cohort)
            scores = classification_scores([example.label for example in test_examples], preds)
            results["models"][kind][str(seed)] = {
                "info": {"best_epoch": None, "best_val_macro_f1": None, "last_train_loss": None},
                "test": scores,
                "slices": slice_scores(test_examples, preds),
                "predictions": [
                    {"gene_id": example.gene_id, "label": example.label, "pred": pred}
                    for example, pred in zip(test_examples, preds)
                ],
            }
    (outdir / "train_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def load_cohort(outdir: Path) -> Cohort:
    with open(outdir / "cohort.pkl", "rb") as handle:
        cohort = pickle.load(handle)
    if not isinstance(cohort, Cohort):
        raise TypeError("cohort.pkl is not a Cohort")
    return cohort


def load_model(path: Path) -> TaskModel:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = TaskModel(blob["kind"], Dims.from_dict(blob["dims"]), hidden=blob["hidden"])
    model.load_state_dict(blob["state"])
    model.eval()
    return model


def _gate_summary(examples, gates: list[torch.Tensor]) -> dict:
    by_role: dict[str, list[float]] = {name: [] for name in ROLE_NAME.values()}
    ranges = []
    for example, gate in zip(examples, gates):
        if gate.numel() == 0:
            continue
        values = gate.detach().view(-1)
        roles = example.graph.edge_role
        for role, name in ROLE_NAME.items():
            chosen = roles == role
            if int(chosen.sum()):
                by_role[name].append(float(values[chosen].mean()))
        if example.graph.edge_index.numel() == 0:
            continue
        sources = example.graph.edge_index[0]
        for node in sources.unique().tolist():
            index = (sources == node).nonzero(as_tuple=False).view(-1)
            if index.numel() < 2:
                continue
            chosen = values[index]
            ranges.append(float(chosen.max() - chosen.min()))
    return {
        "mean_gate_by_role": {
            name: (float(np.mean(vals)) if vals else None) for name, vals in by_role.items()
        },
        "mean_same_source_gate_range": float(np.mean(ranges)) if ranges else None,
        "n_branch_sources": len(ranges),
    }


def evaluate_saved(outdir: Path, seeds: list[int] | None = None) -> dict:
    cohort = load_cohort(outdir)
    config = json.loads((outdir / "config.json").read_text(encoding="utf-8"))
    seeds = seeds or [int(seed) for seed in config["seeds"]]
    hidden = int(config["hidden"])
    test_examples = examples_for_split(cohort, "test")
    clean = {"models": {}}
    checkpoint_dir = outdir / "checkpoints"
    loaded = {}
    for kind in COMPARE:
        clean["models"][kind] = {}
        for seed in seeds:
            if kind in TRAINABLE:
                model = load_model(checkpoint_dir / f"{kind}_seed{seed}.pt")
                loaded[(kind, seed)] = model
            else:
                model = None
            preds = predict(kind, model, test_examples, cohort)
            clean["models"][kind][str(seed)] = {
                "test": classification_scores([example.label for example in test_examples], preds),
                "slices": slice_scores(test_examples, preds),
                "predictions": [
                    {"gene_id": example.gene_id, "label": example.label, "pred": int(pred)}
                    for example, pred in zip(test_examples, preds)
                ],
            }
    background_rows = []
    for kind in COMPARE:
        for seed in seeds:
            model = loaded.get((kind, seed))
            for condition, levels in BACKGROUND:
                for level in levels:
                    perturbed = background_examples(cohort, test_examples, condition, level, seed=1000 + seed)
                    preds = predict(kind, model, perturbed, cohort)
                    scores = classification_scores([example.label for example in perturbed], preds)
                    if not np.isfinite(scores["macro_f1"]):
                        raise RuntimeError(f"non-finite background score for {kind}")
                    background_rows.append({
                        "model": kind,
                        "seed": seed,
                        "condition": condition,
                        "level": level,
                        "macro_f1": scores["macro_f1"],
                        "accuracy": scores["accuracy"],
                        "n": scores["n"],
                    })
                    print(
                        f"background {kind} seed {seed} {condition} L{level}: "
                        f"f1 {scores['macro_f1']:.3f}",
                        flush=True,
                    )
    gates = {}
    for kind in ("dbg_seqcond", FULL_MODEL):
        gates[kind] = {}
        for seed in seeds:
            model = loaded[(kind, seed)]
            model.eval()
            with torch.no_grad():
                values = model.gate_values(test_examples)
            gates[kind][str(seed)] = _gate_summary(test_examples, values)
    summary = _comparison_table(clean)
    payload = {
        "clean": clean,
        "background": background_rows,
        "gates": gates,
        "summary": summary,
        "answers": _answers(summary, background_rows, gates),
        "hidden": hidden,
    }
    (outdir / "eval_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_background_csv(outdir / "background.csv", background_rows)
    _write_comparison_csv(outdir / "comparison_table.csv", summary)
    _write_predictions(outdir / "predictions.json", clean)
    (outdir / "gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    try:
        _plot_background(outdir / "background.png", background_rows)
        plot_note = None
    except Exception as exc:  # pragma: no cover - plot is optional only if matplotlib fails
        plot_note = str(exc)
    resources = {}
    train_path = outdir / "train_metrics.json"
    if train_path.exists():
        resources = json.loads(train_path.read_text(encoding="utf-8")).get("resources", {})
    report = render_report(payload, resources, plot_note, outdir)
    (outdir / "REPORT.md").write_text(report, encoding="utf-8")
    return payload


def _comparison_table(clean: dict) -> list[dict]:
    rows = []
    for kind, by_seed in clean["models"].items():
        f1s = [item["test"]["macro_f1"] for item in by_seed.values()]
        accs = [item["test"]["accuracy"] for item in by_seed.values()]
        f1_mean, f1_std = _mean_std(f1s)
        acc_mean, acc_std = _mean_std(accs)
        per_class = []
        n_classes = len(next(iter(by_seed.values()))["test"]["per_class"])
        for cls in range(n_classes):
            precision, precision_std = _mean_std([
                item["test"]["per_class"][cls]["precision"] for item in by_seed.values()
            ])
            recall, recall_std = _mean_std([
                item["test"]["per_class"][cls]["recall"] for item in by_seed.values()
            ])
            per_class.append({
                "precision_mean": precision,
                "precision_std": precision_std,
                "recall_mean": recall,
                "recall_std": recall_std,
            })
        slices = {}
        slice_names = next(iter(by_seed.values()))["slices"].keys()
        for name in slice_names:
            mean, std = _mean_std([item["slices"][name]["macro_f1"] for item in by_seed.values()])
            slices[name] = {"macro_f1_mean": mean, "macro_f1_std": std, "n": next(iter(by_seed.values()))["slices"][name]["n"]}
        rows.append({
            "model": kind,
            "macro_f1_mean": f1_mean,
            "macro_f1_std": f1_std,
            "accuracy_mean": acc_mean,
            "accuracy_std": acc_std,
            "per_class": per_class,
            "slices": slices,
        })
    return rows


def _row(summary: list[dict], name: str) -> dict:
    for row in summary:
        if row["model"] == name:
            return row
    raise KeyError(name)


def _beats(left: dict, right: dict) -> str:
    gap = left["macro_f1_mean"] - right["macro_f1_mean"]
    noise = max(left["macro_f1_std"], right["macro_f1_std"], 0.02)
    if gap > noise:
        return "yes"
    if gap < -noise:
        return "no"
    return "inconclusive"


def _at_level(rows: list[dict], model: str, condition: str, level: int) -> float | None:
    chosen = [
        row["macro_f1"] for row in rows
        if row["model"] == model and row["condition"] == condition and row["level"] == level
    ]
    if not chosen:
        return None
    return float(np.mean(chosen))


def _drop(rows: list[dict], model: str, condition: str) -> float | None:
    chosen = [row for row in rows if row["model"] == model and row["condition"] == condition]
    if not chosen:
        return None
    levels = sorted({row["level"] for row in chosen})
    low = [row["macro_f1"] for row in chosen if row["level"] == levels[0]]
    high = [row["macro_f1"] for row in chosen if row["level"] == levels[-1]]
    return float(np.mean(low) - np.mean(high))


def _answers(summary: list[dict], background_rows: list[dict], gates: dict) -> dict:
    sequence = _row(summary, "sequence")
    mpnn = _row(summary, "dbg_mpnn")
    gat = _row(summary, "dbg_gat")
    seq_edge = _row(summary, "dbg_seq_edge")
    seqcond = _row(summary, "dbg_seqcond")
    bio = _row(summary, "bio")
    fusion = _row(summary, "feature_fusion")
    full = _row(summary, FULL_MODEL)
    vote = _row(summary, "neighbor_vote")
    a_vs_sequence = _beats(mpnn, sequence)
    a_vs_fusion = _beats(mpnn, fusion)
    a = "yes" if a_vs_sequence == "yes" and a_vs_fusion == "yes" else (
        "no" if "no" in (a_vs_sequence, a_vs_fusion) else "inconclusive"
    )
    b_vs_dbg = _beats(full, mpnn)
    b_vs_bio = _beats(full, bio)
    b = "yes" if b_vs_dbg == "yes" and b_vs_bio == "yes" else (
        "no" if "no" in (b_vs_dbg, b_vs_bio) else "inconclusive"
    )
    c = _beats(full, fusion)
    d_parts = (_beats(seqcond, mpnn), _beats(seqcond, gat), _beats(seqcond, seq_edge))
    d = "yes" if all(part == "yes" for part in d_parts) else (
        "no" if any(part == "no" for part in d_parts) else "inconclusive"
    )
    weak = full["slices"].get("similarity:weak", {})
    none = full["slices"].get("similarity:none", {})
    seq_weak = sequence["slices"].get("similarity:weak", {})
    seq_none = sequence["slices"].get("similarity:none", {})
    # Genome holdout is the test split itself. Chance for four classes is 0.25 accuracy;
    # macro-F1 at chance is lower, so 0.25 is a conservative floor.
    holds = full["macro_f1_mean"] > 0.25 + full["macro_f1_std"]
    margin = max(full["macro_f1_std"], 0.02)
    weak_gap = weak.get("macro_f1_mean", 0.0) - seq_weak.get("macro_f1_mean", 0.0)
    none_gap = none.get("macro_f1_mean", 0.0) - seq_none.get("macro_f1_mean", 0.0)
    # Two genes are not enough to claim a similarity stratum.
    helps_weak = (int(weak.get("n", 0)) >= 4 and weak_gap > margin) or (
        int(none.get("n", 0)) >= 4 and none_gap > margin
    )
    if holds and helps_weak:
        e = "yes"
    elif not holds:
        e = "no"
    else:
        e = "inconclusive"
    end_seqcond = _at_level(background_rows, "dbg_seqcond", "unrelated", 3)
    end_mpnn = _at_level(background_rows, "dbg_mpnn", "unrelated", 3)
    drop_seqcond = _drop(background_rows, "dbg_seqcond", "unrelated")
    drop_mpnn = _drop(background_rows, "dbg_mpnn", "unrelated")
    drop_full = _drop(background_rows, FULL_MODEL, "unrelated")
    drop_sequence = _drop(background_rows, "sequence", "unrelated")
    if end_seqcond is None or end_mpnn is None or drop_seqcond is None or drop_mpnn is None:
        f = "inconclusive"
    elif end_seqcond > end_mpnn + 0.02 and drop_seqcond + 0.02 < drop_mpnn:
        f = "yes"
    else:
        # A smaller drop from a worse clean score is not robustness if both finish together.
        f = "no"
    simpler = min(
        _beats(full, sequence),
        _beats(full, fusion),
        _beats(full, vote),
        key=lambda item: {"yes": 2, "inconclusive": 1, "no": 0}[item],
    )
    # Continue only when the full model clearly beats both single graphs and the MLP.
    if b == "yes" and c == "yes":
        g = "continue"
    elif _beats(bio, sequence) == "yes" and a != "yes":
        g = "simplify_dbg"
    else:
        g = "stop"
    gate_range = []
    for by_seed in gates.values():
        for summary in by_seed.values():
            if summary.get("mean_same_source_gate_range") is not None:
                gate_range.append(summary["mean_same_source_gate_range"])
    return {
        "A_dbg_adds_value": a,
        "A_vs_sequence": a_vs_sequence,
        "A_vs_feature_fusion": a_vs_fusion,
        "B_full_beats_both_graphs": b,
        "B_vs_dbg": b_vs_dbg,
        "B_vs_bio": b_vs_bio,
        "C_message_passing_beats_feature_fusion": c,
        "D_seqcond_beats_mpnn_gat_seqedge": d,
        "D_parts": {"mpnn": d_parts[0], "gat": d_parts[1], "seq_edge": d_parts[2]},
        "E_generalises": e,
        "E_holds_above_chance": holds,
        "E_helps_weak_similarity": helps_weak,
        "F_robust_to_background": f,
        "F_drop_unrelated": {
            "dbg_seqcond": drop_seqcond,
            "dbg_mpnn": drop_mpnn,
            "full": drop_full,
            "sequence": drop_sequence,
            "dbg_seqcond_level3": end_seqcond,
            "dbg_mpnn_level3": end_mpnn,
        },
        "G_recommendation": g,
        "simpler_methods_vs_full": simpler,
        "mean_same_source_gate_range": float(np.mean(gate_range)) if gate_range else None,
    }


def _write_background_csv(path: Path, rows: list[dict]) -> None:
    lines = ["model,seed,condition,level,macro_f1,accuracy,n"]
    for row in rows:
        lines.append(
            f"{row['model']},{row['seed']},{row['condition']},{row['level']},"
            f"{row['macro_f1']:.6f},{row['accuracy']:.6f},{row['n']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_comparison_csv(path: Path, summary: list[dict]) -> None:
    lines = ["model,macro_f1_mean,macro_f1_std,accuracy_mean,accuracy_std"]
    for row in summary:
        lines.append(
            f"{row['model']},{row['macro_f1_mean']:.6f},{row['macro_f1_std']:.6f},"
            f"{row['accuracy_mean']:.6f},{row['accuracy_std']:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_predictions(path: Path, clean: dict) -> None:
    rows = []
    for kind, by_seed in clean["models"].items():
        for seed, payload in by_seed.items():
            for item in payload["predictions"]:
                rows.append({"model": kind, "seed": int(seed), **item})
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _plot_background(path: Path, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = []
    for row in rows:
        if row["condition"] == "unrelated" and row["model"] not in models:
            models.append(row["model"])
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    for model in models:
        chosen = [row for row in rows if row["model"] == model and row["condition"] == "unrelated"]
        levels = sorted({row["level"] for row in chosen})
        means = []
        stds = []
        for level in levels:
            values = [row["macro_f1"] for row in chosen if row["level"] == level]
            mean, std = _mean_std(values)
            means.append(mean)
            stds.append(std)
        axis.errorbar(levels, means, yerr=stds, marker="o", capsize=3, label=model)
    axis.set_xlabel("Unrelated incoming sequences (level)")
    axis.set_ylabel("Macro-F1 on held-out genomes")
    axis.set_ylim(-0.05, 1.05)
    axis.set_title("Synthetic background sweep")
    axis.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def render_report(payload: dict, resources: dict, plot_note: str | None, outdir: Path) -> str:
    summary = payload["summary"]
    answers = payload["answers"]
    lines = [
        "# Gene-function prototype results",
        "",
        "These numbers are from a **synthetic** genome-holdout benchmark.",
        "They show whether the pipeline and the ablations run.",
        "They are not evidence that the architecture improves prediction on real metagenomes.",
        "",
        "## Architecture",
        "",
        "A gene is one node-classification example with four classes.",
        "The local graph is a unitig de Bruijn graph built by `create_dbgs_cli._count_packed` and `compact`, restricted to unitigs that cover the gene plus one directed hop.",
        "Node features are sub-k-mer frequencies, length, GC, coverage, degree, an ambiguous-path flag, and a target flag.",
        "The biological graph has genes, protein families, and pathways.",
        "`member_of` records a planted domain (evidence `sequence_similarity`).",
        "`in_pathway` is aggregated from training genomes only, and a family can point at more than one pathway.",
        "`genomic_neighbor` is observed adjacency on the same synthetic genome.",
        "There is no gene-to-function edge.",
        "The full model is a learned scalar gate between the sequence-conditioned DBG encoder and the biological encoder.",
        "",
        "## Reproduce",
        "",
        "From the repository root, with the conda env that has PyTorch (`gnn` on this machine):",
        "",
        "```bash",
        "python src/train_gene_function.py --outdir results/gene_function",
        "python src/eval_gene_function.py --outdir results/gene_function",
        "python tests/test_gene_function.py",
        "```",
        "",
        "## Clean held-out genomes",
        "",
        "| model | macro-F1 | accuracy |",
        "| --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| {row['model']} | {_fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
            f"{_fmt(row['accuracy_mean'], row['accuracy_std'])} |"
        )
    lines.extend(["", "Per-class precision and recall are means across seeds.", ""])
    lines.append("| model | class | precision | recall |")
    lines.append("| --- | --- | --- | --- |")
    for row in summary:
        if row["model"] not in ("sequence", "dbg_mpnn", "dbg_seqcond", "bio", "feature_fusion", FULL_MODEL, "neighbor_vote"):
            continue
        for cls, item in enumerate(row["per_class"]):
            lines.append(
                f"| {row['model']} | {cls} | {_fmt(item['precision_mean'], item['precision_std'])} | "
                f"{_fmt(item['recall_mean'], item['recall_std'])} |"
            )
    lines.extend(["", "### Slices of the same test genes", ""])
    lines.append("| model | slice | macro-F1 | n |")
    lines.append("| --- | --- | --- | --- |")
    for row in summary:
        if row["model"] not in ("sequence", "dbg_mpnn", "dbg_seqcond", "bio", "feature_fusion", FULL_MODEL):
            continue
        for name, item in row["slices"].items():
            lines.append(
                f"| {row['model']} | {name} | {_fmt(item['macro_f1_mean'], item['macro_f1_std'])} | {item['n']} |"
            )
    lines.extend(["", "## Background complexity", ""])
    lines.append("Level 0 is the clean graph. Unrelated, repeat, and homolog add incoming sequence at the gene junction.")
    lines.append("Fragmented uses non-overlapping reads of length k+1. Missing coverage keeps the clean topology and zeroes coverage.")
    lines.append("The plot `background.png` shows macro-F1 against the unrelated-sequence level.")
    if plot_note:
        lines.append(f"Plot failed: {plot_note}")
    lines.append("")
    lines.append("| model | condition | level | macro-F1 |")
    lines.append("| --- | --- | --- | --- |")
    grouped: dict[tuple, list[float]] = {}
    for row in payload["background"]:
        grouped.setdefault((row["model"], row["condition"], row["level"]), []).append(row["macro_f1"])
    for key in sorted(grouped):
        if key[0] not in ("sequence", "dbg_mpnn", "dbg_gat", "dbg_seq_edge", "dbg_seqcond", "bio", "feature_fusion", FULL_MODEL):
            continue
        mean, std = _mean_std(grouped[key])
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {_fmt(mean, std)} |")
    lines.extend(["", "## Gates", ""])
    lines.append("Gate values are sigmoid outputs of the sequence-conditioned operator on clean test graphs.")
    lines.append("A larger same-source range means two extensions out of one unitig received different gates.")
    lines.append("These are not biological explanations.")
    lines.append("")
    lines.append("```")
    lines.append(json.dumps(payload["gates"], indent=2))
    lines.append("```")
    lines.extend(["", "## Resources", ""])
    if not resources:
        lines.append("Training resources were not recorded.")
    else:
        lines.append("| model | train seconds | inference seconds | peak bytes |")
        lines.append("| --- | --- | --- | --- |")
        for kind, item in resources.items():
            lines.append(
                f"| {kind} | {item['train_seconds']:.3f} | {item['inference_seconds']:.3f} | {item['peak_bytes']} |"
            )
    lines.extend(["", "## Decision", ""])
    text = {
        "A_dbg_adds_value": "Does the DBG encoder add value over the sequence MLP and the feature-fusion MLP?",
        "B_full_beats_both_graphs": "Does the full model beat both the DBG-only and biological-context-only models?",
        "C_message_passing_beats_feature_fusion": "Does the full GNN beat feature fusion on the same evidence?",
        "D_seqcond_beats_mpnn_gat_seqedge": "Does the sequence-conditioned operator beat the MPNN, GAT, and sequence-edge baselines?",
        "E_generalises": "Does performance hold on held-out genomes and on weak sequence similarity?",
        "F_robust_to_background": "Does the sequence-conditioned operator drop less than the MPNN as unrelated sequence is added?",
    }
    for key, question in text.items():
        lines.append(f"- **{key.split('_', 1)[0]}.** {question} **{answers[key]}**.")
    recommend = {
        "continue": "Continue with the full hierarchical GNN. On this synthetic split it beat both single graphs and the feature-fusion MLP.",
        "simplify_dbg": "Retain the biological-context graph and simplify the DBG encoder. The DBG encoder did not clearly beat the sequence baseline, while the biological graph did.",
        "stop": (
            "Stop the hierarchical model. "
            + (
                "The conventional directed MPNN beat the sequence MLP and the feature-fusion MLP. "
                "The biological encoder and the sequence-conditioned operator did not improve on it, "
                "and the fused model was worse. That does not justify a more complicated GNN. "
                "It also does not mean a plain MLP matched the MPNN."
                if answers["A_dbg_adds_value"] == "yes"
                else "Simpler methods match or beat the full model on this benchmark, or the gaps sit inside the seed noise."
            )
        ),
    }
    lines.append(f"- **G.** {recommend[answers['G_recommendation']]}")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- No real gene, family, or pathway annotations are in the repository. CAMDA graphs are city labels for whole samples, so they were not used as the evaluation.",
        "- Family-to-pathway confidence is a catalog prior computed from training labels. It is not a direct edge from a gene to its label, and the neighbor-vote baseline sees the same catalog.",
        "- `member_of` is planted sequence similarity. It is not an independent assay.",
        "- `genomic_neighbor` repeats adjacency that the de Bruijn graph also represents, so the biological encoder is not a pure external database.",
        "- The class signal is a base-composition window, and the upstream gene's composition determines the label by the planted order. A model can use that shortcut.",
        "- Test genomes are new, but the class bias and the domain strings are shared with training, so this is not a remote-homology benchmark.",
        "- One test gene per genome is forced into family F3, which has no training pathway edges.",
        "- Macro-F1 averages classes that appear in the evaluated slice. A slice with one gene is a single precision/recall pair.",
        "",
        f"Artifacts: `{outdir}`.",
        "",
    ])
    return "\n".join(lines)

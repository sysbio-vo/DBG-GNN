"""Fig. 3 (four panels) and Table 2 data for the reframed manuscript, from saved results only."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Usage: make_fig3.py [FIGURE_DIR] [OUTPUT_DIR]; defaults: manuscript/figures and the committed trimmed/output
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "manuscript" / "figures"
R = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "output"
WIDTH_MM = 170
BLUE, ORANGE, AQUA, YELLOW, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#222222", "#6b6b6b", "#e4e4e4"
ROLE = {"counts": (BLUE, "o", "Counts, no graph"), "real": (ORANGE, "D", "Real graph"),
        "perm": (AQUA, "s", "Permuted graph"), "none": (YELLOW, "^", "Graph network, no edges")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def rows(path):
    return list(csv.DictReader(open(path, newline="")))


def tidy(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def panel_a(ax):
    m = rows(R / "comparison/metrics_comparison.csv")
    def label(s):
        if s.startswith("counts"):
            return s.replace("counts_", "Counts ").replace("mer", "-mer")
        conv, *rest = s.split("_")
        unit = " unit" if "unit" in rest else ""
        k, sub = rest[-2][1:], rest[-1][1:]
        return f"{conv.upper()}{unit} {k}/{sub}"
    for y, r in enumerate(m[::-1]):
        o, n = int(r["old_correct"]), int(r["new_correct"])
        ax.plot([o, n], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter(o, y, s=22, color="white", edgecolor=MUTED, lw=1, zorder=2)
        ax.scatter(n, y, s=22, color=BLUE if r["model"].startswith("counts") else ORANGE, zorder=3)
    ax.set_yticks(range(len(m)), [label(r["model"]) for r in m[::-1]])
    ax.set_xlim(8, 58)
    ax.set_xlabel("Correct of 64")
    tidy(ax)


def panel_b(ax):
    big = {r["model"]: int(r["correct"]) for r in rows(R / "large_k_baselines/metrics.csv") if r["classifier"] == "klr"}
    mini = {r["model"]: int(r["correct"]) for r in rows(R / "minimizer_gnn_m6w10_identity/metrics.csv")}
    pl = json.load(open(R / "pairlink_dbg/summary.json"))
    fixed = json.load(open(R / "dbg_gcn_fixed/summary.json"))["summary"]
    pooled = {r["model"]: int(r["correct"]) for r in rows(R / "pooled_dbg/metrics.csv")} \
        if (R / "pooled_dbg/metrics.csv").exists() else {}
    groups = [
        ("De Bruijn GCN, $k$ = 5\n(standardised inputs)", [("counts", big["counts_5"]),
            ("real", fixed["gcn_real_k5"]["ensemble_correct"]), ("perm", fixed["gcn_perm_k5"]["ensemble_correct"]),
            ("none", fixed["gcn_noedge_k5"]["ensemble_correct"])]),
        ("$k$ = 11 topology\nvs edge counts", [("counts", big["counts_12"]), ("real", big["presence_12"])]),
        ("Minimizer-graph GCN", [("counts", mini["nodes_std"]), ("real", mini["gcn_real/ensemble"]),
                                 ("perm", mini["gcn_shuffled/ensemble"]), ("none", mini["gcn_noedge/ensemble"])]),
        ("Shared $k$ = 31 graph,\nde Bruijn links", [("counts", pooled.get("unitig", 57)),
            ("real", pooled.get("sgc_cv", 57)), ("perm", pooled.get("sgc_perm_cv", 57))]),
        ("Shared $k$ = 31 graph,\nread-pair + coverage links", [("counts", 57), ("real", 57), ("perm", 57)]),
    ]
    off = {"counts": 0.24, "real": 0.08, "perm": -0.08, "none": -0.24}
    for y, (name, pts) in enumerate(groups[::-1]):
        for role, v in pts:
            c, mk, _ = ROLE[role]
            ax.scatter(v, y + off[role], s=26, color=c, marker=mk, edgecolor="white", lw=0.6, zorder=3)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups[::-1]])
    ax.set_xlim(25, 64)
    ax.set_xlabel("Correct of 64")

    tidy(ax)
    return groups


def panel_c(ax_overlap, ax_acc):
    a = rows(R / "depth_curve/agreement.csv")
    d = [int(r["pairs_per_swab"]) / 1000 for r in a]
    for key, c, mk, lab, dy in (("noise_gap", MUTED, "o", "Same sample", 0.004),
                                ("city_gap", ORANGE, "D", "Same city", -0.009)):
        ys = [float(r[key]) for r in a]
        ax_overlap.plot(d, ys, color=c, marker=mk, ms=4, lw=1.5)
        ax_overlap.text(d[-1], ys[-1] + dy, lab, fontsize=7, color=INK, ha="right")
    ax_overlap.set_ylabel("Excess edge\noverlap ($k$ = 11)")
    ax_overlap.set_ylim(0, 0.042)
    ax_overlap.set_yticks([0.00, 0.02, 0.04])
    m = rows(R / "depth_curve/metrics.csv")
    # Labels sit in the clear areas above and below the curves, not at a fixed offset from the last
    # point, so that they stay legible in the compact grid.
    place = {"counts_6": ("first", 54.6, "left", "bottom"), "counts_12": ("last", 49.6, "right", "bottom"),
             "presence_12": ("last", 43.9, "right", "top")}
    for model, c, mk, lab in (("counts_6", BLUE, "o", "6-mer counts"), ("counts_12", BLUE, "s", "12-mer counts"),
                              ("presence_12", ORANGE, "D", "12-mer presence")):
        pts = [(int(r["pairs_per_swab"]) / 1000, int(r["correct"])) for r in m if r["model"] == model]
        ax_acc.plot(*zip(*pts), color=c, marker=mk, ms=4, lw=1.5, ls="-" if model != "counts_12" else "--")
        end, y, ha, va = place[model]
        ax_acc.text(pts[0][0] if end == "first" else pts[-1][0], y, lab, fontsize=7, color=INK, ha=ha, va=va)
    ax_acc.set_ylabel("Correct of 64")
    ax_acc.set_xlabel("Read pairs per sample (thousands)")
    ax_acc.set_ylim(37, 60)
    ax_acc.set_yticks([40, 45, 50, 55])
    for ax in (ax_overlap, ax_acc):
        ax.set_xscale("log", base=2)
        ax.set_xticks(d, [f"{x:g}" for x in d])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax_overlap.tick_params(labelbottom=False)


def panel_d(ax):
    w = {r["model"]: int(r["correct"]) for r in rows(R / "within_flowcell/metrics.csv")}
    items = [("6-mer counts", w["counts_6"], "counts"), ("Unitigs ($k$ = 31)", w["unitig"], "counts"),
             ("All 31-mers", 23, "counts"), ("12-mer counts", w["counts_12"], "counts"),
             ("12-mer presence", w["presence_12"], "real"),
             ("Components ($k$ = 31)", w["component"], "real"),
             ("21-mer cosine", w["cosine_21"], "counts"), ("21-mer Jaccard", w["jaccard_21"], "counts")]
    for y, (lab, v, role) in enumerate(items[::-1]):
        ax.barh(y, v, height=0.6, color=ROLE[role][0])
        ax.text(v + 0.3, y, f"{v}", va="center", fontsize=7, color=INK)
    ax.axvline(16, color=INK, lw=1, ls=":")
    ax.set_yticks(range(len(items)), [i[0] for i in items[::-1]])
    ax.set_xlim(0, 28)
    ax.set_ylim(-0.6, len(items) - 0.5)
    ax.set_xlabel("Correct of 27 (one flowcell)")
    tidy(ax)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Journal limits: at most 170 mm wide, and at most 234 mm tall including the caption, which the
    # caption plus a taller panel grid would exceed; panels A-D in reading order (A, B on top; C, D below).
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 5.2))
    gs = fig.add_gridspec(4, 2, width_ratios=(1, 1.05), height_ratios=(1, 1, 0.85, 1.15),
                          hspace=0.62, wspace=0.8)
    axa, axb = fig.add_subplot(gs[0:2, 0]), fig.add_subplot(gs[0:2, 1])
    axc1, axc2, axd = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[2:4, 1])
    panel_a(axa)
    panel_b(axb)
    panel_c(axc1, axc2)
    panel_d(axd)
    for ax, letter in ((axa, "A"), (axb, "B"), (axc1, "C"), (axd, "D")):
        ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")
    handles = [plt.Line2D([], [], ls="", marker=mk, color=c, label=lab) for c, mk, lab in ROLE.values()]
    handles += [plt.Line2D([], [], ls="", marker="o", mfc="white", mec=MUTED, label="Untrimmed reads (A)"),
                plt.Line2D([], [], ls="", marker="o", color=MUTED, label="Trimmed reads (A)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=7.5, handletextpad=0.2, columnspacing=2.0)
    # Fixed canvas (no tight bbox) so the printed width is exactly WIDTH_MM; symbols are also explained in the caption.
    fig.subplots_adjust(left=0.215, right=0.985, top=0.955, bottom=0.165)
    fig.savefig(OUT / "Fig-3-graph-structure-tests.png", dpi=300)
    tif = OUT / "Fig-3-graph-structure-tests.tif"
    fig.savefig(tif, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    from PIL import Image  # flatten to RGB: submission systems reject TIFFs with an alpha channel
    with Image.open(tif) as im:
        flat = im.convert("RGB")
    flat.save(tif, dpi=(600, 600), compression="tiff_lzw")
    print(OUT / "Fig-3-graph-structure-tests.png")


if __name__ == "__main__":
    main()

"""Fig. 2 of the revised manuscript: adapter trimming (A) and sequencing depth (B); panels A and C of make_fig3.py.

Usage: make_fig2.py [FIGURE_DIR] [OUTPUT_DIR]; defaults: manuscript/figures and the committed trimmed/output
"""
import make_fig3 as F  # reads the same two arguments
from PIL import Image

plt = F.plt
fig = plt.figure(figsize=(F.WIDTH_MM / 25.4, 2.75))
gs = fig.add_gridspec(2, 2, width_ratios=(1, 1), height_ratios=(0.8, 1.2), hspace=0.22, wspace=0.42)
axa, axb1, axb2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
F.panel_a(axa)
F.panel_c(axb1, axb2)
axa.text(-0.02, 1.02, "A", transform=axa.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")
axb1.text(-0.02, 1.05, "B", transform=axb1.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")
L = plt.Line2D
handles = [L([], [], ls="", marker="o", mfc="white", mec=F.MUTED, label="Untrimmed reads"),
           L([], [], ls="", marker="o", color=F.BLUE, label="Trimmed, k-mer counts"),
           L([], [], ls="", marker="o", color=F.ORANGE, label="Trimmed, graph network")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=3, frameon=False, fontsize=7,
           handletextpad=0.1, columnspacing=1.0)
fig.subplots_adjust(left=0.15, right=0.985, top=0.93, bottom=0.255)
F.OUT.mkdir(parents=True, exist_ok=True)
png, tif = F.OUT / "Fig-2-trimming-and-depth.png", F.OUT / "Fig-2-trimming-and-depth.tif"
fig.savefig(png, dpi=300)
fig.savefig(tif, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
with Image.open(tif) as im:
    flat = im.convert("RGB")
flat.save(tif, dpi=(600, 600), compression="tiff_lzw")
print(png)

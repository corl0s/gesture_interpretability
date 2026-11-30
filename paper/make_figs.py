"""Figures for the 2026-11-30 draft. All numbers are transcribed from notes/overnight_2026-11-19.md."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
B, O, A, G = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TXT, SEC = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": TXT, "xtick.color": SEC, "ytick.color": SEC, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": .6,
                     "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 220})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


# Fig 1: reach (8B) and scale on foil_side
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.5, 1]})
pl = ["far", "near", "touch", "tip next to\nwrong object"]
for vals, c, lab in (([.58, .85, .97, .10], B, "photo hand"), ([.60, .88, .98, .05], O, "cartoon hand"),
                     ([.71, 1.0, 1.0, .06], A, "arrow")):
    a1.plot(range(4), vals, color=c, marker="o", ms=5, label=lab)
a1.axhline(.5, color=G, lw=1, ls="--")
a1.text(3.1, .53, "chance", color=SEC, fontsize=7, ha="right")
a1.set_xticks(range(4)); a1.set_xticklabels(pl); a1.set_ylim(0, 1.05); a1.set_ylabel("accuracy (2-choice)")
a1.set_title("a  Qwen3-VL-8B, by fingertip placement", loc="left", fontsize=8.5)
a1.legend(loc="lower left", fontsize=7)
sz = ["2B", "4B", "8B", "32B"]
a2.plot(range(4), [.536, .594, .576, .642], color=B, marker="o", ms=5, label="far")
a2.plot(range(4), [.083, .041, .085, .030], color=O, marker="o", ms=5, label="tip next to wrong")
a2.axhline(.5, color=G, lw=1, ls="--")
a2.set_xticks(range(4)); a2.set_xticklabels(sz); a2.set_ylim(0, 1.05); a2.set_xlabel("Qwen3-VL size (photo hand)")
a2.set_title("b  scale does not help", loc="left", fontsize=8.5); a2.legend(fontsize=7, loc=(0.03, .22))
save(fig, "fig1_reach.png")

# Fig 2: region patching (photo, clean->corrupt, median fraction restored)
fig, ax = plt.subplots(figsize=(6.8, 2.5))
ax.axvspan(18, 24, color="#f3f3f3", zorder=0)
ax.text(21, .88, "hand-off\nL18-24", ha="center", color=SEC, fontsize=7)
ax.fill_between([0, 14], [.21, .21], [.26, .26], color=B, alpha=.18, lw=0)
ax.plot([14, 16, 18, 20, 22, 26], [.21, .165, .131, .025, 0, 0], color=B, marker="o", ms=4, label="fingertip image tokens")
ax.fill_between([0, 14], [.12, .12], [.15, .15], color=A, alpha=.18, lw=0)
ax.plot([14, 16, 18, 20, 22], [.12, .072, .057, 0, 0], color=A, marker="o", ms=4, label="hand image tokens")
ax.plot([12, 14, 16, 18, 20, 22, 24, 26, 34], [0, .008, .043, .115, .372, .648, .919, .964, 1.0], color=O,
        marker="o", ms=4, label="answer-prefix text tokens")
ax.plot([0, 34], [0, 0], color=G, lw=1.2, label="target / wrong-object image tokens (~0)")
ax.text(7, .3, "shaded = range over L0-14", color=SEC, fontsize=6.5, ha="center")
ax.set_xlim(0, 35); ax.set_ylim(-.03, 1.05); ax.set_xlabel("layer patched (Qwen3-VL-8B, 36 layers)")
ax.set_ylabel("fraction restored"); ax.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0, .92))
save(fig, "fig2_regionpatch.png")

# Fig 3: tag probe, foil_side, base vs direction LoRA
fig, ax = plt.subplots(figsize=(4.2, 2.4))
ax.plot([20, 22, 24], [.196, .154, .197], color=G, marker="o", ms=5, label="base model")
ax.plot([16, 18, 20, 22, 24], [.39, .29, .02, .91, .65], color=B, marker="o", ms=5, label="direction LoRA (dir8k)")
ax.axhline(.5, color=G, lw=1, ls="--")
ax.set_xticks([16, 18, 20, 22, 24]); ax.set_ylim(0, 1.02); ax.set_xlabel("layer")
ax.set_ylabel("tag on pointed-at object")
ax.set_title("Name tag when the tip is next to the wrong object", loc="left", fontsize=8.5)
ax.legend(fontsize=7, loc="upper left")
save(fig, "fig3_tag.png")

# Fig 4: real photos, edge vs angle coefficients (gesture prompt)
runs = [("base", .455, (.318, .611), -.027, (-.147, .114), G, (6, 5)),
        ("LoRA dir8k", -.517, (-.748, -.294), .389, (.210, .605), B, (6, 6)),
        ("ReFT F2 (rank 1, image+text)", -.666, (-.847, -.513), .443, (.318, .594), B, (-20, 9)),
        ("ReFT F5 (text L18-21)", -.301, (-.468, -.147), .210, (.094, .346), O, (6, -11)),
        ("ReFT F3 (text L12-21)", -.322, (-.530, -.123), .078, (-.069, .250), O, (-62, -15)),
        ("ReFT F4 (image)", .152, (-.007, .311), .085, (-.036, .215), A, (6, 5))]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.axhline(0, color="#bdbdbd", lw=1); ax.axvline(0, color="#bdbdbd", lw=1)
for n, e, ec, a, ac, c, off in runs:
    ax.errorbar(e, a, xerr=[[e - ec[0]], [ec[1] - e]], yerr=[[a - ac[0]], [ac[1] - a]], fmt="o", color=c, ms=6,
                ecolor=c, elinewidth=1, capsize=0, mec="white", mew=1)
    ax.annotate(n, (e, a), xytext=off, textcoords="offset points", fontsize=6.8, color=TXT)
ax.set_xlabel("effect of being nearest the hand (std. logit)"); ax.set_ylabel("effect of arm direction")
ax.set_title("YouRefIt real photos, matched prompt (95% CI)", loc="left", fontsize=8.5)
ax.set_xlim(-.95, .75); ax.set_ylim(-.25, .7)
save(fig, "fig4_yourefit.png")

# Fig 5: transfer to the never-trained arrow cue (foil_side)
names = ["LoRA\ndir8k", "ReFT F2\nr1 both", "ReFT F3\ntext L12-21", "ReFT F1\nr4 both", "ReFT F5\ntext L18-21",
         "ReFT F6\nboth L12-17", "ReFT F7\nr1 image", "ReFT F4\nr4 image"]
vals = [.865, .934, .93, .884, .875, .809, .699, .664]
cols = [G, B, O, B, O, B, A, A]
fig, ax = plt.subplots(figsize=(6.8, 2.3))
ax.bar(range(len(vals)), vals, color=cols, width=.62)
for i, v in enumerate(vals):
    ax.text(i, v + .02, f"{v:.2f}", ha="center", fontsize=7, color=TXT)
ax.axhline(.045, color=G, lw=1, ls=":")
ax.text(7.45, .07, "base .05", ha="right", fontsize=6.5, color=SEC)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=6.8); ax.set_ylim(0, 1.08)
ax.set_ylabel("accuracy")
ax.set_title("Arrow (never trained), tip next to wrong object. All runs >= .95 on trained hands.", loc="left",
             fontsize=8.5)
save(fig, "fig5_transfer.png")

# Fig 6: multichoice (n-way) foil_side
fig, ax = plt.subplots(figsize=(5.0, 2.3))
grp = ["base, photo", "base, arrow", "LoRA, photo", "LoRA, arrow"]
tg, tn, ot = [.032, .021, .431, .253], [.786, .837, .014, .209], [.182, .142, .556, .538]
w = .26
ax.bar([i - w for i in range(4)], tg, w * .92, color=B, label="pointed-at object")
ax.bar(list(range(4)), tn, w * .92, color=O, label="object nearest fingertip")
ax.bar([i + w for i in range(4)], ot, w * .92, color=G, label="other object")
ax.set_xticks(list(range(4))); ax.set_xticklabels(grp); ax.set_ylim(0, 1); ax.set_ylabel("share of answers")
ax.set_title("All scene objects offered, tip next to wrong object", loc="left", fontsize=8.5)
ax.legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "fig6_multichoice.png")
print("ok")

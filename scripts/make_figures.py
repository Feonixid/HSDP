"""Draw the two figures in the paper from the report json that pilot.py writes.
usage: python make_figures.py report_c250.json
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "report_c250.json"))

# figure 1: localization, centroid variant
loc = r["centroid_pos"]["localizers"]
best = [k for k in loc if k.startswith("length_ORACLE") or k.startswith("length_best")][0]
names = [("div_threshold", "Div: threshold"), ("div_argmax_increase", "Div: largest increase"),
         ("div_argmax", "Div: maximum"), ("length_f0.5", "Fixed: midpoint"),
         (best, "Fixed: best (tuned)"), ("random", "Random")]
cols = ["#2e8b57"] * 3 + ["#7f7f7f"] * 2 + ["#c0392b"]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2))
for a, key, title, ylab in [(ax[0], "norm_err", "Localization error (lower is better)", "Normalized distance to pit"),
                            (ax[1], "hit_pm1", "Within one step of pit (higher is better)", "Fraction of rollouts")]:
    vals = [loc[k][key] for k, _ in names]
    a.bar(range(len(names)), vals, color=cols)
    a.set_xticks(range(len(names)))
    a.set_xticklabels([n for _, n in names], rotation=35, ha="right", fontsize=8)
    a.set_title(title, fontsize=10)
    a.set_ylabel(ylab, fontsize=9)
    a.grid(axis="y", alpha=.3)
    for i, v in enumerate(vals):
        a.text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=7)
ax[0].set_ylim(0, 0.5)
ax[1].set_ylim(0, 1.0)
plt.tight_layout()
plt.savefig("fig_localization.pdf")
plt.close()

# figure 2: step-level correlation against the permutation null
modes = [("centroid_pos", "centroid (primary)"), ("pairwise_pos", "pairwise"), ("nn", "nearest step")]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
x = np.arange(len(modes))
w = 0.35
obs = [r[m]["step_level"]["mean_rho"] for m, _ in modes]
nm = [r[m]["step_level"]["null_mean"] for m, _ in modes]
nsd = [r[m]["step_level"]["null_sd"] for m, _ in modes]
n = r["centroid_pos"]["step_level"]["n_rollouts"]
ax.bar(x - w / 2, nm, w, yerr=nsd, capsize=3, color="#7f7f7f", label="shuffled profiles (mean $\\pm$ 1 sd)")
ax.bar(x + w / 2, obs, w, color="#2e8b57", label="observed")
for i, (m, _) in enumerate(modes):
    ax.text(i + w / 2, obs[i] + 0.008, f"p={r[m]['step_level']['p_one_sided']:.3f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([t for _, t in modes], fontsize=9)
ax.set_ylabel("Mean Spearman correlation", fontsize=9)
ax.set_title(f"Divergence vs. lost recoverability, {n} rollouts", fontsize=10)
ax.set_ylim(0, 0.26)
ax.grid(axis="y", alpha=.3)
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig("fig_steplevel.pdf")
plt.close()
print("wrote fig_localization.pdf and fig_steplevel.pdf")

"""Generate compact, single-column-width figures from results/results.csv
for the IEEE-format project report."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("results/results.csv")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})

# --- Figure 1: uncritical acceptance rate & its error rate, by expertise x difficulty ---
sub = df.groupby(["expertise_level", "difficulty_level"], as_index=False)[
    ["uncritical_acceptance_rate", "uncritical_acceptance_error_rate"]
].mean()
labels = [f"{r.expertise_level} exp,\n{r.difficulty_level} diff" for r in sub.itertuples()]
x = np.arange(len(sub))

fig, axes = plt.subplots(2, 1, figsize=(3.3, 4.6))
axes[0].bar(x, sub["uncritical_acceptance_rate"], color="#4C72B0")
axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
axes[0].set_ylabel("P(uncritical\nacceptance)")
axes[0].set_title("(a) Uncritical Acceptance Rate")
axes[0].set_ylim(0, 1)

axes[1].bar(x, sub["uncritical_acceptance_error_rate"], color="#C44E52")
axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
axes[1].set_ylabel("Error rate |\nuncrit. acceptance")
axes[1].set_title("(b) Uncritical-Acceptance Error Rate")
axes[1].set_ylim(0, 0.5)

fig.tight_layout()
fig.savefig("results/plots/fig1_uncritical_acceptance.png", dpi=300)
plt.close(fig)

# --- Figure 2: selective override rate by expertise x involvement ---
sub2 = df.groupby(["expertise_level", "involvement_level"], as_index=False)[
    "selective_override_rate"
].mean()
width = 0.35
exp_levels = ["low", "high"]
inv_levels = ["low", "high"]
x = np.arange(len(exp_levels))

fig, ax = plt.subplots(figsize=(3.3, 2.8))
for i, inv in enumerate(inv_levels):
    vals = [sub2[(sub2.expertise_level == e) & (sub2.involvement_level == inv)]
            ["selective_override_rate"].values[0] for e in exp_levels]
    ax.bar(x + (i - 0.5) * width, vals, width, label=f"{inv} inv.")
ax.set_xticks(x); ax.set_xticklabels([f"{e} exp." for e in exp_levels])
ax.set_ylabel("P(override)\n(all trials)")
ax.set_title("Selective Override Rate")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("results/plots/fig2_selective_override.png", dpi=300)
plt.close(fig)

# --- Figure 3: overall accuracy by expertise x difficulty (averaged over involvement) ---
sub3 = df.groupby(["expertise_level", "difficulty_level"], as_index=False)["overall_accuracy"].mean()
x = np.arange(2)
width = 0.35
fig, ax = plt.subplots(figsize=(3.3, 2.8))
for i, diff in enumerate(["low", "high"]):
    vals = [sub3[(sub3.expertise_level == e) & (sub3.difficulty_level == diff)]
            ["overall_accuracy"].values[0] for e in exp_levels]
    ax.bar(x + (i - 0.5) * width, vals, width, label=f"{diff} difficulty")
ax.set_xticks(x); ax.set_xticklabels([f"{e} exp." for e in exp_levels])
ax.set_ylabel("Overall accuracy")
ax.set_ylim(0.5, 0.85)
ax.set_title("Overall Decision Accuracy")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("results/plots/fig3_overall_accuracy.png", dpi=300)
plt.close(fig)

# --- Condensed results table (averaged over involvement) for the report ---
table = df.groupby(["expertise_level", "difficulty_level"], as_index=False)[
    ["uncritical_acceptance_rate", "uncritical_acceptance_error_rate",
     "selective_override_rate", "overall_accuracy"]
].mean()
table.to_csv("results/condensed_table.csv", index=False)
print(table.round(3).to_string(index=False))
print("\nSaved 3 compact figures to results/plots/ and condensed table to results/condensed_table.csv")

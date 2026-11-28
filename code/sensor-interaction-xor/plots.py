"""Publication figures, sourced only from the reproduced benchmark."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(folder, report, detail):
    teal, navy, gray = "#00887a", "#162d47", "#7a91aa"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": navy,
                         "axes.labelcolor": navy, "axes.titlecolor": navy,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": navy, "ytick.color": navy,
                         "figure.facecolor": "#fafcfe", "axes.facecolor": "#fafcfe"})
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 4.15), layout="constrained")
    names = list(report["demonstration_marginals"])
    indices = np.arange(len(names))
    color = [teal if i in (3, 11) else "#c3cedd" for i in indices]
    for j, (metric, title) in enumerate([("abs_r", "A  Pearson |r|"), ("mi_bits", "B  Marginal MI, bits")]):
        ax[j].bar(indices, [report["demonstration_marginals"][n][metric] for n in names], color=color)
        ax[j].set_title(title, loc="left", fontweight="bold")
        ax[j].set_xticks([0, 3, 7, 11, 15], [names[i] for i in [0, 3, 7, 11, 15]], size=8)
        ax[j].grid(axis="y", alpha=.15)
        if j == 1:
            ax[j].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    order = np.sort(detail["scores"])[::-1]
    ax[2].scatter(np.arange(1, len(order)+1), order, s=13, color="#a9b8ca", edgecolors="none")
    ax[2].scatter(1, order[0], s=52, color=teal)
    ax[2].set_title("C  Pairwise MI, bits", loc="left", fontweight="bold")
    ax[2].set_xlabel("Discovery rank (120 pairs)")
    ax[2].annotate("S03 × S11", (1, order[0]), (15, order[0]*.87), color=teal, fontsize=9)
    fig.suptitle("A hidden interaction with weak marginal scores", x=.02, ha="left", fontweight="bold", fontsize=15)
    fig.text(.02, .002, "SHOWCASE  •  1,024 discovery rows  /  noise σ = 1.2  •  teal = planted sensors or pair",
             fontsize=8, color=gray)
    fig.savefig(folder / "dependence.png", dpi=120, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.65), layout="constrained", width_ratios=[1, 1.1])
    ax[0].set_title("A  Confirmed recovery", loc="left", fontweight="bold")
    cells = report["cells"]
    values = np.array([c["confirmed_recovery"]["k"] for c in cells]).reshape(3, 3)
    ax[0].imshow(values / 24, cmap="BuGn", vmin=0, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax[0].text(j, i, f"{values[i,j]}/24", ha="center", va="center",
                       color="white" if values[i,j] >= 16 else navy, fontweight="bold")
    ax[0].set_xticks([0, 1, 2], ["64", "256", "1,024"])
    ax[0].set_yticks([0, 1, 2], ["0.2", "1.2", "3.0"])
    ax[0].set_xlabel("Discovery rows")
    ax[0].set_ylabel("Measurement noise σ")
    ax[1].set_title("B  Showcase held-out AUROC", loc="left", fontweight="bold")
    models = report["demonstration_models"]
    for i, (name, (auc, _)) in enumerate(models.items()):
        low, hi = report["model_cluster_intervals"][name][0]
        ax[1].errorbar(auc, i, xerr=np.maximum(0, [[auc-low], [hi-auc]]),
                       fmt="o", capsize=3, color=teal if i == 0 else gray)
        ax[1].text(.95, i, f"{auc:.3f}", va="center", ha="right")
    ax[1].axvline(.5, color=gray, linestyle=":", alpha=.65)
    ax[1].set_yticks(range(len(models)), models.keys())
    ax[1].set_ylim(len(models)-.5, -.5)
    ax[1].set_xlim(.37, .96)
    ax[1].set_xlabel("AUROC (95% session bootstrap intervals)")
    fig.suptitle("Recovery depends on noise and data volume", x=.02, ha="left", fontweight="bold", fontsize=15)
    fig.savefig(folder / "recovery.png", dpi=120, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)

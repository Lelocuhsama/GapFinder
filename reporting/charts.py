"""Charts for the report: per-group recall/FPR and mitigation before/after.

Both are saved as phone-readable PNGs (no legend overflow, readable tick
labels, generous figure size). Pure matplotlib; deterministic.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACCENT = "#c44e52"
BLUE = "#4c78a8"
GREEN = "#54a24b"
GREY = "#9a9a9a"


def group_metrics_chart(group_metrics: dict, path: str) -> None:
    """Bar chart of recall and FPR by group. `group_metrics` is the parsed
    group_metrics.json."""
    groups = group_metrics.get("groups") or {}
    labels = list(groups.keys())
    if not labels:
        raise ValueError("no groups to chart")
    recall = [groups[g]["recall"] for g in labels]
    fpr = [groups[g]["fpr"] for g in labels]

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=110)
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], recall, width=0.38, color=BLUE, label="Recall (TPR)")
    ax.bar([i + 0.19 for i in x], fpr, width=0.38, color=ACCENT, label="False-positive rate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Rate")
    ax.set_title("Model performance by group")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def before_after_chart(mitigation_results: dict, path: str) -> None:
    """Bar chart of the three gap sizes before vs after mitigation."""
    before = mitigation_results.get("before") or {}
    after = mitigation_results.get("after") or {}
    gaps = ["equal_opportunity", "demographic_parity", "fpr_difference"]
    b = [before.get(g) for g in gaps]
    a = [after.get(g) for g in gaps]
    labels = [g.replace("_", " ").title() for g in gaps]

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=110)
    x = range(len(gaps))
    ax.bar([i - 0.19 for i in x], [v if v is not None else 0 for v in b], width=0.38,
           color=GREY, label="Before")
    ax.bar([i + 0.19 for i in x], [v if v is not None else 0 for v in a], width=0.38,
           color=GREEN, label="After")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Gap size")
    ax.set_title(f"Mitigation before vs after ({mitigation_results.get('method', '?')})")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def calibration_curve_chart(group_metrics: dict, path: str) -> None:
    """Reliability diagram (calibration curve) per group with Brier/ECE summary."""
    groups = group_metrics.get("groups") or {}
    plotted = 0
    palette = [BLUE, ACCENT, GREEN, "#f58518", "#b279a2", "#72b7b2"]

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=110)
    for idx, (name, metrics) in enumerate(groups.items()):
        curve = (metrics or {}).get("calibration_curve") or []
        if not curve:
            continue
        xs = [pt["mean_predicted"] for pt in curve]
        ys = [pt["fraction_positive"] for pt in curve]
        brier = metrics.get("brier_score")
        ece = metrics.get("ece")
        parts = [str(name)]
        if brier is not None:
            parts.append(f"Brier={brier:.3f}")
        if ece is not None:
            parts.append(f"ECE={ece:.3f}")
        label = " (".join([parts[0], ", ".join(parts[1:])]) + ")" if len(parts) > 1 else parts[0]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=1.8,
            color=palette[idx % len(palette)],
            label=label,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        raise ValueError("no calibration curve data to chart")

    ax.plot([0, 1], [0, 1], linestyle="--", color=GREY, linewidth=1.2, label="Perfect calibration")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Subgroup calibration curves")
    ax.legend(fontsize=8)
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

"""
Potato Disease Classification — Evaluation & Visualization
Compares Zero-shot (base Qwen2.5-VL) vs LoRA Fine-tuned (ckpt250)
Generates publication-quality figures for the research paper.
"""

import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from sklearn.metrics import classification_report, precision_recall_fscore_support

# ── Config ─────────────────────────────────────────────────────────────────────

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "SimSun", "STSong"],
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BASE_DIR = Path(r"D:\新建文件夹 (4)\PlantVillage_full")
OUT_DIR = BASE_DIR / "figures"
OUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]
DISPLAY_NAMES = ["Early Blight", "Late Blight", "Healthy"]
DISPLAY_NAMES_ZH = ["早疫病", "晚疫病", "健康"]

COLORS = {
    "zeroshot": "#6366F1",   # indigo
    "lora": "#10B981",       # emerald
}
CLASS_COLORS = ["#F59E0B", "#EF4444", "#10B981"]  # amber, red, green


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_eval(eval_dir):
    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    cm_df = pd.read_csv(eval_dir / "confusion_matrix.csv", index_col=0)
    per_class = pd.read_csv(eval_dir / "per_class_accuracy.csv")
    return metrics, cm_df, per_class


def load_predictions(csv_path):
    df = pd.read_csv(csv_path)
    # Extract ground truth from image path
    df["gt_label"] = df["image"].apply(lambda x: x.split("/test/")[1].split("/")[0])
    return df


def compute_prf(df):
    """Compute precision, recall, F1 per class."""
    p, r, f, s = precision_recall_fscore_support(
        df["gt_label"], df["pred_label"], labels=CLASS_NAMES, average=None
    )
    return p, r, f, s


# ── Load Everything ────────────────────────────────────────────────────────────

metrics_zs, cm_zs, pc_zs = load_eval(BASE_DIR / "eval_potato_zeroshot")
metrics_ft, cm_ft, pc_ft = load_eval(BASE_DIR / "eval_ckpt250")

df_zs = load_predictions(BASE_DIR / "pred_test_potato_zeroshot.csv")
df_ft = load_predictions(BASE_DIR / "test_results_ckpt250.csv")

p_zs, r_zs, f_zs, s_zs = compute_prf(df_zs)
p_ft, r_ft, f_ft, s_ft = compute_prf(df_ft)


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1: Side-by-side Confusion Matrices
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrices():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm_df, title in [
        (axes[0], cm_zs, "Zero-shot (Base Model)"),
        (axes[1], cm_ft, "LoRA Fine-tuned (ckpt-250)"),
    ]:
        cm = cm_df.values.astype(int)
        # Normalize for color, show raw counts as text
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        sns.heatmap(
            cm_norm, annot=cm, fmt="d", cmap="Blues",
            xticklabels=DISPLAY_NAMES, yticklabels=DISPLAY_NAMES,
            ax=ax, vmin=0, vmax=1, linewidths=0.5,
            cbar_kws={"label": "Recall", "shrink": 0.8},
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title, fontweight="bold", pad=10)

    fig.suptitle("Confusion Matrix Comparison", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_confusion_matrices.png")
    fig.savefig(OUT_DIR / "fig1_confusion_matrices.pdf")
    print(f"[Saved] fig1_confusion_matrices")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2: Per-class Recall Comparison (Grouped Bar)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_per_class_recall():
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(DISPLAY_NAMES))
    w = 0.32

    recall_zs = pc_zs["accuracy"].values * 100
    recall_ft = pc_ft["accuracy"].values * 100

    bars1 = ax.bar(x - w/2, recall_zs, w, label="Zero-shot", color=COLORS["zeroshot"], alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + w/2, recall_ft, w, label="LoRA (ckpt-250)", color=COLORS["lora"], alpha=0.85, edgecolor="white", linewidth=0.5)

    # Value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.2,
                    f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY_NAMES)
    ax.set_ylabel("Recall (%)")
    ax.set_title("Per-class Recall: Zero-shot vs LoRA Fine-tuned", fontweight="bold")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_per_class_recall.png")
    fig.savefig(OUT_DIR / "fig2_per_class_recall.pdf")
    print(f"[Saved] fig2_per_class_recall")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 3: Overall Accuracy Comparison + Improvement
# ═══════════════════════════════════════════════════════════════════════════════

def plot_overall_accuracy():
    fig, ax = plt.subplots(figsize=(6, 5))

    labels = ["Zero-shot", "LoRA (ckpt-250)"]
    accs = [metrics_zs["accuracy"] * 100, metrics_ft["accuracy"] * 100]
    colors = [COLORS["zeroshot"], COLORS["lora"]]

    bars = ax.bar(labels, accs, color=colors, width=0.5, edgecolor="white", linewidth=1, alpha=0.9)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")

    # Improvement arrow
    improvement = accs[1] - accs[0]
    mid_x = 0.5
    ax.annotate(
        f"+{improvement:.1f}%",
        xy=(1, accs[1]), xytext=(0.5, (accs[0] + accs[1]) / 2),
        fontsize=13, fontweight="bold", color="#059669",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=2),
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Overall Test Accuracy", fontweight="bold")
    ax.set_ylim(0, 110)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_overall_accuracy.png")
    fig.savefig(OUT_DIR / "fig3_overall_accuracy.pdf")
    print(f"[Saved] fig3_overall_accuracy")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 4: Precision / Recall / F1 Comparison (Grouped Bar)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_prf_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    x = np.arange(len(DISPLAY_NAMES))
    w = 0.32

    for ax, metric_zs, metric_ft, metric_name in [
        (axes[0], p_zs * 100, p_ft * 100, "Precision (%)"),
        (axes[1], r_zs * 100, r_ft * 100, "Recall (%)"),
        (axes[2], f_zs * 100, f_ft * 100, "F1-Score (%)"),
    ]:
        bars1 = ax.bar(x - w/2, metric_zs, w, label="Zero-shot", color=COLORS["zeroshot"], alpha=0.85)
        bars2 = ax.bar(x + w/2, metric_ft, w, label="LoRA (ckpt-250)", color=COLORS["lora"], alpha=0.85)

        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                if h > 3:
                    ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                            f"{h:.1f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(DISPLAY_NAMES, fontsize=9)
        ax.set_title(metric_name, fontweight="bold")
        ax.set_ylim(0, 115)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, alpha=0.3, linestyle="--")

    axes[0].set_ylabel("Score (%)")
    axes[2].legend(loc="upper right")
    fig.suptitle("Classification Metrics: Zero-shot vs LoRA Fine-tuned", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_precision_recall_f1.png")
    fig.savefig(OUT_DIR / "fig4_precision_recall_f1.pdf")
    print(f"[Saved] fig4_precision_recall_f1")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 5: Confidence Score Distribution (Box + Strip)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confidence_distribution():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, df, title, color in [
        (axes[0], df_zs, "Zero-shot", COLORS["zeroshot"]),
        (axes[1], df_ft, "LoRA (ckpt-250)", COLORS["lora"]),
    ]:
        # Map gt_label to display name
        df_plot = df.copy()
        label_map = dict(zip(CLASS_NAMES, DISPLAY_NAMES))
        df_plot["class"] = df_plot["gt_label"].map(label_map)
        df_plot["correct"] = df_plot["gt_label"] == df_plot["pred_label"]

        sns.boxplot(
            data=df_plot, x="class", y="pred_score", order=DISPLAY_NAMES,
            ax=ax, color=color, width=0.5, fliersize=2,
            boxprops=dict(edgecolor="gray", alpha=0.7),
        )
        # Overlay strip with correct/wrong coloring
        correct_df = df_plot[df_plot["correct"]]
        wrong_df = df_plot[~df_plot["correct"]]

        if len(correct_df) > 0:
            sns.stripplot(
                data=correct_df, x="class", y="pred_score", order=DISPLAY_NAMES,
                ax=ax, color="#10B981", size=2.5, alpha=0.3, jitter=0.2,
            )
        if len(wrong_df) > 0:
            sns.stripplot(
                data=wrong_df, x="class", y="pred_score", order=DISPLAY_NAMES,
                ax=ax, color="#EF4444", size=3, alpha=0.6, jitter=0.2, marker="x",
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Prediction Confidence (softmax)")
    fig.suptitle(
        "Confidence Distribution by Class (green=correct, red=wrong)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_confidence_distribution.png")
    fig.savefig(OUT_DIR / "fig5_confidence_distribution.pdf")
    print(f"[Saved] fig5_confidence_distribution")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 6: Confidence Histogram — Zero-shot vs LoRA overlay
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confidence_histogram():
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(df_zs["pred_score"], bins=30, alpha=0.6, color=COLORS["zeroshot"],
            label=f'Zero-shot (mean={df_zs["pred_score"].mean():.3f})', edgecolor="white")
    ax.hist(df_ft["pred_score"], bins=30, alpha=0.6, color=COLORS["lora"],
            label=f'LoRA (mean={df_ft["pred_score"].mean():.3f})', edgecolor="white")

    ax.axvline(df_zs["pred_score"].mean(), color=COLORS["zeroshot"], linestyle="--", linewidth=1.5)
    ax.axvline(df_ft["pred_score"].mean(), color=COLORS["lora"], linestyle="--", linewidth=1.5)

    ax.set_xlabel("Top-1 Prediction Confidence")
    ax.set_ylabel("Count")
    ax.set_title("Confidence Score Distribution", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_confidence_histogram.png")
    fig.savefig(OUT_DIR / "fig6_confidence_histogram.pdf")
    print(f"[Saved] fig6_confidence_histogram")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 7: Comprehensive Summary Dashboard (2x2)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_dashboard():
    fig = plt.figure(figsize=(14, 11))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # (0,0) Overall accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    labels = ["Zero-shot", "LoRA"]
    accs = [metrics_zs["accuracy"] * 100, metrics_ft["accuracy"] * 100]
    bars = ax1.bar(labels, accs, color=[COLORS["zeroshot"], COLORS["lora"]], width=0.5, alpha=0.9)
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f"{acc:.1f}%", ha="center", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.set_title("(a) Overall Accuracy", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax1.set_ylabel("Accuracy (%)")

    # (0,1) Per-class recall
    ax2 = fig.add_subplot(gs[0, 1])
    x = np.arange(len(DISPLAY_NAMES))
    w = 0.32
    recall_zs = pc_zs["accuracy"].values * 100
    recall_ft = pc_ft["accuracy"].values * 100
    ax2.bar(x - w/2, recall_zs, w, label="Zero-shot", color=COLORS["zeroshot"], alpha=0.85)
    ax2.bar(x + w/2, recall_ft, w, label="LoRA", color=COLORS["lora"], alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(DISPLAY_NAMES, fontsize=9)
    ax2.set_ylim(0, 115)
    ax2.set_title("(b) Per-class Recall", fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax2.set_ylabel("Recall (%)")

    # (1,0) Confusion matrix — LoRA
    ax3 = fig.add_subplot(gs[1, 0])
    cm = cm_ft.values.astype(int)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Greens",
                xticklabels=DISPLAY_NAMES, yticklabels=DISPLAY_NAMES,
                ax=ax3, vmin=0, vmax=1, linewidths=0.5,
                annot_kws={"size": 13, "weight": "bold"},
                cbar_kws={"shrink": 0.8})
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("True")
    ax3.set_title("(c) Confusion Matrix (LoRA)", fontweight="bold")

    # (1,1) Confidence histogram
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(df_zs["pred_score"], bins=25, alpha=0.6, color=COLORS["zeroshot"],
             label=f'Zero-shot', edgecolor="white")
    ax4.hist(df_ft["pred_score"], bins=25, alpha=0.6, color=COLORS["lora"],
             label=f'LoRA', edgecolor="white")
    ax4.axvline(df_zs["pred_score"].mean(), color=COLORS["zeroshot"], linestyle="--", lw=1.5)
    ax4.axvline(df_ft["pred_score"].mean(), color=COLORS["lora"], linestyle="--", lw=1.5)
    ax4.set_xlabel("Top-1 Confidence")
    ax4.set_ylabel("Count")
    ax4.set_title("(d) Confidence Distribution", fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    fig.suptitle(
        "Potato Disease Classification: Zero-shot vs LoRA Fine-tuned Qwen2.5-VL",
        fontsize=15, fontweight="bold", y=0.98,
    )
    fig.savefig(OUT_DIR / "fig7_dashboard.png")
    fig.savefig(OUT_DIR / "fig7_dashboard.pdf")
    print(f"[Saved] fig7_dashboard")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# Print Summary Table
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary():
    print("\n" + "=" * 70)
    print("  Potato Disease Classification — Evaluation Summary")
    print("=" * 70)

    print(f"\n{'Metric':<30} {'Zero-shot':>12} {'LoRA (ckpt-250)':>16} {'Delta':>10}")
    print("-" * 70)
    print(f"{'Overall Accuracy':<30} {metrics_zs['accuracy']*100:>11.2f}% {metrics_ft['accuracy']*100:>15.2f}% {(metrics_ft['accuracy']-metrics_zs['accuracy'])*100:>+9.2f}%")

    for i, (cls, disp) in enumerate(zip(CLASS_NAMES, DISPLAY_NAMES)):
        r_z = pc_zs["accuracy"].values[i] * 100
        r_f = pc_ft["accuracy"].values[i] * 100
        print(f"{'  Recall: ' + disp:<30} {r_z:>11.2f}% {r_f:>15.2f}% {r_f - r_z:>+9.2f}%")

    print(f"\n{'  Precision (macro)':<30} {np.mean(p_zs)*100:>11.2f}% {np.mean(p_ft)*100:>15.2f}%")
    print(f"{'  Recall (macro)':<30} {np.mean(r_zs)*100:>11.2f}% {np.mean(r_ft)*100:>15.2f}%")
    print(f"{'  F1 (macro)':<30} {np.mean(f_zs)*100:>11.2f}% {np.mean(f_ft)*100:>15.2f}%")

    print(f"\n{'  Confidence mean':<30} {df_zs['pred_score'].mean():>11.4f}  {df_ft['pred_score'].mean():>15.4f}")
    print(f"{'  Confidence std':<30} {df_zs['pred_score'].std():>11.4f}  {df_ft['pred_score'].std():>15.4f}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print_summary()

    plot_confusion_matrices()      # Fig 1
    plot_per_class_recall()        # Fig 2
    plot_overall_accuracy()        # Fig 3
    plot_prf_comparison()          # Fig 4
    plot_confidence_distribution() # Fig 5
    plot_confidence_histogram()    # Fig 6
    plot_dashboard()               # Fig 7

    print(f"\nAll figures saved to: {OUT_DIR}")

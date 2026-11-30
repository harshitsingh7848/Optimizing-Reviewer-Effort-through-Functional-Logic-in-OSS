"""
RQ1: Split Comparison — 50/50 vs 67/33 vs 75/25 vs 80/20
===========================================================
Compares how different binarization thresholds affect:
  1. Class balance per repo
  2. Signal ratios (high avg ÷ low avg) for all effort fields
  3. Statistical significance (Mann-Whitney U) per split
  4. Model confusion matrix (TP/TN/FP/FN) and AUC at each split

Ground truth: GT8 (total_comments + comment_word_count), per-repo percentile

Outputs (all to separate dirs):
  results/rq1_split_comparison/results.json
  figures/rq1_split_comparison/
    balance_comparison.png      — class counts per repo × split
    ratio_comparison.png        — signal ratio heatmap (field × split)
    cm_p50.png / cm_p67.png / cm_p75.png / cm_p80.png
    metrics_comparison.png      — accuracy / AUC / F1 / recall line chart

Usage:
    python -m src.get_rq1_split_comparison \\
        --dataset data/pr_dataset_multi_repo.json
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, f1_score, roc_auc_score, accuracy_score, recall_score
)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

SPLITS = [50, 67, 75, 80]   # percentile thresholds
GT8_FIELDS = ["total_comments", "comment_word_count"]

CHECK_FIELDS = [
    ("total_comments",         "Total comments"),
    ("review_rounds",          "Review rounds"),
    ("comment_word_count",     "Comment word count"),
    ("participant_count",      "Participant count"),
    ("review_duration_hours",  "Review duration (hrs)"),
    ("additions",              "Lines added"),
    ("deletions",              "Lines deleted"),
    ("files_changed",          "Files changed"),
    ("commit_count",           "Commit count"),
    ("cyclomatic_delta_total", "Cyclomatic complexity Δ"),
]

SPLIT_COLORS = {
    50: "#2E86AB",
    67: "#A23B72",
    75: "#F18F01",
    80: "#C73E1D",
}


# ---------------------------------------------------------------------------
# labeling
# ---------------------------------------------------------------------------

def binarize_gt8(records, percentile):
    """Per-repo z-score composite → binarize at given percentile."""
    fields = GT8_FIELDS
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in fields:
            repo_stats[r["repo"]][f].append(r.get(f, 0))

    repo_params = {}
    for repo, fdict in repo_stats.items():
        repo_params[repo] = {}
        for f, vals in fdict.items():
            arr = np.array(vals, dtype=float)
            repo_params[repo][f] = {"mean": arr.mean(), "std": arr.std() or 1.0}

    composites = [
        sum(
            (r.get(f, 0) - repo_params[r["repo"]][f]["mean"])
            / repo_params[r["repo"]][f]["std"]
            for f in fields
        )
        for r in records
    ]

    repo_comp = defaultdict(list)
    for r, s in zip(records, composites):
        repo_comp[r["repo"]].append(s)

    repo_thresh = {
        repo: float(np.percentile(vals, percentile))
        for repo, vals in repo_comp.items()
    }

    labels = np.array([
        1 if s > repo_thresh[r["repo"]] else 0
        for r, s in zip(records, composites)
    ])
    return labels


# ---------------------------------------------------------------------------
# CV stitching
# ---------------------------------------------------------------------------

def build_feature_matrix(records):
    return np.array([
        [
            len((r.get("body", "") or "").split()),
            r.get("additions", 0),
            r.get("deletions", 0),
            r.get("files_changed", 0),
            r.get("commit_count", 0),
            r.get("cyclomatic_delta_total", 0),
            r.get("max_nesting_depth", 0),
            r.get("logic_density_total", 0.0),
        ]
        for r in records
    ], dtype=float)


def stitch_cv(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_true  = np.zeros(len(y), dtype=int)
    all_pred  = np.zeros(len(y), dtype=int)
    all_proba = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in skf.split(X, y):
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X[train_idx], y[train_idx])
        all_true[test_idx]  = y[test_idx]
        all_pred[test_idx]  = rf.predict(X[test_idx])
        all_proba[test_idx] = rf.predict_proba(X[test_idx])[:, 1]
    return all_true, all_pred, all_proba


# ---------------------------------------------------------------------------
# plotting helpers
# ---------------------------------------------------------------------------

def plot_balance_comparison(split_results, repos, out_path):
    """Grouped bar chart: high/low counts per repo for each split."""
    n_splits = len(SPLITS)
    n_repos  = len(repos)
    short_repos = [r.split("/")[1] for r in repos]

    fig, axes = plt.subplots(1, n_splits, figsize=(4 * n_splits, 5), sharey=False)
    if n_splits == 1:
        axes = [axes]

    for ax, pct in zip(axes, SPLITS):
        balance = split_results[pct]["balance"]
        high_vals = [balance[r]["high"] for r in repos]
        low_vals  = [balance[r]["low"]  for r in repos]
        totals    = [balance[r]["total"] for r in repos]
        x = np.arange(n_repos)
        w = 0.35

        bh = ax.bar(x - w/2, high_vals, w, label="High effort", color=SPLIT_COLORS[pct], alpha=0.85)
        bl = ax.bar(x + w/2, low_vals,  w, label="Low effort",  color=SPLIT_COLORS[pct], alpha=0.35)

        for bar, v, tot in zip(bh, high_vals, totals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f"{v}\n({v/tot*100:.0f}%)", ha="center", fontsize=8)
        for bar, v, tot in zip(bl, low_vals, totals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f"{v}\n({v/tot*100:.0f}%)", ha="center", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(short_repos, fontsize=9)
        ax.set_title(f"p{pct} split\n(top {100-pct}% = high)", fontsize=10)
        ax.set_ylabel("PRs" if ax == axes[0] else "", fontsize=10)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Class Balance per Split — GT8 (Comments + Wordiness)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_ratio_heatmap(split_results, out_path):
    """Heatmap: rows=fields, cols=splits, values=ratio (high/low avg)."""
    field_labels = [label for _, label in CHECK_FIELDS]
    n_fields = len(field_labels)
    n_splits = len(SPLITS)

    data = np.zeros((n_fields, n_splits))
    for j, pct in enumerate(SPLITS):
        for i, (field, _) in enumerate(CHECK_FIELDS):
            data[i, j] = split_results[pct]["field_stats"][field]["ratio"]

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=1)
    plt.colorbar(im, ax=ax, label="Ratio (high avg ÷ low avg)")

    ax.set_xticks(range(n_splits))
    ax.set_xticklabels([f"p{p}\n(top {100-p}%)" for p in SPLITS], fontsize=10)
    ax.set_yticks(range(n_fields))
    ax.set_yticklabels(field_labels, fontsize=9)

    for i in range(n_fields):
        for j in range(n_splits):
            v = data[i, j]
            color = "white" if v > data.max() * 0.7 else "black"
            ax.text(j, i, f"{v:.1f}×", ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")

    ax.set_title("Signal Ratio (High ÷ Low effort avg) per Split\nGT8 @ each percentile threshold",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_cm(cm_array, pct, n_prs, out_path):
    tn, fp, fn, tp = cm_array.ravel()
    total = int(tn + fp + fn + tp)
    n_high = int(tp + fn)
    n_low  = int(tn + fp)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_array, cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Low Effort", "High Effort"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(classes, fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(classes, fontsize=11)

    thresh = cm_array.max() / 2.0
    labels_map = {(0,0):"TN", (0,1):"FP", (1,0):"FN", (1,1):"TP"}
    for i in range(2):
        for j in range(2):
            count = cm_array[i, j]
            pct_val = count / total * 100
            color = "white" if count > thresh else "black"
            ax.text(j, i, f"{count}\n({pct_val:.1f}%)",
                    ha="center", va="center", fontsize=12,
                    fontweight="bold", color=color)
            ax.text(j, i + 0.38, labels_map[(i,j)],
                    ha="center", va="center", fontsize=9, color="gray")

    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(f"Confusion Matrix — GT8 @ p{pct}\n"
                 f"(top {100-pct}% = high effort; {n_high} high / {n_low} low; "
                 f"{total} PRs, 5-fold CV)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_metrics_comparison(split_results, out_path):
    """Line chart: accuracy / AUC / F1 / recall vs split."""
    fig, ax = plt.subplots(figsize=(9, 5))

    metric_styles = [
        ("accuracy", "Accuracy",  "#2E86AB", "o",  "-"),
        ("auc",      "AUC",       "#A23B72", "s",  "--"),
        ("f1",       "F1 (high)", "#F18F01", "^",  "-."),
        ("recall",   "Recall (high)", "#C73E1D", "D", ":"),
    ]

    for key, label, color, marker, ls in metric_styles:
        vals = [split_results[p]["metrics"][key] for p in SPLITS]
        ax.plot(SPLITS, vals, marker=marker, color=color, linestyle=ls,
                linewidth=2, markersize=8, label=label)
        for p, v in zip(SPLITS, vals):
            ax.annotate(f"{v:.3f}", xy=(p, v), xytext=(0, 10),
                        textcoords="offset points", ha="center",
                        fontsize=8, color=color)

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Random baseline")
    ax.set_xlabel("Percentile threshold (split)", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance vs. Split Ratio — GT8\n"
                 "(5-fold CV stitched, all 2468 PRs)", fontsize=11)
    ax.set_xticks(SPLITS)
    ax.set_xticklabels([f"p{p}\n({100-p}% high / {p}% low)" for p in SPLITS], fontsize=9)
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    parser.add_argument("--outdir",  default="results/rq1_split_comparison")
    parser.add_argument("--figdir",  default="figures/rq1_split_comparison")
    parser.add_argument("--folds",   type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    with open(args.dataset) as f:
        records = json.load(f)
    n_prs = len(records)
    print(f"  {n_prs} PRs\n")

    X = build_feature_matrix(records)
    repos = sorted(set(r["repo"] for r in records))

    split_results = {}

    print(f"{'='*75}")
    print(f"{'Split':>6}  {'n_high':>7} {'n_low':>7}  {'Acc':>6} {'AUC':>6} {'F1':>6} {'Recall':>7}")
    print("-" * 75)

    for pct in SPLITS:
        labels = binarize_gt8(records, pct)
        n_high = int(labels.sum())
        n_low  = n_prs - n_high

        # --- class balance per repo ---
        repo_bal = defaultdict(lambda: {"high": 0, "low": 0, "total": 0})
        for r, l in zip(records, labels):
            repo_bal[r["repo"]]["high"   if l == 1 else "low"] += 1
            repo_bal[r["repo"]]["total"] += 1

        # --- field comparison stats ---
        high_prs = [r for r, l in zip(records, labels) if l == 1]
        low_prs  = [r for r, l in zip(records, labels) if l == 0]

        field_stats = {}
        for field, label in CHECK_FIELDS:
            hv = [r.get(field, 0) for r in high_prs]
            lv = [r.get(field, 0) for r in low_prs]
            h_avg = float(np.mean(hv))
            l_avg = float(np.mean(lv))
            ratio = h_avg / l_avg if l_avg > 0 else float("inf")
            _, pval = stats.mannwhitneyu(hv, lv, alternative="greater")
            field_stats[field] = {
                "label":       label,
                "high_avg":    round(h_avg, 3),
                "low_avg":     round(l_avg, 3),
                "ratio":       round(ratio, 3),
                "p_value":     round(float(pval), 6),
                "significant": bool(pval < 0.05),
            }

        # --- confusion matrix ---
        true_y, pred_y, proba_y = stitch_cv(X, labels, n_splits=args.folds)
        cm = confusion_matrix(true_y, pred_y)
        tn, fp, fn, tp = cm.ravel()

        acc    = float(accuracy_score(true_y, pred_y))
        auc    = float(roc_auc_score(true_y, proba_y))
        f1     = float(f1_score(true_y, pred_y, pos_label=1, zero_division=0))
        recall = float(recall_score(true_y, pred_y, pos_label=1, zero_division=0))

        print(f"  p{pct:>2}  {n_high:>7} {n_low:>7}  "
              f"{acc:>6.3f} {auc:>6.3f} {f1:>6.3f} {recall:>7.3f}")

        split_results[pct] = {
            "percentile":  pct,
            "n_high":      n_high,
            "n_low":       n_low,
            "balance":     {repo: dict(vals) for repo, vals in repo_bal.items()},
            "field_stats": field_stats,
            "confusion":   {
                "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            },
            "metrics": {
                "accuracy": round(acc, 4),
                "auc":      round(auc, 4),
                "f1":       round(f1, 4),
                "recall":   round(recall, 4),
            },
            "cm_array": cm.tolist(),
        }

        # per-split CM plot
        plot_cm(cm, pct, n_prs,
                os.path.join(args.figdir, f"cm_p{pct}.png"))

    print()

    # --- figures ---
    print("Generating comparison figures ...")
    plot_balance_comparison(
        split_results, repos,
        os.path.join(args.figdir, "balance_comparison.png"))

    plot_ratio_heatmap(
        split_results,
        os.path.join(args.figdir, "ratio_comparison.png"))

    plot_metrics_comparison(
        split_results,
        os.path.join(args.figdir, "metrics_comparison.png"))

    # --- print ratio table ---
    print(f"\n{'='*75}")
    print("Signal ratios (high avg ÷ low avg) across splits:")
    print(f"{'='*75}")
    header = f"  {'Field':<28}" + "".join(f"  p{p:>2}" for p in SPLITS)
    print(header)
    print("-" * 75)
    for field, label in CHECK_FIELDS:
        row = f"  {label:<28}"
        for pct in SPLITS:
            row += f"  {split_results[pct]['field_stats'][field]['ratio']:>5.1f}×"
        print(row)

    # --- save JSON ---
    # strip cm_array (not needed in JSON output)
    out = {}
    for pct, res in split_results.items():
        r = dict(res)
        r.pop("cm_array", None)
        out[f"p{pct}"] = r

    out_json = os.path.join(args.outdir, "results.json")
    with open(out_json, "w") as f:
        json.dump({"experiment": "RQ1 Split Comparison", "dataset": args.dataset,
                   "n_prs": n_prs, "splits": out}, f, indent=2)
    print(f"\nResults saved: {out_json}")
    print("Done.\n")


if __name__ == "__main__":
    main()

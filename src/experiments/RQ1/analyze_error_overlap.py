"""
RQ1: Error Overlap Analysis
============================
Asks: does the model make the SAME mistakes across different splits?

For each split (p50, p60, p70, p80), we collect the PR-level predictions
(which specific PRs are FP, FN, TP, TN), then measure:

  1. Jaccard overlap of FP sets across split pairs
  2. Jaccard overlap of FN sets across split pairs
  3. How many FPs / FNs at p50 are STILL wrong at p80
  4. Venn-style bar chart showing error set sizes and overlaps
  5. Per-PR "error consistency" — PRs that are wrong at ALL splits

Outputs:
  results/rq1_error_overlap/results.json
  figures/rq1_error_overlap/
    fp_overlap_heatmap.png   — Jaccard(FP_i, FP_j) for all split pairs
    fn_overlap_heatmap.png   — Jaccard(FN_i, FN_j)
    error_persistence.png    — how many p50 errors survive at p60/p70/p80
    consistent_errors.png    — PRs wrong at ALL splits (always misclassified)

Usage:
    python -m src.get_rq1_error_overlap \\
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
from sklearn.metrics import confusion_matrix


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

SPLITS = [50, 60, 70, 80]
GT8_FIELDS = ["total_comments", "comment_word_count"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def binarize_gt8(records, percentile):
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


def build_X(records):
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
    all_true = np.zeros(len(y), dtype=int)
    all_pred = np.zeros(len(y), dtype=int)
    for train_idx, test_idx in skf.split(X, y):
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X[train_idx], y[train_idx])
        all_true[test_idx] = y[test_idx]
        all_pred[test_idx] = rf.predict(X[test_idx])
    return all_true, all_pred


def jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

def plot_overlap_heatmap(split_sets, error_type, out_path):
    """Heatmap of Jaccard similarity between error sets across splits."""
    n = len(SPLITS)
    mat = np.zeros((n, n))
    for i, p1 in enumerate(SPLITS):
        for j, p2 in enumerate(SPLITS):
            mat[i, j] = jaccard(split_sets[p1][error_type],
                                 split_sets[p2][error_type])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Jaccard similarity")

    labels = [f"p{p}" for p in SPLITS]
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=11)

    for i in range(n):
        for j in range(n):
            color = "white" if mat[i, j] > 0.6 else "black"
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=color)

    etype = "False Positives" if error_type == "fp" else "False Negatives"
    ax.set_title(f"Jaccard Overlap of {etype} Sets\n"
                 f"(1.0 = identical errors, 0.0 = completely different)",
                 fontsize=11)
    ax.set_xlabel("Split", fontsize=11)
    ax.set_ylabel("Split", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_error_persistence(split_sets, out_path):
    """
    For FP and FN at p50, show what fraction survive at p60, p70, p80.
    Also show the absolute sizes.
    """
    base = 50
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, etype, label, color in zip(
        axes,
        ["fp", "fn"],
        ["False Positives\n(low-effort PRs wrongly flagged high)",
         "False Negatives\n(high-effort PRs the model missed)"],
        ["#E74C3C", "#F39C12"],
    ):
        base_set = split_sets[base][etype]
        base_n   = len(base_set)

        # stacked bars: how many p50 errors persist at each threshold,
        # and how many NEW errors appear
        persist_counts = []
        new_counts     = []
        gone_counts    = []
        total_counts   = []

        for pct in SPLITS:
            cur = split_sets[pct][etype]
            persist = len(base_set & cur)
            new_err = len(cur - base_set)
            gone    = len(base_set - cur)
            persist_counts.append(persist)
            new_counts.append(new_err)
            gone_counts.append(gone)
            total_counts.append(len(cur))

        x = np.arange(len(SPLITS))
        w = 0.5

        b1 = ax.bar(x, persist_counts, w, label=f"Shared with p{base}", color=color, alpha=0.9)
        b2 = ax.bar(x, new_counts, w, bottom=persist_counts,
                    label="New errors (not in p50)", color="#95A5A6", alpha=0.8)

        # annotate: % of p50 errors that persist
        for i, (p, tot) in enumerate(zip(persist_counts, total_counts)):
            pct_persist = p / base_n * 100 if base_n > 0 else 0
            ax.text(i, tot + 8, f"{pct_persist:.0f}%\nof p50\nerrors",
                    ha="center", fontsize=8, color="black")
            ax.text(i, -40, f"n={tot}", ha="center", fontsize=9,
                    color="black", clip_on=False)

        ax.axhline(base_n, color=color, linestyle="--", linewidth=1.5,
                   label=f"p50 total ({base_n})")
        ax.set_xticks(x)
        ax.set_xticklabels([f"p{p}" for p in SPLITS], fontsize=10)
        ax.set_ylabel("Number of PRs", fontsize=10)
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0, max(total_counts) * 1.3)

    plt.suptitle("Error Persistence: Do p50 Mistakes Survive at Stricter Thresholds?\n"
                 "GT8 — 5-fold CV stitched", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_consistent_errors(records, always_wrong, always_fp, always_fn, out_path):
    """Show PRs that are wrong at ALL splits — the model's blind spots."""
    repos = sorted(set(r["repo"] for r in records))
    short = [r.split("/")[1] for r in repos]

    def count_by_repo(pr_set):
        c = defaultdict(int)
        for idx in pr_set:
            c[records[idx]["repo"]] += 1
        return [c[r] for r in repos]

    fp_counts  = count_by_repo(always_fp)
    fn_counts  = count_by_repo(always_fn)

    x = np.arange(len(repos))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bfp = ax.bar(x - w/2, fp_counts, w, label="Always FP (low-effort, always flagged high)",
                 color="#E74C3C", alpha=0.85)
    bfn = ax.bar(x + w/2, fn_counts, w, label="Always FN (high-effort, always missed)",
                 color="#F39C12", alpha=0.85)

    for bar, v in zip(list(bfp) + list(bfn), fp_counts + fn_counts):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(v), ha="center", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=11)
    ax.set_ylabel("Number of PRs", fontsize=11)
    ax.set_title(f"PRs the Model Gets Wrong at ALL Splits (p50–p80)\n"
                 f"Total: {len(always_fp)} always-FP, {len(always_fn)} always-FN "
                 f"out of {len(records)} PRs",
                 fontsize=11)
    ax.legend(fontsize=9)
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
    parser.add_argument("--outdir",  default="results/rq1_error_overlap")
    parser.add_argument("--figdir",  default="figures/rq1_error_overlap")
    parser.add_argument("--folds",   type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    with open(args.dataset) as f:
        records = json.load(f)
    n_prs = len(records)
    print(f"  {n_prs} PRs\n")

    X = build_X(records)

    # collect per-PR error sets for each split
    split_sets   = {}   # pct -> {fp: set of idx, fn: set, tp: set, tn: set}
    split_labels = {}   # pct -> true label array

    print(f"{'='*65}")
    print(f"Running 5-fold CV at each split ...")
    print(f"{'='*65}")
    print(f"{'Split':>6}  {'n_high':>7} {'n_low':>7}  {'FP':>6} {'FN':>6} {'TP':>6} {'TN':>6}")
    print("-" * 65)

    for pct in SPLITS:
        labels = binarize_gt8(records, pct)
        split_labels[pct] = labels
        true_y, pred_y = stitch_cv(X, labels, n_splits=args.folds)

        fp_set = set(np.where((true_y == 0) & (pred_y == 1))[0])
        fn_set = set(np.where((true_y == 1) & (pred_y == 0))[0])
        tp_set = set(np.where((true_y == 1) & (pred_y == 1))[0])
        tn_set = set(np.where((true_y == 0) & (pred_y == 0))[0])

        split_sets[pct] = {"fp": fp_set, "fn": fn_set, "tp": tp_set, "tn": tn_set}

        print(f"  p{pct:>2}  {labels.sum():>7} {n_prs-int(labels.sum()):>7}  "
              f"{len(fp_set):>6} {len(fn_set):>6} {len(tp_set):>6} {len(tn_set):>6}")

    # --- Jaccard tables ---
    print(f"\n{'='*65}")
    print("Jaccard overlap of FP sets:")
    print(f"{'':>8}" + "".join(f"  p{p:>2}" for p in SPLITS))
    for p1 in SPLITS:
        row = f"  p{p1:>2}  "
        for p2 in SPLITS:
            row += f"  {jaccard(split_sets[p1]['fp'], split_sets[p2]['fp']):.2f}"
        print(row)

    print(f"\nJaccard overlap of FN sets:")
    print(f"{'':>8}" + "".join(f"  p{p:>2}" for p in SPLITS))
    for p1 in SPLITS:
        row = f"  p{p1:>2}  "
        for p2 in SPLITS:
            row += f"  {jaccard(split_sets[p1]['fn'], split_sets[p2]['fn']):.2f}"
        print(row)

    # --- persistence from p50 ---
    base = 50
    print(f"\n{'='*65}")
    print(f"Error persistence from p{base}:")
    print(f"{'':>8}" + "".join(f"  p{p:>2}" for p in SPLITS))
    for etype, elabel in [("fp", "FP"), ("fn", "FN")]:
        base_set = split_sets[base][etype]
        row = f"  {elabel}   "
        for pct in SPLITS:
            cur = split_sets[pct][etype]
            persist = len(base_set & cur)
            row += f"  {persist:>4} ({persist/len(base_set)*100:.0f}%)" if base_set else "  N/A"
        print(row)

    # --- PRs wrong at ALL splits ---
    # A PR can only be "always wrong" if it's eligible at all splits.
    # FP: labeled low at ALL splits AND predicted high at ALL splits.
    # FN: labeled high at ALL splits AND predicted low at ALL splits.
    always_fp = split_sets[SPLITS[0]]["fp"].copy()
    always_fn = split_sets[SPLITS[0]]["fn"].copy()
    for pct in SPLITS[1:]:
        always_fp &= split_sets[pct]["fp"]
        always_fn &= split_sets[pct]["fn"]

    print(f"\n{'='*65}")
    print(f"PRs wrong at ALL splits ({SPLITS[0]}–{SPLITS[-1]}):")
    print(f"  Always FP (never high-effort but always flagged): {len(always_fp)}")
    print(f"  Always FN (always high-effort but always missed): {len(always_fn)}")

    # show sample always-FN PRs (the model's true blind spots)
    if always_fn:
        print(f"\n  Sample always-FN PRs (missed at every threshold):")
        sample = sorted(always_fn)[:10]
        for idx in sample:
            r = records[idx]
            print(f"    [{r['repo']}] PR #{r.get('pr_number','?')}  "
                  f"comments={r.get('total_comments',0)}  "
                  f"rounds={r.get('review_rounds',0)}  "
                  f"additions={r.get('additions',0)}")

    # --- plots ---
    print(f"\nGenerating figures ...")
    plot_overlap_heatmap(split_sets, "fp",
                         os.path.join(args.figdir, "fp_overlap_heatmap.png"))
    plot_overlap_heatmap(split_sets, "fn",
                         os.path.join(args.figdir, "fn_overlap_heatmap.png"))
    plot_error_persistence(split_sets,
                           os.path.join(args.figdir, "error_persistence.png"))
    plot_consistent_errors(records, always_fp | always_fn, always_fp, always_fn,
                           os.path.join(args.figdir, "consistent_errors.png"))

    # --- save JSON ---
    out = {
        "experiment": "RQ1 Error Overlap",
        "dataset": args.dataset,
        "n_prs": n_prs,
        "splits": SPLITS,
        "error_sets": {
            f"p{pct}": {
                "n_fp": len(split_sets[pct]["fp"]),
                "n_fn": len(split_sets[pct]["fn"]),
                "n_tp": len(split_sets[pct]["tp"]),
                "n_tn": len(split_sets[pct]["tn"]),
                "fp_indices": [int(i) for i in sorted(split_sets[pct]["fp"])],
                "fn_indices": [int(i) for i in sorted(split_sets[pct]["fn"])],
            }
            for pct in SPLITS
        },
        "jaccard_fp": {
            f"p{p1}_p{p2}": round(jaccard(split_sets[p1]["fp"], split_sets[p2]["fp"]), 4)
            for p1 in SPLITS for p2 in SPLITS
        },
        "jaccard_fn": {
            f"p{p1}_p{p2}": round(jaccard(split_sets[p1]["fn"], split_sets[p2]["fn"]), 4)
            for p1 in SPLITS for p2 in SPLITS
        },
        "always_wrong": {
            "always_fp_count": len(always_fp),
            "always_fn_count": len(always_fn),
            "always_fp_indices": [int(i) for i in sorted(always_fp)],
            "always_fn_indices": [int(i) for i in sorted(always_fn)],
        },
    }

    out_json = os.path.join(args.outdir, "results.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved: {out_json}")
    print("Done.\n")


if __name__ == "__main__":
    main()
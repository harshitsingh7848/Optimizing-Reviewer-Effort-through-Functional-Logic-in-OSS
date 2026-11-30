"""
RQ1 Full POC: PR Prioritization — Complete Experiment
=======================================================
Builds on the ground truth comparison and runs the complete POC with:

  1. Ground truth comparison (6 single GTs + 4 composite combinations)
     — fixed plot with readable labels

  2. Full feature set (11 features including real social network metrics)
     vs. structural-only (8 features) to show what social features add

  3. Cross-repo evaluation — train on 2 repos, test on the held-out repo
     (3 leave-one-repo-out folds) to check generalizability

  4. Feature importance for the best GT using all 11 features

  5. Ranked priority list — top PRs sorted by P(high effort)

Ground truths:
  GT1  total_comments           (single)
  GT2  review_rounds            (single)
  GT3  comment_word_count       (single)
  GT4  participant_count        (single)
  GT5  review_duration_hours    (single)
  GT6  GT1+GT2+GT3 composite    (multi)
  GT7  GT1+GT2 composite
  GT8  GT1+GT3 composite
  GT9  GT1+GT2+GT3+GT5 composite (all continuous signals)

Features:
  Structural (8): body_word_count, additions, deletions, files_changed,
                  commit_count, cyclomatic_delta_total, max_nesting_depth,
                  logic_density_total
  Social (3):     participant_count, comment_word_count, review_rounds
  Full (11):      all 8 + all 3  [NOTE: social features used as INPUT here,
                  not as labels — they are available from the enriched dataset]

Usage:
    python -m src.get_rq1_full_poc \\
        --dataset data/pr_dataset_multi_repo.json \\
        --out     results/rq1_full_poc_results.json \\
        --figdir  figures/rq1
"""

import argparse
import json
import os
from collections import defaultdict, Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score


# ---------------------------------------------------------------------------
# ground truth definitions
# ---------------------------------------------------------------------------

SINGLE_GTS = {
    "GT1_comments":    "total_comments",
    "GT2_rounds":      "review_rounds",
    "GT3_wordiness":   "comment_word_count",
    "GT4_participants":"participant_count",
    "GT5_duration":    "review_duration_hours",
}

COMPOSITE_GTS = {
    "GT6_c1+c2+c3":    ["total_comments", "review_rounds", "comment_word_count"],
    "GT7_c1+c2":       ["total_comments", "review_rounds"],
    "GT8_c1+c3":       ["total_comments", "comment_word_count"],
    "GT9_c1+c2+c3+c5": ["total_comments", "review_rounds", "comment_word_count",
                         "review_duration_hours"],
}

GT_SHORT_LABELS = {
    "GT1_comments":     "GT1\nComments",
    "GT2_rounds":       "GT2\nRounds",
    "GT3_wordiness":    "GT3\nWordiness",
    "GT4_participants": "GT4\nParticipants",
    "GT5_duration":     "GT5\nDuration",
    "GT6_c1+c2+c3":    "GT6\nC+R+W",
    "GT7_c1+c2":        "GT7\nC+R",
    "GT8_c1+c3":        "GT8\nC+W",
    "GT9_c1+c2+c3+c5":  "GT9\nC+R+W+D",
}

GT_FULL_LABELS = {
    "GT1_comments":     "GT1: Comment count",
    "GT2_rounds":       "GT2: Review rounds",
    "GT3_wordiness":    "GT3: Comment wordiness",
    "GT4_participants": "GT4: Participant count",
    "GT5_duration":     "GT5: PR duration (hrs)",
    "GT6_c1+c2+c3":    "GT6: Comments+Rounds+Wordiness",
    "GT7_c1+c2":        "GT7: Comments+Rounds",
    "GT8_c1+c3":        "GT8: Comments+Wordiness",
    "GT9_c1+c2+c3+c5":  "GT9: Comments+Rounds+Wordiness+Duration",
}

STRUCTURAL_FEATURES = [
    "body_word_count",
    "additions",
    "deletions",
    "files_changed",
    "commit_count",
    "cyclomatic_delta_total",
    "max_nesting_depth",
    "logic_density_total",
]

SOCIAL_FEATURES = [
    "participant_count",
    "comment_word_count",
    "review_rounds",
]

ALL_FEATURES = STRUCTURAL_FEATURES + SOCIAL_FEATURES


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def word_count(text):
    return len(text.split()) if text else 0


def binarize_per_project_median(records, field):
    repo_vals = defaultdict(list)
    for r in records:
        repo_vals[r["repo"]].append(r.get(field, 0))
    repo_median = {repo: np.median(vals) for repo, vals in repo_vals.items()}
    labels = [1 if r.get(field, 0) > repo_median[r["repo"]] else 0
              for r in records]
    return np.array(labels), repo_median


def build_composite_labels(records, fields):
    """Z-score normalise each field within repo, sum, binarize at per-repo median."""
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

    composites = []
    for r in records:
        score = sum(
            (r.get(f, 0) - repo_params[r["repo"]][f]["mean"])
            / repo_params[r["repo"]][f]["std"]
            for f in fields
        )
        composites.append(score)

    repo_comp = defaultdict(list)
    for r, s in zip(records, composites):
        repo_comp[r["repo"]].append(s)
    repo_med = {repo: np.median(vals) for repo, vals in repo_comp.items()}

    labels = [1 if s > repo_med[r["repo"]] else 0
              for r, s in zip(records, composites)]
    return np.array(labels)


def build_feature_matrix(records, feature_names):
    X = []
    for r in records:
        row = []
        for f in feature_names:
            if f == "body_word_count":
                row.append(word_count(r.get("body", "") or ""))
            else:
                row.append(r.get(f, 0) or 0)
        X.append(row)
    return np.array(X, dtype=float)


def get_labels(records, gt_name):
    if gt_name in SINGLE_GTS:
        labels, _ = binarize_per_project_median(records, SINGLE_GTS[gt_name])
    else:
        labels = build_composite_labels(records, COMPOSITE_GTS[gt_name])
    return labels


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def run_cv(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    f1s, aucs, accs = [], [], []
    for train_idx, test_idx in skf.split(X, y):
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X[train_idx], y[train_idx])
        preds = rf.predict(X[test_idx])
        proba = rf.predict_proba(X[test_idx])[:, 1]
        f1s.append(f1_score(y[test_idx], preds, pos_label=1, zero_division=0))
        aucs.append(roc_auc_score(y[test_idx], proba))
        accs.append(accuracy_score(y[test_idx], preds))
    return {
        "f1_mean":  round(float(np.mean(f1s)), 4),
        "f1_std":   round(float(np.std(f1s)),  4),
        "auc_mean": round(float(np.mean(aucs)), 4),
        "auc_std":  round(float(np.std(aucs)),  4),
        "acc_mean": round(float(np.mean(accs)), 4),
    }


def run_leave_one_repo_out(records, y, X, repos):
    """Train on 2 repos, test on the held-out repo. 3 folds."""
    unique_repos = list(set(repos))
    results = {}
    for test_repo in unique_repos:
        train_idx = [i for i, r in enumerate(repos) if r != test_repo]
        test_idx  = [i for i, r in enumerate(repos) if r == test_repo]
        if len(set(y[test_idx])) < 2:
            results[test_repo] = {"auc": None, "f1": None, "n_test": len(test_idx)}
            continue
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X[train_idx], y[train_idx])
        preds = rf.predict(X[test_idx])
        proba = rf.predict_proba(X[test_idx])[:, 1]
        results[test_repo] = {
            "auc":    round(float(roc_auc_score(y[test_idx], proba)), 4),
            "f1":     round(float(f1_score(y[test_idx], preds, pos_label=1, zero_division=0)), 4),
            "n_test": len(test_idx),
            "n_train": len(train_idx),
        }
    return results


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

def plot_gt_comparison(all_results, metric, ylabel, title, out_path):
    gt_names = list(all_results.keys())
    means    = [all_results[k][f"{metric}_mean"] for k in gt_names]
    stds     = [all_results[k][f"{metric}_std"]  for k in gt_names]
    labels   = [GT_SHORT_LABELS[k] for k in gt_names]

    best_idx = int(np.argmax(means))
    colors   = ["#2E5FA3" if i == best_idx else "#8FADD4" for i in range(len(gt_names))]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(gt_names)), means, yerr=stds, capsize=4,
                  color=colors, edgecolor="white", linewidth=0.5, width=0.6)

    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        ax.text(i, mean + std + 0.012, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=9,
                fontweight="bold" if i == best_idx else "normal")

    ax.set_xticks(range(len(gt_names)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.axhline(0.5, color="#E74C3C", linestyle="--", linewidth=1,
               label="Random baseline (0.5)")
    ax.legend(fontsize=9, loc="upper right")
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # annotate best
    ax.annotate("★ Best", xy=(best_idx, means[best_idx] + stds[best_idx] + 0.04),
                ha="center", fontsize=8, color="#2E5FA3")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_feature_importance(importances, feature_names, title, out_path):
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2E5FA3" if feature_names[i] in SOCIAL_FEATURES else "#8FADD4"
              for i in order]
    ax.barh([feature_names[i] for i in order],
            importances[order], color=colors)
    ax.set_xlabel("Mean Decrease in Impurity", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="y", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # legend
    from matplotlib.patches import Patch
    legend = [Patch(color="#2E5FA3", label="Social network features"),
              Patch(color="#8FADD4", label="Structural / code features")]
    ax.legend(handles=legend, fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_cross_repo(loro_results, title, out_path):
    repos = list(loro_results.keys())
    aucs  = [loro_results[r]["auc"] or 0 for r in repos]
    f1s   = [loro_results[r]["f1"]  or 0 for r in repos]
    short = [r.split("/")[1] for r in repos]

    x = np.arange(len(repos))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, aucs, w, label="AUC",      color="#2E5FA3")
    ax.bar(x + w/2, f1s,  w, label="F1 (high)", color="#8FADD4")

    for i, (a, f) in enumerate(zip(aucs, f1s)):
        ax.text(i - w/2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + w/2, f + 0.01, f"{f:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Test: {s}" for s in short], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.axhline(0.5, color="#E74C3C", linestyle="--", linewidth=0.8,
               label="Random baseline")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_structural_vs_social(struct_res, full_res, out_path):
    metrics  = ["AUC", "F1 (high)"]
    struct_v = [struct_res["auc_mean"], struct_res["f1_mean"]]
    full_v   = [full_res["auc_mean"],   full_res["f1_mean"]]
    struct_e = [struct_res["auc_std"],  struct_res["f1_std"]]
    full_e   = [full_res["auc_std"],    full_res["f1_std"]]

    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w/2, struct_v, w, yerr=struct_e, capsize=4,
           label="Structural only (8 features)", color="#8FADD4")
    ax.bar(x + w/2, full_v,   w, yerr=full_e,   capsize=4,
           label="Full (11 features, +social)",  color="#2E5FA3")

    for i, (s, f) in enumerate(zip(struct_v, full_v)):
        ax.text(i - w/2, s + 0.01, f"{s:.3f}", ha="center", fontsize=9)
        ax.text(i + w/2, f + 0.01, f"{f:.3f}", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score (5-fold CV)", fontsize=10)
    ax.set_title("Structural vs. Full Features (GT1: Comment Count)", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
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
    parser.add_argument("--out",     default="results/rq1_full_poc_results.json")
    parser.add_argument("--figdir",  default="figures/rq1")
    parser.add_argument("--folds",   type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.figdir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    with open(args.dataset) as f:
        records = json.load(f)
    print(f"  {len(records)} PRs")
    repo_counts = Counter(r["repo"] for r in records)
    for repo, n in repo_counts.items():
        print(f"    {repo}: {n}")

    repos = [r["repo"] for r in records]
    X_struct = build_feature_matrix(records, STRUCTURAL_FEATURES)
    X_full   = build_feature_matrix(records, ALL_FEATURES)

    # -----------------------------------------------------------------------
    # PART 1: ground truth comparison (9 GTs) using structural features
    # -----------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("PART 1: Ground Truth Comparison (structural features, 9 GTs)")
    print(f"{'='*65}")

    gt_results = {}
    label_info = {}

    all_gt_names = list(SINGLE_GTS.keys()) + list(COMPOSITE_GTS.keys())

    for gt_name in all_gt_names:
        y = get_labels(records, gt_name)
        n_high   = int(y.sum())
        n_low    = int((y == 0).sum())
        balance  = n_high / len(y)
        cv       = run_cv(X_struct, y, n_splits=args.folds)
        gt_results[gt_name] = cv
        label_info[gt_name] = {"n_high": n_high, "n_low": n_low,
                                "balance": round(balance, 3)}
        print(f"  {GT_FULL_LABELS[gt_name]:<40} "
              f"AUC={cv['auc_mean']:.3f}±{cv['auc_std']:.3f}  "
              f"F1={cv['f1_mean']:.3f}  bal={balance:.2f}")

    best_gt = max(gt_results, key=lambda k: gt_results[k]["auc_mean"])
    print(f"\n  ★ Best GT by AUC: {GT_FULL_LABELS[best_gt]}  "
          f"(AUC={gt_results[best_gt]['auc_mean']:.3f})")

    # -----------------------------------------------------------------------
    # PART 2: structural vs. full features
    # Use GT1 (comment count) as label — avoids leakage since comment_word_count
    # and review_rounds (in full feature set) are correlated with but distinct
    # from total_comments. For a clean comparison we use GT1 throughout Part 2+
    # -----------------------------------------------------------------------
    print(f"\n{'='*65}")
    print(f"PART 2: Structural vs. Full Features  (label: GT1 comment count)")
    print(f"{'='*65}")

    y_best    = get_labels(records, "GT1_comments")  # fixed label for clean comparison
    cv_struct = run_cv(X_struct, y_best, n_splits=args.folds)
    cv_full   = run_cv(X_full,   y_best, n_splits=args.folds)

    print(f"  Structural (8):  AUC={cv_struct['auc_mean']:.3f}  F1={cv_struct['f1_mean']:.3f}")
    print(f"  Full      (11):  AUC={cv_full['auc_mean']:.3f}  F1={cv_full['f1_mean']:.3f}")
    delta_auc = cv_full["auc_mean"] - cv_struct["auc_mean"]
    print(f"  Social features add: ΔAUC={delta_auc:+.3f}")

    # -----------------------------------------------------------------------
    # PART 3: cross-repo (leave-one-repo-out) on best GT, full features
    # -----------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("PART 3: Cross-Repo Evaluation (leave-one-repo-out)")
    print(f"{'='*65}")

    unique_repos = list(set(repos))
    if len(unique_repos) < 2:
        print(f"  Only 1 repo in dataset ({unique_repos[0]}) — skipping cross-repo eval.")
        print("  To run this: collect data from ≥2 repos with get_multi_repo_dataset.py")
        loro = {}
    else:
        loro = run_leave_one_repo_out(records, y_best, X_full, repos)
        for repo, stats in loro.items():
            print(f"  Train on others → Test on {repo.split('/')[1]:<25} "
                  f"AUC={stats['auc']}  F1={stats['f1']}  "
                  f"(n_test={stats['n_test']})")

    # -----------------------------------------------------------------------
    # PART 4: feature importance (full model, best GT)
    # -----------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("PART 4: Feature Importance (full model, best GT)")
    print(f"{'='*65}")

    rf_full = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_full.fit(X_full, y_best)
    importances = rf_full.feature_importances_

    for name, imp in sorted(zip(ALL_FEATURES, importances),
                            key=lambda x: x[1], reverse=True):
        tag = " ← social" if name in SOCIAL_FEATURES else ""
        print(f"  {name:<30} {imp:.4f}{tag}")

    # -----------------------------------------------------------------------
    # PART 5: ranked priority list (top 20)
    # -----------------------------------------------------------------------
    proba_full = rf_full.predict_proba(X_full)[:, 1]
    ranked_idx = np.argsort(proba_full)[::-1]
    ranked_list = [
        {
            "rank":           int(rank + 1),
            "pr_number":      records[i]["pr_number"],
            "repo":           records[i]["repo"],
            "title":          records[i]["title"],
            "total_comments": records[i]["total_comments"],
            "review_rounds":  records[i].get("review_rounds", 0),
            "effort_label":   int(y_best[i]),
            "priority_score": round(float(proba_full[i]), 4),
        }
        for rank, i in enumerate(ranked_idx[:20])
    ]

    print(f"\n  Top-5 highest priority PRs:")
    for pr in ranked_list[:5]:
        print(f"    #{pr['pr_number']} [{pr['repo'].split('/')[1]}] "
              f"score={pr['priority_score']}  comments={pr['total_comments']}  "
              f"title={pr['title'][:50]}")

    # -----------------------------------------------------------------------
    # plots
    # -----------------------------------------------------------------------
    print("\nGenerating figures ...")

    plot_gt_comparison(
        gt_results, "auc",
        "AUC (5-fold CV)",
        "RQ1: Ground Truth Comparison — AUC (9 definitions)",
        os.path.join(args.figdir, "rq1_gt_comparison_auc.png"),
    )
    plot_gt_comparison(
        gt_results, "f1",
        "F1 Score (high effort, 5-fold CV)",
        "RQ1: Ground Truth Comparison — F1 (9 definitions)",
        os.path.join(args.figdir, "rq1_gt_comparison_f1.png"),
    )
    plot_structural_vs_social(
        cv_struct, cv_full,
        os.path.join(args.figdir, "rq1_structural_vs_social.png"),
    )
    plot_feature_importance(
        importances, ALL_FEATURES,
        f"RQ1: Feature Importance — {GT_FULL_LABELS[best_gt]}",
        os.path.join(args.figdir, "rq1_feature_importance_full.png"),
    )
    if loro:
        plot_cross_repo(
            loro,
            "RQ1: Cross-Repo Generalization (leave-one-repo-out)",
            os.path.join(args.figdir, "rq1_cross_repo.png"),
        )

    # -----------------------------------------------------------------------
    # save
    # -----------------------------------------------------------------------
    output = {
        "experiment":   "RQ1 Full POC",
        "dataset":      args.dataset,
        "n_prs":        len(records),
        "repos":        dict(repo_counts),
        "best_gt":      best_gt,
        "best_gt_label": GT_FULL_LABELS[best_gt],
        "part1_gt_comparison": {
            k: {**gt_results[k], **label_info[k]} for k in gt_results
        },
        "part2_features": {
            "structural_8": cv_struct,
            "full_11":      cv_full,
            "delta_auc":    round(delta_auc, 4),
        },
        "part3_cross_repo": loro,
        "part4_feature_importance": {
            name: round(float(imp), 4)
            for name, imp in zip(ALL_FEATURES, importances)
        },
        "part5_top20_ranked": ranked_list,
    }

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved: {args.out}")
    print("Done.\n")


if __name__ == "__main__":
    main()
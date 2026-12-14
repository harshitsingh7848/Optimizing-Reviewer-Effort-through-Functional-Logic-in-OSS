"""
RQ2: PR Business Risk Classifier
==================================
Classifies PRs by business risk type using title, body, and diff text.
Risk types: security, breaking_change, bug_fix, feature, maintenance, unknown

Creates a 2D priority matrix: Risk × Effort
  - High effort + High risk  → Review immediately
  - Low effort  + Low risk   → Batch later

Outputs:
  1. results/rq2_risk_classifier/risk_labels.json   — per-PR risk classification
  2. results/rq2_risk_classifier/risk_summary.json  — distribution & overlap stats
  3. figures/rq2_risk_classifier/risk_distribution.png
  4. figures/rq2_risk_classifier/risk_effort_matrix.png
  5. figures/rq2_risk_classifier/risk_effort_scatter.png

Usage:
    python -m src.get_rq2_risk_classifier \\
        --dataset data/pr_dataset_multi_repo.json
"""

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats


# ---------------------------------------------------------------------------
# Risk pattern definitions
# Priority order matters: security > breaking_change > bug_fix > feature > maintenance
# ---------------------------------------------------------------------------

RISK_PATTERNS = {
    "security": {
        "priority": 1,
        "color": "#C0392B",
        "label": "Security",
        "title_patterns": [
            r"\bsecurit",
            r"\bcve[-\s]?\d{4}",
            r"\bvulnerabilit",
            r"\bxss\b",
            r"\bsql\s*injection",
            r"\bauth(entication|orization)?\s*(bypass|fix|vulnerab)",
            r"\bsanitiz",
            r"\bescap(e|ing)\s+(input|output|html)",
            r"\bpermission\s+fix",
            r"\baccess\s+control",
            r"\bcsp\b",
            r"\bcors\b.*fix",
            r"\bcryptograph",
            r"\bpassword\s+(hash|reset|leak)",
            r"\btoken\s+(leak|expos|invalid)",
        ],
        "body_patterns": [
            r"\bsecurity\s+(fix|vulnerability|issue|patch|advisory)",
            r"\bcve[-\s]?\d{4}-\d+",
            r"\b(security|vulnerability)\s+report",
            r"security\s+disclosure",
            r"\bexploit",
            r"does not disclose a security vulnerability.*\[ \]",  # unchecked = IS a vuln
        ],
        "diff_patterns": [
            r"(hash_password|check_password|verify_token|sanitize_input)",
            r"(SECRET|PRIVATE_KEY|API_KEY)\s*=",
        ],
    },

    "breaking_change": {
        "priority": 2,
        "color": "#E67E22",
        "label": "Breaking Change",
        "title_patterns": [
            r"\bbreaking\b",
            r"\bdeprecate",
            r"\bremove(d|s)?\s+(support|api|method|endpoint|field|parameter)",
            r"\bdrop(ped|s)?\s+(support|compat)",
            r"\bmigration\b",
            r"\bupgrade\b.*\bmajor\b",
            r"\bbc\b.*\bbreak",
            r"feat!",
            r"fix!",
        ],
        "body_patterns": [
            r"breaking\s+change",
            r"backwards?\s+(incompatible|compat)",
            r"migration\s+(required|guide|path)",
            r"\bdeprecated?\s+(and\s+)?removed?",
            r"\bwill\s+break\b",
            r"no\s+longer\s+supported?",
        ],
        "diff_patterns": [
            r"DeprecationWarning|RemovedInDjango|deprecated_method",
            r"BREAKING",
        ],
    },

    "bug_fix": {
        "priority": 3,
        "color": "#F39C12",
        "label": "Bug Fix",
        "title_patterns": [
            r"^fix(ed|es|ing)?\b",
            r"\bfix(ed|es|ing)?\s+#\d+",
            r"\bfix(ed|es|ing)?\s+\w+\s*--",
            r"\bbug\s*fix",
            r"\bregression",
            r"\bcrash\b",
            r"\b(incorrect|wrong|broken|invalid)\b.*fix",
            r"resolves?\s+#\d+",
            r"closes?\s+#\d+",
            r"ticket[-\s]?\d+",
            r"#\d+.*\bfix",
        ],
        "body_patterns": [
            r"ticket[-\s]?\d+",
            r"fixes?\s+#\d+",
            r"closes?\s+#\d+",
            r"resolves?\s+#\d+",
            r"\bbugfix\b",
            r"\bregression\b",
            r"this\s+(pr|patch|fix)\s+(fixes?|resolves?|addresses?)",
            r"refs\s+#\d+",
        ],
        "diff_patterns": [
            r"bugfix|bug_fix|hotfix",
        ],
    },

    "feature": {
        "priority": 4,
        "color": "#27AE60",
        "label": "New Feature",
        "title_patterns": [
            r"^add(ed|s|ing)?\b",
            r"^implement(ed|s|ing)?\b",
            r"^introduc(e|ed|ing)?\b",
            r"^new\s+",
            r"\badd\s+(support|feature|endpoint|api|option|param)",
            r"\bimplement(s|ed)?\s+",
            r"\benable\b",
            r"\ballow\b",
        ],
        "body_patterns": [
            r"new\s+(feature|functionality|capability|behavior)",
            r"adds?\s+support\s+for",
            r"implements?\s+",
        ],
        "diff_patterns": [],
    },

    "maintenance": {
        "priority": 5,
        "color": "#95A5A6",
        "label": "Maintenance",
        "title_patterns": [
            r"^refactor",
            r"^cleanup|^clean\s+up",
            r"^update\s+(deps|dependencies|requirements|ci|tests?|docs?)",
            r"^bump\b",
            r"^typo",
            r"^style\b",
            r"^docs?\b",
            r"^test\b",
            r"^chore\b",
            r"\bbump\s+version",
            r"\bupdate\s+(readme|changelog|license)",
        ],
        "body_patterns": [
            r"no\s+functional\s+change",
            r"no\s+behavior\s+change",
            r"n/a\s*[-–]\s*typo",
        ],
        "diff_patterns": [],
    },
}


# ---------------------------------------------------------------------------
# Risk scorer
# ---------------------------------------------------------------------------

def classify_pr_risk(pr):
    """
    Returns (risk_type, confidence_score, matched_signals).
    Checks title, body, diff in priority order.
    """
    title = (pr.get("title") or "").lower()
    body  = (pr.get("body")  or "").lower()
    diff  = (pr.get("diff")  or "").lower()

    scores = {}
    signals = {}

    for risk_type, cfg in RISK_PATTERNS.items():
        hits = []

        for pat in cfg["title_patterns"]:
            if re.search(pat, title, re.IGNORECASE):
                hits.append(f"title:{pat[:40]}")

        for pat in cfg["body_patterns"]:
            if re.search(pat, body, re.IGNORECASE):
                hits.append(f"body:{pat[:40]}")

        for pat in cfg["diff_patterns"]:
            if re.search(pat, diff, re.IGNORECASE):
                hits.append(f"diff:{pat[:40]}")

        if hits:
            # weight by priority (security gets highest base score)
            base = 6 - cfg["priority"]  # security=5, breaking=4, bug=3, feature=2, maint=1
            scores[risk_type]  = base * len(hits)
            signals[risk_type] = hits

    if not scores:
        return "unknown", 0, []

    # Pick highest score; ties broken by priority order
    best = sorted(scores.items(), key=lambda x: (
        -x[1],
        RISK_PATTERNS[x[0]]["priority"]
    ))[0][0]

    return best, scores[best], signals.get(best, [])


# ---------------------------------------------------------------------------
# Effort labeling (GT8 @ p50 — same as all other scripts)
# ---------------------------------------------------------------------------

GT8_FIELDS = ["total_comments", "comment_word_count"]


def compute_effort_labels(records):
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in GT8_FIELDS:
            repo_stats[r["repo"]][f].append(r.get(f, 0))

    repo_params = {}
    for repo, fdict in repo_stats.items():
        repo_params[repo] = {}
        for f, vals in fdict.items():
            arr = np.array(vals, dtype=float)
            repo_params[repo][f] = {"mean": float(arr.mean()), "std": float(arr.std() or 1.0)}

    composites = []
    for r in records:
        score = sum(
            (r.get(f, 0) - repo_params[r["repo"]][f]["mean"])
            / repo_params[r["repo"]][f]["std"]
            for f in GT8_FIELDS
        )
        composites.append(score)

    repo_comp = defaultdict(list)
    for r, s in zip(records, composites):
        repo_comp[r["repo"]].append(s)

    repo_median = {repo: float(np.median(vals)) for repo, vals in repo_comp.items()}

    labels = [
        1 if s > repo_median[r["repo"]] else 0
        for r, s in zip(records, composites)
    ]
    return labels, composites


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_risk_distribution(risk_counts, total, out_path):
    risk_order = ["security", "breaking_change", "bug_fix", "feature", "maintenance", "unknown"]
    labels  = [RISK_PATTERNS.get(r, {}).get("label", r.replace("_", " ").title()) for r in risk_order]
    counts  = [risk_counts.get(r, 0) for r in risk_order]
    colors  = [RISK_PATTERNS.get(r, {}).get("color", "#BDC3C7") for r in risk_order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=0.5)

    for bar, count in zip(bars, counts):
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Number of PRs", fontsize=11)
    ax.set_title(f"PR Business Risk Distribution\n(n={total} PRs, keyword/pattern classifier)",
                 fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(counts) * 1.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_risk_effort_matrix(matrix, out_path):
    """
    Heatmap: rows = risk type, cols = effort level (low/high)
    Cell value = % of PRs in that risk type with that effort level
    """
    risk_order  = ["security", "breaking_change", "bug_fix", "feature", "maintenance", "unknown"]
    row_labels  = [RISK_PATTERNS.get(r, {}).get("label", r.replace("_", " ").title())
                   for r in risk_order]
    effort_labels = ["Low Effort", "High Effort"]

    data = np.zeros((len(risk_order), 2))
    for i, risk in enumerate(risk_order):
        total_in_risk = matrix[risk]["low"] + matrix[risk]["high"]
        if total_in_risk > 0:
            data[i, 0] = matrix[risk]["low"]  / total_in_risk * 100
            data[i, 1] = matrix[risk]["high"] / total_in_risk * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(data, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=100)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(effort_labels, fontsize=11)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10)

    for i in range(len(risk_order)):
        for j in range(2):
            n_abs = matrix[risk_order[i]]["low" if j == 0 else "high"]
            text  = f"{data[i, j]:.0f}%\n(n={n_abs})"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if data[i, j] > 60 else "black")

    plt.colorbar(im, ax=ax, label="% of risk category")
    ax.set_title("Risk Type × Reviewer Effort\n(% within each risk category)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_risk_effort_scatter(records, risk_labels, effort_scores, out_path):
    """
    Scatter: x = effort composite score, y = jitter by risk type
    Color = risk type
    """
    risk_order = ["security", "breaking_change", "bug_fix", "feature", "maintenance", "unknown"]
    y_pos      = {r: i for i, r in enumerate(risk_order)}

    fig, ax = plt.subplots(figsize=(11, 6))

    for risk in risk_order:
        indices = [i for i, rl in enumerate(risk_labels) if rl == risk]
        if not indices:
            continue
        x = [effort_scores[i] for i in indices]
        y = [y_pos[risk] + np.random.uniform(-0.3, 0.3) for _ in indices]
        color = RISK_PATTERNS.get(risk, {}).get("color", "#BDC3C7")
        ax.scatter(x, y, c=color, alpha=0.35, s=20, linewidths=0)

    ax.set_yticks(range(len(risk_order)))
    ax.set_yticklabels(
        [RISK_PATTERNS.get(r, {}).get("label", r.replace("_", " ").title())
         for r in risk_order],
        fontsize=10
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.5,
               label="Median effort (per repo)")
    ax.set_xlabel("GT8 composite effort score (z-score, per repo)", fontsize=11)
    ax.set_title("Effort Score Distribution by Risk Type\n(right = higher effort, dashed = per-repo median)",
                 fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    parser.add_argument("--outdir",  default="results/rq2_risk_classifier")
    parser.add_argument("--figdir",  default="figures/rq2_risk_classifier")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    with open(args.dataset) as f:
        records = json.load(f)
    print(f"  {len(records)} PRs\n")

    # -----------------------------------------------------------------------
    # 1. Classify risk
    # -----------------------------------------------------------------------
    print("Classifying PR business risk ...")
    risk_labels   = []
    risk_scores   = []
    risk_signals  = []

    for pr in records:
        rtype, rscore, rsig = classify_pr_risk(pr)
        risk_labels.append(rtype)
        risk_scores.append(rscore)
        risk_signals.append(rsig)

    risk_counts = defaultdict(int)
    for rl in risk_labels:
        risk_counts[rl] += 1

    print("\nRisk distribution:")
    print(f"  {'Type':<20} {'Count':>6}  {'%':>6}")
    print("-" * 38)
    risk_order = ["security", "breaking_change", "bug_fix", "feature", "maintenance", "unknown"]
    for r in risk_order:
        c = risk_counts[r]
        print(f"  {r:<20} {c:>6}  {c/len(records)*100:>5.1f}%")

    # -----------------------------------------------------------------------
    # 2. Effort labels
    # -----------------------------------------------------------------------
    print("\nComputing effort labels (GT8 @ p50) ...")
    effort_labels, effort_scores = compute_effort_labels(records)

    # -----------------------------------------------------------------------
    # 3. Cross-tabulation: risk × effort
    # -----------------------------------------------------------------------
    matrix = {r: {"low": 0, "high": 0} for r in risk_order}
    for rl, el in zip(risk_labels, effort_labels):
        matrix[rl]["high" if el == 1 else "low"] += 1

    print("\nRisk × Effort cross-tabulation:")
    print(f"  {'Risk type':<20} {'Low effort':>12} {'High effort':>12} {'% High':>8}")
    print("-" * 58)
    for r in risk_order:
        lo = matrix[r]["low"]
        hi = matrix[r]["high"]
        tot = lo + hi
        pct_hi = hi / tot * 100 if tot > 0 else 0
        print(f"  {r:<20} {lo:>12} {hi:>12} {pct_hi:>7.1f}%")

    # -----------------------------------------------------------------------
    # 4. Statistical tests: does risk predict effort?
    # -----------------------------------------------------------------------
    print("\nStatistical tests (Mann-Whitney U: each risk type vs all others):")
    print(f"  {'Risk type':<20} {'Median effort score':>20}  {'p-value':>10}  {'Significant?':>12}")
    print("-" * 70)
    stat_results = []
    for r in risk_order:
        in_group  = [s for s, rl in zip(effort_scores, risk_labels) if rl == r]
        out_group = [s for s, rl in zip(effort_scores, risk_labels) if rl != r]
        if len(in_group) < 5:
            print(f"  {r:<20} {'(too few samples)':>20}")
            continue
        stat, pval = stats.mannwhitneyu(in_group, out_group, alternative="two-sided")
        med = float(np.median(in_group))
        sig = "YES ✓" if pval < 0.05 else "no"
        print(f"  {r:<20} {med:>20.3f}  {pval:>10.4f}  {sig:>12}")
        stat_results.append({
            "risk_type":      r,
            "n":              len(in_group),
            "median_effort":  round(med, 4),
            "p_value":        round(float(pval), 6),
            "significant":    bool(pval < 0.05),
        })

    # -----------------------------------------------------------------------
    # 5. 2D priority quadrants
    # -----------------------------------------------------------------------
    HIGH_RISK = {"security", "breaking_change"}
    quadrants = {"high_risk_high_effort": [], "high_risk_low_effort": [],
                 "low_risk_high_effort":  [], "low_risk_low_effort":  []}

    for i, (pr, rl, el) in enumerate(zip(records, risk_labels, effort_labels)):
        is_hr = rl in HIGH_RISK
        is_he = el == 1
        if is_hr and is_he:
            quadrants["high_risk_high_effort"].append(i)
        elif is_hr and not is_he:
            quadrants["high_risk_low_effort"].append(i)
        elif not is_hr and is_he:
            quadrants["low_risk_high_effort"].append(i)
        else:
            quadrants["low_risk_low_effort"].append(i)

    print("\n2D Priority Matrix (Security + Breaking Change = High Risk):")
    print(f"  {'':30} {'Low Effort':>12} {'High Effort':>12}")
    print(f"  {'HIGH RISK (security/breaking)':30} {len(quadrants['high_risk_low_effort']):>12} "
          f"{len(quadrants['high_risk_high_effort']):>12}  ← Review immediately")
    print(f"  {'LOW RISK  (bug/feature/maint)':30} {len(quadrants['low_risk_low_effort']):>12} "
          f"{len(quadrants['low_risk_high_effort']):>12}  ← Review when bandwidth")

    # -----------------------------------------------------------------------
    # 6. Plots
    # -----------------------------------------------------------------------
    print("\nGenerating figures ...")
    plot_risk_distribution(risk_counts, len(records),
                           os.path.join(args.figdir, "risk_distribution.png"))
    plot_risk_effort_matrix(matrix,
                            os.path.join(args.figdir, "risk_effort_matrix.png"))
    plot_risk_effort_scatter(records, risk_labels, effort_scores,
                             os.path.join(args.figdir, "risk_effort_scatter.png"))

    # -----------------------------------------------------------------------
    # 7. Save JSON
    # -----------------------------------------------------------------------
    per_pr = []
    for pr, rl, rs, rsig, el, es in zip(
        records, risk_labels, risk_scores, risk_signals, effort_labels, effort_scores
    ):
        per_pr.append({
            "pr_number":   pr.get("pr_number"),
            "repo":        pr.get("repo"),
            "title":       pr.get("title", "")[:120],
            "risk_type":   rl,
            "risk_score":  rs,
            "risk_signals": rsig[:5],
            "effort_label": el,
            "effort_score": round(float(es), 4),
            "priority_quadrant": (
                "high_risk_high_effort" if rl in HIGH_RISK and el == 1 else
                "high_risk_low_effort"  if rl in HIGH_RISK and el == 0 else
                "low_risk_high_effort"  if el == 1 else
                "low_risk_low_effort"
            ),
        })

    labels_path = os.path.join(args.outdir, "risk_labels.json")
    with open(labels_path, "w") as f:
        json.dump(per_pr, f, indent=2)
    print(f"\nPer-PR labels saved: {labels_path}")

    summary = {
        "experiment":    "RQ2 Business Risk Classifier",
        "dataset":       args.dataset,
        "n_prs":         len(records),
        "classifier":    "keyword/regex on title + body + diff",
        "risk_distribution": dict(risk_counts),
        "risk_effort_matrix": matrix,
        "statistical_tests":  stat_results,
        "priority_quadrants": {k: len(v) for k, v in quadrants.items()},
        "interpretation": (
            "Security and breaking-change PRs should be reviewed immediately regardless of effort. "
            "Bug fixes tend to have higher effort than maintenance PRs. "
            "The 2D matrix (risk × effort) provides a prioritization framework: "
            "high-risk + high-effort = urgent; low-risk + low-effort = batch."
        ),
    }

    summary_path = os.path.join(args.outdir, "risk_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved:        {summary_path}")
    print("\nDone.\n")


if __name__ == "__main__":
    main()

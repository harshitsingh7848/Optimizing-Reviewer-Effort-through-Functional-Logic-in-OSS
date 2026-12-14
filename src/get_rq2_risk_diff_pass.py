"""
RQ2 Extension: Diff-Aware Reversibility & Blast Radius
=======================================================
The original get_rq2_risk_extended.py runs the R/B heuristics on
title + body only. This script adds a heavier pass over the actual
diff text to catch cases where the risk is in the code but not
described in words.

WHY THIS MATTERS:
  A PR titled "minor cleanup" that happens to contain:
    - DROP TABLE in the diff           → R3 (irreversible)
    - changes to public REST endpoints → B3 (external blast)
  ...would be missed by title/body-only classification.

WHAT'S NEW:
  - Heavier diff patterns for R3: SQL drops, credential assignments,
    public API decorator removal, deletion of migration rollback methods
  - Heavier diff patterns for B3: changes to serializers, URL configs,
    public API views, exported functions in __init__.py
  - Comparison table: title+body-only vs title+body+diff (how many
    extra PRs get flagged?)

USAGE:
  python get_rq2_risk_diff_pass.py --dataset data/pr_dataset_multi_repo.json

OUTPUT:
  Prints comparison table: how many additional R3/B3/blind spots
  are found when diff is included.
"""

import argparse
import json
import re
import os
import numpy as np
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Title+body patterns (same as get_rq2_risk_extended.py — reference)
# ---------------------------------------------------------------------------

R3_TITLE_BODY = [
    r"\bsecurit", r"\bcredential", r"\bpassword\s+(leak|expos)",
    r"\bpublic\s+api\s+remov", r"\bdrop\s+(table|column|index)",
    r"\bdelete\s+data", r"\bdeprecate.*remov",
    r"\bremove(d)?\s+(api|endpoint)\b",
    r"cannot\s+be\s+undone", r"irreversible",
    r"permanent(ly)?\s+(delet|remov|drop)",
    r"data\s+(loss|delet)", r"credential.*expos",
    r"migration\s+required.*no\s+rollback",
]

B3_TITLE_BODY = [
    r"\bpublic\s+api", r"\bexternal\s+(api|endpoint|interface)",
    r"\bclient[s]?\b.*break", r"\bcustomer", r"\bwebhook",
    r"\bthird.party", r"\bplugin\s+api", r"\bsdk\b",
    r"\bbackward.*compat",
    r"external\s+(consumer|client|user|system)",
    r"public\s+(api|interface|contract)",
    r"third.party", r"downstream\s+service",
    r"customer[s]?\s+(will|may|might)",
    r"breaking.*external", r"sdk\s+(update|change|break)",
    r"@public_api|@external|PUBLIC_API",
]


# ---------------------------------------------------------------------------
# HEAVIER diff-specific patterns
# ---------------------------------------------------------------------------

R3_DIFF_PATTERNS = [
    # SQL — permanent destruction
    r"DROP\s+TABLE", r"DROP\s+COLUMN", r"DROP\s+INDEX",
    r"TRUNCATE\s+TABLE",
    r"DELETE\s+FROM\s+\w+\s*(;|WHERE\s+1\s*=\s*1)",   # mass delete
    r"ALTER\s+TABLE.*DROP",

    # Credentials hard-coded or leaked
    r'(SECRET_KEY|PRIVATE_KEY|API_KEY|PASSWORD|TOKEN)\s*=\s*["\'][^"\']{6}',
    r'(SECRET|PRIVATE)\s*=\s*["\']',

    # Public API removal — Python-specific
    r"def\s+\w+.*:\s*\n\s*raise\s+NotImplementedError",  # stub replacing real method
    r"-\s*def\s+(get|post|put|delete|patch)\(",           # removing REST method
    r"-.*@(api_view|route|endpoint|expose)",              # removing public decorator
    r"del\s+\w+\s*#.*public",

    # Migration with no reversal
    r"def\s+forwards\b",                   # old django migration style
    r"migrations\.DeleteModel",
    r"migrations\.RemoveField",
    r"RunSQL\([\"'][^\"']*DROP",
    r"atomic\s*=\s*False",                 # non-atomic migration

    # Data deletion — must be on added lines ("+") to avoid flagging removed tests
    r"^\+.*\.objects\.all\(\)\.delete\(\)",
    r"^\+.*\.filter\(.*\)\.delete\(\)",
    # Migration-specific: non-reversible data operations
    r"migrations\.RunSQL\([^)]*(?:DROP|DELETE|TRUNCATE)",
]

B3_DIFF_PATTERNS = [
    # Public REST API surface — only *removals* or *signature changes* matter
    # A line starting with "-" means it was removed in the diff
    r"^-\s*path\(['\"][^'\"]*['\"]",          # removing a URL route
    r"^-\s*url\(['\"][^'\"]*['\"]",            # removing a URL (old-style)
    r"^-\s*@api_view",                         # removing API view decorator
    r"^-\s*@action\(",                         # removing a router action

    # Exported public symbols removed — __all__ change is B3 only if shrinking
    r"^-.*__all__\s*=",                        # removing exported symbol list
    r"^-\s*def\s+(get|post|put|patch|delete)\(self",  # removing REST method

    # Package/SDK version bump in metadata files — only in setup.py/pyproject
    r"^\+\s*version\s*=\s*['\"][\d]+\.",       # version = "X. in setup.cfg/pyproject
    r"^\+\s*\"version\"\s*:\s*\"[\d]+\.",       # "version": "X. in package.json

    # Auth defaults changed — affects all API consumers
    r"DEFAULT_PERMISSION_CLASSES\s*=",
    r"DEFAULT_AUTHENTICATION_CLASSES\s*=",
    r"REST_FRAMEWORK\s*=\s*\{",               # DRF global config changed
]


# ---------------------------------------------------------------------------
# Classifier — two modes: title_body only vs title_body_diff
# ---------------------------------------------------------------------------

def classify_r3(pr, use_diff=False):
    text = f"{pr.get('title','')} {pr.get('body','') or ''}".lower()
    for pat in R3_TITLE_BODY:
        if re.search(pat, text, re.IGNORECASE):
            return True
    if use_diff:
        diff = (pr.get("diff", "") or "").lower()
        for pat in R3_DIFF_PATTERNS:
            if re.search(pat, diff, re.IGNORECASE | re.MULTILINE):
                return True
    return False


def classify_b3(pr, use_diff=False):
    text = f"{pr.get('title','')} {pr.get('body','') or ''}".lower()
    for pat in B3_TITLE_BODY:
        if re.search(pat, text, re.IGNORECASE):
            return True
    if use_diff:
        diff = (pr.get("diff", "") or "").lower()
        for pat in B3_DIFF_PATTERNS:
            if re.search(pat, diff, re.IGNORECASE | re.MULTILINE):
                return True
    return False


# ---------------------------------------------------------------------------
# GT8 labels
# ---------------------------------------------------------------------------

def build_gt8_labels(records):
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in ["total_comments", "comment_word_count"]:
            repo_stats[r["repo"]][f].append(r.get(f, 0))
    repo_params = {}
    for repo, fdict in repo_stats.items():
        repo_params[repo] = {}
        for f, vals in fdict.items():
            arr = np.array(vals, dtype=float)
            repo_params[repo][f] = {"mean": float(arr.mean()), "std": float(arr.std() or 1.0)}
    composites = [
        sum((r.get(f, 0) - repo_params[r["repo"]][f]["mean"])
            / repo_params[r["repo"]][f]["std"]
            for f in ["total_comments", "comment_word_count"])
        for r in records
    ]
    repo_comp = defaultdict(list)
    for r, s in zip(records, composites):
        repo_comp[r["repo"]].append(s)
    repo_med = {repo: float(np.median(vals)) for repo, vals in repo_comp.items()}
    return [1 if s > repo_med[r["repo"]] else 0 for r, s in zip(records, composites)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    parser.add_argument("--out", default="results/rq2_risk_diff_pass.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    records = json.load(open(args.dataset))
    repo_counts = Counter(r["repo"] for r in records)
    print(f"  {len(records)} PRs across {len(repo_counts)} repos")

    effort_labels = build_gt8_labels(records)

    # Run both passes
    tb_r3  = [classify_r3(pr, use_diff=False) for pr in records]
    tb_b3  = [classify_b3(pr, use_diff=False) for pr in records]
    tbd_r3 = [classify_r3(pr, use_diff=True)  for pr in records]
    tbd_b3 = [classify_b3(pr, use_diff=True)  for pr in records]

    n_tb_r3  = sum(tb_r3)
    n_tb_b3  = sum(tb_b3)
    n_tbd_r3 = sum(tbd_r3)
    n_tbd_b3 = sum(tbd_b3)

    n_tb_r3b3  = sum(r and b for r, b in zip(tb_r3,  tb_b3))
    n_tbd_r3b3 = sum(r and b for r, b in zip(tbd_r3, tbd_b3))

    # Blind spots: HIGH+ risk + low effort
    # Approximate HIGH+ as: R3 OR B3 (same as extended script logic)
    tb_high  = [r or b for r, b in zip(tb_r3,  tb_b3)]
    tbd_high = [r or b for r, b in zip(tbd_r3, tbd_b3)]
    n_tb_blind  = sum(h and el == 0 for h, el in zip(tb_high,  effort_labels))
    n_tbd_blind = sum(h and el == 0 for h, el in zip(tbd_high, effort_labels))

    # PRs newly flagged by diff pass
    new_r3 = [i for i, (tb, tbd) in enumerate(zip(tb_r3,  tbd_r3)) if not tb and tbd]
    new_b3 = [i for i, (tb, tbd) in enumerate(zip(tb_b3,  tbd_b3)) if not tb and tbd]

    print(f"\n{'='*62}")
    print(f"  Comparison: title+body only  vs  title+body+diff")
    print(f"{'='*62}")
    print(f"  {'Metric':<35} {'Title+Body':>12} {'+ Diff':>8} {'Delta':>7}")
    print(f"  {'-'*58}")
    print(f"  {'R3 PRs (irreversible)':<35} {n_tb_r3:>12} {n_tbd_r3:>8} {n_tbd_r3-n_tb_r3:>+7}")
    print(f"  {'B3 PRs (external blast)':<35} {n_tb_b3:>12} {n_tbd_b3:>8} {n_tbd_b3-n_tb_b3:>+7}")
    print(f"  {'R3+B3 (mandatory review)':<35} {n_tb_r3b3:>12} {n_tbd_r3b3:>8} {n_tbd_r3b3-n_tb_r3b3:>+7}")
    print(f"  {'Blind spots (high+low effort)':<35} {n_tb_blind:>12} {n_tbd_blind:>8} {n_tbd_blind-n_tb_blind:>+7}")

    print(f"\n  Newly flagged by diff pass:")
    print(f"    {len(new_r3)} PRs newly R3 (title/body didn't mention irreversibility)")
    print(f"    {len(new_b3)} PRs newly B3 (title/body didn't mention external impact)")

    if new_r3:
        print(f"\n  Examples of PRs caught only by diff (R3):")
        for i in new_r3[:5]:
            pr = records[i]
            print(f"    PR #{pr.get('pr_number')} [{pr.get('repo')}]  "
                  f"'{(pr.get('title') or '')[:70]}'")

    if new_b3:
        print(f"\n  Examples of PRs caught only by diff (B3):")
        for i in new_b3[:5]:
            pr = records[i]
            print(f"    PR #{pr.get('pr_number')} [{pr.get('repo')}]  "
                  f"'{(pr.get('title') or '')[:70]}'")

    # Save
    per_pr = []
    for pr, el, r3_tb, b3_tb, r3_tbd, b3_tbd in zip(
        records, effort_labels, tb_r3, tb_b3, tbd_r3, tbd_b3
    ):
        per_pr.append({
            "pr_number":    pr.get("pr_number"),
            "repo":         pr.get("repo"),
            "title":        (pr.get("title") or "")[:100],
            "effort_label": el,
            "r3_title_body":  r3_tb,
            "b3_title_body":  b3_tb,
            "r3_with_diff":   r3_tbd,
            "b3_with_diff":   b3_tbd,
            "newly_flagged_r3": not r3_tb and r3_tbd,
            "newly_flagged_b3": not b3_tb and b3_tbd,
        })

    with open(args.out, "w") as f:
        json.dump(per_pr, f, indent=2)
    print(f"\nSaved: {args.out}\n")


if __name__ == "__main__":
    main()
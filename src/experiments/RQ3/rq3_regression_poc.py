"""
RQ3 POC: do our measures predict which PRs later introduce a regression?
=======================================================================
Outcome label (an SZZ-style bug-introducing label, made by Django's maintainers):
Django fix commits usually say "Regression in <commit id>." naming the commit that
introduced the bug. A PR is labeled regression_introducing = 1 when its commit on
main is named this way by any later commit (up to the clone's latest commit).

Steps:
  1. Read the history of main from a local Django clone (a blob-less clone is
     enough: only commit messages are read).
  2. Map each Django PR in the RQ1 dataset to its commit on main by exact title
     match (Django PR titles are the commit subjects); unmatched PRs are left out.
  3. Label regression_introducing as above.
  4. Compare predictors with AUC and a 95% bootstrap interval (1,000 resamples):
       actual review effort (GT8 composite), predicted effort (out-of-fold
       probability of the RQ1 structural Random Forest, trained on all 2,468 PRs),
       lines changed, files changed, commit count, complexity delta, and the
       v2 risk flag (R3 or B3).
     Also reported for PRs merged at least 6 months before the last commit, so
     every PR had time for a regression to be found.

Usage:
  python src/experiments/RQ3/rq3_regression_poc.py --django-repo ..\\django
(run "git fetch origin main" in the Django clone first to get the latest history)
Writes results/rq3_regression_poc.json.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "clean", os.path.join(HERE, "..", "RQ1", "run_rq1_clean_evaluation.py"))
clean = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean)


def git_log(repo, since):
    out = subprocess.run(["git", "log", "origin/main", f"--since={since}", "--format=%H%x1f%cI%x1f%B%x1e"],
                         cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    commits = []
    for c in out.split("\x1e"):
        if "\x1f" in c:
            h, date, body = c.strip().split("\x1f", 2)
            commits.append((h, date, body))
    return commits


def boot_auc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return round(float(roc_auc_score(y, s)), 3), round(float(np.percentile(vals, 2.5)), 3), \
        round(float(np.percentile(vals, 97.5)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--django-repo", required=True)
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo_ts.json")
    ap.add_argument("--risk", default="results/rq2_risk_v2.json")
    ap.add_argument("--out", default="results/rq3_regression_poc.json")
    ap.add_argument("--since", default="2021-01-01")
    args = ap.parse_args()

    commits = git_log(args.django_repo, args.since)
    last = max(datetime.fromisoformat(d) for _, d, _ in commits)
    subj = {}
    for h, d, body in commits:
        subj.setdefault(body.splitlines()[0].strip() if body else "", (h, d))
    sources = {s for _, _, body in commits for s in re.findall(r"[Rr]egression in ([0-9a-f]{7,40})", body)}
    fixes = sum(1 for _, _, body in commits if re.search(r"[Rr]egression in [0-9a-f]{7,40}", body))
    print(f"{len(commits)} commits on main since {args.since} (latest {last.date()}); "
          f"{fixes} fix commits name a regression source")

    recs = json.load(open(args.dataset, encoding="utf-8"))
    # predicted effort: out-of-fold RQ1 structural model on all PRs
    y_eff = clean.gt_labels(recs, clean.GTS["GT8 C+W"])
    X = clean.feats(recs, clean.STRUCTURAL)
    strata = [f"{r['repo']}_{l}" for r, l in zip(recs, y_eff)]
    pred = np.zeros(len(recs))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=clean.SEED).split(X, strata):
        pred[te] = clean.rf().fit(X[tr], y_eff[tr]).predict_proba(X[te])[:, 1]
    # actual effort composite (GT8 before the median split), per repo z-scores
    comp = {}
    for rp in {r["repo"] for r in recs}:
        sub = [r for r in recs if r["repo"] == rp]
        st = {f: (np.mean([s.get(f, 0) or 0 for s in sub]), np.std([s.get(f, 0) or 0 for s in sub]) or 1)
              for f in ["total_comments", "comment_word_count"]}
        for r in sub:
            comp[(rp, r["pr_number"])] = sum(((r.get(f, 0) or 0) - st[f][0]) / st[f][1] for f in st)
    risk = {}
    if os.path.exists(args.risk):
        for x in json.load(open(args.risk, encoding="utf-8"))["per_pr"]:
            risk[(x["repo"], x["pr_number"])] = int(bool(x["r3"] or x["b3"]))

    rows = []
    for r, p in zip(recs, pred):
        if r["repo"] != "django/django":
            continue
        hit = subj.get((r.get("title") or "").strip())
        if not hit:
            continue
        h, d = hit
        bad = int(any(h.startswith(s) for s in sources))
        rows.append(dict(pr_number=r["pr_number"], commit=h, merged=d, regression_introducing=bad,
                         actual_effort=comp[(r["repo"], r["pr_number"])], predicted_effort=float(p),
                         lines_changed=(r.get("additions") or 0) + (r.get("deletions") or 0),
                         files_changed=r.get("files_changed") or 0, commit_count=r.get("commit_count") or 0,
                         complexity_delta=r.get("cyclomatic_delta_total") or 0,
                         risk_flag=risk.get((r["repo"], r["pr_number"]), 0)))
    print(f"{len(rows)} of {sum(r['repo'] == 'django/django' for r in recs)} Django PRs matched to a commit; "
          f"{sum(x['regression_introducing'] for x in rows)} later named as a regression source")

    preds = ["actual_effort", "predicted_effort", "lines_changed", "files_changed", "commit_count",
             "complexity_delta", "risk_flag"]
    cutoff = last - timedelta(days=183)
    subsets = {"all matched PRs": rows,
               "merged 6+ months before latest commit": [x for x in rows if datetime.fromisoformat(x["merged"]) <= cutoff]}
    out = dict(n_commits=len(commits), n_fix_commits=fixes, latest_commit=str(last.date()), results={})
    for name, sub in subsets.items():
        y = [x["regression_introducing"] for x in sub]
        print(f"\n{name}: {len(sub)} PRs, {sum(y)} regression-introducing")
        print(f"  {'predictor':<20}{'AUC':>7}{'95% CI':>18}")
        res = {}
        for f in preds:
            s = [x[f] for x in sub]
            if sum(y) < 3 or len(set(s)) < 2:
                print(f"  {f:<20}{'n/a':>7}")
                continue
            a, lo, hi = boot_auc(y, s)
            res[f] = dict(auc=a, ci=[lo, hi])
            print(f"  {f:<20}{a:>7.3f}   [{lo:.3f}, {hi:.3f}]")
        # review effort of regression PRs vs others
        eff_bad = [x["actual_effort"] for x in sub if x["regression_introducing"]]
        eff_ok = [x["actual_effort"] for x in sub if not x["regression_introducing"]]
        res["median_actual_effort"] = dict(regression=float(np.median(eff_bad)) if eff_bad else None,
                                           other=float(np.median(eff_ok)) if eff_ok else None)
        out["results"][name] = dict(n=len(sub), positives=sum(y), predictors=res)
    out["per_pr"] = rows
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

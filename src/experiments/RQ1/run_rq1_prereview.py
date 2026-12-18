"""
RQ1 Task 29: does effort prediction hold with pre-review features?
==================================================================
Compares the RQ1 structural model with size features taken at merge (as in all
earlier RQ1 results) against the same model with size features taken at the
first review (from collect_prereview_features.py). Same protocol as
run_rq1_clean_evaluation.py: GT8 label, Random Forest, repeated stratified 5x5 CV
(stratified by repo and label), Nadeau-Bengio corrected t-test.

Replaced with pre-review values: commit_count, additions, deletions, files_changed.
Not replaced (still at merge, a remaining limitation): the three code metrics.

Usage:
  python src/experiments/RQ1/run_rq1_prereview.py \
      --dataset data/pr_dataset_multi_repo_ts.json --pre data/prereview_features.jsonl
"""
import argparse
import importlib.util
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("clean", os.path.join(HERE, "run_rq1_clean_evaluation.py"))
clean = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean)

PRE_MAP = {"commit_count": "commits_pre", "additions": "additions_pre",
           "deletions": "deletions_pre", "files_changed": "files_changed_pre"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo_ts.json")
    ap.add_argument("--pre", default="data/prereview_features.jsonl")
    ap.add_argument("--out", default="results/rq1_prereview.json")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    recs = json.load(open(args.dataset, encoding="utf-8"))
    pre = {}
    for l in open(args.pre, encoding="utf-8"):
        d = json.loads(l)
        if d.get("status") == "ok" and d.get("additions_pre") is not None:
            pre[(d["repo"], d["pr_number"])] = d
    y_all = clean.gt_labels(recs, clean.GTS["GT8 C+W"])   # label on the full dataset, as before
    keep = [i for i, r in enumerate(recs) if (r["repo"], r["pr_number"]) in pre]
    recs = [recs[i] for i in keep]
    y = y_all[keep]
    P = [pre[(r["repo"], r["pr_number"])] for r in recs]
    print(f"{len(recs)} PRs with pre-review features "
          f"(no review {sum(p['no_review'] for p in P)}, history rewritten {sum(p['history_rewritten'] for p in P)})")

    # how much the size features changed during review
    changed = {f: float(np.mean([(r.get(f) or 0) != (p.get(PRE_MAP[f]) or 0) for r, p in zip(recs, P)]))
               for f in PRE_MAP}
    print("share of PRs whose value changed after the first review:",
          {k: round(v, 3) for k, v in changed.items()})

    pre_recs = []
    for r, p in zip(recs, P):
        q = dict(r)
        for f, g in PRE_MAP.items():
            q[f] = p.get(g) or 0
        pre_recs.append(q)

    X = {"Structural (8), at merge": clean.feats(recs, clean.STRUCTURAL),
         "Structural (8), size features at first review": clean.feats(pre_recs, clean.STRUCTURAL),
         "Size only (3), at merge": clean.feats(recs, clean.SIZE_ONLY),
         "Size only (3), at first review": clean.feats(pre_recs, clean.SIZE_ONLY)}
    lc = {"Lines changed, at merge": X["Size only (3), at merge"][:, 0] + X["Size only (3), at merge"][:, 1],
          "Lines changed, at first review": X["Size only (3), at first review"][:, 0]
          + X["Size only (3), at first review"][:, 1]}

    repos = [r["repo"] for r in recs]
    rid = {r: i for i, r in enumerate(sorted(set(repos)))}
    strata = np.array([rid[r] * 2 + l for r, l in zip(repos, y)])
    cv = RepeatedStratifiedKFold(n_splits=args.splits, n_repeats=args.repeats, random_state=clean.SEED)
    auc = defaultdict(list)
    n_tr = n_te = 0
    for fold, (tr, te) in enumerate(cv.split(X["Structural (8), at merge"], strata), 1):
        print(f"  fold {fold}/{args.splits * args.repeats}", end="\r")
        n_tr, n_te = len(tr), len(te)
        for name, M in X.items():
            m = clean.rf().fit(M[tr], y[tr])
            auc[name].append(roc_auc_score(y[te], m.predict_proba(M[te])[:, 1]))
        for name, v in lc.items():
            auc[name].append(roc_auc_score(y[te], v[te]))

    base = "Structural (8), at merge"
    rows = []
    print(f"\n{'Condition':<50}{'AUC':>8}{'SD':>8}{'p vs at-merge':>15}")
    for name, v in auc.items():
        p = None if name == base else clean.corrected_t(np.array(v) - np.array(auc[base]), n_tr, n_te)
        rows.append(dict(condition=name, auc=round(float(np.mean(v)), 4), auc_sd=round(float(np.std(v)), 4),
                         p_vs_at_merge=None if p is None else round(p, 4)))
        print(f"{name:<50}{np.mean(v):>8.4f}{np.std(v):>8.4f}{'' if p is None else f'{p:>15.4f}'}")

    json.dump(dict(n_prs=len(recs), no_review=sum(p["no_review"] for p in P),
                   history_rewritten=sum(p["history_rewritten"] for p in P),
                   share_changed_after_first_review=changed, results=rows,
                   notes=["Code metrics (complexity, nesting, logic density) are still computed at merge."]),
              open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

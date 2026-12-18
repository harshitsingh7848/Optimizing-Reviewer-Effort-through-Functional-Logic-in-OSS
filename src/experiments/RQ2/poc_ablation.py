"""
RQ2 Task 7: ablation of the POC B signals
=========================================
Uses the per-hunk signals saved by poc_b_mixed.py (no tests are rerun) and asks
which signals add anything beyond hunk size, the strongest baseline.

Models (all learned with logistic regression, features z-scored within each PR,
5-fold cross-validation grouped by PR, as in poc_b_mixed.py):
  size only                 log(1 + added + removed lines)
  size + one signal         one at a time (add-one)
  all signals + size        everything
  all + size minus one      one at a time (leave-one-out)
  all signals, no size      POC B's combined_lr, for reference
Plus the unlearned baselines: random and largest hunk first.

Significance: per-PR MRR compared with "size only" by a two-sided Wilcoxon
signed-rank test (PRs with equal values dropped).

Usage:
  python src/experiments/RQ2/poc_ablation.py
Reads results/poc_b_mixed.jsonl and data/hotspot_labels_django.json,
writes results/poc_ablation.json.
"""
import argparse
import importlib.util
import json
import math
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("poc_b", os.path.join(HERE, "poc_b_mixed.py"))
poc_b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poc_b)
SIGNALS = poc_b.SIGNALS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/hotspot_labels_django.json")
    ap.add_argument("--signals", default="results/poc_b_mixed.jsonl")
    ap.add_argument("--out", default="results/poc_ablation.json")
    args = ap.parse_args()

    prs = [p for p in json.load(open(args.labels, encoding="utf-8")) if p["usable"]]
    res = {json.loads(l)["number"]: json.loads(l) for l in open(args.signals, encoding="utf-8")}
    rows = []
    for pr in prs:
        r = res.get(pr["number"])
        if not r or r["status"] != "ok":
            continue
        sig = [dict(s, size=math.log1p(h["added"] + h["removed"])) for s, h in zip(r["signals"], pr["hunks"])]
        rows.append(dict(number=pr["number"], labels=[h["hotspot"] for h in pr["hunks"]], signals=sig))
    print(f"{len(rows)} PRs, {sum(len(r['labels']) for r in rows)} hunks, "
          f"{sum(sum(r['labels']) for r in rows)} hot spots")

    sets = {"size only": ["size"]}
    for s in SIGNALS:
        sets[f"size + {s}"] = ["size", s]
    sets["all signals + size"] = SIGNALS + ["size"]
    for s in SIGNALS:
        sets[f"all + size, without {s}"] = [x for x in SIGNALS + ["size"] if x != s]
    sets["all signals, no size (POC B combined_lr)"] = SIGNALS

    per_pr = {}
    per_pr["random"] = [poc_b.poc_a.rank_metrics([0] * len(r["labels"]), r["labels"]) for r in rows]
    per_pr["largest hunk first"] = [poc_b.poc_a.rank_metrics([s["size"] for s in r["signals"]], r["labels"])
                                    for r in rows]
    for name, feats in sets.items():
        scores = poc_b.combined_lr(rows, feats)
        per_pr[name] = [poc_b.poc_a.rank_metrics(sc, r["labels"]) for sc, r in zip(scores, rows)]

    ref = np.array([m[2] for m in per_pr["size only"]])
    table = []
    print(f"\n{'Model':<46}{'Top-1':>7}{'Top-3':>7}{'MRR':>7}{'p (MRR vs size only)':>22}")
    for name, ms in per_pr.items():
        top1, top3, mrr = (float(np.mean([m[i] for m in ms])) for i in range(3))
        p = None
        if name != "size only":
            d = np.array([m[2] for m in ms]) - ref
            p = float(wilcoxon(d[d != 0]).pvalue) if np.count_nonzero(d) >= 5 else None
        table.append(dict(model=name, top1=round(top1, 3), top3=round(top3, 3), mrr=round(mrr, 3),
                          p_mrr_vs_size_only=None if p is None else round(p, 4)))
        print(f"{name:<46}{top1:>7.3f}{top3:>7.3f}{mrr:>7.3f}{'' if p is None else f'{p:>22.4f}'}")

    json.dump(dict(n_prs=len(rows), results=table), open(args.out, "w"), indent=1)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

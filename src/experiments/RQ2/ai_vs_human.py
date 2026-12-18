"""
Task 8: AI-assisted vs. human PRs (Django)
==========================================
Django's PR template has an "AI Assistance Disclosure" section where the author
ticks one box: "No AI tools were used" or "If AI tools were used ...". This script
labels the collected Django PRs from that box and compares the two groups.

Labels:  human        = "No AI tools were used" ticked (and not the other box)
         ai_assisted  = "If AI tools were used" ticked (and not the "No AI" box)
         unclear      = section present but zero or both boxes ticked
         no_section   = PR older than the disclosure section
This is self-reported AI assistance by a human author, not agent-written PRs.

Parts:
  1. Group sizes (all 250 collected PRs, and the PRs used in the POCs).
  2. Review patterns per group: hunks, hot-spot share, inline review comments,
     commits, lines changed (medians; Mann-Whitney U test).
  3. Hot-spot ranking per group, from POC B's saved signals: random, size only,
     text similarity, all signals + size (learned with grouped CV on all PRs,
     then split by group). Mann-Whitney U test on per-PR MRR between groups.
  4. RQ1 check: how many Django PRs in the RQ1 dataset have the section.

Usage:
  python src/experiments/RQ2/ai_vs_human.py
Reads data/hotspot_raw_django.jsonl, data/hotspot_labels_django.json,
results/poc_b_mixed.jsonl, data/pr_dataset_multi_repo.json.
Writes results/ai_vs_human.json.
"""
import argparse
import importlib.util
import json
import math
import os
import re
from collections import Counter

import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("poc_b", os.path.join(HERE, "poc_b_mixed.py"))
poc_b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poc_b)

SECTION = re.compile(r"AI Assistance Disclosure(.{0,1500})", re.S | re.I)
BOX = re.compile(r"^\s*[-*]\s*\[([ xX])\]\s*(.+)$", re.M)


def ai_label(body):
    m = SECTION.search(body or "")
    if not m:
        return "no_section"
    ticked = [t.lower() for x, t in BOX.findall(m.group(1)) if x in "xX"]
    no_ai = any("no ai tools" in t for t in ticked)
    used = any("ai tools were used" in t and "no ai tools" not in t for t in ticked)
    if no_ai and not used:
        return "human"
    if used and not no_ai:
        return "ai_assisted"
    return "unclear"


def mw(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if len(a) < 5 or len(b) < 5:
        return None
    return round(float(mannwhitneyu(a, b, alternative="two-sided").pvalue), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/hotspot_raw_django.jsonl")
    ap.add_argument("--labels", default="data/hotspot_labels_django.json")
    ap.add_argument("--signals", default="results/poc_b_mixed.jsonl")
    ap.add_argument("--rq1", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--out", default="results/ai_vs_human.json")
    args = ap.parse_args()

    raw = {}
    for l in open(args.raw, encoding="utf-8"):
        d = json.loads(l)
        raw[d["number"]] = d
    lab = {n: ai_label(d.get("body")) for n, d in raw.items()}
    out = {"label_counts_all_collected": dict(Counter(lab.values()))}
    print("1. Labels, all collected PRs:", out["label_counts_all_collected"])

    prs = {p["number"]: p for p in json.load(open(args.labels, encoding="utf-8")) if p["usable"]}
    groups = ["human", "ai_assisted"]

    # 2. review patterns (usable PRs)
    pat = {g: {"hunks": [], "hotspot_share": [], "inline_comments": [], "commits": [], "lines_changed": []}
           for g in groups}
    for n, p in prs.items():
        g = lab.get(n)
        if g not in groups:
            continue
        r = raw[n]
        hs = [h["hotspot"] for h in p["hunks"]]
        pat[g]["hunks"].append(len(hs))
        pat[g]["hotspot_share"].append(sum(hs) / len(hs))
        pat[g]["inline_comments"].append(sum(1 for c in r["review_comments"] if not c.get("in_reply_to_id")))
        pat[g]["commits"].append(len(r["commits"]))
        pat[g]["lines_changed"].append(sum(h["added"] + h["removed"] for h in p["hunks"]))
    out["usable_prs_per_group"] = {g: len(pat[g]["hunks"]) for g in groups}
    print("\n2. Review patterns (usable PRs):", out["usable_prs_per_group"])
    print(f"   {'measure':<18}{'human (median)':>16}{'AI-assisted (median)':>22}{'p':>8}")
    out["review_patterns"] = {}
    for k in pat["human"]:
        h, a = pat["human"][k], pat["ai_assisted"][k]
        row = dict(human_median=float(np.median(h)) if h else None,
                   ai_median=float(np.median(a)) if a else None, p=mw(h, a))
        out["review_patterns"][k] = row
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"   {k:<18}{fmt(row['human_median']):>16}{fmt(row['ai_median']):>22}{str(row['p']):>8}")

    # 3. hot-spot ranking per group
    res = {}
    for l in open(args.signals, encoding="utf-8"):
        d = json.loads(l)
        res[d["number"]] = d
    rows = []
    for n, p in prs.items():
        r = res.get(n)
        if not r or r["status"] != "ok":
            continue
        sig = [dict(s, size=math.log1p(h["added"] + h["removed"])) for s, h in zip(r["signals"], p["hunks"])]
        rows.append(dict(number=n, group=lab.get(n), labels=[h["hotspot"] for h in p["hunks"]], signals=sig))
    all_size = poc_b.combined_lr(rows, poc_b.SIGNALS + ["size"])
    methods = {
        "random": [[0] * len(r["labels"]) for r in rows],
        "size only": [[s["size"] for s in r["signals"]] for r in rows],
        "text similarity": [[s["text_sim"] for s in r["signals"]] for r in rows],
        "all signals + size": all_size,
    }
    out["ranking"] = {}
    print(f"\n3. Hot-spot ranking by group (POC B PRs: "
          f"{ {g: sum(r['group'] == g for r in rows) for g in groups} })")
    print(f"   {'method':<20}{'human Top-1':>12}{'MRR':>7}{'AI Top-1':>10}{'MRR':>7}{'p (MRR)':>9}")
    for name, scores in methods.items():
        m = {g: [] for g in groups}
        for sc, r in zip(scores, rows):
            if r["group"] in groups:
                m[r["group"]].append(poc_b.poc_a.rank_metrics(sc, r["labels"]))
        row = {g: dict(n=len(m[g]),
                       top1=round(float(np.mean([x[0] for x in m[g]])), 3) if m[g] else None,
                       mrr=round(float(np.mean([x[2] for x in m[g]])), 3) if m[g] else None) for g in groups}
        row["p_mrr"] = mw([x[2] for x in m["human"]], [x[2] for x in m["ai_assisted"]])
        out["ranking"][name] = row
        print(f"   {name:<20}{row['human']['top1']:>12}{row['human']['mrr']:>7}"
              f"{row['ai_assisted']['top1']:>10}{row['ai_assisted']['mrr']:>7}{str(row['p_mrr']):>9}")

    # 4. RQ1 dataset check
    if os.path.exists(args.rq1):
        dj = [r for r in json.load(open(args.rq1, encoding="utf-8")) if r["repo"] == "django/django"]
        out["rq1_django_labels"] = dict(Counter(ai_label(r.get("body")) for r in dj))
        print("\n4. RQ1 Django PRs by label:", out["rq1_django_labels"])

    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

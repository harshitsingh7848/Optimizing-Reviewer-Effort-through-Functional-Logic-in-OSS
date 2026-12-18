"""
RQ2: Reversibility / Blast Radius classifier, false-positive fixes (Task 33)
===========================================================================
Same Boehm/NASA framework (R1-R3, B1-B3) as get_rq2_risk_diff_pass.py, with
the false-positive sources found in the review fixed:

  1. PR-template boilerplate is removed from the body before matching
     (HTML comments, checklists, headings). Django's template mentions
     "security vulnerability" in every PR, which flagged routine PRs as R3.
  2. Diff patterns only look at ADDED lines ('+', not '+++'), and only in
     non-test, non-doc files. Removed lines and test fixtures
     (e.g. password="secret") no longer count.
  3. Case-sensitive code patterns are no longer lower-cased first.
  4. Pattern fixes:
       - a security mention alone is NOT irreversibility (dropped from R3)
       - credentials: only UPPER_CASE constants assigned a literal of 8+ chars
       - '.env' matches the FILE NAME, not 'os.environ' in code
       - 'AUTH_' prefix replaced by specific global settings
       - bare 'sdk' dropped from B3 (Copilot SDK noise); 'sdk' + break/change kept
       - version bumps only count in packaging files
       - '__all__' counts only when names are removed from it
       - REST method removal is matched per file (views.py), not across the diff
  5. One blind-spot definition everywhere: (R3 or B3) and low GT8 effort.
     Mandatory review stays R3 and B3.

Outputs:
  results/rq2_risk_fixed.json       per-PR flags (old vs new) + matched evidence
  results/rq2_spotcheck_sample.csv  random sample of new flags for Task 12
Usage:
  python get_rq2_risk_fixed.py --dataset data/pr_dataset_multi_repo.json \
      --old results/rq2_risk_diff_pass.json
"""

import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
CHECKLIST = re.compile(r"^\s*[-*]\s*\[[ xX]\].*$", re.MULTILINE)
HEADING = re.compile(r"^\s*#{1,6}\s.*$", re.MULTILINE)


def clean_body(body):
    t = HTML_COMMENT.sub(" ", body or "")
    t = CHECKLIST.sub(" ", t)
    t = HEADING.sub(" ", t)
    return t


TEST_OR_DOC = re.compile(r"(^|/)(tests?|testing|docs?|js_tests|benchmarks?)(/|$)|(^|/)test_[^/]*$|(^|/)tests?\.py$|_tests?\.\w+$|(^|/)conftest\.py$|\.(rst|txt|md)$")


def parse_diff(diff):
    """Yield (path, added_lines, removed_lines) per file from the stored diff text."""
    files = []
    path, added, removed = None, [], []
    for line in (diff or "").splitlines():
        if line.startswith("+++ b/"):
            if path is not None:
                files.append((path, added, removed))
            path, added, removed = line[6:].strip(), [], []
        elif line.startswith("--- a/"):
            continue
        elif path is not None and line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
        elif path is not None and line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
    if path is not None:
        files.append((path, added, removed))
    return files


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

I = re.IGNORECASE
R3_TEXT = [  # title + cleaned body (case-insensitive)
    r"\bcredential\w*\s+(leak|expos)", r"\bpassword\s+(leak|expos)",
    r"\bpublic\s+api\s+remov", r"\bdrop\s+(table|column|index)\b",
    r"\bdelete\s+(user\s+)?data\b", r"\bremove[ds]?\s+(public\s+)?(api|endpoint)s?\b",
    r"cannot\s+be\s+undone", r"\birreversibl", r"permanent(ly)?\s+(delet|remov|drop)",
    r"\bdata\s+loss\b", r"migration\s+required.*no\s+rollback",
]
R3_ADDED_CODE = [  # added lines in non-test files
    (r"\bDROP\s+(TABLE|COLUMN|INDEX)\b", 0), (r"\bTRUNCATE\s+TABLE\b", 0),
    (r"\bDELETE\s+FROM\s+\w+\s*(;|$)", 0),
    (r"^\s*[A-Z_]*(SECRET|SECRET_KEY|PASSWORD|API_KEY|PRIVATE_KEY|TOKEN)\s*=\s*['\"][^'\"\s]{8,}['\"]", 0),
    (r"migrations\.(DeleteModel|RemoveField)\(", 0),
    (r"migrations\.RunSQL\([^)]*\b(DROP|DELETE|TRUNCATE)\b", 0),
    (r"\.objects\.all\(\)\.delete\(\)", 0),
]

B3_TEXT = [
    r"\bpublic\s+api\b", r"\bexternal\s+(api|endpoint|interface)", r"\bclients?\b.*\bbreak",
    r"\bcustomers?\b", r"\bwebhooks?\b", r"\bthird[- ]party\b", r"\bplugin\s+api\b",
    r"\bsdk\s+(update|change|break)", r"\bbackwards?[- ]incompatib",
    r"external\s+(consumer|client|user|system)s?", r"public\s+(interface|contract)",
    r"downstream\s+service", r"breaking.*external",
]
PACKAGING = re.compile(r"(^|/)(setup\.py|setup\.cfg|pyproject\.toml|package\.json)$")
SETTINGS = re.compile(r"(^|/)(global_settings|settings)\.py$")
VIEWS = re.compile(r"(^|/)views?\.py$|(^|/)views/")


def r3_flags(pr, use_diff):
    ev = []
    text = f"{pr.get('title') or ''}\n{clean_body(pr.get('body'))}"
    for p in R3_TEXT:
        m = re.search(p, text, I)
        if m:
            ev.append(f"text:{m.group(0)[:60]}")
            break
    if use_diff and not ev:
        for path, added, removed in parse_diff(pr.get("diff")):
            if TEST_OR_DOC.search(path):
                continue
            for line in added:
                for p, flags in R3_ADDED_CODE:
                    if re.search(p, line, flags):
                        ev.append(f"{path}: +{line.strip()[:80]}")
                        break
                if ev:
                    break
            if ev:
                break
    return bool(ev), ev


def b3_flags(pr, use_diff):
    ev = []
    text = f"{pr.get('title') or ''}\n{clean_body(pr.get('body'))}"
    for p in B3_TEXT:
        m = re.search(p, text, I)
        if m:
            ev.append(f"text:{m.group(0)[:60]}")
            break
    if use_diff and not ev:
        for path, added, removed in parse_diff(pr.get("diff")):
            if TEST_OR_DOC.search(path):
                continue
            # removed URL routes / API decorators
            for line in removed:
                if re.match(r"\s*(re_)?path\(['\"]|\s*url\(['\"]|\s*@api_view|\s*@action\(", line):
                    ev.append(f"{path}: -{line.strip()[:80]}")
                    break
            # removed REST methods in view files
            if not ev and VIEWS.search(path):
                for line in removed:
                    if re.match(r"\s*def\s+(get|post|put|patch|delete)\(self", line):
                        ev.append(f"{path}: -{line.strip()[:80]}")
                        break
            # names removed from __all__ (shrinking public surface)
            if not ev and any("__all__" in l for l in removed + added):
                rem = set(re.findall(r"['\"](\w+)['\"]", " ".join(removed)))
                add = set(re.findall(r"['\"](\w+)['\"]", " ".join(added)))
                all_added = " ".join(a for _, ad, _ in parse_diff(pr.get("diff")) for a in ad)
                gone = {g for g in rem - add - {"__all__"} if not re.search(rf"\b{g}\b", all_added)}
                if gone:
                    ev.append(f"{path}: __all__ lost {sorted(gone)[:3]}")
            # major version bump in packaging files only
            if not ev and PACKAGING.search(path):
                for line in added:
                    if re.match(r"\s*\"?version\"?\s*[=:]\s*['\"]\d+\.", line):
                        ev.append(f"{path}: +{line.strip()[:80]}")
                        break
            # global auth / permission defaults in settings files only
            if not ev and SETTINGS.search(path):
                for line in added:
                    norm = lambda t: re.sub(r"[\s'\"]", "", t)
                    if re.match(r"\s*(DEFAULT_PERMISSION_CLASSES|DEFAULT_AUTHENTICATION_CLASSES|"
                                r"AUTHENTICATION_BACKENDS|AUTH_PASSWORD_VALIDATORS|PASSWORD_HASHERS)\s*=", line) \
                            and norm(line) not in {norm(rl) for rl in removed}:
                        ev.append(f"{path}: +{line.strip()[:80]}")
                        break
            if ev:
                break
    return bool(ev), ev


# ---------------------------------------------------------------------------
# GT8 effort label (per-repo median), same as other scripts
# ---------------------------------------------------------------------------

def gt8(records):
    fields = ["total_comments", "comment_word_count"]
    st = {}
    for rp in {r["repo"] for r in records}:
        sub = [r for r in records if r["repo"] == rp]
        st[rp] = {f: (np.mean([s.get(f, 0) for s in sub]), np.std([s.get(f, 0) for s in sub]) or 1) for f in fields}
    comp = [sum((r.get(f, 0) - st[r["repo"]][f][0]) / st[r["repo"]][f][1] for f in fields) for r in records]
    med = {rp: np.median([c for c, r in zip(comp, records) if r["repo"] == rp]) for rp in st}
    return [1 if c > med[r["repo"]] else 0 for c, r in zip(comp, records)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--old", default="results/rq2_risk_diff_pass.json")
    ap.add_argument("--out", default="results/rq2_risk_fixed.json")
    ap.add_argument("--sample", default="results/rq2_spotcheck_sample.csv")
    ap.add_argument("--sample-size", type=int, default=60)
    args = ap.parse_args()

    recs = json.load(open(args.dataset, encoding="utf-8"))
    old = {(o["repo"], o["pr_number"]): o for o in json.load(open(args.old, encoding="utf-8"))} \
        if os.path.exists(args.old) else {}
    eff = gt8(recs)

    rows = []
    for r, e in zip(recs, eff):
        tr3, tr3e = r3_flags(r, False)
        tb3, tb3e = b3_flags(r, False)
        dr3, dr3e = r3_flags(r, True)
        db3, db3e = b3_flags(r, True)
        o = old.get((r["repo"], r["pr_number"]), {})
        rows.append(dict(repo=r["repo"], pr_number=r["pr_number"], title=(r.get("title") or "")[:100],
                         effort_label=e,
                         r3_text=tr3, b3_text=tb3, r3_with_diff=dr3, b3_with_diff=db3,
                         r3_evidence=dr3e, b3_evidence=db3e,
                         old_r3_text=o.get("r3_title_body"), old_b3_text=o.get("b3_title_body"),
                         old_r3_with_diff=o.get("r3_with_diff"), old_b3_with_diff=o.get("b3_with_diff")))

    def summary(prefix_r3, prefix_b3):
        r3 = sum(bool(x[prefix_r3]) for x in rows)
        b3 = sum(bool(x[prefix_b3]) for x in rows)
        both = sum(bool(x[prefix_r3]) and bool(x[prefix_b3]) for x in rows)
        blind = sum((bool(x[prefix_r3]) or bool(x[prefix_b3])) and x["effort_label"] == 0 for x in rows)
        return r3, b3, both, blind

    table = {
        "old: title+body": summary("old_r3_text", "old_b3_text"),
        "old: +diff": summary("old_r3_with_diff", "old_b3_with_diff"),
        "fixed: title+body": summary("r3_text", "b3_text"),
        "fixed: +diff (added, non-test lines)": summary("r3_with_diff", "b3_with_diff"),
    }
    print(f"\n{'Version':<40}{'R3':>6}{'B3':>6}{'R3+B3':>7}{'(R3|B3)&low':>13}")
    for k, v in table.items():
        print(f"{k:<40}{v[0]:>6}{v[1]:>6}{v[2]:>7}{v[3]:>13}")

    print("\nPer repo (fixed, +diff):")
    for rp in sorted({x["repo"] for x in rows}):
        sub = [x for x in rows if x["repo"] == rp]
        print(f"  {rp:<28} R3={sum(x['r3_with_diff'] for x in sub):>4}  B3={sum(x['b3_with_diff'] for x in sub):>4}  "
              f"(was R3={sum(bool(x['old_r3_with_diff']) for x in sub):>4} B3={sum(bool(x['old_b3_with_diff']) for x in sub):>4})")

    # how many old flags were dropped / kept
    dropped_r3 = sum(bool(x["old_r3_with_diff"]) and not x["r3_with_diff"] for x in rows)
    new_r3 = sum(x["r3_with_diff"] and not x["old_r3_with_diff"] for x in rows)
    dropped_b3 = sum(bool(x["old_b3_with_diff"]) and not x["b3_with_diff"] for x in rows)
    new_b3 = sum(x["b3_with_diff"] and not x["old_b3_with_diff"] for x in rows)
    print(f"\nR3: {dropped_r3} old flags dropped, {new_r3} new.  B3: {dropped_b3} dropped, {new_b3} new.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"summary": {k: dict(zip(["R3", "B3", "R3_and_B3", "R3_or_B3_and_low_effort"], v))
                           for k, v in table.items()},
               "per_pr": rows}, open(args.out, "w", encoding="utf-8"), indent=1)

    # spot-check sample for Task 12 (stratified: R3 and B3 flags)
    random.seed(42)
    r3s = [x for x in rows if x["r3_with_diff"]]
    b3s = [x for x in rows if x["b3_with_diff"]]
    half = args.sample_size // 2
    sample = [("R3", x) for x in random.sample(r3s, min(half, len(r3s)))] + \
             [("B3", x) for x in random.sample(b3s, min(half, len(b3s)))]
    with open(args.sample, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["flag", "repo", "pr_number", "url", "title", "evidence",
                    "correct? (yes/no)", "note"])
        for flag, x in sample:
            ev = x["r3_evidence"] if flag == "R3" else x["b3_evidence"]
            w.writerow([flag, x["repo"], x["pr_number"],
                        f"https://github.com/{x['repo']}/pull/{x['pr_number']}",
                        x["title"], " | ".join(ev), "", ""])
    print(f"\nSaved {args.out} and {args.sample} ({len(sample)} rows)")


if __name__ == "__main__":
    main()

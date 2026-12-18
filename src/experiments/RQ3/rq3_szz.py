"""
RQ3: which PRs later introduce a bug? (SZZ on Django, scikit-learn, VS Code)
===========================================================================
Bug-introducing labels with the SZZ approach (Sliwerski et al. 2005), then the
same predictors as rq3_regression_poc.py, per repo and pooled.

For each repo (needs a FULL clone, with file contents, for git blame):
  1. Map each PR in the dataset to its commit on the main branch (full history,
     not only first parents; for a PR merged with a merge commit, all commits in
     the merge count as the PR's):
       django        exact title match (Django PR titles are the commit subjects)
       scikit-learn  "(#N)" at the end of the squash-commit subject
       vscode        "(#N)" in the subject, or "Merge pull request #N"
  2. Find bug-fix commits on the main branch after the earliest PR merge:
       django        subject "Fixed #<ticket> -- " and a bug word (fix, crash,
                     regression, bug, incorrect, error, wrong, broken, prevent)
       scikit-learn  subject starts with FIX (the project's PR-title convention)
       vscode        subject starts with "fix" / "fixes" / "fixed" or contains
                     "fix #" / "fixes #"
     Fixes touching more than 30 code files are skipped (likely refactors).
  3. For each fix, take the lines it deletes or changes in non-test code files
     that some PR in the dataset also touched, drop blank and comment-only lines,
     and run git blame (ignoring whitespace) on the fix's parent: the commits that
     last changed those lines are bug-introducing.
  4. A PR is bug_introducing = 1 when its commit is blamed by a fix made within
     365 days after the PR was merged.
  Django only, as a precision check: the maintainers' "Regression in <commit>"
  label (see rq3_regression_poc.py), compared with the SZZ label.

Predictors (AUC with 95% bootstrap interval): actual review effort (GT8 composite),
predicted effort (out-of-fold RQ1 structural model trained on all datasets given),
lines changed, files changed, commit count, complexity delta, v2 risk flag.

Usage:
  python src/experiments/RQ3/rq3_szz.py \
      --repo django/django=..\\django_full \
      --repo scikit-learn/scikit-learn=..\\sklearn_full \
      --repo microsoft/vscode=..\\vscode_full \
      --dataset data/pr_dataset_multi_repo_ts.json \
      --dataset data/pr_dataset_vscode_2025h1_ts.json
For VS Code, only PRs merged Jan to Jun 2025 are labeled (--vscode-from/--vscode-to);
the October 2026 PRs are too recent for bugs to have been found.
Progress is saved per repo in results/rq3_szz_<repo>.jsonl (rerun to resume).
Writes results/rq3_szz.json.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clean = _load("clean", os.path.join(HERE, "..", "RQ1", "run_rq1_clean_evaluation.py"))
risk_v2 = _load("risk_v2", os.path.join(HERE, "..", "RQ2", "get_rq2_risk_v2.py"))

CODE = re.compile(r"\.(py|ts|tsx|js|jsx)$")
TEST_OR_DOC = re.compile(r"(^|/)(tests?|testing|docs?|test_utils|fixtures|benchmarks?|__tests__)(/|$)"
                         r"|(^|/)test_[^/]*$|_tests?\.\w+$|\.test\.\w+$|\.spec\.\w+$|(^|/)conftest\.py$")
COMMENT = re.compile(r"^\s*(#|//|/\*|\*|\"\"\"|''')")
DJANGO_BUG = re.compile(r"\b(fix\w*|crash\w*|regression|bug\w*|incorrect\w*|error\w*|wrong\w*|broke\w*|prevent\w*)\b", re.I)
WINDOW_DAYS = 365
MAX_FIX_FILES = 30


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def main_branch(repo):
    for b in ("origin/main", "origin/master", "main", "master"):
        if git(repo, "rev-parse", "--verify", "-q", b).strip():
            return b
    return "HEAD"


def read_log(repo, since):
    out = git(repo, "log", main_branch(repo), f"--since={since}",
              "--format=%H%x1f%P%x1f%cI%x1f%s%x1f%b%x1e")
    commits = []
    for c in out.split("\x1e"):
        parts = c.strip("\n").split("\x1f")   # not .strip(): Python treats \x1f as whitespace
        if len(parts) == 5:
            h, parents, date, subj, body = parts
            commits.append(dict(sha=h, parent=(parents.split() or [None])[0], n_parents=len(parents.split()),
                                date=datetime.fromisoformat(date), subject=subj, body=body))
    return commits


def pr_commit_map(repo_name, commits, prs):
    by_number = {}
    for c in commits:
        for n in re.findall(r"\(#(\d+)\)", c["subject"]) + re.findall(r"^Merge pull request #(\d+)", c["subject"]):
            by_number.setdefault(int(n), c)
    by_title = {}
    for c in commits:
        by_title.setdefault(c["subject"].strip(), c)
    out = {}
    for r in prs:
        if repo_name == "django/django":
            c = by_title.get((r.get("title") or "").strip())
        else:
            c = by_number.get(r["pr_number"])
        if c:
            out[r["pr_number"]] = c
    return out


def is_fix(repo_name, subject):
    s = subject.strip()
    if repo_name == "django/django":
        return bool(re.match(r"^(\[[\d.]+x\]\s*)?Fixed #\d+ -- ", s)) and bool(DJANGO_BUG.search(s.split(" -- ", 1)[1]))
    if repo_name == "scikit-learn/scikit-learn":
        return bool(re.match(r"^(\[MRG\]\s*)?FIX\b", s))
    return bool(re.match(r"^(fix|fixes|fixed)\b", s, re.I)) or bool(re.search(r"\bfix(es)? #\d+", s, re.I))


def deleted_lines(repo, fix, wanted_files):
    """{path: [line numbers in the parent]} for code lines the fix deletes or changes."""
    diff = git(repo, "diff", "-U0", "--no-color", "-w", fix["parent"], fix["sha"])
    out, path, old = defaultdict(list), None, None
    n_files = 0
    for line in diff.split("\n"):
        if line.startswith("--- "):
            p = line[4:]
            path = p[2:] if p.startswith("a/") else None
            if path and CODE.search(path) and not TEST_OR_DOC.search(path):
                n_files += 1
            else:
                path = None
            if path and path not in wanted_files:
                path = None
        elif line.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+", line)
            old = int(m.group(1)) if m else None
        elif path and old is not None and line.startswith("-") and not line.startswith("---"):
            text = line[1:]
            if text.strip() and not COMMENT.match(text):
                out[path].append(old)
            old += 1
    return out, n_files


def blame(repo, fix, path, lines):
    args = ["blame", "--porcelain", "-w"]
    lns = sorted(set(lines))
    start = prev = lns[0]
    for ln in lns[1:] + [None]:          # consecutive lines become one range
        if ln is not None and ln == prev + 1:
            prev = ln
            continue
        args += ["-L", f"{start},{prev}"]
        if ln is not None:
            start = prev = ln
    out = git(repo, *args, fix["parent"], "--", path)
    return {l.split()[0] for l in out.split("\n") if re.match(r"^[0-9a-f]{40} \d+ \d+", l)}


def label_repo(repo_name, repo_dir, prs, out_dir, date_from=None, date_to=None, max_fixes=0):
    if date_from or date_to:
        prs = [r for r in prs if (not date_from or r["merged_at"][:10] >= date_from)
               and (not date_to or r["merged_at"][:10] <= date_to)]
    if not prs:
        return {}, {}
    since = min(r["merged_at"][:10] for r in prs)
    print(f"\n== {repo_name}: {len(prs)} PRs merged {since} to {max(r['merged_at'][:10] for r in prs)}", flush=True)
    commits = read_log(repo_dir, since)
    cmap = pr_commit_map(repo_name, commits, prs)
    sha2pr = {}
    for n, c in cmap.items():
        sha2pr[c["sha"]] = n
        if c["n_parents"] > 1:            # merged with a merge commit: its branch commits belong to the PR
            for h in git(repo_dir, "rev-list", f"{c['parent']}..{c['sha']}").split():
                sha2pr.setdefault(h, n)
    print(f"   {len(commits)} commits on the main branch since {since}; {len(cmap)} PRs matched to a commit", flush=True)

    # files touched by matched PRs (only these can lead back to a PR)
    wanted = set()
    for n, c in cmap.items():
        for f in git(repo_dir, "diff", "--name-only", c["parent"], c["sha"]).split("\n"):
            if CODE.search(f) and not TEST_OR_DOC.search(f):
                wanted.add(f)
    fixes = [c for c in commits if c["parent"] and c["n_parents"] == 1 and is_fix(repo_name, c["subject"])]
    if max_fixes:
        fixes = fixes[:max_fixes]
    print(f"   {len(fixes)} bug-fix commits; {len(wanted)} code files touched by matched PRs", flush=True)

    part = os.path.join(out_dir, f"rq3_szz_{repo_name.replace('/', '_')}.jsonl")
    done = {}
    if os.path.exists(part):
        for l in open(part, encoding="utf-8"):
            d = json.loads(l)
            done[d["fix"]] = d
    t0 = time.time()
    for k, fix in enumerate(fixes, 1):
        if fix["sha"] in done:
            continue
        lines, n_files = deleted_lines(repo_dir, fix, wanted)
        rec = dict(fix=fix["sha"], date=fix["date"].isoformat(), subject=fix["subject"][:120], blamed=[])
        if n_files > MAX_FIX_FILES:
            rec["skipped"] = f"{n_files} code files"
        else:
            blamed = set()
            for path, lns in lines.items():
                blamed |= blame(repo_dir, fix, path, lns)
            rec["blamed"] = sorted(b for b in blamed if b in sha2pr)
        done[fix["sha"]] = rec
        with open(part, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if k % 50 == 0:
            print(f"   fix {k}/{len(fixes)} ({time.time() - t0:.0f}s)", flush=True)

    fix_date = {c["sha"]: c["date"] for c in fixes}
    labels = {}
    pr_shas = defaultdict(set)
    for h, n in sha2pr.items():
        pr_shas[n].add(h)
    for n, c in cmap.items():
        merged = c["date"]
        hits = [f for f, d in done.items() if pr_shas[n] & set(d.get("blamed", []))
                and f in fix_date and merged < fix_date[f] <= merged + timedelta(days=WINDOW_DAYS)]
        labels[n] = dict(commit=c["sha"], merged=merged.isoformat(), bug_introducing=int(bool(hits)),
                         n_fixes=len(hits))
    extra = {}
    if repo_name == "django/django":
        sources = {s for c in commits for s in re.findall(r"[Rr]egression in ([0-9a-f]{7,40})", c["body"] + c["subject"])}
        for n, c in cmap.items():
            extra[n] = int(any(c["sha"].startswith(s) for s in sources))
    print(f"   {sum(v['bug_introducing'] for v in labels.values())} of {len(labels)} PRs bug-introducing "
          f"within {WINDOW_DAYS} days", flush=True)
    return labels, extra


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
    ap.add_argument("--repo", action="append", required=True, help="owner/name=path_to_full_clone")
    ap.add_argument("--dataset", action="append", required=True)
    ap.add_argument("--vscode-from", default="2025-01-01")
    ap.add_argument("--vscode-to", default="2025-06-30")
    ap.add_argument("--out", default="results/rq3_szz.json")
    ap.add_argument("--max-fixes", type=int, default=0, help="only for quick tests")
    args = ap.parse_args()

    recs = []
    for path in args.dataset:
        tag = os.path.basename(path)
        for r in json.load(open(path, encoding="utf-8")):
            r["_dataset"] = tag
            recs.append(r)
    # keep one record per (repo, PR)
    seen, uniq = set(), []
    for r in recs:
        if (r["repo"], r["pr_number"]) not in seen:
            seen.add((r["repo"], r["pr_number"]))
            uniq.append(r)
    recs = uniq
    print(f"{len(recs)} PRs from {len(args.dataset)} dataset file(s)")

    # GT8 and predicted effort, per dataset file + repo (so 2025 VS Code PRs are normalised on their own)
    for r in recs:
        r["_group"] = f"{r['repo']}|{r['_dataset']}"
    grouped = [dict(r, repo=r["_group"]) for r in recs]
    y_eff = clean.gt_labels(grouped, clean.GTS["GT8 C+W"])
    X = clean.feats(recs, clean.STRUCTURAL)
    strata = [f"{r['_group']}_{l}" for r, l in zip(recs, y_eff)]
    pred = np.zeros(len(recs))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=clean.SEED).split(X, strata):
        pred[te] = clean.rf().fit(X[tr], y_eff[tr]).predict_proba(X[te])[:, 1]
    comp = {}
    for g in {r["_group"] for r in recs}:
        sub = [r for r in recs if r["_group"] == g]
        st = {f: (np.mean([s.get(f, 0) or 0 for s in sub]), np.std([s.get(f, 0) or 0 for s in sub]) or 1)
              for f in ["total_comments", "comment_word_count"]}
        for r in sub:
            comp[id(r)] = sum(((r.get(f, 0) or 0) - st[f][0]) / st[f][1] for f in st)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for spec in args.repo:
        name, path = spec.split("=", 1)
        prs = [r for r in recs if r["repo"] == name]
        lo, hi = (args.vscode_from, args.vscode_to) if name == "microsoft/vscode" else (None, None)
        labels, regression = label_repo(name, os.path.abspath(path), prs, os.path.dirname(args.out) or ".", lo, hi,
                                     args.max_fixes)
        for r, p in zip(recs, pred):
            if r["repo"] != name or r["pr_number"] not in labels:
                continue
            f3, _ = risk_v2.r3_flags(r, True)
            fb, _ = risk_v2.b3_flags(r, True)
            lab = labels[r["pr_number"]]
            rows.append(dict(repo=name, pr_number=r["pr_number"], merged=lab["merged"],
                             bug_introducing=lab["bug_introducing"], n_fixes=lab["n_fixes"],
                             django_regression=regression.get(r["pr_number"]),
                             actual_effort=comp[id(r)], predicted_effort=float(p),
                             lines_changed=(r.get("additions") or 0) + (r.get("deletions") or 0),
                             files_changed=r.get("files_changed") or 0, commit_count=r.get("commit_count") or 0,
                             complexity_delta=r.get("cyclomatic_delta_total") or 0,
                             risk_flag=int(bool(f3 or fb))))

    preds = ["actual_effort", "predicted_effort", "lines_changed", "files_changed", "commit_count",
             "complexity_delta", "risk_flag"]
    out = dict(window_days=WINDOW_DAYS, results={})
    groups = {name.split("=")[0]: [x for x in rows if x["repo"] == name.split("=")[0]] for name in args.repo}
    groups["pooled"] = rows
    for g, sub in groups.items():
        y = [x["bug_introducing"] for x in sub]
        print(f"\n{g}: {len(sub)} PRs, {sum(y)} bug-introducing ({100 * sum(y) / max(len(sub), 1):.0f}%)")
        print(f"  {'predictor':<20}{'AUC':>7}{'95% CI':>18}")
        res = {}
        for f in preds:
            s = [x[f] for x in sub]
            if sum(y) < 3 or sum(y) == len(y) or len(set(s)) < 2:
                print(f"  {f:<20}{'n/a':>7}")
                continue
            a, lo, hi = boot_auc(y, s)
            res[f] = dict(auc=a, ci=[lo, hi])
            print(f"  {f:<20}{a:>7.3f}   [{lo:.3f}, {hi:.3f}]")
        out["results"][g] = dict(n=len(sub), positives=sum(y), predictors=res)
    dj = [x for x in rows if x["repo"] == "django/django" and x["django_regression"] is not None]
    if dj:
        reg = [x for x in dj if x["django_regression"]]
        caught = sum(x["bug_introducing"] for x in reg)
        out["django_check"] = dict(maintainer_regressions=len(reg), also_flagged_by_szz=caught)
        print(f"\nDjango check: SZZ flags {caught} of the {len(reg)} PRs that maintainers named as a regression source")
    out["per_pr"] = rows
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

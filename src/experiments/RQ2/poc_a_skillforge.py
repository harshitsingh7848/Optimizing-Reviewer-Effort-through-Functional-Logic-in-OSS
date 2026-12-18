"""
RQ2 POC A: SkillForge-style hunk ranking by core-test coverage
==============================================================
Idea (SkillForge, Chen et al. 2026): the code that the core tests of a change
exercise is the code that matters most; rank those regions first.

Adaptation to Django PRs:
  core tests = test modules the PR itself adds or changes, plus test modules whose
               folder name matches a folder or file of a changed source file
               (django/core/mail/... -> tests/mail), skipping generic names
               (base, utils, __init__). At most 4 modules.
  For each PR (final head commit):
    1. check out the commit in a git worktree
    2. run the core tests under coverage with one context per test function
    3. score each hunk = number of distinct tests that execute its changed lines
    4. rank hunks by score (ties broken at random, averaged over 200 shuffles)
  Evaluate against hot-spot labels (label_hotspots.py): Top-1, Top-3, MRR.
  Baselines: random, largest hunk first.

Usage (Linux or WSL; needs a Django clone and `pip install coverage`):
  python poc_a_skillforge.py --labels data/hotspot_labels_django.json \
      --raw data/hotspot_raw_django.jsonl --django-repo /path/to/django \
      --worktree /tmp/wt --out results/poc_a_skillforge.json
Per-PR results are appended to <out>.jsonl so a stopped run resumes.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def sh(cmd, cwd=None, timeout=None, env=None):
    return subprocess.run(cmd, cwd=cwd, timeout=timeout, env=env, shell=isinstance(cmd, str),
                          capture_output=True, text=True)


def run_tests(cmd, cwd, env, timeout):
    """Run the test command with output to a file, not a pipe, and kill the whole
    process tree on timeout. With pipes, tests that start child processes (such as
    admin_scripts) can keep the pipe open after a timeout, so the run never returns
    (seen on Windows). Returns (returncode or None on timeout, last 2000 chars of output)."""
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False, encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            p.kill()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        rc = None
    log.flush()
    log.seek(0)
    out = log.read()[-2000:]
    log.close()
    return rc, out


def changed_lines(h):
    """New-side line numbers of added lines; for deletion-only hunks, the hunk's range."""
    new, out = h["start"], []
    for ln in h["code"].splitlines():
        if ln.startswith("+"):
            out.append(new)
            new += 1
        elif ln.startswith("-"):
            continue
        else:
            new += 1
    return out or list(range(h["start"], h["start"] + max(h["length"], 1)))


# folder or file names too generic to point at one test module
# (django/db/backends/base/ would otherwise pick tests/base, an unrelated test folder)
GENERIC = {"base", "utils", "__init__"}


def core_test_modules(raw_pr, test_dirs):
    mods = []
    for f in raw_pr["files"]:
        p = f["filename"]
        if p.startswith("tests/") and p.count("/") >= 2 and f["status"] != "removed":
            m = p.split("/")[1]
            if m in test_dirs and m not in mods:
                mods.append(m)
    for f in raw_pr["files"]:
        p = f["filename"]
        if not (p.startswith("django/") and p.endswith(".py")):
            continue
        parts = p[:-3].split("/")[1:]
        for comp in reversed(parts):
            if comp in GENERIC:
                continue
            for cand in (comp, f"{comp}_tests"):
                if cand in test_dirs and cand not in mods:
                    mods.append(cand)
                    break
            else:
                continue
            break
    return mods[:4]


def run_pr(pr, raw_pr, args):
    wt = args.worktree
    sha = pr["head_sha"]
    if sh(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=args.django_repo).returncode != 0:
        sh(["git", "fetch", "-q", "origin", f"pull/{pr['number']}/head"], cwd=args.django_repo, timeout=600)
    r = sh(["git", "checkout", "-q", "--force", "--detach", sha], cwd=wt, timeout=900)
    if r.returncode != 0:
        return dict(status="checkout_failed", error=r.stderr[-300:])
    test_dirs = set(os.listdir(os.path.join(wt, "tests")))
    mods = core_test_modules(raw_pr, test_dirs)
    if not mods:
        return dict(status="no_core_tests")

    tmp = tempfile.mkdtemp()
    data = os.path.join(tmp, "cov.dat")
    rc = os.path.join(tmp, "covrc")
    open(rc, "w").write(f"[run]\nsource = {os.path.join(wt, 'django')}\ndynamic_context = test_function\ndata_file = {data}\n")
    env = dict(os.environ, PYTHONPATH=wt)
    code, out = run_tests([sys.executable, "-m", "coverage", "run", f"--rcfile={rc}", "runtests.py", *mods,
                           "--parallel", "1", "-v", "0"], cwd=os.path.join(wt, "tests"), env=env,
                          timeout=args.timeout)
    if code is None:
        return dict(status="timeout", modules=mods)
    js = os.path.join(tmp, "cov.json")
    r2 = sh([sys.executable, "-m", "coverage", "json", f"--rcfile={rc}", "--show-contexts", "-o", js], env=env)
    if r2.returncode != 0 or not os.path.exists(js):
        return dict(status="tests_failed", modules=mods, error=(out or r2.stderr)[-300:])
    cov = json.load(open(js))["files"]
    by_rel = {os.path.relpath(k, wt).replace(os.sep, "/"): v for k, v in cov.items()}

    scores = []
    for h in pr["hunks"]:
        ctx = by_rel.get(h["path"], {}).get("contexts", {})
        tests = set()
        for ln in changed_lines(h):
            for c in ctx.get(str(ln), []):
                if c:
                    tests.add(c)
        scores.append(len(tests))
    return dict(status="ok", modules=mods, scores=scores,
                tests_run=len({c for f in cov.values() for cs in f.get("contexts", {}).values() for c in cs if c}))


def rank_metrics(scores, labels, shuffles=200, seed=0):
    """Expected Top-1, Top-3, MRR when hunks are sorted by score, ties broken at random."""
    rng = random.Random(seed)
    idx = list(range(len(scores)))
    t1 = t3 = mrr = 0.0
    for _ in range(shuffles):
        rng.shuffle(idx)
        order = sorted(idx, key=lambda i: -scores[i])
        ranks = [k for k, i in enumerate(order, 1) if labels[i]]
        t1 += ranks[0] == 1
        t3 += ranks[0] <= 3
        mrr += 1 / ranks[0]
    return t1 / shuffles, t3 / shuffles, mrr / shuffles


def summarize(rows):
    out = {}
    for name in rows[0]["metrics"]:
        vals = [r["metrics"][name] for r in rows]
        out[name] = {k: round(sum(v[i] for v in vals) / len(vals), 3) for i, k in enumerate(["top1", "top3", "mrr"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/hotspot_labels_django.json")
    ap.add_argument("--raw", default="data/hotspot_raw_django.jsonl")
    ap.add_argument("--django-repo", required=True)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--out", default="results/poc_a_skillforge.json")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    # absolute paths: tests run from inside <worktree>/tests, so relative paths would break
    args.django_repo = os.path.abspath(args.django_repo)
    args.worktree = os.path.abspath(args.worktree)

    prs = [p for p in json.load(open(args.labels, encoding="utf-8")) if p["usable"]]
    raw = {json.loads(l)["number"]: json.loads(l) for l in open(args.raw, encoding="utf-8")}
    if args.limit:
        prs = prs[:args.limit]
    if not os.path.exists(args.worktree):
        sh(["git", "worktree", "add", "-q", "--detach", args.worktree], cwd=args.django_repo)

    part = args.out + "l"
    done = {json.loads(l)["number"] for l in open(part)} if os.path.exists(part) else set()
    for k, pr in enumerate(prs, 1):
        if pr["number"] in done:
            continue
        res = run_pr(pr, raw[pr["number"]], args)
        res["number"] = pr["number"]
        print(f"[{k}/{len(prs)}] #{pr['number']} {res['status']} {res.get('modules', '')} "
              f"scores={res.get('scores', '')}", flush=True)
        with open(part, "a") as f:
            f.write(json.dumps(res) + "\n")

    results = {json.loads(l)["number"]: json.loads(l) for l in open(part)}
    rows, status = [], {}
    for pr in prs:
        res = results.get(pr["number"], {"status": "missing"})
        status[res["status"]] = status.get(res["status"], 0) + 1
        if res["status"] != "ok":
            continue
        labels = [h["hotspot"] for h in pr["hunks"]]
        size = [h["added"] + h["removed"] for h in pr["hunks"]]
        rows.append(dict(number=pr["number"], n_hunks=len(labels), n_hotspots=sum(labels),
                         scores=res["scores"], labels=labels, metrics={
                             "random": rank_metrics([0] * len(labels), labels),
                             "largest_hunk": rank_metrics(size, labels),
                             "poc_a_core_test_coverage": rank_metrics(res["scores"], labels)}))
    summary = summarize(rows) if rows else {}
    covered = sum(any(s > 0 for s in r["scores"]) for r in rows)
    json.dump(dict(status_counts=status, prs_evaluated=len(rows),
                   prs_with_any_covered_hunk=covered, summary=summary, per_pr=rows),
              open(args.out, "w"), indent=1)
    print(json.dumps(dict(status_counts=status, prs_evaluated=len(rows),
                          prs_with_any_covered_hunk=covered, summary=summary), indent=1))


if __name__ == "__main__":
    main()

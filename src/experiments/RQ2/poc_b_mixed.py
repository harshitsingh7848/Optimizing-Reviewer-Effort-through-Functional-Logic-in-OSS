"""
RQ2 POC B: mixed signals for ranking the hunks of a PR
=====================================================
One test run per PR (same core tests as POC A, see poc_a_skillforge.py, minus
gis_tests and postgres_tests, which cannot run on SQLite), saving
which test runs which changed line. Signals per hunk:

  coverage_count  number of core tests that run the hunk's changed lines
                  (POC A's score, recomputed from the same run)
  ochiai          Ochiai suspiciousness (Abreu et al. 2006). A PR has no failing
                  tests, so the PR's own new or changed tests play that role:
                  ef / sqrt(F * (ef + ep)), F = number of PR tests, ef = PR tests
                  running the hunk, ep = other tests running it
  test_gap        1 if no test runs the hunk (Haas et al. 2025: untested changes
                  need attention), else 0
  text_sim        TF-IDF cosine between the PR title + description and the hunk's
                  code (BugLocator, Zhou et al. 2012); identifiers split on
                  camelCase and snake_case
  role            the hunk's role in the code (Wyrich et al. ICPC 2025):
                  3 = entry point (adds or changes the definition line of a public
                  function or method), 2 = branch (adds if/elif/else/try/except/
                  match lines), 1 = other logic, 0 = utility (only private _helpers
                  or utils modules)
  combined_rank   unsupervised: mean of the per-PR ranks of the five signals
  combined_lr     learning to rank (Ye et al. 2014): logistic regression on the five
                  signals (z-scored within each PR), trained with 5-fold
                  cross-validation grouped by PR, so a PR is never scored by a
                  model that saw it

Baselines: random order and largest hunk first. Metrics: Top-1, Top-3, MRR.

Usage (same setup as POC A):
  python src/experiments/RQ2/poc_b_mixed.py --django-repo ..\\django --worktree ..\\django_wt
Per-PR signals go to <out>.jsonl (resumable). Rerunning with --eval-only
re-evaluates from that file without running tests again (used for the ablation).
"""
import argparse
import ast
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("poc_a", os.path.join(HERE, "poc_a_skillforge.py"))
poc_a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poc_a)

DB_ONLY = {"gis_tests", "postgres_tests"}
SIGNALS = ["coverage_count", "ochiai", "test_gap", "text_sim", "role"]
BRANCH = re.compile(r"^\+\s*(if |elif |else\s*:|try\s*:|except\b|finally\s*:|match |case )")
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
STOP = set("the a an and or of to in for on is are be this that with as by it from at not no "
           "self cls def return none true false import if else elif".split())


# ----------------------------------------------------------------------------
# text similarity
# ----------------------------------------------------------------------------

def tokens(text):
    out = []
    for t in TOKEN.findall(text or ""):
        for p in re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", t).replace("_", " ").split():
            p = p.lower()
            if len(p) > 2 and p not in STOP:
                out.append(p)
    return out


def tfidf_cosine(query, docs):
    """Cosine between query and each doc, idf computed over the PR's hunks."""
    dtoks = [tokens(d) for d in docs]
    n = len(docs)
    df = {}
    for t in dtoks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}

    def vec(toks):
        v = {}
        for w in toks:
            if w in idf:
                v[w] = v.get(w, 0) + idf[w]
        return v
    q = vec(tokens(query))
    qn = math.sqrt(sum(x * x for x in q.values())) or 1
    out = []
    for t in dtoks:
        v = vec(t)
        vn = math.sqrt(sum(x * x for x in v.values())) or 1
        out.append(sum(q.get(w, 0) * x for w, x in v.items()) / (qn * vn))
    return out


# ----------------------------------------------------------------------------
# hunk role
# ----------------------------------------------------------------------------

def def_ranges(path):
    """(start, end, name, is_top_or_method) for every function in the file."""
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except Exception:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.lineno, getattr(node, "end_lineno", node.lineno), node.name))
    return out


def role(hunk, defs):
    lines = poc_a.changed_lines(hunk)
    added = [l for l in hunk["code"].splitlines() if l.startswith("+")]
    enclosing = [d for d in defs if any(d[0] <= ln <= d[1] for ln in lines)]
    names = [d[2] for d in enclosing]
    utility = (hunk["path"].rsplit("/", 1)[-1].startswith(("utils", "_"))
               or (names and all(n.startswith("_") and not n.startswith("__") for n in names)))
    if any(re.match(r"^\+\s*(async\s+)?def\s+[a-zA-Z]", l) for l in added):
        r = 3
    elif any(BRANCH.match(l) for l in added):
        r = 2
    else:
        r = 1
    if utility and r != 2:
        r = 0
    return r


# ----------------------------------------------------------------------------
# one PR: run tests once, compute all signals
# ----------------------------------------------------------------------------

def run_pr(pr, raw_pr, args):
    wt = args.worktree
    sha = pr["head_sha"]
    if poc_a.sh(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=args.django_repo).returncode != 0:
        poc_a.sh(["git", "fetch", "-q", "origin", f"pull/{pr['number']}/head"], cwd=args.django_repo, timeout=600)
    r = poc_a.sh(["git", "checkout", "-q", "--force", "--detach", sha], cwd=wt, timeout=900)
    if r.returncode != 0:
        return dict(status="checkout_failed")
    test_dirs = set(os.listdir(os.path.join(wt, "tests")))
    # gis_tests and postgres_tests need GIS / PostgreSQL; on SQLite they can abort the whole run
    mods = [m for m in poc_a.core_test_modules(raw_pr, test_dirs) if m not in DB_ONLY]

    # PR's own tests: dotted module prefixes of changed test files (tests/x/y.py -> x.y)
    pr_test_prefixes = []
    for f in raw_pr["files"]:
        p = f["filename"]
        if p.startswith("tests/") and p.endswith(".py") and f["status"] != "removed":
            pr_test_prefixes.append(p[len("tests/"):-3].replace("/", ".") + ".")

    ctx_by_file = {}
    if mods:
        tmp = tempfile.mkdtemp()
        data = os.path.join(tmp, "cov.dat")
        rc = os.path.join(tmp, "covrc")
        open(rc, "w").write(f"[run]\nsource = {os.path.join(wt, 'django')}\n"
                            f"dynamic_context = test_function\ndata_file = {data}\n")
        env = dict(os.environ, PYTHONPATH=wt)
        code, _ = poc_a.run_tests([sys.executable, "-m", "coverage", "run", f"--rcfile={rc}", "runtests.py",
                                   *mods, "--parallel", "1", "-v", "0"], cwd=os.path.join(wt, "tests"),
                                  env=env, timeout=args.timeout)
        if code is None:
            return dict(status="timeout", modules=mods)
        js = os.path.join(tmp, "cov.json")
        poc_a.sh([sys.executable, "-m", "coverage", "json", f"--rcfile={rc}", "--show-contexts", "-o", js], env=env)
        if os.path.exists(js):
            for k, v in json.load(open(js))["files"].items():
                ctx_by_file[os.path.relpath(k, wt).replace(os.sep, "/")] = v.get("contexts", {})

    # tests = contexts whose first part is a test folder (drops django-internal names)
    def is_test(c):
        return c and c.split(".", 1)[0] in test_dirs

    all_tests = {c for f in ctx_by_file.values() for cs in f.values() for c in cs if is_test(c)}
    pr_tests = {c for c in all_tests if any(c.startswith(p) for p in pr_test_prefixes)}
    F = len(pr_tests)

    hunks = pr["hunks"]
    query = f"{pr['title']}\n{poc_a_clean(pr.get('body'))}"
    sims = tfidf_cosine(query, [h["code"] for h in hunks])
    defs_cache = {}
    rows = []
    for h, sim in zip(hunks, sims):
        ctx = ctx_by_file.get(h["path"], {})
        tests = set()
        for ln in poc_a.changed_lines(h):
            tests.update(c for c in ctx.get(str(ln), []) if is_test(c))
        ef = len(tests & pr_tests)
        ep = len(tests - pr_tests)
        ochiai = ef / math.sqrt(F * (ef + ep)) if F and (ef + ep) else 0.0
        if h["path"] not in defs_cache:
            defs_cache[h["path"]] = def_ranges(os.path.join(wt, h["path"]))
        rows.append(dict(coverage_count=len(tests), ochiai=round(ochiai, 4),
                         test_gap=int(len(tests) == 0), text_sim=round(sim, 4),
                         role=role(h, defs_cache[h["path"]])))
    return dict(status="ok" if mods else "no_core_tests", modules=mods, n_tests=len(all_tests),
                n_pr_tests=F, signals=rows)


def poc_a_clean(body):
    body = re.sub(r"<!--.*?-->", " ", body or "", flags=re.S)
    return re.sub(r"^\s*[-*]\s*\[[ xX]\].*$", " ", body, flags=re.M)


# ----------------------------------------------------------------------------
# combination and evaluation
# ----------------------------------------------------------------------------

def per_pr_ranks(values):
    order = np.argsort(np.argsort(-np.array(values, dtype=float), kind="stable"), kind="stable")
    return order.astype(float)


def zscore(col):
    col = np.array(col, dtype=float)
    s = col.std()
    return (col - col.mean()) / s if s else np.zeros_like(col)


def combined_lr(prs_rows, features, folds=5, seed=42):
    """Logistic regression trained on other PRs (grouped CV); returns scores per PR."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X, y, g = [], [], []
    for k, row in enumerate(prs_rows):
        Z = np.column_stack([zscore([s[f] for s in row["signals"]]) for f in features])
        X.append(Z)
        y += row["labels"]
        g += [k] * len(row["labels"])
    X = np.vstack(X)
    y = np.array(y)
    g = np.array(g)
    score = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X[tr], y[tr])
        score[te] = m.decision_function(X[te])
    out, i = [], 0
    for row in prs_rows:
        n = len(row["labels"])
        out.append(list(score[i:i + n]))
        i += n
    return out


def evaluate(prs, results, signal_sets=None):
    rows = []
    for pr in prs:
        res = results.get(pr["number"])
        if not res or res["status"] != "ok":
            continue
        rows.append(dict(number=pr["number"], labels=[h["hotspot"] for h in pr["hunks"]],
                         size=[h["added"] + h["removed"] for h in pr["hunks"]], signals=res["signals"]))
    methods = {"random": lambda r: [0] * len(r["labels"]),
               "largest_hunk": lambda r: r["size"]}
    for f in SIGNALS:
        methods[f] = (lambda f: lambda r: [s[f] for s in r["signals"]])(f)
    methods["combined_rank"] = lambda r: list(-np.mean(
        [per_pr_ranks([s[f] for s in r["signals"]]) for f in SIGNALS], axis=0))
    lr_sets = signal_sets or {"combined_lr": SIGNALS}
    lr_scores = {name: combined_lr(rows, feats) for name, feats in lr_sets.items()}
    summary = {}
    for name in list(methods) + list(lr_scores):
        vals = []
        for k, r in enumerate(rows):
            sc = lr_scores[name][k] if name in lr_scores else methods[name](r)
            vals.append(poc_a.rank_metrics(sc, r["labels"]))
        summary[name] = {m: round(float(np.mean([v[i] for v in vals])), 3)
                         for i, m in enumerate(["top1", "top3", "mrr"])}
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/hotspot_labels_django.json")
    ap.add_argument("--raw", default="data/hotspot_raw_django.jsonl")
    ap.add_argument("--django-repo")
    ap.add_argument("--worktree")
    ap.add_argument("--out", default="results/poc_b_mixed.json")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    prs = [p for p in json.load(open(args.labels, encoding="utf-8")) if p["usable"]]
    if args.limit:
        prs = prs[:args.limit]
    part = args.out + "l"

    if not args.eval_only:
        if not (args.django_repo and args.worktree):
            sys.exit("--django-repo and --worktree are required unless --eval-only")
        args.django_repo = os.path.abspath(args.django_repo)
        args.worktree = os.path.abspath(args.worktree)
        raw = {}
        for l in open(args.raw, encoding="utf-8"):
            d = json.loads(l)
            raw[d["number"]] = d
        if not os.path.exists(args.worktree):
            poc_a.sh(["git", "worktree", "add", "-q", "--detach", args.worktree], cwd=args.django_repo)
        done = {json.loads(l)["number"] for l in open(part)} if os.path.exists(part) else set()
        for k, pr in enumerate(prs, 1):
            if pr["number"] in done:
                continue
            res = run_pr(pr, raw[pr["number"]], args)
            res["number"] = pr["number"]
            sig = [(s["coverage_count"], s["ochiai"], s["role"]) for s in res.get("signals", [])][:4]
            print(f"[{k}/{len(prs)}] #{pr['number']} {res['status']} tests={res.get('n_tests', 0)} "
                  f"pr_tests={res.get('n_pr_tests', 0)} (cov, ochiai, role)={sig}", flush=True)
            with open(part, "a") as f:
                f.write(json.dumps(res) + "\n")

    results = {json.loads(l)["number"]: json.loads(l) for l in open(part)}
    status = {}
    for pr in prs:
        s = results.get(pr["number"], {"status": "missing"})["status"]
        status[s] = status.get(s, 0) + 1
    rows, summary = evaluate(prs, results)
    out = dict(status_counts=status, prs_evaluated=len(rows), summary=summary,
               per_pr=[dict(number=r["number"], labels=r["labels"], signals=r["signals"]) for r in rows])
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(dict(status_counts=status, prs_evaluated=len(rows), summary=summary), indent=1))


if __name__ == "__main__":
    main()

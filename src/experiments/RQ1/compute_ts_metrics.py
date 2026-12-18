"""
RQ1 Task 35: code metrics for TypeScript/JavaScript PRs (VS Code)
=================================================================
collect_dataset.py computes the three code metrics only for .py files (radon and
Python's ast), so they are 0 for every VS Code PR. This script fills them in for
.ts/.tsx/.js/.jsx files, mirroring the Python definitions as closely as possible:

  cyclomatic_delta_total  sum over changed files of (after - before) total
                          cyclomatic complexity (lizard, sum over functions;
                          radon sums over functions and classes)
  max_nesting_depth       max over changed files of the deepest control-structure
                          nesting in the after version (lizard "nd" extension)
  logic_density_total     mean over changed files of logic lines / non-blank lines
                          in the after version. Logic line = a line with if, for,
                          while, try, catch, switch, case, return, &&, ||, or a
                          comparison (===, !==, ==, !=, <=, >=). This is a text
                          approximation of the Python AST version.

File contents come from git: each PR is mapped to its merge or squash commit on
main ("(#N)" or "Merge pull request #N"); before = first parent, after = commit.
Only files listed in the PR's stored diff are used (the same first-30-files limit
as collect_dataset.py).

Setup (once): a history-only clone of VS Code, no file contents, from Sept 25, 2026:
  git clone --filter=blob:none --no-checkout --single-branch --branch main
      --shallow-since=2026-09-25 https://github.com/microsoft/vscode.git vscode
Usage:
  python src/experiments/RQ1/compute_ts_metrics.py --repo-dir ..\vscode
Writes data/pr_dataset_multi_repo_ts.json (the dataset with VS Code metrics filled in).
"""
import argparse
import json
import os
import re
import subprocess
import time

import lizard

EXTS = lizard.get_extensions(["nd"])
TS_FILE = re.compile(r"\.(tsx?|jsx?)$")
LOGIC = re.compile(r"\b(if|for|while|try|catch|switch|case|return)\b|&&|\|\||===|!==|==|!=|<=|>=")


NO_LAZY = dict(os.environ, GIT_NO_LAZY_FETCH="1")  # never fetch one file at a time over the network


def blob(repo, commit, path):
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, capture_output=True, env=NO_LAZY)
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""


def metrics(path, code):
    if not code.strip():
        return 0, 0, None
    res = lizard.FileAnalyzer(EXTS).analyze_source_code(path, code)
    cc = sum(f.cyclomatic_complexity for f in res.function_list)
    nd = max((getattr(f, "max_nesting_depth", 0) or 0 for f in res.function_list), default=0)
    lines = [l for l in code.splitlines() if l.strip()]
    ld = sum(bool(LOGIC.search(l)) for l in lines) / len(lines) if lines else 0.0
    return cc, nd, ld


def pr_commit_map(repo, numbers):
    log = subprocess.run(["git", "log", "--format=%H%x09%P%x09%s"], cwd=repo,
                         capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
    out = {}
    for line in log.split("\n"):        # not splitlines(): some subjects contain U+2028 and similar
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        h, parents, s = parts
        for n in re.findall(r"\(#(\d+)\)\s*$", s) + re.findall(r"^Merge pull request #(\d+)", s):
            n = int(n)
            if n in numbers and n not in out and parents:
                out[n] = (h, parents.split()[0])
    return out


def prefetch(repo, cmap, recs, repo_name):
    """Download all needed file versions in batches (a blob-less clone fetches them one
    at a time otherwise, which is very slow)."""
    need = {}
    for r in recs:
        if r["repo"] != repo_name or r["pr_number"] not in cmap:
            continue
        paths = [p for p in re.findall(r"^\+\+\+ b/(\S+)", r.get("diff") or "", re.M) if TS_FILE.search(p)]
        for c in cmap[r["pr_number"]]:
            if paths:
                need.setdefault(c, set()).update(paths)
    blobs = set()
    for c, paths in need.items():
        out = subprocess.run(["git", "ls-tree", c, "--", *sorted(paths)], cwd=repo,
                             capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
        for line in out.splitlines():
            blobs.add(line.split("\t", 1)[0].split()[2])
    blobs = sorted(blobs)
    print(f"Fetching {len(blobs)} file versions in batches of 500 ...", flush=True)
    for i in range(0, len(blobs), 500):
        subprocess.run(["git", "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "--no-tags",
                        "--filter=blob:none", "origin", *blobs[i:i + 500]], cwd=repo)
        print(f"  {min(i + 500, len(blobs))}/{len(blobs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--repo-name", default="microsoft/vscode")
    ap.add_argument("--out", default="data/pr_dataset_multi_repo_ts.json")
    args = ap.parse_args()

    recs = json.load(open(args.dataset, encoding="utf-8"))
    target = {r["pr_number"] for r in recs if r["repo"] == args.repo_name}
    cmap = pr_commit_map(args.repo_dir, target)
    prefetch(args.repo_dir, cmap, recs, args.repo_name)
    done = nofile = seen = 0
    t0 = time.time()
    print("Computing metrics ...", flush=True)
    for r in recs:
        if r["repo"] != args.repo_name:
            continue
        seen += 1
        if seen % 50 == 0:
            print(f"  {seen}/{len(target)} PRs ({time.time() - t0:.0f}s)", flush=True)
        r["ts_metrics_source"] = "missing_commit"
        if r["pr_number"] not in cmap:
            continue
        after_c, before_c = cmap[r["pr_number"]]
        paths = [p for p in re.findall(r"^\+\+\+ b/(\S+)", r.get("diff") or "", re.M) if TS_FILE.search(p)]
        if not paths:
            r["ts_metrics_source"] = "no_ts_files"
            nofile += 1
            continue
        delta, nest, lds = 0, 0, []
        for p in paths:
            b_cc, _, _ = metrics(p, blob(args.repo_dir, before_c, p))
            a_cc, a_nd, a_ld = metrics(p, blob(args.repo_dir, after_c, p))
            delta += a_cc - b_cc
            nest = max(nest, a_nd)
            if a_ld is not None:
                lds.append(a_ld)
        r["cyclomatic_delta_total"] = delta
        r["max_nesting_depth"] = nest
        r["logic_density_total"] = sum(lds) / len(lds) if lds else 0.0
        r["ts_metrics_source"] = "lizard"
        done += 1
    json.dump(recs, open(args.out, "w", encoding="utf-8"))
    print(f"{args.repo_name}: {len(target)} PRs, commit found {len(cmap)}, metrics computed {done}, "
          f"no TS/JS files {nofile}")


if __name__ == "__main__":
    main()

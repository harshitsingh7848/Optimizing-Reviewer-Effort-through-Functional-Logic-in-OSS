"""
RQ1 Task 29: size features as they were at the first review
===========================================================
The RQ1 features commit_count, additions, deletions and files_changed are taken at
merge, so they include changes made in response to review. This script recomputes
them at the moment of the first review, for every PR in the RQ1 dataset.

First review = earliest of: a submitted review, an inline review comment, or a PR
conversation comment, by someone other than the PR author and not a bot. No review:
the at-merge values are kept (nothing changed during review).

Pre-review values:
  commits_pre          commits whose committer date is at or before the first review
  additions_pre,       totals of the compare between the PR base and the last such
  deletions_pre,       commit (GitHub compare API; at most 300 files are listed)
  files_changed_pre
  history_rewritten    True when commits exist but none is dated before the first
                       review (force-push or rebase rewrote the dates); the first
                       commit is then used, so values are approximate
Also saved: commits_pre_by_author_date (author dates survive a rebase).

Usage (PowerShell, with your token in the environment as for the hot-spot collector):
  $env:GITHUB_TOKEN = "<your token>"        # never paste the token into chat
  python src/experiments/RQ1/collect_prereview_features.py
Output: data/prereview_features.jsonl (one line per PR; rerun to resume).
About 6 API calls per PR, so roughly 15,000 calls: 3 to 4 hours at 5,000 calls/hour.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import requests

API = "https://api.github.com"
BOT_MARKERS = ("bot", "dependabot", "github-actions", "renovate", "codecov")


class GitHub:
    def __init__(self, token):
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/vnd.github+json",
                               "Authorization": f"Bearer {token}",
                               "X-GitHub-Api-Version": "2022-11-28"})
        self.calls = 0

    def _wait_if_needed(self, resp):
        remaining = int(resp.headers.get("X-RateLimit-Remaining", "1000"))
        if remaining < 50:
            reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(0, reset - time.time()) + 5
            print(f"    rate limit low ({remaining}); sleeping {wait:.0f}s", flush=True)
            time.sleep(wait)

    def get(self, url, params=None, retries=4):
        for attempt in range(retries):
            try:
                r = self.s.get(url, params=params, timeout=60)
                self.calls += 1
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 403 and "rate limit" in r.text.lower():
                self._wait_if_needed(r)
                continue
            if r.status_code in (502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (404, 422):
                return None, r
            r.raise_for_status()
            self._wait_if_needed(r)
            return r.json(), r
        raise RuntimeError(f"GET failed after {retries} tries: {url}")

    def get_all(self, url, max_pages=10):
        out = []
        for page in range(1, max_pages + 1):
            data, r = self.get(url, {"per_page": 100, "page": page})
            if not data:
                break
            out.extend(data)
            if 'rel="next"' not in r.headers.get("Link", ""):
                break
        return out


def is_bot(login):
    login = (login or "").lower()
    return any(m in login for m in BOT_MARKERS)


def ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if s else None


def first_review_time(author, reviews, review_comments, issue_comments):
    times = []
    for rv in reviews:
        if rv.get("submitted_at") and (rv.get("user") or {}).get("login") not in (author, None) \
                and not is_bot((rv.get("user") or {}).get("login")):
            times.append(ts(rv["submitted_at"]))
    for c in review_comments + issue_comments:
        login = (c.get("user") or {}).get("login")
        if login and login != author and not is_bot(login):
            times.append(ts(c["created_at"]))
    return min(times) if times else None


def prereview(gh, repo, number):
    pr, _ = gh.get(f"{API}/repos/{repo}/pulls/{number}")
    if not pr:
        return dict(status="pr_not_found")
    author = (pr.get("user") or {}).get("login")
    final = dict(commits=pr.get("commits"), additions=pr.get("additions"),
                 deletions=pr.get("deletions"), files_changed=pr.get("changed_files"))
    reviews = gh.get_all(f"{API}/repos/{repo}/pulls/{number}/reviews")
    rcomments = gh.get_all(f"{API}/repos/{repo}/pulls/{number}/comments")
    icomments = gh.get_all(f"{API}/repos/{repo}/issues/{number}/comments")
    first = first_review_time(author, reviews, rcomments, icomments)
    out = dict(status="ok", first_review_at=first.isoformat() if first else None, final=final)
    if first is None:
        out.update(commits_pre=final["commits"], additions_pre=final["additions"],
                   deletions_pre=final["deletions"], files_changed_pre=final["files_changed"],
                   commits_pre_by_author_date=final["commits"], history_rewritten=False, no_review=True)
        return out
    commits = gh.get_all(f"{API}/repos/{repo}/pulls/{number}/commits", max_pages=3)
    before = [c for c in commits
              if (d := ts(((c.get("commit") or {}).get("committer") or {}).get("date"))) and d <= first]
    by_author = [c for c in commits
                 if (d := ts(((c.get("commit") or {}).get("author") or {}).get("date"))) and d <= first]
    rewritten = bool(commits) and not before
    chosen = (before[-1] if before else (commits[0] if commits else None))
    out.update(commits_pre=len(before) if before else (1 if commits else 0),
               commits_pre_by_author_date=len(by_author), history_rewritten=rewritten, no_review=False)
    if chosen is None:
        out.update(additions_pre=None, deletions_pre=None, files_changed_pre=None)
        return out
    if chosen["sha"] == pr["head"]["sha"]:
        out.update(additions_pre=final["additions"], deletions_pre=final["deletions"],
                   files_changed_pre=final["files_changed"])
        return out
    cmp, _ = gh.get(f"{API}/repos/{repo}/compare/{pr['base']['sha']}...{chosen['sha']}")
    files = (cmp or {}).get("files") or []
    out.update(additions_pre=sum(f.get("additions", 0) for f in files),
               deletions_pre=sum(f.get("deletions", 0) for f in files),
               files_changed_pre=len(files), compare_files_capped=len(files) >= 300)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--out", default="data/prereview_features.jsonl")
    args = ap.parse_args()
    token = (os.environ.get("GITHUB_TOKEN") or "").strip().strip("\"'")
    print(f"GITHUB_TOKEN: starts with {token[:11]!r}, length {len(token)}" if token else "GITHUB_TOKEN: not set")
    if not token:
        sys.exit("Set GITHUB_TOKEN first.")
    gh = GitHub(token)
    recs = json.load(open(args.dataset, encoding="utf-8"))
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            d = json.loads(l)
            done.add((d["repo"], d["pr_number"]))
    t0 = time.time()
    for k, r in enumerate(recs, 1):
        key = (r["repo"], r["pr_number"])
        if key in done:
            continue
        try:
            res = prereview(gh, *key)
        except Exception as e:  # keep going; the PR can be retried by rerunning
            print(f"[{k}/{len(recs)}] {key} error: {e}", flush=True)
            continue
        res.update(repo=key[0], pr_number=key[1])
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        print(f"[{k}/{len(recs)}] {key[0]}#{key[1]} commits {res.get('commits_pre')}/{(res.get('final') or {}).get('commits')} "
              f"add {res.get('additions_pre')}/{(res.get('final') or {}).get('additions')}"
              f"{' (rewritten)' if res.get('history_rewritten') else ''}  calls={gh.calls} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

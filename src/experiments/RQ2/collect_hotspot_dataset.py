r"""
Collect a Django PR dataset for RQ2 (hot-spot hunks) and pre-review features
============================================================================
Feeds: Task 2 (SkillForge + mixed POCs), Task 4 (hot-spot ground truth),
       Task 29 (features as of the first review), Task 8 (AI disclosure).

For every merged Django PR that changes at least MIN_SRC_FILES Python files
under django/, it saves the RAW data needed later (labelling is done by a
separate script, so nothing has to be re-fetched if the labelling changes):

  - PR details: number, title, body, author, created/merged times,
    base and head SHAs
  - all changed files with patches (paginated: no 30-file limit)
  - all commits with author/committer dates
  - all inline review comments (path, line, original_line, commit ids,
    diff_hunk, author, time)
  - all reviews (state, author, submitted time) and issue-comment count
  - the "under review" snapshot: the last commit pushed before the first
    review, and the comparison from that snapshot to the final head
    (= what changed DURING review)

Output: one JSON object per line in --out (JSON Lines), checkpointed after
every PR, so the script can be stopped and resumed at any time.

Usage (PowerShell, from the project root, inside .venv):
  pip install requests
  $env:GITHUB_TOKEN = "<your token>"        # never paste the token into chat
  python src\experiments\RQ2\collect_hotspot_dataset.py --target 250

Rate limit: a token allows 5,000 API calls per hour. The script waits
automatically when it runs low. Expect roughly 8 to 12 calls per kept PR.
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


# ---------------------------------------------------------------------------
# HTTP helpers with rate-limit handling and pagination
# ---------------------------------------------------------------------------

class GitHub:
    def __init__(self, token):
        self.s = requests.Session()
        self.s.headers.update({
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        })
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
            except requests.RequestException as e:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 403 and "rate limit" in r.text.lower():
                self._wait_if_needed(r)
                continue
            if r.status_code in (502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 404:
                return None, r
            r.raise_for_status()
            self._wait_if_needed(r)
            return r.json(), r
        raise RuntimeError(f"GET failed after {retries} tries: {url}")

    def get_all(self, url, params=None, max_pages=30):
        params = dict(params or {})
        params["per_page"] = 100
        out = []
        for page in range(1, max_pages + 1):
            params["page"] = page
            data, r = self.get(url, params)
            if not data:
                break
            out.extend(data)
            if 'rel="next"' not in r.headers.get("Link", ""):
                break
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_bot(login):
    login = (login or "").lower()
    return any(m in login for m in BOT_MARKERS)


def ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if s else None


def is_src_py(path):
    return path.startswith("django/") and path.endswith(".py")


def under_review_commit(commits, first_review_time):
    """Last commit whose committer date is at or before the first review.
    Falls back to the first commit when dates are missing or all are later
    (e.g. after a force-push that rewrote history)."""
    if not commits:
        return None
    if first_review_time is None:
        return commits[-1]["sha"]          # no review: final == under review
    chosen = commits[0]["sha"]
    for c in commits:
        d = ts(((c.get("commit") or {}).get("committer") or {}).get("date"))
        if d and d <= first_review_time:
            chosen = c["sha"]
    return chosen


def slim_comment(c):
    keys = ["id", "path", "line", "original_line", "start_line", "original_start_line",
            "side", "commit_id", "original_commit_id", "diff_hunk", "created_at",
            "in_reply_to_id", "position", "original_position", "subject_type"]
    out = {k: c.get(k) for k in keys}
    out["user"] = (c.get("user") or {}).get("login")
    out["body_words"] = len((c.get("body") or "").split())
    return out


def slim_file(f):
    return {k: f.get(k) for k in ["filename", "status", "additions", "deletions",
                                  "changes", "patch", "previous_filename"]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="django/django")
    ap.add_argument("--target", type=int, default=250,
                    help="number of kept PRs to collect (after filters)")
    ap.add_argument("--min-src-files", type=int, default=1,
                    help="min changed .py files under django/")
    ap.add_argument("--min-src-hunks", type=int, default=2,
                    help="min diff hunks in those files (need >=2 to rank)")
    ap.add_argument("--max-pages", type=int, default=60,
                    help="max pages of closed PRs to scan (100 PRs per page)")
    ap.add_argument("--out", default="data/hotspot_raw_django.jsonl")
    args = ap.parse_args()

    token = (os.environ.get("GITHUB_TOKEN") or "").strip().strip("\"'")
    print(f"GITHUB_TOKEN: starts with {token[:11]!r}, length {len(token)}" if token else "GITHUB_TOKEN: not set")
    if not token:
        sys.exit("Set the GITHUB_TOKEN environment variable first.")
    gh = GitHub(token)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["number"])
                except Exception:
                    pass
    kept = len(done)
    print(f"Resuming with {kept} PRs already saved in {args.out}")

    base = f"{API}/repos/{args.repo}"
    scanned = skipped = 0

    for page in range(1, args.max_pages + 1):
        if kept >= args.target:
            break
        prs, _ = gh.get(f"{base}/pulls", {"state": "closed", "per_page": 100,
                                          "page": page, "sort": "created",
                                          "direction": "desc"})
        if not prs:
            break
        print(f"Page {page}: {len(prs)} PRs (kept {kept}/{args.target}, API calls {gh.calls})",
              flush=True)

        for pr in prs:
            if kept >= args.target:
                break
            n = pr["number"]
            scanned += 1
            if n in done or not pr.get("merged_at") or pr.get("draft"):
                continue
            if is_bot((pr.get("user") or {}).get("login")):
                skipped += 1
                continue

            # 1) files first: cheapest filter
            files = gh.get_all(f"{base}/pulls/{n}/files")
            src = [f for f in files if is_src_py(f.get("filename", ""))]
            n_hunks = sum((f.get("patch") or "").count("\n@@") + (1 if (f.get("patch") or "").startswith("@@") else 0)
                          for f in src)
            if len(src) < args.min_src_files or n_hunks < args.min_src_hunks:
                skipped += 1
                continue

            # 2) review activity
            comments = gh.get_all(f"{base}/pulls/{n}/comments")
            reviews = gh.get_all(f"{base}/pulls/{n}/reviews")
            commits = gh.get_all(f"{base}/pulls/{n}/commits")
            details, _ = gh.get(f"{base}/pulls/{n}")
            if not details:
                skipped += 1
                continue
            author = (details.get("user") or {}).get("login")

            human_reviews = [r for r in reviews
                             if not is_bot((r.get("user") or {}).get("login"))
                             and (r.get("user") or {}).get("login") != author
                             and r.get("submitted_at")]
            human_comments = [c for c in comments
                              if not is_bot((c.get("user") or {}).get("login"))
                              and (c.get("user") or {}).get("login") != author]
            times = [ts(r["submitted_at"]) for r in human_reviews] + \
                    [ts(c["created_at"]) for c in human_comments if c.get("created_at")]
            first_review = min(times) if times else None

            # 3) what changed during review: snapshot under review -> final head
            ur_sha = under_review_commit(commits, first_review)
            head_sha = details["head"]["sha"]
            during_review = None
            if ur_sha and ur_sha != head_sha:
                cmp, _ = gh.get(f"{base}/compare/{ur_sha}...{head_sha}")
                if cmp:
                    during_review = {
                        "from": ur_sha, "to": head_sha,
                        "files": [slim_file(f) for f in cmp.get("files", [])],
                        "truncated_at_300_files": len(cmp.get("files", [])) >= 300,
                    }

            # 4) snapshot under review vs base (for pre-review features, Task 29)
            pre_review = None
            if ur_sha:
                cmpb, _ = gh.get(f"{base}/compare/{details['base']['sha']}...{ur_sha}")
                if cmpb:
                    pre_review = {
                        "sha": ur_sha,
                        "additions": sum(f.get("additions", 0) for f in cmpb.get("files", [])),
                        "deletions": sum(f.get("deletions", 0) for f in cmpb.get("files", [])),
                        "files_changed": len(cmpb.get("files", [])),
                        "commits_before_first_review": sum(
                            1 for c in commits
                            if first_review is None or
                            (ts(((c.get("commit") or {}).get("committer") or {}).get("date")) or first_review) <= first_review),
                    }

            record = {
                "repo": args.repo,
                "number": n,
                "title": details.get("title"),
                "body": details.get("body"),
                "author": author,
                "created_at": details.get("created_at"),
                "merged_at": details.get("merged_at"),
                "base_sha": details["base"]["sha"],
                "head_sha": head_sha,
                "merge_commit_sha": details.get("merge_commit_sha"),
                "issue_comment_count": details.get("comments", 0),
                "review_comment_count": details.get("review_comments", 0),
                "files": [slim_file(f) for f in files],
                "commits": [{"sha": c["sha"],
                             "author_date": ((c.get("commit") or {}).get("author") or {}).get("date"),
                             "committer_date": ((c.get("commit") or {}).get("committer") or {}).get("date"),
                             "message_first_line": ((c.get("commit") or {}).get("message") or "").split("\n")[0]}
                            for c in commits],
                "review_comments": [slim_comment(c) for c in comments],
                "reviews": [{"user": (r.get("user") or {}).get("login"), "state": r.get("state"),
                             "submitted_at": r.get("submitted_at"),
                             "body_words": len((r.get("body") or "").split())} for r in reviews],
                "first_review_at": first_review.strftime("%Y-%m-%dT%H:%M:%SZ") if first_review else None,
                "under_review_sha": ur_sha,
                "changed_during_review": during_review,
                "pre_review": pre_review,
                "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done.add(n)
            kept += 1
            print(f"  kept #{n}  ({kept}/{args.target})  src_files={len(src)} hunks={n_hunks} "
                  f"inline_comments={len(human_comments)} commits={len(commits)}", flush=True)

    print(f"\nDone. Kept {kept} PRs, scanned {scanned}, skipped {skipped}, API calls {gh.calls}.")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

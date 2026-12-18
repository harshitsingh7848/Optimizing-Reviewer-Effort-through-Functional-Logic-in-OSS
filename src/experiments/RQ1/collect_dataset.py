"""
Multi-Repo PR Dataset Collection
==================================
Collects 1000 valid PRs per repository and merges them into one dataset.
Applies the same filters as get_pull_request_data.py:
  - merged PRs only (no open/abandoned)
  - no bot PRs
  - no dependency-only PRs (bump/upgrade)
  - no doc-only PRs (no code file changes)
  - no empty diffs
  - minimum 2 commits

Also fetches social network features inline (participant_count,
comment_word_count, review_rounds) so you don't need a separate enrichment
pass afterwards.

Checkpoints every 100 PRs per repo so runs can be safely interrupted
and resumed.

Usage:
    python -m src.get_multi_repo_dataset \\
        --repos django/django microsoft/vscode scikit-learn/scikit-learn \\
        --per_repo 1000 \\
        --out data/pr_dataset_multi_repo.json

Date range (RQ3, Task 24): add --merged_from 2025-01-01 --merged_to 2025-06-30
--checkpoint_tag _2025h1 to collect PRs merged in that range only.

Estimated time: ~90 min for 3 repos × 1000 PRs
  (3 API calls/PR for social features + ~2 calls for files/details = ~5 calls/PR
   at 0.5s sleep = ~2500s per repo)
"""

import argparse
import base64
import datetime
import json
import os
import time

import requests

from src.config import config
from src.get_cyclomatic_complexity import cyclomatic_complexity_total
from src.get_nesting_depth import max_nesting_depth
from src.get_logic_density import logic_density

HEADERS = {
    "Accept": "application/vnd.github+json",
    "Authorization": f'Bearer {config["API_TOKEN"]}',
    "X-GitHub-Api-Version": "2022-11-28",
}

BOT_PATTERNS        = ["bot", "dependabot", "github-actions", "renovate",
                       "allcontributors", "codecov"]
CODE_EXTENSIONS     = {".py", ".c", ".cpp", ".java", ".js", ".ts", ".go",
                       ".rb", ".rs", ".cs", ".jsx", ".tsx"}
DEPENDENCY_KEYWORDS = ["bump", "update dependency", "upgrade", "dependabot"]
MIN_COMMITS         = 2
RATE_LIMIT_BUFFER   = 200
CHECKPOINT_EVERY    = 100


# ---------------------------------------------------------------------------
# rate limit
# ---------------------------------------------------------------------------

def check_rate_limit(label: str = ""):
    url  = f'{config["BASE_URL"]}/rate_limit'
    resp = requests.get(url, headers=HEADERS, timeout=15).json()
    remaining = resp["rate"]["remaining"]
    reset_time = resp["rate"]["reset"]
    tag = f"[{label}] " if label else ""
    if remaining < RATE_LIMIT_BUFFER:
        wait = reset_time - time.time() + 10
        print(f"  {tag}Rate limit low ({remaining} left). Sleeping {wait:.0f}s ...")
        time.sleep(max(wait, 0))
    else:
        print(f"  {tag}Rate limit: {remaining} remaining")
    return remaining


# ---------------------------------------------------------------------------
# generic paginated GET
# ---------------------------------------------------------------------------

def get_paginated(url: str, params: dict = None, retries: int = 3) -> list:
    params  = dict(params or {})
    results = []
    page    = 1
    while True:
        params["page"]     = page
        params["per_page"] = 100
        for attempt in range(retries):
            try:
                resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
                resp.raise_for_status()
                batch = resp.json()
                break
            except Exception as e:
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    return results
        if not batch:
            break
        results.extend(batch)
        if "rel=\"next\"" not in resp.headers.get("Link", ""):
            break
        page += 1
        time.sleep(0.2)
    return results


# ---------------------------------------------------------------------------
# PR-level fetchers
# ---------------------------------------------------------------------------

def get_pr_details(pr_number: int, repo: str, retries: int = 3) -> dict:
    url = f'{config["BASE_URL"]}/repos/{repo}/pulls/{pr_number}'
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return {}


def get_pr_files(pr_number: int, repo: str, retries: int = 3) -> list:
    url = f'{config["BASE_URL"]}/repos/{repo}/pulls/{pr_number}/files'
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return []


def get_file_content_at_ref(file_path: str, ref: str, repo: str,
                            retries: int = 3):
    url    = f'{config["BASE_URL"]}/repos/{repo}/contents/{file_path}'
    params = {"ref": ref}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return None
            content  = data.get("content", "")
            encoding = data.get("encoding", "")
            if encoding == "base64":
                return base64.b64decode(content).decode("utf-8", errors="ignore")
            return None
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None


# ---------------------------------------------------------------------------
# filters (same as get_pull_request_data.py)
# ---------------------------------------------------------------------------

def is_bot_pr(pr: dict) -> bool:
    login = (pr.get("user") or {}).get("login", "").lower()
    return any(p in login for p in BOT_PATTERNS)

def is_dependency_only_pr(pr: dict) -> bool:
    return any(kw in pr.get("title", "").lower() for kw in DEPENDENCY_KEYWORDS)

def is_doc_only_pr(files: list) -> bool:
    return all(
        not any(f.get("filename", "").endswith(ext) for ext in CODE_EXTENSIONS)
        for f in files
    )

def is_empty_diff_pr(files: list) -> bool:
    return not files or all(f.get("changes", 0) == 0 for f in files)

def is_low_commit_pr(details: dict) -> bool:
    return details.get("commits", 0) < MIN_COMMITS


# ---------------------------------------------------------------------------
# feature computation
# ---------------------------------------------------------------------------

def compute_review_time(created: str, merged: str) -> float:
    if not merged:
        return 0.0
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    t1  = datetime.datetime.strptime(created, fmt)
    t2  = datetime.datetime.strptime(merged,  fmt)
    return (t2 - t1).total_seconds() / 3600


def compute_file_features(code: str) -> dict:
    if not code or not code.strip():
        return {"cyclomatic": 0, "nesting": 0, "logic_density": 0.0}
    return {
        "cyclomatic":    cyclomatic_complexity_total(code) or 0,
        "nesting":       max_nesting_depth(code) or 0,
        "logic_density": logic_density(code) or 0.0,
    }


def compute_pr_ast_features(details: dict, files: list, repo: str) -> dict:
    base_sha = details["base"]["sha"]
    head_sha = details["head"]["sha"]
    cyclomatic_delta = 0
    max_nest         = 0
    ld_values        = []
    for f in files:
        path = f.get("filename", "")
        if not path.endswith(".py"):
            continue
        before = get_file_content_at_ref(path, base_sha, repo)
        after  = get_file_content_at_ref(path, head_sha, repo)
        bf = compute_file_features(before or "")
        af = compute_file_features(after  or "")
        cyclomatic_delta += af["cyclomatic"] - bf["cyclomatic"]
        max_nest = max(max_nest, af["nesting"])
        ld_values.append(af["logic_density"])
    return {
        "cyclomatic_delta_total": cyclomatic_delta,
        "max_nesting_depth":      max_nest,
        "logic_density_total":    sum(ld_values) / len(ld_values) if ld_values else 0.0,
    }


# ---------------------------------------------------------------------------
# social network features
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    return len(text.split()) if text else 0

def is_bot_login(login: str) -> bool:
    login = login.lower()
    return any(p in login for p in BOT_PATTERNS)

def fetch_social_features(pr_number: int, repo: str) -> dict:
    base = config["BASE_URL"]

    review_comments = get_paginated(
        f"{base}/repos/{repo}/pulls/{pr_number}/comments"
    )
    issue_comments = get_paginated(
        f"{base}/repos/{repo}/issues/{pr_number}/comments"
    )
    reviews = get_paginated(
        f"{base}/repos/{repo}/pulls/{pr_number}/reviews"
    )

    participants  = set()
    total_words   = 0

    for c in review_comments + issue_comments:
        login = (c.get("user") or {}).get("login", "")
        if login and not is_bot_login(login):
            participants.add(login)
            total_words += word_count(c.get("body", "") or "")

    for r in reviews:
        login = (r.get("user") or {}).get("login", "")
        if login and not is_bot_login(login):
            participants.add(login)
            total_words += word_count(r.get("body", "") or "")

    review_rounds = sum(
        1 for r in reviews
        if not is_bot_login((r.get("user") or {}).get("login", ""))
        and r.get("state") in {"APPROVED", "CHANGES_REQUESTED", "COMMENTED"}
    )

    return {
        "participant_count":  len(participants),
        "comment_word_count": total_words,
        "review_rounds":      review_rounds,
    }


# ---------------------------------------------------------------------------
# per-repo collection
# ---------------------------------------------------------------------------

def collect_repo(repo: str, target: int, checkpoint_path: str,
                 merged_from: str = None, merged_to: str = None) -> list:
    """Collect `target` valid PRs from `repo`, resuming from checkpoint.

    With merged_from / merged_to (YYYY-MM-DD), only PRs merged in that range are
    kept. PRs are listed newest first; PRs created after merged_to are skipped
    without extra API calls, and listing stops once PRs were created more than
    90 days before merged_from (older ones cannot have merged in the range)."""

    # resume
    try:
        with open(checkpoint_path, encoding="utf-8") as f:
            results = json.load(f)
        done_ids = {r["pr_id"] for r in results}
        print(f"  Resuming {repo}: {len(results)} already collected")
    except FileNotFoundError:
        results, done_ids = [], set()

    page    = 1
    skipped = 0

    while len(results) < target:
        url    = f'{config["BASE_URL"]}/repos/{repo}/pulls'
        params = {"state": "closed", "per_page": 100, "page": page}
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
            resp.raise_for_status()
            batch = resp.json()
        except Exception as e:
            print(f"  Error fetching page {page}: {e}")
            break

        if not batch:
            print(f"  No more PRs after page {page - 1}")
            break

        print(f"  Page {page}: {len(batch)} PRs  (valid so far: {len(results)}/{target})")
        page += 1
        time.sleep(0.5)

        if merged_from and batch and \
                batch[-1]["created_at"][:10] < (datetime.date.fromisoformat(merged_from)
                                                - datetime.timedelta(days=90)).isoformat():
            stop_after_batch = True
        else:
            stop_after_batch = False

        for pr in batch:
            if len(results) >= target:
                break
            if merged_to and pr["created_at"][:10] > merged_to:
                continue
            if merged_from and pr.get("merged_at") and \
                    not (merged_from <= pr["merged_at"][:10] <= (merged_to or "9999")):
                skipped += 1; continue

            if pr["id"] in done_ids:
                continue
            if pr.get("draft", False):
                skipped += 1; continue
            if is_bot_pr(pr):
                skipped += 1; continue
            if is_dependency_only_pr(pr):
                skipped += 1; continue

            details = get_pr_details(pr["number"], repo)
            files   = get_pr_files(pr["number"], repo)

            if not details.get("merged_at"):
                skipped += 1; continue
            if is_empty_diff_pr(files):
                skipped += 1; continue
            if is_doc_only_pr(files):
                skipped += 1; continue
            if is_low_commit_pr(details):
                skipped += 1; continue

            # code complexity features
            ast = compute_pr_ast_features(details, files, repo)

            # social network features
            sn = fetch_social_features(pr["number"], repo)

            diff_text = "\n".join(
                f"--- a/{f.get('filename','')}\n+++ b/{f.get('filename','')}\n{f.get('patch', '')}"
                for f in files if "patch" in f
            )

            record = {
                "pr_id":                  pr["id"],
                "pr_number":              pr["number"],
                "title":                  pr["title"],
                "body":                   pr.get("body", ""),
                "diff":                   diff_text,
                "additions":              details.get("additions", 0),
                "deletions":              details.get("deletions", 0),
                "files_changed":          details.get("changed_files", 0),
                "commit_count":           details.get("commits", 0),
                "review_duration_hours":  compute_review_time(
                                              details["created_at"],
                                              details["merged_at"]
                                          ),
                "total_comments":         details.get("comments", 0)
                                          + details.get("review_comments", 0),
                "cyclomatic_delta_total": ast["cyclomatic_delta_total"],
                "max_nesting_depth":      ast["max_nesting_depth"],
                "logic_density_total":    ast["logic_density_total"],
                "participant_count":      sn["participant_count"],
                "comment_word_count":     sn["comment_word_count"],
                "review_rounds":          sn["review_rounds"],
                "repo":                   repo,
                "merged_at":              details.get("merged_at", ""),
            }

            results.append(record)
            done_ids.add(pr["id"])

            print(
                f"  PR {len(results)}/{target} #{pr['number']}  "
                f"comments={record['total_comments']}  "
                f"participants={sn['participant_count']}  "
                f"rounds={sn['review_rounds']}"
            )

            # checkpoint
            if len(results) % CHECKPOINT_EVERY == 0:
                check_rate_limit(repo)
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"  Checkpoint: {len(results)} PRs saved to {checkpoint_path}")

            time.sleep(0.5)

        if stop_after_batch:
            print(f"  Reached PRs created long before {merged_from}; stopping")
            break

    # final checkpoint for this repo
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n  {repo}: collected {len(results)}, skipped {skipped}")
    return results


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Collect multi-repo PR dataset with social network features"
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=["django/django", "microsoft/vscode", "scikit-learn/scikit-learn"],
        help="List of GitHub repos (owner/name)",
    )
    parser.add_argument(
        "--per_repo",
        type=int,
        default=1000,
        help="Number of valid PRs to collect per repo (default: 1000)",
    )
    parser.add_argument(
        "--out",
        default="data/pr_dataset_multi_repo.json",
        help="Output path for merged dataset",
    )
    parser.add_argument(
        "--checkpoint_dir",
        default="data",
        help="Directory to store per-repo checkpoint files",
    )
    parser.add_argument(
        "--merged_from", default=None,
        help="Only keep PRs merged on or after this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--merged_to", default=None,
        help="Only keep PRs merged on or before this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--checkpoint_tag", default="",
        help="Suffix for checkpoint files, so a date-range run does not reuse "
             "the checkpoint of the main collection",
    )
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    all_records = []

    for repo in args.repos:
        repo_slug      = repo.replace("/", "_")
        checkpoint_path = os.path.join(
            args.checkpoint_dir, f"checkpoint_{repo_slug}{args.checkpoint_tag}.json"
        )
        print(f"\n{'='*60}")
        print(f"Collecting: {repo}  (target: {args.per_repo} PRs)")
        print(f"{'='*60}")

        records = collect_repo(repo, args.per_repo, checkpoint_path,
                               args.merged_from, args.merged_to)
        all_records.extend(records)
        print(f"Running total: {len(all_records)} PRs across all repos so far")

    # merge and save
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Done. Total PRs collected: {len(all_records)}")
    print(f"Dataset saved: {args.out}")

    # summary per repo
    from collections import Counter
    counts = Counter(r["repo"] for r in all_records)
    for repo, n in counts.items():
        print(f"  {repo}: {n} PRs")


if __name__ == "__main__":
    main()
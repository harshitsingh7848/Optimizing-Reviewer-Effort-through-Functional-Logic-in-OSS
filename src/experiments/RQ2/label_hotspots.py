"""
RQ2 POC: hot-spot labels for Django PR hunks
============================================
Input : data/hotspot_raw_django.jsonl (from collect_hotspot_dataset.py)
Output: data/hotspot_labels_django.json

Unit  : a hunk of the final PR diff in a django/*.py file (tests and docs excluded,
        same scope as the POCs).
Label : hot spot = 1 if
          (a) a top-level inline review comment points into the hunk, or
          (b) lines in the hunk were changed during review (under-review commit
              vs final head; only available when the PR kept its review history).
How comments are mapped:
  - comment still current (line is set): its line falls inside the hunk's new-side range
  - comment outdated (line is None, the code under it changed later): one of the last
    3 code lines of the comment's diff_hunk appears in the final hunk
Outdated comments are also counted separately (commented AND later revised).
Usable PR: at least 2 hunks, at least one hot spot and one non-hot-spot hunk.
"""
import argparse
import json
import re
from collections import Counter

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)")


def in_scope(path):
    return path.startswith("django/") and path.endswith(".py")


def parse_hunks(patch):
    out, cur = [], None
    for ln in (patch or "").splitlines():
        m = HUNK.match(ln)
        if m:
            cur = dict(start=int(m.group(3)), length=int(m.group(4) or 1),
                       header=m.group(5).strip(), lines=[])
            out.append(cur)
        elif cur is not None:
            cur["lines"].append(ln)
    return out


def changed_new_lines(patch):
    """New-side line numbers added or modified in a patch."""
    nums, new = set(), None
    for ln in (patch or "").splitlines():
        m = HUNK.match(ln)
        if m:
            new = int(m.group(3))
            continue
        if new is None:
            continue
        if ln.startswith("+"):
            nums.add(new)
            new += 1
        elif ln.startswith("-"):
            nums.add(new)  # deletion point
        else:
            new += 1
    return nums


def code_tail(diff_hunk, n=3):
    keep = [l[1:].strip() for l in diff_hunk.splitlines() if l[:1] in "+ " and l[1:].strip()]
    return keep[-n:]


def label_pr(pr):
    hunks = []
    for f in pr["files"]:
        if not in_scope(f["filename"]):
            continue
        for h in parse_hunks(f.get("patch")):
            h.update(path=f["filename"], commented=0, comment_ids=[], outdated_comment=0,
                     changed_during_review=0)
            hunks.append(h)

    # (a) inline review comments
    for cm in pr["review_comments"]:
        if cm.get("in_reply_to_id") or not in_scope(cm["path"]):
            continue
        for h in hunks:
            if h["path"] != cm["path"]:
                continue
            hit = False
            if cm["line"] is not None:
                hit = h["start"] <= cm["line"] < h["start"] + h["length"]
            else:
                body = {l[1:].strip() for l in h["lines"]}
                hit = any(t in body for t in code_tail(cm.get("diff_hunk") or ""))
            if hit:
                h["commented"] = 1
                h["comment_ids"].append(cm["id"])
                if cm["line"] is None:
                    h["outdated_comment"] = 1
                break

    # (b) changed between the under-review commit and the final head
    cdr = pr.get("changed_during_review")
    if cdr:
        for f in cdr.get("files", []):
            if not in_scope(f["filename"]):
                continue
            nums = changed_new_lines(f.get("patch"))
            for h in hunks:
                if h["path"] == f["filename"] and any(h["start"] <= n < h["start"] + h["length"] for n in nums):
                    h["changed_during_review"] = 1

    for i, h in enumerate(hunks):
        h["hunk_id"] = i
        h["hotspot"] = int(h["commented"] or h["changed_during_review"])
        h["added"] = sum(l.startswith("+") for l in h["lines"])
        h["removed"] = sum(l.startswith("-") for l in h["lines"])
        h["code"] = "\n".join(h.pop("lines"))
    return hunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/hotspot_raw_django.jsonl")
    ap.add_argument("--out", default="data/hotspot_labels_django.json")
    args = ap.parse_args()

    prs = [json.loads(l) for l in open(args.raw, encoding="utf-8")]
    out, c = [], Counter()
    for pr in prs:
        hunks = label_pr(pr)
        pos = sum(h["hotspot"] for h in hunks)
        usable = len(hunks) >= 2 and 0 < pos < len(hunks)
        c["prs"] += 1
        c["usable_prs"] += usable
        c["has_review_history"] += bool(pr.get("changed_during_review"))
        if usable:
            c["hunks"] += len(hunks)
            c["hotspots"] += pos
            c["via_comment"] += sum(h["commented"] for h in hunks)
            c["via_comment_then_revised"] += sum(h["outdated_comment"] for h in hunks)
            c["via_changed_during_review"] += sum(h["changed_during_review"] for h in hunks)
            c["only_changed_during_review"] += sum(h["changed_during_review"] and not h["commented"] for h in hunks)
        out.append(dict(number=pr["number"], title=pr["title"], body=pr.get("body") or "",
                        author=pr["author"], base_sha=pr["base_sha"], head_sha=pr["head_sha"],
                        under_review_sha=pr["under_review_sha"], usable=usable, hunks=hunks))

    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(c, indent=1))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

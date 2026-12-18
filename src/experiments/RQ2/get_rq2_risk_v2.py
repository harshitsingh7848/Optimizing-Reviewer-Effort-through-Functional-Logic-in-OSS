"""
RQ2 risk classifier v2: matching rules from the literature (Task 38)
====================================================================
Builds on get_rq2_risk_fixed.py (Task 33). Diff rules are unchanged except that
vendored code is skipped. Text rules change, following the papers found in Task 36:

  1. Two tiers (Rabbi et al., arXiv 2604.19965): STRONG terms count on their own;
     GENERIC terms (public API, third party, customer, webhook, external ...)
     count only within 100 characters of a change verb (break, remove, rename,
     deprecate, drop, incompatible, "will need to update", migrate).
  2. Breaking-change markers (Conventional Commits): "BREAKING CHANGE",
     "backward(s)-incompatible" are STRONG for B3.
  3. Negation: a match is skipped when a negation (no, not, doesn't, without,
     never, nothing) appears in the 40 characters before it, e.g.
     "no change to the public API".
  4. Testing sections: body sections whose heading mentions test, validation or
     verification are dropped, and a term directly followed by "test(s)" or
     "suite" is skipped (test names such as "Data Loss tests").
  5. Vendored code (externals/, vendor/, third_party/) is skipped in the diff.

Published security keyword lists (Paul et al. ICSE 2021; Rabbi et al. 2026) cover
security, not reversibility or blast radius, so they are not used as R/B terms.

Usage:
  python get_rq2_risk_v2.py --dataset data/pr_dataset_multi_repo.json \
      --out results/rq2_risk_v2.json
"""
import argparse
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("fixed", os.path.join(HERE, "get_rq2_risk_fixed.py"))
fixed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixed)

I = re.IGNORECASE
TEST_HEADING = re.compile(r"(test|validat|verif|how to try|repro)", I)
NEGATION = re.compile(r"\b(no|not|n't|without|never|nothing|none)\b", I)
TEST_NAME_AFTER = re.compile(r"^\W{0,3}(tests?|suites?|specs?)\b", I)
CHANGE_VERB = re.compile(r"\b(break\w*|remov\w*|renam\w*|deprecat\w*|drop\w*|incompatib\w*|"
                         r"will need|needs? to (update|change|migrate)|migrat\w*)\b", I)
VENDORED = re.compile(r"(^|/)(externals?|vendor(ed)?|third_party|thirdparty)/")

R3_STRONG = [r"\bdata\s+loss\b", r"\birreversibl\w*", r"cannot\s+be\s+undone",
             r"permanent(ly)?\s+(delet|remov|drop)\w*", r"\bdrop\s+(table|column|index)\b",
             r"\b(credential|password|secret|token)s?\s+(leak|expos)\w*",
             r"\bdelete\s+(user\s+)?data\b", r"no\s+rollback"]
B3_STRONG = [r"\bBREAKING[ -]CHANGE", r"\bbackwards?[- ]incompatib\w*",
             r"\b(remov\w*|drop\w*|delet\w*)\s+(the\s+)?(public\s+)?(api|endpoint)s?\b",
             r"\bpublic\s+api\s+remov\w*"]
B3_GENERIC = [r"\bpublic\s+(api|interface|contract)\b", r"\bthird[- ]party\b",
              r"\bcustomers?\b", r"\bwebhooks?\b", r"\bplugin\s+api\b",
              r"\bexternal\s+(api|endpoint|interface|consumer|client|user|system)s?\b",
              r"\bdownstream\b"]
# not used: bare "client" and "SDK" are everyday words in VS Code (an editor with
# many clients and a bundled Copilot SDK); they flagged 55 PRs in a first v2 run


def text_without_test_sections(pr):
    body = fixed.HTML_COMMENT.sub(" ", pr.get("body") or "")
    keep, skip = [], False
    for line in body.splitlines():
        m = re.match(r"\s*(#{1,6}\s+|\*\*)(.+)", line)
        if m and (line.strip().startswith("#") or line.strip().endswith("**")):
            skip = bool(TEST_HEADING.search(m.group(2)))
            continue
        if not skip:
            keep.append(line)
    body = fixed.CHECKLIST.sub(" ", "\n".join(keep))
    return f"{pr.get('title') or ''}\n{body}"


def ok_match(text, m):
    before = text[max(0, m.start() - 40):m.start()]
    # negation only within the same sentence
    before = re.split(r"[.!?\n]", before)[-1]
    if NEGATION.search(before):
        return False
    if TEST_NAME_AFTER.search(text[m.end():m.end() + 12]):
        return False
    return True


def first_hit(patterns, text, need_verb=False):
    for p in patterns:
        for m in re.finditer(p, text, I if "BREAKING" not in p else 0):
            if not ok_match(text, m):
                continue
            if need_verb:
                window = text[max(0, m.start() - 100):m.end() + 100]
                if not CHANGE_VERB.search(window):
                    continue
            return text[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")
    return None


def r3_flags(pr, use_diff):
    text = text_without_test_sections(pr)
    hit = first_hit(R3_STRONG, text)
    if hit:
        return True, [f"text:{hit}"]
    if use_diff:
        pr2 = dict(pr, diff=strip_vendored(pr.get("diff")))
        flag, ev = fixed.r3_flags(dict(pr2, title="", body=""), True)
        return flag, ev
    return False, []


def b3_flags(pr, use_diff):
    text = text_without_test_sections(pr)
    hit = first_hit(B3_STRONG, text) or first_hit(B3_GENERIC, text, need_verb=True)
    if hit:
        return True, [f"text:{hit}"]
    if use_diff:
        pr2 = dict(pr, diff=strip_vendored(pr.get("diff")))
        flag, ev = fixed.b3_flags(dict(pr2, title="", body=""), True)
        return flag, ev
    return False, []


def strip_vendored(diff):
    """Drop the patch lines of vendored files (externals/, vendor/, third_party/)."""
    res, keep = [], True
    for line in (diff or "").splitlines():
        if line.startswith("+++ b/"):
            keep = not VENDORED.search(line[6:])
            res.append(line)
        elif keep:
            res.append(line)
    return "\n".join(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--fixed", default="results/rq2_risk_fixed.json")
    ap.add_argument("--out", default="results/rq2_risk_v2.json")
    args = ap.parse_args()

    recs = json.load(open(args.dataset, encoding="utf-8"))
    prev = {(x["repo"], x["pr_number"]): x for x in json.load(open(args.fixed, encoding="utf-8"))["per_pr"]} \
        if os.path.exists(args.fixed) else {}
    eff = fixed.gt8(recs)
    rows = []
    for r, e in zip(recs, eff):
        r3, r3e = r3_flags(r, True)
        b3, b3e = b3_flags(r, True)
        p = prev.get((r["repo"], r["pr_number"]), {})
        rows.append(dict(repo=r["repo"], pr_number=r["pr_number"], title=(r.get("title") or "")[:100],
                         effort_label=e, r3=r3, b3=b3, r3_evidence=r3e, b3_evidence=b3e,
                         fixed_r3=p.get("r3_with_diff"), fixed_b3=p.get("b3_with_diff")))

    def count(k3, kb):
        return dict(R3=sum(bool(x[k3]) for x in rows), B3=sum(bool(x[kb]) for x in rows),
                    R3_and_B3=sum(bool(x[k3]) and bool(x[kb]) for x in rows),
                    risk_and_low_effort=sum((bool(x[k3]) or bool(x[kb])) and x["effort_label"] == 0 for x in rows))
    summary = {"fixed (Task 33)": count("fixed_r3", "fixed_b3"), "v2 (Task 38)": count("r3", "b3")}
    for k, v in summary.items():
        print(f"{k:<18} {v}")
    for rp in sorted({x["repo"] for x in rows}):
        sub = [x for x in rows if x["repo"] == rp]
        print(f"  {rp:<28} R3={sum(x['r3'] for x in sub):>3} B3={sum(x['b3'] for x in sub):>3}")
    json.dump(dict(summary=summary, per_pr=rows), open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

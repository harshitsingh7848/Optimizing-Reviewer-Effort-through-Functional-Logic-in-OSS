"""
RQ2: Extended PR Risk Classifier — with Reversibility & Blast Radius
======================================================================
This extends the original 5-category risk classifier with two new
dimensions from the risk framework Dr. Fabio shared (Chapter 9,
AI-Assisted Software Engineering):

ORIGINAL CLASSIFIER (5 risk types):
  security, breaking_change, bug_fix, feature, maintenance

NEW DIMENSIONS (from Boehm/NASA framework adapted for PRs):

  REVERSIBILITY — "Can you undo this merge?"
    R1 = Reversible   : simple revert undoes it (pure refactor, test, docs)
    R2 = Recoverable  : undo with effort (data migration, API change that
                        needs coordinated rollback)
    R3 = Irreversible : cannot be undone (credential leak, public API
                        removal, data deletion, security disclosure)

  BLAST RADIUS — "How far does a failure spread before humans can intervene?"
    B1 = Local   : one module/branch, single component affected
    B2 = System  : whole service or environment affected
    B3 = External: other systems, customers, or third parties affected

WHY THESE MATTER FOR PR REVIEW:
  - A bug_fix that is R1+B1 can be merged with less scrutiny
  - A security fix that is R3+B3 must be reviewed immediately regardless
    of predicted effort
  - The 45 high-risk + low-effort PRs we found are most dangerous when
    they are ALSO R3+B3 — they look easy but are irreversible/broad

HOW WE COMPUTE THEM:
  Keyword/regex heuristics on title, body, and diff (same approach as
  original classifier). These are estimates — the survey with Zephyr
  contributors will validate whether these match reviewer intuition.

OUTPUT per PR:
  {
    "pr_number": 123,
    "risk_type": "security",           # original 5-category
    "reversibility": "R3",             # R1/R2/R3
    "blast_radius": "B3",              # B1/B2/B3
    "risk_score": "CRITICAL",          # composite: HIGH/MEDIUM/LOW/CRITICAL
    "effort_label": 1,                 # GT8 high-effort flag
    "priority_quadrant": "...",        # 2D risk x effort
  }

USAGE:
  python get_rq2_risk_extended.py --dataset data/pr_dataset_multi_repo.json

DEPENDENCIES: numpy, matplotlib, scipy (standard)
"""

import argparse
import json
import re
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Original risk type patterns (unchanged from get_rq2_risk_classifier.py)
# ---------------------------------------------------------------------------

RISK_PATTERNS = {
    "security": {
        "priority": 1, "color": "#C0392B", "label": "Security",
        "title_patterns": [
            r"\bsecurit", r"\bcve[-\s]?\d{4}", r"\bvulnerabilit",
            r"\bxss\b", r"\bsql\s*injection",
            r"\bauth(entication|orization)?\s*(bypass|fix|vulnerab)",
            r"\bsanitiz", r"\bescap(e|ing)\s+(input|output|html)",
            r"\bpermission\s+fix", r"\baccess\s+control",
            r"\bcsp\b", r"\bcors\b.*fix", r"\bcryptograph",
            r"\bpassword\s+(hash|reset|leak)", r"\btoken\s+(leak|expos|invalid)",
        ],
        "body_patterns": [
            r"\bsecurity\s+(fix|vulnerability|issue|patch|advisory)",
            r"\bcve[-\s]?\d{4}-\d+", r"\b(security|vulnerability)\s+report",
            r"security\s+disclosure", r"\bexploit",
        ],
        "diff_patterns": [
            r"(hash_password|check_password|verify_token|sanitize_input)",
            r"(SECRET|PRIVATE_KEY|API_KEY)\s*=",
        ],
    },
    "breaking_change": {
        "priority": 2, "color": "#E67E22", "label": "Breaking Change",
        "title_patterns": [
            r"\bbreaking\b", r"\bdeprecate",
            r"\bremove(d|s)?\s+(support|api|method|endpoint|field|parameter)",
            r"\bdrop(ped|s)?\s+(support|compat)", r"\bmigration\b",
            r"\bupgrade\b.*\bmajor\b", r"feat!", r"fix!",
        ],
        "body_patterns": [
            r"breaking\s+change", r"backwards?\s+(incompatible|compat)",
            r"migration\s+(required|guide|path)",
            r"\bdeprecated?\s+(and\s+)?removed?", r"\bwill\s+break\b",
            r"no\s+longer\s+supported?",
        ],
        "diff_patterns": [
            r"DeprecationWarning|RemovedInDjango|deprecated_method", r"BREAKING",
        ],
    },
    "bug_fix": {
        "priority": 3, "color": "#F39C12", "label": "Bug Fix",
        "title_patterns": [
            r"^fix(ed|es|ing)?\b", r"\bfix(ed|es|ing)?\s+#\d+",
            r"\bbug\s*fix", r"\bregression", r"\bcrash\b",
            r"\b(incorrect|wrong|broken|invalid)\b.*fix",
            r"resolves?\s+#\d+", r"closes?\s+#\d+",
        ],
        "body_patterns": [
            r"fixes?\s+#\d+", r"closes?\s+#\d+", r"resolves?\s+#\d+",
            r"\bbugfix\b", r"\bregression\b",
            r"this\s+(pr|patch|fix)\s+(fixes?|resolves?|addresses?)",
        ],
        "diff_patterns": [r"bugfix|bug_fix|hotfix"],
    },
    "feature": {
        "priority": 4, "color": "#27AE60", "label": "New Feature",
        "title_patterns": [
            r"^add(ed|s|ing)?\b", r"^implement(ed|s|ing)?\b",
            r"^introduc(e|ed|ing)?\b", r"^new\s+",
            r"\badd\s+(support|feature|endpoint|api|option|param)",
            r"\bimplement(s|ed)?\s+", r"\benable\b", r"\ballow\b",
        ],
        "body_patterns": [
            r"new\s+(feature|functionality|capability|behavior)",
            r"adds?\s+support\s+for", r"implements?\s+",
        ],
        "diff_patterns": [],
    },
    "maintenance": {
        "priority": 5, "color": "#95A5A6", "label": "Maintenance",
        "title_patterns": [
            r"^refactor", r"^cleanup|^clean\s+up",
            r"^update\s+(deps|dependencies|requirements|ci|tests?|docs?)",
            r"^bump\b", r"^typo", r"^style\b", r"^docs?\b",
            r"^test\b", r"^chore\b", r"\bbump\s+version",
        ],
        "body_patterns": [
            r"no\s+functional\s+change", r"no\s+behavior\s+change",
        ],
        "diff_patterns": [],
    },
}


# ---------------------------------------------------------------------------
# NEW: Reversibility patterns (from Boehm/NASA risk framework)
# R1 = simple revert  |  R2 = effort to undo  |  R3 = irreversible
# ---------------------------------------------------------------------------

REVERSIBILITY_RULES = {
    # R3 — cannot be undone once merged
    "R3": {
        "description": "Irreversible — credential leak, public data deletion, permanent API removal",
        "title_patterns": [
            r"\bsecurit", r"\bcredential", r"\bpassword\s+(leak|expos)",
            r"\bpublic\s+api\s+remov", r"\bdrop\s+(table|column|index)",
            r"\bdelete\s+data", r"\bdeprecate.*remov",
            r"\bremove(d)?\s+(api|endpoint)\b",
        ],
        "body_patterns": [
            r"cannot\s+be\s+undone", r"irreversible",
            r"permanent(ly)?\s+(delet|remov|drop)",
            r"data\s+(loss|delet)", r"credential.*expos",
            r"migration\s+required.*no\s+rollback",
        ],
        "diff_patterns": [
            r"DROP\s+TABLE|DROP\s+COLUMN|DELETE\s+FROM.*WHERE\s+1",
            r"(SECRET|PRIVATE_KEY|API_KEY|PASSWORD)\s*=\s*['\"]",
        ],
    },
    # R2 — reversible but requires effort (coordinated rollback, migration)
    "R2": {
        "description": "Recoverable — data migration, API change needing coordinated rollback",
        "title_patterns": [
            r"\bmigration\b", r"\bupgrade\b", r"\bbackward\s*(in)?compat",
            r"\bbreaking\b", r"\bdeprecate", r"\brefactor.*api",
            r"\bschema\s+change", r"\bdb\s+migration",
        ],
        "body_patterns": [
            r"migration\s+(script|guide|required)",
            r"backward[s]?\s+(in)?compat",
            r"requires?\s+(manual|coordinated)\s+step",
            r"rollback\s+(procedure|required|possible)",
            r"schema\s+(change|migration)",
        ],
        "diff_patterns": [
            r"migrations/\d+.*\.py", r"ALTER\s+TABLE", r"AddField|RemoveField",
        ],
    },
    # R1 — default: simple revert undoes it
    "R1": {
        "description": "Reversible — simple git revert restores previous state",
        "title_patterns": [
            r"^refactor", r"^test", r"^docs?", r"^typo", r"^style",
            r"^cleanup", r"^chore", r"^bump",
        ],
        "body_patterns": [
            r"no\s+functional\s+change", r"no\s+behavior\s+change",
            r"no\s+database", r"no\s+migration",
        ],
        "diff_patterns": [],
    },
}


# ---------------------------------------------------------------------------
# NEW: Blast radius patterns (from Boehm/NASA risk framework)
# B1 = local/module  |  B2 = whole system  |  B3 = external/customers
# ---------------------------------------------------------------------------

BLAST_RADIUS_RULES = {
    # B3 — affects external systems, customers, third parties
    "B3": {
        "description": "External — customers, third-party systems, public API consumers affected",
        "title_patterns": [
            r"\bpublic\s+api", r"\bexternal\s+(api|endpoint|interface)",
            r"\bclient[s]?\b.*break", r"\bcustomer", r"\bwebhook",
            r"\bthird.party", r"\bplugin\s+api", r"\bsdk\b",
            r"\bbackward.*compat",
        ],
        "body_patterns": [
            r"external\s+(consumer|client|user|system)",
            r"public\s+(api|interface|contract)",
            r"third.party", r"downstream\s+service",
            r"customer[s]?\s+(will|may|might)",
            r"breaking.*external", r"sdk\s+(update|change|break)",
        ],
        "diff_patterns": [
            r"@public_api|@external|PUBLIC_API",
            r"views\.py.*def\s+(get|post|put|delete|patch)",  # REST endpoints
        ],
    },
    # B2 — affects the whole service or environment
    "B2": {
        "description": "System-wide — whole application, CI/CD, or deployment environment",
        "title_patterns": [
            r"\bci\b|\bcd\b|\bpipeline", r"\bdeploy", r"\binfrastructure",
            r"\bconfig(uration)?\b", r"\bsettings?\b.*global",
            r"\bdatabase\b", r"\bcache\b.*global", r"\bauth.*global",
            r"\bmiddleware\b", r"\bsecurity.*global",
        ],
        "body_patterns": [
            r"affects?\s+(all|entire|whole)\s+(system|service|app)",
            r"global\s+(setting|config|change)",
            r"all\s+(user|endpoint|service)", r"system.wide",
            r"deployment\s+(config|change|impact)",
        ],
        "diff_patterns": [
            r"settings\.py|config\.py|\.env",
            r"MIDDLEWARE|DATABASES|CACHES|AUTH_",
        ],
    },
    # B1 — local to one module or component
    "B1": {
        "description": "Local — one module, branch, or component; failure contained",
        "title_patterns": [
            r"^test", r"^docs?", r"^typo", r"^refactor\s+\w+",
            r"^fix\s+\w+\s+(test|docs?|comment)",
        ],
        "body_patterns": [
            r"only\s+affects?\s+\w+\s+(module|component|test|file)",
            r"isolated\s+(change|fix)", r"no\s+other\s+(component|module)",
        ],
        "diff_patterns": [],
    },
}


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

def classify_risk_type(pr):
    title = (pr.get("title") or "").lower()
    body  = (pr.get("body")  or "").lower()
    diff  = (pr.get("diff")  or "").lower()

    scores = {}
    for risk_type, cfg in RISK_PATTERNS.items():
        hits = 0
        for pat in cfg["title_patterns"]:
            if re.search(pat, title, re.IGNORECASE): hits += 2  # title weighted 2x
        for pat in cfg["body_patterns"]:
            if re.search(pat, body, re.IGNORECASE): hits += 1
        for pat in cfg["diff_patterns"]:
            if re.search(pat, diff, re.IGNORECASE): hits += 1
        if hits:
            base = 6 - cfg["priority"]  # security=5, breaking=4, ...
            scores[risk_type] = base * hits

    if not scores:
        return "unknown"
    return sorted(scores.items(), key=lambda x: (-x[1], RISK_PATTERNS[x[0]]["priority"]))[0][0]


def classify_reversibility(pr):
    """
    Returns R3 > R2 > R1 in priority order.
    If nothing matches, default is R1 (most PRs are safely revertable).
    """
    title = (pr.get("title") or "").lower()
    body  = (pr.get("body")  or "").lower()
    diff  = (pr.get("diff")  or "").lower()

    for level in ["R3", "R2"]:  # R1 is the default fallback
        cfg = REVERSIBILITY_RULES[level]
        for pat in cfg["title_patterns"]:
            if re.search(pat, title, re.IGNORECASE): return level
        for pat in cfg["body_patterns"]:
            if re.search(pat, body, re.IGNORECASE): return level
        for pat in cfg["diff_patterns"]:
            if re.search(pat, diff, re.IGNORECASE): return level
    return "R1"


def classify_blast_radius(pr):
    """
    Returns B3 > B2 > B1 in priority order.
    Default is B1 (most PRs affect only local scope).
    """
    title = (pr.get("title") or "").lower()
    body  = (pr.get("body")  or "").lower()
    diff  = (pr.get("diff")  or "").lower()

    for level in ["B3", "B2"]:  # B1 is the default fallback
        cfg = BLAST_RADIUS_RULES[level]
        for pat in cfg["title_patterns"]:
            if re.search(pat, title, re.IGNORECASE): return level
        for pat in cfg["body_patterns"]:
            if re.search(pat, body, re.IGNORECASE): return level
        for pat in cfg["diff_patterns"]:
            if re.search(pat, diff, re.IGNORECASE): return level
    return "B1"


def compute_composite_risk_score(risk_type, reversibility, blast_radius):
    """
    Combines the three dimensions into a single priority score.

    CRITICAL = security/breaking + R3 or B3
    HIGH     = security/breaking OR (R3 AND B2+)
    MEDIUM   = bug_fix + R2/R3, or feature + B2/B3
    LOW      = maintenance + R1 + B1

    This matches the irreversibility rule from the chapter:
    'any R3 row with blast radius B3 goes on the top-ten list
    whatever its RE' (Section 9.5.1)
    """
    high_risk_types = {"security", "breaking_change"}

    if risk_type in high_risk_types and (reversibility == "R3" or blast_radius == "B3"):
        return "CRITICAL"
    if risk_type in high_risk_types:
        return "HIGH"
    if reversibility == "R3" and blast_radius in ("B2", "B3"):
        return "HIGH"
    if risk_type == "bug_fix" and reversibility in ("R2", "R3"):
        return "MEDIUM"
    if risk_type == "feature" and blast_radius in ("B2", "B3"):
        return "MEDIUM"
    if risk_type in ("maintenance", "unknown") and reversibility == "R1" and blast_radius == "B1":
        return "LOW"
    return "MEDIUM"


# ---------------------------------------------------------------------------
# GT8 effort labels
# ---------------------------------------------------------------------------

GT8_FIELDS = ["total_comments", "comment_word_count"]

def compute_effort_labels(records):
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in GT8_FIELDS:
            repo_stats[r["repo"]][f].append(r.get(f, 0))

    repo_params = {}
    for repo, fdict in repo_stats.items():
        repo_params[repo] = {}
        for f, vals in fdict.items():
            arr = np.array(vals, dtype=float)
            repo_params[repo][f] = {"mean": float(arr.mean()), "std": float(arr.std() or 1.0)}

    composites = []
    for r in records:
        score = sum(
            (r.get(f, 0) - repo_params[r["repo"]][f]["mean"])
            / repo_params[r["repo"]][f]["std"]
            for f in GT8_FIELDS
        )
        composites.append(score)

    repo_comp = defaultdict(list)
    for r, s in zip(records, composites):
        repo_comp[r["repo"]].append(s)
    repo_median = {repo: float(np.median(vals)) for repo, vals in repo_comp.items()}

    labels = [1 if s > repo_median[r["repo"]] else 0
              for r, s in zip(records, composites)]
    return labels, composites


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    parser.add_argument("--out", default="results/rq2_risk_extended.json")
    parser.add_argument("--figdir", default="figures/rq2")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    records = json.load(open(args.dataset))
    repo_counts = Counter(r["repo"] for r in records)
    print(f"  {len(records)} PRs across {len(repo_counts)} repos:")
    for repo, n in repo_counts.items():
        print(f"    {repo}: {n}")

    # Classify all three dimensions
    print("\nClassifying PRs...")
    risk_types     = [classify_risk_type(pr)    for pr in records]
    reversibilities= [classify_reversibility(pr) for pr in records]
    blast_radii    = [classify_blast_radius(pr)  for pr in records]
    composite_scores = [
        compute_composite_risk_score(rt, rv, br)
        for rt, rv, br in zip(risk_types, reversibilities, blast_radii)
    ]

    # Effort labels
    effort_labels, effort_composites = compute_effort_labels(records)

    # --- Print distributions ---
    print("\n--- Risk Type Distribution ---")
    for rt, count in Counter(risk_types).most_common():
        print(f"  {rt:<20} {count:>5}  ({count/len(records)*100:.1f}%)")

    print("\n--- Reversibility Distribution ---")
    for rv, count in Counter(reversibilities).most_common():
        desc = REVERSIBILITY_RULES[rv]["description"][:60]
        print(f"  {rv}: {count:>5}  ({count/len(records)*100:.1f}%)  — {desc}")

    print("\n--- Blast Radius Distribution ---")
    for br, count in Counter(blast_radii).most_common():
        desc = BLAST_RADIUS_RULES[br]["description"][:60]
        print(f"  {br}: {count:>5}  ({count/len(records)*100:.1f}%)  — {desc}")

    print("\n--- Composite Risk Score Distribution ---")
    for cs, count in Counter(composite_scores).most_common():
        print(f"  {cs:<10} {count:>5}  ({count/len(records)*100:.1f}%)")

    # --- Critical blind spots: CRITICAL or HIGH risk + low effort ---
    HIGH_RISK_SCORES = {"CRITICAL", "HIGH"}
    blind_spots = [
        i for i, (cs, el) in enumerate(zip(composite_scores, effort_labels))
        if cs in HIGH_RISK_SCORES and el == 0
    ]
    print(f"\n⚠️  BLIND SPOTS (high/critical risk + low predicted effort): {len(blind_spots)} PRs")
    print(f"   These PRs look easy but carry serious risk — reviewers may under-invest.")
    for i in blind_spots[:5]:
        pr = records[i]
        print(f"   PR #{pr.get('pr_number')} [{risk_types[i]}] "
              f"Rev={reversibilities[i]} Blast={blast_radii[i]}  "
              f"'{pr.get('title','')[:60]}'")

    # --- R3+B3 irreversibility rule PRs ---
    r3b3 = [i for i, (rv, br) in enumerate(zip(reversibilities, blast_radii))
            if rv == "R3" and br == "B3"]
    print(f"\n🔴 R3+B3 PRs (irreversible + external blast radius): {len(r3b3)}")
    print(f"   Per Chapter 9: these go on the top-ten review list regardless of effort.")

    # --- 2D matrix: composite risk score x effort ---
    print("\n--- Priority Matrix: Composite Risk × Effort ---")
    print(f"  {'':15} {'Low Effort':>12} {'High Effort':>12}")
    for score in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        lo = sum(1 for cs, el in zip(composite_scores, effort_labels)
                 if cs == score and el == 0)
        hi = sum(1 for cs, el in zip(composite_scores, effort_labels)
                 if cs == score and el == 1)
        marker = " ← REVIEW FIRST" if score == "CRITICAL" else ""
        print(f"  {score:<15} {lo:>12} {hi:>12}{marker}")

    # --- Heatmap plot: Reversibility x Blast Radius ---
    rev_order  = ["R1", "R2", "R3"]
    blast_order = ["B1", "B2", "B3"]
    matrix = np.zeros((3, 3), dtype=int)
    for rv, br in zip(reversibilities, blast_radii):
        i = rev_order.index(rv)
        j = blast_order.index(br)
        matrix[i, j] += 1

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["B1\n(Local)", "B2\n(System)", "B3\n(External)"], fontsize=10)
    ax.set_yticklabels(["R1\n(Reversible)", "R2\n(Recoverable)", "R3\n(Irreversible)"], fontsize=10)
    ax.set_xlabel("Blast Radius →", fontsize=11)
    ax.set_ylabel("← Reversibility", fontsize=11)
    ax.set_title("PR Risk Matrix: Reversibility × Blast Radius\n"
                 "(from Boehm/NASA framework — Chapter 9)", fontsize=11)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i, j]),
                    ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if matrix[i, j] > matrix.max() * 0.6 else "black")

    plt.colorbar(im, ax=ax, label="Number of PRs")
    plt.tight_layout()
    heatmap_path = os.path.join(args.figdir, "risk_reversibility_blast_heatmap.png")
    plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {heatmap_path}")

    # --- Save per-PR JSON ---
    per_pr = []
    for pr, rt, rv, br, cs, el, es in zip(
        records, risk_types, reversibilities, blast_radii,
        composite_scores, effort_labels, effort_composites
    ):
        per_pr.append({
            "pr_number":        pr.get("pr_number"),
            "repo":             pr.get("repo"),
            "title":            (pr.get("title") or "")[:120],
            "risk_type":        rt,
            "reversibility":    rv,          # R1/R2/R3
            "blast_radius":     br,          # B1/B2/B3
            "composite_score":  cs,          # CRITICAL/HIGH/MEDIUM/LOW
            "effort_label":     el,          # GT8 binary
            "effort_score":     round(float(es), 4),
            "is_blind_spot":    cs in HIGH_RISK_SCORES and el == 0,
            "is_r3b3":          rv == "R3" and br == "B3",
        })

    with open(args.out, "w") as f:
        json.dump(per_pr, f, indent=2)
    print(f"Per-PR results saved: {args.out}")
    print("\nDone.\n")


if __name__ == "__main__":
    main()

"""
RQ1 Experiment: Semantic Embeddings vs TF-IDF vs Structural Baseline
=====================================================================
Tests whether dense sentence embeddings (CodeBERT, MiniLM) improve effort
prediction over the TF-IDF and structural baselines.

WHY EMBEDDINGS:
  TF-IDF is a bag-of-words — it loses word order and meaning. "Fix critical
  security vulnerability" and "vulnerability critical security fix" are
  identical to TF-IDF. Sentence embeddings encode semantic meaning, so they
  should better capture the intent behind PR descriptions.

  CodeBERT is specifically trained on code and natural language pairs from
  GitHub — it understands that "refactor" vs "migration" implies different
  reviewer loads in a way that generic models don't.

MODELS TESTED:
  - all-MiniLM-L6-v2    : 384-dim, fast (~30s on 2468 PRs on CPU)
  - all-mpnet-base-v2   : 768-dim, better semantic quality (~2min on CPU)
  - microsoft/codebert-base : 768-dim, code-aware (~3min on CPU)

LABEL: GT8 (Comments + Wordiness composite, per-repo z-score, median split)
  Same as the TF-IDF ablation — results are directly comparable.

USAGE:
  # Fast version — MiniLM only (~1 min):
  python get_rq1_embeddings.py --dataset data/pr_dataset_multi_repo.json --model minilm

  # All three models (~5 min total):
  python get_rq1_embeddings.py --dataset data/pr_dataset_multi_repo.json --model all

  # Include diff text in embeddings (slower but more signal):
  python get_rq1_embeddings.py --dataset data/pr_dataset_multi_repo.json --model minilm --include-diff

WHAT TO COMPARE AGAINST (from rq1_tfidf_experiment.py):
  Structural only:        AUC = 0.779
  Struct + TF-IDF (50):  AUC = 0.787  (best TF-IDF config)
  Struct + Social (11):  AUC = 0.989  (upper bound)
"""

import argparse
import json
import os
import numpy as np
from collections import defaultdict, Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Reference baselines (from prior experiments on same dataset)
# ---------------------------------------------------------------------------
BASELINES = {
    "Structural only (8)":       0.7785,
    "Struct + TF-IDF best (50)": 0.7869,
    "Struct + Social (11)":      0.9886,
}

STRUCTURAL_FEATURES = [
    "body_word_count", "additions", "deletions", "files_changed",
    "commit_count", "cyclomatic_delta_total", "max_nesting_depth",
    "logic_density_total",
]

EMBEDDING_MODELS = {
    "minilm":   "all-MiniLM-L6-v2",       # 384-dim, ~30s
    "mpnet":    "all-mpnet-base-v2",        # 768-dim, ~2min
    "codebert": "microsoft/codebert-base",  # 768-dim, code-aware, ~3min
}


# ---------------------------------------------------------------------------
# Labels (GT8 — same as tfidf_experiment.py)
# ---------------------------------------------------------------------------

def build_gt8_labels(records):
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in ["total_comments", "comment_word_count"]:
            repo_stats[r["repo"]][f].append(r.get(f, 0))
    repo_params = {}
    for repo, fdict in repo_stats.items():
        repo_params[repo] = {}
        for f, vals in fdict.items():
            arr = np.array(vals, dtype=float)
            repo_params[repo][f] = {"mean": arr.mean(), "std": arr.std() or 1.0}
    composites = [
        sum((r.get(f, 0) - repo_params[r["repo"]][f]["mean"])
            / repo_params[r["repo"]][f]["std"]
            for f in ["total_comments", "comment_word_count"])
        for r in records
    ]
    repo_comp = defaultdict(list)
    for r, s in zip(records, composites):
        repo_comp[r["repo"]].append(s)
    repo_med = {repo: np.median(vals) for repo, vals in repo_comp.items()}
    return np.array([1 if s > repo_med[r["repo"]] else 0
                     for r, s in zip(records, composites)])


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------

def build_structural(records):
    X = []
    for r in records:
        row = []
        for f in STRUCTURAL_FEATURES:
            if f == "body_word_count":
                row.append(len((r.get("body", "") or "").split()))
            else:
                row.append(float(r.get(f, 0) or 0))
        X.append(row)
    return np.array(X, dtype=float)


def build_texts(records, include_diff=False):
    texts = []
    for r in records:
        t = f"{r.get('title', '')} {r.get('body', '') or ''}"
        if include_diff:
            # First 300 chars of diff — enough to capture function names,
            # import changes, SQL keywords without overwhelming the model
            diff_snippet = (r.get("diff", "") or "")[:300]
            t = f"{t} {diff_snippet}"
        texts.append(t.strip())
    return texts


def build_embeddings(texts, model_name, batch_size=64):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed.\n"
            "Run: pip install sentence-transformers --break-system-packages"
        )
    print(f"  Loading {model_name} ...")
    model = SentenceTransformer(model_name)
    print(f"  Encoding {len(texts)} texts (batch_size={batch_size}) ...")
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    print(f"  Embedding shape: {embeddings.shape}")
    return embeddings


# ---------------------------------------------------------------------------
# CV runner
# ---------------------------------------------------------------------------

def run_cv(X, y, folds=5, label=""):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    aucs, f1s, accs = [], [], []
    for tr, te in skf.split(X, y):
        rf = RandomForestClassifier(100, random_state=42, n_jobs=-1)
        rf.fit(X[tr], y[tr])
        preds = rf.predict(X[te])
        proba = rf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], proba))
        f1s.append(f1_score(y[te], preds, pos_label=1, zero_division=0))
        accs.append(accuracy_score(y[te], preds))
    return {
        "label": label,
        "auc":   round(float(np.mean(aucs)), 4),
        "auc_std": round(float(np.std(aucs)), 4),
        "f1":    round(float(np.mean(f1s)),  4),
        "acc":   round(float(np.mean(accs)), 4),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    parser.add_argument("--model",   default="minilm",
                        choices=list(EMBEDDING_MODELS.keys()) + ["all"],
                        help="Embedding model to use. 'all' runs all three.")
    parser.add_argument("--include-diff", action="store_true",
                        help="Include first 300 chars of diff in embedding input")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", default="results/rq1_embeddings.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f"\nLoading: {args.dataset}")
    records = json.load(open(args.dataset))
    repo_counts = Counter(r["repo"] for r in records)
    print(f"  {len(records)} PRs across {len(repo_counts)} repos:")
    for repo, n in repo_counts.items():
        print(f"    {repo}: {n}")

    y = build_gt8_labels(records)
    print(f"\n  GT8 label balance: {y.mean():.2f} high-effort ({y.sum()}/{len(y)})")

    X_struct = build_structural(records)
    texts    = build_texts(records, include_diff=args.include_diff)
    diff_tag = " (+diff)" if args.include_diff else ""

    # Models to run
    models_to_run = list(EMBEDDING_MODELS.keys()) if args.model == "all" else [args.model]

    results = []

    for model_key in models_to_run:
        model_name = EMBEDDING_MODELS[model_key]
        print(f"\n{'='*60}")
        print(f"  Model: {model_name}{diff_tag}")
        print(f"{'='*60}")

        emb = build_embeddings(texts, model_name)
        X_comb = np.hstack([X_struct, emb])

        label = f"Struct + {model_key.upper()}{diff_tag} ({emb.shape[1]}+8 dim)"
        r = run_cv(X_comb, y, folds=args.folds, label=label)
        results.append(r)
        print(f"  → AUC={r['auc']:.4f} ± {r['auc_std']:.4f}  F1={r['f1']:.4f}")

    # --- Summary table ---
    print(f"\n{'='*72}")
    print(f"  RESULTS: GT8, {args.folds}-fold CV")
    print(f"{'='*72}")
    print(f"  {'Experiment':<50} {'AUC':>7}  {'±':>6}  {'F1':>7}")
    print(f"  {'-'*68}")

    # Print reference baselines first
    for name, auc in BASELINES.items():
        print(f"  {name:<50} {auc:>7.4f}  {'(ref)':>6}")

    print(f"  {'-'*68}")
    for r in results:
        delta = r["auc"] - BASELINES["Structural only (8)"]
        flag = " ★" if r["auc"] == max(x["auc"] for x in results) else ""
        print(f"  {r['label']:<50} {r['auc']:>7.4f}  {r['auc_std']:>6.4f}  "
              f"{r['f1']:>7.4f}  ({delta:+.4f} vs structural){flag}")

    print(f"\n  TF-IDF best was +0.008 AUC (50 features).")
    best = max(results, key=lambda x: x["auc"])
    delta_vs_tfidf = best["auc"] - BASELINES["Struct + TF-IDF best (50)"]
    if delta_vs_tfidf > 0.01:
        print(f"  Embeddings beat TF-IDF by +{delta_vs_tfidf:.4f} — semantic meaning adds real signal.")
    elif delta_vs_tfidf > 0:
        print(f"  Embeddings marginally beat TF-IDF (+{delta_vs_tfidf:.4f}) — small but consistent gain.")
    else:
        print(f"  Embeddings do NOT beat TF-IDF ({delta_vs_tfidf:.4f}) — bag-of-words is sufficient here.")
        print(f"  PR text in any form has weak signal for effort prediction.")

    # Save
    out = {
        "baselines": BASELINES,
        "embedding_results": results,
        "include_diff": args.include_diff,
        "folds": args.folds,
    }
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nSaved: {args.out}\n")


if __name__ == "__main__":
    main()

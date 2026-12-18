"""
RQ1 Experiment: Do PR-text embeddings improve effort prediction?
================================================================
Corrected version of the embeddings experiment (Task 5).

WHAT CHANGED vs. the earlier script
  1. Baselines are computed in the SAME run, on the SAME folds
     (no hard-coded numbers, no leaky "Struct + Social" baseline).
  2. TF-IDF is fit INSIDE each training fold (fixed config, chosen up front).
  3. Embeddings are compressed inside each fold before the Random Forest:
       - PCA to --pca-dims components, and
       - a stacked "text score" (logistic regression on the embedding,
         out-of-fold on the training part), added as ONE feature.
     This stops 384/768 embedding columns from crowding out the 8
     structural features in the forest.
  4. Adds "text only" rows so the signal in the text alone is visible.
  5. Strips PR-template boilerplate (HTML comments, headings, checklists)
     before embedding.
  6. --include-diff uses ADDED code lines (not the diff header).
  7. Repeated stratified CV (default 5 x 5), stratified by repo AND label,
     per-fold scores saved, and paired tests against the structural
     baseline (Nadeau-Bengio corrected t-test + Wilcoxon).
  8. Embeddings are cached to disk.

LABEL: GT8 (total_comments + comment_word_count, per-repo z-score,
       per-repo median split). Same as the other RQ1 scripts.

NO social features are used anywhere (they overlap with the label).

USAGE
  pip install sentence-transformers scikit-learn scipy numpy
  python run_semantic_embeddings_effort_prediction.py \
      --dataset data/pr_dataset_multi_repo.json --model all

  Options:
    --model minilm|mpnet|codebert|all   (default: all)
    --include-diff        add added code lines to the text
    --diff-chars 2000     max characters of added code lines
    --pca-dims 32         PCA components for the embedding block
    --splits 5 --repeats 5
    --out results/rq1_embeddings.json
    --cache-dir cache/embeddings
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

SEED = 42

STRUCTURAL_FEATURES = [
    "body_word_count", "additions", "deletions", "files_changed",
    "commit_count", "cyclomatic_delta_total", "max_nesting_depth",
    "logic_density_total",
]

EMBEDDING_MODELS = {
    "minilm":   "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet":    "sentence-transformers/all-mpnet-base-v2",
    # Not a sentence-embedding model: sentence-transformers adds mean
    # pooling automatically (it prints a warning). Mention this in the paper.
    "codebert": "microsoft/codebert-base",
}

# Fixed TF-IDF config, chosen up front (not tuned on this data).
TFIDF_MAX_FEATURES = 50


# ---------------------------------------------------------------------------
# Labels: GT8 @ per-repo median (identical to the other RQ1 scripts)
# ---------------------------------------------------------------------------

def build_gt8_labels(records):
    fields = ["total_comments", "comment_word_count"]
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in fields:
            repo_stats[r["repo"]][f].append(r.get(f, 0) or 0)
    params = {
        repo: {f: (np.mean(v), np.std(v) or 1.0) for f, v in fd.items()}
        for repo, fd in repo_stats.items()
    }
    comp = np.array([
        sum(((r.get(f, 0) or 0) - params[r["repo"]][f][0]) / params[r["repo"]][f][1]
            for f in fields)
        for r in records
    ])
    repo_med = {}
    for repo in params:
        repo_med[repo] = np.median([c for c, r in zip(comp, records) if r["repo"] == repo])
    return np.array([1 if c > repo_med[r["repo"]] else 0 for c, r in zip(comp, records)])


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def build_structural(records):
    rows = []
    for r in records:
        row = []
        for f in STRUCTURAL_FEATURES:
            if f == "body_word_count":
                row.append(len((r.get("body") or "").split()))
            else:
                row.append(float(r.get(f, 0) or 0))
        rows.append(row)
    return np.array(rows, dtype=float)


HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
CHECKLIST    = re.compile(r"^\s*[-*]\s*\[[ xX]\].*$", re.MULTILINE)
HEADING      = re.compile(r"^\s*#{1,6}\s.*$", re.MULTILINE)
URL          = re.compile(r"https?://\S+")
BOILERPLATE  = [
    # Django PR template sentences that survive the rules above
    "provide a concise overview of the issue or rationale behind the proposed changes.",
]


def clean_body(body):
    """Remove PR-template boilerplate so embeddings reflect the author's words."""
    text = body or ""
    text = HTML_COMMENT.sub(" ", text)
    text = CHECKLIST.sub(" ", text)
    text = HEADING.sub(" ", text)
    text = URL.sub(" ", text)
    low = text.lower()
    for b in BOILERPLATE:
        idx = low.find(b)
        while idx != -1:
            text = text[:idx] + text[idx + len(b):]
            low = text.lower()
            idx = low.find(b)
    return re.sub(r"\s+", " ", text).strip()


def added_code_lines(diff, max_chars):
    """Keep only added lines ('+' but not '+++' headers)."""
    lines = []
    for line in (diff or "").splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            s = line[1:].strip()
            if s:
                lines.append(s)
    return " ".join(lines)[:max_chars]


def build_texts(records, include_diff, diff_chars):
    texts = []
    for r in records:
        t = f"{r.get('title') or ''}. {clean_body(r.get('body'))}"
        if include_diff:
            t = f"{t} {added_code_lines(r.get('diff'), diff_chars)}"
        texts.append(t.strip())
    return texts


def build_embeddings(texts, model_key, cache_dir):
    from sentence_transformers import SentenceTransformer

    model_name = EMBEDDING_MODELS[model_key]
    key = hashlib.sha1(("\n".join(texts) + model_name).encode("utf-8")).hexdigest()[:16]
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{model_key}_{key}.npy")
    if os.path.exists(path):
        print(f"  Loaded cached embeddings: {path}")
        return np.load(path)

    print(f"  Loading {model_name} ...")
    model = SentenceTransformer(model_name)
    tok = model.tokenizer
    max_len = model.max_seq_length
    n_trunc = sum(len(tok(t, add_special_tokens=True)["input_ids"]) > max_len for t in texts)
    print(f"  max_seq_length={max_len}; {n_trunc}/{len(texts)} texts "
          f"({n_trunc / len(texts):.0%}) will be truncated")
    emb = model.encode(texts, batch_size=32, show_progress_bar=True,
                       normalize_embeddings=True)
    np.save(path, emb)
    print(f"  Embedding shape: {emb.shape}  (cached to {path})")
    return emb


# ---------------------------------------------------------------------------
# Per-fold feature builders (everything learned is fit on the TRAIN part)
# ---------------------------------------------------------------------------

def rf():
    return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)


def text_score(E_tr, y_tr, E_te):
    """Stacked text score: logistic regression on the embedding.
    Train rows get OUT-OF-FOLD predictions (inner CV) so the forest never
    sees a score fit on its own label."""
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s_tr = cross_val_predict(lr, E_tr, y_tr, cv=inner, method="predict_proba")[:, 1]
    lr.fit(E_tr, y_tr)
    s_te = lr.predict_proba(E_te)[:, 1]
    return s_tr.reshape(-1, 1), s_te.reshape(-1, 1)


def pca_block(E_tr, E_te, k):
    k = min(k, E_tr.shape[1], E_tr.shape[0] - 1)
    p = PCA(n_components=k, random_state=SEED).fit(E_tr)
    return p.transform(E_tr), p.transform(E_te)


def tfidf_block(texts, tr, te):
    v = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2),
                        min_df=2, sublinear_tf=True)
    A_tr = v.fit_transform([texts[i] for i in tr]).toarray()
    A_te = v.transform([texts[i] for i in te]).toarray()
    return A_tr, A_te


def evaluate(X_tr, y_tr, X_te, y_te):
    m = rf().fit(X_tr, y_tr)
    proba = m.predict_proba(X_te)[:, 1]
    return roc_auc_score(y_te, proba), f1_score(y_te, (proba >= 0.5).astype(int),
                                                zero_division=0)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def corrected_t_test(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated CV."""
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("nan"), float("nan")
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--model", default="all", choices=list(EMBEDDING_MODELS) + ["all"])
    ap.add_argument("--include-diff", action="store_true")
    ap.add_argument("--diff-chars", type=int, default=2000)
    ap.add_argument("--pca-dims", type=int, default=32)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results/rq1_embeddings.json")
    ap.add_argument("--cache-dir", default="cache/embeddings")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    records = json.load(open(args.dataset, encoding="utf-8"))
    repos = [r["repo"] for r in records]
    print(f"\nLoaded {len(records)} PRs: {dict(Counter(repos))}")

    y = build_gt8_labels(records)
    print(f"GT8 @ per-repo median: {y.sum()} high / {len(y) - y.sum()} low")

    X_struct = build_structural(records)
    texts = build_texts(records, args.include_diff, args.diff_chars)
    tag = "+diff" if args.include_diff else ""

    model_keys = list(EMBEDDING_MODELS) if args.model == "all" else [args.model]
    embeddings = {k: build_embeddings(texts, k, args.cache_dir) for k in model_keys}

    # Stratify by repo AND label so every fold keeps each repo's 50/50 balance.
    repo_ids = {r: i for i, r in enumerate(sorted(set(repos)))}
    strata = np.array([repo_ids[r] * 2 + lab for r, lab in zip(repos, y)])
    cv = RepeatedStratifiedKFold(n_splits=args.splits, n_repeats=args.repeats,
                                 random_state=SEED)

    conditions = ["Structural only", f"Struct + TF-IDF({TFIDF_MAX_FEATURES})"]
    for k in model_keys:
        conditions += [
            f"{k.upper()}{tag} only (PCA {args.pca_dims})",
            f"Struct + {k.upper()}{tag} (PCA {args.pca_dims})",
            f"Struct + {k.upper()}{tag} text score",
        ]
    scores = {c: {"auc": [], "f1": []} for c in conditions}

    n_folds = args.splits * args.repeats
    for fold, (tr, te) in enumerate(cv.split(X_struct, strata), start=1):
        print(f"  fold {fold}/{n_folds}", end="\r")
        S_tr, S_te = X_struct[tr], X_struct[te]
        y_tr, y_te = y[tr], y[te]

        def add(name, Xa, Xb):
            auc, f1 = evaluate(Xa, y_tr, Xb, y_te)
            scores[name]["auc"].append(auc)
            scores[name]["f1"].append(f1)

        add("Structural only", S_tr, S_te)
        T_tr, T_te = tfidf_block(texts, tr, te)
        add(f"Struct + TF-IDF({TFIDF_MAX_FEATURES})",
            np.hstack([S_tr, T_tr]), np.hstack([S_te, T_te]))

        for k in model_keys:
            E = embeddings[k]
            P_tr, P_te = pca_block(E[tr], E[te], args.pca_dims)
            add(f"{k.upper()}{tag} only (PCA {args.pca_dims})", P_tr, P_te)
            add(f"Struct + {k.upper()}{tag} (PCA {args.pca_dims})",
                np.hstack([S_tr, P_tr]), np.hstack([S_te, P_te]))
            s_tr, s_te = text_score(E[tr], y_tr, E[te])
            add(f"Struct + {k.upper()}{tag} text score",
                np.hstack([S_tr, s_tr]), np.hstack([S_te, s_te]))
    print()

    n_test = len(y) / args.splits
    n_train = len(y) - n_test
    base = np.array(scores["Structural only"]["auc"])

    print(f"\n{'=' * 96}")
    print(f"  GT8 @ p50, {args.splits}-fold x {args.repeats} repeats "
          f"(stratified by repo + label), Random Forest (100 trees)")
    print(f"{'=' * 96}")
    print(f"  {'Condition':<38} {'AUC':>7} {'±sd':>6} {'F1':>7}  "
          f"{'ΔAUC':>7}  {'p (corr. t)':>11}  {'p (Wilcoxon)':>12}")
    print(f"  {'-' * 92}")

    summary = []
    for c in conditions:
        auc = np.array(scores[c]["auc"])
        f1 = np.array(scores[c]["f1"])
        row = {"condition": c,
               "auc_mean": round(float(auc.mean()), 4),
               "auc_std": round(float(auc.std(ddof=1)), 4),
               "f1_mean": round(float(f1.mean()), 4),
               "auc_per_fold": [round(float(a), 4) for a in auc],
               "f1_per_fold": [round(float(v), 4) for v in f1]}
        if c != "Structural only":
            d = auc - base
            _, p_t = corrected_t_test(d, n_train, n_test)
            try:
                p_w = float(stats.wilcoxon(d).pvalue)
            except ValueError:
                p_w = float("nan")
            row.update(delta_auc_vs_structural=round(float(d.mean()), 4),
                       p_corrected_t=round(p_t, 4), p_wilcoxon=round(p_w, 4))
            print(f"  {c:<38} {row['auc_mean']:>7.4f} {row['auc_std']:>6.4f} "
                  f"{row['f1_mean']:>7.4f}  {d.mean():>+7.4f}  {p_t:>11.4f}  {p_w:>12.4f}")
        else:
            print(f"  {c:<38} {row['auc_mean']:>7.4f} {row['auc_std']:>6.4f} "
                  f"{row['f1_mean']:>7.4f}  {'(ref)':>7}")
        summary.append(row)

    print("\n  Read the corrected t-test p-value: the Wilcoxon test treats the "
          "overlapping CV folds as independent and is too optimistic.")
    print("  A gain only counts if p (corr. t) < 0.05.\n")

    out = {
        "experiment": "RQ1 embeddings vs structural (corrected)",
        "dataset": args.dataset,
        "n_prs": len(records),
        "repos": dict(Counter(repos)),
        "label": "GT8 (total_comments + comment_word_count), per-repo median",
        "cv": {"splits": args.splits, "repeats": args.repeats,
               "stratified_by": "repo + label", "seed": SEED},
        "settings": {"include_diff": args.include_diff, "diff_chars": args.diff_chars,
                     "pca_dims": args.pca_dims, "tfidf_max_features": TFIDF_MAX_FEATURES,
                     "models": {k: EMBEDDING_MODELS[k] for k in model_keys},
                     "text": "title + body with template boilerplate removed"},
        "results": summary,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {args.out}\n")


if __name__ == "__main__":
    main()
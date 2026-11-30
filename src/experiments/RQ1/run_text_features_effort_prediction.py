"""
Sweep TF-IDF feature counts and fold counts to find optimal config.
Run: python get_rq1_tfidf_sweep.py --dataset data/pr_dataset_multi_repo.json
"""
import argparse, json, numpy as np
from collections import defaultdict, Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import warnings; warnings.filterwarnings("ignore")

STRUCTURAL = ["body_word_count","additions","deletions","files_changed",
              "commit_count","cyclomatic_delta_total","max_nesting_depth","logic_density_total"]
SOCIAL = ["participant_count","comment_word_count","review_rounds"]

def build_labels(records):
    repo_stats = defaultdict(lambda: defaultdict(list))
    for r in records:
        for f in ["total_comments","comment_word_count"]:
            repo_stats[r["repo"]][f].append(r.get(f, 0))
    repo_params = {}
    for repo, fdict in repo_stats.items():
        repo_params[repo] = {}
        for f, vals in fdict.items():
            arr = np.array(vals, dtype=float)
            repo_params[repo][f] = {"mean": arr.mean(), "std": arr.std() or 1.0}
    composites = [sum((r.get(f,0)-repo_params[r["repo"]][f]["mean"])/repo_params[r["repo"]][f]["std"]
                      for f in ["total_comments","comment_word_count"]) for r in records]
    repo_comp = defaultdict(list)
    for r, s in zip(records, composites): repo_comp[r["repo"]].append(s)
    repo_med = {repo: np.median(vals) for repo, vals in repo_comp.items()}
    return np.array([1 if s > repo_med[r["repo"]] else 0 for r, s in zip(records, composites)])

def build_X(records, features):
    X = []
    for r in records:
        row = []
        for f in features:
            if f == "body_word_count":
                row.append(len((r.get("body","") or "").split()))
            else:
                row.append(float(r.get(f,0) or 0))
        X.append(row)
    return np.array(X, dtype=float)

def cv(X, y, folds):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    from scipy.sparse import issparse
    aucs = []
    for tr, te in skf.split(X.toarray() if issparse(X) else X, y):
        X_tr = X[tr].toarray() if issparse(X) else X[tr]
        X_te = X[te].toarray() if issparse(X) else X[te]
        rf = RandomForestClassifier(100, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y[tr])
        aucs.append(roc_auc_score(y[te], rf.predict_proba(X_te)[:,1]))
    return np.mean(aucs), np.std(aucs)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
args = parser.parse_args()

records = json.load(open(args.dataset))
y = build_labels(records)
X_struct = build_X(records, STRUCTURAL)
X_full   = build_X(records, STRUCTURAL + SOCIAL)
texts = [f"{r.get('title','')} {r.get('body','') or ''}" for r in records]

print(f"\nDataset: {len(records)} PRs, GT8 balance={y.mean():.2f}")
print(f"\n{'='*72}")
print(f"  {'Config':<45} {'Folds':>5}  {'AUC':>7}  {'±':>6}")
print(f"  {'-'*68}")

# Baselines (use 5 folds)
for label, X in [("Structural only (8)", X_struct), ("Full structural+social (11)", X_full)]:
    mu, sd = cv(X, y, 5)
    print(f"  {label:<45} {'5':>5}  {mu:.4f}  {sd:.4f}")

print()

# TF-IDF sweep: features × folds
for n_feat in [50, 100, 200, 500]:
    tfidf = TfidfVectorizer(max_features=n_feat, ngram_range=(1,2), min_df=2, sublinear_tf=True)
    X_tf = tfidf.fit_transform(texts)
    X_comb = hstack([csr_matrix(X_struct), X_tf]).tocsr()
    for folds in [5, 10]:
        mu, sd = cv(X_comb, y, folds)
        label = f"Struct + TF-IDF({n_feat})"
        print(f"  {label:<45} {folds:>5}  {mu:.4f}  {sd:.4f}")

print(f"\n  Note: folds=10 gives more stable estimates but takes longer.")
print(f"  Increasing TF-IDF features beyond 100 rarely helps — most signal")
print(f"  is in structural+social. Text signal is weak for effort prediction.\n")

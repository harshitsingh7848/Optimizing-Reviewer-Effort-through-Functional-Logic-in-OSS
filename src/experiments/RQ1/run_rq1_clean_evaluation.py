"""
RQ1 clean evaluation (Tasks 27, 28, 31 + baselines)
===================================================
One protocol for every condition:
  - Label: GT8 (total_comments + comment_word_count), per-repo z-score,
    per-repo median split  (same as all other RQ1 scripts)
  - Repeated stratified CV: 5 folds x 5 repeats, stratified by repo + label
  - Random Forest (100 trees, seed 42); anything learned from data
    (TF-IDF, scalers) is fit on the training part of each fold only
  - Paired comparison vs "Structural (8)" with the Nadeau-Bengio
    corrected resampled t-test
  - Metrics: AUC, F1 (high-effort class), Precision@10% (ranking)

Parts
  1. Baselines + main models            (baselines, Task 28)
  2. Leakage check: social features     (Task 27)
  3. Cross-repo, structural only        (Task 27)
  4. Ground-truth validity: each GT vs effort signals OUTSIDE its own
     definition                         (Task 31)
  5. Permutation importance (held-out)  (improvement #9)

Usage:
  python run_rq1_clean_evaluation.py --dataset data/pr_dataset_multi_repo.json
"""

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
import warnings

warnings.filterwarnings("ignore")
SEED = 42

STRUCTURAL = ["body_word_count", "additions", "deletions", "files_changed",
              "commit_count", "cyclomatic_delta_total", "max_nesting_depth",
              "logic_density_total"]
SIZE_ONLY = ["additions", "deletions", "files_changed"]
REVIEW_FIELDS = ["total_comments", "review_rounds", "comment_word_count",
                 "participant_count", "review_duration_hours"]

GTS = {
    "GT1 comments":            ["total_comments"],
    "GT2 rounds":              ["review_rounds"],
    "GT3 wordiness":           ["comment_word_count"],
    "GT4 participants":        ["participant_count"],
    "GT5 duration":            ["review_duration_hours"],
    "GT6 C+R+W":               ["total_comments", "review_rounds", "comment_word_count"],
    "GT7 C+R":                 ["total_comments", "review_rounds"],
    "GT8 C+W":                 ["total_comments", "comment_word_count"],
    "GT9 C+R+W+D":             ["total_comments", "review_rounds", "comment_word_count",
                                "review_duration_hours"],
}


# ---------------------------------------------------------------------------
# Labels and features
# ---------------------------------------------------------------------------

def gt_labels(records, fields):
    """Per-repo z-score of each field, summed, split at the per-repo median
    (single fields: plain per-repo median). Same as the existing scripts."""
    repos = [r["repo"] for r in records]
    if len(fields) == 1:
        f = fields[0]
        med = {rp: np.median([r.get(f, 0) or 0 for r in records if r["repo"] == rp])
               for rp in set(repos)}
        return np.array([1 if (r.get(f, 0) or 0) > med[r["repo"]] else 0 for r in records])
    stat = {}
    for rp in set(repos):
        sub = [r for r in records if r["repo"] == rp]
        stat[rp] = {f: (np.mean([s.get(f, 0) or 0 for s in sub]),
                        np.std([s.get(f, 0) or 0 for s in sub]) or 1.0) for f in fields}
    comp = np.array([sum(((r.get(f, 0) or 0) - stat[r["repo"]][f][0]) / stat[r["repo"]][f][1]
                         for f in fields) for r in records])
    med = {rp: np.median(comp[[i for i, x in enumerate(repos) if x == rp]]) for rp in set(repos)}
    return np.array([1 if c > med[rp] else 0 for c, rp in zip(comp, repos)])


def feats(records, names):
    out = []
    for r in records:
        row = []
        for f in names:
            if f == "body_word_count":
                row.append(len((r.get("body") or "").split()))
            else:
                row.append(float(r.get(f, 0) or 0))
        out.append(row)
    return np.array(out, dtype=float)


def rf():
    return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)


def logreg():
    return make_pipeline(FunctionTransformer(lambda X: np.log1p(np.clip(X, 0, None))),
                         StandardScaler(), LogisticRegression(max_iter=2000))


def precision_at(y_true, score, frac=0.10):
    k = max(1, int(round(len(score) * frac)))
    top = np.argsort(-score)[:k]
    return float(np.mean(y_true[top]))


def corrected_t(d, n_train, n_test):
    d = np.asarray(d, float)
    k, var = len(d), d.var(ddof=1)
    if var == 0:
        return float("nan")
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), df=k - 1))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pr_dataset_multi_repo.json")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results/rq1_clean_evaluation.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    recs = json.load(open(args.dataset, encoding="utf-8"))
    repos = np.array([r["repo"] for r in recs])
    y = gt_labels(recs, GTS["GT8 C+W"])
    print(f"{len(recs)} PRs {dict(Counter(repos))}; GT8 high={y.sum()} low={len(y)-y.sum()}")

    X_struct = feats(recs, STRUCTURAL)
    X_size = feats(recs, SIZE_ONLY)
    lines_changed = X_size[:, 0] + X_size[:, 1]
    texts = [f"{r.get('title') or ''} {r.get('body') or ''}" for r in recs]
    X_social_leaky = feats(recs, ["participant_count", "review_rounds", "comment_word_count"])
    X_social_noncomp = feats(recs, ["participant_count", "review_rounds"])

    rid = {r: i for i, r in enumerate(sorted(set(repos)))}
    strata = np.array([rid[r] * 2 + l for r, l in zip(repos, y)])
    cv = RepeatedStratifiedKFold(n_splits=args.splits, n_repeats=args.repeats, random_state=SEED)

    conds = [
        "Majority class (baseline)",
        "Lines changed, no model (baseline)",
        "Size only: RF on 3 size features (baseline)",
        "Structural (8): RF",
        "Structural (8): logistic regression (log1p)",
        "Structural + TF-IDF(50), fit in-fold",
        "Structural + TF-IDF(100), fit in-fold",
        "LEAKY: Structural + social incl. comment_word_count",
        "POST-REVIEW: Structural + participants + rounds",
    ]
    S = {c: defaultdict(list) for c in conds}
    imp_acc = defaultdict(list)

    def score(name, yt, proba, pred=None):
        S[name]["auc"].append(roc_auc_score(yt, proba))
        if pred is None:
            pred = (proba >= 0.5).astype(int)
        S[name]["f1"].append(f1_score(yt, pred, zero_division=0))
        S[name]["p_at_10"].append(precision_at(yt, proba))

    for fold, (tr, te) in enumerate(cv.split(X_struct, strata), 1):
        print(f"  fold {fold}/{args.splits*args.repeats}", end="\r")
        ytr, yte = y[tr], y[te]

        maj = np.full(len(te), ytr.mean())
        S["Majority class (baseline)"]["auc"].append(0.5)
        S["Majority class (baseline)"]["f1"].append(
            f1_score(yte, np.full(len(te), int(ytr.mean() >= 0.5)), zero_division=0))
        S["Majority class (baseline)"]["p_at_10"].append(float(yte.mean()))

        lc = lines_changed[te]
        S["Lines changed, no model (baseline)"]["auc"].append(roc_auc_score(yte, lc))
        thr = np.median(lines_changed[tr])
        S["Lines changed, no model (baseline)"]["f1"].append(
            f1_score(yte, (lc > thr).astype(int), zero_division=0))
        S["Lines changed, no model (baseline)"]["p_at_10"].append(precision_at(yte, lc))

        m = rf().fit(X_size[tr], ytr)
        score("Size only: RF on 3 size features (baseline)", yte, m.predict_proba(X_size[te])[:, 1])

        m = rf().fit(X_struct[tr], ytr)
        score("Structural (8): RF", yte, m.predict_proba(X_struct[te])[:, 1])
        if fold <= args.splits:  # permutation importance on held-out folds of repeat 1
            pi = permutation_importance(m, X_struct[te], yte, scoring="roc_auc",
                                        n_repeats=5, random_state=SEED, n_jobs=-1)
            for f, v in zip(STRUCTURAL, pi.importances_mean):
                imp_acc[f].append(v)

        m = logreg().fit(X_struct[tr], ytr)
        score("Structural (8): logistic regression (log1p)", yte, m.predict_proba(X_struct[te])[:, 1])

        for k in (50, 100):
            v = TfidfVectorizer(max_features=k, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            Ttr = v.fit_transform([texts[i] for i in tr]).toarray()
            Tte = v.transform([texts[i] for i in te]).toarray()
            m = rf().fit(np.hstack([X_struct[tr], Ttr]), ytr)
            score(f"Structural + TF-IDF({k}), fit in-fold", yte,
                  m.predict_proba(np.hstack([X_struct[te], Tte]))[:, 1])

        Xl = np.hstack([X_struct, X_social_leaky])
        m = rf().fit(Xl[tr], ytr)
        score("LEAKY: Structural + social incl. comment_word_count", yte, m.predict_proba(Xl[te])[:, 1])
        Xp = np.hstack([X_struct, X_social_noncomp])
        m = rf().fit(Xp[tr], ytr)
        score("POST-REVIEW: Structural + participants + rounds", yte, m.predict_proba(Xp[te])[:, 1])
    print()

    n_test = len(y) / args.splits
    n_train = len(y) - n_test
    base = np.array(S["Structural (8): RF"]["auc"])
    part1 = []
    print("\nPART 1-2  Main results (GT8 @ p50, 5x5 CV)")
    print(f"  {'Condition':<52}{'AUC':>7}{'sd':>7}{'F1':>7}{'P@10%':>7}{'dAUC':>8}{'p':>8}")
    for c in conds:
        a, f, p = (np.array(S[c][k]) for k in ("auc", "f1", "p_at_10"))
        row = dict(condition=c, auc=round(a.mean(), 4), auc_sd=round(a.std(ddof=1), 4),
                   f1=round(f.mean(), 4), precision_at_10pct=round(p.mean(), 4))
        if c != "Structural (8): RF" and not c.startswith("Majority"):
            d = a - base
            row.update(delta_auc=round(d.mean(), 4), p_corrected_t=round(corrected_t(d, n_train, n_test), 4))
            tail = f"{d.mean():>+8.4f}{row['p_corrected_t']:>8.4f}"
        else:
            tail = f"{'(ref)' if c.startswith('Structural (8): RF') else '':>8}{'':>8}"
        part1.append(row)
        print(f"  {c:<52}{row['auc']:>7.4f}{row['auc_sd']:>7.4f}{row['f1']:>7.4f}"
              f"{row['precision_at_10pct']:>7.4f}{tail}")

    # PART 3: leave-one-repo-out, structural only
    print("\nPART 3  Cross-repo (train on 2 repos, test on the 3rd), structural only")
    part3 = {}
    for test_repo in sorted(set(repos)):
        tr = np.where(repos != test_repo)[0]
        te = np.where(repos == test_repo)[0]
        res = {}
        for name, X in [("structural_8", X_struct), ("lines_changed_only", None)]:
            if X is None:
                proba = lines_changed[te]
                res[name] = {"auc": round(roc_auc_score(y[te], proba), 4)}
            else:
                m = rf().fit(X[tr], y[tr])
                proba = m.predict_proba(X[te])[:, 1]
                res[name] = {"auc": round(roc_auc_score(y[te], proba), 4),
                             "f1": round(f1_score(y[te], (proba >= .5).astype(int)), 4)}
        part3[test_repo] = res
        print(f"  test={test_repo:<28} structural AUC={res['structural_8']['auc']:.4f} "
              f"F1={res['structural_8']['f1']:.4f}   lines-changed AUC={res['lines_changed_only']['auc']:.4f}")

    # PART 4: ground-truth validity using fields outside each GT's definition
    print("\nPART 4  GT validity: AUC of each independent review signal for separating the GT's high/low"
          "\n        (signals that are part of the GT's own definition are excluded; 0.5 = no agreement)")
    part4 = {}
    for g, fields in GTS.items():
        lab = gt_labels(recs, fields)
        indep = [f for f in REVIEW_FIELDS if f not in fields]
        per = {}
        for f in indep:
            vals = np.array([float(r.get(f, 0) or 0) for r in recs])
            # within-repo AUC, averaged over repos (removes repo scale differences)
            aucs = []
            for rp in sorted(set(repos)):
                idx = repos == rp
                if len(set(lab[idx])) == 2:
                    aucs.append(roc_auc_score(lab[idx], vals[idx]))
            per[f] = round(float(np.mean(aucs)), 4)
        common = [f for f in ["review_rounds", "review_duration_hours", "participant_count"] if f in per]
        part4[g] = {"balance_high": round(float(lab.mean()), 3), "independent_signal_auc": per,
                    "mean_all_independent": round(float(np.mean(list(per.values()))), 4),
                    "mean_common_set": round(float(np.mean([per[f] for f in common])), 4) if common else None,
                    "common_set": common}
        print(f"  {g:<18} balance={lab.mean():.2f}  mean(indep)={part4[g]['mean_all_independent']:.3f}  "
              + "  ".join(f"{k}={v:.3f}" for k, v in per.items()))

    # PART 5: permutation importance
    print("\nPART 5  Permutation importance (held-out AUC drop), structural RF, GT8")
    part5 = {f: round(float(np.mean(v)), 4) for f, v in imp_acc.items()}
    for f, v in sorted(part5.items(), key=lambda x: -x[1]):
        print(f"  {f:<26}{v:+.4f}")

    out = dict(experiment="RQ1 clean evaluation (Tasks 27, 28, 31 + baselines)",
               dataset=args.dataset, n_prs=len(recs), repos=dict(Counter(repos.tolist())),
               label="GT8, per-repo median", cv=f"{args.splits}x{args.repeats} repeated, stratified by repo+label",
               part1_main=part1, part3_cross_repo=part3, part4_gt_validity=part4,
               part5_permutation_importance=part5,
               notes=["LEAKY row uses comment_word_count, which is part of the GT8 label: not a valid result.",
                      "POST-REVIEW row uses signals only known after review: not usable for pre-review prioritization.",
                      "Structural features are taken at merge time (see Task 29)."])
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

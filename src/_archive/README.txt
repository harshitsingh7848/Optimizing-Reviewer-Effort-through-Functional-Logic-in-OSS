Archived scripts (moved Dec 17, 2026)

Replaced by newer scripts; kept for history only. Their results are in results/_archive/
and figures/_archive/. Do not use them for new results.

- get_rq2_risk_classifier.py      -> src/experiments/RQ2/get_rq2_risk_fixed.py (Task 33)
- get_rq2_risk_diff_pass.py          and src/experiments/RQ2/get_rq2_risk_v2.py (Task 38).
- get_rq2_risk_extended.py           The old keyword classifiers had ~2% precision (Task 12).
- RQ1/run_text_features_effort_prediction.py -> src/experiments/RQ1/run_rq1_clean_evaluation.py
                                    (TF-IDF fitted inside each fold)
- RQ1/validate_ground_truth.py    -> part 4 of run_rq1_clean_evaluation.py (the old check was
                                    circular: it validated labels with their own parts)

Archived results (moved Dec 17, 2026)

These files were made by scripts that were later removed, because newer
scripts do the same work. They are kept only for history. Do not cite them.

- rq1_all_gt_confusion/results.json: old comparison of the 9 ground truths.
  Its "best_by_accuracy" entry (GT4 at p75) is misleading: GT4 at p75 predicts
  "low" almost every time (class imbalance), so accuracy looks high.
  Replaced by results/rq1_clean_evaluation.json (GT8 chosen by construct
  validity, see meeting log Task 30).
- rq1_priority_poc_results.json, rq1_gt_comparison_results.json: early RQ1 POC
  outputs. Replaced by results/rq1_full_poc_results.json and
  results/rq1_clean_evaluation.json.

Figures from the same scripts are in figures/_archive/.

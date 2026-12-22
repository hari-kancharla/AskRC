# Statistician — protocol review

## Metrics implemented (`src/research/metrics.py`)

- **Answer quality**: EM and F1 (token-level, stopwords removed) on the
  answerable subset; multiple golds take the max.
- **Selective prediction**: thresholds tau swept; coverage =
  fraction with c >= tau; selective accuracy = accuracy among answered;
  risk = 1 - selective accuracy; AURC = area under the risk-coverage
  curve (lower is better); AUROC of correctness vs confidence.
- **Calibration**: ECE (10 bins), MCE, Brier score.
- **Hallucination proxy**: false-answer rate at matched coverage
  (1 - selective accuracy at 80% coverage).
- **Coverage at target accuracy**: coverage needed to reach 80%/90%
  selective accuracy.

## Statistical protocol (from `research/notes/experiment_plan.md`)

- Multiple seeds (>=5) for every trainable model; report mean +/- std.
- Paired bootstrap (10k resamples) for differences between baselines on
  the same test set; Wilcoxon signed-rank across seeds for EM/F1/AURC/ECE.
- Significance claims only at p < 0.05 with Bonferroni correction for
  multiple comparisons.
- Contamination checks: no test question in train; retrieval index built
  from train corpus only.

## Open items to verify in code

- `selective_metrics` uses `np.trapezoid` when available else `np.trapz`
  (numpy>=2 compatibility handled).
- `false_answer_rate_at_coverage` selects the top-n_answer by confidence;
  document that this is the "matched coverage" definition.
- ECE bins: last bin closed on the right; document.

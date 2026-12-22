# Statistical Protocol (summary)

Authoritative protocol: `research/notes/experiment_plan.md`.

## Metrics

- Answer quality: EM, F1 (token-level) on the answerable subset.
- Selective prediction: risk-coverage curve over a threshold sweep;
  AURC (lower better); AUROC for answerability (correct vs incorrect);
  coverage at fixed selective-accuracy targets (80%, 90%).
- Calibration: ECE (10 bins), MCE, Brier score.
- Hallucination proxy: false-answer rate at 80% coverage.

## Inference

- Per-seed results (mean +/- std); significance via paired bootstrap
  (10k resamples) and Wilcoxon signed-rank across seeds; Bonferroni for
  multiple comparisons; claims only if p < 0.05.
- Negative controls must not beat baselines; if they do, investigate
  leakage first.

## Contamination checks

- Test questions must not appear in training data.
- Retrieval index built from the training corpus only.
- Near-duplicate check between train and test (string similarity).

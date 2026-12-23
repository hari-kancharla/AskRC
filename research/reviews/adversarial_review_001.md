# Adversarial Reviewer — self-review of CERV (first pass)

## Attack list

1. **Offsets bug**: `CERVModule.predict_single` originally built
   `item_offsets = [0, 1, 2, ...]` for one question with k passages.
   The single item's slice must be rows [0, k), so offsets must be
   [0, k]. Fixed; add a unit test that checks u/v/cls slicing for a
   synthetic batch with k>1.
2. **best passage selection**: originally chose the passage with max
   usefulness; changed to max reader confidence, with no-answer handling.
3. **Answer correctness label**: `answer_correct` is computed from the
   best reader answer vs gold; for unanswerable items it is 1 iff the
   best answer is empty. Asymmetric by design (abstention counts as
   correct for unanswerable) — flag for reviewer: this makes
   unanswerable-correctness trivially 1 when the system abstains,
   which can inflate AUROC for the answerability head. Consider using
   "correct answer AND not abstain" as the label instead.
4. **support label z_i via span containment**: heuristic; verify
   against reader no-answer/support predictions in ablation.
5. **f_ret aggregation**: mean/max/min of retrieval features loses the
   per-passage rank/score structure; test the per-passage feature variant.
6. **Threshold not trained**: by design; document that tau is swept on
   validation, so test-set numbers reflect the validation-selected tau
   (honest use of the validation set for threshold selection is a
   protocol decision to state explicitly in the paper).
7. **Forced baselines**: B1/B2/B3 always answer; they are upper bounds
   for answer quality; compare on the answerable subset only.
8. **MC-dropout baseline**: uses train mode with dropout; must be run
   with model.train() and restored to eval; check.

## Required before any publication claim

- Unit tests for offsets, slicing, loss shapes, ECE, AURC on synthetic
  vectors.
- Negative controls (shuffled passages, random confidence) must not
  beat baselines.
- Multi-seed runs with statistical tests.
- Document that unanswerable items' answer_correct definition is a
  modeling choice, not a bug.

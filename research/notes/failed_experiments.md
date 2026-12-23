# Failed Experiments / Negative Controls (log)

Updated continuously. Each entry records what was tried, what happened,
and the follow-up.

## FC-1: `CERVModule.predict_single` offsets (implementation bug)

- **Symptom**: with the original `item_offsets = [0,1,2,...,k]` for a
  single question with k retrieved passages, the CERV forward pass
  treated only the first passage as the item's passage block
  (offsets [0,1] sliced u[0:1]), so aggregation, weights and confidence
  were computed from a single passage.
- **Fix**: offsets for one item spanning all k rows must be [0, k].
- **Status**: fixed; covered by `tests/test_cerv_forward.py`.
- **Lesson**: add unit tests for off-by-one/slicing bugs before running
  expensive experiments.

## FC-2: best-passage selection used max usefulness

- **Issue**: `predict_single` selected the answer passage by max
  usefulness score, which is a learned proxy and not necessarily the
  reader's best answer.
- **Fix**: select by max reader confidence; no-answer outputs yield an
  empty answer.
- **Status**: fixed.

## FC-3: bootstrap CI crashed on list inputs

- **Issue**: `bootstrap_ci` indexed Python lists with a numpy array.
- **Fix**: convert inputs to `np.ndarray` first.
- **Status**: fixed; covered by `tests/test_metrics.py`.

## FC-4: metric unit-test expectations

- **Issue**: initial tests assumed Brier=0 for conf≠corr and EM=1 for
  paraphrases; the implementation (and the conference metric
  definitions) are correct: Brier = mean((c-y)^2), EM is exact string
  match after stopword/non-alphanumeric normalization.
- **Status**: tests corrected.

## FC-5: `CERVModule.predict_single` with missing/empty reader outputs

- **Symptom**: calling `predict_single` with `reader_outputs=[]`
  (or shorter than `passages`) produced an empty input batch and a
  cryptic `RuntimeError: The size of tensor a (0) must match the
  size of tensor b (512)` from the DistilBERT embedding layer.
- **Fix**: pad missing per-passage reader outputs with "no answer"
  defaults, and return an abstaining empty prediction when there are
  no passages.
- **Status**: fixed; covered by manual debug run
  (`research/tools/debug_cerv_train.py`).


## Open (to be filled after runs)

- Baseline comparisons that did not improve AURC / ECE / Brier.
- Ablations (CERV-no-useful, CERV-no-support, CERV-no-calib) that failed
  to beat the full CERV.
- Negative controls that outperformed baselines (indicates leakage).

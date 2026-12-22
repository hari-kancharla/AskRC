# Algorithm Design Agent — CERV design review

## 1. Retriever (frozen, hybrid BM25 + MiniLM, RRF fusion)

- Correct: ranks from BM25 and dense are fused via reciprocal rank
  fusion; top-k selection and rank/score-margin features are extracted.
- Issue found: `_rrf` in `src/research/retriever.py` builds rank positions
  from `np.argsort` order; ties broken by mergesort (stable). This makes
  results deterministic given identical scores. OK.
- Ablations planned: k in {5,10,20}; RRF vs score blending; BM25-only,
  dense-only.

## 2. Reader (DistilBERT extractive QA, SQuAD v2 no-answer at [CLS])

- Design decision: reader produces per-passage candidate answers plus
  reader confidence r_i and no-answer probability r^none_i.
- Bug fixed during implementation: `CERVModule.predict_single` built
  `item_offsets` as [0,1,...,k] for a single question with k passages;
  the correct offsets for one item spanning all k rows are [0, k].
  Without this fix, the CERV forward pass sliced the wrong passage block
  (only the first passage was aggregated) and produced garbage
  confidences/weights.

## 3. CERV module (novel contribution)

Per (question, passage_i, candidate answer_i) triple, encode
`[CLS] q [SEP] d_i [SEP] a_i [SEP]`; read CLS representation h_i.

- Usefulness head: u_i = sigma(W_u h_i + b_u) — learned "passage useful for
  this question".
- Support head: v_i = sigma(W_v h_i + b_v) — "passage supports candidate
  answer".
- Aggregation: alpha_i ∝ exp(u_i / tau_u) (temperature tau_u controls the
  sharpness); h_agg = sum_i alpha_i h_i; v_bar = sum_i alpha_i v_i.
- Confidence: c = sigmoid(w_c . [h_agg, v_bar, r_reader, r_none, f_ret]).
  f_ret encodes retrieval score/margin/rank features so that the
  calibrator conditions on retrieval evidence, not only on the encoder.

## 4. Joint training objective

L = L_QA + lambda_s L_support + lambda_u L_useful + lambda_c L_calib

- L_support = mean_i BCE(v_i, z_i) with z_i = 1 iff passage contains the
  gold span (unanswerable: all z_i = 0).
- L_useful = mean_i BCE(u_i, y_i) with y_i = z_i (usefulness is defined as
  support+answer correctness).
- L_calib = MSE(c, Y) with Y = answer correctness of the final answer
  (Brier); ranking loss (margin_ranking_loss) added optionally to enforce
  c ranks correct answers above incorrect ones.

## 5. Open design questions (status)

Q1 (alpha vs uniform pooling): ablation B8 (CERV-no-useful) will test.
Q2 (span containment label z_i): verify in ablation vs NLI-style labels.
Q3 (does joint Brier improve selective risk): empirical.
Q4 (transfer under OOD): planned train SQuAD / test NQ-Open subset.
Q5 (CPU time per epoch): measured with the smoke config.

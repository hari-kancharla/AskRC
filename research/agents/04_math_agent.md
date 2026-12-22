# Math Agent — review of the CERV math

## 1. Notation (as implemented)

- For item t with retrieved passages D_t = {d_1..d_k}:
  h_i = E([CLS], q_t, d_i, a_i) (CLS token representation).
- u_i = sigma(W_u h_i + b_u) in (0,1); v_i = sigma(W_v h_i + b_v).
- alpha_i = softmax(u_i / tau_u)_i (row-normalized over i in D_t).
- h_agg = sum_i alpha_i h_i; v_bar = sum_i alpha_i v_i.
- f_ret aggregates retrieval evidence: top-1 fused score, top1-top2 margin,
  mean fused score, max reader confidence, min no-answer probability.
- c = sigma(w_c^T [h_agg; v_bar; r; r_none; f_ret]).

## 2. Loss checks

- L_support: BCE(v_i, z_i) with v_i in (0,1) and z_i in {0,1} — correct
  binary cross entropy for sigmoid outputs.
- L_useful: BCE(u_i, y_i) with y_i = z_i — same form; the two heads are
  trained to agree on containment labels.
- L_calib: MSE(c, Y) where Y in {0,1} — this is exactly the Brier score
  contribution of item t; summing over items gives mean Brier.
- Ranking loss (optional): F.margin_ranking_loss with target=+1 for
  correct-answer confidences and -1 for incorrect, margin m; enforces
  c_i > c_j + m for i in P, j in N.
- QA loss is currently zero (reader trained separately); the design notes
  state this. If joint reader+CERV training is claimed as an ablation, it
  must be implemented in a separate experiment (currently not).

## 3. Calibration semantics

- c is a per-question calibrated confidence; the abstention rule is
  "answer iff c >= tau" with tau swept on validation. This matches the
  selective-prediction framework: threshold-free metrics (AURC,
  coverage@accuracy) are threshold-free because they integrate over tau.
- Claim to test: "calibration built into the scorer reorders predictions
  vs post-hoc temperature scaling". Evidence must come from the
  risk-coverage/AURC comparison, not from ECE alone.

## 4. Risks / open math questions

R1: alpha_i depends on tau_u; sensitivity analysis planned (tau_u in
{0.25, 0.5, 1, 2, 4}).
R2: v_bar is a weighted mean of sigmoid outputs; a more principled
  support aggregation would use the probability that the gold answer is
  supported by the weighted evidence — needs an experiment comparing
  v_bar vs max_i v_i vs mean_i v_i.
R3: f_ret uses max/min/mean of retrieval features; the design doc also
  allows per-passage feature vectors. A per-passage variant is an
  ablation (CERV-no-calib vs CERV-full) to test whether aggregation
  matters.

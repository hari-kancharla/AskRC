# Novelty Assessor — verdict on CERV

Reference points (all already address fragments of the CERV gap):

- **Self-RAG** (Asai et al., ICLR 2024): LM emits retrieve/critique tokens;
  requires LLM-scale model, no explicit abstention decision, no joint
  end-to-end calibration of retrieved usefulness + support.
- **SelectiveNet** (Geifman & El-Yaniv, ICML 2019): integrated reject option
  for vision classification; calibration is post-hoc, not feature-aware.
- **Selective prediction literature** (Chow 1957; El-Yaniv & Wiener 2010;
  Kamath et al. ACL 2020): MaxProb is hard to beat; post-hoc calibrators
  rarely reorder predictions (NeurIPS 2025 finding).
- **SURE-RAG / ConfRAG / CalibraRL / CRITIC-RAG**: verifier + aggregator
  pipelines for LLM-based RAG; two-stage, no passage usefulness re-weighting
  learned by a small encoder, no calibrated abstention.
- **FLARE** (EMNLP 2023): low-confidence retrieval trigger; inference-time,
  not trained.
- **DRAGIN** (ACL 2024): uncertainty-triggered retrieval; retrieval-time.

CERV-specific elements (not covered by existing work):

1. A small bidirectional encoder scores per-passage usefulness u_i and
   evidence support v_i for (question, passage, candidate answer) triples.
2. Aggregation weights passages by a learned usefulness softmax
   alpha_i (feature-aware pooling), not uniform.
3. A confidence head is trained with a Brier calibration loss against the
   answer-correctness label, so calibration is built into the scorer and
   reorders predictions (c) instead of post-hoc rescaling.
4. Abstention is a threshold on the learned confidence; threshold is
   swept, not trained.

Verdict: CERV is original at the module level; no existing method
jointly provides usefulness scoring + support verification +
feature-aware calibrated confidence for a frozen retriever/reader pair.
Partial overlap: re-ranking (monoBERT/monoT5), maxprob-style baselines.

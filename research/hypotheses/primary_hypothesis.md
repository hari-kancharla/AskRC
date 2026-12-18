# Primary Research Hypothesis — CERV

**Working title**: *CERV: Calibrated Evidence-Aware Retrieval-Verification for Selective Retrieval-Augmented Question Answering*

**Author**: Hari Krishna Kancharla
**Target venues**: NeurIPS / ICML / ICLR / ACL / SIGIR / MLSys
**Status**: Formulated — pending experimental validation
**Hardware constraint**: CPU-only local development (Windows 10, 16 GB RAM, no GPU, no paid API budget); designed to scale to external GPU infrastructure.

---

## 1. Problem statement

Conventional RAG pipelines couple a **fixed, frozen retriever** with a **fixed, frozen generator/reader** and then always produce an answer. This creates three well-documented failures:

1. **Indiscriminate retrieval**: a fixed number of passages is retrieved for every question, whether or not retrieval helps, and irrelevant passages can degrade generation (Self-RAG, Asai et al. ICLR 2024; Kamath et al. ACL 2020).
2. **Uncalibrated, overconfident answers**: the reader/generator emits an answer with no principled estimate of whether the retrieved evidence actually supports it; models are overconfident especially under distribution shift (Kamath et al. ACL 2020; Findinis et al. Findings ACL 2022; NeurIPS 2025 selective-classification gap).
3. **No principled abstention**: the system cannot reliably say "I don't know" when evidence is insufficient or contradictory, leading to hallucination on unanswerable / out-of-domain questions (SQuAD v2.0; Kamath et al. ACL 2020).

Existing work addresses pieces in isolation:
- Self-RAG teaches an LLM to emit retrieve/critique tokens — but requires a large LLM, GPU, and API/distillation budget; the reflection tokens are model predictions, not independent evidence verification.
- Post-hoc calibration (temperature scaling, MC-dropout, Deep Ensembles) rarely improves selective-prediction ranking consistently and, per NeurIPS 2025, post-hoc calibration rarely *reorders* predictions — it only rescores them.
- Evidence-calibrated RAG (2026) shows weak calibration (AUROC ~0.55, ECE ~0.11) — confirming that stronger, end-to-end learned evidence calibration is needed.

**Gap**: no lightweight, end-to-end trainable module jointly (a) scores retrieved-passage usefulness, (b) verifies whether evidence supports a candidate answer, and (c) produces a **calibrated confidence with a learn-to-abstain decision** — where calibration is built into the scoring mechanism (feature-aware reordering), not applied as post-hoc rescaling.

---

## 2. Primary hypothesis

> **H1**: A lightweight, jointly-trained "Retrieval-Verification-Abstention" module (CERV) built on a small bidirectional encoder (DistilBERT) that (i) re-weights retrieved passages by predicted usefulness, (ii) verifies answer support from evidence, and (iii) outputs a calibrated confidence driving an abstention decision — trained with a joint objective combining answer correctness, evidence-support verification, and Brier/ECE calibration — will, on extractive question answering with unanswerable questions:
> 
> (a) achieve higher selective-prediction performance (lower risk-coverage / AURC, higher AUROC for answerability) than MaxProb, MC-dropout, and post-hoc temperature-scaling baselines;
> (b) be better calibrated (lower ECE and Brier) than a forced-answer reader and than post-hoc calibrated baselines;
> (c) reduce hallucination on unanswerable/out-of-domain questions (lower false-answer rate at matched coverage);
> (d) retain answer quality (EM/F1 on answerable questions) comparable to a strong forced-answer RAG baseline;
> (e) train entirely on CPU with a small model (DistilBERT) and limited labeled data, and scale to external GPU infrastructure with larger encoders.

**Null hypothesis H0**: CERV performs no better than MaxProb / post-hoc calibration on selective prediction, calibration, and unanswerable detection, once answer quality is matched — i.e., the joint evidence-aware module adds no value beyond the reader's own confidence.

---

## 3. Scientific contributions (targeted)

| Contribution | Why it matters |
|---|---|
| CERV: joint end-to-end learned module for retrieval usefulness scoring + evidence-support verification + calibrated abstention | Fills the gap between retrieval and selective prediction; calibration built into the scorer (reorders predictions), addressing the NeurIPS 2025 selective-classification finding |
| Feature-aware calibrator for RAG: confidence conditioned on usefulness-weighted support + retrieval features (rank, score margin), not just reader softmax | Directly targets miscalibration under distribution shift (Kamath et al. ACL 2020) |
| Lightweight CPU-trainable reliable RAG: DistilBERT-scale, no LLM/API dependency | Makes calibrated, abstention-capable RAG accessible without GPU/budget; scales to larger encoders on external GPU |
| Rigorous selective-RAG evaluation protocol: coverage–risk curves, AURC, AUROC, ECE/Brier, distribution-shift (train SQuAD / test OOD), multiple seeds, statistical testing | Provides reproducible evidence strong enough to support a conference submission |

---

## 4. Falsification criteria (we actively try to reject H1)

- If CERV's AURC / selective risk is not statistically significantly better than MaxProb across ≥5 seeds on SQuAD v2 and an OOD set, H1 is weakened.
- If CERV's ECE/Brier is not better than temperature scaling on the same reader, the calibration claim fails.
- If EM/F1 on answerable questions drops materially (>3 pts) versus a forced-answer RAG baseline, the utility claim fails.
- If CERV does not transfer (train on SQuAD, test on OOD QA domains), the generalizability claim fails.

Each failed hypothesis will be documented in `research/notes/` and `research/reviews/` and used to drive the next direction.

---

## 5. Research artifacts (this repository)

- `research/hypotheses/primary_hypothesis.md` — this file
- `research/designs/method_design.md` — formal problem definition, notation, architecture, loss, training algorithm
- `research/designs/architecture.md` — model/component interfaces
- `research/notes/experiment_plan.md` — datasets, baselines, metrics, protocols, configs
- `research/notes/failed_experiments.md` — null results and negative controls (updated continuously)
- `research/reviews/adversarial_review_*.md` — independent review findings (updated continuously)
- `research/literature/reading_log.md` — literature log (updated continuously)
- `research/data/` — raw and processed experiment artifacts (gitignored where large)
- `src/research/` — original implementation (retriever, reader, CERV module, training, evaluation)
- `research/experiments/` — experiment configs, raw results, logs

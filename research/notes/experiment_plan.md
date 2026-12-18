# Experiment Plan — CERV

**Status**: Planned  
**Related**: `research/designs/method_design.md`, `research/hypotheses/primary_hypothesis.md`

---

## 1. Datasets

| Dataset | Role | Size (dev) | Notes |
|---|---|---|---|
| SQuAD v2.0 | Primary (train + val + test) | ~11.9k val | Unanswerable questions → natural abstention test |
| Natural Questions (NQ-Open) | Cross-dataset / OOD validation | subset | Open-domain, answerable mostly |
| NewsQA / TriviaQA (subset) | OOD distribution shift (Kamath et al. ACL 2020 protocol) | subset | Train SQuAD, test OOD |
| AskRC domain (Northeastern Research Computing docs) | Domain case study | small, self-built | Demonstrates applicability to the actual AskRC corpus |

All public, free, no API required. Download via HuggingFace `datasets` or official URLs; store under `research/data/` (gitignored if large).

Data prep:
- SQuAD v2.0: train/val split; derive support labels $z_i$ = passage contains gold span; derive no-answer labels for unanswerable.
- Build a fixed retrieval index per corpus (BM25 + dense MiniLM) once; cache top-k per question for reproducibility and speed.

---

## 2. Models / baselines

**Retriever (shared across all RAG baselines)**: BM25 + all-MiniLM-L6-v2 dense, RRF fusion, top-$k \in \{5, 10, 20\}$ (sensitivity analysis).

**Reader (shared)**: DistilBERT extractive QA (SQuAD v2, no-answer at [CLS]).

**Baselines**:

| ID | Name | Description |
|---|---|---|
| B0 | Closed-book | DistilBERT QA with no retrieval (always answers from memory) |
| B1 | BM25-RAG forced | BM25 top-k + reader, always answer (no abstention) |
| B2 | Dense-RAG forced | MiniLM dense top-k + reader, always answer |
| B3 | Hybrid-RAG forced | BM25+dense RRF + reader, always answer |
| B4 | MaxProb | Hybrid-RAG + reader softmax confidence $r$, threshold on $r$ |
| B5 | MCDropout | Hybrid-RAG + reader with MC-dropout ($T=10$), predictive entropy/variance as uncertainty, threshold |
| B6 | TempScale | Hybrid-RAG + reader, post-hoc temperature scaling on validation, threshold |
| B7 | Critic-only | DistilBERT support-verifier only (Self-RAG IsSup lite), no usefulness, no calibration |
| B8 | CERV-no-useful | CERV without usefulness weighting (uniform $\alpha$) |
| B9 | CERV-no-support | CERV without support head |
| B10 | CERV-no-calib | CERV with reader confidence only (no calibration head) |
| M1 | **CERV (full)** | Joint usefulness + support + calibrated abstention |

**Negative controls** (must perform at/below baselines; validate the pipeline isn't leaking):
- NC1: Shuffled passages (retrieval destroyed) → CERV should not outperform B0.
- NC2: Random confidence → AUROC ~0.5, ECE high.
- NC3: Always-abstain → 0 risk, 0 coverage (reference point).

---

## 3. Metrics

**Answer quality (answerable subset)**:
- Exact Match (EM), F1 (span)

**Selective prediction / abstention**:
- Coverage = fraction answered
- Selective accuracy = accuracy on answered
- Risk–coverage curve; AURC (area under risk-coverage curve, lower better); coverage at fixed selective-accuracy targets (e.g., 80%, 90%)
- AUROC for answerability (correct vs incorrect / answerable vs unanswerable)
- False-answer rate at matched coverage (hallucination proxy)

**Calibration**:
- Expected Calibration Error (ECE, 10/15 bins), Maximum Calibration Error (MCE)
- Brier score
- Reliability diagrams (calibration plots)
- Sparsification/AUROC

**Robustness / generalization**:
- Train SQuAD / test SQuAD (IID)
- Train SQuAD / test NQ-Open + NewsQA + TriviaQA (OOD, Kamath et al. protocol)
- Sensitivity: $k \in \{5,10,20\}$, threshold $\tau$, temperature $\tau_u$

---

## 4. Experimental protocol

1. **Multiple seeds**: $\ge 5$ random seeds (numpy/torch/python hash) for all trainable models; report mean $\pm$ std.
2. **Train/val/test split**: fixed; test set held out, used once for final numbers.
3. **Threshold sweep**: $\tau$ swept on validation to produce full risk–coverage curve; operating point reported at validation-selected criterion.
4. **Statistical testing**: paired bootstrap (10k resamples) and Wilcoxon signed-rank across seeds for EM/F1/AURC/ECE; report p-values; claim "significant" only at $p < 0.05$ with Bonferroni correction for multiple comparisons.
5. **Contamination checks**: ensure no test question appears in training; verify retrieval index built without test answers; check near-duplicate overlap between train and test.
6. **Reproducibility**: pin library versions (torch, transformers, sentence-transformers, sklearn, numpy), record random seeds, hardware, and config in `research/experiments/configs/`.
7. **Negative controls run first** to validate pipeline integrity before trusting positive results.

---

## 5. Hardware & scaling

**Local (CPU, Windows 10, 16 GB RAM, no GPU)**:
- DistilBERT reader + CERV encoder: fine-tune on CPU on SQuAD subset (~2k–5k train examples) for development; full SQuAD train may be slow but feasible overnight.
- MiniLM retrieval index: CPU, precompute and cache top-k.
- Batch size small (4–8); gradient accumulation.

**External GPU (design target, not yet provisioned)**:
- Scale encoder to BERT-base / RoBERTa-base; larger reader; full datasets; longer training; hyperparameter sweep.
- All code written in standard PyTorch + HuggingFace, device-agnostic (`torch.device`), so it runs on CPU or CUDA without change.

---

## 6. Deliverables (research, not paper)

- Working `src/research/` implementation: retriever, reader, CERV, training loop, evaluation.
- `research/experiments/results/` — raw results (JSON/CSV), logs, per-seed outputs.
- `research/reviews/adversarial_review_*.md` — independent review notes.
- `research/notes/failed_experiments.md` — null results.
- `research/literature/reading_log.md` — literature log.

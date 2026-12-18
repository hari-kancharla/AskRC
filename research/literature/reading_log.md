# Research Literature Log — AskRC Transformation

**Purpose**: Running record of papers read, core claims, limitations, and relevance to CERV/RVA. Updated continuously.

---

## Core method papers

| Paper | Venue/Year | Core claim | Relevance to CERV |
|---|---|---|---|
| Lewis et al., RAG | NeurIPS 2020 | Retrieval-augmented generation | Baseline RAG (what we improve) |
| Karpukhin et al., DPR | EMNLP 2020 | Dense passage retrieval | Retriever baseline |
| Guu et al., REALM | EMNLP 2020 | Retrieval as latent variable | Retrieval-aware generation |
| Shi et al., REPLUG | 2023 | Retrieval-augmented frozen LM | Retriever-generator alignment |
| Asai et al., Self-RAG | ICLR 2024 (Oral) | LM emits retrieve/critique reflection tokens | Closest large-LM analog; not lightweight, not calibrated abstention |
| Jiang et al., FLARE | EMNLP 2023 | Retrieval on demand by low-confidence tokens | Inference-time only, no training/verification |
| Yao et al., ReAct | ICLR 2023 | Reasoning + acting paradigm | Prompting paradigm, not a learned module |
| Min et al., FActScore | EMNLP 2023 | Atomic-fact support metric | Evaluation metric, not trainable module |
| [2026] SURE-RAG | arXiv 2026 | Verifier + aggregator, selective abstention | Closest competitor; no passage re-ranking, two-stage |
| [2026] CRITIC-R1 | arXiv 2026 | Structured critic + RL for RAG | Critic+RL, not one end-to-end module |
| He et al., CoV-RAG | — | Chain-of-Verification | LLM-based verification |
| Nogueira & Cho, monoBERT | 2019 | BERT cross-encoder passage re-ranking | Relevance re-ranking only |
| Nogueira et al., monoT5 | EMNLP Findings 2020 | T5 relevance re-ranking | Relevance re-ranking only |

## Selective prediction / calibration / abstention

| Paper | Venue/Year | Core claim | Relevance to CERV |
|---|---|---|---|
| Chow | IRE 1957 | Reject option / selective classification | Foundational |
| El-Yaniv & Wiener | JMLR 2010 | Foundations of selective classification | Theory |
| Geifman & El-Yaniv | NeurIPS 2017 | Selective classification given trained DNN | Post-hoc reject option |
| Geifman & El-Yaniv, SelectiveNet | ICML 2019 | Integrated reject option, end-to-end | Vision only; end-to-end reject |
| Kamath, Jia, Liang | ACL 2020 | Selective QA under domain shift; calibrator | Overconfidence under shift; calibrator is post-hoc random forest |
| Guo et al. | ICML 2017 | Temperature scaling; DNNs poorly calibrated | Post-hoc calibration baseline |
| Naeini et al. | AAAI 2015 | BBQ calibration | Post-hoc |
| Platt | 1999 | Platt scaling | Post-hoc baseline |
| Kumar, Liang, Ma | NeurIPS 2019 | Verified calibration; recalibration fails under shift | Post-hoc recalibration limits |
| Ovadia et al. | NeurIPS 2019 | Uncertainty under dataset shift; ensembles robust | Benchmark/diagnostic |
| Gal & Ghahramani | ICML 2016 | MC dropout as Bayesian approximation | Uncertainty baseline |
| Lakshminarayanan et al. | NeurIPS 2017 | Deep ensembles | Strongest uncertainty; expensive |
| Kadavath et al. | arXiv 2022 | LMs verbalize confidence | Cheap but miscalibrated |
| [Findings ACL 2022] Selective prediction across tasks | Findings ACL 2022 | MaxProb hard to beat consistently | Calibrators rarely beat MaxProb |
| [NeurIPS 2025] What Does It Take to Build a Performant Selective Classifier? | NeurIPS 2025 | Selective-classification gap; post-hoc calibration rarely reorders predictions | Motivation for feature-aware calibrator |
| Rajpurkar et al., SQuAD 2.0 | ACL 2018 | Unanswerable questions | Primary dataset for abstention |

## RAG reliability / calibration / abstention

| Paper | Venue/Year | Core claim | Relevance to CERV |
|---|---|---|---|
| Zhou et al., Do RALMs Know When They Don't Know? | arXiv 2025 | RALM calibration context-dependent; over-refusal | RAG-specific calibration gap |
| ConfRAG | arXiv 2025 | Confidence-calibrated RAG, replace with "I don't know" | Related confidence-calibrated RAG |
| CalibraRL | arXiv 2026 | RL confidence-calibrated RAG | RL-based, not lightweight end-to-end |
| Su et al., DRAGIN | ACL 2024 | Uncertainty-triggered retrieval | Dynamic retrieval, not abstention |
| Xu, Shi & Choi, RECOMP | ICLR 2024 | Context compression + selective augmentation | Selective augmentation |
| Kamath et al. §5.7 | ACL 2020 | Unanswerable detection ≠ selective abstention | Key gap: two abstention triggers are orthogonal |

## Open gaps identified (motivate CERV)

1. No lightweight joint module doing retrieval usefulness + support verification + calibrated abstention.
2. Calibration is post-hoc, not end-to-end learned (SelectiveNet is vision-only).
3. Calibration breaks under distribution shift; no robust calibrated RAG module.
4. Unanswerable detection and selective abstention are orthogonal but usually conflated.
5. LLM-scale methods (ensembles, MC dropout, verbalized confidence) are expensive or miscalibrated; lightweight CPU-trainable alternative needed.

## Venues assessed

- **SIGIR**: strong fit (re-ranking + retrieval usefulness + RAG)
- **ACL**: strong fit (evidence verification + selective prediction + RAG factuality)
- **NeurIPS/ICML**: moderate (needs methodological/calibration framing)
- **ICLR**: moderate (applied-RAG flavor)

**Recommended primary target: SIGIR or ACL.**

# Literature Agent — findings (2026-12)

Scope: NeurIPS, ICML, ICLR, ACL, SIGIR, MLSys, IEEE/ACM, plus arXiv preprints.

Method: arXiv API queries (`research/tools/literature_scan.py`) plus the
existing reading log (`research/literature/reading_log.md`).

Key recent (2025–2026) directions relevant to CERV:

1. **Selective prediction / abstention for QA** — "Joint Training for
   Selective Prediction" (arXiv 2410.24029), "Investigating Selective
   Prediction Approaches Across Several Tasks in IID, OOD, and Advers…"
   (arXiv 2203.00211), "Entropy Alone is Insufficient for Safe Selective
   Prediction in LLMs" (arXiv 2603.21172).
2. **RALM abstention** — "Sieve and Sage: Efficient Distraction Filtering
   for Reliable RALM Abstention" (arXiv 2610.35794) — RALMs must learn to
   abstain when retrieved evidence is insufficient; decompose instead of a
   monolithic LLM.
3. **RAG verification/calibration** — ConfRAG, CalibraRL, "Do RALMs Know
   When They Don't Know?" (Zhou et al., arXiv 2025); Self-RAG (ICLR 2024)
   retrieve/critique reflection tokens; SURE-RAG (verifier + aggregator);
   CRITIC-RAG (structured critic + RL).
4. **Selective classification theory** — SelectiveNet (ICML 2019), Geifman &
   El-Yaniv; post-hoc calibration (Platt, temperature, MCE) rarely reorders
   predictions; the NeurIPS 2025 "What Does It Take to Build a Performant
   Selective Classifier?" finding.
5. **Unanswerable QA** — SQuAD v2.0 (ACL 2018) unanswerable questions;
   Kamath et al. ACL 2020 (selective QA under domain shift).

Log: `research/literature/reading_log.md`.

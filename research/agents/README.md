# Research Agents — AskRC

This directory records the specialized research agents that operate on the
AskRC/CERV project. Each agent is an independent "reviewer" with a fixed
mission, output location, and falsification criteria. Agents run on the
local CPU environment (Windows 10, CPU-only) and are designed to scale to
external GPU infrastructure.

## Agent roster

| Agent | Mission | Output |
|---|---|---|
| **LiteratureAgent** | Survey current literature (NeurIPS/ICML/ICLR/ACL/SIGIR/MLSys/IEEE/ACM venues), log readings | `research/literature/reading_log.md`, `research/agents/01_literature_agent.md` |
| **NoveltyAssessor** | Compare the proposed method against Self-RAG, SelectiveNet, ReAct, SURE-RAG, ConfRAG, DRAGIN, RALM and post-hoc calibration literature; reject non-novelty | `research/agents/02_novelty_assessor.md` |
| **AlgorithmDesigner** | Design/derive algorithms: usefulness scoring, support verification, feature-aware aggregation, joint loss | `research/agents/03_algorithm_design.md` |
| **MathAgent** | Check derivations, loss math, bias/variance claims, statistical correctness | `research/agents/04_math_agent.md` |
| **ModelDeveloper** | Build the small encoder (DistilBERT-scale), reader, retriever, training loops | `src/research/` (implementation) |
| **SystemsEngineer** | Reproducibility, config, data versioning, device-agnostic code, experiment orchestration | `src/research/config.py`, `research/experiments/configs/`, `research/notes/reproducibility.md` |
| **ExperimentDesigner** | Baselines, ablations, negative controls, sensitivity analysis, distribution shifts | `research/notes/experiment_plan.md`, `research/experiments/` |
| **Statistician** | ECE/Brier/AURC/AUROC definitions, bootstrap CIs, Wilcoxon signed-rank, contamination checks | `src/research/metrics.py`, `research/notes/statistical_protocol.md` |
| **AdversarialReviewer** | Independently attack the method: stress assumptions, try to falsify H1, find implementation defects | `research/reviews/` |

## How agents are run

Agents are executed as local scripts in `research/tools/` where applicable
(e.g. `research/tools/literature_scan.py` for the literature agent) or as
manual review passes over the design notes. Each agent must record: (1) what
it checked, (2) what it found, (3) open questions. Reviews are updated
continuously; the strongest hypothesis survives, weaker ones are documented
in `research/notes/failed_experiments.md`.

# Experiment artifacts

- Configs: `research/experiments/configs/*.json`
  - `smoke_test.json` — 300/100/100 subsets, top_k=5, 1 epoch, batch 4
  - `tiny_smoke.json` — 8/2/2 subsets, top_k=2, 1 epoch, batch 2, mc_samples=3
- Results: `research/experiments/results/` (JSON, written by
  `src/research/run_experiment.py::main`).
  - `experiment_results.json` per config run.
- Checkpoints: `research/experiments/checkpoints/`
- Logs: console output per run (see the run scripts below).

## Run commands

From the repository root:

    python -c "import sys;sys.path.insert(0,'.');from src.research.run_experiment import main;main('research/experiments/configs/tiny_smoke.json')"

Environment notes: `datasets` requires `huggingface_hub>=1.31`; see
`research/notes/reproducibility.md`.

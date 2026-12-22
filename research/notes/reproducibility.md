# Reproducibility Protocol

## Environment

- Python 3.12, CPU-only (Windows). No GPU available locally.
- Installed (pinned by pip at time of writing):
  - torch 2.15.0 (CPU)
  - transformers 5.24.1
  - sentence-transformers 6.3.0
  - datasets 5.2.0 + huggingface_hub 1.33.0 (required for `datasets`
    loading to work; older huggingface_hub breaks `load_dataset`)
  - rank_bm25, scikit-learn, scipy, numpy 2.5.5, pandas
  - pytest 8.3.3 (unit tests in `tests/`)
- Models are downloaded from HuggingFace Hub on first use
  (`distilbert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2`).
  Model versions are pinned by the revision recorded in the config files.

## Seeds

- `set_seed(seed)` seeds `random`, `np.random`, `torch` (see
  `src/research/run_experiment.py::set_seed`).
- All trainable models use the seeded path: reader fine-tuning uses
  `DistilBERTReader.train(..., seed=config.seed)`; CERV training uses
  `CERVTrainer.train(..., seed=config.seed)`; data shuffling uses
  `np.random.RandomState`/`random`.
- Multiple seeds (>=5) are run by looping over seeds with the same config
  file; results are stored per-seed in `research/experiments/results/`.

## Configs

- `research/experiments/configs/smoke_test.json` — smoke run (300/100/100,
  top_k=5, 1 epoch, batch 4).
- Main configs will be added under the same directory; each config records
  dataset, subsets, model names, top_k, lambda weights, tau_u,
  abstain threshold, seed, device.

## Caching

- Retrieval index (BM25 + MiniLM embeddings) is rebuilt per run; the
  smoke config uses small subsets so this is fast.
- Checkpoints: `src/research/config.py::CHECKPOINT_DIR`
  (`research/experiments/checkpoints/`).

## Unit tests

- `python -m pytest tests -q` (requires repo root on sys.path; conftest
  handles it).
- Unit tests cover metrics (EM/F1, ECE/Brier, AURC, bootstrap CI) and the
  CERV item-slicing logic with a stub encoder (no model download).

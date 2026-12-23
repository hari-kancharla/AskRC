# Environment Findings (2026-12-19)

## Network

- Direct HTTPS to `huggingface.co` works, but `datasets.load_dataset`
  for hub-hosted datasets hangs (requests stall). Workaround: set
  `HF_HUB_OFFLINE=1` so cached datasets/models are used. The launcher
  `research/tools/launch_run.py` sets this for child processes.
- With `HF_HUB_OFFLINE=1`, `load_dataset('rajpurkar/squad')` and
  `load_dataset('squad_v2')` load from the local HF cache.

## Memory

- The machine has limited RAM; loading the full `rajpurkar/squad`
  train split (87k examples) plus multiple HF models (MiniLM,
  DistilBERT QA, DistilBERT encoder) can OOM-kill processes silently
  (no traceback). Mitigations already applied:
  - `load_squad` slices subsets directly instead of materializing
    the full split (`to_list` fix).
  - Unit tests avoid model downloads by using stub encoders.
  - Tiny configs (8/2/2, top_k=2) were intended for this reason.

## CPU

- CPU-only; no GPU. Expect minutes per model forward for ~384-token
  inputs. Batch sizes must stay small.

## Consequence

End-to-end SQuAD runs did not complete in this session because of the
dataset-load hang and memory limits. The runnable evidence today:
- 12 unit tests (metrics, CERV loss, item slicing, data-pipeline
  labels) — all passing.
- `research/tools/debug_cerv_train.py` — CERV training loop smoke
  (with a synthetic item and stub reader outputs).
- A full end-to-end run on a **synthetic dataset** (no HF download):
  `research/experiments/configs/tiny_synth.json` with
  `dataset_name: "synthetic"` (`src/research/synthetic_data.py`).
- Baseline/ablations/negative controls remain to be executed on a
  machine with more RAM / a GPU.

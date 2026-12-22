# Architecture (component interfaces)

## Components

1. **HybridRetriever** (`src/research/retriever.py`)
   - BM25Okapi over tokenized passages + MiniLM (all-MiniLM-L6-v2)
     embeddings; RRF fusion; top-k with deterministic tie-breaking.
   - API: `retrieve(query, top_k) -> [(pid, text, bm25, dense, fused)]`.
2. **DistilBERTReader** (`src/research/reader.py`)
   - Extractive QA with SQuAD v2 no-answer at [CLS].
   - `predict(question, passage) -> {answer_text, confidence,
     no_answer_prob, is_no_answer, start_prob, end_prob}`.
3. **CERVModule** (`src/research/cerv_module.py`, `cerv_encoder.py`)
   - Encoder: DistilBERT (AutoModel) with CLS rep; heads:
     usefulness u_i, support v_i.
   - Aggregation: alpha_i = softmax(u_i / tau_u); h_agg,
     v_bar; confidence c from a linear head over
     [h_agg; v_bar; r; r_none; f_ret].
   - Loss: L = L_support + L_useful + L_calib (+ optional ranking loss).
4. **RAGPipeline** (`src/research/pipeline.py`)
   - retrieve -> per-passage reader -> CERV -> (answer | abstain).
   - Baselines: MaxProb (reader confidence), MCDropout (MC samples),
     temperature scaling (post-hoc), forced (no abstention).
5. **Metrics** (`src/research/metrics.py`) and **Experiment
   orchestrator** (`src/research/run_experiment.py`).

## Data flow for one question q

```
q -> HybridRetriever.retrieve(q, top_k)
  -> for each retrieved passage d_i: reader.predict(q, d_i)
     (candidate answer a_i, reader conf r_i, no-answer prob n_i)
  -> CERV encodes (q, d_i, a_i) -> u_i, v_i
  -> alpha_i = softmax(u_i / tau_u)
  -> h_agg = sum alpha_i h_i ; v_bar = sum alpha_i v_i
  -> c = sigma(w_c . [h_agg; v_bar; max r_i; min n_i; f_ret])
  -> answer a_best iff c >= tau else abstain ("I don't know")
```

## Invariants to test

- item_offsets slicing in CERVModule.forward matches the flattened
  row order (see `tests/test_cerv_forward.py`).
- Abstention threshold is not trained (swept on validation).
- All components device-agnostic (`torch.device`).

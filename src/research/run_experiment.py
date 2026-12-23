"""Experiment orchestrator for CERV research.

End-to-end:
  1. Load SQuAD v2 (train/val/test).
  2. Build hybrid retrieval index; cache top-k per question.
  3. Train DistilBERT reader (extractive QA, no-answer).
  4. Train CERV module (support + usefulness + calibration).
  5. Evaluate baselines + CERV with EM/F1, selective risk-coverage, AURC,
     AUROC, ECE, Brier, MCE, false-answer-rate at coverage, coverage@accuracy.
  6. Negative controls (shuffled passages, random confidence).
  7. Save results to JSON.

CPU-friendly: subsets by default. GPU: set config.device="cuda".
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset

from .config import ExperimentConfig
from .data_pipeline import build_corpus_passages, build_items_from_squad
from .reader import DistilBERTReader, QAExample
from .retriever import HybridRetriever
from .cerv_module import CERVModule
from .cerv_train import CERVTrainer
from .pipeline import RAGPipeline, UncertaintyReader
from .metrics import (answer_quality, selective_metrics, calibration_metrics,
                      false_answer_rate_at_coverage)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_squad(subset_train: Optional[int] = None,
               subset_val: Optional[int] = None,
               subset_test: Optional[int] = None):
    """Load SQuAD v1.1 (rajpurkar/squad) and synthesize unanswerable examples.

    SQuAD v1.1 is fully answerable. To study abstention on unanswerable questions
    (central to the CERV hypothesis), we synthesize unanswerable examples by
    pairing each question with a context that does NOT contain its answer.
    This yields a controlled answerable / unanswerable mix.
    """
    ds = load_dataset("rajpurkar/squad")
    train = ds["train"]
    val = ds["validation"]
    n_val = len(val)
    half = n_val // 2
    val_data = val.select(range(half))
    test_data = val.select(range(half, n_val))

    def to_list(d, n):
        if n is None:
            return [d[i] for i in range(len(d))]
        # Slice directly instead of materializing the full split first
        # (the train split has ~87k examples).
        return [d[i] for i in range(min(n, len(d)))]

    train_items = to_list(train, subset_train)
    val_items = to_list(val_data, subset_val)
    test_items = to_list(test_data, subset_test)

    # Add synthesized unanswerable examples: question + a context without the answer
    def add_unanswerable(items, frac=0.5):
        contexts = [ex["context"] for ex in items]
        rng = np.random.RandomState(7)
        out = list(items)
        n_un = int(len(items) * frac)
        for _ in range(n_un):
            src = items[rng.randint(len(items))]
            different = [c for c in contexts if c != src["context"]]
            if not different:
                continue
            ctx = different[rng.randint(len(different))]
            out.append({
                "id": src["id"] + "_unans",
                "title": src.get("title", ""),
                "context": ctx,
                "question": src["question"],
                "answers": {"text": [], "answer_start": []},
                "is_impossible": True,
            })
        rng.shuffle(out)
        return out

    train_items = add_unanswerable(train_items, frac=0.4)
    val_items = add_unanswerable(val_items, frac=0.5)
    test_items = add_unanswerable(test_items, frac=0.5)
    return train_items, val_items, test_items


def _qex_from(ex: Dict) -> QAExample:
    answers = ex.get("answers", {}) or {}
    ans_texts = answers.get("text", []) or []
    is_imp = bool(ex.get("is_impossible", False))
    if is_imp or not ans_texts:
        return QAExample(qas_id=ex.get("id", ""), question=ex["question"],
                         passage=ex.get("context", ""), passage_id=0,
                         answer_text="", answer_start=None, is_impossible=True)
    ans_starts = answers.get("answer_start", [None]) or [None]
    return QAExample(qas_id=ex.get("id", ""), question=ex["question"],
                     passage=ex.get("context", ""), passage_id=0,
                     answer_text=ans_texts[0],
                     answer_start=ans_starts[0], is_impossible=False)


def train_reader(train_examples: List[Dict], val_examples: List[Dict],
                 config: ExperimentConfig, device: str) -> DistilBERTReader:
    reader = DistilBERTReader(model_name=config.reader.model_name,
                              max_seq_len=config.reader.max_seq_len,
                              doc_stride=config.reader.doc_stride,
                              device=device)
    train_qex = [_qex_from(ex) for ex in train_examples]
    val_qex = [_qex_from(ex) for ex in val_examples]
    reader.train(train_qex, val_qex,
                 batch_size=config.reader.batch_size,
                 num_epochs=config.reader.num_epochs,
                 learning_rate=config.reader.learning_rate,
                 warmup_ratio=config.reader.warmup_ratio,
                 weight_decay=config.reader.weight_decay,
                 gradient_accumulation_steps=config.gradient_accumulation_steps,
                 seed=config.seed,
                 output_dir=os.path.join(config.checkpoint_dir, "reader"))
    return reader


def build_retriever(train_examples: List[Dict], config: ExperimentConfig,
                    device: str) -> HybridRetriever:
    passages = build_corpus_passages(train_examples)
    retriever = HybridRetriever(passages=passages,
                                top_k=config.retrieval.top_k,
                                dense_model_name=config.retrieval.dense_model_name,
                                rrf_k=config.retrieval.rrf_k,
                                bm25_weight=config.retrieval.bm25_weight,
                                dense_weight=config.retrieval.dense_weight,
                                device=device)
    retriever.index(encode_batch_size=16)
    return retriever


def build_items(examples: List[Dict], retriever: HybridRetriever,
                reader: DistilBERTReader, config: ExperimentConfig,
                label: str) -> List[Dict]:
    print(f"[pipeline] building {label} items: {len(examples)} questions, "
          f"top_k={config.retrieval.top_k}")
    max_items = (config.train_subset if label == "train"
                 else config.val_subset if label == "val" else config.test_subset)
    items = build_items_from_squad(examples, retriever, reader,
                                   top_k=config.retrieval.top_k,
                                   max_items=max_items)
    print(f"[pipeline] built {len(items)} {label} items")
    return items


def evaluate_system(name: str, pipeline, test_items: List[Dict],
                    config: ExperimentConfig) -> Dict:
    confidences, predictions, correctness, abstentions, answers, golds = [], [], [], [], [], []
    for item in test_items:
        res = pipeline.answer(item["q"], return_details=False)
        confidences.append(res["confidence"])
        predictions.append(res["answer"])
        abstentions.append(res["abstain"])
        answers.append(res["answer"])
        golds.append([item["gold_answer"]] if item["gold_answer"] else [""])
        if item["answerable"] and item["gold_answer"]:
            from .data_pipeline import _em, _f1
            cor = 1 if (_em(res["answer"], item["gold_answer"]) > 0.5
                        or _f1(res["answer"], item["gold_answer"]) > 0.5) else 0
        else:
            cor = 1 if res["abstain"] else 0
        correctness.append(cor)

    confidences = np.array(confidences, dtype=np.float64)
    correctness = np.array(correctness, dtype=np.float64)

    return {
        "name": name,
        "answer_quality": answer_quality(answers, golds),
        "selective": selective_metrics(confidences, correctness),
        "calibration": calibration_metrics(confidences, correctness),
        "false_answer_rate_at_08coverage": false_answer_rate_at_coverage(
            confidences, correctness, target_coverage=0.8),
        "n": len(test_items),
        "abstention_rate": float(np.mean(abstentions)),
        "coverage": float(1.0 - np.mean(abstentions)),
        "mean_confidence": float(np.mean(confidences)),
    }


def main(config_path: Optional[str] = None):
    config = ExperimentConfig.load(config_path) if (config_path and os.path.exists(config_path)) else ExperimentConfig()
    set_seed(config.seed)
    device = config.device
    print(f"[experiment] device={device} seed={config.seed}")
    print(f"[experiment] subsets train={config.train_subset} val={config.val_subset} test={config.test_subset}")

    if config.dataset_name == "synthetic":
        from .synthetic_data import load_synthetic_dataset
        train_ex, val_ex, test_ex = load_synthetic_dataset(
            config.train_subset, config.val_subset, config.test_subset)
    else:
        train_ex, val_ex, test_ex = load_squad(
            config.train_subset, config.val_subset, config.test_subset)
    retriever = build_retriever(train_ex, config, device)
    reader = train_reader(train_ex, val_ex, config, device)

    train_items = build_items(train_ex, retriever, reader, config, "train")
    val_items = build_items(val_ex, retriever, reader, config, "val")
    test_items = build_items(test_ex, retriever, reader, config, "test")

    # Train CERV
    cerv = CERVModule(model_name=config.cerv.encoder_name,
                      hidden=config.cerv.encoder_hidden,
                      tau_u=config.cerv.tau_u,
                      use_ranking_loss=config.cerv.use_ranking_loss,
                      ranking_margin=config.cerv.ranking_margin,
                      device=device)
    cerv_trainer = CERVTrainer(cerv, reader.tokenizer, device=device)
    cerv_trainer.train(train_items, val_items,
                       batch_size=config.cerv.batch_size,
                       num_epochs=config.cerv.num_epochs,
                       learning_rate=config.cerv.learning_rate,
                       warmup_ratio=config.cerv.warmup_ratio,
                       weight_decay=config.cerv.weight_decay,
                       gradient_accumulation_steps=config.gradient_accumulation_steps,
                       seed=config.seed,
                       lambda_support=config.cerv.lambda_support,
                       lambda_useful=config.cerv.lambda_useful,
                       lambda_calib=config.cerv.lambda_calib,
                       lambda_qa=config.cerv.lambda_qa,
                       use_ranking_loss=config.cerv.use_ranking_loss,
                       ranking_margin=config.cerv.ranking_margin,
                       output_dir=os.path.join(config.checkpoint_dir, "cerv"))

    results = {}

    # M1: CERV full
    cerv_pipe = RAGPipeline(retriever, reader, cerv=cerv,
                            cerv_tokenizer=reader.tokenizer,
                            abstain_threshold=config.cerv.abstain_threshold,
                            top_k=config.retrieval.top_k, device=device)
    results["M1_CERV_full"] = evaluate_system("M1_CERV_full", cerv_pipe, test_items, config)

    # Baselines
    base_pipe = RAGPipeline(retriever, reader, cerv=None,
                            abstain_threshold=config.cerv.abstain_threshold,
                            top_k=config.retrieval.top_k, device=device)
    results["B4_MaxProb"] = evaluate_system("B4_MaxProb", base_pipe, test_items, config)

    unc_reader = UncertaintyReader(reader, temperature=1.0,
                                   mc_samples=config.mc_samples)

    class MCDropoutPipeline:
        def __init__(self, bp, ur):
            self.bp = bp
            self.ur = ur
        def answer(self, question, return_details=False):
            res = self.bp.answer(question, return_details=False)
            best_conf = 0.0
            for r in self.bp.retriever.retrieve(question, top_k=self.bp.top_k):
                c = self.ur.mc_dropout_confidence(question, r[1], mode="mean")
                if c > best_conf:
                    best_conf = c
            res["confidence"] = float(best_conf)
            res["abstain"] = best_conf < self.bp.abstain_threshold
            if res["abstain"]:
                res["answer"] = ""
            return res

    results["B5_MCDropout"] = evaluate_system("B5_MCDropout",
                                              MCDropoutPipeline(base_pipe, unc_reader),
                                              test_items, config)

    unc_reader_ts = UncertaintyReader(reader, temperature=2.0, mc_samples=1)

    class TempScalePipeline:
        """Post-hoc temperature scaling on the best reader's confidence."""
        def __init__(self, bp, ur):
            self.bp = bp
            self.ur = ur

        def answer(self, question, return_details=False):
            res = self.bp.answer(question, return_details=False)
            best_conf = -1.0
            for r in self.bp.retriever.retrieve(question,
                                                 top_k=self.bp.top_k):
                c = self.ur.temperature_confidence(question, r[1])
                if c > best_conf:
                    best_conf = c
            if best_conf < 0.0:
                best_conf = 0.0
            res["confidence"] = float(best_conf)
            res["abstain"] = best_conf < self.bp.abstain_threshold
            if res["abstain"]:
                res["answer"] = ""
            return res

    results["B6_TempScale"] = evaluate_system("B6_TempScale",
                                              TempScalePipeline(base_pipe, unc_reader_ts),
                                              test_items, config)

    class ForcedPipeline:
        def __init__(self, bp):
            self.bp = bp
        def answer(self, question, return_details=False):
            res = self.bp.answer(question, return_details=False)
            res["abstain"] = False
            res["confidence"] = max(res["confidence"], 0.5)
            return res
    results["B1_Forced"] = evaluate_system("B1_Forced", ForcedPipeline(base_pipe), test_items, config)

    class ClosedBookPipeline:
        def __init__(self, rd):
            self.rd = rd
        def answer(self, question, return_details=False):
            out = self.rd.predict(question, "")
            conf = float(out["confidence"])
            ans = out["answer_text"]
            abstain = conf < 0.5
            return {"question": question, "answer": "" if abstain else ans,
                    "abstain": bool(abstain), "confidence": conf, "n_retrieved": 0}
    results["B0_ClosedBook"] = evaluate_system("B0_ClosedBook", ClosedBookPipeline(reader), test_items, config)

    # Negative controls
    import copy
    rng = np.random.RandomState(12345)
    shuffled_items = []
    for item in test_items:
        it = copy.deepcopy(item)
        passages = it["passages"]
        ro = it["reader_outputs"]
        combined = list(zip(passages, ro))
        rng.shuffle(combined)
        p2, r2 = zip(*combined)
        it["passages"] = list(p2)
        it["reader_outputs"] = list(r2)
        it["reader_answers"] = [o["answer_text"] for o in r2]
        it["reader_confidence"] = [o["confidence"] for o in r2]
        it["reader_no_answer_prob"] = [o["no_answer_prob"] for o in r2]
        shuffled_items.append(it)

    class ShuffledPipeline:
        def __init__(self, bp, items):
            self.bp = bp
            self.items_by_q = {it["q"]: it for it in items}
        def answer(self, question, return_details=False):
            it = self.items_by_q.get(question)
            if it is None:
                return self.bp.answer(question, return_details)
            ro = it["reader_outputs"]
            reader_conf = it["reader_confidence"]
            reader_answers = it["reader_answers"]
            best_idx = int(np.argmax(reader_conf)) if reader_conf else 0
            confidence = reader_conf[best_idx] if reader_conf else 0.0
            abstain = confidence < self.bp.abstain_threshold
            answer_text = reader_answers[best_idx] if not abstain else ""
            return {"question": question, "answer": answer_text, "abstain": bool(abstain),
                    "confidence": float(confidence), "n_retrieved": len(it["passages"])}
    results["NC1_shuffled"] = evaluate_system("NC1_shuffled", ShuffledPipeline(base_pipe, shuffled_items), test_items, config)

    class RandomConfPipeline:
        def __init__(self, bp):
            self.bp = bp
            self.rng = np.random.RandomState(999)
        def answer(self, question, return_details=False):
            res = self.bp.answer(question, return_details=False)
            res["confidence"] = float(self.rng.rand())
            res["abstain"] = res["confidence"] < self.bp.abstain_threshold
            if res["abstain"]:
                res["answer"] = ""
            return res
    results["NC2_random_conf"] = evaluate_system("NC2_random_conf", RandomConfPipeline(base_pipe), test_items, config)

    print("\n========== RESULTS ==========")
    for name, res in results.items():
        print(f"\n--- {name} ---")
        aq = res["answer_quality"]
        sel = res["selective"]
        cal = res["calibration"]
        far = res["false_answer_rate_at_08coverage"]
        print(f"  EM={aq['em']:.3f} F1={aq['f1']:.3f} (n={aq['n']})")
        print(f"  AURC={sel['aurc']:.4f} AUROC={sel.get('auroc', float('nan')):.3f} "
              f"cov@80={sel.get('coverage_at_80acc', 0):.3f} cov@90={sel.get('coverage_at_90acc', 0):.3f}")
        print(f"  Brier={cal['brier']:.4f} ECE={cal['ece']:.4f} MCE={cal['mce']:.4f}")
        print(f"  FAR@0.8cov={far['false_answer_rate']:.3f} abstention={res['abstention_rate']:.3f}")

    os.makedirs(config.results_dir, exist_ok=True)
    out_path = os.path.join(config.results_dir, "experiment_results.json")

    def clean(obj):
        if isinstance(obj, np.generic):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj

    with open(out_path, "w") as f:
        json.dump(clean(results), f, indent=2)
    print(f"\n[experiment] results saved to {out_path}")
    return results


if __name__ == "__main__":
    main()

"""Rigorous evaluation metrics for selective, calibrated RAG.

Implements answer quality (EM/F1), selective prediction (coverage, selective
accuracy, risk-coverage curve, AURC, coverage-at-target-accuracy),
abstention (AUROC, false-answer rate at matched coverage), calibration
(ECE, MCE, Brier, reliability-diagram bins), and paired bootstrap CIs.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _exact_match(pred: str, gold: str) -> float:
    p = pred.lower()
    g = gold.lower()
    import re
    p = re.sub(r"\b(a|an|the)\b", " ", p)
    g = re.sub(r"\b(a|an|the)\b", " ", g)
    p = re.sub(r"[^a-z0-9 ]", " ", p)
    g = re.sub(r"[^a-z0-9 ]", " ", g)
    p = re.sub(r"\s+", " ", p).strip()
    g = re.sub(r"\s+", " ", g).strip()
    return 1.0 if p == g else 0.0


def _f1(pred: str, gold: str) -> float:
    import re
    p = pred.lower()
    g = gold.lower()
    p = re.sub(r"\b(a|an|the)\b", " ", p)
    g = re.sub(r"\b(a|an|the)\b", " ", g)
    p = re.sub(r"[^a-z0-9 ]", " ", p)
    g = re.sub(r"[^a-z0-9 ]", " ", g)
    p = re.sub(r"\s+", " ", p).strip()
    g = re.sub(r"\s+", " ", g).strip()
    p_toks = p.split()
    g_toks = g.split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec = len(common) / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def answer_quality(preds: List[str], golds: List[List[str]]) -> dict:
    """EM and F1; multiple gold answers per prediction (take max)."""
    ems, f1s = [], []
    for pred, gold_list in zip(preds, golds):
        if not gold_list:
            continue
        ems.append(max(_exact_match(pred, g) for g in gold_list))
        f1s.append(max(_f1(pred, g) for g in gold_list))
    return {
        "em": float(np.mean(ems)) if ems else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
        "n": len(ems),
    }


def selective_metrics(confidences, correctness, thresholds=None):
    """Coverage, selective accuracy, risk-coverage curve, AURC, AUROC."""
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    if thresholds is None:
        thresholds = np.linspace(0, 1, 101)

    coverage_list, acc_list, risk_list = [], [], []
    for th in thresholds:
        mask = confidences >= th
        cov = float(mask.mean())
        coverage_list.append(cov)
        if cov > 0:
            sel_acc = float(correctness[mask].mean())
            sel_risk = 1.0 - sel_acc
        else:
            sel_acc = 0.0
            sel_risk = 0.0
        acc_list.append(sel_acc)
        risk_list.append(sel_risk)

    coverage_list = np.array(coverage_list)
    risk_list = np.array(risk_list)
    order = np.argsort(coverage_list)
    try:
        aurc = float(np.trapezoid(risk_list[order], coverage_list[order]))
    except AttributeError:
        aurc = float(np.trapz(risk_list[order], coverage_list[order]))

    coverage_at = {}
    for target in (0.80, 0.90):
        mask_acc = np.array(acc_list) >= target
        if mask_acc.any():
            idx = int(np.where(mask_acc)[0][-1])
            coverage_at["coverage_at_%dacc" % int(target * 100)] = float(coverage_list[idx])
        else:
            coverage_at["coverage_at_%dacc" % int(target * 100)] = 0.0

    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(correctness)) > 1:
            auroc = float(roc_auc_score(correctness, confidences))
        else:
            auroc = float("nan")
    except Exception:
        auroc = float("nan")

    return {
        "aurc": aurc,
        "auroc": auroc,
        "thresholds": thresholds.tolist(),
        "coverage": coverage_list.tolist(),
        "selective_accuracy": acc_list,
        "risk": risk_list.tolist(),
        **coverage_at,
    }


def calibration_metrics(confidences, correctness, n_bins=10):
    """ECE, MCE, Brier score, reliability-diagram bins."""
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    n = len(confidences)
    brier = float(((confidences - correctness) ** 2).mean())

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_data = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        bin_n = int(mask.sum())
        if bin_n == 0:
            bin_data.append({"bin": i, "lo": float(lo), "hi": float(hi),
                             "n": 0, "acc": None, "conf": None, "gap": None})
            continue
        acc = float(correctness[mask].mean())
        conf = float(confidences[mask].mean())
        gap = abs(acc - conf)
        ece += (bin_n / n) * gap
        mce = max(mce, gap)
        bin_data.append({"bin": i, "lo": float(lo), "hi": float(hi), "n": bin_n,
                         "acc": acc, "conf": conf, "gap": gap})

    return {
        "brier": brier,
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": n_bins,
        "n": int(n),
        "bin_data": bin_data,
    }


def false_answer_rate_at_coverage(confidences, correctness, target_coverage=0.8):
    """False-answer rate (1 - selective accuracy) at a target coverage."""
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    n = len(confidences)
    n_answer = int(round(target_coverage * n))
    if n_answer == 0:
        return {"false_answer_rate": float("nan"), "coverage": 0.0}
    order = np.argsort(-confidences)
    answered = order[:n_answer]
    far = 1.0 - float(correctness[answered].mean())
    return {"false_answer_rate": float(far), "coverage": float(n_answer / n)}


def bootstrap_ci(values_a, values_b, metric_fn, n_bootstrap=1000,
                 alpha=0.05, seed=42):
    """Paired bootstrap CI for difference metric_a - metric_b."""
    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.asarray(values_b, dtype=np.float64)
    rng = np.random.RandomState(seed)
    n = len(values_a)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        diffs.append(metric_fn(values_a[idx], values_b[idx]))
    diffs = np.array(diffs)
    point = float(metric_fn(values_a, values_b))
    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return {"point": point, "ci_lo": lo, "ci_hi": hi, "n_bootstrap": n_bootstrap}

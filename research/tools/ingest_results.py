"""Ingest experiment result JSON files into a markdown summary.

Reads every JSON file under research/experiments/results/
(default name: experiment_results.json) and writes
research/experiments/results/summary.md.
"""

from __future__ import annotations

import glob
import json
import os
import sys


def fmt(x, nd=4):
    if isinstance(x, float):
        if x != x:  # NaN
            return "nan"
        return f"{x:.{nd}f}"
    return str(x)


def summarize_result(res):
    aq = res.get("answer_quality", {})
    sel = res.get("selective", {})
    cal = res.get("calibration", {})
    far = res.get("false_answer_rate_at_08coverage", {})
    lines = [
        f"- **{res.get('name', '?')}**: EM={fmt(aq.get('em'))} F1={fmt(aq.get('f1'))} (n={aq.get('n', '-')})",
        f"  - AURC={fmt(sel.get('aurc'))} AUROC={fmt(sel.get('auroc'))} "
        f"cov@80={fmt(sel.get('coverage_at_80acc'))} cov@90={fmt(sel.get('coverage_at_90acc'))}",
        f"  - Brier={fmt(cal.get('brier'))} ECE={fmt(cal.get('ece'))} MCE={fmt(cal.get('mce'))}",
        f"  - FAR@0.8cov={fmt(far.get('false_answer_rate'))} abstention={fmt(res.get('abstention_rate'))}",
    ]
    return "\n".join(lines)


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "research/experiments/results"
    out_path = os.path.join(results_dir, "summary.md")
    os.makedirs(results_dir, exist_ok=True)
    chunks = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        if os.path.basename(path) == "summary.md":
            continue
        with open(path) as f:
            data = json.load(f)
        chunks.append(f"## {os.path.basename(path)}\n")
        for name, res in data.items():
            chunks.append(summarize_result(res))
            chunks.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(chunks))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

"""Staged debug of the tiny experiment (prints each stage)."""

import os
import sys
import traceback

sys.path.insert(0, ".")

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.research.config import ExperimentConfig
from src.research.run_experiment import set_seed, load_squad, build_retriever, train_reader, build_items


def stage(fn, *a, **kw):
    print("STAGE", fn.__name__, flush=True)
    try:
        r = fn(*a, **kw)
        print("STAGE ok:", fn.__name__, flush=True)
        return r
    except Exception:
        traceback.print_exc()
        raise


def main():
    config = ExperimentConfig.load("research/experiments/configs/tiny_smoke.json")
    set_seed(config.seed)
    train_ex, val_ex, test_ex = stage(load_squad, config.train_subset,
                                       config.val_subset, config.test_subset)
    print("loaded", len(train_ex), len(val_ex), len(test_ex), flush=True)
    retriever = stage(build_retriever, train_ex, config, config.device)
    print("retriever built", flush=True)
    reader = stage(train_reader, train_ex, val_ex, config, config.device)
    print("reader trained", flush=True)
    train_items = stage(build_items, train_ex, retriever, reader, config, "train")
    val_items = stage(build_items, val_ex, retriever, reader, config, "val")
    test_items = stage(build_items, test_ex, retriever, reader, config, "test")
    print("items built", len(train_items), len(val_items), len(test_items))


if __name__ == "__main__":
    main()

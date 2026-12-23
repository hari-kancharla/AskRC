"""Run an experiment config with full traceback capture.

Usage: python research/tools/run_config.py <config.json>
"""

import sys
import traceback

sys.path.insert(0, ".")

from src.research.run_experiment import main

if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
    except Exception:
        traceback.print_exc()
        raise

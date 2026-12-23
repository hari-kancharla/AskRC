"""Experiment configuration for CERV research.

All paths are relative to the repository root. Designed for CPU-local
development with easy scaling to GPU (set device="cuda" or pass a CUDA
device; code is device-agnostic).
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA_DIR = os.path.join(REPO_ROOT, "research", "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "research", "experiments", "results")
CONFIG_DIR = os.path.join(REPO_ROOT, "research", "experiments", "configs")
CHECKPOINT_DIR = os.path.join(REPO_ROOT, "research", "experiments", "checkpoints")
LOGS_DIR = os.path.join(REPO_ROOT, "research", "experiments", "logs")


@dataclass
class RetrievalConfig:
    """Hybrid BM25 + dense retrieval configuration."""
    top_k: int = 10
    dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    rrf_k: int = 60  # RRF constant
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    max_passage_len: int = 384


@dataclass
class ReaderConfig:
    """DistilBERT extractive QA reader (SQuAD v2, no-answer at [CLS])."""
    model_name: str = "distilbert-base-uncased"
    max_seq_len: int = 384
    doc_stride: int = 128
    batch_size: int = 8
    learning_rate: float = 3e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01


@dataclass
class CERVConfig:
    """CERV module configuration (the novel contribution)."""
    encoder_name: str = "distilbert-base-uncased"
    encoder_hidden: int = 768
    max_seq_len: int = 384
    batch_size: int = 8
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01

    # Multi-task loss weights
    lambda_support: float = 1.0
    lambda_useful: float = 1.0
    lambda_calib: float = 1.0
    lambda_qa: float = 1.0

    # Aggregation temperature for usefulness softmax
    tau_u: float = 1.0

    # Calibration / ranking
    use_ranking_loss: bool = False
    ranking_margin: float = 0.1

    # Abstention threshold: set on validation (swept to trace risk-coverage)
    abstain_threshold: float = 0.5


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    # Datasets
    dataset_name: str = "squad_v2"  # 'squad_v2' for now; extendable
    train_subset: Optional[int] = 2000  # None = full; CPU development uses subset
    val_subset: Optional[int] = 500
    test_subset: Optional[int] = 500

    # Retrieval / reader / CERV
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    cerv: CERVConfig = field(default_factory=CERVConfig)

    # Training hardware / reproducibility
    device: str = "cpu"  # 'cpu' or 'cuda'
    seed: int = 42
    num_seeds: int = 5
    gradient_accumulation_steps: int = 4
    mc_samples: int = 5  # MC-dropout samples for the B5 baseline

    # Evaluation
    n_bootstrap: int = 1000
    alpha: float = 0.05
    coverage_points: List[float] = field(default_factory=lambda: [0.2, 0.4, 0.6, 0.8, 1.0])

    # Paths
    data_dir: str = DATA_DIR
    results_dir: str = RESULTS_DIR
    config_dir: str = CONFIG_DIR
    checkpoint_dir: str = CHECKPOINT_DIR
    logs_dir: str = LOGS_DIR

    def __post_init__(self):
        for d in (self.data_dir, self.results_dir, self.config_dir,
                  self.checkpoint_dir, self.logs_dir):
            os.makedirs(d, exist_ok=True)

    def save(self, path: str):
        import json
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    def to_dict(self):
        import dataclasses
        return dataclasses.asdict(self)

    @classmethod
    def load(cls, path: str):
        import json
        with open(path) as f:
            d = json.load(f)
        # Reconstruct nested dataclasses
        d["retrieval"] = RetrievalConfig(**d.get("retrieval", {}))
        d["reader"] = ReaderConfig(**d.get("reader", {}))
        d["cerv"] = CERVConfig(**d.get("cerv", {}))
        return cls(**d)

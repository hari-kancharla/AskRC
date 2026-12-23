"""Debug the CERV training path with a single synthetic item."""

import sys

sys.path.insert(0, ".")

import torch

from src.research.cerv_module import CERVModule
from src.research.cerv_train import CERVTrainer

item = {
    "q": "who wrote hamlet",
    "passages": ["Shakespeare wrote Hamlet in 1600.", "Cats are cute."],
    "reader_answers": ["Shakespeare", ""],
    "reader_outputs": [
        {"answer_text": "Shakespeare", "confidence": 0.9,
         "no_answer_prob": 0.1, "is_no_answer": False},
        {"answer_text": "", "confidence": 0.1,
         "no_answer_prob": 0.8, "is_no_answer": True},
    ],
    "support_labels": [1, 0],
    "useful_labels": [1, 0],
    "answer_correct": 1,
    "reader_confidence": [0.9, 0.1],
    "reader_no_answer_prob": [0.1, 0.8],
    "retrieval_scores": [0.9, 0.1],
    "retrieval_ranks": [0, 1],
    "score_margins": [0.8, 0.0],
}

val_item = dict(item)
val_item["answer_correct"] = 1
val_item["reader_outputs"] = item["reader_outputs"]

model = CERVModule(model_name="distilbert-base-uncased", hidden=768,
                   device="cpu")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
trainer = CERVTrainer(model, tok, device="cpu")
out = trainer.train([item], [val_item], batch_size=1, num_epochs=1,
                    output_dir="research/experiments/checkpoints/debug_cerv")
print("CERV train ok", out.get("global_step"))

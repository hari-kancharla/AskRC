"""Synthetic SQuAD-like dataset for offline end-to-end runs.

Generates a small set of answerable / unanswerable QA examples with
explicit gold answers, so the full pipeline (retriever -> reader ->
CERV -> baselines) can be exercised without downloading the SQuAD
dataset (which hangs in this environment).

Each example is a dict with the same schema as SQuAD-style examples:
{id, question, context, answers: {text, answer_start}, is_impossible}
"""

from __future__ import annotations

# (question, context, gold answer or None for unanswerable)
_ANSWERABLE = [
    ("What is the capital of France?",
     "Paris is the capital of France.", "Paris"),
    ("What is the largest planet?",
     "Jupiter is the largest planet in our solar system.", "Jupiter"),
    ("Who wrote Romeo and Juliet?",
     "William Shakespeare wrote Romeo and Juliet in 1597.", "William Shakespeare"),
    ("What is the chemical symbol for gold?",
     "The chemical symbol for gold is Au.", "Au"),
    ("What does a kangaroo use for its pouch?",
     "A kangaroo uses a pouch to carry its joey.", "pouch"),
    ("What is the freezing point of water?",
     "Water freezes at zero degrees Celsius.", "zero degrees Celsius"),
]

_UNANSWERABLE = [
    ("What is the capital of Atlantis?", "Paris is the capital of France."),
    ("Who wrote Moby Dick?", "Jupiter is the largest planet in our solar system."),
]


def _example(i, question, context, answer):
    if answer is None:
        return {
            "id": f"synth_{i}",
            "question": question,
            "context": context,
            "answers": {"text": [], "answer_start": []},
            "is_impossible": True,
        }
    start = context.find(answer)
    return {
        "id": f"synth_{i}",
        "question": question,
        "context": context,
        "answers": {"text": [answer], "answer_start": [start]},
    }


def _build():
    """(train, val, test) each of size 8 / 2 / 2."""
    train = ([_example(i, q, c, a) for i, (q, c, a) in enumerate(_ANSWERABLE)]
             + [_example(100 + i, q, c, None) for i, (q, c) in enumerate(_UNANSWERABLE)])
    val = ([_example(200, _ANSWERABLE[0][0], _ANSWERABLE[0][1],
                      _ANSWERABLE[0][2])]
           + [_example(210, _UNANSWERABLE[0][0], _UNANSWERABLE[0][1], None)])
    test = ([_example(300 + i, q, c, a) for i, (q, c, a) in enumerate(_ANSWERABLE[1:3])])
    return train, val, test


def load_synthetic_dataset(train_n=None, val_n=None, test_n=None):
    """Return (train, val, test); each is trimmed to the given size if given."""
    train, val, test = _build()
    if train_n is not None:
        train = train[:train_n]
    if val_n is not None:
        val = val[:val_n]
    if test_n is not None:
        test = test[:test_n]
    return train, val, test

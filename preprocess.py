import re
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


RESOURCE_PATHS = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
}


def ensure_nltk_resources() -> None:
    for resource_name, resource_path in RESOURCE_PATHS.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)


ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def tokenize_text(text: str | None) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    lowered = normalized.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    tokens = word_tokenize(cleaned)
    return [token for token in tokens if token.isalnum() and token not in STOP_WORDS]


def clean_text(text: str | None) -> str:
    return " ".join(tokenize_text(text))


def preprocess_assignments(assignments: Iterable[dict]) -> list[dict]:
    processed: list[dict] = []

    for index, assignment in enumerate(assignments, start=1):
        label = normalize_text(assignment.get("label")) or f"Student {index}"
        original_text = normalize_text(assignment.get("text"))
        tokens = tokenize_text(original_text)

        processed.append(
            {
                "id": assignment.get("id", index),
                "label": label,
                "original_text": original_text,
                "clean_text": " ".join(tokens),
                "tokens": tokens,
                "is_empty": len(tokens) == 0,
            }
        )

    return processed

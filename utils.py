from __future__ import annotations

from itertools import combinations
from typing import Iterable

import pandas as pd


def parse_assignment_blocks(raw_text: str) -> list[dict]:
    if not raw_text or not raw_text.strip():
        return []

    assignments: list[dict] = []
    blocks = [block.strip() for block in raw_text.strip().split("\n\n") if block.strip()]

    for index, block in enumerate(blocks, start=1):
        label = f"Student {index}"
        text = block

        if "::" in block:
            possible_label, possible_text = block.split("::", 1)
            if possible_text.strip():
                label = possible_label.strip() or label
                text = possible_text.strip()
        else:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if len(lines) > 1 and lines[0].endswith(":"):
                label = lines[0].rstrip(":").strip() or label
                text = " ".join(lines[1:])

        assignments.append({"id": index, "label": label, "text": text})

    return assignments


def parse_uploaded_files(uploaded_files: Iterable) -> list[dict]:
    assignments: list[dict] = []

    for index, uploaded_file in enumerate(uploaded_files or [], start=1):
        content = uploaded_file.read()
        if isinstance(content, bytes):
            text = content.decode("utf-8", errors="ignore")
        else:
            text = str(content)

        label = uploaded_file.name.rsplit(".", 1)[0] or f"File {index}"
        assignments.append({"id": f"file-{index}", "label": label, "text": text})

    return assignments


def deduplicate_assignments(assignments: list[dict]) -> list[dict]:
    unique_items: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    for assignment in assignments:
        key = (
            str(assignment.get("label", "")).strip().lower(),
            str(assignment.get("text", "")).strip().lower(),
        )
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        unique_items.append(assignment)

    return unique_items


def risk_band(score: float) -> str:
    if score >= 80:
        return "High"
    if score >= 55:
        return "Moderate"
    return "Low"


def risk_color(score: float) -> str:
    if score >= 80:
        return "#d14343"
    if score >= 55:
        return "#d98e04"
    return "#238636"


def format_percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def highlight_terms_html(terms: list[str], color: str = "#ffe08a") -> str:
    if not terms:
        return "<span style='color:#6b7280;'>No meaningful overlap detected.</span>"

    chips = []
    for term in terms[:15]:
        chips.append(
            f"<span style='background:{color}; padding:0.2rem 0.5rem; "
            f"border-radius:999px; margin:0.1rem; display:inline-block; "
            f"font-size:0.9rem; color:#1f2937;'>{term}</span>"
        )
    return "".join(chips)


def build_similarity_table(labels: list[str], similarity_matrix) -> pd.DataFrame:
    frame = pd.DataFrame(similarity_matrix, index=labels, columns=labels)
    return frame.round(3)


def build_pair_label(left: str, right: str) -> str:
    return f"{left} vs {right}"


def pairwise_indices(count: int):
    return combinations(range(count), 2)

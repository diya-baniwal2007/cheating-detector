from __future__ import annotations

from itertools import combinations
from io import BytesIO
import os
import tempfile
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


SUPPORTED_UPLOAD_TYPES = ["txt", "pdf", "docx", "doc", "csv", "md", "rtf", "pptx", "xlsx"]


def _extract_pdf_text(file_bytes: bytes) -> str:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        return ""

    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def _extract_docx_text(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError:
        return ""

    document = Document(BytesIO(file_bytes))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    return "\n".join(paragraphs).strip()


def _extract_doc_text(file_bytes: bytes) -> str:
    try:
        import textract
    except ImportError:
        return ""

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".doc") as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name
        extracted = textract.process(temp_path)
    except Exception:
        return ""
    finally:
        if "temp_path" in locals() and os.path.exists(temp_path):
            os.remove(temp_path)

    if isinstance(extracted, bytes):
        return extracted.decode("utf-8", errors="ignore").strip()
    return str(extracted).strip()


def _extract_pptx_text(file_bytes: bytes) -> str:
    try:
        from pptx import Presentation
    except ImportError:
        return ""

    presentation = Presentation(BytesIO(file_bytes))
    segments = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                segments.append(shape.text.strip())
    return "\n".join(segment for segment in segments if segment).strip()


def _extract_xlsx_text(file_bytes: bytes) -> str:
    try:
        workbook = pd.read_excel(BytesIO(file_bytes), sheet_name=None)
    except Exception:
        return ""

    sheet_text = []
    for sheet_name, frame in workbook.items():
        filled = frame.fillna("").astype(str)
        values = []
        for row in filled.values.tolist():
            row_text = " ".join(cell.strip() for cell in row if cell and cell.strip())
            if row_text:
                values.append(row_text)
        if values:
            sheet_text.append(f"{sheet_name}\n" + "\n".join(values))
    return "\n\n".join(sheet_text).strip()


def extract_uploaded_text(file_name: str, file_bytes: bytes) -> str:
    suffix = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""

    if suffix in {"txt", "md", "csv", "rtf"}:
        return file_bytes.decode("utf-8", errors="ignore").strip()
    if suffix == "pdf":
        return _extract_pdf_text(file_bytes)
    if suffix == "docx":
        return _extract_docx_text(file_bytes)
    if suffix == "doc":
        return _extract_doc_text(file_bytes)
    if suffix == "pptx":
        return _extract_pptx_text(file_bytes)
    if suffix == "xlsx":
        return _extract_xlsx_text(file_bytes)

    return ""


def parse_uploaded_files(uploaded_files: Iterable) -> tuple[list[dict], list[str]]:
    assignments: list[dict] = []
    skipped_files: list[str] = []

    for index, uploaded_file in enumerate(uploaded_files or [], start=1):
        content = uploaded_file.read()
        file_bytes = content if isinstance(content, bytes) else str(content).encode("utf-8", errors="ignore")
        text = extract_uploaded_text(uploaded_file.name, file_bytes)
        label = uploaded_file.name.rsplit(".", 1)[0] or f"File {index}"
        if text:
            assignments.append({"id": f"file-{index}", "label": label, "text": text})
        else:
            skipped_files.append(uploaded_file.name)

    return assignments, skipped_files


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

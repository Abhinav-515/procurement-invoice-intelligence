from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from procurement_invoice_intelligence.ingestion.document_parser import (
    ExtractedDocument,
)

ChunkingStrategy = Literal["fixed", "recursive", "semantic"]


class DocumentChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_path: str
    file_type: str
    section_index: int = Field(ge=0)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)


def _cosine_text_similarity(left: str, right: str) -> float:
    left_counts = Counter(re.findall(r"[a-z0-9]+", left.casefold()))
    right_counts = Counter(re.findall(r"[a-z0-9]+", right.casefold()))
    if not left_counts or not right_counts:
        return 0.0

    shared = set(left_counts) & set(right_counts)
    numerator = sum(left_counts[token] * right_counts[token] for token in shared)
    left_norm = math.sqrt(sum(v * v for v in left_counts.values()))
    right_norm = math.sqrt(sum(v * v for v in right_counts.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


class DocumentChunker:
    def __init__(
        self,
        chunk_size: int = 800,
        overlap: int = 120,
        strategy: ChunkingStrategy = "fixed",
        semantic_threshold: float = 0.15,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if overlap < 0:
            raise ValueError("Chunk overlap must not be negative.")

        if overlap >= chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")

        if not 0.0 <= semantic_threshold <= 1.0:
            raise ValueError("Semantic threshold must be between 0.0 and 1.0.")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy = strategy
        self.semantic_threshold = semantic_threshold

    def _fixed_split(self, text: str) -> list[str]:
        pieces: list[str] = []
        step = self.chunk_size - self.overlap
        for start in range(0, len(text), step):
            chunk_text = text[start : start + self.chunk_size].strip()
            if chunk_text:
                pieces.append(chunk_text)
            if start + self.chunk_size >= len(text):
                break
        return pieces

    def _recursive_segments(
        self,
        text: str,
        separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
    ) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size or not separators:
            if len(cleaned) > self.chunk_size:
                return self._fixed_split(cleaned)
            return [cleaned]

        sep = separators[0]
        parts = cleaned.split(sep)
        if len(parts) == 1:
            return self._recursive_segments(cleaned, separators[1:])

        segments: list[str] = []
        for index, part in enumerate(parts):
            piece = part if index == len(parts) - 1 or sep == " " else f"{part}{sep}"
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) > self.chunk_size:
                segments.extend(self._recursive_segments(piece, separators[1:]))
            else:
                segments.append(piece)
        return segments

    def _merge_segments_with_overlap(self, segments: list[str]) -> list[str]:
        if not segments:
            return []

        merged: list[str] = []
        current = ""

        for segment in segments:
            candidate = segment if not current else f"{current}\n{segment}"
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current:
                merged.append(current)
                tail = current[-self.overlap :].strip() if self.overlap > 0 else ""
                restarted = f"{tail}\n{segment}".strip() if tail else segment
                if len(restarted) <= self.chunk_size:
                    current = restarted
                else:
                    current = segment
            else:
                merged.extend(self._fixed_split(segment))
                current = ""

        if current:
            merged.append(current)

        return merged

    def _recursive_split(self, text: str) -> list[str]:
        segments = self._recursive_segments(text)
        return self._merge_segments_with_overlap(segments)

    def _semantic_split(self, text: str) -> list[str]:
        units = [
            unit.strip()
            for unit in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9])", text)
            if unit.strip()
        ]
        if len(units) <= 1:
            return self._fixed_split(text)

        groups: list[str] = []
        current_units: list[str] = [units[0]]

        for unit in units[1:]:
            prev_text = " ".join(current_units)
            candidate = f"{prev_text} {unit}"
            similarity = _cosine_text_similarity(current_units[-1], unit)

            if (
                len(candidate) <= self.chunk_size
                and similarity >= self.semantic_threshold
            ):
                current_units.append(unit)
            else:
                groups.append(" ".join(current_units))
                current_units = [unit]

        if current_units:
            groups.append(" ".join(current_units))

        output: list[str] = []
        for group in groups:
            if len(group) > self.chunk_size:
                output.extend(self._fixed_split(group))
            else:
                output.append(group)
        return output

    def _split_section(self, text: str) -> list[str]:
        if self.strategy == "recursive":
            return self._recursive_split(text)
        if self.strategy == "semantic":
            return self._semantic_split(text)
        return self._fixed_split(text)

    def chunk(self, document: ExtractedDocument) -> tuple[DocumentChunk, ...]:
        chunks: list[DocumentChunk] = []

        for section_index, section in enumerate(document.sections):
            text = section.strip()
            if not text:
                continue

            for chunk_index, chunk_text in enumerate(self._split_section(text)):
                identity = f"{document.source_path}:{section_index}:{chunk_index}"
                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        source_path=document.source_path,
                        file_type=document.file_type,
                        section_index=section_index,
                        chunk_index=chunk_index,
                        text=chunk_text,
                    )
                )

        return tuple(chunks)

"""Split source files into bounded, location-aware chunks."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, model_validator


class Chunk(BaseModel):
    """Text from a file and its zero-based, half-open character range.

    ``text`` is always the exact slice
    ``source[first_character_index:last_character_index]``.
    """

    file_path: str
    first_character_index: Annotated[int, Field(ge=0)]
    last_character_index: Annotated[int, Field(ge=0)]
    text: str

    @model_validator(mode="after")
    def validate_range(self) -> Chunk:
        """Ensure the offsets describe exactly the chunk's text."""
        if self.last_character_index < self.first_character_index:
            raise ValueError(
                "last_character_index must not precede first_character_index"
            )
        if (
            self.last_character_index - self.first_character_index
            != len(self.text)
        ):
            raise ValueError(
                "The character range must have the same length as text"
            )
        return self


def _line_end_offsets(text: str) -> list[int]:
    """Return character offsets immediately after each line."""
    offsets: list[int] = []
    position = 0
    for line in text.splitlines(keepends=True):
        position += len(line)
        offsets.append(position)
    return offsets


def _python_statement_ends(text: str) -> list[int]:
    """Find statement ends, or no boundaries for invalid Python code."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    line_ends = _line_end_offsets(text)
    boundaries: list[int] = []
    for statement in tree.body:
        end_line = getattr(statement, "end_lineno", None)
        if end_line is not None and end_line <= len(line_ends):
            boundaries.append(line_ends[end_line - 1])
    return boundaries


def _markdown_boundaries(text: str) -> tuple[list[int], list[int], list[int]]:
    """Find heading, paragraph, and line boundaries in Markdown/text."""
    headings = [
        match.start()
        for match in re.finditer(r"(?m)^#{1,6}[ \t]+.+$", text)
        if match.start() > 0
    ]
    paragraphs = [
        match.end()
        for match in re.finditer(r"\n[ \t]*\n+", text)
    ]
    return headings, paragraphs, _line_end_offsets(text)


def _chunk_ranges(
    text: str,
    max_chunk_size: int,
    overlap: int,
    preferred_boundaries: tuple[list[int], ...],
) -> list[tuple[int, int]]:
    """Prefer natural boundaries without exceeding the character limit."""
    if not text:
        return []

    ranges: list[tuple[int, int]] = []
    start = 0
    previous_end = 0
    min_natural_chunk_size = max(1, max_chunk_size // 2)

    while start < len(text):
        limit = min(start + max_chunk_size, len(text))
        if limit == len(text):
            end = limit
        else:
            end = limit
            for boundaries in preferred_boundaries:
                candidates = [
                    boundary
                    for boundary in boundaries
                    if previous_end < boundary <= limit
                    and boundary - start >= min_natural_chunk_size
                ]
                if candidates:
                    end = max(candidates)
                    break

        ranges.append((start, end))
        if end == len(text):
            break

        previous_end = end
        start = max(start + 1, end - overlap)

    return ranges


def _chunks_from_ranges(
    text: str, file_path: str, ranges: list[tuple[int, int]]
) -> list[Chunk]:
    """Trim surrounding whitespace and build validated chunks."""
    chunks: list[Chunk] = []
    for start, end in ranges:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=end,
                    text=text[start:end],
                )
            )
    return chunks


def chunk_python(
    text: str,
    file_path: str,
    max_chunk_size: int = 2000,
    overlap: int | None = None,
) -> list[Chunk]:
    """Chunk Python at top-level statement boundaries where possible.

    Oversized statements are divided at line boundaries, then at the exact
    character limit if a single line is itself too long.
    """
    overlap = _validate_sizes(max_chunk_size, overlap)
    return _chunks_from_ranges(
        text,
        file_path,
        _chunk_ranges(
            text,
            max_chunk_size,
            overlap,
            (_python_statement_ends(text), _line_end_offsets(text)),
        ),
    )


def chunk_markdown(
    text: str,
    file_path: str,
    max_chunk_size: int = 2000,
    overlap: int | None = None,
) -> list[Chunk]:
    """Chunk Markdown/text near headings and paragraph boundaries."""
    overlap = _validate_sizes(max_chunk_size, overlap)
    return _chunks_from_ranges(
        text,
        file_path,
        _chunk_ranges(
            text,
            max_chunk_size,
            overlap,
            _markdown_boundaries(text),
        ),
    )


def chunk_file(
    path: Path,
    project_root: Path = Path("."),
    max_chunk_size: int = 2000,
    overlap: int | None = None,
) -> list[Chunk]:
    """Read a UTF-8 source file and select its chunking strategy by suffix.

    Returned paths are relative to ``project_root``, so files under
    ``data/raw/`` retain the exact prefix expected by the evaluator.
    """
    overlap = _validate_sizes(max_chunk_size, overlap)
    relative_path = path.resolve().relative_to(
        project_root.resolve()
    ).as_posix()
    contents = path.read_bytes()
    if b"\0" in contents:
        return []
    text = contents.decode("utf-8", errors="replace")

    if path.suffix.lower() == ".py":
        return chunk_python(text, relative_path, max_chunk_size, overlap)
    return chunk_markdown(text, relative_path, max_chunk_size, overlap)


def _validate_sizes(max_chunk_size: int, overlap: int | None) -> int:
    """Reject invalid chunk-size settings before processing text."""
    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be at least 1")
    if overlap is None:
        return min(150, max_chunk_size // 10)
    if overlap < 0 or overlap >= max_chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than max_chunk_size"
        )
    return overlap

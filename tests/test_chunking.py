"""Tests for source chunking and character offsets."""

import tempfile
import unittest
from pathlib import Path

from src.chunking import Chunk, chunk_file, chunk_markdown, chunk_python


class ChunkingTests(unittest.TestCase):
    """Verify chunk boundaries and source locations."""

    def assert_chunks_match_source(
        self, source: str, chunks: list[Chunk]
    ) -> None:
        """Check every chunk is an exact, bounded slice of its source."""
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 40)
            self.assertEqual(
                chunk.text,
                source[chunk.first_character_index:chunk.last_character_index],
            )

    def test_markdown_chunks_near_paragraphs_and_respects_limit(self) -> None:
        source = (
            "# First\n"
            + ("A paragraph with useful details. " * 3)
            + "\n\n## Second\n"
            + ("Another paragraph with more details. " * 3)
        )
        chunks = chunk_markdown(
            source, "guide.md", max_chunk_size=40, overlap=5
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.file_path == "guide.md" for chunk in chunks))
        self.assert_chunks_match_source(source, chunks)

    def test_python_chunks_prefer_statement_boundaries(self) -> None:
        source = (
            "def first():\n"
            "    return 'one'\n\n"
            "def second():\n"
            "    return 'two'\n"
        )
        chunks = chunk_python(
            source, "module.py", max_chunk_size=32, overlap=4
        )

        self.assertTrue(any("def first" in chunk.text for chunk in chunks))
        self.assertTrue(any("def second" in chunk.text for chunk in chunks))
        self.assert_chunks_match_source(source, chunks)

    def test_single_oversized_line_is_hard_split(self) -> None:
        source = "x" * 97
        chunks = chunk_markdown(
            source, "long.txt", max_chunk_size=40, overlap=5
        )

        self.assertEqual("".join(chunk.text for chunk in chunks[:1]), "x" * 40)
        self.assert_chunks_match_source(source, chunks)

    def test_chunk_file_keeps_project_relative_corpus_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file_path = root / "data" / "raw" / "sample" / "demo.py"
            file_path.parent.mkdir(parents=True)
            file_path.write_text("answer = 42\n", encoding="utf-8")

            chunks = chunk_file(
                file_path, project_root=root, max_chunk_size=40
            )

        self.assertEqual(chunks[0].file_path, "data/raw/sample/demo.py")

    def test_invalid_sizes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            chunk_markdown("text", "note.md", max_chunk_size=0)

    def test_binary_file_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file_path = root / "image.png"
            file_path.write_bytes(b"\x89PNG\r\n\x1a\n\x00")

            chunks = chunk_file(file_path, project_root=root)

        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()

"""Load .txt files and split them into paragraphs or lines."""

from __future__ import annotations

import re
from pathlib import Path

from doc_qa.models import Chunk

SPLIT_MODES = ("paragraph", "line")
# Paragraphs longer than this are cut into smaller pieces on sentence boundaries,
# so one huge paragraph does not swamp the prompt or the TF-IDF scores.
MAX_WORDS_PER_CHUNK = 150
MAX_HEADING_WORDS = 8

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def find_text_files(path: str | Path) -> tuple[Path, list[Path]]:
    """Return the base folder and the .txt files under ``path`` (a folder or a single file)."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"No such file or folder: {path}")
    if path.is_file():
        if path.suffix.lower() != ".txt":
            raise ValueError(f"Only .txt files are supported: {path}")
        return path.parent, [path]
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".txt")
    if not files:
        raise ValueError(f"No .txt files found in {path}")
    return path, files


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def is_heading(paragraph: str) -> bool:
    """A short single line without closing punctuation, such as "Travel Policy"."""
    return (
        "\n" not in paragraph
        and len(paragraph.split()) <= MAX_HEADING_WORDS
        and not paragraph.endswith((".", "!", "?", ":", ";", ","))
    )


def split_paragraphs(text: str, source: str) -> list[Chunk]:
    """Split on blank lines. Lines inside a paragraph are joined with spaces.

    Headings are skipped: on their own they match many questions but answer none.
    If a file has nothing but headings, they are kept.
    """
    paragraphs: list[tuple[int, str]] = []
    current: list[str] = []
    start = 0
    for number, line in enumerate([*text.splitlines(), ""], start=1):
        if line.strip():
            if not current:
                start = number
            current.append(line.strip())
        elif current:
            paragraphs.append((start, "\n".join(current)))
            current = []

    body = [(n, p) for n, p in paragraphs if not is_heading(p)] or paragraphs
    chunks: list[Chunk] = []
    for start, paragraph in body:
        for piece in _limit_length(" ".join(paragraph.split("\n"))):
            chunks.append(Chunk(source=source, index=len(chunks) + 1, line=start, text=piece))
    return chunks


def split_lines(text: str, source: str) -> list[Chunk]:
    """Every non-empty line becomes its own chunk."""
    chunks: list[Chunk] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            chunks.append(Chunk(source=source, index=len(chunks) + 1, line=number, text=line.strip()))
    return chunks


def _limit_length(paragraph: str, max_words: int = MAX_WORDS_PER_CHUNK) -> list[str]:
    if len(paragraph.split()) <= max_words:
        return [paragraph]
    pieces: list[str] = []
    current: list[str] = []
    words = 0
    for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
        count = len(sentence.split())
        if current and words + count > max_words:
            pieces.append(" ".join(current))
            current, words = [], 0
        current.append(sentence)
        words += count
    if current:
        pieces.append(" ".join(current))
    return pieces


def load_documents(path: str | Path, split: str = "paragraph") -> list[Chunk]:
    """Load every .txt file under ``path`` and split it into chunks."""
    if split not in SPLIT_MODES:
        raise ValueError(f"Unknown split mode '{split}'. Choose one of: {', '.join(SPLIT_MODES)}.")
    base, files = find_text_files(path)
    splitter = split_paragraphs if split == "paragraph" else split_lines
    chunks: list[Chunk] = []
    for file in files:
        chunks.extend(splitter(read_text(file), file.relative_to(base).as_posix()))
    if not chunks:
        raise ValueError(f"The .txt files in {path} are empty.")
    return chunks

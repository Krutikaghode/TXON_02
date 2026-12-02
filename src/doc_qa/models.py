from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A paragraph or line from one of the documents."""

    source: str  # file name relative to the folder that was loaded
    index: int  # 1-based position of the chunk inside its file
    line: int  # 1-based line number where the chunk starts
    text: str

    @property
    def label(self) -> str:
        return f"{self.source}:{self.line}"


@dataclass(frozen=True)
class Match:
    """A chunk that matched the question, with its relevance score."""

    chunk: Chunk
    score: float
    method: str  # "tfidf" or "keyword"


@dataclass
class Answer:
    question: str
    text: str
    found: bool
    matches: list[Match] = field(default_factory=list)
    provider: str = ""
    model: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "found": self.found,
            "provider": self.provider,
            "model": self.model,
            "sources": [
                {**asdict(m.chunk), "score": round(m.score, 4), "method": m.method} for m in self.matches
            ],
        }

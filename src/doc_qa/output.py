"""Format answers and search results for the terminal, and save them to files."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from doc_qa.models import Answer, Match

SUPPORTED_OUTPUTS = (".txt", ".md", ".json")


def _preview(text: str, width: int = 100) -> str:
    return textwrap.shorten(text, width=width, placeholder=" ...")


def format_matches(matches: list[Match], width: int = 100) -> str:
    if not matches:
        return "No matching passages.\n"
    lines = []
    for number, m in enumerate(matches, start=1):
        lines.append(f"  [{number}] {m.chunk.label}  (score {m.score:.2f}, {m.method})")
        lines.append(f"      {_preview(m.chunk.text, width)}")
    return "\n".join(lines) + "\n"


def format_answer(answer: Answer, show_context: bool = False) -> str:
    parts = ["", "ANSWER", "------", textwrap.fill(answer.text, width=100, replace_whitespace=False), ""]
    if answer.matches:
        parts += ["SOURCES", "-------"]
        if show_context:
            for number, m in enumerate(answer.matches, start=1):
                parts.append(f"  [{number}] {m.chunk.label}  (score {m.score:.2f}, {m.method})")
                parts.append(textwrap.indent(textwrap.fill(m.chunk.text, width=96), "      "))
        else:
            parts.append(format_matches(answer.matches).rstrip("\n"))
        parts.append("")
    if answer.found or answer.matches:
        parts.append(f"(provider: {answer.provider}, model: {answer.model})")
    return "\n".join(parts) + "\n"


def to_markdown(answer: Answer) -> str:
    lines = [f"## {answer.question}", "", answer.text, ""]
    if answer.matches:
        lines += ["**Sources**", ""]
        for number, m in enumerate(answer.matches, start=1):
            lines.append(f"{number}. `{m.chunk.label}` (score {m.score:.2f}): {_preview(m.chunk.text, 200)}")
        lines.append("")
    return "\n".join(lines)


def write_answers(answers: list[Answer], path: str | Path) -> Path:
    """Save answers as text, Markdown or JSON depending on the file extension."""
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_OUTPUTS:
        raise ValueError(f"Unsupported output type '{suffix}'. Use one of: {', '.join(SUPPORTED_OUTPUTS)}.")
    if suffix == ".json":
        content = json.dumps([a.to_dict() for a in answers], indent=2, ensure_ascii=False) + "\n"
    elif suffix == ".md":
        content = "\n".join(to_markdown(a) for a in answers)
    else:
        content = "\n".join(f"Q: {a.question}\n{format_answer(a)}" for a in answers)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path

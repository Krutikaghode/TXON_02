import pytest

from doc_qa.loader import is_heading, load_documents, split_lines, split_paragraphs


def test_loads_txt_files_recursively_and_skips_others(docs_dir):
    chunks = load_documents(docs_dir)
    assert {c.source for c in chunks} == {"pets.txt", "sub/parking.txt"}


def test_paragraph_split_joins_lines_and_skips_headings(docs_dir):
    chunks = [c for c in load_documents(docs_dir) if c.source == "pets.txt"]
    assert [c.text for c in chunks] == [
        "Dogs are allowed in the office on Fridays. They must stay on a lead.",
        "Cats are not allowed because of allergies.",
    ]
    assert [c.line for c in chunks] == [3, 6]
    assert [c.index for c in chunks] == [1, 2]
    assert chunks[0].label == "pets.txt:3"


def test_line_split(docs_dir):
    chunks = [c for c in load_documents(docs_dir, split="line") if c.source == "pets.txt"]
    assert [c.text for c in chunks][:3] == [
        "Pet Policy",
        "Dogs are allowed in the office on Fridays.",
        "They must stay on a lead.",
    ]
    assert [c.line for c in chunks] == [1, 3, 4, 6]


def test_single_file(docs_dir):
    chunks = load_documents(docs_dir / "sub" / "parking.txt")
    assert len(chunks) == 2
    assert chunks[0].source == "parking.txt"


def test_long_paragraph_is_cut_on_sentences():
    paragraph = " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))
    chunks = split_paragraphs(paragraph, "long.txt")
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 150 for c in chunks)
    assert " ".join(c.text for c in chunks) == paragraph


def test_file_with_only_headings_keeps_them():
    assert [c.text for c in split_paragraphs("Title\n\nSubtitle\n", "t.txt")] == ["Title", "Subtitle"]


def test_split_lines_skips_blank_lines():
    assert [c.line for c in split_lines("a\n\n  \nb\n", "x.txt")] == [1, 4]


@pytest.mark.parametrize(
    "text, expected",
    [("Remote Work Policy", True), ("Dogs are allowed.", False), ("Questions:", False)],
)
def test_is_heading(text, expected):
    assert is_heading(text) is expected


def test_latin1_file_is_read(tmp_path):
    (tmp_path / "old.txt").write_bytes("Caf\xe9 opens at eight.".encode("latin-1"))
    assert load_documents(tmp_path)[0].text == "Café opens at eight."


@pytest.mark.parametrize(
    "setup, error, match",
    [
        (lambda p: p / "missing", FileNotFoundError, "No such file"),
        (lambda p: p, ValueError, "No .txt files"),
    ],
)
def test_errors(tmp_path, setup, error, match):
    with pytest.raises(error, match=match):
        load_documents(setup(tmp_path))


def test_empty_files(tmp_path):
    (tmp_path / "empty.txt").write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_documents(tmp_path)


def test_non_txt_file(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Only .txt"):
        load_documents(path)


def test_unknown_split(docs_dir):
    with pytest.raises(ValueError, match="Unknown split mode"):
        load_documents(docs_dir, split="word")

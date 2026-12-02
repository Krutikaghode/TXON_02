"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from doc_qa import __version__
from doc_qa.loader import SPLIT_MODES, load_documents
from doc_qa.models import Answer
from doc_qa.output import SUPPORTED_OUTPUTS, format_answer, format_matches, write_answers
from doc_qa.providers import DEFAULT_PROVIDER, PROVIDERS, ProviderError, get_provider
from doc_qa.qa import answer_question
from doc_qa.retriever import DEFAULT_TOP_K, METHODS, Retriever

logger = logging.getLogger("doc_qa")

EXIT_WORDS = {"exit", "quit", "q"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docqa",
        description="Search a folder of .txt files and answer questions using only what they say.",
    )
    parser.add_argument("-d", "--docs", required=True, help="folder of .txt files, or a single .txt file")
    parser.add_argument(
        "-q",
        "--question",
        action="append",
        help="question to answer (repeat for several). Without it, asks interactively.",
    )
    parser.add_argument(
        "-s", "--search-only", action="store_true", help="only show the matching passages, no AI call"
    )
    parser.add_argument(
        "-k", "--top-k", type=int, default=DEFAULT_TOP_K, help=f"passages to use (default: {DEFAULT_TOP_K})"
    )
    parser.add_argument("--method", choices=METHODS, default="tfidf", help="search method (default: tfidf)")
    parser.add_argument(
        "--split",
        choices=SPLIT_MODES,
        default="paragraph",
        help="how to split documents (default: paragraph)",
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help=f"AI provider to use (default: {DEFAULT_PROVIDER})",
    )
    parser.add_argument("-m", "--model", help="override the provider's default model")
    parser.add_argument("-c", "--show-context", action="store_true", help="print the full matching passages")
    parser.add_argument("-o", "--output", help="save the answers to a file (.txt, .md or .json)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # --verbose only turns on this tool's own debug logs. Libraries such as httpx and
    # huggingface_hub stay at WARNING, otherwise every HTTP request is printed.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logger.setLevel(logging.DEBUG if args.verbose else logging.WARNING)
    _load_dotenv()

    try:
        if args.top_k < 1:
            raise ValueError("--top-k must be at least 1.")
        if args.output and Path(args.output).suffix.lower() not in SUPPORTED_OUTPUTS:
            raise ValueError(f"--output must end with one of: {', '.join(SUPPORTED_OUTPUTS)}")
        chunks = load_documents(args.docs, split=args.split)
        files = len({c.source for c in chunks})
        print(f"Loaded {len(chunks)} {args.split}s from {files} file(s).", file=sys.stderr)
        retriever = Retriever(chunks)

        if args.search_only:
            for question in args.question or _ask_interactively():
                print(f"\nQ: {question}")
                print(format_matches(retriever.search(question, top_k=args.top_k, method=args.method)))
            return 0

        provider = get_provider(args.provider, model=args.model)
        logger.debug("Using provider=%s model=%s", provider.name, provider.model)
        answers: list[Answer] = []
        for question in args.question or _ask_interactively():
            answer = answer_question(question, retriever, provider, top_k=args.top_k, method=args.method)
            answers.append(answer)
            print(format_answer(answer, show_context=args.show_context), end="")
    except (ValueError, FileNotFoundError, ProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    if args.output and answers:
        path = write_answers(answers, args.output)
        print(f"Saved {len(answers)} answer(s) to {path}", file=sys.stderr)
    return 0


def _ask_interactively():
    """Yield questions typed in the console (or piped in) until an empty line or 'exit'."""
    interactive = sys.stdin.isatty()
    if interactive:
        print("Ask a question about the documents. Press Enter on an empty line to quit.", file=sys.stderr)
    while True:
        try:
            line = input("\n> " if interactive else "")
        except EOFError:
            return
        question = line.strip()
        if not question:
            if interactive:
                return
            continue  # skip blank lines in piped input
        if question.lower() in EXIT_WORDS:
            return
        yield question


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional at runtime
        return
    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())

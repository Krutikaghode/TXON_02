"""Answer questions about a folder of text files, using only what the files say."""

from doc_qa.loader import load_documents
from doc_qa.models import Answer, Chunk, Match
from doc_qa.qa import answer_question
from doc_qa.retriever import Retriever

__all__ = ["Answer", "Chunk", "Match", "Retriever", "answer_question", "load_documents"]
__version__ = "0.1.0"

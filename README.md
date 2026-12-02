# TXON_02 – Text Keyword Search & Document Q&A

A small Python command line tool that answers questions about a folder of `.txt` files. It splits the files into paragraphs (or lines), finds the passages most relevant to the question with **TF-IDF** (scikit-learn) or plain **keyword matching**, and passes those passages together with the question to an AI model. The model is told to answer **only from that text** and to say so when the answer is not there.

It works with three providers:

| Provider | Flag | Key | Default model |
|---|---|---|---|
| Hugging Face Inference Providers (free monthly credit, default) | `--provider huggingface` | `HF_TOKEN` | `openai/gpt-oss-20b` |
| OpenAI | `--provider openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Local model on your machine (no token, no cost) | `--provider local` | none | `Qwen/Qwen2.5-1.5B-Instruct` |

Search on its own (`--search-only`) needs no model and no key at all.

## Example

```text
$ docqa -d examples/docs -q "What is the hotel limit in Zurich?"
Loaded 16 paragraphs from 3 file(s).

ANSWER
------
The hotel limit in Zurich is 220 euros per night [1].

SOURCES
-------
  [1] expense_policy.txt:7  (score 0.30, tfidf)
      Hotels should cost no more than 150 euros per night in most cities. In London, Paris, New York ...
  [2] product_faq.txt:7  (score 0.08, tfidf)
      Recordings are uploaded to the cloud when the cartridge is inserted into a docking station. ...

(provider: huggingface, model: openai/gpt-oss-20b)
```

When the documents don't cover the question:

```text
$ docqa -d examples/docs -q "Who is the CEO?"
Loaded 16 paragraphs from 3 file(s).

ANSWER
------
I could not find the answer in the provided documents.
```

_The exact wording and scores will vary between models and documents._

## Setup

Requires Python 3.10 or newer. CI tests 3.10 to 3.13, and it also runs on 3.15 on macOS. If `pip` later can't find a `torch` build for your Python version (local mode only), create the virtual environment with Python 3.12 instead, for example `python3.12 -m venv .venv`.

```bash
git clone https://github.com/Krutikaghode/TXON_02.git
cd TXON_02
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # the app only
# or, to also get local mode and the test tools in one go:
pip install -e ".[dev,local]"
cp .env.example .env
```

The virtual environment is only active in the terminal where you activated it. In every new terminal, `cd` into the project folder and run `source .venv/bin/activate` again before using `docqa`.

Check that the install works. This runs a search with no key and no model download:

```bash
docqa -d examples/docs -s -q "hotel Zurich"
```

### API keys

You only need a key for the provider you use. Local mode (`--provider local`) and search only (`--search-only`) need no key and no `.env` at all.

Put the key for your provider in `.env`:

- **Hugging Face:** go to <https://huggingface.co/settings/tokens>, click **Create new token**, choose **Fine-grained**, tick **Make calls to Inference Providers**, and set the token as `HF_TOKEN`. A plain **Read** token is not enough and fails with `403 Forbidden`.
- **OpenAI:** create a key at <https://platform.openai.com/api-keys> and set `OPENAI_API_KEY`.

`.env` is in `.gitignore`, so your keys stay on your machine.

### Local mode (no token)

If you don't want to use a token, or your free Hugging Face credit is used up, run a small chat model on your own computer:

```bash
pip install -e ".[local]"        # adds transformers and torch
docqa -d examples/docs -q "How many days can I work from home?" --provider local
```

- The first run downloads `Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB) into the Hugging Face cache. After that it works offline.
- If the download stops (slow or dropped connection), run the same command again: finished files are kept and it continues where it stopped. Setting `HF_TOKEN` in `.env` gives faster downloads; any token works, a Read token is enough.
- On Apple Silicon Macs it uses the GPU (`mps`) automatically. Otherwise it uses the CPU, or CUDA if you have it.
- For a smaller, faster model use `-m Qwen/Qwen2.5-0.5B-Instruct` (about 1 GB). For better answers try `-m Qwen/Qwen2.5-3B-Instruct`. You can also set `LOCAL_MODEL` in `.env`.
- Any instruction-tuned model with a chat template works. Summarization-only models such as BART or T5 do not.
- Small models follow the "answer only from the context" rule less reliably than the hosted ones. Use `--show-context` to check the passages they answered from.
- Add `-v` to see the matched passages with their scores and the model's raw reply. This shows whether an unexpected "could not find" came from the search or from the model.

## Usage

```bash
# Ask one question (Hugging Face by default)
docqa -d examples/docs -q "How many days per week can I work remotely?"

# Ask several questions at once
docqa -d examples/docs -q "What is the meal allowance?" -q "When are expenses paid?"

# Interactive: type questions one after another, empty line or "exit" to quit
docqa -d examples/docs

# Questions from a file, one per line
cat questions.txt | docqa -d examples/docs

# Keyword search only: show the matching passages, no AI call, no key needed
docqa -d examples/docs -s -q "hotel Zurich"

# Use plain keyword matching instead of TF-IDF, and split by line instead of paragraph
docqa -d examples/docs --method keyword --split line -q "warranty"

# Use more passages as context and print them in full
docqa -d examples/docs -k 5 --show-context -q "What does the company provide for home office?"

# Use OpenAI, or a local model
docqa -d examples/docs -q "How many volts does SensorHub need?" --provider openai
docqa -d examples/docs -q "How many volts does SensorHub need?" --provider local

# Pick another Hugging Face model or routing (or set HF_MODEL in .env)
docqa -d examples/docs -q "..." -m openai/gpt-oss-120b
docqa -d examples/docs -q "..." -m openai/gpt-oss-20b:cheapest

# Save the answers (format from the extension: .txt, .md or .json)
docqa -d examples/docs -q "..." -o output/answers.json
```

`-d` takes a folder (searched recursively for `.txt` files) or a single `.txt` file. If you installed the dependencies with `pip install -r requirements.txt` instead of `pip install -e .`, the `docqa` command is not available. Run it as a module from the project folder instead: `PYTHONPATH=src python -m doc_qa -d examples/docs -q "..."`.

### Options

| Option | Description |
|---|---|
| `-d, --docs PATH` | Folder of `.txt` files, or one `.txt` file (required) |
| `-q, --question TEXT` | Question to answer. Repeat for several. Without it, questions are read from the console or stdin |
| `-s, --search-only` | Only show the matching passages, without calling a model |
| `-k, --top-k N` | Number of passages to retrieve and send to the model (default 3) |
| `--method` | `tfidf` (default, falls back to keywords when nothing matches) or `keyword` |
| `--split` | `paragraph` (default) or `line` |
| `-p, --provider` | `huggingface` (default), `openai` or `local` |
| `-m, --model` | Override the model (also `HF_MODEL` / `OPENAI_MODEL` / `LOCAL_MODEL` in `.env`) |
| `-c, --show-context` | Print the full text of the passages used |
| `-o, --output PATH` | Save the answers to `.txt`, `.md` or `.json` |
| `-v, --verbose` | Show debug logging, including match scores and the model's raw reply |

## How it works

1. **Load and split** (`loader.py`): every `.txt` file is read (UTF-8, with a Latin-1 fallback) and split on blank lines into paragraphs, or into single lines with `--split line`. Short title lines such as "Travel and Expense Policy" are skipped because they match many questions but answer none. Paragraphs over 150 words are cut on sentence boundaries. Each passage keeps its file name and line number so answers can point back to it.
2. **Normalize words** (`text.py`): text is lowercased, English stop words and question words ("how", "can", "does", "need") are removed, and a small suffix stripper makes "reimbursed", "reimbursement" and "reimburse" the same word.
3. **Search** (`retriever.py`):
   - **TF-IDF** (default): scikit-learn's `TfidfVectorizer` over single words and word pairs, with sublinear term frequency. Passages are ranked by cosine similarity to the question. If no passage shares a word with the question, it falls back to keyword search.
   - **Keyword**: the share of the question's key words found in the passage, plus a small bonus for repeated hits.
4. **Prompt** (`prompts.py`): the top passages are numbered `[1]`, `[2]`, ... with their source, and sent with the question. The **system prompt** tells the model to use only that context, to cite passage numbers, and to reply with a fixed "could not find the answer" sentence when the context doesn't contain it.
5. **Answer** (`qa.py`): if search finds nothing, the tool answers "not found" right away without calling the model, which saves time and credit. Otherwise the model's reply is checked for the "not found" sentence (or a short paraphrase of it), so the result is marked as found or not found in the output and in JSON.
6. **Providers** (`providers/`): all providers share one small interface (`complete(messages) -> str`), so adding another backend means adding one class.

### Limitations

TF-IDF matches words, not meaning. "Can I work from abroad?" still finds the right paragraph here because it shares "work" with it, but a question that uses different words from the document can miss: "What voltage does SensorHub need?" does not match "runs from 9 to 32 volts". Increasing `--top-k` helps, and sentence embeddings would be the next step for semantic search.

## Project structure

```text
.
├── src/doc_qa/
│   ├── cli.py               # argument parsing and entry point
│   ├── loader.py            # read .txt files, split into paragraphs or lines
│   ├── text.py              # tokenizing, stop words, simple stemming
│   ├── retriever.py         # TF-IDF and keyword search
│   ├── prompts.py           # system and user prompts, context formatting
│   ├── qa.py                # search + model call + "not found" handling
│   ├── output.py            # terminal formatting and .txt/.md/.json output
│   ├── models.py            # Chunk, Match and Answer dataclasses
│   └── providers/           # Hugging Face, OpenAI and local model
├── tests/                   # unit tests, API calls and models mocked
├── examples/docs/           # sample policy and product documents
├── .github/workflows/ci.yml
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Development

```bash
pip install -e ".[dev]"
pytest --cov=doc_qa              # tests never call a real API or download a model
ruff check . && ruff format --check .
```

CI runs lint and tests on Python 3.10 to 3.13 for every push to `main` and every pull request.

## Hugging Face models and providers

Hugging Face does not run most models itself. Requests go through its router to an inference provider (Groq, Together, Cerebras, Fireworks and others), and a model only works if one of the providers you have enabled serves it.

- Choose which providers you allow, and their order, at <https://huggingface.co/settings/inference-providers>.
- Add a suffix to the model name to control routing: `:fastest` (default), `:cheapest`, or a provider name such as `:groq` or `:together`.
- Some models (for example the Llama family) are gated: accept the license on the model page before using them.

## Troubleshooting

The tool prints a hint under the error for the common Hugging Face problems.

| Error | Cause | Fix |
|---|---|---|
| `docqa: command not found` | The virtual environment is not active in this terminal, or the package was not installed | `cd` into the project, run `source .venv/bin/activate`, and if needed `pip install -e .` |
| `python: command not found` (macOS) | macOS only ships `python3` | Use `python3 -m venv .venv`; inside the activated venv `python` works |
| `No matching distribution found for torch` | No torch build for your Python version yet | Create the venv with Python 3.12: `python3.12 -m venv .venv` |
| `No API key for huggingface` | `HF_TOKEN` not set | Add it to `.env`, or use `--provider local` (no token) |
| `403 Forbidden ... does not have sufficient permissions to call Inference Providers` | Token is a "Read" token | Create a fine-grained token with **Make calls to Inference Providers** |
| `401 Unauthorized` | Token is wrong or revoked | Create a new token |
| `model_not_supported ...` | None of your enabled providers serve that model | Pick another model with `-m` / `HF_MODEL`, or enable more providers |
| `402 Payment Required` | Free monthly credit used up | Wait for the reset, or use `--provider local` or `--provider openai` |
| `Local mode needs extra packages` | transformers/torch not installed | `pip install -e ".[local]"` |
| `Could not download local model ...` | Download timed out or the connection dropped | Run the command again to resume, use `-m Qwen/Qwen2.5-0.5B-Instruct` (1 GB), or set `HF_TOKEN` for faster downloads |
| `... has no chat template` | Local model is not a chat model | Use an instruct model such as `Qwen/Qwen2.5-1.5B-Instruct` |
| `No .txt files found` | Wrong folder, or files have another extension | Point `-d` at a folder with `.txt` files |
| Answer is "could not find" although the info exists | The question shares no words with the passage | Rephrase with words from the document, raise `-k`, or check with `--search-only` |

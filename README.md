# Local Quill

A **privacy-first writing assistant** powered by local language models and retrieval-augmented generation (RAG).

## Overview

Local Quill gives you feedback on two kinds of writing: **formal** and **fiction**. It runs quantized LLMs of up to 9B parameters on your machine, so your text stays there.

**Key Research Finding**: With proper RAG context and prompt engineering, local models (ministral-3:8b) outperform GPT-5-nano on grammar, style, and clarity feedback metrics.

## Architecture

Local Quill uses **Query Decomposition** and **Retrieval-Augmented Generation** to get focused feedback from smaller models.

**Data Ingestion**:

<img src=".attachements/data-ingestion.png" width="400" alt="Data Ingestion Pipeline">

**Workflow**:

![SequenceDiagram](.attachements/workflow.png)


### Core Components

- **Vector Database**: ChromaDB stores embeddings of writing guides and style manuals
- **Retrieval**: Query decomposition retrieves criterion-specific context (grammar, style, clarity)
- **LLM**: Local models (Ollama) generate targeted feedback per dimension
- **Frontend**: Chainlit provides interactive interface
- **Evaluation**: G-Eval (LLM-as-judge) framework assesses feedback quality



## Prerequisites

- **Python 3.12+**
- **Ollama** (for local LLMs): [Download here](https://ollama.com)
- **UV** (Python package manager): [Installation guide](https://github.com/astral-sh/uv)
- **RAM**: 8GB minimum

## Quick Start

### 1. Install UV

**Mac/Linux**:
```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows** (PowerShell):
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone & Setup

```sh
git clone https://github.com/sky150/localQuill
cd localQuill

# Sync dependencies
uv sync

# To create a new virtual environment with Python 3.12:
uv venv --python 3.12

# Activate virtual environment
.venv\Scripts\Activate.ps1

# Initiate project
uv init
```

### 3. Download Ollama Models

All the following models were evaluated for DISPRO2.

```
# Embedding Models
ollama pull nomic-embed-text  
ollama pull embeddinggemma-2:270m
ollama pull embeddinggemma-2:740m
  # https://ollama.com/library/embeddinggemma-2
  # Comparison for Embedding Tests.
  # Larges size and the one with similar size to nomic will be checked against nomic embed text

# Main models
ollama pull granite4.2:8b
ollama pull qwen3.5:9b
ollama pull llama3.1:8b
ollama pull mistral:7b-instruct
ollama pull gemma4:e4b

# Q&A (up to 4b)
ollama pull gemma4:e2b
ollama pull phi4-mini:3.8b
ollama pull gemma3:4b
ollama pull qwen3.5:4b

# Feedback
ollama pull ministral-3:8b

# Unit Test Model
ollama pull qwen2.5:0.5b
```

Our recommendations:
```
# Embedding Models
ollama pull nomic-embed-text

# Formal: grammar and Q&A
ollama pull gemma4:e4b

# Fiction: grammar
ollama pull qwen3.5:9b

# Fiction: Q&A
ollama pull gemma3:4b

# Feedback (both styles)
ollama pull ministral-3:8b

# Autocomplete (both styles)
ollama pull gemma4:e2b
```

For LM Studio, download the same models there: `google/gemma-4-e4b`, `qwen/qwen3.5-9b`, `google/gemma-3-4b`, `mistralai/ministral-3-8b` and `google/gemma-4-e2b`.

### 4. Generate RAG Database

Initialize the vector database with writing guides:

**Mac / Linux**
```sh
COLLECTION_NAME=formal DATA_PATH=./data/styles/formal uv run -m src.vector_db.generate_chroma
COLLECTION_NAME=fiction DATA_PATH=./data/styles/fiction uv run -m src.vector_db.generate_chroma
```

**Windows**
```sh
$env:COLLECTION_NAME="formal"; $env:DATA_PATH="./data/styles/formal"; uv run -m src.vector_db.generate_chroma
$env:COLLECTION_NAME="fiction"; $env:DATA_PATH="./data/styles/fiction"; uv run -m src.vector_db.generate_chroma
```

### 5. Launch the ChainLit Interface (Task Tests)

**Mac / Linux**
```sh
uv run chainlit run src/chainlit/app.py
```

**Windows**
```sh
uv run chainlit run src/chainlit/app.py
```

Open your browser to [http://localhost:8000](http://localhost:8000) and start writing!

## Run with Docker

Runs the API, the web UI and the MLflow stack (Postgres, object storage) without installing Python or Node dependencies.

```bash
# 1. Create your .env and set the passwords
cp .env.example .env
#    edit .env: POSTGRES_PASSWORD (any value) and MINIO_SECRET (at least 8 characters)

# 2. Start everything in the background
docker compose up -d --build

# 3. Only start the frontend for writing
docker compose up -d frontend
```

Open the app at [http://127.0.0.1:8080](http://127.0.0.1:8080). If you run experiments, open MLflow at [http://127.0.0.1:5001](http://127.0.0.1:5001).

- **Needs the LLM server on your machine.** Start Ollama or LM Studio on the host first. The backend uses `OLLAMA_URL` and `LMSTUDIO_URL` from `.env`. A `localhost` or `127.0.0.1` URL is pointed at the host (`host.docker.internal`), and a network address such as `http://192.168.0.12:11434` is used as it is. The backend log prints the URLs it uses at startup.
- **First start is slow.** The backend downloads the guardrail model once into the `hf_cache` volume (a few minutes). Later starts are fast.
- **Your data persists.** Documents and the vector database are the `data/` and `chroma/` folders on your machine. The styles databases still need generating once (see step 4 above), or run it in the container: `docker compose exec -e COLLECTION_NAME=formal -e DATA_PATH=/app/data/styles/formal backend python -m src.vector_db.generate_chroma` (repeat with `fiction`).
- **Useful commands:** `docker compose logs -f backend` (follow the API log), `docker compose ps` (status), `docker compose down` (stop; data is kept).
- **Only the app, not MLflow:** `docker compose up -d --build backend frontend`.

## Common Commands

### Initialize Vector Database

```sh
# Generate formal database (default)
uv run -m src.vector_db.generate_chroma

# Generate fiction database
COLLECTION_NAME=fiction DATA_PATH=./data/styles/fiction uv run -m src.vector_db.generate_chroma
# Windows
$env:COLLECTION_NAME="fiction"; $env:DATA_PATH="./data/styles/fiction"; uv run -m src.vector_db.generate_chroma

# Reset all databases (deletes and regenerates)
uv run -m src.vector_db.generate_chroma --reset
```

**Note**: This converts files from `./data/styles/` to Markdown with MarkItDown and loads them into ChromaDB using the embedding model specified in `.env`.

### Run Tests

```sh
# Test the RAG pipeline
 uv run python tests/unit/test_rag.py

# Run all Unit Tests (Takes a while for Rag and Model Tests)
uv run pytest -v
```

### Run the API

The Vite frontend talks to a FastAPI server:

```sh
uv run uvicorn src.api.main:app --reload --port 8000
```

The Vite dev server proxies `/api` to this port . No CORS setup is needed in development.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Ollama status + Chroma collection counts |
| `GET /api/config` | Styles, model and temperature per style and task, upload limits |
| `POST /api/chat` | `{task, style, text, history}` → feedback or answer |
| `POST /api/autocomplete` | `{style, text}` → suggestion, streamed as plain text |
| `POST /api/documents?kind=userdocs\|outline` | Upload and index a document |
| `GET /api/documents` | List indexed documents |
| `DELETE /api/documents/{doc_id}` | Remove a document (optional `?delete_file=true`) |

## Configuration

Copy [.env.example](.env.example) to `.env` and adjust it for your setup.

### Models per writing style

The app picks the model and temperature from the task and the writing style (formal or fiction). `LLM_PROVIDER` selects the file:

- `ollama`: [src/models.ollama.json](src/models.ollama.json)
- `lmstudio`: [src/models.lmstudio.json](src/models.lmstudio.json)

The grammar, Q&A and feedback values are the top local models in `data/eval/results/<task>/<style>/ranking.csv`. The evaluation does not cover autocomplete. To force one value for a task in both styles, set `GRAMMAR_MODEL`, `GRAMMAR_TEMPERATURE` or the `QA_`, `FEEDBACK_` and `AUTOCOMPLETE_` equivalents in `.env`. With `LLM_PROVIDER="openai"` there is no such file, so set the models in `.env`. Restart the app after a change.

### Common Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `COLLECTION_NAME` | `formal` | Collection that `generate_chroma` builds: `formal` or `fiction` |
| `CHUNK_SIZE` | `1000` | Characters per document chunk for embeddings (1000 recommended) |
| `CHUNK_OVERLAP` | `400` | Character overlap between style-guide chunks |
| `UPLOAD_CHUNK_OVERLAP` | `0` | Character overlap for user documents and outlines (0 retrieved best, see [docs/rag-evaluation.md](docs/rag-evaluation.md)) |
| `EMBEDDING_PROVIDER` | `ollama` | `ollama` or `huggingface` |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Model for generating embeddings |
| `JUDGE_MODEL` | `llama3.1` | LLM for evaluation scoring (used by G-Eval) |
| `LLM_CONTEXT` | `4096` | Context window in tokens. Ollama takes it per request; for LM Studio, set the same value when you load the model. The eval uses it for both providers (default 16384) |
| `MAX_TEXT_LENGTH` | `2500` | Words of your text that grammar and feedback process. The app cuts longer text at a paragraph break and says so in the reply |
| `QA_MAX_CHARS` | `4000` | Characters Q&A reads from the attached files, shared across all of them |
| `AUTOCOMPLETE_DELAY_MS` | `250` | Milliseconds the editor waits after the last keystroke before it asks for a suggestion |
| `AUTOCOMPLETE_MAX_TOKENS` | `20` | Maximum tokens per suggestion |
| `AUTOCOMPLETE_MODEL` | per style | Forces one autocomplete model for both styles (`gemma4:e2b` in `models.ollama.json`) |
| `AUTOCOMPLETE_TEMPERATURE` | per style | Forces one autocomplete temperature for both styles (`0.2` in both model files) |
| `USE_GUARDRAILS` | `true` | Enable prompt injection detection (see [docs/guardrails.md](docs/guardrails.md)) |
| `OPENAI_API_KEY` | (not required) | Your OpenAI key (used for comparison) |
| `CHROMA_PATH` | `./chroma` | Path to vector database |

`LOCAL_MODEL`, `TEMPERATURE` and `TOP_K` apply to the DISPRO1 evaluation scripts in `tests/eval/`. The app ignores them.

## Evaluation & Benchmarking

### LLM model evaluation

`src/evaluation/` tests the app's models on grammar correction, Q&A and feedback, and ranks them. Follow [src/evaluation/README.md](src/evaluation/README.md) for the steps: text preparation, run order, commands, metrics, composite ranking and MLflow logging.

```sh
uv run python -m src.evaluation.run_all --prompt grammar    # or qna, feedback
uv run python -m src.evaluation.ranking_rag_norag --style formal --prompt grammar
```

### DISPRO1 evaluation suite

Local Quill uses **G-Eval**, an LLM-as-judge framework, to measure feedback quality. Three metrics are evaluated:

- **Grammar**: Accuracy and coverage of grammar error detection
- **Style**: Effectiveness of style improvement suggestions  
- **Clarity**: Success in improving text comprehension

### Run Evaluation Suite

Generate a separate evaluation database first.

**Mac / Linux**
```sh
COLLECTION_NAME=formal DATA_PATH=./data/styles/formal CHROMA_PATH=./tests/chroma_eval \
  uv run -m src.vector_db.generate_chroma
```

**Windows**
```powershell
$env:COLLECTION_NAME="formal"; $env:DATA_PATH="./data/styles/formal"; $env:CHROMA_PATH="./tests/chroma_eval"
uv run -m src.vector_db.generate_chroma
# Unset the path, or the app uses the evaluation database in this terminal
Remove-Item Env:CHROMA_PATH
```

Then run the evaluations:

```sh
# Retrieval evaluation (test embedding models)
uv run python tests/eval/run_retrieval_eval.py

# Generation evaluation (test LLM models)
uv run python tests/eval/run_generation_eval.py

# Batch LLM test
uv run python tests/eval/batch_llm_evaluation.py
```

**Note**: Full evaluation takes 1-3 hours on a 32GB system. Results are saved to `./reports/`.

### Jupyter Notebooks

Visualize and analyze evaluation results:

```sh
uv run jupyter notebook evaluation/notebooks/
```

Available notebooks:
- `visualize_report_embedding.ipynb` - Embedding model performance
- `visualize_report_llm.ipynb` - LLM generation quality
- `simple_rag.ipynb` - RAG pipeline walkthrough
- `Testing.ipynb` - Quick testing and debugging

## Troubleshooting

### "ChromaDB collection not found"
- Ensure you've run `uv run -m src.vector_db.generate_chroma` for your collection

### "Ollama models not found"
- Don't forget to run the models: `ollama list`
- Download required models: `ollama pull nomic-embed-text && ollama pull ministral-3:8b`

### Slow feedback generation
- Reduce `MAX_TEXT_LENGTH` in `.env`, so grammar and feedback process fewer words
- Reduce `QA_MAX_CHARS`, so Q&A reads less of the attached files
- Set a smaller model, for example with `FEEDBACK_MODEL`

### "Content filter blocking legitimate input"
- Check `.env` for `USE_GUARDRAILS=false` to disable temporarily
- Review regex patterns in `src/guardrails/detectors/patterns.py` and thresholds in [docs/guardrails.md](docs/guardrails.md)

### GPU/Memory issues
- Reduce `CHUNK_SIZE` in `.env` 
- Use a smaller embedding model (e.g., `all-MiniLM-L6-v2` )

## Autocomplete

_Bonus feature, not part of the presentation or the report._

The editor suggests how your sentence continues, in grey text after the caret. Press `Tab` to accept or `Esc` to dismiss. Typing or moving the caret also hides the suggestion.

- **Trigger**: you pause typing for `AUTOCOMPLETE_DELAY_MS` with the caret at the end of the text.
- **Context**: the model sees the last whole paragraphs, up to 160 words. If the last paragraph is longer, it sees the last 160 words.
- **Prompt**: the backend sends the text as a raw completion, without a chat template.
- **Length**: a suggestion ends at the first sentence end, line break or `AUTOCOMPLETE_MAX_TOKENS`. If the token limit cuts a word, the backend drops that word.
- **Providers**: Ollama and LM Studio. 

See [Configuration](#configuration) for the `AUTOCOMPLETE_*` variables and [tests/unit/test_autocomplete.py](tests/unit/test_autocomplete.py) for the exact rules.

### Test the endpoint

Use `curl.exe`, because Windows PowerShell 5.1 runs `Invoke-WebRequest` for `curl`. `-N` prints the suggestion as it streams.

```powershell
# Local backend (port 8000)
curl.exe -N -X POST http://localhost:8000/api/autocomplete -H "Content-Type: application/json" --data-binary "@tests/data/body.json"

# Docker (port 8080)
curl.exe -N -X POST http://localhost:8080/api/autocomplete -H "Content-Type: application/json" --data-binary "@tests/data/body.json"
```

| Response | Meaning |
|---|---|
| Text | Autocomplete works |
| `LLM unavailable` (503) | The backend cannot reach the model server, or the model is missing. With Docker and Ollama, enable "Expose Ollama to the network" |
| `Not Found` (404) | The running backend is older than this feature. Restart or rebuild it |

## License

This project uses public writing guides and test materials from academic institutions. Please refer to individual PDFs in `./data/styles/` for proper attribution.

## Authors
- **Natalie Sumbo Filipe**
- **Silas Schuler**

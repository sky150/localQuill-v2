# per-task model, temperature, prompt (replaces base_models_dispro1.json)

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
# LMStudio URL
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma")
UPLOAD_PATH = os.getenv("UPLOAD_PATH", "./data/uploads")
UPLOAD_MAX_MB = int(os.getenv("UPLOAD_MAX_MB", "50"))
# Overlap for user documents and outlines (Q&A). 0 retrieved best (docs/rag-evaluation.md)
UPLOAD_CHUNK_OVERLAP = int(os.getenv("UPLOAD_CHUNK_OVERLAP", "0"))
WORKSPACE_PATH = os.getenv("WORKSPACE_PATH", "./data/workspace")
DEFAULT_STYLE = "formal"
PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LMSTUDIO_URL = os.getenv("LMSTUDIO_URL", "http://127.0.0.1:1234/v1")
# Context window for the app's models. Ollama takes it per request; LM Studio fixes it when a
# model is loaded, so there it must match the load setting in LM Studio.
LLM_CONTEXT = int(os.getenv("LLM_CONTEXT") or 4096)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "NotSet")


@dataclass(frozen=True)
class TaskConfig:
    model: str
    temperature: float = 0.1
    collection: str | None = None     # Chroma collection; None = no retrieval
    top_k: int = 3
    max_tokens: int | None = None
    think: bool | None = None         # False = thinking off (Ollama); None = model default


# Defaults per task. The model and temperature here apply when models.<provider>.json has no entry:
# for test and autocomplete, and for every task with LLM_PROVIDER=openai.
TASKS: dict[str, TaskConfig] = {
    "test": TaskConfig(model="qwen2.5-coder-0.5b-instruct", temperature=0.1),   # Test purposes -> Setting for LMStudio Integration Test
    "grammar": TaskConfig(model="qwen3.5:4b", collection="style", temperature=0.1, think=False),
    "qa": TaskConfig(model="qwen3.5:4b", temperature=0.3),
    "feedback": TaskConfig(model="qwen3.5:4b", collection="style", temperature=0.3, think=False),
    "autocomplete": TaskConfig(model="gemma4:e2b", temperature=0.5, max_tokens=20),
}

def _load_style_models(provider: str) -> dict[str, dict[str, dict]]:
    """Read the best model and temperature per style and task: {style: {task: {model, temperature}}}.
    The values are the top local models in data/eval/results/<task>/<style>/ranking.csv.
    """
    path = Path(__file__).with_name(f"models.{provider}.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


STYLE_MODELS = _load_style_models(PROVIDER)

# Which Chroma collection holds the guides for each style
STYLE_COLLECTIONS = {"formal": "formal", "fiction": "fiction"}

# DEV Settings
def _env_bool(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() == "true"

VERBOSE = _env_bool("VERBOSE")
# Words of the text that grammar and feedback process. Longer text is cut at a paragraph
# break and the reply says so.
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH") or 2500)
# Characters of the attached files that Q&A reads, shared across all of them.
QA_MAX_CHARS = int(os.getenv("QA_MAX_CHARS") or 4000)
KEEP_ALIVE = os.getenv("KEEP_ALIVE", "").strip()
AUTOCOMPLETE_DELAY_MS = int(os.getenv("AUTOCOMPLETE_DELAY_MS") or 250)
LIMIT_TOKEN_NUMBER = int(os.getenv("LIMIT_TOKEN_NUMBER") or 0) or None  # None = no cap



def get_config(task: str, style: str = DEFAULT_STYLE) -> TaskConfig:
    """Return the config for a task. Later sources win: TASKS, models.<provider>.json, .env."""
    config = replace(TASKS[task], **STYLE_MODELS.get(style, {}).get(task, {}))

    if config.collection == "style":
        config = replace(config, collection=STYLE_COLLECTIONS.get(style, DEFAULT_STYLE))

    # GRAMMAR_MODEL and the like force one model for a task in both styles
    if env_model := os.getenv(f"{task.upper()}_MODEL"):
        config = replace(config, model=env_model)
    if env_temperature := os.getenv(f"{task.upper()}_TEMPERATURE"):
        config = replace(config, temperature=float(env_temperature))
    if env_max_tokens := os.getenv(f"{task.upper()}_MAX_TOKENS"):
        config = replace(config, max_tokens=int(env_max_tokens))
        
    return config
import logging
from collections.abc import AsyncIterator
import ollama
from src.config import OLLAMA_URL
from .base import Task

logger = logging.getLogger(__name__)

PREFIX_WORDS = 160                      # ~260 tokens before the cursor
SENTENCE_END = (".", "!", "?", "…")


def tail_by_paragraph(text: str, max_words: int) -> str:
    """Whole paragraphs from the END until max_words (mirror of truncate_by_paragraph)."""
    kept, count = [], 0
    for para in reversed(text.split("\n")):
        n = len(para.split())
        if kept and count + n > max_words:
            break
        if not kept and n > max_words:
            return " ".join(para.split()[-max_words:])
        kept.append(para)
        count += n
    return "\n".join(reversed(kept))


def finish(completion: str, done_reason: str | None) -> str:
    """Cut at the first sentence end; if the token cap hit, drop the half word at the end."""
    for i, ch in enumerate(completion):
        if ch in SENTENCE_END:
            return completion[: i + 1]
    if done_reason == "length" and " " in completion.strip():
        return completion.rsplit(" ", 1)[0]
    return completion


class AutocompleteTask(Task):
    name = "autocomplete"
    report_cutoff = False

    def __init__(self, model, config, style="formal", context_tokens=None):
        super().__init__(model, config, style, context_tokens)
        self.client = ollama.AsyncClient(host=OLLAMA_URL)   # raw generate, no chat template
        self.last_done_reason: str | None = None

    def build_prompt(self, text, **opts) -> str:
        # No trailing space: the model's tokens carry their own leading space (" word")
        return tail_by_paragraph(text, PREFIX_WORDS).rstrip(" ")

    async def stream(self, text: str) -> AsyncIterator[str]:
        stream = await self.client.generate(
            model=self.config.model, prompt=self.build_prompt(text),
            raw=True, stream=True, keep_alive="30m",
            options={"temperature": self.config.temperature,
                     "num_predict": self.config.max_tokens or 20,
                     "num_ctx": 1024,              # fixed: a changing num_ctx reloads the model
                     "stop": ["\n"]},            # never run into the next paragraph
        )
        async for chunk in stream:
            if chunk.done:
                self.last_done_reason = chunk.done_reason
            yield chunk.response

    def run(self, text, **opts) -> str:
        raise NotImplementedError("autocomplete streams; call stream()")
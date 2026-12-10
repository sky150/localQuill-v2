from collections.abc import AsyncIterator
from contextlib import aclosing

from src.llm.completion import Completer, CompletionChunk, CompletionRequest
from src.llm.factory import get_completer
from .base import Task

PREFIX_WORDS = 160
SENTENCE_END = (".", "!", "?", "\u2026")


def tail_by_paragraph(text: str, max_words: int) -> str:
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
    for i, ch in enumerate(completion):
        if ch in SENTENCE_END:
            return completion[: i + 1]
    if done_reason == "length" and " " in completion.strip():
        return completion.rsplit(" ", 1)[0]
    return completion


class AutocompleteTask(Task):
    name = "autocomplete"
    report_cutoff = False

    def __init__(self, model, config, style="formal", context_tokens=None,
                 completer: Completer | None = None):
        super().__init__(model, config, style, context_tokens)
        self.completer = completer or get_completer()
        self.last_done_reason: str | None = None

    def build_prompt(self, text, **opts) -> str:
        # No trailing space: the model's tokens carry their own leading space (" word").
        return tail_by_paragraph(text, PREFIX_WORDS).rstrip(" ")

    def _chunks(self, text: str) -> AsyncIterator[CompletionChunk]:
        return self.completer.stream(CompletionRequest(
            model=self.config.model, prompt=self.build_prompt(text),
            temperature=self.config.temperature, max_tokens=self.config.max_tokens or 20,
            stop=("\n",), num_ctx=1024, keep_alive="30m",
        ))

    async def stream(self, text: str) -> AsyncIterator[str]:
        async with aclosing(self._chunks(text)) as chunks:
            async for chunk in chunks:
                if chunk.done:
                    self.last_done_reason = chunk.done_reason
                yield chunk.text

    async def suggest(self, text: str) -> AsyncIterator[str]:
        """finish() while streaming: holds back the last word until the model ends it."""
        pending = ""
        async with aclosing(self._chunks(text)) as chunks:
            async for chunk in chunks:
                pending += chunk.text
                for i, ch in enumerate(pending):
                    if ch in SENTENCE_END:
                        yield pending[: i + 1]
                        return
                head, sep, tail = pending.rpartition(" ")
                if head:
                    yield head
                pending = sep + tail
                if chunk.done and chunk.done_reason != "length" and pending:
                    yield pending

    def run(self, text, **opts) -> str:
        raise NotImplementedError("autocomplete streams; call stream() or suggest()")

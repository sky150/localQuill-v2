"""Raw text completion (no chat template) per provider, for autocomplete."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass

import httpx
import ollama
from openai import APIError, AsyncOpenAI


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    prompt: str
    temperature: float
    max_tokens: int
    stop: tuple[str, ...] = ()
    num_ctx: int | None = None        # Ollama only; LM Studio fixes the context at model load
    keep_alive: str | None = None     # Ollama only


@dataclass(frozen=True)
class CompletionChunk:
    text: str
    done: bool = False
    done_reason: str | None = None    # "stop" or "length" on both providers


class CompletionUnavailable(RuntimeError):
    """The model server is unreachable or rejected the request, e.g. because the model is missing."""


class Completer(ABC):
    """stream() raises CompletionUnavailable, so callers never handle a provider's own errors."""

    @abstractmethod
    def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]: ...


class OllamaCompleter(Completer):
    def __init__(self, url: str):
        self.client = ollama.AsyncClient(host=url)

    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        options = {"temperature": request.temperature, "num_predict": request.max_tokens,
                   "stop": list(request.stop)}
        if request.num_ctx:
            options["num_ctx"] = request.num_ctx
        try:
            chunks = await self.client.generate(
                model=request.model, prompt=request.prompt, raw=True, stream=True,
                keep_alive=request.keep_alive, options=options,
            )
            # Closing the stream early is what stops generation on the server.
            async with aclosing(chunks):
                async for chunk in chunks:
                    yield CompletionChunk(chunk.response, bool(chunk.done), chunk.done_reason)
        except (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout,
                ollama.ResponseError) as e:
            raise CompletionUnavailable(f"Ollama: {e}") from e


class OpenAICompatibleCompleter(Completer):
    """LM Studio through /v1/completions, which applies no chat template."""

    def __init__(self, base_url: str, api_key: str):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        try:
            stream = await self.client.completions.create(
                model=request.model, prompt=request.prompt, temperature=request.temperature,
                max_tokens=request.max_tokens, stop=list(request.stop) or None, stream=True,
            )
            async with stream:
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    yield CompletionChunk(choice.text, choice.finish_reason is not None,
                                          choice.finish_reason)
        except APIError as e:
            raise CompletionUnavailable(f"LM Studio: {e}") from e

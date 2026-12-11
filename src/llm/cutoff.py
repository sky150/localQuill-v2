"""Detect a reply that the context window or the output token cap cut short.

Ollama hides both context cases from the reply (measured on Ollama 0.33.2 with qwen2.5:0.5b):

- A prompt longer than num_ctx gets trimmed to num_ctx/2 + 2 tokens with no error, and
  done_reason stays "stop" (939 tokens at num_ctx 512 came back as 258). Only the token count
  shows it: prose runs at 4 to 5 characters per token, and a trimmed prompt at 9 or more. Ollama's
  truncate=false would raise an error instead, but langchain-ollama cannot send that field.
- A reply that fills num_ctx either stops with done_reason "length" or, with context shift on
  (Ollama's default), keeps generating after dropping the start of the prompt. Then prompt plus
  reply tokens exceed num_ctx.

OpenAI-compatible servers (LM Studio, OpenAI) report finish_reason "length" when the cap hits.
The evaluation reads the same metadata itself (src/evaluation/generation.py).
"""

from dataclasses import dataclass
from typing import Any

# Above this ratio, the model saw less of the prompt than was sent (see module docstring).
TRIMMED_CHARS_PER_TOKEN = 7.0
# Ollama keeps num_ctx/2 + 2 tokens of a trimmed prompt; the slack covers other servers' rounding.
TRIM_SLACK_TOKENS = 8


@dataclass(frozen=True)
class ReplyStats:
    prompt_chars: int
    input_tokens: int | None
    output_tokens: int | None
    stop_reason: str | None


@dataclass(frozen=True)
class CutoffDecision:
    prompt_trimmed: bool = False
    context_full: bool = False
    token_limit: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def cut(self) -> bool:
        return bool(self.warnings)


def reply_stats(message: Any, prompt: str) -> ReplyStats:
    """Token counts and stop reason from a LangChain AIMessage. A plain string (test fakes)
    carries no metadata, so every field but prompt_chars is None."""
    meta = getattr(message, "response_metadata", None) or {}
    usage = getattr(message, "usage_metadata", None) or {}
    return ReplyStats(
        prompt_chars=len(prompt),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        stop_reason=meta.get("done_reason") or meta.get("finish_reason"),
    )


class CutoffPolicy:
    """Decides whether a reply is incomplete because of the context window or the token cap.

    context_tokens is the window the server runs with (LLM_CONTEXT for Ollama and LM Studio).
    None means unknown (OpenAI), so only the stop reason counts.
    """

    def __init__(self, context_tokens: int | None):
        self.context_tokens = context_tokens

    def decide(self, stats: ReplyStats) -> CutoffDecision:
        ctx = self.context_tokens
        n_in, n_out = stats.input_tokens, stats.output_tokens

        prompt_trimmed = bool(
            ctx and n_in
            and n_in <= ctx // 2 + TRIM_SLACK_TOKENS
            and stats.prompt_chars / n_in > TRIMMED_CHARS_PER_TOKEN
        )
        context_full = bool(ctx and n_in and n_out is not None and n_in + n_out >= ctx)
        token_limit = stats.stop_reason == "length" and not context_full

        warnings = []
        if prompt_trimmed:
            warnings.append(
                f"Warning: the input did not fit the context window of {ctx} tokens. The model "
                f"saw only {n_in} tokens of the prompt, so part of the text was not processed. "
                f"Send less text (lower MAX_TEXT_LENGTH or QA_MAX_CHARS) or raise LLM_CONTEXT."
            )
        if context_full:
            warnings.append(
                f"Warning: the reply was cut off because the context window of {ctx} tokens was "
                f"full ({n_in} prompt + {n_out} reply tokens). Send less text or raise LLM_CONTEXT."
            )
        if token_limit:
            warnings.append(
                "Warning: the reply was cut off at the output token limit "
                "(LIMIT_TOKEN_NUMBER or the task's max_tokens)."
            )
        return CutoffDecision(prompt_trimmed, context_full, token_limit, tuple(warnings))

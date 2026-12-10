"""Autocomplete rules (src/tasks/autocomplete.py).

The editor asks for a suggestion when typing pauses with the caret at the end of the text.
The task then:
1. Sends the end of the text as whole paragraphs (one line each), counted back from the end
   up to PREFIX_WORDS words, so the prompt starts at the start of a paragraph.
2. Cuts a single paragraph longer than PREFIX_WORDS to its last PREFIX_WORDS words, so the
   prompt may start mid-sentence.
3. Ends a suggestion at the first sentence end. If the token cap stops the model first, the
   unfinished last word is dropped.
4. Strips trailing spaces from the prompt, so the continuation brings its own leading space,
   and stops the model at a line break, so a suggestion never opens a new paragraph.

The story text is a made-up example. A fake completer replays fixed chunks; no model runs.
"""

import asyncio

from langchain_core.runnables import RunnableLambda

from src import config
from src.config import TaskConfig
from src.llm.completion import CompletionChunk, Completer
from src.tasks.autocomplete import PREFIX_WORDS, AutocompleteTask, finish, tail_by_paragraph

PARAGRAPHS = [
    "Mira reached the harbour of Saltmere an hour before dawn. Fishing boats knocked against "
    "the pier, and the smell of tar and wet rope hung over the water. She pulled her hood "
    "lower, counted the coins in her purse twice, and walked toward the only lamp still "
    "burning on the quay.",
    "The lamp belonged to a ferryman named Oskar, who sat on an upturned crate mending a net "
    "with fingers stiff from the cold. He did not look up when she stopped in front of him. "
    "He only asked where she wanted to go and how much she would pay for his silence.",
    "She named the island of Vael, and his hands went still. Nobody sailed to Vael in winter, "
    "he said, not since the lighthouse keeper vanished and the beacon went dark. The currents "
    "there pulled boats onto the rocks, and the rocks kept what they caught.",
    "Mira set the purse on the crate between them. Oskar weighed it in his palm, sighed, and "
    "stood. The tide would turn within the hour, he told her, and they would leave with it.",
]
STORY = "\n".join(PARAGRAPHS)


class ReplayCompleter(Completer):
    """Yields the given pieces as one reply and records the request and an early close."""

    def __init__(self, pieces, done_reason="stop"):
        self.pieces = pieces
        self.done_reason = done_reason
        self.request = None
        self.closed_early = False

    async def stream(self, request):
        self.request = request
        finished = False
        try:
            for i, piece in enumerate(self.pieces):
                last = i == len(self.pieces) - 1
                yield CompletionChunk(piece, last, self.done_reason if last else None)
            finished = True
        finally:
            self.closed_early = not finished


def make(completer, max_tokens=20):
    return AutocompleteTask(
        model=RunnableLambda(lambda prompt: prompt),
        config=TaskConfig(model="fake", temperature=0.2, max_tokens=max_tokens),
        completer=completer,
    )


def suggest(task, text):
    async def join():
        return "".join([piece async for piece in task.suggest(text)])
    return asyncio.run(join())


# Rule 1: whole paragraphs from the end

def test_prompt_starts_at_a_paragraph_start():
    kept = PARAGRAPHS[1:]
    assert len(" ".join(kept).split()) <= PREFIX_WORDS < len(STORY.split())  # the setup

    prompt = make(ReplayCompleter([""])).build_prompt(STORY)

    assert prompt == "\n".join(kept)


def test_blank_lines_between_paragraphs_survive():
    text = "First line.\n\nSecond line."
    assert tail_by_paragraph(text, PREFIX_WORDS) == text


# Rule 2: one long paragraph

def test_single_long_paragraph_keeps_its_last_words():
    words = " ".join(PARAGRAPHS).split()

    prompt = make(ReplayCompleter([""])).build_prompt(" ".join(PARAGRAPHS))

    assert prompt.split() == words[-PREFIX_WORDS:]
    assert not prompt.startswith(PARAGRAPHS[0][:20])


# Rule 3: end at the first sentence end, drop a cut-off word

def test_suggestion_ends_at_the_first_sentence_end_and_stops_the_model():
    completer = ReplayCompleter([" swung", " open without", " a sound.", " Behind it", " stood"])

    result = suggest(make(completer), "Oskar pushed the cabin door, and it")

    assert result == " swung open without a sound."
    assert completer.closed_early


def test_token_cap_drops_the_unfinished_last_word():
    completer = ReplayCompleter([" swung", " open onto", " a narrow sta"], done_reason="length")

    assert suggest(make(completer), "Oskar pushed the cabin door, and it") == " swung open onto a narrow"


def test_model_stop_keeps_the_last_word():
    completer = ReplayCompleter([" swung", " open"], done_reason="stop")

    assert suggest(make(completer), "Oskar pushed the cabin door, and it") == " swung open"


def test_finish_matches_the_streamed_rules():
    cases = [
        (" swung open. Behind it", "stop", " swung open."),
        (" swung open onto a narrow sta", "length", " swung open onto a narrow"),
        (" swung open", "stop", " swung open"),
        (" swung", "length", " swung"),
    ]
    for completion, reason, expected in cases:
        assert finish(completion, reason) == expected, completion


# Rule 4: after a full stop: no trailing space, same line only

def test_prompt_after_a_full_stop_has_no_trailing_space_and_stops_at_a_line_break():
    completer = ReplayCompleter([" The", " tide turned", " at last.", " They"])
    task = make(completer)

    result = suggest(task, STORY + " ")

    assert completer.request.prompt.endswith("leave with it.")
    assert completer.request.stop == ("\n",)
    assert result == " The tide turned at last."


def test_model_that_wants_a_new_paragraph_gives_no_suggestion():
    # The server stops at the line break before any text, so the reply is empty.
    assert suggest(make(ReplayCompleter([""])), STORY) == ""


# Settings

def test_max_tokens_comes_from_the_task_config():
    completer = ReplayCompleter([" word"])
    suggest(make(completer, max_tokens=35), STORY)
    assert completer.request.max_tokens == 35


def test_autocomplete_max_tokens_env_overrides_the_default(monkeypatch):
    monkeypatch.setenv("AUTOCOMPLETE_MAX_TOKENS", "35")
    assert config.get_config("autocomplete", "fiction").max_tokens == 35

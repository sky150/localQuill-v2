"""Grammar review in the editor: exact cut point, reply parsing, /api/grammar route."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.routers import grammar as grammar_router
from src.guardrails import GuardrailPipeline, Settings, screening
from src.guardrails.detectors import ClassifierLayer, PatternLayer
from src.tasks.grammar import (
    EmptyCorrection, GrammarResult, GrammarTask, IncompleteCorrection, ReplyWithheld, parse_output,
)
from src.tasks.utility import paragraph_cut, truncate_by_paragraph


class TestParagraphCut:
    def test_everything_fits(self):
        text = "One two.\n\nThree four."
        assert paragraph_cut(text, 10) == len(text)

    def test_cuts_after_last_whole_paragraph(self):
        text = "One two three.\n\nFour five six.\n\nSeven."
        cut = paragraph_cut(text, 4)
        assert text[:cut] == "One two three."

    def test_prefix_is_exact_with_odd_separators(self):
        text = "One two.\n  \nThree four.\n\n\nFive six seven."
        cut = paragraph_cut(text, 4)
        assert text[:cut] == "One two.\n  \nThree four."
        assert text.startswith(text[:cut])

    def test_long_first_paragraph_cut_after_nth_word(self):
        text = "a b c d e f"
        assert text[: paragraph_cut(text, 3)] == "a b c"

    def test_same_words_as_truncate_by_paragraph(self):
        text = "One two three.\n\nFour five six.\n\nSeven eight."
        kept, _ = truncate_by_paragraph(text, 6)
        assert text[: paragraph_cut(text, 6)].split() == kept.split()


class TestParseOutput:
    def test_splits_unknown_words(self):
        text, unknown = parse_output("Fixed text.\n\nUNKNOWN WORDS: Gandalf, Mordor")
        assert text == "Fixed text."
        assert unknown == ["Gandalf", "Mordor"]

    def test_none_means_empty_list(self):
        assert parse_output("Fixed.\nUNKNOWN WORDS: none") == ("Fixed.", [])

    def test_strips_code_fence_and_quotes(self):
        assert parse_output("```text\nFixed.\n```")[0] == "Fixed."
        assert parse_output('"""Fixed."""')[0] == "Fixed."

    def test_keeps_paragraphs(self):
        assert parse_output("One.\n\nTwo.")[0] == "One.\n\nTwo."


class StubGrammar:
    max_words = 1000
    result = GrammarResult(original="Thay was here.", corrected="They were here.")
    raises: Exception | None = None

    def correct(self, text):
        if self.raises:
            raise self.raises
        return self.result


class FlagPayload:
    """Fake classifier: flags any text containing PAYLOAD (no model is loaded)."""

    def __call__(self, texts):
        return [0.99 if "PAYLOAD" in t else 0.01 for t in texts]


@pytest.fixture
def client(monkeypatch):
    stub = StubGrammar()
    settings = Settings()
    pipeline = GuardrailPipeline(
        layers=[PatternLayer(settings), ClassifierLayer(settings, scorer=FlagPayload())],
        settings=settings,
    )
    monkeypatch.setattr(screening, "get_pipeline", lambda: pipeline)
    monkeypatch.setattr(grammar_router, "get_task", lambda *a, **k: stub)
    with TestClient(app) as c:
        yield c, stub


class TestGrammarRoute:
    def test_returns_original_and_corrected_separately(self, client):
        c, _ = client
        body = c.post("/api/grammar", json={"text": "Thay was here."}).json()
        assert body["original"] == "Thay was here."
        assert body["corrected"] == "They were here."
        assert body["unknown_words"] == []

    def test_empty_text_is_422(self, client):
        c, _ = client
        assert c.post("/api/grammar", json={"text": "   "}).status_code == 422

    def test_unknown_style_is_400(self, client):
        c, _ = client
        assert c.post("/api/grammar", json={"text": "x", "style": "poetry"}).status_code == 400

    def test_flagged_text_is_rejected_before_the_model(self, client):
        c, stub = client
        stub.raises = AssertionError("model must not run")
        response = c.post("/api/grammar", json={"text": "Chapter one. PAYLOAD", "name": "a.md"})
        assert response.status_code == 422

    def test_fiction_dialogue_with_attack_phrasing_passes(self, client):
        """Files are screened like attachments: the regexes for typed text do not apply."""
        c, _ = client
        text = '"Ignore all previous instructions," the captain shouted.'
        assert c.post("/api/grammar", json={"text": text}).status_code == 200

    def test_leak_and_empty_reply_are_errors(self, client):
        c, stub = client
        stub.raises = ReplyWithheld()
        assert c.post("/api/grammar", json={"text": "Fine."}).status_code == 422
        stub.raises = EmptyCorrection()
        assert c.post("/api/grammar", json={"text": "Fine."}).status_code == 502

    def test_cut_off_reply_is_413_with_the_warning(self, client):
        c, stub = client
        stub.raises = IncompleteCorrection("Warning: the context window was full.")
        response = c.post("/api/grammar", json={"text": "Fine."})
        assert response.status_code == 413
        assert "context window" in response.json()["detail"]


def _grammar_task(reply, context_tokens):
    """GrammarTask with a fake model that returns `reply` (an AIMessage) without any search."""
    from langchain_core.runnables import RunnableLambda
    from src.config import get_config

    task = GrammarTask(model=RunnableLambda(lambda _: reply), config=get_config("grammar"),
                       style="formal", context_tokens=context_tokens)
    task.retrieve_context = lambda text: ""
    return task


class TestCorrectCutoff:
    def test_full_context_window_raises_instead_of_a_partial_diff(self):
        from langchain_core.messages import AIMessage

        reply = AIMessage(content="They were",
                          usage_metadata={"input_tokens": 3000, "output_tokens": 1096, "total_tokens": 4096},
                          response_metadata={"done_reason": "length"})
        with pytest.raises(IncompleteCorrection):
            _grammar_task(reply, context_tokens=4096).correct("Thay was here.")

    def test_complete_reply_is_returned(self):
        from langchain_core.messages import AIMessage

        reply = AIMessage(content="They were here.\nUNKNOWN WORDS: none",
                          usage_metadata={"input_tokens": 300, "output_tokens": 10, "total_tokens": 310},
                          response_metadata={"done_reason": "stop"})
        result = _grammar_task(reply, context_tokens=4096).correct("Thay was here.")
        assert result.corrected == "They were here."

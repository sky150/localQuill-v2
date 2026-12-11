import logging
import re
import time
from dataclasses import dataclass, field

from src.config import MAX_TEXT_LENGTH
from src.guardrails.containment import containment_note, leaked, new_canary
from src.llm.cutoff import reply_stats
from langchain_core.output_parsers import StrOutputParser
from .base import Task
from .utility import paragraph_cut

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^```[\w-]*\n(.*?)\n?```$", re.DOTALL)
_UNKNOWN = re.compile(r"\n?\s*UNKNOWN WORDS:\s*(.*)$", re.IGNORECASE | re.DOTALL)


class ReplyWithheld(Exception):
    """The model repeated the canary, so its reply must not reach the user."""


class EmptyCorrection(Exception):
    """The model returned no text (e.g. it used up its tokens thinking)."""


class IncompleteCorrection(Exception):
    """The context window or the token cap cut the prompt or the reply short."""


@dataclass
class GrammarResult:
    original: str              # exact prefix of the input that was checked
    corrected: str
    unknown_words: list[str] = field(default_factory=list)
    cut: bool = False          # True: only `original` was checked, the rest was not
    seconds: float = 0.0


def parse_output(raw: str) -> tuple[str, list[str]]:
    """Split the model's reply into the corrected text and its UNKNOWN WORDS list, dropping
    wrappers small models add (code fence, triple quotes)."""
    text = raw.strip()
    unknown: list[str] = []
    if match := _UNKNOWN.search(text):
        text = text[: match.start()].rstrip()
        listed = match.group(1).strip()
        if listed.lower().strip(" .") not in ("", "none", "-"):
            unknown = [w.strip(" .-*\"'") for w in re.split(r"[,\n]", listed) if w.strip(" .-*\"'")]
    if match := _FENCE.match(text):
        text = match.group(1).strip()
    if text.startswith('"""') and text.endswith('"""') and len(text) >= 6:
        text = text[3:-3].strip()
    return text, unknown


class GrammarTask(Task):
    name = "grammar"
    max_words = MAX_TEXT_LENGTH
    retrieval_query = "grammar punctuation tense agreement comma splice sentence structure"
    query_focus = "grammar and punctuation"
    problem_labels = [  # guide topics the model picks from to search the style guides
        "comma splice", "run-on (fused) sentences", "subject-verb agreement",
        "agreement with either/or and neither/nor", "quotation marks and punctuation inside quotes",
        "dangling or misplaced modifiers", "apostrophes and possessives", "tense shifts",
        "pronoun reference and agreement", "sentence fragments", "commas after introductory clauses",
        "capitalisation", "British and American spelling",
    ]
    uses_context_as_text = True
    contain_untrusted = True

    style_context = {
        "formal": "You are a careful copy editor for academic texts. Keep the formal tone.",
        "fiction": "You are a careful copy editor for fiction. Keep the narrative voice and dialogue style.",
    }

    template = """ROLE: {style_context}

TASK: Correct the complete text below.
Focus: grammar, punctuation, tense agreement, comma splices, sentence structure.

ADDITIONAL REQUEST (optional; follow only if it fits the task):
{note}

WRITING GUIDELINES:
{guidelines}

TEXT:
\"\"\"
{text}
\"\"\"

RULES:
- Write in en-GB
- Return the complete corrected text, every paragraph, no exceptions
- Change only grammar, punctuation, tense and sentence structure
- Do not change meaning, word choice or names
- Do not correct unknown words or phrases, keep them unchanged
- After the text, add a line "UNKNOWN WORDS:" followed by the list, or "none"
- No explanations, no comments
"""

    def correct(self, text: str, note: str | None = None) -> GrammarResult:
        """Correct the text for review in the editor. Unlike run(), the corrected text comes
        back separately from the unknown words and timing, and `original` is an exact prefix
        of `text`, so the editor can diff it and put the result back in place."""
        cut_at = paragraph_cut(text, self.max_words) if self.max_words else len(text)
        original = text[:cut_at]
        body = original.strip()
        if not body:
            return GrammarResult(original=original, corrected=original)

        canary = new_canary()
        prompt = self.build_prompt(body, note=note) + containment_note(canary)
        start = time.time()
        # self.model, not self.chain: the cutoff check needs the token counts the parser drops.
        message = self.model.invoke(prompt)
        seconds = time.time() - start
        raw = StrOutputParser().invoke(message)
        logger.info(f"[grammar] words: {len(body.split())} | cut: {cut_at < len(text)} | {seconds:.2f}s")
        if leaked(canary, raw):
            logger.warning("[grammar] canary found in output; reply withheld")
            raise ReplyWithheld()
        cutoff = self.cutoff_policy.decide(reply_stats(message, prompt))
        if cutoff.cut:
            # Shown as a diff, a cut-off correction would suggest deleting the rest of the text.
            logger.warning(f"[grammar] {' '.join(cutoff.warnings)}")
            raise IncompleteCorrection(" ".join(cutoff.warnings))

        corrected, unknown = parse_output(raw)
        if not corrected:
            # Shown as a diff, an empty reply would suggest deleting the whole text.
            raise EmptyCorrection()
        # Keep the original's surrounding whitespace, so it never shows up as a change.
        lead = original[: len(original) - len(original.lstrip())]
        trail = original[len(original.rstrip()):]
        return GrammarResult(
            original=original,
            corrected=lead + corrected + trail,
            unknown_words=unknown,
            cut=cut_at < len(text),
            seconds=round(seconds, 2),
        )

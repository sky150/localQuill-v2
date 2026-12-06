from src.config import MAX_TEXT_LENGTH
from .base import Task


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

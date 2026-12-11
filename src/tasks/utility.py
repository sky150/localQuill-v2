import re
import os
import logging
from src.embedding import embeddings
from langchain_chroma import Chroma

logger = logging.getLogger(__name__)

def truncate_by_paragraph(text: str, max_words: int) -> tuple[str, bool]:
    """Keep whole paragraphs until max_words is reached. Returns (text, was_cut)."""
    kept, count = [], 0
    for para in text.split("\n\n"):
        n = len(para.split())
        if kept and count + n > max_words:
            return "\n\n".join(kept), True
        if not kept and n > max_words:
            return " ".join(para.split()[:max_words]), True
        kept.append(para)
        count += n
    return "\n\n".join(kept), False

def paragraph_cut(text: str, max_words: int) -> int:
    """Index in `text` where whole paragraphs reach max_words (len(text) if all fit).

    Same rule as truncate_by_paragraph, but text[:index] is an exact prefix of the input,
    so a correction of that part can be put back in its place (grammar review in the editor).
    A first paragraph longer than max_words is cut after its max_words-th word.
    """
    count, start = 0, 0   # start: end of the last kept paragraph
    breaks = [m.start() for m in re.finditer(r"\n[ \t]*\n", text)] + [len(text)]
    for end in breaks:
        words = list(re.finditer(r"\S+", text[start:end]))
        if count + len(words) > max_words:
            if count == 0:
                return start + words[max_words - 1].end()
            return start
        count += len(words)
        start = end
    return len(text)


def clip(text: str, max_chars: int) -> str:
    """Cut at a word boundary. Chunks arrive best-first, so the weakest chunk is cut first."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def clip_attachments(attachments: list[dict], max_chars: int) -> tuple[list[dict], bool]:
    """Clip the attachments' contents to max_chars in total, in order; files past the budget
    are dropped. Returns (attachments, was_cut)."""
    kept, budget, was_cut = [], max_chars, False
    for item in attachments:
        content = item.get("content") or ""
        if budget <= 0:
            was_cut = was_cut or bool(content.strip())
            continue
        clipped = clip(content, budget)
        was_cut = was_cut or clipped != content
        kept.append({**item, "content": clipped})
        budget -= len(clipped)
    return kept, was_cut


def format_attachments(attachments) -> str:
    """Join attached files into one labelled block for prompts."""
    parts = []
    for item in attachments or []:
        content = (item.get("content") or "").strip()
        if not content:
            continue
        name = item.get("name") or item.get("path") or "file"
        parts.append(f"[{name}]\n{content}")
    return "\n\n---\n\n".join(parts)


# Methods moved form old model_query.py
def text_normalization(user_text: str):
    """Normalize text by fixing hyphenated line breaks, normalizing line endings, and collapsing spaces with Regex."""
    # Fix hyphenated line breaks
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", user_text)
    # Replace single newlines with spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # Normalize multiple paragraph breaks
    text = re.sub(r"\n{2,}", "\n\n", text)
    # Collapse multiple spaces
    text = re.sub(r"[ ]{2,}", " ", text)

    return text.strip()

def get_db(chroma_path: str, collection_name: str):
    """Initialize and return the ChromaDB collection for the specified style."""
    if not os.path.exists(chroma_path):
        raise FileNotFoundError(f"ChromaDB not found at '{chroma_path}'. ")

    embedding_function = embeddings.get_embedding_function(logger)
    db = Chroma(
        persist_directory=chroma_path,
        embedding_function=embedding_function,
        collection_name=collection_name,
    )

    count = db.get()  # if exists but empty
    if len(count["ids"]) == 0:
        raise ValueError(
            "ChromaDB is empty. " "Run generate_chroma.py first to populate it."
        )

    return db

def similarity_search_eval(db, query: str, top_k: int = 5):
    """
    Plain similarity search for retrieval evaluation.
    Just tests if the embedding model retrieves the right chunks.
    """
    results = db.similarity_search_with_score(query, k=top_k)

    logger.info(f"++ Eval similarity search ++")
    for doc, score in results:
        logger.info(f"Score: {score:.3f} | Source: {doc.metadata.get('source', '?')}")

    return results  # list of (doc, score)

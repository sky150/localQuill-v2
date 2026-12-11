"""Grammar check for the editor: returns the corrected text for an accept/reject review."""

import asyncio
import logging
from dataclasses import asdict

import httpx
from fastapi import APIRouter, HTTPException
from ollama import ResponseError

from src.api.schemas import GrammarRequest, GrammarResponse
from src.config import STYLE_COLLECTIONS
from src.guardrails import screen_attachments
from src.guardrails.containment import LEAK_MESSAGE
from src.guardrails.notices import collect_notices
from src.tasks import get_task
from src.tasks.grammar import EmptyCorrection, IncompleteCorrection, ReplyWithheld
from src.tasks.utility import paragraph_cut

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/grammar", tags=["grammar"])


@router.post("", response_model=GrammarResponse)
async def check_grammar(request: GrammarRequest):
    if request.style not in STYLE_COLLECTIONS:
        raise HTTPException(status_code=400, detail=f"Unknown style '{request.style}'.")
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="There is no text to check.")

    task = get_task("grammar", style=request.style)

    # The text is the user's own file, so it is screened like an attached file (fiction
    # dialogue must pass), and only the part the model will actually see.
    max_words = getattr(task, "max_words", None)
    checked = request.text[: paragraph_cut(request.text, max_words)] if max_words else request.text
    with collect_notices() as notices:
        kept = await asyncio.to_thread(
            screen_attachments, [{"name": request.name or "text", "content": checked}]
        )
    if not kept:
        reasons = " ".join(n["message"] for n in notices) or "The text was flagged by the safety check."
        raise HTTPException(status_code=422, detail=reasons)

    try:
        result = await asyncio.to_thread(task.correct, request.text)
    except ReplyWithheld as e:
        raise HTTPException(status_code=422, detail=LEAK_MESSAGE) from e
    except IncompleteCorrection as e:
        raise HTTPException(status_code=413, detail=str(e)) from e
    except EmptyCorrection as e:
        raise HTTPException(
            status_code=502, detail="The model returned no correction. Please try again."
        ) from e
    except (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout, ResponseError) as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {e}") from e

    return GrammarResponse(**asdict(result))

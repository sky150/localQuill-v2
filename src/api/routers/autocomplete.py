import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from ollama import ResponseError

from src.api.schemas import AutocompleteRequest
from src.config import STYLE_COLLECTIONS
from src.tasks import get_task

router = APIRouter(prefix="/api/autocomplete", tags=["autocomplete"])


@router.post("")
async def autocomplete(request: AutocompleteRequest):
    if request.style not in STYLE_COLLECTIONS:
        raise HTTPException(status_code=400, detail=f"Unknown style '{request.style}'.")
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text is empty.")

    tokens = get_task("autocomplete", style=request.style).suggest(request.text)
    # Once streaming starts the status is 200, so connection errors must surface before it.
    try:
        first = await anext(tokens, "")
    except (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout, ResponseError) as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {e}") from e

    async def body():
        yield first
        async for piece in tokens:
            yield piece

    # Stops nginx from buffering the stream.
    return StreamingResponse(body(), media_type="text/plain; charset=utf-8",
                             headers={"X-Accel-Buffering": "no"})
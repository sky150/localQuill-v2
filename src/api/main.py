import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

<<<<<<< HEAD
from src.api.routers import chat, documents, files, meta, autocomplete
=======
from src.api.routers import chat, documents, files, grammar, meta
>>>>>>> main
from src.config import VERBOSE

# Uvicorn sets up only its own loggers, so without this the app's logger.info lines are dropped.
# Third-party loggers (httpx logs every request) stay at WARNING; VERBOSE raises only src.*.
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("src").setLevel(logging.INFO if VERBOSE else logging.WARNING)

app = FastAPI(title="Local Quill API", version="0.1.0")

app.include_router(meta.router)
app.include_router(chat.router)
app.include_router(grammar.router)
app.include_router(documents.router)
app.include_router(files.router)
app.include_router(autocomplete.router)

_origins = [
    origin.strip()
    for origin in os.getenv("API_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

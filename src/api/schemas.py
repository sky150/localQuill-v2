from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    task: str
    style: str = "formal"
    text: str
    history: list[ChatMessage] = Field(default_factory=list)
    context_paths: list[str] = Field(default_factory=list)

class AutocompleteRequest(BaseModel):
    style: str = "formal"
    text: str

class Notice(BaseModel):
    """Something the guardrails left out or flagged, shown to the user."""

    source: str            # user_text | attachment | retrieved | history | upload
    name: str | None = None
    message: str


class ChatResponse(BaseModel):
    task: str
    style: str
    result: str
    notices: list[Notice] = Field(default_factory=list)


class GrammarRequest(BaseModel):
    text: str
    style: str = "formal"
    name: str | None = None        # file name, for guardrail notices


class GrammarResponse(BaseModel):
    """`original` is an exact prefix of the request text; the editor diffs it against
    `corrected` and keeps everything after it unchanged."""

    original: str
    corrected: str
    unknown_words: list[str] = Field(default_factory=list)
    cut: bool = False
    seconds: float = 0.0


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    kind: str
    added: int
    skipped: int
    total: int
    notices: list[Notice] = Field(default_factory=list)


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    kind: str
    source: str
    chunks: int
    size_bytes: int


class DeleteResponse(BaseModel):
    doc_id: str
    kind: str | None
    deleted_chunks: int
    file_deleted: bool


class HealthResponse(BaseModel):
    ollama: bool
    chroma_path: str
    collections: dict[str, int]


class TaskInfo(BaseModel):
    model: str
    temperature: float
    collection: str | None
    top_k: int


class ConfigResponse(BaseModel):
    styles: list[str]
    tasks: dict[str, dict[str, TaskInfo]]  # style -> task
    upload_extensions: list[str]
    upload_max_mb: int
    guardrails: bool
    autocomplete_delay_ms: int


class WorkspaceDocument(BaseModel):
    path: str
    kind: Literal["userdocs", "outline"] = "outline"


class FileNode(BaseModel):
    name: str
    path: str
    type: Literal["file", "folder"]
    children: list["FileNode"] | None = None


class FileCreate(BaseModel):
    parent: str = ""
    name: str
    kind: Literal["file", "folder"] = "file"


class FileRename(BaseModel):
    path: str
    name: str


class FileMove(BaseModel):
    path: str
    parent: str = ""


class FileContent(BaseModel):
    path: str
    content: str


class PathResponse(BaseModel):
    path: str


class ContentResponse(BaseModel):
    path: str
    content: str


FileNode.model_rebuild()

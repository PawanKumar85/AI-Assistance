"""The web API and the chat page. Run: `python -m assistant`."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm as llm_mod
from .agent import Assistant
from .config import Settings, load_settings
from .documents import DocumentStore
from .embeddings import Embedder
from .memory import Memory
from .retrieval import Reranker
from .crawl import crawl_report, why_not
from .tools import Toolbox, ToolContext, builtin_tools, unsafe_url

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: Optional[str] = None
    model: Optional[str] = Field(None, max_length=200)
    provider: Optional[str] = Field(None, max_length=60)


class TextDoc(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class WebRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    max_pages: int = Field(5, ge=1, le=50)
    depth: int = Field(1, ge=0, le=3)


class FeedbackRequest(BaseModel):
    message_id: int
    rating: int
    correction: Optional[str] = Field(None, max_length=4000)


def build(settings: Optional[Settings] = None, router=None, embedder=None, reranker=None) -> Assistant:
    """The assistant from settings; tests pass a fake router / embedder / reranker."""
    settings = settings or load_settings()
    embedder = embedder or Embedder(settings.embed_model, settings.embed_cache_path)
    if reranker is None and settings.reranker:
        reranker = Reranker()
    docs = DocumentStore(settings.db_path, embedder, reranker)
    memory = Memory(settings.db_path)
    toolbox = Toolbox(builtin_tools(), ToolContext(docs=docs), db_path=settings.db_path)
    return Assistant(router or llm_mod.from_settings(settings), toolbox, docs, memory, settings.max_steps,
                     settings.context_budget_tokens)


def create_app(assistant: Optional[Assistant] = None) -> FastAPI:
    bot = assistant or build()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        bot.llm.close()

    app = FastAPI(title="AI_Assistent", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/status")
    def status():
        return {"providers": bot.llm.status(), "documents": len(bot.docs.list()), "feedback": bot.memory.feedback_stats()}

    @app.get("/api/models")
    def models():
        if hasattr(bot.llm, "available_models"):
            return {"models": bot.llm.available_models()}
        return {"models": [{"provider": p["provider"], "model": p["model"], "up": p["up"], "default": i == 0}
                           for i, p in enumerate(bot.llm.status())]}

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        try:
            return bot.ask(body.message, body.conversation_id, model=body.model, provider=body.provider)
        except llm_mod.LLMError as e:
            raise HTTPException(503, str(e))

    @app.post("/api/actions/{action_id}/allow")
    def allow(action_id: str):
        return bot.resolve_action(action_id, True)

    @app.post("/api/actions/{action_id}/deny")
    def deny(action_id: str):
        return bot.resolve_action(action_id, False)

    @app.get("/api/conversations")
    def conversations():
        return {"conversations": bot.memory.conversations()}

    @app.get("/api/conversations/{conv_id}")
    def conversation(conv_id: str):
        return {"id": conv_id, "messages": bot.memory.messages(conv_id)}

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str):
        if not bot.memory.delete(conv_id):
            raise HTTPException(404, "No such conversation")
        return {"deleted": conv_id}

    @app.post("/api/feedback")
    def feedback(body: FeedbackRequest):
        try:
            return bot.memory.rate(body.message_id, body.rating, body.correction)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/documents")
    def documents():
        return {"documents": bot.docs.list()}

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str):
        doc = bot.docs.get(doc_id)
        if not doc:
            raise HTTPException(404, "No such document")
        return doc

    @app.post("/api/documents/text")
    def add_text(body: TextDoc):
        try:
            return bot.docs.add_text(body.title, body.text)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/documents/upload")
    async def upload(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large (20 MB max)")
        try:
            return bot.docs.add_file(file.filename or "upload.txt", data)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/documents/web")
    def add_web(body: WebRequest):
        """Crawl a site with Scrapy (same site, robots.txt obeyed) and add its pages as documents."""
        problem = unsafe_url(body.url)
        if problem:
            raise HTTPException(422, f"Can't fetch that URL: {problem}")
        pages, errors = crawl_report(body.url, body.max_pages, body.depth)
        if not pages:
            raise HTTPException(422, why_not(errors))
        added = bot.docs.add_web_pages(pages)
        return {"pages": len(added), "added": added}

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        if not bot.docs.delete(doc_id):
            raise HTTPException(404, "No such document")
        return {"deleted": doc_id}

    if WEB.is_dir():
        app.mount("/static", StaticFiles(directory=WEB), name="static")

        @app.get("/")
        def index():
            return FileResponse(WEB / "index.html")

    return app


def main() -> None:
    import uvicorn
    settings = load_settings()
    uvicorn.run(create_app(build(settings)), host=settings.host, port=settings.port)

"""POST /ask service, shaped to API_CONTRACT.md.

Routes: GET /health, POST /ask (contract), POST /debug/ask (tuning), and GET /
serving static/index.html, a browser form over POST /ask.

Error handling follows the contract's rule that a failed request must return an
error status rather than 200 with answered:false: validation problems give 422,
model backend problems give 500, and only a genuine "not in the documents"
outcome gives 200 with answered:false.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from .config import settings
from .documents import load_corpus
from .llm import LocalChat, ProviderUnavailable, build_json_grammar
from .rag import Assistant
from .store import VectorStore

MAX_QUESTION_CHARS = 1000
INTERNAL_FIELDS = ("_refusal_reason", "_debug")
CHAT_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


def build_assistant() -> Assistant:
    """Embed the corpus once at startup and hold the index in memory."""
    from sentence_transformers import SentenceTransformer

    chunks = load_corpus(settings.policies_dir)
    if not chunks:
        raise RuntimeError(f"no policy documents found in {settings.policies_dir}")
    encoder = SentenceTransformer(settings.embedding_model, device="cpu")
    matrix = encoder.encode([chunk.text for chunk in chunks], convert_to_numpy=True, show_progress_bar=False)
    store = VectorStore(chunks, np.asarray(matrix))
    chat = LocalChat(
        str(settings.model_path),
        settings.context_tokens,
        settings.max_new_tokens,
        settings.llm_threads,
        build_json_grammar(settings.max_citations),
    )
    return Assistant(store, encoder, chat, settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading the embedding model and the GGUF takes a few seconds; doing it
    # here keeps the first /ask from being slow as well as cold. A missing model
    # must not stop /health coming up, so available() is only used to warm the
    # load and the real failure surfaces as a 500 from /ask.
    def boot() -> Assistant:
        assistant = build_assistant()
        assistant.chat.available()
        return assistant

    app.state.assistant = await run_in_threadpool(boot)
    yield


# FastAPI 0.165's native telemetry calls opentelemetry's get_logger() with
# positional arguments; opentelemetry-api 1.46 made them keyword-only, so every
# request raises a TypeError at startup. This service has no tracing need, so the
# feature is switched off rather than left to dependency-resolution luck.
app = FastAPI(
    title="Company Policy Q&A Assistant",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def chat_page() -> FileResponse:
    """Browser UI over POST /ask. Hidden from the schema so the contract's two
    endpoints stay the documented surface."""
    return FileResponse(CHAT_PAGE)


@app.post("/ask")
async def ask(request: Request) -> JSONResponse:
    status, payload = await _answer(request, keep_internals=False)
    return JSONResponse(status_code=status, content=payload)


@app.post("/debug/ask")
async def debug_ask(request: Request) -> JSONResponse:
    """Same pipeline, but keeps the refusal reason used for tuning."""
    status, payload = await _answer(request, keep_internals=True)
    return JSONResponse(status_code=status, content=payload)


async def _answer(request: Request, keep_internals: bool) -> tuple[int, dict]:
    try:
        body = await request.json()
    except Exception:
        return 422, {"error": "request body must be a JSON object"}
    if not isinstance(body, dict):
        return 422, {"error": "request body must be a JSON object"}

    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        return 422, {"error": "question is required and must be a non-empty string"}
    if len(question) > MAX_QUESTION_CHARS:
        return 422, {"error": f"question must be at most {MAX_QUESTION_CHARS} characters"}

    assistant: Assistant = request.app.state.assistant
    try:
        # Generation is CPU-bound; keep it off the event loop.
        result = await run_in_threadpool(assistant.ask, question.strip())
    except ProviderUnavailable as exc:
        return 500, {"error": str(exc)}

    if not keep_internals:
        result = {key: value for key, value in result.items() if key not in INTERNAL_FIELDS}
    return 200, result

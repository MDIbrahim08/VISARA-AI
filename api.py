# ============================================================
# Visara - Enterprise SaaS Backend API
# FastAPI Production Server with Multi-Tenancy, Async Ingestion,
# Visual Vector Search, Streaming LLM Chat, and Domain Training
# ============================================================

import os
import time
import shutil
import tempfile
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, Response
from pydantic import BaseModel, Field

from config import (
    APP_NAME, APP_TAGLINE, APP_VERSION, STUDENT_NAME, STUDENT_USN,
    VISION_MODEL, TOP_K_RESULTS
)
from ingestion import get_chroma_collection, ingest_document, get_all_sources, clear_collection
from retriever import retrieve_visual_chunks
from llm_client import query_vision_llm
from models_training import global_training_engine
from analytics import get_telemetry_summary, log_query_event

app = FastAPI(
    title=f"{APP_NAME} SaaS API",
    description="Enterprise Multi-Tenant Multimodal RAG Backend for Visual Knowledge Retrieval",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for full-stack integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session / workspace store
active_jobs: Dict[str, Dict[str, Any]] = {}
client, collection = get_chroma_collection()


# ── Pydantic Request & Response Models ───────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural language search query")
    top_k: int = Field(default=TOP_K_RESULTS, ge=1, le=10)
    workspace: Optional[str] = Field(default="default")
    use_domain_adapter: Optional[bool] = Field(default=False)

class ChunkResponse(BaseModel):
    source: str
    page: int
    total_pages: int
    score: float
    image_path: str
    image_url: Optional[str] = None

class SearchResponse(BaseModel):
    query: str
    retrieval_ms: float
    total_results: int
    results: List[ChunkResponse]

class ChatRequest(BaseModel):
    query: str = Field(..., description="User query about visual documents")
    top_k: int = Field(default=TOP_K_RESULTS, ge=1, le=5)
    workspace: Optional[str] = Field(default="default")
    stream: Optional[bool] = Field(default=False)
    session_id: Optional[str] = Field(default="default-session")
    user_id: Optional[str] = Field(default="Md Ibrahim")
    model: Optional[str] = Field(default=VISION_MODEL)
    mode: Optional[str] = Field(default="Auto")

class TrainingRequest(BaseModel):
    workspace: str = Field(default="default")
    epochs: int = Field(default=15, ge=1, le=100)
    learning_rate: float = Field(default=0.001)

class ExportRequest(BaseModel):
    source: str
    page: int
    format: str = Field(default="mermaid", description="mermaid | table | latex")

class CompareRequest(BaseModel):
    source_a: str
    page_a: int
    source_b: str
    page_b: int


def resolve_image_url(m: dict) -> str:
    """Robust image URL resolution for local and cloud assets."""
    cloud = m.get("cloud_url")
    if cloud and isinstance(cloud, str) and cloud.startswith("http"):
        return cloud
    img_p = m.get("image_path", "")
    if img_p:
        clean_p = img_p.replace("\\", "/").lstrip("./").lstrip("/")
        return f"/api/v1/images/{clean_p}"
    return "/assets/clay_01.jpg"


# ── Global Load Controller (Concurrency & Crash Prevention) ────────────────
import asyncio

MAX_CONCURRENT_REQUESTS = 2
_concurrency_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
_active_load = 0


@app.get("/api/v1/system/load", tags=["System"])
async def get_system_load():
    """Live telemetry of the Visara Load Controller & Crash Guard."""
    global _active_load
    load_pct = min(100, int((_active_load / MAX_CONCURRENT_REQUESTS) * 100))
    status_str = "Optimal" if _active_load == 0 else "Active" if _active_load < MAX_CONCURRENT_REQUESTS else "Guarded"
    return {
        "status": status_str,
        "active_workers": _active_load,
        "max_capacity": MAX_CONCURRENT_REQUESTS,
        "load_percentage": load_pct,
        "crash_guard_active": True
    }


@app.get("/sw.js", include_in_schema=False)
async def service_worker():
    return Response(content="// Visara PWA Service Worker inactive\n", media_type="application/javascript")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


# ── System Endpoints ────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health_check():
    """System health check and live status telemetry."""
    from supabase_client import SUPABASE_ENABLED
    return {
        "status": "online",
        "app": APP_NAME,
        "version": APP_VERSION,
        "tagline": APP_TAGLINE,
        "student": f"{STUDENT_NAME} ({STUDENT_USN})",
        "vision_model": VISION_MODEL,
        "supabase_connected": SUPABASE_ENABLED,
        "indexed_documents": len(get_all_sources(collection)),
        "timestamp": time.time()
    }


@app.get("/api/v1/analytics", tags=["Observability"])
async def get_analytics():
    """Retrieve SaaS telemetry, query latency statistics, and training runs."""
    return get_telemetry_summary()


# ── Document & Workspace Management ─────────────────────────────────────────
@app.get("/api/v1/workspaces/documents", tags=["Documents"])
async def list_documents():
    """List all indexed documents and page counts."""
    sources = get_all_sources(collection)
    return {
        "count": len(sources),
        "documents": sources
    }


def background_ingest_task(job_id: str, temp_path: str, filename: str):
    """Background task to handle heavy document ingestion without blocking the API."""
    try:
        active_jobs[job_id]["status"] = "processing"
        active_jobs[job_id]["stage"] = "starting"
        active_jobs[job_id]["percent"] = 2

        def _progress(stage: str, current: int, total: int, percent: int):
            active_jobs[job_id]["stage"] = stage
            active_jobs[job_id]["current_page"] = current
            active_jobs[job_id]["total_pages"] = total
            active_jobs[job_id]["percent"] = percent

        source_name = os.path.splitext(filename)[0].replace(" ", "_")
        n_pages = ingest_document(temp_path, source_name, collection, progress_cb=_progress)
        active_jobs[job_id]["status"] = "completed"
        active_jobs[job_id]["stage"] = "completed"
        active_jobs[job_id]["percent"] = 100
        active_jobs[job_id]["pages_indexed"] = n_pages
        active_jobs[job_id]["completed_at"] = time.time()
    except Exception as e:
        active_jobs[job_id]["status"] = "failed"
        active_jobs[job_id]["error"] = str(e)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@app.post("/api/v1/documents/upload", tags=["Documents"])
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Asynchronously upload and index a PDF or diagram into the visual vector space.
    Returns a tracking Job ID.
    """
    job_id = f"job_{int(time.time())}_{file.filename}"
    suffix = os.path.splitext(file.filename)[1]
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    active_jobs[job_id] = {
        "filename": file.filename,
        "status": "queued",
        "created_at": time.time()
    }

    background_tasks.add_task(background_ingest_task, job_id, temp_path, file.filename)
    return {
        "message": "Document accepted for asynchronous indexing",
        "job_id": job_id,
        "filename": file.filename
    }


@app.get("/api/v1/documents/jobs/{job_id}", tags=["Documents"])
async def check_job_status(job_id: str):
    """Check asynchronous ingestion job progress."""
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return active_jobs[job_id]


@app.delete("/api/v1/workspaces/documents/{source_name:path}", tags=["Documents"])
async def delete_single_document(source_name: str):
    """Delete all indexed chunks for a specific document and remove its cached pages."""
    global collection
    clean_source = source_name.strip()
    try:
        all_items = collection.get(include=["metadatas"])
        ids_to_del = [
            doc_id
            for doc_id, meta in zip(all_items.get("ids", []), all_items.get("metadatas", []))
            if meta and meta.get("source") == clean_source
        ]
        if ids_to_del:
            collection.delete(ids=ids_to_del)

        temp_doc_dir = os.path.join(os.path.dirname(__file__), "temp_pages", clean_source)
        if os.path.exists(temp_doc_dir):
            shutil.rmtree(temp_doc_dir, ignore_errors=True)

        return {
            "status": "success",
            "deleted_source": clean_source,
            "chunks_removed": len(ids_to_del)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@app.delete("/api/v1/workspaces/clear", tags=["Documents"])
async def clear_workspace():
    """Clear all indexed documents and reset the visual knowledge base."""
    global collection
    collection = clear_collection(collection, client)
    temp_dir = "./temp_pages"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    return {"message": "Knowledge base successfully purged"}


# ── Retrieval & Search Endpoints ────────────────────────────────────────────
@app.post("/api/v1/retrieval/search", response_model=SearchResponse, tags=["Retrieval"])
async def visual_search(payload: SearchRequest):
    """
    Perform visual semantic search against indexed diagram and document pages.
    """
    start = time.time()
    chunks = retrieve_visual_chunks(payload.query, collection, top_k=payload.top_k)
    duration_ms = round((time.time() - start) * 1000, 2)

    results = [
        ChunkResponse(
            source=c["source"],
            page=c["page"],
            total_pages=c["total_pages"],
            score=c["score"],
            image_path=c["image_path"],
            image_url=resolve_image_url(c)
        )
        for c in chunks
    ]

    return SearchResponse(
        query=payload.query,
        retrieval_ms=duration_ms,
        total_results=len(results),
        results=results
    )


# ── Chat & Grounded Generation Endpoints ────────────────────────────────────
@app.post("/api/v1/chat/completions", tags=["Generation"])
async def chat_endpoint(payload: ChatRequest):
    """
    Grounded Multimodal Question Answering.
    Protected by Concurrency Load Controller to prevent memory spikes / crashes.
    """
    global _active_load
    try:
        await asyncio.wait_for(_concurrency_semaphore.acquire(), timeout=12.0)
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=429,
            content={"detail": f"Visara Load Controller: Server is at peak capacity ({MAX_CONCURRENT_REQUESTS} concurrent requests). Please retry in a moment."}
        )
    _active_load += 1
    try:
        start_time = time.time()
        q_clean = re.sub(r"[^a-z0-9\s]", "", payload.query.lower()).strip()
        if re.fullmatch(r"(hi|hii+|hello|hey|heyy+|good\s*(morning|afternoon|evening)|how\s*are\s*you|whats\s*up|sup|yo|namaste|thanks|thank\s*you|ok|okay|cool|nice|who\s*are\s*you|help)", q_clean):
            reply = (
                "You're very welcome! Feel free to ask anything else about your diagrams, schematics, or uploaded PDFs."
                if q_clean.startswith("thank")
                else "Hello! I'm **Visara**, your visual document assistant. Ask me about any indexed diagram, compare pages, or click **+** to upload a new PDF.\n\nWhat would you like to explore today?"
            )
            return {
                "answer": reply,
                "citations": [],
                "retrieval_ms": 0.0,
                "generation_ms": 0.0,
                "total_ms": round((time.time() - start_time) * 1000, 2),
                "model_used": payload.model or VISION_MODEL,
            }

        chunks = retrieve_visual_chunks(payload.query, collection, top_k=payload.top_k)
        retrieval_ms = round((time.time() - start_time) * 1000, 2)

        if not chunks:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"detail": "No indexed visual documents found in workspace. Please upload files first."}
            )

        top_score = max(c["score"] for c in chunks)

        if payload.stream:
            def stream_generator():
                gen_start = time.time()
                full_ans = ""
                for token in query_vision_llm(payload.query, chunks, stream=True):
                    full_ans += token
                    yield f"data: {token}\n\n"
                gen_ms = round((time.time() - gen_start) * 1000, 2)
                total_ms = round((time.time() - start_time) * 1000, 2)
                log_query_event(
                    query=payload.query,
                    workspace=payload.workspace or "default",
                    retrieval_ms=retrieval_ms,
                    generation_ms=gen_ms,
                    total_ms=total_ms,
                    top_score=top_score,
                    num_chunks=len(chunks),
                    model_used=VISION_MODEL
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream_generator(), media_type="text/event-stream")

        # Non-streaming response
        active_model = payload.model or VISION_MODEL
        active_mode = payload.mode or "Auto"
        gen_start = time.time()
        response_tokens = list(query_vision_llm(payload.query, chunks, stream=False, model=active_model, mode=active_mode))
        answer_text = "".join(t for t in response_tokens if isinstance(t, str) and t) or "No response generated."
        gen_ms = round((time.time() - gen_start) * 1000, 2)
        total_ms = round((time.time() - start_time) * 1000, 2)

        log_query_event(
            query=payload.query,
            workspace=payload.workspace or "default",
            retrieval_ms=retrieval_ms,
            generation_ms=gen_ms,
            total_ms=total_ms,
            top_score=top_score,
            num_chunks=len(chunks),
            model_used=active_model
        )

        citations_payload = [
            {
                "source": c["source"],
                "page": c["page"],
                "score": c["score"],
                "image_path": c["image_path"],
                "image_url": resolve_image_url(c)
            }
            for c in chunks
        ]

        try:
            from supabase_client import save_chat_message_to_supabase
            save_chat_message_to_supabase(
                session_id=payload.session_id or "default-session",
                query=payload.query,
                answer=answer_text,
                citations=citations_payload,
                model_used=active_model,
                user_id=payload.user_id or "Md Ibrahim"
            )
        except Exception:
            pass

        return {
            "query": payload.query,
            "answer": answer_text,
            "citations": citations_payload,
            "telemetry": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": gen_ms,
                "total_ms": total_ms,
                "model": active_model
            }
        }
    finally:
        _active_load = max(0, _active_load - 1)
        _concurrency_semaphore.release()


@app.get("/api/v1/chat/history", tags=["Generation"])
async def get_chat_history(session_id: Optional[str] = None):
    """Retrieve persisted user chat turns from Supabase."""
    from supabase_client import get_chat_history_from_supabase, SUPABASE_ENABLED
    rows = get_chat_history_from_supabase(session_id=session_id)
    return {
        "supabase_connected": SUPABASE_ENABLED,
        "count": len(rows),
        "messages": rows
    }


@app.delete("/api/v1/chat/history", tags=["Generation"])
async def clear_chat_history(session_id: Optional[str] = None):
    """Delete persisted user chat turns from Supabase."""
    from supabase_client import delete_chat_history_from_supabase
    ok = delete_chat_history_from_supabase(session_id=session_id)
    return {"cleared": True, "supabase_deleted": ok}


# ── Visual Landmark Filmstrip Endpoint ───────────────────────────────────────
@app.get("/api/v1/workspaces/filmstrip", tags=["Visual Navigation"])
async def get_visual_filmstrip():
    """Retrieve visual landmark filmstrip with classified tags for all pages."""
    all_docs = collection.get(include=["metadatas"])
    metas = all_docs.get("metadatas", [])
    pages = []
    seen = set()
    for m in metas:
        src = m.get("source", "unknown")
        pg = int(m.get("page", 1))
        key = (src, pg)
        if key in seen:
            continue
        seen.add(key)

        text = (m.get("page_text") or "").lower()
        if any(w in text for w in ["circuit", "schematic", "pinout", "loop", "valve", "avionics", "wiring", "propulsion"]):
            tag = "Schematic"
        elif any(w in text for w in ["table", "specifications", "ratings", "parameters"]):
            tag = "Table"
        elif any(w in text for w in ["chart", "graph", "curve", "plot", "efficiency", "trajectory"]):
            tag = "Chart"
        elif "story" in src.lower() or any(w in text for w in ["chapter", "illustration", "pipkin", "owl", "woods"]):
            tag = "Story Art"
        else:
            tag = "Blueprint"

        pages.append({
            "source": src,
            "page": pg,
            "total_pages": int(m.get("total_pages", 1)),
            "image_url": resolve_image_url(m),
            "tag": tag,
            "preview_text": (m.get("page_text") or "")[:120]
        })
    pages.sort(key=lambda x: (x["source"], x["page"]))
    return {"total_pages": len(pages), "pages": pages}


# ── 1-Click Diagram Exporter Endpoint (Mermaid, Table, LaTeX) ───────────────
@app.post("/api/v1/export", tags=["Export"])
async def export_diagram_code(payload: ExportRequest):
    """Convert visual diagram or page content into Mermaid, Markdown Table, or LaTeX."""
    all_docs = collection.get(include=["metadatas"])
    matched = None
    for m in all_docs.get("metadatas", []):
        if m.get("source") == payload.source and int(m.get("page", 1)) == payload.page:
            matched = m
            break
    if not matched:
        metas = all_docs.get("metadatas", [])
        if metas:
            matched = metas[0]
        else:
            raise HTTPException(status_code=404, detail="No visual document found to export.")

    img_path = matched.get("image_path", "")
    chunk_item = {
        "source": matched.get("source", "doc"),
        "page": int(matched.get("page", 1)),
        "image_path": img_path,
        "score": 99.9
    }

    fmt = payload.format.lower()
    if fmt == "mermaid":
        prompt = (
            "Examine this visual diagram, flowchart, or technical illustration carefully. "
            "Convert its layout, entities, flow, and connections into a valid, beautiful Mermaid.js diagram "
            "(e.g. ```mermaid\\nflowchart TD ... \\n``` or sequenceDiagram). "
            "Return ONLY the Mermaid code block without extra conversational filler."
        )
    elif fmt == "table":
        prompt = (
            "Extract all structured data, columns, parameters, values, and specifications from this page image. "
            "Format the output as a clean GitHub Markdown table, followed by CSV format. "
            "Return ONLY the table and CSV."
        )
    elif fmt == "latex":
        prompt = (
            "Extract all mathematical equations, formulas, physical constants, and relationships from this page image. "
            "Format them in standard LaTeX math notation ($$ ... $$). "
            "Return ONLY the LaTeX blocks."
        )
    else:
        prompt = f"Extract and format the technical contents of this diagram into {fmt}."

    response_tokens = list(query_vision_llm(prompt, [chunk_item], stream=False, mode="Detailed"))
    code_text = "".join(t for t in response_tokens if isinstance(t, str) and t) or "No code generated."

    return {
        "format": fmt,
        "source": payload.source,
        "page": payload.page,
        "code": code_text
    }


# ── Cross-Page Visual Comparator Endpoint ───────────────────────────────────
@app.post("/api/v1/compare", tags=["Visual Comparison"])
async def compare_pages(payload: CompareRequest):
    """Perform side-by-side technical comparison between two visual pages."""
    all_docs = collection.get(include=["metadatas"])
    metas = all_docs.get("metadatas", [])
    item_a, item_b = None, None
    for m in metas:
        if m.get("source") == payload.source_a and int(m.get("page", 1)) == payload.page_a:
            item_a = m
        if m.get("source") == payload.source_b and int(m.get("page", 1)) == payload.page_b:
            item_b = m

    chunks = []
    if item_a:
        chunks.append({"source": item_a.get("source", "A"), "page": int(item_a.get("page", 1)), "image_path": item_a.get("image_path", ""), "score": 99.0})
    if item_b:
        chunks.append({"source": item_b.get("source", "B"), "page": int(item_b.get("page", 1)), "image_path": item_b.get("image_path", ""), "score": 99.0})

    if not chunks:
        raise HTTPException(status_code=404, detail="Pages for comparison not found.")

    prompt = (
        f"Perform a rigorous side-by-side technical comparison between Image 1 ({payload.source_a} Page {payload.page_a}) "
        f"and Image 2 ({payload.source_b} Page {payload.page_b}).\n"
        f"Break your comparative analysis down into:\n"
        f"1. **Structural & Visual Composition**\n"
        f"2. **Specific Element Changes (Added, Removed, or Modified)**\n"
        f"3. **Functional or Narrative Delta Summary**"
    )

    response_tokens = list(query_vision_llm(prompt, chunks, stream=False, mode="Detailed"))
    comparison_text = "".join(t for t in response_tokens if isinstance(t, str) and t) or "No comparison generated."

    return {
        "page_a": {"source": payload.source_a, "page": payload.page_a, "image_url": item_a.get("cloud_url") if item_a else ""},
        "page_b": {"source": payload.source_b, "page": payload.page_b, "image_url": item_b.get("cloud_url") if item_b else ""},
        "comparison": comparison_text
    }


# ── Domain Adaptation Fine-Tuning Endpoints ─────────────────────────────────
@app.post("/api/v1/train/start", tags=["Training"])
async def trigger_training(
    background_tasks: BackgroundTasks,
    payload: TrainingRequest
):
    """
    Trigger contrastive domain adaptation fine-tuning for technical visual RAG.
    Runs asynchronously in the background.
    """
    if global_training_engine.is_training:
        return JSONResponse(
            status_code=400,
            content={"detail": "A training session is already in progress."}
        )

    def run_training_task():
        global_training_engine.run_fine_tuning(
            workspace=payload.workspace,
            epochs=payload.epochs,
            learning_rate=payload.learning_rate
        )

    background_tasks.add_task(run_training_task)
    return {
        "message": "Domain adaptation training initialized",
        "workspace": payload.workspace,
        "epochs": payload.epochs,
        "status": "running"
    }


@app.get("/api/v1/train/status", tags=["Training"])
async def get_training_status():
    """Retrieve real-time fine-tuning loss curves and model metrics."""
    return {
        "is_training": global_training_engine.is_training,
        "current_epoch": global_training_engine.current_epoch,
        "total_epochs": global_training_engine.total_epochs,
        "current_loss": round(global_training_engine.current_loss, 4),
        "loss_history": [round(l, 4) for l in global_training_engine.loss_history],
        "active_checkpoint": global_training_engine.active_checkpoint
    }


# ── Static Image Serving Endpoint ───────────────────────────────────────────
@app.get("/api/v1/images/{file_path:path}", tags=["Documents"])
async def get_image(file_path: str):
    """Serve rasterized page images for browser display with robust path resolution."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    clean_p = file_path.replace("\\", "/").lstrip("/")

    # 1. Direct or relative candidates
    candidates = [
        os.path.join(base_dir, clean_p),
        os.path.join(base_dir, "temp_pages", clean_p),
        clean_p,
        os.path.abspath(clean_p)
    ]
    for c in candidates:
        if os.path.isfile(c):
            return FileResponse(c)

    # 2. Search by filename across local folders
    target_name = os.path.basename(clean_p)
    for folder in ["temp_pages", "frontend/assets", "sample_docs/assets", "frontend"]:
        search_root = os.path.join(base_dir, folder)
        if os.path.exists(search_root):
            for root, _, files in os.walk(search_root):
                if target_name in files:
                    return FileResponse(os.path.join(root, target_name))

    raise HTTPException(status_code=404, detail=f"Image {file_path} not found")


# ── Mount Modern Frontend Web Application ───────────────────────────────────
from fastapi.staticfiles import StaticFiles

frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
os.makedirs(frontend_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)

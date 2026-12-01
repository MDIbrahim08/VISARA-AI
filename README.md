# Visara — Multimodal Visual Retrieval-Augmented Generation

**Course:** Deep Learning (CSY414) — Chanakya University  
**Author:** Md Ibrahim (`CU23BCA0035A`)  
**Repository:** [MDIbrahim08/VISARA-AI](https://github.com/MDIbrahim08/VISARA-AI)

> *"See deeper. Know faster."*

<p align="center">
  <img src="assets/visara_vision_agents.gif" alt="Visara Vision Agents" width="680" />
</p>

---

## Overview

Traditional Retrieval-Augmented Generation (RAG) pipelines rely on Optical Character Recognition (OCR) and plain-text chunking. While effective on prose documents, text-only extraction fails on engineering schematics, circuit diagrams, operating envelopes, and illustrated manuals because spatial topology, arrow directions, and visual context are lost.

**Visara** replaces fragile OCR indexing with an end-to-end **Multimodal Visual RAG** pipeline. Every PDF page is rendered at high resolution, encoded into a 512-dimensional multimodal vector using **OpenAI CLIP (`clip-ViT-B-32`)**, indexed locally in **ChromaDB**, and reasoned over directly by **Nvidia Nemotron 3.5 VL** (with automatic Gemma-4 fallback) using clickable page-level visual citations.

---

## Interactive Live Walkthrough

<p align="center">
  <img src="assets/visara_demo_walkthrough.gif" alt="Visara Live Demo Walkthrough" width="820" />
</p>

---

## Core Capabilities

1. **End-to-End Visual Indexing**  
   Renders PDF pages via PyMuPDF at 150 DPI and embeds each page into a shared 512-D image-text vector space using `clip-ViT-B-32`, enabling natural language search directly over diagrams and blueprints.
2. **Three-Stage Hybrid Retriever with Strict Page Enforcement**  
   Combines CLIP cosine similarity recall, cached lexical scanning, multi-page regex parsing (`page 2 and page 3`, `pages 1-3`), and Maximal Marginal Relevance (MMR) reranking. Out-of-range page queries strictly return empty results rather than falling back to unrelated pages.
3. **Visual Landmark Filmstrip & Cross-Page Comparator**  
   Automatically classifies pages (`Schematic`, `Blueprint`, `Table`, `Story Art`) into a browsable filmstrip and supports side-by-side multi-page visual comparison.
4. **Concurrency Load Controller & Crash Guard**  
   Protects memory and API quotas using an `asyncio.Semaphore(2)` worker guard, surfacing real-time utilization telemetry (`Optimal`, `Active`, `Guarded`) in the workspace menu.
5. **Document Lifecycle Management**  
   Supports asynchronous background PDF ingestion with progress tracking, surgical single-document deletion (`DELETE /api/v1/workspaces/documents/{source_name}`), and full workspace reset.
6. **Encrypted Secret Management**  
   API keys and database credentials are stored outside source control in `.env` and encrypted into `.env.enc` via Fernet (`AES-128-CBC + HMAC-SHA256`) using `env_crypto.py`.

---

## System Architecture

<p align="center">
  <img src="visara_pipeline_architecture.png" alt="Visara Dual-Track Pipeline Architecture" width="840" />
</p>

---

## Technology Stack

| Layer | Model / Technology | Role |
|---|---|---|
| **Visual Embedding** | `clip-ViT-B-32` (`sentence-transformers`) | Local 512-D image and text vectorization |
| **Primary Vision LLM** | `nvidia/nemotron-3.5-super-vl:free` | Grounded diagram, plot, and schematic reasoning |
| **Fallback Vision LLMs** | `google/gemma-4-31b-it:free`, `gemma-4-26b-a4b-it:free` | Automatic multi-model failover |
| **Vector Database** | ChromaDB (HNSW Cosine Index) | Persistent local 512-D page vector store |
| **PDF Engine** | PyMuPDF (`fitz`) + Pillow | 150 DPI RGB page rendering and thumbnailing |
| **Backend & Guard** | FastAPI + Uvicorn + `asyncio.Semaphore(2)` | Async REST API and concurrency throttling |
| **Cloud Persistence** | Supabase (PostgreSQL + Storage) | Persistent chat history, telemetry, and page assets |
| **Secret Encryption** | `cryptography.fernet` + `python-dotenv` | Encrypted `.env.enc` workflow |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Secrets
Copy `.env.example` to `.env` and add your OpenRouter and Supabase credentials (or decrypt `.env.enc` if you have your local `.env.key`):
```bash
cp .env.example .env
# Or if restoring from encrypted backup with your local .env.key:
python env_crypto.py decrypt
```

### 3. Launch Visara
```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the Visara UI, or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive OpenAPI Swagger documentation.

---

## REST API Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | System health, active model, and indexed document count |
| `GET` | `/api/v1/system/load` | Live Load Controller worker count and Crash Guard telemetry |
| `GET` | `/api/v1/workspaces/documents` | List all indexed documents and page counts |
| `POST` | `/api/v1/workspaces/upload` | Asynchronous PDF upload and CLIP vectorization |
| `GET` | `/api/v1/workspaces/jobs/{job_id}` | Poll background ingestion job status |
| `DELETE` | `/api/v1/workspaces/documents/{source_name}` | Delete a single document's embeddings and cached pages |
| `DELETE` | `/api/v1/workspaces/clear` | Purge the entire vector index and page cache |
| `POST` | `/api/v1/retrieval/search` | Three-stage hybrid visual search with similarity scores |
| `POST` | `/api/v1/chat/completions` | Load-guarded Vision-Language QA with visual citations |
| `GET` | `/api/v1/workspaces/filmstrip` | Classified page thumbnails for the Visual Landmark Filmstrip |
| `GET` | `/api/v1/chat/history` | Retrieve persistent conversation history from Supabase |
| `GET` | `/api/v1/analytics` | Query latency and telemetry summary |

---

## Documentation

The full 31-page academic project report is included in the repository:
* [`Visara_Project_Report_Md_Ibrahim_CSY414.pdf`](Visara_Project_Report_Md_Ibrahim_CSY414.pdf)

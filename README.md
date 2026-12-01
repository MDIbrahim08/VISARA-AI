# ✦ Visara — Enterprise Multimodal RAG & Training Platform

**Project:** #27 — Multimodal RAG System for Image-Based Knowledge Retrieval  
**Student:** Md Ibrahim · **USN:** CU23BCA0035A  
**Target:** Google AI Product Engineering Portfolio  

> *"See deeper. Know faster."*

---

## 🌟 What is Visara Enterprise?

**Visara** is a production-grade AI SaaS platform engineered for **Multimodal Knowledge Retrieval** and **Domain Adaptation**. It bridges the gap between raw enterprise documents (engineering blueprints, circuit schematics, financial 10-Ks, medical scans) and Vision-Language Foundation Models.

Unlike standard text RAG, Visara natively indexes high-resolution **visual diagrams, schematics, and page layouts**, retrieving exact visual evidence and generating zero-hallucination, grounded answers with citations.

---

## 🚀 Key SaaS Features

1. **🔮 Visual RAG Studio**:
   - Dual split-screen interface (Retrieved diagram highlight + Grounded chat).
   - Real-time token streaming with interactive visual citations.
2. **🧠 PyTorch Domain Training Hub**:
   - Self-supervised **Contrastive InfoNCE Loss** fine-tuning loop.
   - Domain-adaptive Residual MLP projection head (`VisualDomainAdapter`).
   - Dynamic weight activation: toggle fine-tuned weights on/off in real-time.
   - Real-time loss curves, Recall@1, Recall@3, and MRR metrics.
3. **📊 Enterprise Observability & Telemetry**:
   - End-to-end query latency breakdown (Vector search ms + VLM generation ms).
   - Cosine similarity match score distribution and audit logging.
4. **⚡ Production FastAPI Backend**:
   - 14 async endpoints supporting multi-tenant workspaces, asynchronous ingestion queues, and streaming SSE chat.
   - Auto-generated **OpenAPI Swagger UI** at `/docs`.

---

## 🏗️ System Architecture

```
                    ┌────────────────────────────────────────────────────────┐
                    │               Visara SaaS Web Dashboard               │
                    │   (Visual Studio · Training Hub · Telemetry · Docs)   │
                    └───────────────────────────┬────────────────────────────┘
                                                │ REST / SSE
                                                ▼
                    ┌────────────────────────────────────────────────────────┐
                    │              FastAPI Enterprise Gateway                │
                    │         (Async Ingestion, Search, Chat, Train)         │
                    └───────┬───────────────────┬───────────────────┬────────┘
                            │                   │                   │
                            ▼                   ▼                   ▼
                 ┌──────────────────────┐ ┌───────────┐ ┌──────────────────────┐
                 │ Local CLIP Embedder  │ │ ChromaDB  │ │ OpenRouter Vision    │
                 │ (ViT-B/32 + Adapter) │ │ Vector DB │ │ (Gemini 2.0 Flash)   │
                 └──────────┬───────────┘ └───────────┘ └──────────────────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │ PyTorch Training Engine
                 │ (InfoNCE + Residual) │
                 └──────────────────────┘
```

---

## 🛠️ Tech Stack (100% Free)

| Layer | Technology | Details |
|---|---|---|
| **Vision Foundation Model** | Google Gemini 2.0 Flash | Free tier via OpenRouter API |
| **Visual Embedding Engine** | OpenAI CLIP ViT-B/32 | Fully cached, runs 100% offline |
| **Domain Adaptation** | PyTorch 2.9 (Residual MLP) | Contrastive Learning (InfoNCE Loss) |
| **Vector Database** | ChromaDB 1.5.9 | Local, persistent HNSW cosine index |
| **Backend API** | FastAPI + Uvicorn | Async ASGI server with Swagger UI |
| **Observability** | SQLite Telemetry Engine | Latency, confidence, & audit logs |
| **Frontend UI** | Streamlit 1.53 | Modern 21st-gen glassmorphic dark theme |

---

## 🏃 Quick Start Guide

### 1. Launch the FastAPI Backend (Port 8000)
```bash
python api.py
```
*OpenAPI Swagger Documentation will be live at: [http://localhost:8000/docs](http://localhost:8000/docs)*

### 2. Launch the Visara SaaS Dashboard (Port 8501)
```bash
streamlit run app.py
```
*Interactive UI will be live at: [http://localhost:8501](http://localhost:8501)*

---

## 📡 API Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | System health, model telemetry, and document stats |
| `POST` | `/api/v1/documents/upload` | Asynchronous PDF/image ingestion with background job ID |
| `GET` | `/api/v1/documents/jobs/{id}`| Ingestion queue status tracker |
| `POST` | `/api/v1/retrieval/search` | Visual vector search returning Top-K diagram matches |
| `POST` | `/api/v1/chat/completions` | Grounded multimodal chat with citations & SSE streaming |
| `POST` | `/api/v1/train/start` | Trigger asynchronous PyTorch domain fine-tuning |
| `GET` | `/api/v1/train/status` | Real-time epoch loss and model convergence |
| `GET` | `/api/v1/analytics` | Enterprise latency & query telemetry |

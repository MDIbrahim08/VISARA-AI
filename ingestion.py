# ============================================================
# Visara - Document Ingestion Pipeline
# Converts PDFs / Images → Page Image Slices → Local CLIP Vectors → ChromaDB
# Uses cached offline transformers CLIP model with optional Domain Adapter
# ============================================================

import os
import pymupdf as fitz  # PyMuPDF (modern import)
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Images, Embeddings
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import base64
import io
import shutil
from typing import List, Union
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME, IMAGE_DPI, MAX_IMAGE_SIZE


class LocalCLIPEmbeddingFunction(EmbeddingFunction):
    """
    High-performance, 100% offline multimodal embedding function for ChromaDB.
    Maps both Text and Images into the same 512-dimensional vector space.
    Optionally applies trained domain adapter weights.
    """
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", adapter_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
        self.model.eval()

        self.adapter = None
        if adapter_path and os.path.exists(adapter_path):
            try:
                from models_training import VisualDomainAdapter
                self.adapter = VisualDomainAdapter().to(self.device)
                self.adapter.load_state_dict(torch.load(adapter_path, map_location=self.device))
                self.adapter.eval()
            except Exception as e:
                print(f"[EmbeddingFunction] Warning: Could not load domain adapter: {e}")

    def __call__(self, input: Union[Documents, Images]) -> Embeddings:
        embeddings = []
        with torch.no_grad():
            for item in input:
                if isinstance(item, str):
                    # Text query embedding
                    inputs = self.processor(text=[item], return_tensors="pt", padding=True, truncation=True).to(self.device)
                    feat = self.model.get_text_features(**inputs)
                    if not isinstance(feat, torch.Tensor):
                        feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
                    feat = F.normalize(feat, p=2, dim=-1)
                    if self.adapter:
                        feat = self.adapter(feat)
                    embeddings.append(feat.squeeze(0).cpu().tolist())
                elif isinstance(item, Image.Image) or hasattr(item, "shape"):
                    # PIL Image or numpy array embedding
                    pil_img = item if isinstance(item, Image.Image) else Image.fromarray(item.astype("uint8"))
                    inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
                    feat = self.model.get_image_features(**inputs)
                    if not isinstance(feat, torch.Tensor):
                        feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
                    feat = F.normalize(feat, p=2, dim=-1)
                    if self.adapter:
                        feat = self.adapter(feat)
                    embeddings.append(feat.squeeze(0).cpu().tolist())
                else:
                    raise ValueError(f"Unsupported embedding input type: {type(item)}")
        return embeddings

    def batch_embed_images(self, pil_images: list[Image.Image], batch_size: int = 16) -> list[list[float]]:
        """Encode a list of PIL images in batches for high-throughput 100+ page PDF ingestion."""
        all_embeddings: list[list[float]] = []
        with torch.no_grad():
            for i in range(0, len(pil_images), batch_size):
                batch = pil_images[i:i + batch_size]
                inputs = self.processor(images=batch, return_tensors="pt", padding=True).to(self.device)
                feats = self.model.get_image_features(**inputs)
                if not isinstance(feats, torch.Tensor):
                    feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
                feats = F.normalize(feats, p=2, dim=-1)
                if self.adapter:
                    feats = self.adapter(feats)
                all_embeddings.extend(feats.cpu().tolist())
        return all_embeddings


_GLOBAL_EMBED_FN = None

def get_embedding_function(adapter_path: str = None):
    """Singleton getter for the offline CLIP embedding function."""
    global _GLOBAL_EMBED_FN
    if _GLOBAL_EMBED_FN is None or adapter_path is not None:
        _GLOBAL_EMBED_FN = LocalCLIPEmbeddingFunction(adapter_path=adapter_path)
    return _GLOBAL_EMBED_FN


def get_chroma_collection(adapter_path: str = None):
    """Initialize and return the ChromaDB collection with local CLIP embeddings."""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    embedding_fn = get_embedding_function(adapter_path=adapter_path)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )
    return client, collection


def pdf_to_images(pdf_path: str, output_dir: str, progress_cb=None) -> tuple[list[str], list[str]]:
    """Convert each page of a PDF into a high-res image file and extract lightweight text snippets."""
    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    total = len(doc)
    image_paths, page_texts = [], []

    for page_num in range(total):
        page = doc[page_num]
        mat = fitz.Matrix(IMAGE_DPI / 72, IMAGE_DPI / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        img_path = os.path.join(output_dir, f"page_{page_num + 1:04d}.jpg")
        pix.save(img_path)
        image_paths.append(img_path)
        page_texts.append(" ".join(page.get_text("text").split())[:450])
        if progress_cb and ((page_num + 1) % 5 == 0 or page_num + 1 == total):
            progress_cb("rendering", page_num + 1, total, int(((page_num + 1) / max(1, total)) * 25))

    doc.close()
    return image_paths, page_texts


def resize_image(image_path: str) -> Image.Image:
    """Resize image to cap at MAX_IMAGE_SIZE while preserving aspect ratio."""
    img = Image.open(image_path).convert("RGB")
    img.thumbnail(MAX_IMAGE_SIZE, Image.LANCZOS)
    return img


def image_to_base64(image_path: str) -> str:
    """Convert an image file to a base64 string for LLM API calls."""
    img = resize_image(image_path)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ingest_document(file_path: str, source_name: str, collection, progress_cb=None) -> int:
    """
    High-throughput ingestion pipeline for large PDFs (100+ pages) and images:
    1. Render pages + extract lightweight text snippets
    2. Batched CLIP ViT-B/32 embedding (batch_size=16)
    3. Parallel ThreadPool Supabase Storage upload
    4. Chunked ChromaDB upsert (batch_size=25)
    """
    from concurrent.futures import ThreadPoolExecutor

    ext = os.path.splitext(file_path)[1].lower()
    temp_dir = f"./temp_pages/{source_name}"

    # Step 1: Render pages
    if ext == ".pdf":
        image_paths, page_texts = pdf_to_images(file_path, temp_dir, progress_cb=progress_cb)
    elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
        os.makedirs(temp_dir, exist_ok=True)
        dest = os.path.join(temp_dir, os.path.basename(file_path))
        shutil.copy(file_path, dest)
        image_paths = [dest]
        page_texts = [""]
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    total_pages = len(image_paths)
    if total_pages == 0:
        return 0

    # Step 2: Resize & Batched CLIP Visual Encoding
    pil_images = [resize_image(p) for p in image_paths]
    embed_fn = get_embedding_function()
    embeddings: list[list[float]] = []
    embed_batch = 16
    for i in range(0, total_pages, embed_batch):
        batch_embs = embed_fn.batch_embed_images(pil_images[i:i + embed_batch], batch_size=embed_batch)
        embeddings.extend(batch_embs)
        if progress_cb:
            done = min(total_pages, i + embed_batch)
            progress_cb("embedding", done, total_pages, 25 + int((done / total_pages) * 40))

    # Step 3: Parallel Supabase Storage Upload
    cloud_urls = [""] * total_pages
    try:
        from supabase_client import upload_image_to_supabase, SUPABASE_ENABLED
        if SUPABASE_ENABLED:
            def _upload_one(idx: int):
                remote_name = f"{source_name}_page_{idx + 1:04d}.jpg"
                return idx, (upload_image_to_supabase(image_paths[idx], remote_name) or "")

            with ThreadPoolExecutor(max_workers=6) as pool:
                for completed_count, (idx, url) in enumerate(pool.map(_upload_one, range(total_pages)), start=1):
                    cloud_urls[idx] = url
                    if progress_cb and (completed_count % 5 == 0 or completed_count == total_pages):
                        progress_cb("uploading", completed_count, total_pages, 65 + int((completed_count / total_pages) * 25))
    except Exception:
        pass

    # Step 4: Chunked ChromaDB Upsert with precomputed embeddings
    ids, metadatas = [], []
    for idx, img_path in enumerate(image_paths):
        page_num = idx + 1
        ids.append(f"{source_name}_page_{page_num:04d}")
        metadatas.append({
            "source": source_name,
            "page": page_num,
            "total_pages": total_pages,
            "image_path": img_path,
            "cloud_url": cloud_urls[idx],
            "page_text": page_texts[idx],
            "file_type": ext.lstrip(".")
        })

    upsert_batch = 25
    for i in range(0, total_pages, upsert_batch):
        collection.upsert(
            ids=ids[i:i + upsert_batch],
            embeddings=embeddings[i:i + upsert_batch],
            metadatas=metadatas[i:i + upsert_batch]
        )
        if progress_cb:
            done = min(total_pages, i + upsert_batch)
            progress_cb("indexing", done, total_pages, 90 + int((done / total_pages) * 10))

    return total_pages


def get_all_sources(collection) -> list[dict]:
    """Return a summary of all indexed documents."""
    try:
        results = collection.get(include=["metadatas"])
        seen = {}
        for meta in results["metadatas"]:
            src = meta.get("source", "unknown")
            if src not in seen:
                seen[src] = meta.get("total_pages", 1)
        return [{"source": k, "pages": v} for k, v in seen.items()]
    except Exception:
        return []


def clear_collection(collection, client):
    """Delete all indexed documents (reset the knowledge base)."""
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    embedding_fn = get_embedding_function()
    return client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

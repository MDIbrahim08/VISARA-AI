# ============================================================
# Visara - Supabase Cloud Client
# Handles Cloud Storage (Document Buckets), Postgres Database,
# Query Audit Persistence, and Multi-Tenant Workspaces
# ============================================================

import os
from typing import Optional, Dict, List, Any
from config import SUPABASE_URL, SUPABASE_KEY
try:
    from config import SUPABASE_SERVICE_ROLE_KEY
except ImportError:
    SUPABASE_SERVICE_ROLE_KEY = None

# Check if credentials are configured
SUPABASE_ENABLED = bool(
    SUPABASE_URL 
    and SUPABASE_KEY 
    and not SUPABASE_URL.startswith("your_") 
    and not SUPABASE_KEY.startswith("your_")
)

_client = None
_admin_client = None

def get_supabase(admin: bool = False):
    """Singleton getter for Supabase client (standard or admin)."""
    global _client, _admin_client
    if not SUPABASE_ENABLED:
        return None

    if admin and SUPABASE_SERVICE_ROLE_KEY:
        if _admin_client is None:
            try:
                from supabase import create_client
                _admin_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
            except Exception as e:
                print(f"[Supabase Admin Warning]: {e}")
                return get_supabase(admin=False)
        return _admin_client

    if _client is None:
        try:
            from supabase import create_client
            _client = create_client(SUPABASE_URL, SUPABASE_KEY)
            print("[Supabase] Cloud client connected successfully.")
        except Exception as e:
            print(f"[Supabase Connection Warning]: {e}")
            return None
    return _client


# ── Storage Bucket Utilities ────────────────────────────────────────────────
BUCKET_NAME = "visara-documents"

def ensure_bucket_exists():
    """Ensure the documents bucket exists in Supabase Storage."""
    sp = get_supabase(admin=True)
    if not sp:
        return False
    try:
        buckets = sp.storage.list_buckets()
        bucket_names = [b.name for b in buckets]
        if BUCKET_NAME not in bucket_names:
            sp.storage.create_bucket(BUCKET_NAME, options={"public": True})
            print(f"[Supabase Storage] Created public bucket '{BUCKET_NAME}'")
        return True
    except Exception as e:
        print(f"[Supabase Storage Warning]: {e}")
        return False


def upload_image_to_supabase(local_image_path: str, remote_filename: str) -> Optional[str]:
    """
    Upload a rasterized page image to Supabase Storage.
    Returns the public URL of the uploaded image.
    """
    sp = get_supabase(admin=True)
    if not sp:
        return None
    try:
        ensure_bucket_exists()
        with open(local_image_path, "rb") as f:
            sp.storage.from_(BUCKET_NAME).upload(
                path=remote_filename,
                file=f,
                file_options={"content-type": "image/jpeg", "upsert": "true"}
            )
        # Get public URL
        public_url = sp.storage.from_(BUCKET_NAME).get_public_url(remote_filename)
        return public_url
    except Exception as e:
        print(f"[Supabase Upload Warning] {remote_filename}: {e}")
        return None


# ── Database & Telemetry Persistence ─────────────────────────────────────────
def log_query_to_supabase(
    query: str,
    workspace: str,
    retrieval_ms: float,
    generation_ms: float,
    total_ms: float,
    top_score: float,
    num_chunks: int,
    model_used: str,
    adapted: bool = False
):
    """Log query event to Supabase Postgres database."""
    sp = get_supabase(admin=True)
    if not sp:
        return False
    try:
        data = {
            "query": query,
            "workspace": workspace,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
            "top_score": top_score,
            "num_chunks": num_chunks,
            "model_used": model_used,
            "adapted": adapted
        }
        sp.table("visara_query_logs").insert(data).execute()
        return True
    except Exception as e:
        # Table might not exist yet; fails gracefully
        return False


def get_supabase_telemetry() -> Optional[Dict[str, Any]]:
    """Retrieve telemetry metrics from Supabase database."""
    sp = get_supabase()
    if not sp:
        return None
    try:
        res = sp.table("visara_query_logs").select("*").order("id", desc=True).limit(10).execute()
        return {"cloud_logs": res.data}
    except Exception:
        return None


def save_chat_message_to_supabase(
    session_id: str,
    query: str,
    answer: str,
    citations: List[Dict[str, Any]],
    model_used: str,
    user_id: str = "Md Ibrahim"
) -> bool:
    """Persist user chat conversation turn to Supabase."""
    sp = get_supabase(admin=True)
    if not sp:
        return False
    try:
        import json
        payload = {
            "session_id": session_id,
            "user_id": user_id,
            "query": query,
            "answer": answer,
            "citations": json.dumps(citations),
            "model_used": model_used,
        }
        sp.table("visara_chat_history").insert(payload).execute()
        return True
    except Exception:
        return False


def get_chat_history_from_supabase(session_id: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
    """Fetch stored user chat turns from Supabase (falls back to visara_query_logs if needed)."""
    sp = get_supabase(admin=True)
    if not sp:
        return []
    try:
        q = sp.table("visara_chat_history").select("*").order("id", desc=False).limit(limit)
        if session_id:
            q = q.eq("session_id", session_id)
        res = q.execute()
        return res.data or []
    except Exception:
        return []


def delete_chat_history_from_supabase(session_id: Optional[str] = None) -> bool:
    """Delete persisted user chat history for a session from Supabase."""
    sp = get_supabase(admin=True)
    if not sp:
        return False
    try:
        if session_id:
            sp.table("visara_chat_history").delete().eq("session_id", session_id).execute()
        else:
            sp.table("visara_chat_history").delete().neq("id", 0).execute()
        return True
    except Exception:
        return False

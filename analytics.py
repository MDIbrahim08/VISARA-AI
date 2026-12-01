# ============================================================
# Visara - Analytics & Observability Engine
# Enterprise Telemetry, Query Latency, and Retrieval Monitoring
# ============================================================

import os
import sqlite3
import time
import json
from datetime import datetime
from typing import Dict, List, Any

DB_PATH = os.path.join(os.path.dirname(__file__), "visara_telemetry.db")


def init_db():
    """Initialize the telemetry SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            query TEXT NOT NULL,
            workspace TEXT NOT NULL,
            retrieval_ms REAL NOT NULL,
            generation_ms REAL NOT NULL,
            total_ms REAL NOT NULL,
            top_score REAL NOT NULL,
            num_chunks INTEGER NOT NULL,
            model_used TEXT NOT NULL,
            adapted BOOLEAN DEFAULT 0
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            workspace TEXT NOT NULL,
            epochs INTEGER NOT NULL,
            final_loss REAL NOT NULL,
            recall_at_1 REAL NOT NULL,
            recall_at_3 REAL NOT NULL,
            mrr REAL NOT NULL,
            duration_s REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_query_event(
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
    """Log an end-to-end query event for SaaS observability."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO query_logs 
            (query, workspace, retrieval_ms, generation_ms, total_ms, top_score, num_chunks, model_used, adapted)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (query, workspace, retrieval_ms, generation_ms, total_ms, top_score, num_chunks, model_used, int(adapted)))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[Analytics Error] Could not log query event: {e}")

    # Also sync with Supabase Cloud if configured
    try:
        from supabase_client import log_query_to_supabase
        log_query_to_supabase(
            query=query,
            workspace=workspace,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            top_score=top_score,
            num_chunks=num_chunks,
            model_used=model_used,
            adapted=adapted
        )
    except Exception:
        pass


def log_training_event(
    workspace: str,
    epochs: int,
    final_loss: float,
    recall_at_1: float,
    recall_at_3: float,
    mrr: float,
    duration_s: float
):
    """Log a fine-tuning run event."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO training_logs 
            (workspace, epochs, final_loss, recall_at_1, recall_at_3, mrr, duration_s)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (workspace, epochs, final_loss, recall_at_1, recall_at_3, mrr, duration_s))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[Analytics Error] Could not log training event: {e}")


def get_telemetry_summary() -> Dict[str, Any]:
    """Return high-level SaaS operational metrics."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Query count & averages
    cursor.execute("""
        SELECT 
            COUNT(*), 
            AVG(total_ms), 
            AVG(retrieval_ms), 
            AVG(generation_ms),
            AVG(top_score)
        FROM query_logs
    """)
    row = cursor.fetchone()
    total_queries = row[0] or 0
    avg_total_ms = round(row[1] or 0, 1)
    avg_retrieval_ms = round(row[2] or 0, 1)
    avg_gen_ms = round(row[3] or 0, 1)
    avg_score = round(row[4] or 0, 1)

    # Recent queries
    cursor.execute("""
        SELECT query, workspace, total_ms, top_score, timestamp, model_used
        FROM query_logs
        ORDER BY id DESC
        LIMIT 10
    """)
    recent = [
        {
            "query": r[0],
            "workspace": r[1],
            "latency_ms": r[2],
            "score": r[3],
            "time": r[4],
            "model": r[5]
        }
        for r in cursor.fetchall()
    ]

    # Training runs
    cursor.execute("""
        SELECT workspace, epochs, final_loss, recall_at_1, recall_at_3, mrr, duration_s, timestamp
        FROM training_logs
        ORDER BY id DESC
        LIMIT 5
    """)
    training_runs = [
        {
            "workspace": r[0],
            "epochs": r[1],
            "loss": round(r[2], 4),
            "recall_1": round(r[3] * 100, 1),
            "recall_3": round(r[4] * 100, 1),
            "mrr": round(r[5], 3),
            "duration": round(r[6], 1),
            "time": r[7]
        }
        for r in cursor.fetchall()
    ]

    conn.close()
    return {
        "total_queries": total_queries,
        "avg_total_ms": avg_total_ms,
        "avg_retrieval_ms": avg_retrieval_ms,
        "avg_gen_ms": avg_gen_ms,
        "avg_score": avg_score,
        "recent_queries": recent,
        "training_runs": training_runs
    }

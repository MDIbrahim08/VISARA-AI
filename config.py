# ============================================================
# Visara - Configuration
# Project: Multimodal RAG System for Image-Based Knowledge Retrieval
# Student: Md Ibrahim | USN: CU23BCA0035A
# ============================================================

import os
from dotenv import load_dotenv

load_dotenv()

# --- OpenRouter API (Loaded securely from .env) ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_API_KEY_GEMMA = os.getenv("OPENROUTER_API_KEY_GEMMA", OPENROUTER_API_KEY)
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# --- Supabase Cloud Configuration (Loaded securely from .env) ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

# --- Vision LLM Model (Free on OpenRouter) ---
VISION_MODEL = "nvidia/nemotron-3.5-super-vl:free"

# --- Embedding Model (Runs locally, 100% free) ---
EMBEDDING_MODEL = "clip-ViT-B-32"  # From sentence-transformers

# --- Vector Database Settings ---
CHROMA_PERSIST_DIR = "./visara_db"     # Local ChromaDB storage
COLLECTION_NAME = "visara_visual_knowledge"

# --- RAG Settings ---
TOP_K_RESULTS = 3          # Number of visual chunks to retrieve
IMAGE_DPI = 150            # PDF to image render quality (higher = better but slower)
MAX_IMAGE_SIZE = (1024, 1024)  # Resize cap before sending to LLM

# --- App Branding ---
APP_NAME = "Visara"
APP_TAGLINE = "See deeper. Know faster."
APP_VERSION = "v1.0.0"
STUDENT_NAME = "Md Ibrahim"
STUDENT_USN = "CU23BCA0035A"

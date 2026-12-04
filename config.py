import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ─────────────────────────────────────────────────────────
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

# ── Models ───────────────────────────────────────────────────────────
LLM_MODEL = "mistral-small-latest"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── ChromaDB ─────────────────────────────────────────────────────────
CHROMA_DB_PATH = "./data/chromadb"
COLLECTION_NAME = "medical_papers"

# ── Chunking ─────────────────────────────────────────────────────────
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ── RAG ──────────────────────────────────────────────────────────────
TOP_K_RESULTS = 5

# ── Paths ─────────────────────────────────────────────────────────────
PAPERS_DIR = "./data/papers"
OUTPUTS_DIR = "./outputs"

# ── API ───────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
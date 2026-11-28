
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Embedding configuration
EMBEDDING_PROVIDER = os.getenv(
    "EMBEDDING_PROVIDER",
    "local"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

# LLM configuration
LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "ollama"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:7b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

# ChromaDB configuration
CHROMA_PATH = os.getenv(
    "CHROMA_PATH",
    "data/chroma_db"
)

CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "aura_knowledge"
)

# Upload configuration
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

CHROMA_DIR = PROJECT_ROOT / CHROMA_PATH

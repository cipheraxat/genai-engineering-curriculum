import os
from pathlib import Path

from dotenv import load_dotenv

LAB_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(LAB_ROOT / ".env")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "openai/gpt-4o-mini")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "openai/text-embedding-3-small")

DOCS_DIR = LAB_ROOT / "data" / "sample_docs"
CHROMA_DIR = LAB_ROOT / "storage" / "chroma"
COLLECTION_NAME = "golden_rag"
SIMILARITY_THRESHOLD = 0.35  # cosine distance; tune on your golden set

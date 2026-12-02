import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths (never modifies original dataset files)
BASE_DIR = Path(__file__).resolve().parent
DATABASE_SRC = BASE_DIR / "database" / "mwi_enterprise.db"
DOCUMENTS_DIR = BASE_DIR / "documents"
EMAILS_DIR = BASE_DIR / "emails"
SLACK_DIR = BASE_DIR / "slack"
LOGS_DIR = BASE_DIR / "logs"

# Build artifacts directory
PROCESSED_DIR = BASE_DIR / "processed"
WORKING_DB_PATH = PROCESSED_DIR / "mwi_working.db"
CHROMA_DIR = PROCESSED_DIR / "chroma_db"
BM25_PATH = PROCESSED_DIR / "bm25_data.pkl"

# Models
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHROMA_COLLECTION = "mwi_knowledge"

# Chunking parameters
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
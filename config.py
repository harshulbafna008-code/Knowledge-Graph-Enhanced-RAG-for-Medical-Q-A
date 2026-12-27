"""
Central config. Fill in your own values via a .env file (recommended)
or edit directly here for quick local testing.
"""
import os
from pathlib import Path
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

# --- Neo4j ---
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j+s://<your-instance>.databases.neo4j.io")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "<your-password>")

# --- LLM ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "llama3.1:8b"

# --- QuickUMLS (only needed once you have real UMLS access) ---
QUICKUMLS_PATH = os.getenv("QUICKUMLS_PATH", "./quickumls_data")

# --- Vector store ---
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"

# --- Evaluation ---
SAMPLE_SIZE_PER_DATASET = 50  # don't run full test sets through paid APIs
RANDOM_SEED = 42

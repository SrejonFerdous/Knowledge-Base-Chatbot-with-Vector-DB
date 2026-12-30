"""All settings in one place. Values can be overridden in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# --- Book ---
API_URL = "https://bn.wikisource.org/w/api.php"
BOOK_PAGE = "সিরাজদ্দৌলা (অক্ষয়কুমার মৈত্রেয়, ১৯০২)"
BOOK_TITLE = "সিরাজদ্দৌলা"
BOOK_AUTHOR = "অক্ষয়কুমার মৈত্রেয়"
# The preface has no subpage: it sits on the main page, at these scan pages.
FRONT_MATTER = {"title": "অবতরণিকা", "scan_pages": range(7, 13)}
# The 1902 edition misprints the 28th chapter's number as অষ্টাদশ (18th).
NUMBER_FIXES = {"সিরাজদ্দৌলার কি হইল?": "অষ্টাবিংশ পরিচ্ছেদ"}
BOOK_JSON = ROOT / "data" / "book.json"
HTML_CACHE = ROOT / "storage" / "html"

# --- Chunking (characters) ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# --- Embeddings and vector store ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
INDEX_DIR = ROOT / "storage" / "faiss"
TOP_K = int(os.getenv("TOP_K", "6"))  # passages by meaning
KEYWORD_K = int(os.getenv("KEYWORD_K", "3"))  # extra passages by exact words

# --- LLM ---
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

"""Application settings. Every value can be overridden by an environment variable or .env."""
import os

from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))  # must run before the class body reads the environment


def _path(name, default):
    return os.path.join(BASE_DIR, os.environ.get(name, default))


def _flag(name, default="false"):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY")
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", "5001"))
    DEBUG = _flag("DEBUG")

    MODEL_DIR = _path("MODEL_DIR", "models/v2")
    INDEX_DIR = _path("INDEX_DIR", "data/knowledge_index_v2")
    HISTORY_DB = _path("HISTORY_DB", "data/history_v2.db")

    UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
    HEATMAP_FOLDER = os.path.join(BASE_DIR, "static", "heatmaps")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
    LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()  # gemini, ollama or none
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
    OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _detect_project_root() -> Path:
    file_path = Path(__file__).resolve()
    candidates = [
        file_path.parents[2] if len(file_path.parents) > 2 else file_path.parent,
        Path.cwd(),
        Path.cwd().parent,
        file_path.parents[1] if len(file_path.parents) > 1 else file_path.parent,
    ]
    for candidate in candidates:
        if (candidate / ".env.example").exists() or (candidate / "data").exists():
            return candidate
    return Path.cwd()


PROJECT_ROOT = _detect_project_root()


def _load_dotenv(path: Path) -> None:
    """Load a small .env file without requiring an extra dependency."""
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env(name: str, default: str | None = None) -> str | None:
    return os.getenv(name, os.getenv(f"AI_DOC_{name}", default))


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_list(name: str, default: list[str]) -> list[str]:
    value = _env(name)
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def _resolve_path(value: str | None, default: Path) -> Path:
    path = Path(value) if value else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _resolve_database_url(value: str | None, default: str) -> str:
    if not value:
        return default
    sqlite_prefix = "sqlite:///"
    if not value.startswith(sqlite_prefix):
        return value
    raw_path = value.replace(sqlite_prefix, "", 1)
    db_path = Path(raw_path)
    if db_path.is_absolute():
        return value
    return f"{sqlite_prefix}{PROJECT_ROOT / db_path}"


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_env: str
    log_level: str
    upload_dir: Path
    chroma_dir: Path
    sqlite_dir: Path
    database_url: str
    chroma_collection: str
    vector_store_backend: str
    embedding_provider: str
    local_embedding_model: str
    openai_api_key: str | None
    openai_base_url: str
    openai_embedding_model: str
    llm_provider: str
    llm_api_key: str | None
    llm_base_url: str
    llm_model: str
    llm_temperature: float
    mock_llm_if_no_key: bool
    demo_username: str
    demo_password: str
    enable_graphrag: bool
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    chunk_size: int
    chunk_overlap: int
    max_upload_mb: int
    cors_origins: list[str]

    def ensure_paths(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    _load_dotenv(PROJECT_ROOT / ".env")

    upload_dir = _resolve_path(_env("UPLOAD_DIR"), PROJECT_ROOT / "data" / "uploads")
    chroma_dir = _resolve_path(_env("CHROMA_DIR"), PROJECT_ROOT / "data" / "chroma")
    sqlite_dir = _resolve_path(_env("SQLITE_DIR"), PROJECT_ROOT / "data" / "sqlite")
    default_database_url = f"sqlite:///{sqlite_dir / 'app.db'}"
    database_url = _resolve_database_url(_env("DATABASE_URL"), default_database_url)
    openai_api_key = _env("OPENAI_API_KEY")

    settings = Settings(
        app_name=_env("APP_NAME", "AI Document Intelligence Platform") or "AI Document Intelligence Platform",
        app_env=_env("APP_ENV", "local") or "local",
        log_level=_env("LOG_LEVEL", "INFO") or "INFO",
        upload_dir=upload_dir,
        chroma_dir=chroma_dir,
        sqlite_dir=sqlite_dir,
        database_url=database_url,
        chroma_collection=_env("CHROMA_COLLECTION", "document_chunks") or "document_chunks",
        vector_store_backend=(_env("VECTOR_STORE_BACKEND", "chroma") or "chroma").lower(),
        embedding_provider=(_env("EMBEDDING_PROVIDER", "local") or "local").lower(),
        local_embedding_model=_env(
            "EMBEDDING_MODEL",
            _env("LOCAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        )
        or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        openai_api_key=openai_api_key,
        openai_base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1")
        or "https://api.openai.com/v1",
        openai_embedding_model=_env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        or "text-embedding-3-small",
        llm_provider=(_env("LLM_PROVIDER", "openai-compatible") or "openai-compatible").lower(),
        llm_api_key=_env("LLM_API_KEY", openai_api_key),
        llm_base_url=_env("LLM_BASE_URL", _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        or "https://api.openai.com/v1",
        llm_model=_env("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
        mock_llm_if_no_key=_env_bool("MOCK_LLM_IF_NO_KEY", True),
        demo_username=_env("DEMO_USERNAME", "admin") or "admin",
        demo_password=_env("DEMO_PASSWORD", "admin123") or "admin123",
        enable_graphrag=_env_bool("ENABLE_GRAPHRAG", False),
        neo4j_uri=_env("NEO4J_URI", "bolt://localhost:7687") or "bolt://localhost:7687",
        neo4j_username=_env("NEO4J_USERNAME", "neo4j") or "neo4j",
        neo4j_password=_env("NEO4J_PASSWORD", "password") or "password",
        chunk_size=_env_int("CHUNK_SIZE", 900),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", 50),
        cors_origins=_env_list("CORS_ORIGINS", ["http://localhost:8501", "http://127.0.0.1:8501"]),
    )
    settings.ensure_paths()
    return settings

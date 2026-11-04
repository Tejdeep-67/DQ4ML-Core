import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = BACKEND_DIR.parent


@dataclass
class Settings:
    data_dir: str = field(default_factory=lambda: os.environ.get("DQ4ML_DATA_DIR", str(BACKEND_DIR / "data")))
    database_url: str = field(default_factory=lambda: os.environ.get("DQ4ML_DATABASE_URL", ""))
    samples_dir: str = field(default_factory=lambda: os.environ.get("DQ4ML_SAMPLES_DIR", str(REPO_DIR / "data" / "samples")))
    cors_origins: list = field(default_factory=lambda: [o.strip() for o in os.environ.get(
        "DQ4ML_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()])
    log_level: str = field(default_factory=lambda: os.environ.get("DQ4ML_LOG_LEVEL", "INFO"))

    def db_url(self):
        return self.database_url or f"sqlite:///{Path(self.data_dir) / 'dq4ml.sqlite'}"

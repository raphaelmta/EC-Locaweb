"""
Configuração centralizada do agente AIOps Locaweb.

Gerencia credenciais GCP, caminhos de dados e parâmetros dos modelos.
"""

import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

# ── Resolve .env ────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(_ENV_PATH)


# ── GCP Credentials ────────────────────────────────────────────────────────
def setup_credentials() -> None:
    """Configura credenciais GCP de forma inteligente.

    Prioridade:
      1. ``SERVICE_ACCOUNT_JSON`` (JSON inline) → salva em tempfile
      2. ``GOOGLE_APPLICATION_CREDENTIALS`` → resolve caminho relativo
      3. Fallback: ``service_account.json`` na raiz do projeto
    """
    # Opção 1 — JSON inline (environments CI/CD)
    raw_json = os.getenv("SERVICE_ACCOUNT_JSON", "")
    if raw_json.strip().startswith("{"):
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        tmp.write(raw_json)
        tmp.close()
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = tmp.name
        _set_project_from_json(raw_json)
        return

    # Opção 2 — path na env var
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    if cred_path:
        resolved = Path(cred_path)
        if not resolved.is_absolute():
            resolved = _PROJECT_ROOT / resolved
        if resolved.exists():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(resolved)
            _set_project_from_file(resolved)
            return

    # Opção 3 — fallback padrão
    fallback = _PROJECT_ROOT / "service_account.json"
    if fallback.exists():
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(fallback)
        _set_project_from_file(fallback)


def _set_project_from_json(raw: str) -> None:
    try:
        data = json.loads(raw)
        if "project_id" in data:
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", data["project_id"])
    except json.JSONDecodeError:
        pass


def _set_project_from_file(path: Path) -> None:
    try:
        data = json.loads(path.read_text())
        if "project_id" in data:
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", data["project_id"])
    except (json.JSONDecodeError, OSError):
        pass


# ── Data Config ─────────────────────────────────────────────────────────────
DATA_SOURCE = os.getenv("DATA_SOURCE", "csv")
DATA_PATH = os.getenv(
    "DATA_PATH",
    str(_PROJECT_ROOT / "assesment" / "Material Locaweb" / "LW-DATASET.xlsx"),
)

# ── Oracle Config ───────────────────────────────────────────────────────────
ORACLE_DSN = os.getenv("ORACLE_DSN", "")
ORACLE_USER = os.getenv("ORACLE_USER", "")
ORACLE_PASSWORD = os.getenv("ORACLE_PASSWORD", "")

# ── BigQuery Config ─────────────────────────────────────────────────────────
BQ_DATASET = os.getenv("BQ_DATASET", "")
BQ_TABLE = os.getenv("BQ_TABLE", "")

# ── Model Config ────────────────────────────────────────────────────────────
MODEL_LLM = "gemini-3.1-flash-lite"  # LLM para o agente
MODEL_DATA_DIR = _PROJECT_ROOT / "data" / "processed"
MODEL_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ── Web Config ──────────────────────────────────────────────────────────────
WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0")
WEB_PORT = int(os.getenv("WEB_PORT", "8080"))

# ── SLA Limits (horas) ─────────────────────────────────────────────────────
SLA_LIMITS_HOURS: dict[int, int] = {
    1: 4,   # Crítica  → até 4h
    2: 4,   # Alta     → até 4h
    3: 12,  # Média    → até 12h
    4: 24,  # Baixa    → até 24h
    5: 96,  # Muito Baixa → até 96h
}

# ── KPI Targets (OLA violados no ano) ──────────────────────────────────────
KPI_OLA_TARGETS: dict[int, list[dict]] = {
    2: [  # Alta
        {"max": 30, "atingimento": 150},
        {"max": 35, "atingimento": 125},
        {"max": 39, "atingimento": 100},
        {"max": 45, "atingimento": 75},
        {"max": 53, "atingimento": 50},
        {"max": float("inf"), "atingimento": 0},
    ],
    3: [  # Média
        {"max": 200, "atingimento": 150},
        {"max": 230, "atingimento": 125},
        {"max": 263, "atingimento": 100},
        {"max": 290, "atingimento": 75},
        {"max": 320, "atingimento": 50},
        {"max": float("inf"), "atingimento": 0},
    ],
}

# ── KPI Volume Targets (volume anual) ──────────────────────────────────────
KPI_VOLUME_TARGETS: dict[int, list[dict]] = {
    2: [  # Alta
        {"max": 4584, "atingimento": 150},
        {"max": 5388, "atingimento": 125},
        {"max": 6168, "atingimento": 100},
        {"max": 6252, "atingimento": 75},
        {"max": 6336, "atingimento": 50},
        {"max": float("inf"), "atingimento": 0},
    ],
    3: [  # Média
        {"max": 19488, "atingimento": 150},
        {"max": 22116, "atingimento": 125},
        {"max": 22524, "atingimento": 100},
        {"max": 23892, "atingimento": 75},
        {"max": 24276, "atingimento": 50},
        {"max": float("inf"), "atingimento": 0},
    ],
}

# Inicializa credenciais no import
setup_credentials()

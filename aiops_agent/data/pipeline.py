"""
Pipeline de ingestão e preparação de dados.

Orquestra conector → limpeza → tipagem → cache em memória.
"""

import logging
from typing import Optional

import pandas as pd

from ..config import DATA_PATH, DATA_SOURCE, ORACLE_DSN, ORACLE_USER, ORACLE_PASSWORD
from ..config import BQ_DATASET, BQ_TABLE
from .connectors import get_connector

logger = logging.getLogger(__name__)

# Cache global do DataFrame carregado
_CACHED_DF: Optional[pd.DataFrame] = None


def load_data(
    source: Optional[str] = None,
    path_or_query: str = "",
    force_reload: bool = False,
) -> pd.DataFrame:
    """Carrega e prepara os dados de incidentes.

    Args:
        source: Tipo de fonte ('csv', 'oracle', 'bigquery').
                Se None, usa a variável de ambiente DATA_SOURCE.
        path_or_query: Caminho do arquivo ou query SQL.
        force_reload: Se True, ignora o cache e recarrega.

    Returns:
        DataFrame limpo e tipado com os dados de incidentes.
    """
    global _CACHED_DF

    if _CACHED_DF is not None and not force_reload:
        logger.info("Usando dados em cache (%d registros)", len(_CACHED_DF))
        return _CACHED_DF

    src = source or DATA_SOURCE

    # Resolve connector kwargs
    kwargs = {}
    if src == "csv":
        kwargs["path"] = path_or_query or DATA_PATH
    elif src == "oracle":
        kwargs.update(dsn=ORACLE_DSN, user=ORACLE_USER, password=ORACLE_PASSWORD)
    elif src == "bigquery":
        kwargs.update(
            project="",  # uses default from credentials
            dataset=BQ_DATASET,
            table=BQ_TABLE,
        )

    connector = get_connector(src, **kwargs)
    raw_df = connector.load(path_or_query if src != "csv" else "")

    # Limpa e tipa
    df = _clean_data(raw_df)
    _CACHED_DF = df

    logger.info("Pipeline completo: %d registros prontos", len(df))
    return df


def get_cached_data() -> Optional[pd.DataFrame]:
    """Retorna os dados em cache, ou None se não carregados."""
    return _CACHED_DF


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa e tipa o DataFrame bruto.

    Operações:
      - Normaliza nomes de colunas
      - Converte datas para datetime
      - Extrai prioridade numérica
      - Converte duração para float (segundos)
      - Trata valores ausentes
    """
    df = df.copy()

    # ── Normaliza nomes ─────────────────────────────────────────────────
    col_map = {
        "Número": "numero",
        "Prioridade": "prioridade",
        "Produto": "produto",
        "Categoria": "categoria",
        "Subcategoria": "subcategoria",
        "Grupo designado": "grupo_designado",
        "Item de configuração": "item_configuracao",
        "Aberto": "aberto",
        "Resolvido": "resolvido",
        "Encerrado": "encerrado",
        "Duração": "duracao",
        "Código de fechamento": "codigo_fechamento",
        "Descrição resumida": "descricao_resumida",
        "Solução": "solucao",
        "Aberto por": "aberto_por",
        "Incidente Pai": "incidente_pai",
        "Status": "status",
        "Entrou para KPI?": "entrou_kpi",
        "KPI Violado?": "kpi_violado",
    }
    df = df.rename(columns=col_map)

    # ── Datas ───────────────────────────────────────────────────────────
    for col in ["aberto", "resolvido", "encerrado"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ── Prioridade numérica ─────────────────────────────────────────────
    if "prioridade" in df.columns:
        df["prioridade_num"] = (
            df["prioridade"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
            .astype(float)
        )

    # ── Duração em segundos → float ─────────────────────────────────────
    if "duracao" in df.columns:
        df["duracao"] = pd.to_numeric(df["duracao"], errors="coerce")

    # ── Booleanos ───────────────────────────────────────────────────────
    for col in ["entrou_kpi", "kpi_violado"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.upper()
                .str.strip()
                .map({"SIM": True, "NAO": False, "N/A": False, "NAN": False})
            )

    # ── Strings → strip + fillna ────────────────────────────────────────
    str_cols = [
        "numero", "prioridade", "produto", "categoria", "subcategoria",
        "grupo_designado", "item_configuracao", "codigo_fechamento",
        "descricao_resumida", "solucao", "aberto_por", "incidente_pai", "status",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": "", "None": "", "N/A": ""})

    # ── Ordena por data de abertura ─────────────────────────────────────
    if "aberto" in df.columns:
        df = df.sort_values("aberto").reset_index(drop=True)

    logger.info(
        "Dados limpos: %d registros, %d colunas, período: %s → %s",
        len(df),
        len(df.columns),
        df["aberto"].min() if "aberto" in df.columns else "N/A",
        df["aberto"].max() if "aberto" in df.columns else "N/A",
    )

    return df

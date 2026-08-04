"""
Engenharia de features para os modelos preditivos.

Transforma o DataFrame limpo em features numéricas prontas para ML.
"""

import logging
import threading
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from ..config import SLA_LIMITS_HOURS

logger = logging.getLogger(__name__)

# Cache de label encoders para reuso, protegido por lock: build_features roda
# em paralelo (uma thread por painel do dashboard).
_ENCODERS: dict[str, LabelEncoder] = {}
_ENCODERS_LOCK = threading.Lock()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Constrói todas as features a partir do DataFrame limpo.

    Args:
        df: DataFrame com colunas normalizadas (output do pipeline).

    Returns:
        DataFrame com features adicionais para os modelos.
    """
    df = df.copy()

    # ── Features temporais ──────────────────────────────────────────────
    if "aberto" in df.columns and pd.api.types.is_datetime64_any_dtype(df["aberto"]):
        df["hora_abertura"] = df["aberto"].dt.hour
        df["dia_semana"] = df["aberto"].dt.dayofweek  # 0=Mon, 6=Sun
        df["mes"] = df["aberto"].dt.month
        df["dia_mes"] = df["aberto"].dt.day
        df["semana_ano"] = df["aberto"].dt.isocalendar().week.astype(int)
        df["is_weekend"] = df["dia_semana"].isin([5, 6]).astype(int)
        df["is_business_hours"] = (
            (df["hora_abertura"] >= 8) & (df["hora_abertura"] < 18)
        ).astype(int)
        df["data_abertura"] = df["aberto"].dt.date

    # ── Features de duração e SLA ───────────────────────────────────────
    if "duracao" in df.columns and "prioridade_num" in df.columns:
        df["duracao_horas"] = df["duracao"] / 3600.0
        df["sla_limit_horas"] = df["prioridade_num"].map(SLA_LIMITS_HOURS)
        df["sla_ratio"] = np.where(
            df["sla_limit_horas"] > 0,
            df["duracao_horas"] / df["sla_limit_horas"],
            0.0,
        )
        df["sla_violado_calc"] = (df["sla_ratio"] > 1.0).astype(int)

    # ── Features categóricas ────────────────────────────────────────────
    if "aberto_por" in df.columns:
        df["is_monitoramento"] = (
            df["aberto_por"].str.lower().str.contains("monitoramento", na=False)
        ).astype(int)

    if "incidente_pai" in df.columns:
        df["is_child_incident"] = (
            df["incidente_pai"].str.len() > 0
        ).astype(int)

    if "status" in df.columns:
        df["is_sem_intervencao"] = (
            df["status"].str.lower().str.contains("sem intervenção", na=False)
        ).astype(int)

    # ── Label Encoding ──────────────────────────────────────────────────
    for col in ["categoria", "produto", "grupo_designado", "subcategoria"]:
        if col in df.columns:
            enc_col = f"{col}_encoded"
            df[enc_col] = _label_encode(col, df[col])

    # ── Rolling features (volume temporal) ──────────────────────────────
    if "data_abertura" in df.columns:
        daily = df.groupby("data_abertura").size().reset_index(name="daily_count")
        daily["data_abertura"] = pd.to_datetime(daily["data_abertura"])
        daily = daily.sort_values("data_abertura")

        daily["rolling_7d_count"] = (
            daily["daily_count"].rolling(window=7, min_periods=1).sum()
        )
        daily["rolling_30d_count"] = (
            daily["daily_count"].rolling(window=30, min_periods=1).sum()
        )
        daily["lag_1d_count"] = daily["daily_count"].shift(1).fillna(0)
        daily["lag_7d_count"] = daily["daily_count"].shift(7).fillna(0)

        # Tendência de 7 dias (slope linear)
        daily["trend_7d"] = (
            daily["daily_count"]
            .rolling(window=7, min_periods=3)
            .apply(_linear_slope, raw=True)
        )

        # Merge de volta ao DataFrame principal
        df["data_abertura"] = pd.to_datetime(df["data_abertura"])
        rolling_cols = [
            "data_abertura", "daily_count",
            "rolling_7d_count", "rolling_30d_count",
            "lag_1d_count", "lag_7d_count", "trend_7d",
        ]
        df = df.merge(daily[rolling_cols], on="data_abertura", how="left")

    logger.info("Features construídas: %d colunas", len(df.columns))
    return df


def build_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega o DataFrame em série temporal diária.

    Args:
        df: DataFrame com coluna 'data_abertura' ou 'aberto'.

    Returns:
        DataFrame com colunas ['ds', 'y'] pronto para Prophet.
    """
    if "data_abertura" not in df.columns:
        if "aberto" in df.columns:
            df["data_abertura"] = df["aberto"].dt.date
        else:
            raise ValueError("DataFrame não contém coluna de data")

    daily = (
        df.groupby("data_abertura")
        .size()
        .reset_index(name="y")
    )
    daily.columns = ["ds", "y"]
    daily["ds"] = pd.to_datetime(daily["ds"])
    daily = daily.sort_values("ds").reset_index(drop=True)

    return daily


def trim_to_dense_period(
    daily: pd.DataFrame,
    date_col: str = "ds",
    min_dias: int = 60,
) -> pd.DataFrame:
    """Recorta a série ao trecho final sem lacunas de dias.

    O dataset da Locaweb cobre 2023-2025, mas 2023 e 2024 somam apenas 732
    registros esparsos (dias isolados, 1-3 incidentes) contra ~122 mil em
    2025. Treinar sobre os dois regimes faz o modelo aprender a média entre
    eles e prever ~85 onde o real é ~755. Aqui ficamos só com a janela
    contígua mais recente, que é o regime operacional de fato vigente.

    Args:
        daily: Série diária ordenada, com uma coluna de data.
        date_col: Nome da coluna de data.
        min_dias: Se o trecho denso for menor que isso, devolve a série
            original — melhor treinar com ruído do que com quase nada.

    Returns:
        Sub-série contígua (cópia), ou a série original se o recorte for curto.
    """
    if date_col not in daily.columns or len(daily) < 2:
        return daily

    s = daily.sort_values(date_col).reset_index(drop=True)
    datas = pd.to_datetime(s[date_col])

    # Índice logo após a última lacuna (diferença > 1 dia).
    gaps = datas.diff().dt.days.gt(1)
    inicio = int(gaps[::-1].idxmax()) if gaps.any() else 0

    recorte = s.iloc[inicio:].reset_index(drop=True)

    if len(recorte) < min_dias:
        logger.warning(
            "Trecho denso tem apenas %d dias (< %d); mantendo a série completa de %d dias.",
            len(recorte), min_dias, len(s),
        )
        return s

    if inicio > 0:
        logger.info(
            "Série recortada ao período denso: %d → %d dias (a partir de %s).",
            len(s), len(recorte), recorte[date_col].iloc[0],
        )
    return recorte


def build_daily_series_by(
    df: pd.DataFrame,
    group_col: str,
) -> dict[str, pd.DataFrame]:
    """Agrega em séries temporais diárias por grupo.

    Args:
        df: DataFrame com features.
        group_col: Coluna para agrupar (ex: 'categoria', 'grupo_designado').

    Returns:
        Dict mapeando valor do grupo → DataFrame Prophet-ready.
    """
    result = {}
    if group_col not in df.columns:
        return result

    for group_val, group_df in df.groupby(group_col):
        if len(group_df) < 30:  # ignora grupos com poucos dados
            continue
        series = build_daily_series(group_df)
        result[str(group_val)] = series

    return result


def get_feature_columns() -> list[str]:
    """Retorna a lista de features numéricas para os modelos."""
    return [
        "prioridade_num",
        "hora_abertura",
        "dia_semana",
        "mes",
        "dia_mes",
        "is_weekend",
        "is_business_hours",
        "is_monitoramento",
        "is_child_incident",
        "is_sem_intervencao",
        "categoria_encoded",
        "produto_encoded",
        "grupo_designado_encoded",
        "rolling_7d_count",
        "rolling_30d_count",
        "lag_1d_count",
        "lag_7d_count",
        "trend_7d",
    ]


def _label_encode(name: str, series: pd.Series) -> pd.Series:
    """Aplica Label Encoding com cache do encoder."""
    enc = _ENCODERS.get(name)

    if enc is None:
        # O cache é compartilhado entre as threads que geram os gráficos do
        # dashboard em paralelo. Publicar o encoder antes do fit fazia outra
        # thread pegá-lo sem `classes_` e estourar AttributeError.
        with _ENCODERS_LOCK:
            enc = _ENCODERS.get(name)
            if enc is None:
                novo = LabelEncoder()
                # Fit com todos os valores únicos (incluindo vazio)
                novo.fit(series.fillna("_DESCONHECIDO_").unique())
                _ENCODERS[name] = novo  # publicado somente após o fit
                enc = novo
    filled = series.fillna("_DESCONHECIDO_")
    # Handle unseen labels
    known = set(enc.classes_)
    safe = filled.apply(lambda x: x if x in known else "_DESCONHECIDO_")
    return pd.Series(enc.transform(safe), index=series.index)


def _linear_slope(values: np.ndarray) -> float:
    """Calcula o slope de uma regressão linear simples."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n)
    slope = (n * np.sum(x * values) - np.sum(x) * np.sum(values)) / (
        n * np.sum(x**2) - np.sum(x) ** 2
    )
    return float(slope)

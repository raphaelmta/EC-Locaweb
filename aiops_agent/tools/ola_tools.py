"""
Tools ADK para análise de risco de violação de OLA.
"""

import logging

import pandas as pd

from ..data.pipeline import get_cached_data
from ..data.feature_engineering import build_features
from ..models.ola_risk import get_ola_classifier
from ..utils.serialization import error_json, to_json

logger = logging.getLogger(__name__)


def predict_ola_risk(
    priority: str = "2 - Alta",
    category: str = "",
    group: str = "",
    hour: int = -1,
) -> str:
    """Prevê a probabilidade de violação de OLA/SLA para um cenário específico.

    Utiliza o modelo LightGBM treinado para estimar o risco de um incidente
    exceder o tempo máximo de resolução. Inclui explicação dos fatores que
    mais influenciam o risco.

    Args:
        priority: Prioridade do incidente (ex: '1 - Crítica', '2 - Alta', '3 - Média'). Default: '2 - Alta'.
        category: Categoria do incidente. Se vazio, usa a média geral.
        group: Grupo designado (equipe responsável). Se vazio, usa a média geral.
        hour: Hora de abertura (0-23). Se -1, usa a hora atual.

    Returns:
        Probabilidade de violação, nível de risco (ALTO/MEDIO/BAIXO/MINIMO),
        e os principais fatores que influenciam a previsão.
    """
    import datetime

    classifier = get_ola_classifier()

    # Extrai número da prioridade
    try:
        pri_num = int(priority[0])
    except (ValueError, IndexError):
        pri_num = 2

    if hour < 0:
        hour = datetime.datetime.now().hour

    features = {
        "prioridade_num": pri_num,
        "hora_abertura": hour,
        "dia_semana": datetime.datetime.now().weekday(),
        "mes": datetime.datetime.now().month,
        "is_weekend": int(datetime.datetime.now().weekday() >= 5),
        "is_business_hours": int(8 <= hour < 18),
        "is_monitoramento": 0,
        "is_child_incident": 0,
        "categoria_encoded": 0,
        "grupo_designado_encoded": 0,
        "rolling_7d_count": 0,
        "lag_1d_count": 0,
    }

    # Tenta resolver encodings das categorias/grupos
    df = get_cached_data()
    if df is not None:
        df_feat = build_features(df)
        if category and "categoria" in df_feat.columns:
            match = df_feat[df_feat["categoria"].str.contains(category, case=False, na=False)]
            if len(match) > 0 and "categoria_encoded" in match.columns:
                features["categoria_encoded"] = int(match["categoria_encoded"].mode().iloc[0])

        if group and "grupo_designado" in df_feat.columns:
            match = df_feat[df_feat["grupo_designado"].str.contains(group, case=False, na=False)]
            if len(match) > 0 and "grupo_designado_encoded" in match.columns:
                features["grupo_designado_encoded"] = int(match["grupo_designado_encoded"].mode().iloc[0])

        # Últimos rolling counts
        if "rolling_7d_count" in df_feat.columns:
            features["rolling_7d_count"] = float(df_feat["rolling_7d_count"].iloc[-1])
        if "lag_1d_count" in df_feat.columns:
            features["lag_1d_count"] = float(df_feat["lag_1d_count"].iloc[-1])

    result = classifier.predict_single(features)
    result["cenario"] = {
        "prioridade": priority,
        "categoria": category or "geral",
        "grupo": group or "geral",
        "hora_abertura": hour,
    }

    return to_json(result)


def ola_dashboard() -> str:
    """Gera um dashboard completo de risco de OLA.

    Analisa todos os incidentes ativos ou recentes e apresenta uma visão
    consolidada do risco de violação de OLA por prioridade, grupo e categoria.

    Returns:
        Dashboard com métricas consolidadas: taxa histórica de violação,
        grupos com maior risco, categorias críticas, e projeção de atingimento
        de meta KPI.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    from ..config import SLA_LIMITS_HOURS, KPI_OLA_TARGETS

    df_feat = build_features(df)

    dashboard = {
        "titulo": "Dashboard de Risco OLA/SLA",
        "total_incidentes": len(df_feat),
    }

    # Taxa de violação por prioridade
    if "sla_violado_calc" in df_feat.columns and "prioridade" in df_feat.columns:
        viol_by_pri = (
            df_feat.groupby("prioridade")["sla_violado_calc"]
            .agg(["sum", "count", "mean"])
            .reset_index()
        )
        viol_by_pri.columns = ["prioridade", "violados", "total", "taxa"]
        dashboard["violacao_por_prioridade"] = [
            {
                "prioridade": row["prioridade"],
                "total": int(row["total"]),
                "violados": int(row["violados"]),
                "taxa_pct": round(100 * row["taxa"], 2),
                "sla_limite": f"{SLA_LIMITS_HOURS.get(int(row['prioridade'][0]), 'N/A')}h"
                if row["prioridade"][0].isdigit() else "N/A",
            }
            for _, row in viol_by_pri.iterrows()
        ]

    # Top grupos com mais violações
    if "sla_violado_calc" in df_feat.columns and "grupo_designado" in df_feat.columns:
        kpi_df = df_feat[df_feat.get("entrou_kpi", True) == True]  # noqa: E712
        viol_by_group = (
            kpi_df.groupby("grupo_designado")["sla_violado_calc"]
            .agg(["sum", "count", "mean"])
            .sort_values("sum", ascending=False)
            .head(10)
            .reset_index()
        )
        viol_by_group.columns = ["grupo", "violados", "total", "taxa"]
        dashboard["top10_grupos_risco"] = [
            {
                "grupo": row["grupo"],
                "violados": int(row["violados"]),
                "total": int(row["total"]),
                "taxa_pct": round(100 * row["taxa"], 2),
            }
            for _, row in viol_by_group.iterrows()
        ]

    # Projeção de KPI anual
    if "kpi_violado" in df_feat.columns and "prioridade_num" in df_feat.columns:
        for pri, targets in KPI_OLA_TARGETS.items():
            pri_df = df_feat[df_feat["prioridade_num"] == pri]
            if len(pri_df) > 0:
                violated = int(pri_df["kpi_violado"].sum())
                for target in targets:
                    if violated <= target["max"]:
                        dashboard[f"kpi_p{pri}"] = {
                            "prioridade": pri,
                            "violados_ytd": violated,
                            "faixa_meta": f"≤ {target['max']}",
                            "atingimento": f"{target['atingimento']}%",
                        }
                        break

    return to_json(dashboard)

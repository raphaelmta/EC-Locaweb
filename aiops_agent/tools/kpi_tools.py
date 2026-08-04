"""
Tools ADK para cálculo e análise de KPIs operacionais.
"""

import logging
from typing import Optional

import pandas as pd

from ..data.pipeline import get_cached_data
from ..data.feature_engineering import build_features
from ..config import SLA_LIMITS_HOURS, KPI_OLA_TARGETS, KPI_VOLUME_TARGETS
from ..utils.serialization import error_json, to_json

logger = logging.getLogger(__name__)


def calculate_kpi(period: str = "mensal", month: str = "") -> str:
    """Calcula os KPIs operacionais do período especificado.

    Calcula os dois KPIs principais conforme definidos pela Locaweb:
    1. Volume de incidentes com OLA quebrado
    2. Volume total de incidentes tratados

    Ambos filtrados por prioridades 2 (Alta) e 3 (Média), com faixas
    de atingimento de meta (150%, 125%, 100%, 75%, 50%, 0%).

    Args:
        period: Granularidade ('mensal', 'anual', 'trimestral'). Default: 'mensal'.
        month: Mês específico no formato 'YYYY-MM' (ex: '2026-01'). Se vazio, usa o último mês disponível.

    Returns:
        Dashboard de KPIs com atingimento de meta por prioridade,
        evolução temporal e alertas de desvio.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    df_feat = build_features(df)

    # Filtra incidentes que entram no KPI
    kpi_df = df_feat.copy()
    if "entrou_kpi" in kpi_df.columns:
        kpi_df = kpi_df[kpi_df["entrou_kpi"] == True]  # noqa: E712

    # Exclui incidentes filhos e sem intervenção
    if "is_child_incident" in kpi_df.columns:
        kpi_df = kpi_df[kpi_df["is_child_incident"] == 0]
    if "is_sem_intervencao" in kpi_df.columns:
        kpi_df = kpi_df[kpi_df["is_sem_intervencao"] == 0]

    result = {"periodo": period, "kpis": {}}

    for priority in [2, 3]:
        pri_label = "Alta" if priority == 2 else "Média"
        pri_df = kpi_df[kpi_df["prioridade_num"] == priority]

        if len(pri_df) == 0:
            continue

        # KPI 1: OLA quebrado (duração acima do limite)
        sla_limit = SLA_LIMITS_HOURS.get(priority, 4)
        if "duracao_horas" in pri_df.columns:
            violated = pri_df[pri_df["duracao_horas"] > sla_limit]
            n_violated = len(violated)
        elif "kpi_violado" in pri_df.columns:
            n_violated = int(pri_df["kpi_violado"].sum())
        else:
            n_violated = 0

        # Calcula atingimento OLA
        ola_targets = KPI_OLA_TARGETS.get(priority, [])
        ola_atingimento = 0
        ola_faixa = "N/A"
        for target in ola_targets:
            if n_violated <= target["max"]:
                ola_atingimento = target["atingimento"]
                ola_faixa = f"≤ {target['max']}" if target["max"] < float("inf") else f"> {ola_targets[-2]['max']}"
                break

        # KPI 2: Volume total
        n_total = len(pri_df)
        vol_targets = KPI_VOLUME_TARGETS.get(priority, [])
        vol_atingimento = 0
        vol_faixa = "N/A"
        for target in vol_targets:
            if n_total <= target["max"]:
                vol_atingimento = target["atingimento"]
                vol_faixa = f"≤ {target['max']}" if target["max"] < float("inf") else f"> {vol_targets[-2]['max']}"
                break

        result["kpis"][f"P{priority} - {pri_label}"] = {
            "kpi_ola": {
                "ola_violados": n_violated,
                "limite_sla": f"{sla_limit}h",
                "atingimento": f"{ola_atingimento}%",
                "faixa": ola_faixa,
                "status": _status_emoji(ola_atingimento),
            },
            "kpi_volume": {
                "total_incidentes": n_total,
                "atingimento": f"{vol_atingimento}%",
                "faixa": vol_faixa,
                "status": _status_emoji(vol_atingimento),
            },
        }

    # KPI mensal se solicitado
    if period == "mensal" and "aberto" in df_feat.columns:
        monthly = _monthly_breakdown(kpi_df, month)
        result["detalhamento_mensal"] = monthly

    return to_json(result)


def kpi_trend(months: int = 6) -> str:
    """Analisa a tendência dos KPIs ao longo dos últimos meses.

    Mostra a evolução mensal dos indicadores de OLA violado e volume total
    para cada prioridade, identificando tendências de melhoria ou degradação.

    Args:
        months: Número de meses para análise de tendência. Default: 6.

    Returns:
        Evolução mensal dos KPIs com direção da tendência e projeção.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    df_feat = build_features(df)

    if "aberto" not in df_feat.columns:
        return error_json("Coluna 'aberto' não disponível no dataset.")

    kpi_df = df_feat.copy()
    if "entrou_kpi" in kpi_df.columns:
        kpi_df = kpi_df[kpi_df["entrou_kpi"] == True]  # noqa: E712

    kpi_df["year_month"] = kpi_df["aberto"].dt.to_period("M")

    # Últimos N meses
    all_months = sorted(kpi_df["year_month"].unique())
    recent_months = all_months[-months:] if len(all_months) >= months else all_months

    trends = {}
    for priority in [2, 3]:
        pri_label = "Alta" if priority == 2 else "Média"
        pri_df = kpi_df[kpi_df["prioridade_num"] == priority]

        monthly_data = []
        for ym in recent_months:
            m_df = pri_df[pri_df["year_month"] == ym]
            sla_limit = SLA_LIMITS_HOURS.get(priority, 4)

            n_total = len(m_df)
            n_violated = 0
            if "duracao_horas" in m_df.columns:
                n_violated = len(m_df[m_df["duracao_horas"] > sla_limit])

            monthly_data.append({
                "mes": str(ym),
                "total": n_total,
                "ola_violados": n_violated,
                "taxa_violacao": round(100 * n_violated / max(n_total, 1), 2),
            })

        # Calcula tendência
        if len(monthly_data) >= 2:
            vols = [m["total"] for m in monthly_data]
            viols = [m["ola_violados"] for m in monthly_data]
            vol_trend = "📈 crescente" if vols[-1] > vols[0] * 1.1 else (
                "📉 decrescente" if vols[-1] < vols[0] * 0.9 else "➡️ estável"
            )
            viol_trend = "📈 piorando" if viols[-1] > viols[0] * 1.1 else (
                "📉 melhorando" if viols[-1] < viols[0] * 0.9 else "➡️ estável"
            )
        else:
            vol_trend = "N/A"
            viol_trend = "N/A"

        trends[f"P{priority} - {pri_label}"] = {
            "dados_mensais": monthly_data,
            "tendencia_volume": vol_trend,
            "tendencia_violacao": viol_trend,
        }

    return to_json({"titulo": "Tendência de KPIs", "meses_analisados": months, "tendencias": trends})


def _monthly_breakdown(kpi_df: pd.DataFrame, month: str = "") -> dict:
    """Detalhamento mensal dos KPIs."""
    if "aberto" not in kpi_df.columns:
        return {}

    kpi_df = kpi_df.copy()
    kpi_df["year_month"] = kpi_df["aberto"].dt.strftime("%Y-%m")

    if month:
        kpi_df = kpi_df[kpi_df["year_month"] == month]
    else:
        # Último mês disponível
        latest = kpi_df["year_month"].max()
        kpi_df = kpi_df[kpi_df["year_month"] == latest]
        month = latest

    result = {"mes": month, "por_prioridade": {}}

    for priority in [2, 3]:
        pri_df = kpi_df[kpi_df["prioridade_num"] == priority]
        if len(pri_df) == 0:
            continue

        sla_limit = SLA_LIMITS_HOURS.get(priority, 4)
        n_violated = 0
        if "duracao_horas" in pri_df.columns:
            n_violated = len(pri_df[pri_df["duracao_horas"] > sla_limit])

        result["por_prioridade"][f"P{priority}"] = {
            "total": len(pri_df),
            "ola_violados": n_violated,
            "taxa": round(100 * n_violated / max(len(pri_df), 1), 2),
        }

    return result


def _status_emoji(atingimento: int) -> str:
    """Retorna emoji baseado no atingimento."""
    if atingimento >= 125:
        return "🟢 Excelente"
    elif atingimento >= 100:
        return "🟡 Na meta"
    elif atingimento >= 75:
        return "🟠 Atenção"
    elif atingimento >= 50:
        return "🔴 Crítico"
    return "⛔ Abaixo da meta"

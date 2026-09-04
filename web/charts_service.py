"""Ponte entre as tools do agente e os gráficos matplotlib.

``aiops_agent.utils.charts`` já sabia desenhar os 5 gráficos, mas nenhum
módulo o importava. Aqui montamos os payloads que cada função espera a
partir dos dados/modelos em cache e devolvemos PNG em base64.
"""

import json
import logging
from typing import Optional

from aiops_agent.utils import charts

logger = logging.getLogger(__name__)


def gerar_grafico(nome: str, horizon: int = 7, period: str = "90d") -> Optional[str]:
    """Gera o gráfico pedido e devolve o PNG em base64.

    Args:
        nome: Identificador do gráfico.
        horizon: Horizonte de previsão, em dias.
        period: Janela de análise das anomalias.

    Returns:
        String base64 do PNG, ou ``None`` se o nome não for reconhecido.
    """
    geradores = {
        "forecast": lambda: _forecast(horizon),
        "kpi": _kpi,
        "anomalies": lambda: _anomalies(period),
        "clusters": _clusters,
    }
    gerador = geradores.get(nome)
    return gerador() if gerador else None


def _historico_diario(dias: int = 60) -> list[dict]:
    """Últimos ``dias`` pontos da série diária observada."""
    from aiops_agent.data.feature_engineering import build_daily_series
    from aiops_agent.data.pipeline import get_cached_data

    df = get_cached_data()
    if df is None:
        return []

    serie = build_daily_series(df).tail(dias)
    return [
        {"data": row["ds"].strftime("%Y-%m-%d"), "volume": int(row["y"])}
        for _, row in serie.iterrows()
    ]


def _forecast(horizon: int) -> str:
    from aiops_agent.tools.forecast_tools import predict_volume

    resultado = json.loads(predict_volume(horizon=horizon))
    previsoes = resultado.get("previsoes", [])
    if not previsoes:
        raise ValueError(resultado.get("mensagem") or resultado.get("erro") or
                         "Sem previsões disponíveis — treine os modelos primeiro.")

    return charts.plot_forecast(
        historical=_historico_diario(),
        predictions=previsoes,
        title=f"Previsão de Volume de Incidentes (D+{horizon})",
    )


def _kpi() -> str:
    from aiops_agent.tools.kpi_tools import calculate_kpi

    resultado = json.loads(calculate_kpi())
    kpis = resultado.get("kpis", {})
    if not kpis:
        raise ValueError(resultado.get("mensagem") or "Sem KPIs calculados.")

    # plot_kpi_bars indexa axes[0] e axes[1]: precisa de exatamente 2 séries.
    itens = dict(list(kpis.items())[:2])
    if len(itens) < 2:
        raise ValueError(
            f"O gráfico de KPI requer 2 prioridades (P2 e P3); encontrada(s) {len(itens)}."
        )
    return charts.plot_kpi_bars(itens)


def _anomalies(period: str) -> str:
    from aiops_agent.tools.anomaly_tools import detect_anomalies

    resultado = json.loads(detect_anomalies(period=period))
    anomalias = resultado.get("anomalias", [])
    timeline = resultado.get("timeline", [])
    if not timeline and not anomalias:
        raise ValueError("Sem dados de telemetria disponíveis para o período.")

    return charts.plot_anomalies_timeline(
        anomalies=anomalias,
        normal_mean=float(resultado.get("media_normal") or 0),
        normal_std=float(resultado.get("desvio_normal") or 0),
        timeline=resultado.get("timeline"),
    )


def _clusters() -> str:
    from aiops_agent.data.feature_engineering import build_features
    from aiops_agent.data.pipeline import get_cached_data
    from aiops_agent.models.clusterer import get_clusterer

    df = get_cached_data()
    if df is None:
        raise ValueError("Dados não carregados.")

    clusterer = get_clusterer()
    df_feat = build_features(df)

    coordenadas = clusterer.get_pca_coordinates(df_feat)
    if not coordenadas:
        raise ValueError("Clusterer não treinado — rode o treino primeiro.")

    return charts.plot_clusters_2d(
        coordinates=coordenadas,
        profiles=clusterer.get_all_profiles(),
    )

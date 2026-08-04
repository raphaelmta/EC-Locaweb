"""
Tools ADK para detecção de anomalias operacionais.
"""

import logging

from ..data.pipeline import get_cached_data
from ..data.feature_engineering import build_features
from ..models.anomaly_detector import get_anomaly_detector
from ..utils.serialization import error_json, to_json

logger = logging.getLogger(__name__)


def detect_anomalies(period: str = "30d", threshold: float = -0.3) -> str:
    """Detecta anomalias operacionais no período especificado.

    Utiliza Isolation Forest para identificar dias com comportamento atípico,
    como picos de volume, durações extremas ou concentração incomum de
    incidentes críticos.

    Args:
        period: Período de análise ('7d', '30d', '90d', '365d'). Default: '30d'.
        threshold: Limiar de anomalia (mais negativo = mais estrito). Default: -0.3.

    Returns:
        Relatório com anomalias detectadas, incluindo data, tipo de anomalia
        (pico_volume, vale_volume, duracao_atipica, concentracao_criticos),
        severidade (CRITICA/ALTA/MEDIA/BAIXA) e estatísticas do período.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    df_feat = build_features(df)
    detector = get_anomaly_detector()

    result = detector.detect(df_feat, period=period, threshold=threshold)
    return to_json(result)


def anomaly_report() -> str:
    """Gera relatório completo de anomalias detectadas em todo o período.

    Analisa o dataset inteiro e classifica todas as anomalias encontradas,
    agrupando-as por tipo e severidade. Inclui recomendações operacionais
    para cada tipo de anomalia identificada.

    Returns:
        Relatório detalhado com anomalias históricas, distribuição por tipo,
        meses mais anômalos, e recomendações de ação.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    df_feat = build_features(df)
    detector = get_anomaly_detector()

    # Detecta no período completo
    full = detector.detect(df_feat, period=None)

    if "anomalias" not in full or len(full["anomalias"]) == 0:
        return to_json({"mensagem": "Nenhuma anomalia detectada no período."})

    anomalies = full["anomalias"]

    # Agrupa por tipo
    by_type = {}
    for a in anomalies:
        t = a.get("tipo", "desconhecido")
        if t not in by_type:
            by_type[t] = []
        by_type[t].append(a)

    # Agrupa por severidade
    by_severity = {}
    for a in anomalies:
        s = a.get("severidade", "N/A")
        by_severity[s] = by_severity.get(s, 0) + 1

    # Meses com mais anomalias
    import pandas as pd
    monthly = {}
    for a in anomalies:
        month = a["data"][:7]  # YYYY-MM
        monthly[month] = monthly.get(month, 0) + 1

    report = {
        "titulo": "Relatório Completo de Anomalias",
        "total_anomalias": len(anomalies),
        "media_volume_normal": full.get("media_normal", 0),
        "desvio_padrao_normal": full.get("desvio_normal", 0),
        "por_tipo": {
            tipo: {
                "quantidade": len(items),
                "exemplos": [
                    {"data": i["data"], "volume": i["volume"]}
                    for i in items[:3]
                ],
            }
            for tipo, items in by_type.items()
        },
        "por_severidade": by_severity,
        "meses_mais_anomalos": dict(
            sorted(monthly.items(), key=lambda x: -x[1])[:5]
        ),
        "recomendacoes": _generate_recommendations(by_type),
    }

    return to_json(report)


def _generate_recommendations(by_type: dict) -> list[str]:
    """Gera recomendações operacionais baseadas nos tipos de anomalia."""
    recs = []

    if "pico_volume" in by_type:
        n = len(by_type["pico_volume"])
        recs.append(
            f"⚡ {n} picos de volume detectados. Investigue causas recorrentes "
            "(deploy, incidentes em cascata, alertas de monitoramento em massa)."
        )
    if "vale_volume" in by_type:
        n = len(by_type["vale_volume"])
        recs.append(
            f"📉 {n} vales atípicos. Verifique se houve falha na coleta de "
            "incidentes ou período de manutenção programada."
        )
    if "duracao_atipica" in by_type:
        n = len(by_type["duracao_atipica"])
        recs.append(
            f"⏱️ {n} dias com duração média atípica. Avalie se houve "
            "escalonamento ineficiente ou falta de especialistas."
        )
    if "concentracao_criticos" in by_type:
        n = len(by_type["concentracao_criticos"])
        recs.append(
            f"🔴 {n} dias com concentração anormal de incidentes críticos. "
            "Revise a infraestrutura e planeje ações preventivas."
        )

    if not recs:
        recs.append("✅ Nenhuma anomalia significativa requer ação imediata.")

    return recs

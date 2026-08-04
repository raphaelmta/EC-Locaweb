"""
Tools ADK para previsão de volume de incidentes.
"""

import logging

from ..data.pipeline import get_cached_data
from ..data.feature_engineering import build_features, build_daily_series, build_daily_series_by
from ..models.forecaster import get_forecaster
from ..utils.serialization import error_json, to_json

logger = logging.getLogger(__name__)


def predict_volume(horizon: int = 7) -> str:
    """Prevê o volume de incidentes para os próximos dias (D+1 a D+N).

    Utiliza o modelo ensemble Prophet + LightGBM para gerar previsões
    com intervalo de confiança de 90%. A previsão considera sazonalidade
    diária, semanal e mensal, além de features contextuais.

    Args:
        horizon: Número de dias a prever. Use 1 para D+1 ou 7 para D+7. Default: 7.

    Returns:
        Previsão detalhada com volume esperado, intervalos de confiança,
        e contribuição de cada modelo do ensemble.
    """
    forecaster = get_forecaster()
    result = forecaster.predict(horizon=horizon)
    return to_json(result)


def forecast_trend(days: int = 30, group_by: str = "") -> str:
    """Analisa a tendência de volume de incidentes.

    Gera a previsão de tendência para um período mais longo,
    opcionalmente filtrado por categoria ou grupo designado.

    Args:
        days: Número de dias para a projeção de tendência. Default: 30.
        group_by: Coluna para agrupar ('categoria', 'grupo_designado'). Se vazio, analisa o total geral.

    Returns:
        Análise de tendência com projeção de volume, direção (crescente/decrescente/estável),
        e comparação com o período anterior.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    df_feat = build_features(df)

    if group_by and group_by in df_feat.columns:
        series_dict = build_daily_series_by(df_feat, group_by)
        results = {}
        for name, series in list(series_dict.items())[:5]:  # top 5
            try:
                from prophet import Prophet

                m = Prophet(
                    daily_seasonality=False,
                    weekly_seasonality=True,
                    yearly_seasonality=True,
                    interval_width=0.80,
                )
                m.fit(series)
                future = m.make_future_dataframe(periods=days)
                forecast = m.predict(future)
                pred = forecast.tail(days)

                results[name] = {
                    "media_prevista": round(float(pred["yhat"].mean()), 1),
                    "media_historica": round(float(series["y"].mean()), 1),
                    "variacao_pct": round(
                        100 * (pred["yhat"].mean() - series["y"].mean()) / max(series["y"].mean(), 1), 1
                    ),
                    "tendencia": (
                        "📈 crescente" if pred["yhat"].mean() > series["y"].mean() * 1.05
                        else "📉 decrescente" if pred["yhat"].mean() < series["y"].mean() * 0.95
                        else "➡️ estável"
                    ),
                }
            except Exception as e:
                results[name] = {"erro": str(e)}

        return to_json({"agrupado_por": group_by, "analises": results})

    else:
        # Tendência geral
        daily = build_daily_series(df_feat)
        forecaster = get_forecaster()
        result = forecaster.predict(horizon=days)

        if "previsoes" in result:
            volumes = [p["previsao_volume"] for p in result["previsoes"]]
            hist_mean = float(daily["y"].mean())
            pred_mean = sum(volumes) / len(volumes) if volumes else 0

            result["analise_tendencia"] = {
                "media_historica_diaria": round(hist_mean, 1),
                "media_prevista_diaria": round(pred_mean, 1),
                "variacao_pct": round(100 * (pred_mean - hist_mean) / max(hist_mean, 1), 1),
                "tendencia": (
                    "📈 crescente" if pred_mean > hist_mean * 1.05
                    else "📉 decrescente" if pred_mean < hist_mean * 0.95
                    else "➡️ estável"
                ),
            }

        return to_json(result)

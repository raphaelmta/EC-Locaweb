"""
Tools ADK para carregamento e consulta de dados.
"""

import logging

import pandas as pd

from ..data.pipeline import load_data, get_cached_data
from ..data.feature_engineering import build_features, build_daily_series
from ..models.forecaster import get_forecaster
from ..models.ola_risk import get_ola_classifier
from ..models.anomaly_detector import get_anomaly_detector
from ..models.clusterer import get_clusterer
from ..utils.serialization import error_json, to_json

logger = logging.getLogger(__name__)


def load_dataset(source: str = "csv", path_or_query: str = "") -> str:
    """Carrega o dataset de incidentes e treina todos os modelos preditivos.

    Suporta fontes CSV/XLSX, Oracle e BigQuery. Após carregar os dados,
    automaticamente executa a engenharia de features e treina os 4 modelos:
    Prophet + LightGBM (forecast), LightGBM Classifier (OLA risk),
    Isolation Forest (anomalias) e K-Means (clustering).

    Args:
        source: Tipo de fonte de dados. Valores: 'csv', 'oracle', 'bigquery'. Default: 'csv'.
        path_or_query: Caminho do arquivo CSV/XLSX ou query SQL. Se vazio, usa o caminho padrão configurado.

    Returns:
        Resumo do carregamento incluindo total de registros, período dos dados,
        e métricas de treinamento de cada modelo.
    """
    try:
        # Carrega dados
        df = load_data(source=source, path_or_query=path_or_query, force_reload=True)

        # Feature engineering
        df_feat = build_features(df)

        # Série temporal diária para Prophet
        daily = build_daily_series(df_feat)

        results = {
            "dados": {
                "total_registros": len(df),
                "colunas": list(df.columns),
                "periodo": f"{df['aberto'].min()} → {df['aberto'].max()}" if "aberto" in df.columns else "N/A",
            },
            "modelos": {},
        }

        # Treina Forecaster (Prophet + LightGBM)
        try:
            forecaster = get_forecaster()
            results["modelos"]["forecaster"] = forecaster.train(daily, df_feat)
        except Exception as e:
            results["modelos"]["forecaster"] = {"status": "erro", "mensagem": str(e)}

        # Treina OLA Risk Classifier
        try:
            ola = get_ola_classifier()
            results["modelos"]["ola_risk"] = ola.train(df_feat)
        except Exception as e:
            results["modelos"]["ola_risk"] = {"status": "erro", "mensagem": str(e)}

        # Treina Anomaly Detector
        try:
            anomaly = get_anomaly_detector()
            results["modelos"]["anomaly_detector"] = anomaly.train(df_feat)
        except Exception as e:
            results["modelos"]["anomaly_detector"] = {"status": "erro", "mensagem": str(e)}

        # Treina Clusterer
        try:
            clusterer = get_clusterer()
            results["modelos"]["clusterer"] = clusterer.train(df_feat)
        except Exception as e:
            results["modelos"]["clusterer"] = {"status": "erro", "mensagem": str(e)}

        return to_json(results)

    except Exception as e:
        logger.error("Erro ao carregar dataset: %s", e)
        return error_json(f"Erro ao carregar dados: {e}")


def query_incidents(
    priority: str = "",
    category: str = "",
    group: str = "",
    status: str = "",
    date_from: str = "",
    date_to: str = "",
    limit: int = 20,
) -> str:
    """Consulta incidentes com filtros específicos.

    Permite buscar incidentes por prioridade, categoria, grupo designado,
    status e intervalo de datas. Retorna os registros que atendem a todos
    os filtros aplicados.

    Args:
        priority: Filtro de prioridade (ex: '1 - Crítica', '2 - Alta'). Default: todas.
        category: Filtro de categoria do incidente. Default: todas.
        group: Filtro de grupo designado (equipe responsável). Default: todos.
        status: Filtro de status (ex: 'Encerrado', 'Sem Intervenção'). Default: todos.
        date_from: Data de início no formato YYYY-MM-DD. Default: sem filtro.
        date_to: Data de fim no formato YYYY-MM-DD. Default: sem filtro.
        limit: Número máximo de registros a retornar. Default: 20.

    Returns:
        Lista de incidentes filtrados com seus campos principais.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    filtered = df.copy()

    if priority:
        filtered = filtered[filtered["prioridade"].str.contains(priority, case=False, na=False)]
    if category:
        filtered = filtered[filtered["categoria"].str.contains(category, case=False, na=False)]
    if group:
        filtered = filtered[filtered["grupo_designado"].str.contains(group, case=False, na=False)]
    if status:
        filtered = filtered[filtered["status"].str.contains(status, case=False, na=False)]
    if date_from:
        filtered = filtered[filtered["aberto"] >= pd.to_datetime(date_from)]
    if date_to:
        filtered = filtered[filtered["aberto"] <= pd.to_datetime(date_to)]

    # Limita e formata
    result = filtered.head(limit)
    cols = [
        "numero", "prioridade", "categoria", "grupo_designado",
        "aberto", "duracao", "status", "descricao_resumida",
        "entrou_kpi", "kpi_violado",
    ]
    available = [c for c in cols if c in result.columns]

    records = result[available].to_dict(orient="records")
    for r in records:
        for k, v in r.items():
            if pd.isna(v):
                r[k] = ""
            elif hasattr(v, "isoformat"):
                r[k] = v.isoformat()

    return to_json({
        "filtros_aplicados": {
            k: v for k, v in {
                "prioridade": priority, "categoria": category,
                "grupo": group, "status": status,
                "de": date_from, "ate": date_to,
            }.items() if v
        },
        "total_encontrados": len(filtered),
        "mostrando": len(records),
        "incidentes": records,
    })


def get_data_summary() -> str:
    """Retorna um resumo estatístico completo do dataset carregado.

    Inclui contagens por prioridade, categoria (top 10), grupo (top 10),
    status, período dos dados, e estatísticas de duração.

    Returns:
        Resumo detalhado do dataset com estatísticas descritivas.
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    summary = {
        "total_registros": len(df),
        "periodo": {
            "inicio": str(df["aberto"].min()) if "aberto" in df.columns else "N/A",
            "fim": str(df["aberto"].max()) if "aberto" in df.columns else "N/A",
        },
    }

    # Contagens por prioridade
    if "prioridade" in df.columns:
        summary["por_prioridade"] = df["prioridade"].value_counts().to_dict()

    # Top 10 categorias
    if "categoria" in df.columns:
        summary["top10_categorias"] = (
            df["categoria"].value_counts().head(10).to_dict()
        )

    # Top 10 grupos
    if "grupo_designado" in df.columns:
        summary["top10_grupos"] = (
            df["grupo_designado"].value_counts().head(10).to_dict()
        )

    # Status
    if "status" in df.columns:
        summary["por_status"] = df["status"].value_counts().to_dict()

    # Aberto por
    if "aberto_por" in df.columns:
        summary["por_origem"] = df["aberto_por"].value_counts().to_dict()

    # Estatísticas de duração
    if "duracao" in df.columns:
        dur = df["duracao"].dropna()
        dur_hours = dur / 3600
        summary["duracao_horas"] = {
            "media": round(float(dur_hours.mean()), 2),
            "mediana": round(float(dur_hours.median()), 2),
            "p25": round(float(dur_hours.quantile(0.25)), 2),
            "p75": round(float(dur_hours.quantile(0.75)), 2),
            "p95": round(float(dur_hours.quantile(0.95)), 2),
            "max": round(float(dur_hours.max()), 2),
        }

    # KPI
    if "entrou_kpi" in df.columns:
        kpi = df[df["entrou_kpi"] == True]  # noqa: E712
        summary["kpi"] = {
            "total_kpi": len(kpi),
            "violados": int(kpi["kpi_violado"].sum()) if "kpi_violado" in kpi.columns else 0,
            "pct_violacao": round(
                100 * kpi["kpi_violado"].mean(), 2
            ) if "kpi_violado" in kpi.columns else 0,
        }

    return to_json(summary)

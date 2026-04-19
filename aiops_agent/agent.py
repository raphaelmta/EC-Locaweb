"""
Definição do agente ADK para AIOps Locaweb.

Instancia o root_agent com todos os FunctionTools registrados.
"""

from google.adk.agents import Agent
from google.adk.tools import FunctionTool

from .config import MODEL_LLM
from .prompts import SYSTEM_PROMPT

# ── Tools ───────────────────────────────────────────────────────────────
from .tools.data_tools import load_dataset, query_incidents, get_data_summary
from .tools.forecast_tools import predict_volume, forecast_trend
from .tools.ola_tools import predict_ola_risk, ola_dashboard
from .tools.anomaly_tools import detect_anomalies, anomaly_report
from .tools.cluster_tools import segment_incidents, cluster_profile
from .tools.kpi_tools import calculate_kpi, kpi_trend

# ── Root Agent ──────────────────────────────────────────────────────────
root_agent = Agent(
    name="aiops_locaweb_agent",
    model=MODEL_LLM,
    instruction=SYSTEM_PROMPT,
    tools=[
        # Dados
        FunctionTool(load_dataset),
        FunctionTool(query_incidents),
        FunctionTool(get_data_summary),
        # Previsão de Volume
        FunctionTool(predict_volume),
        FunctionTool(forecast_trend),
        # Risco de OLA
        FunctionTool(predict_ola_risk),
        FunctionTool(ola_dashboard),
        # Anomalias
        FunctionTool(detect_anomalies),
        FunctionTool(anomaly_report),
        # Clustering
        FunctionTool(segment_incidents),
        FunctionTool(cluster_profile),
        # KPIs
        FunctionTool(calculate_kpi),
        FunctionTool(kpi_trend),
    ],
)

"""
Geração de gráficos para embedding no chat e na Web UI.

Usa matplotlib para gerar gráficos como base64 ou salvar como PNG.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # backend sem GUI

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

logger = logging.getLogger(__name__)

# Estilo dark premium
plt.style.use("dark_background")
COLORS = {
    "primary": "#6C63FF",
    "secondary": "#FF6584",
    "accent": "#43E97B",
    "warning": "#FFB347",
    "danger": "#FF6B6B",
    "info": "#4FC3F7",
    "text": "#E0E0E0",
    "grid": "#333333",
    "bg": "#1A1A2E",
    "surface": "#16213E",
}
CLUSTER_COLORS = ["#6C63FF", "#FF6584", "#43E97B", "#FFB347", "#4FC3F7", "#E040FB", "#FF8A65", "#81C784"]


def plot_forecast(
    historical: list[dict],
    predictions: list[dict],
    title: str = "Previsão de Volume de Incidentes",
) -> str:
    """Gera gráfico de previsão com intervalo de confiança.

    Returns:
        String base64 da imagem PNG.
    """
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["surface"])

    # Histórico
    if historical:
        dates_h = [h["data"] for h in historical]
        values_h = [h["volume"] for h in historical]
        ax.plot(dates_h, values_h, color=COLORS["info"], linewidth=1.5, alpha=0.7, label="Histórico")

    # Previsão
    if predictions:
        dates_p = [p["data"] for p in predictions]
        values_p = [p["previsao_volume"] for p in predictions]
        lower = [p.get("intervalo_inferior", v * 0.8) for p, v in zip(predictions, values_p)]
        upper = [p.get("intervalo_superior", v * 1.2) for p, v in zip(predictions, values_p)]

        ax.plot(dates_p, values_p, color=COLORS["primary"], linewidth=2.5, marker="o", label="Previsão", zorder=5)
        ax.fill_between(dates_p, lower, upper, alpha=0.2, color=COLORS["primary"], label="Intervalo 90%")

    ax.set_title(title, fontsize=14, fontweight="bold", color=COLORS["text"], pad=15)
    ax.set_xlabel("Data", fontsize=11, color=COLORS["text"])
    ax.set_ylabel("Volume", fontsize=11, color=COLORS["text"])
    ax.legend(framealpha=0.3, fontsize=9)
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["text"], labelsize=9)

    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_ola_risk_gauge(probability: float, risk_level: str) -> str:
    """Gera um gauge de risco de OLA.

    Returns:
        String base64 da imagem PNG.
    """
    fig, ax = plt.subplots(figsize=(6, 4), facecolor=COLORS["bg"], subplot_kw={"projection": "polar"})
    ax.set_facecolor(COLORS["bg"])

    # Arco semicircular
    theta = np.linspace(np.pi, 0, 100)
    colors_gradient = plt.cm.RdYlGn_r(np.linspace(0, 1, 100))

    for i in range(len(theta) - 1):
        ax.bar(
            theta[i], 1, width=(theta[i] - theta[i + 1]),
            bottom=0.6, color=colors_gradient[i], alpha=0.6,
        )

    # Ponteiro
    angle = np.pi * (1 - probability)
    ax.annotate(
        "", xy=(angle, 1.6), xytext=(np.pi / 2, 0),
        arrowprops=dict(arrowstyle="->", color="white", lw=2.5),
    )

    ax.set_ylim(0, 2)
    ax.set_rticks([])
    ax.set_thetagrids([])
    ax.set_title(
        f"Risco OLA: {risk_level}\n{probability:.0%}",
        fontsize=14, fontweight="bold", color=COLORS["text"],
        y=0.15,
    )

    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_clusters_2d(coordinates: list[dict], profiles: dict) -> str:
    """Gera scatter plot 2D dos clusters com PCA.

    Returns:
        String base64 da imagem PNG.
    """
    fig, ax = plt.subplots(figsize=(10, 7), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["surface"])

    for coord in coordinates:
        c = coord["cluster"]
        color = CLUSTER_COLORS[c % len(CLUSTER_COLORS)]
        ax.scatter(coord["x"], coord["y"], c=color, s=8, alpha=0.5)

    # Legenda com nomes dos clusters
    for cid, profile in profiles.items():
        color = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
        name = profile.get("nome_sugerido", f"Cluster {cid}")
        pct = profile.get("pct_total", 0)
        ax.scatter([], [], c=color, s=50, label=f"{name} ({pct}%)")

    ax.set_title("Segmentação de Incidentes (PCA 2D)", fontsize=14, fontweight="bold", color=COLORS["text"])
    ax.set_xlabel("Componente Principal 1", fontsize=11, color=COLORS["text"])
    ax.set_ylabel("Componente Principal 2", fontsize=11, color=COLORS["text"])
    ax.legend(framealpha=0.3, fontsize=9, loc="best")
    ax.grid(True, alpha=0.1, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["text"])

    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_kpi_bars(kpi_data: dict) -> str:
    """Gera gráfico de barras de atingimento de KPI.

    Returns:
        String base64 da imagem PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=COLORS["bg"])

    for idx, (priority, data) in enumerate(kpi_data.items()):
        ax = axes[idx]
        ax.set_facecolor(COLORS["surface"])

        labels = ["OLA Violados", "Volume Total"]
        values = [
            int(data["kpi_ola"]["atingimento"].replace("%", "")),
            int(data["kpi_volume"]["atingimento"].replace("%", "")),
        ]
        colors = [_atingimento_color(v) for v in values]

        bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white", linewidth=0.5)

        # Meta line at 100%
        ax.axhline(y=100, color=COLORS["warning"], linestyle="--", alpha=0.7, label="Meta 100%")

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                f"{val}%", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=COLORS["text"],
            )

        ax.set_title(priority, fontsize=12, fontweight="bold", color=COLORS["text"])
        ax.set_ylim(0, max(values) * 1.3)
        ax.legend(framealpha=0.3, fontsize=8)
        ax.grid(True, alpha=0.1, axis="y", color=COLORS["grid"])
        ax.tick_params(colors=COLORS["text"])

    fig.suptitle("Atingimento de KPI", fontsize=14, fontweight="bold", color=COLORS["text"])
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_anomalies_timeline(anomalies: list[dict], normal_mean: float, normal_std: float) -> str:
    """Gera timeline de anomalias detectadas.

    Returns:
        String base64 da imagem PNG.
    """
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["surface"])

    if anomalies:
        dates = [a["data"] for a in anomalies]
        volumes = [a["volume"] for a in anomalies]
        severities = [a.get("severidade", "BAIXA") for a in anomalies]

        color_map = {
            "🔴 CRITICA": COLORS["danger"],
            "🟠 ALTA": COLORS["warning"],
            "🟡 MEDIA": "#FFD700",
            "🟢 BAIXA": COLORS["accent"],
        }
        colors = [color_map.get(s, COLORS["info"]) for s in severities]

        ax.scatter(dates, volumes, c=colors, s=80, zorder=5, edgecolors="white", linewidth=0.5)

    # Faixa normal
    ax.axhline(y=normal_mean, color=COLORS["info"], linestyle="-", alpha=0.5, label=f"Média: {normal_mean:.0f}")
    ax.axhspan(
        normal_mean - 2 * normal_std, normal_mean + 2 * normal_std,
        alpha=0.1, color=COLORS["info"], label="±2σ",
    )

    ax.set_title("Anomalias Detectadas", fontsize=14, fontweight="bold", color=COLORS["text"])
    ax.set_xlabel("Data", fontsize=11, color=COLORS["text"])
    ax.set_ylabel("Volume Diário", fontsize=11, color=COLORS["text"])
    ax.legend(framealpha=0.3, fontsize=9)
    ax.grid(True, alpha=0.1, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["text"], labelsize=8, labelrotation=45)

    plt.tight_layout()
    return _fig_to_base64(fig)


def _fig_to_base64(fig: plt.Figure) -> str:
    """Converte Figure matplotlib para string base64 PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _atingimento_color(value: int) -> str:
    """Retorna cor baseada no valor de atingimento."""
    if value >= 125:
        return COLORS["accent"]
    elif value >= 100:
        return COLORS["info"]
    elif value >= 75:
        return COLORS["warning"]
    return COLORS["danger"]

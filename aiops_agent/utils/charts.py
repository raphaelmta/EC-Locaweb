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

import matplotlib.dates as mdates
import matplotlib.style
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# Estilo dark premium. Aplicado uma única vez, no import.
#
# Nota: aqui NÃO se usa pyplot. O pyplot mantém um registro global de figuras
# que não é thread-safe, e os gráficos são gerados em paralelo (uma thread por
# painel do dashboard, via asyncio.to_thread) — o que travava o servidor.
# A API orientada a objetos (Figure + FigureCanvasAgg) não tem estado global.
matplotlib.style.use("dark_background")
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
    import datetime as _dt

    def _as_date(valor):
        """Converte 'YYYY-MM-DD' em date para o eixo virar temporal, não categórico."""
        if isinstance(valor, str):
            return _dt.date.fromisoformat(valor[:10])
        return valor

    fig = Figure(figsize=(12, 5), facecolor=COLORS["bg"])
    ax = fig.add_subplot()
    ax.set_facecolor(COLORS["surface"])

    # Histórico
    if historical:
        dates_h = [_as_date(h["data"]) for h in historical]
        values_h = [h["volume"] for h in historical]
        ax.plot(dates_h, values_h, color=COLORS["info"], linewidth=1.5, alpha=0.7, label="Histórico")

    # Previsão
    if predictions:
        dates_p = [_as_date(p["data"]) for p in predictions]
        values_p = [p["previsao_volume"] for p in predictions]
        lower = [p.get("intervalo_inferior", v * 0.8) for p, v in zip(predictions, values_p)]
        upper = [p.get("intervalo_superior", v * 1.2) for p, v in zip(predictions, values_p)]

        # Emenda o último ponto histórico à previsão para não deixar buraco.
        if historical:
            dates_p = [dates_h[-1]] + dates_p
            values_p = [values_h[-1]] + values_p
            lower = [values_h[-1]] + lower
            upper = [values_h[-1]] + upper

        ax.plot(dates_p, values_p, color=COLORS["primary"], linewidth=2.5, marker="o",
                markersize=4, label="Previsão", zorder=5)
        ax.fill_between(dates_p, lower, upper, alpha=0.2, color=COLORS["primary"], label="Intervalo 90%")

    ax.set_title(title, fontsize=14, fontweight="bold", color=COLORS["text"], pad=15)
    ax.set_xlabel("Data", fontsize=11, color=COLORS["text"])
    ax.set_ylabel("Volume", fontsize=11, color=COLORS["text"])
    ax.legend(framealpha=0.3, fontsize=9)
    ax.grid(True, alpha=0.2, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["text"], labelsize=9)

    # Sem isto o matplotlib empilha um rótulo por dia e o eixo vira um borrão.
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.autofmt_xdate(rotation=45, ha="right")

    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_ola_risk_gauge(probability: float, risk_level: str) -> str:
    """Gera um gauge de risco de OLA.

    Returns:
        String base64 da imagem PNG.
    """
    fig = Figure(figsize=(6, 4), facecolor=COLORS["bg"])
    ax = fig.add_subplot(projection="polar")
    ax.set_facecolor(COLORS["bg"])

    # Arco semicircular
    theta = np.linspace(np.pi, 0, 100)
    colors_gradient = matplotlib.colormaps["RdYlGn_r"](np.linspace(0, 1, 100))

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

    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_clusters_2d(coordinates: list[dict], profiles: dict) -> str:
    """Gera scatter plot 2D dos clusters com PCA.

    Returns:
        String base64 da imagem PNG.
    """
    fig = Figure(figsize=(10, 7), facecolor=COLORS["bg"])
    ax = fig.add_subplot()
    ax.set_facecolor(COLORS["surface"])

    # Um scatter por cluster, não por ponto: com ~5.000 pontos, chamar
    # ax.scatter individualmente cria 5.000 coleções e leva ~20s. Agrupado
    # são 8 chamadas e o gráfico sai em menos de 1s.
    por_cluster: dict[int, tuple[list, list]] = {}
    for coord in coordinates:
        xs, ys = por_cluster.setdefault(coord["cluster"], ([], []))
        xs.append(coord["x"])
        ys.append(coord["y"])

    for cid, (xs, ys) in sorted(por_cluster.items()):
        perfil = profiles.get(str(cid), {})
        nome = perfil.get("nome_sugerido", f"Cluster {cid}")
        pct = perfil.get("pct_total", round(100 * len(xs) / max(len(coordinates), 1), 2))
        ax.scatter(
            xs, ys,
            c=CLUSTER_COLORS[cid % len(CLUSTER_COLORS)],
            s=8, alpha=0.5, label=f"{nome} ({pct}%)",
        )

    ax.set_title("Segmentação de Incidentes (PCA 2D)", fontsize=14, fontweight="bold", color=COLORS["text"])
    ax.set_xlabel("Componente Principal 1", fontsize=11, color=COLORS["text"])
    ax.set_ylabel("Componente Principal 2", fontsize=11, color=COLORS["text"])

    # Marcadores da legenda maiores/opacos que os pontos do scatter (s=8, alpha=0.5).
    legenda = ax.legend(framealpha=0.3, fontsize=9, loc="best")
    for handle in legenda.legend_handles:
        handle.set_sizes([50])
        handle.set_alpha(1.0)

    ax.grid(True, alpha=0.1, color=COLORS["grid"])
    ax.tick_params(colors=COLORS["text"])

    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_kpi_bars(kpi_data: dict) -> str:
    """Gera gráfico de barras de atingimento de KPI.

    Returns:
        String base64 da imagem PNG.
    """
    fig = Figure(figsize=(12, 5), facecolor=COLORS["bg"])
    axes = fig.subplots(1, 2)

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
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_anomalies_timeline(anomalies: list[dict], normal_mean: float, normal_std: float) -> str:
    """Gera timeline de anomalias detectadas.

    Returns:
        String base64 da imagem PNG.
    """
    fig = Figure(figsize=(12, 5), facecolor=COLORS["bg"])
    ax = fig.add_subplot()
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

    fig.tight_layout()
    return _fig_to_base64(fig)


def _fig_to_base64(fig: Figure) -> str:
    """Converte Figure matplotlib para string base64 PNG."""
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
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

"""
Formatadores de output para o agente e Web UI.
"""


def format_number(value: float, decimals: int = 0) -> str:
    """Formata número com separador de milhar brasileiro."""
    if decimals == 0:
        return f"{int(value):,}".replace(",", ".")
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_duration(seconds: float) -> str:
    """Formata duração em segundos para formato legível."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.0f}min"
    elif seconds < 86400:
        hours = seconds / 3600
        return f"{hours:.1f}h"
    else:
        days = seconds / 86400
        return f"{days:.1f}d"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Formata percentual com símbolo."""
    return f"{value:.{decimals}f}%"


def risk_emoji(level: str) -> str:
    """Retorna emoji para nível de risco."""
    return {
        "ALTO": "🔴",
        "MEDIO": "🟠",
        "BAIXO": "🟡",
        "MINIMO": "🟢",
        "CRITICA": "🔴",
        "ALTA": "🟠",
        "MEDIA": "🟡",
    }.get(level.upper(), "⚪")


def trend_emoji(direction: str) -> str:
    """Retorna emoji para direção de tendência."""
    if "crescente" in direction.lower() or "piorando" in direction.lower():
        return "📈"
    elif "decrescente" in direction.lower() or "melhorando" in direction.lower():
        return "📉"
    return "➡️"

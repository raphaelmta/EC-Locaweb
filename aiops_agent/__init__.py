"""AIOps Locaweb Agent — Agente conversacional para operações de TI."""

import logging

# O Prophet loga "Importing plotly failed" em nível ERROR ao importar
# prophet.plot, mesmo quando os gráficos interativos dele não são usados —
# aqui a visualização é toda matplotlib (utils/charts.py). Silenciamos só
# esse logger, para não mascarar erros reais do Prophet.
logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)

from . import agent  # noqa: E402,F401 — precisa vir após o ajuste de logging

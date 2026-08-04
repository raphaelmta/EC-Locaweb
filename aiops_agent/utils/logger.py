"""
Logging formatado para o projeto AIOps.
"""

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Configura logging com formato padronizado.

    Args:
        level: Nível de logging ('DEBUG', 'INFO', 'WARNING', 'ERROR').
    """
    fmt = "%(asctime)s │ %(levelname)-8s │ %(name)-30s │ %(message)s"
    datefmt = "%H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        stream=sys.stdout,
    )

    # Silencia loggers verbosos
    for noisy in [
        "httpx", "httpcore", "urllib3",
        "prophet", "cmdstanpy", "lightgbm",
        "google", "grpc",
    ]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # "Importing plotly failed" sai em ERROR e passaria pelo filtro acima.
    logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)

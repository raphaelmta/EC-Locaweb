"""Serialização JSON para os retornos das tools do agente.

As tools devolvem string. Usar ``str(dict)`` produz um repr Python
(``True``, ``None``, aspas simples, ``np.float64(14.24)``) que nem o
``json.loads`` do backend nem o LLM conseguem consumir de forma confiável.
Este módulo centraliza a conversão para JSON válido, normalizando os tipos
de numpy/pandas que aparecem nos resultados dos modelos.
"""

import json
import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def to_jsonable(obj: Any) -> Any:
    """Converte recursivamente ``obj`` em tipos nativos serializáveis.

    Args:
        obj: Estrutura arbitrária vinda de pandas/numpy/modelos.

    Returns:
        Estrutura equivalente usando apenas tipos nativos do Python.
    """
    # Nulos — precisa vir antes de tudo (pd.NaT, np.nan, None)
    if obj is None or obj is pd.NaT:
        return None

    # Booleanos antes de números: np.bool_ não é subclasse de int, mas
    # bool nativo é, e seria capturado pelo ramo de inteiros.
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)

    if isinstance(obj, (int, np.integer)):
        return int(obj)

    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        # JSON não tem NaN/Infinity; vira null para não quebrar o parse.
        return None if (math.isnan(val) or math.isinf(val)) else val

    if isinstance(obj, (str, bytes)):
        return obj.decode() if isinstance(obj, bytes) else obj

    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()

    if isinstance(obj, pd.Timedelta):
        return str(obj)

    if isinstance(obj, np.ndarray):
        return [to_jsonable(x) for x in obj.tolist()]

    if isinstance(obj, pd.Series):
        return [to_jsonable(x) for x in obj.tolist()]

    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(rec) for rec in obj.to_dict(orient="records")]

    if isinstance(obj, dict):
        # Chaves de JSON são sempre string (evita chaves int/np.int64).
        return {str(_key(k)): to_jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]

    # pd.Period e afins caem aqui
    return str(obj)


def _key(k: Any) -> Any:
    """Normaliza uma chave de dicionário para algo representável como string."""
    if isinstance(k, (np.integer, np.floating, np.bool_)):
        return k.item()
    if isinstance(k, (datetime, date, pd.Timestamp)):
        return k.isoformat()
    return k


def to_json(obj: Any, indent: int | None = None) -> str:
    """Serializa ``obj`` em JSON válido, tolerando tipos numpy/pandas.

    Args:
        obj: Estrutura a serializar.
        indent: Indentação opcional (útil para depuração).

    Returns:
        String JSON válida, com acentuação preservada.
    """
    return json.dumps(
        to_jsonable(obj),
        ensure_ascii=False,
        indent=indent,
        allow_nan=False,
    )


def error_json(mensagem: str, **extra: Any) -> str:
    """Retorno de erro padronizado para as tools.

    Args:
        mensagem: Descrição do erro para o agente/usuário.
        **extra: Campos adicionais de contexto.

    Returns:
        JSON com ``status='erro'`` e a mensagem.
    """
    return to_json({"status": "erro", "mensagem": mensagem, **extra})

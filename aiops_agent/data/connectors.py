"""
Conectores de dados para diferentes fontes.

Suporta CSV/XLSX local, Oracle (thin mode) e BigQuery.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class BaseConnector(ABC):
    """Interface base para conectores de dados."""

    @abstractmethod
    def load(self, query_or_path: str = "") -> pd.DataFrame:
        """Carrega dados da fonte.

        Args:
            query_or_path: Query SQL ou caminho do arquivo.

        Returns:
            DataFrame com os dados carregados.
        """


class CSVConnector(BaseConnector):
    """Conector para arquivos CSV e XLSX locais."""

    def __init__(self, default_path: str = ""):
        self._default_path = default_path

    def load(self, query_or_path: str = "") -> pd.DataFrame:
        """Carrega dados de arquivo CSV ou XLSX.

        Args:
            query_or_path: Caminho do arquivo. Se vazio, usa o path padrão.

        Returns:
            DataFrame com os dados do arquivo.
        """
        path = Path(query_or_path or self._default_path)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")

        logger.info("Carregando dados de %s", path)

        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        elif path.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(path, engine="openpyxl")
        elif path.suffix.lower() == ".csv":
            # Tenta detectar separador automaticamente
            df = pd.read_csv(path, sep=None, engine="python")
        else:
            raise ValueError(f"Formato não suportado: {path.suffix}")

        logger.info(
            "Carregados %d registros com %d colunas", len(df), len(df.columns)
        )
        return df


class OracleConnector(BaseConnector):
    """Conector para banco de dados Oracle (thin mode — sem Oracle Client)."""

    def __init__(self, dsn: str, user: str, password: str):
        self._dsn = dsn
        self._user = user
        self._password = password
        self._connection = None

    def _connect(self):
        """Estabelece conexão com o Oracle em thin mode.

        O python-oracledb já opera em thin mode por padrão; chamar
        ``init_oracle_client()`` faz justamente o contrário — ativa o modo
        thick e passa a exigir o Oracle Instant Client instalado.
        """
        if self._connection is None:
            import oracledb

            self._connection = oracledb.connect(
                user=self._user,
                password=self._password,
                dsn=self._dsn,
            )
            logger.info("Conectado ao Oracle: %s", self._dsn)

    def load(self, query_or_path: str = "") -> pd.DataFrame:
        """Executa query SQL e retorna DataFrame.

        Args:
            query_or_path: Query SQL para executar.

        Returns:
            DataFrame com os resultados da query.
        """
        if not query_or_path:
            query_or_path = "SELECT * FROM incidentes"

        self._connect()
        logger.info("Executando query Oracle: %s...", query_or_path[:100])
        df = pd.read_sql(query_or_path, self._connection)
        logger.info("Query retornou %d registros", len(df))
        return df

    def close(self):
        """Fecha a conexão com o Oracle."""
        if self._connection:
            self._connection.close()
            self._connection = None


class BigQueryConnector(BaseConnector):
    """Conector para Google BigQuery."""

    def __init__(self, project: str = "", dataset: str = "", table: str = ""):
        self._project = project
        self._dataset = dataset
        self._table = table
        self._client = None

    def _connect(self):
        """Inicializa o client BigQuery."""
        if self._client is None:
            from google.cloud import bigquery

            self._client = bigquery.Client(project=self._project or None)
            logger.info("Conectado ao BigQuery: %s", self._project)

    def load(self, query_or_path: str = "") -> pd.DataFrame:
        """Executa query SQL no BigQuery e retorna DataFrame.

        Args:
            query_or_path: Query SQL. Se vazio, carrega a tabela completa.

        Returns:
            DataFrame com os resultados.
        """
        self._connect()

        if not query_or_path:
            query_or_path = (
                f"SELECT * FROM `{self._project}.{self._dataset}.{self._table}`"
            )

        logger.info("Executando query BigQuery: %s...", query_or_path[:100])
        df = self._client.query(query_or_path).to_dataframe()
        logger.info("Query retornou %d registros", len(df))
        return df


def get_connector(
    source: str, **kwargs
) -> BaseConnector:
    """Factory para obter o conector adequado.

    Args:
        source: Tipo de fonte ('csv', 'oracle', 'bigquery').
        **kwargs: Parâmetros específicos do conector.

    Returns:
        Instância do conector.
    """
    connectors = {
        "csv": lambda: CSVConnector(
            default_path=kwargs.get("path", "")
        ),
        "oracle": lambda: OracleConnector(
            dsn=kwargs.get("dsn", ""),
            user=kwargs.get("user", ""),
            password=kwargs.get("password", ""),
        ),
        "bigquery": lambda: BigQueryConnector(
            project=kwargs.get("project", ""),
            dataset=kwargs.get("dataset", ""),
            table=kwargs.get("table", ""),
        ),
    }

    if source not in connectors:
        raise ValueError(
            f"Fonte '{source}' não suportada. Use: {list(connectors.keys())}"
        )

    return connectors[source]()

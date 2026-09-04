"""
Detecção de anomalias operacionais.

Isolation Forest para identificar padrões atípicos no volume e comportamento.
"""

import logging
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ..config import MODEL_DATA_DIR

logger = logging.getLogger(__name__)

_MODEL_PATH = MODEL_DATA_DIR / "anomaly_detector.joblib"

# Features para detecção de anomalias
ANOMALY_FEATURES = [
    "daily_count",
    "avg_duration_hours",
    "pct_high_priority",
    "pct_kpi_violated",
    "n_unique_categories",
    "n_unique_groups",
    "pct_monitoring",
    "day_of_week",
    "hour_distribution_std",
]


class AnomalyDetector:
    """Detecção de anomalias operacionais com Isolation Forest.

    Identifica dias/períodos anômalos em termos de:
    - Volume de incidentes (picos/vales)
    - Duração média atípica
    - Proporção incomum de prioridades altas
    - Padrões temporais anormais
    """

    def __init__(self, contamination: float = 0.05):
        """
        Args:
            contamination: Fração esperada de anomalias (default: 5%).
        """
        self._model: Optional[IsolationForest] = None
        self._scaler: Optional[StandardScaler] = None
        self._contamination = contamination
        self._is_trained = False
        self._feature_names: list[str] = []

    def train(self, df: pd.DataFrame) -> dict:
        """Treina o detector de anomalias.

        Args:
            df: DataFrame com features de incidentes.

        Returns:
            Dict com métricas e anomalias encontradas no treino.
        """
        daily = self._aggregate_daily(df)

        if len(daily) < 30:
            return {"status": "erro", "mensagem": "Dados insuficientes (mínimo 30 dias)"}

        available = [f for f in ANOMALY_FEATURES if f in daily.columns]
        X = daily[available].fillna(0)
        self._feature_names = available

        # Normaliza features
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        # Treina Isolation Forest
        self._model = IsolationForest(
            contamination=self._contamination,
            n_estimators=200,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )
        self._model.fit(X_scaled)
        self._is_trained = True

        # Detecta anomalias no próprio treino
        scores = self._model.decision_function(X_scaled)
        labels = self._model.predict(X_scaled)

        daily["anomaly_score"] = scores
        daily["is_anomaly"] = labels == -1

        n_anomalies = int(daily["is_anomaly"].sum())
        anomaly_days = daily[daily["is_anomaly"]][["ds", "daily_count", "anomaly_score"]]

        self._save()

        metrics = {
            "status": "treinado",
            "total_dias": len(daily),
            "anomalias_encontradas": n_anomalies,
            "pct_anomalias": round(100 * n_anomalies / len(daily), 2),
            "features": available,
            "dias_anomalos": [
                {
                    "data": row["ds"].strftime("%Y-%m-%d"),
                    "volume": int(row["daily_count"]),
                    "score": round(float(row["anomaly_score"]), 4),
                }
                for _, row in anomaly_days.head(10).iterrows()
            ],
        }

        logger.info(
            "Anomaly Detector treinado: %d anomalias em %d dias (%.1f%%)",
            n_anomalies, len(daily), 100 * n_anomalies / len(daily),
        )
        return metrics

    def detect(
        self,
        df: pd.DataFrame,
        period: Optional[str] = None,
        threshold: float = -0.3,
    ) -> dict:
        """Detecta anomalias no período especificado.

        Args:
            df: DataFrame com dados de incidentes.
            period: Período para análise ('7d', '30d', '90d', ou None para tudo).
            threshold: Score abaixo do qual é anomalia (mais negativo = mais anômalo).

        Returns:
            Dict com anomalias detectadas e estatísticas.
        """
        self._load()
        if not self._is_trained or self._model is None:
            return {"erro": "Modelo não treinado"}

        daily = self._aggregate_daily(df)

        # Filtra por período
        if period and "ds" in daily.columns:
            days = int(period.replace("d", ""))
            cutoff = daily["ds"].max() - pd.Timedelta(days=days)
            daily = daily[daily["ds"] >= cutoff]

        available = [f for f in self._feature_names if f in daily.columns]
        X = daily[available].fillna(0)
        X_scaled = self._scaler.transform(X)

        scores = self._model.decision_function(X_scaled)
        labels = self._model.predict(X_scaled)

        daily["anomaly_score"] = scores
        daily["is_anomaly"] = labels == -1

        anomalies = daily[daily["is_anomaly"]].copy()

        # Classifica tipo de anomalia
        anomaly_list = []
        for _, row in anomalies.iterrows():
            anomaly_type = self._classify_anomaly(row, daily)
            anomaly_list.append({
                "data": row["ds"].strftime("%Y-%m-%d"),
                "dia_semana": row["ds"].strftime("%A"),
                "volume": int(row["daily_count"]),
                "score": round(float(row["anomaly_score"]), 4),
                "tipo": anomaly_type,
                "severidade": self._classify_severity(row["anomaly_score"]),
            })

        # Estatísticas
        normal = daily[~daily["is_anomaly"]]

        # Timeline diária completa para contextualizar o gráfico
        timeline = [
            {
                "data": row["ds"].strftime("%Y-%m-%d"),
                "volume": int(row["daily_count"]),
                "is_anomaly": bool(row["is_anomaly"]),
                "score": round(float(row["anomaly_score"]), 4),
            }
            for _, row in daily.sort_values("ds").iterrows()
        ]

        result = {
            "periodo": period or "completo",
            "total_dias_analisados": len(daily),
            "anomalias_encontradas": len(anomaly_list),
            "media_normal": round(float(normal["daily_count"].mean()), 1) if len(normal) > 0 else 0,
            "desvio_normal": round(float(normal["daily_count"].std()), 1) if len(normal) > 1 else 0,
            "anomalias": sorted(anomaly_list, key=lambda x: x["score"]),
            "timeline": timeline,
        }

        return result

    def _aggregate_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        """Agrega dados em nível diário para detecção."""
        if "data_abertura" not in df.columns:
            if "aberto" in df.columns:
                df = df.copy()
                df["data_abertura"] = df["aberto"].dt.date

        if "data_abertura" not in df.columns:
            return pd.DataFrame()

        agg_dict = {"data_abertura": "count"}
        rename_map = {"data_abertura": "daily_count"}

        # Adiciona agregações condicionais
        if "duracao_horas" in df.columns:
            agg_dict["duracao_horas"] = "mean"
            rename_map["duracao_horas"] = "avg_duration_hours"

        daily = df.groupby("data_abertura").agg(**{
            "daily_count": ("data_abertura", "count"),
        })

        # Features adicionais
        if "duracao_horas" in df.columns:
            dur = df.groupby("data_abertura")["duracao_horas"].mean()
            daily["avg_duration_hours"] = dur

        if "prioridade_num" in df.columns:
            high = df[df["prioridade_num"] <= 2].groupby("data_abertura").size()
            daily["pct_high_priority"] = (high / daily["daily_count"]).fillna(0)

        if "kpi_violado" in df.columns:
            viol = df[df["kpi_violado"] == True].groupby("data_abertura").size()  # noqa: E712
            daily["pct_kpi_violated"] = (viol / daily["daily_count"]).fillna(0)

        if "categoria" in df.columns:
            uc = df.groupby("data_abertura")["categoria"].nunique()
            daily["n_unique_categories"] = uc

        if "grupo_designado" in df.columns:
            ug = df.groupby("data_abertura")["grupo_designado"].nunique()
            daily["n_unique_groups"] = ug

        if "is_monitoramento" in df.columns:
            mon = df.groupby("data_abertura")["is_monitoramento"].mean()
            daily["pct_monitoring"] = mon

        daily = daily.reset_index()
        daily.columns = ["ds"] + list(daily.columns[1:])
        daily["ds"] = pd.to_datetime(daily["ds"])
        daily["day_of_week"] = daily["ds"].dt.dayofweek

        # Std da distribuição horária (proxy para "irregularidade temporal")
        if "hora_abertura" in df.columns:
            hour_std = df.groupby("data_abertura")["hora_abertura"].std().fillna(0)
            hour_std.index = pd.to_datetime(hour_std.index)
            daily = daily.set_index("ds")
            daily["hour_distribution_std"] = hour_std
            daily = daily.reset_index()

        daily = daily.sort_values("ds").reset_index(drop=True)

        # Descarta o resíduo esparso de 2023-2024. Sem isto o Isolation Forest
        # aprende que "normal" é a média entre dois regimes e passa a apontar
        # como anômalos os dias de 2023 com volume 1-3 — que são apenas dados
        # esparsos, não incidentes operacionais relevantes.
        from ..data.feature_engineering import trim_to_dense_period
        return trim_to_dense_period(daily)

    @staticmethod
    def _classify_anomaly(row: pd.Series, daily: pd.DataFrame) -> str:
        """Classifica o tipo de anomalia com base no contexto."""
        mean_vol = daily["daily_count"].mean()
        if row["daily_count"] > mean_vol * 2:
            return "pico_volume"
        elif row["daily_count"] < mean_vol * 0.3:
            return "vale_volume"
        elif "avg_duration_hours" in row and row.get("avg_duration_hours", 0) > daily.get("avg_duration_hours", pd.Series([0])).mean() * 2:
            return "duracao_atipica"
        elif "pct_high_priority" in row and row.get("pct_high_priority", 0) > 0.5:
            return "concentracao_criticos"
        return "padrao_atipico"

    @staticmethod
    def _classify_severity(score: float) -> str:
        """Classifica a severidade da anomalia pelo score."""
        if score < -0.3:
            return "🔴 CRITICA"
        elif score < -0.15:
            return "🟠 ALTA"
        elif score < -0.05:
            return "🟡 MEDIA"
        return "🟢 BAIXA"

    def _save(self):
        if self._model and self._scaler:
            joblib.dump(
                {"model": self._model, "scaler": self._scaler, "features": self._feature_names},
                _MODEL_PATH,
            )

    def _load(self):
        if not self._is_trained and _MODEL_PATH.exists():
            data = joblib.load(_MODEL_PATH)
            self._model = data["model"]
            self._scaler = data["scaler"]
            self._feature_names = data["features"]
            self._is_trained = True


# Singleton
_INSTANCE: Optional[AnomalyDetector] = None


def get_anomaly_detector() -> AnomalyDetector:
    """Retorna a instância singleton do detector de anomalias."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = AnomalyDetector()
    return _INSTANCE

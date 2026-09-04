"""
Modelo de previsão de volume de incidentes.

Ensemble: Prophet (sazonalidade) + LightGBM (features contextuais).
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from ..config import MODEL_DATA_DIR

logger = logging.getLogger(__name__)

_MODEL_PATH_PROPHET = MODEL_DATA_DIR / "forecaster_prophet.joblib"
_MODEL_PATH_LGBM = MODEL_DATA_DIR / "forecaster_lgbm.joblib"

# Pesos do ensemble
PROPHET_WEIGHT = 0.6
LGBM_WEIGHT = 0.4


class VolumeForecaster:
    """Previsão de volume de incidentes D+1 e D+7.

    Combina Prophet (captura sazonalidade diária/semanal/mensal)
    com LightGBM (captura interações complexas de features).
    """

    def __init__(self):
        self._prophet_model = None
        self._lgbm_model = None
        self._is_trained = False
        # Última linha de features diárias observada, usada para projetar o
        # futuro no LightGBM (ver _build_future_features).
        self._last_context: dict = {}
        self._lgbm_features: list[str] = []

    def train(self, daily_series: pd.DataFrame, feature_df: Optional[pd.DataFrame] = None) -> dict:
        """Treina os modelos de previsão.

        Args:
            daily_series: DataFrame com colunas ['ds', 'y'] para Prophet.
            feature_df: DataFrame com features agregadas por dia para LightGBM.

        Returns:
            Dict com métricas de treinamento.
        """
        from ..data.feature_engineering import trim_to_dense_period

        metrics = {}

        # Descarta o resíduo esparso de 2023-2024 (ver trim_to_dense_period).
        n_original = len(daily_series)
        daily_series = trim_to_dense_period(daily_series)
        metrics["periodo_treino"] = {
            "dias_disponiveis": n_original,
            "dias_utilizados": len(daily_series),
            "inicio": str(daily_series["ds"].min().date()),
            "fim": str(daily_series["ds"].max().date()),
        }

        # ── Prophet ─────────────────────────────────────────────────────
        logger.info("Treinando Prophet com %d dias de dados...", len(daily_series))
        try:
            from prophet import Prophet

            self._prophet_model = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=True,
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10.0,
                interval_width=0.90,
            )
            # Adiciona sazonalidade mensal custom
            self._prophet_model.add_seasonality(
                name="monthly", period=30.5, fourier_order=5
            )

            self._prophet_model.fit(daily_series)
            metrics["prophet"] = {"status": "treinado", "dias_treino": len(daily_series)}
        except Exception as e:
            logger.error("Erro ao treinar Prophet: %s", e)
            metrics["prophet"] = {"status": "erro", "mensagem": str(e)}

        # ── LightGBM ───────────────────────────────────────────────────
        if feature_df is not None and len(feature_df) > 30:
            logger.info("Treinando LightGBM com %d registros...", len(feature_df))
            try:
                import lightgbm as lgb

                # Prepara features de séries temporais agregadas por dia
                daily_features = self._build_lgbm_features(feature_df)

                if len(daily_features) > 14:
                    X = daily_features.drop(columns=["ds", "y"], errors="ignore")
                    y = daily_features["y"]

                    # Train/val split temporal (últimos 20% como validação)
                    split_idx = int(len(X) * 0.8)
                    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
                    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

                    train_set = lgb.Dataset(X_train, label=y_train)
                    val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)

                    params = {
                        "objective": "regression",
                        "metric": "mae",
                        "num_leaves": 31,
                        "learning_rate": 0.05,
                        "feature_fraction": 0.8,
                        "bagging_fraction": 0.8,
                        "bagging_freq": 5,
                        "verbose": -1,
                    }

                    self._lgbm_model = lgb.train(
                        params,
                        train_set,
                        valid_sets=[val_set],
                        num_boost_round=200,
                        callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)],
                    )

                    # Guarda o contexto do último dia observado para projetar
                    # o futuro sem zerar lags/rolling (que ficariam fora da
                    # distribuição de treino e colapsariam a previsão).
                    self._lgbm_features = list(X.columns)
                    ultimo = daily_features.iloc[-1]
                    self._last_context = {
                        "avg_priority": float(ultimo["avg_priority"]),
                        "pct_monitoring": float(ultimo["pct_monitoring"]),
                        "n_categories": float(ultimo["n_categories"]),
                        "lag_1": float(ultimo["y"]),
                        "lag_7": float(daily_features["y"].iloc[-7])
                        if len(daily_features) >= 7 else float(ultimo["y"]),
                        "rolling_7": float(daily_features["y"].tail(7).mean()),
                        "rolling_30": float(daily_features["y"].tail(30).mean()),
                    }

                    # Métricas
                    val_pred = self._lgbm_model.predict(X_val)
                    mae = float(np.mean(np.abs(y_val.values - val_pred)))
                    metrics["lgbm"] = {
                        "status": "treinado",
                        "mae_validacao": round(mae, 2),
                        "features": list(X.columns),
                    }
            except Exception as e:
                logger.error("Erro ao treinar LightGBM: %s", e)
                metrics["lgbm"] = {"status": "erro", "mensagem": str(e)}

        self._is_trained = True
        self._save()

        logger.info("Forecaster treinado: %s", metrics)
        return metrics

    def predict(self, horizon: int = 7) -> dict:
        """Gera previsão de volume de incidentes.

        Args:
            horizon: Número de dias a prever (1 = D+1, 7 = D+7).

        Returns:
            Dict com previsões, intervalos de confiança e fonte.
        """
        self._load()

        if not self._is_trained or (self._prophet_model is None and self._lgbm_model is None):
            return {"erro": "Modelo não treinado. Use a tool 'load_dataset' primeiro."}

        # ── Prophet prediction ──────────────────────────────────────────
        if self._prophet_model is not None:
            future = self._prophet_model.make_future_dataframe(periods=horizon)
            forecast = self._prophet_model.predict(future)
            prophet_pred = forecast.tail(horizon)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
            dates = [row["ds"] for _, row in prophet_pred.iterrows()]
        else:
            prophet_pred = None
            last_date = self._last_context.get("last_date")
            if last_date is None:
                from ..data.pipeline import get_cached_data
                df = get_cached_data()
                if df is not None and "aberto" in df.columns:
                    last_date = pd.to_datetime(df["aberto"]).max().floor("D")
                else:
                    last_date = pd.Timestamp.now().floor("D")
            dates = [last_date + pd.Timedelta(days=i) for i in range(1, horizon + 1)]

        modelo_str = "Prophet" + (" + LightGBM (ensemble)" if self._lgbm_model else "") if self._prophet_model else "LightGBM"

        result = {
            "horizonte_dias": horizon,
            "previsoes": [],
            "modelo": modelo_str,
        }

        for idx, dt in enumerate(dates):
            row = prophet_pred.iloc[idx] if prophet_pred is not None else None
            yhat = float(row["yhat"]) if row is not None else None
            yhat_lower = float(row["yhat_lower"]) if row is not None else None
            yhat_upper = float(row["yhat_upper"]) if row is not None else None

            day_pred = {
                "data": dt.strftime("%Y-%m-%d"),
                "dia_semana": dt.strftime("%A"),
                "previsao_volume": max(0, round(yhat)) if yhat is not None else 0,
                "intervalo_inferior": max(0, round(yhat_lower)) if yhat_lower is not None else 0,
                "intervalo_superior": max(0, round(yhat_upper)) if yhat_upper is not None else 0,
            }

            # Se LightGBM disponível, faz ensemble ou previsão direta
            if self._lgbm_model is not None:
                try:
                    lgbm_features = self._build_future_features(dt)
                    lgbm_pred = float(self._lgbm_model.predict([lgbm_features])[0])
                    if yhat is not None:
                        ensemble = (
                            PROPHET_WEIGHT * yhat + LGBM_WEIGHT * lgbm_pred
                        )
                        day_pred["previsao_volume"] = max(0, round(ensemble))
                        day_pred["prophet_puro"] = max(0, round(yhat))
                        day_pred["lgbm_puro"] = max(0, round(lgbm_pred))
                    else:
                        day_pred["previsao_volume"] = max(0, round(lgbm_pred))
                        day_pred["lgbm_puro"] = max(0, round(lgbm_pred))
                        day_pred["intervalo_inferior"] = max(0, round(lgbm_pred * 0.85))
                        day_pred["intervalo_superior"] = max(0, round(lgbm_pred * 1.15))
                except Exception:
                    pass

            result["previsoes"].append(day_pred)

        return result

    def _build_lgbm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Agrega features por dia para o LightGBM."""
        if "data_abertura" not in df.columns and "aberto" in df.columns:
            df["data_abertura"] = df["aberto"].dt.date

        daily = df.groupby("data_abertura").agg(
            y=("numero", "count") if "numero" in df.columns else ("data_abertura", "count"),
            avg_priority=("prioridade_num", "mean"),
            pct_monitoring=(
                "is_monitoramento", "mean"
            ) if "is_monitoramento" in df.columns else ("prioridade_num", "count"),
            n_categories=(
                "categoria_encoded", "nunique"
            ) if "categoria_encoded" in df.columns else ("prioridade_num", "count"),
        ).reset_index()

        daily.columns = ["ds", "y", "avg_priority", "pct_monitoring", "n_categories"]
        daily["ds"] = pd.to_datetime(daily["ds"])
        daily = daily.sort_values("ds")

        # Mesmo recorte aplicado ao Prophet: os lags só fazem sentido dentro
        # de um regime contínuo.
        from ..data.feature_engineering import trim_to_dense_period
        daily = trim_to_dense_period(daily)

        # Features temporais
        daily["day_of_week"] = daily["ds"].dt.dayofweek
        daily["month"] = daily["ds"].dt.month
        daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)

        # Lags
        daily["lag_1"] = daily["y"].shift(1).fillna(0)
        daily["lag_7"] = daily["y"].shift(7).fillna(0)
        daily["rolling_7"] = daily["y"].rolling(7, min_periods=1).mean()
        daily["rolling_30"] = daily["y"].rolling(30, min_periods=1).mean()

        return daily.dropna()

    def _build_future_features(self, date: pd.Timestamp) -> list:
        """Constrói features para uma data futura (para LightGBM).

        Lags e médias móveis não existem para datas futuras. Zerá-los joga a
        entrada para fora da distribuição de treino e faz o modelo prever
        valores absurdos, então repetimos o contexto do último dia observado
        (persistência) e deixamos apenas o calendário variar.

        Args:
            date: Data a prever.

        Returns:
            Lista de features na mesma ordem usada no treino.
        """
        ctx = self._last_context
        calendario = {
            "day_of_week": date.dayofweek,
            "month": date.month,
            "is_weekend": int(date.dayofweek >= 5),
        }

        if not ctx or not self._lgbm_features:
            raise ValueError("Contexto do LightGBM indisponível; retreine o forecaster.")

        return [
            calendario.get(nome, ctx.get(nome, 0.0))
            for nome in self._lgbm_features
        ]

    def _save(self):
        """Persiste modelos em disco."""
        if self._prophet_model:
            joblib.dump(self._prophet_model, _MODEL_PATH_PROPHET)
        if self._lgbm_model:
            # O contexto do último dia vai junto: sem ele o modelo carregado
            # não consegue montar as features futuras.
            joblib.dump(
                {
                    "model": self._lgbm_model,
                    "last_context": self._last_context,
                    "features": self._lgbm_features,
                },
                _MODEL_PATH_LGBM,
            )

    def _load(self):
        """Carrega modelos do disco."""
        if not self._is_trained:
            if _MODEL_PATH_PROPHET.exists():
                try:
                    self._prophet_model = joblib.load(_MODEL_PATH_PROPHET)
                    self._is_trained = True
                except Exception as e:
                    logger.warning("Não foi possível carregar o modelo Prophet do disco: %s", e)
            if _MODEL_PATH_LGBM.exists():
                try:
                    data = joblib.load(_MODEL_PATH_LGBM)
                    # Formato antigo persistia só o booster.
                    if isinstance(data, dict) and "model" in data:
                        self._lgbm_model = data["model"]
                        self._last_context = data.get("last_context", {})
                        self._lgbm_features = data.get("features", [])
                    else:
                        self._lgbm_model = data
                        self._last_context = {}
                        self._lgbm_features = []
                    self._is_trained = True
                except Exception as e:
                    logger.warning("Não foi possível carregar o modelo LightGBM do disco: %s", e)


# Singleton
_INSTANCE: Optional[VolumeForecaster] = None


def get_forecaster() -> VolumeForecaster:
    """Retorna a instância singleton do forecaster."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = VolumeForecaster()
    return _INSTANCE

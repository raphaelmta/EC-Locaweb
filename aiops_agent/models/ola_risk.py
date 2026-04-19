"""
Modelo de classificação de risco de violação de OLA.

LightGBM Classifier com SHAP para explicabilidade.
"""

import logging
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from ..config import MODEL_DATA_DIR, SLA_LIMITS_HOURS

logger = logging.getLogger(__name__)

_MODEL_PATH = MODEL_DATA_DIR / "ola_risk_model.joblib"

# Features usadas pelo modelo
OLA_FEATURES = [
    "prioridade_num",
    "hora_abertura",
    "dia_semana",
    "mes",
    "is_weekend",
    "is_business_hours",
    "is_monitoramento",
    "is_child_incident",
    "categoria_encoded",
    "grupo_designado_encoded",
    "rolling_7d_count",
    "lag_1d_count",
]


class OLARiskClassifier:
    """Classificador de risco de violação de OLA/SLA.

    Usa LightGBM para prever a probabilidade de um incidente
    exceder o tempo limite de resolução definido pelo SLA.
    """

    def __init__(self):
        self._model = None
        self._is_trained = False
        self._feature_names: list[str] = []

    def train(self, df: pd.DataFrame) -> dict:
        """Treina o classificador de risco de OLA.

        Args:
            df: DataFrame com features e coluna 'sla_violado_calc'.

        Returns:
            Dict com métricas de treinamento (AUC-ROC, precision, recall).
        """
        import lightgbm as lgb
        from sklearn.metrics import (
            roc_auc_score, precision_score, recall_score, f1_score,
        )

        # Filtra apenas incidentes que entram no KPI
        mask = df.get("entrou_kpi", pd.Series(True, index=df.index))
        kpi_df = df[mask == True].copy()  # noqa: E712

        if len(kpi_df) < 100:
            return {"status": "erro", "mensagem": "Dados insuficientes para treino"}

        # Prepara target
        if "sla_violado_calc" not in kpi_df.columns:
            kpi_df["sla_violado_calc"] = self._calculate_sla_violation(kpi_df)

        target = kpi_df["sla_violado_calc"].astype(int)

        # Seleciona features disponíveis
        available = [f for f in OLA_FEATURES if f in kpi_df.columns]
        X = kpi_df[available].fillna(0)
        self._feature_names = available

        # Split temporal (80/20)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = target.iloc[:split_idx], target.iloc[split_idx:]

        logger.info(
            "Treinando OLA Risk: %d treino, %d validação, %.1f%% positivos",
            len(X_train), len(X_val),
            100 * y_train.mean(),
        )

        train_set = lgb.Dataset(X_train, label=y_train)
        val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)

        params = {
            "objective": "binary",
            "metric": "auc",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "is_unbalance": True,  # trata desbalanceamento
            "verbose": -1,
        }

        self._model = lgb.train(
            params,
            train_set,
            valid_sets=[val_set],
            num_boost_round=300,
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)],
        )
        self._is_trained = True

        # Métricas
        val_proba = self._model.predict(X_val)
        val_pred = (val_proba >= 0.5).astype(int)

        metrics = {
            "status": "treinado",
            "auc_roc": round(roc_auc_score(y_val, val_proba), 4),
            "precision": round(precision_score(y_val, val_pred, zero_division=0), 4),
            "recall": round(recall_score(y_val, val_pred, zero_division=0), 4),
            "f1": round(f1_score(y_val, val_pred, zero_division=0), 4),
            "n_treino": len(X_train),
            "n_validacao": len(X_val),
            "pct_violacoes": round(100 * target.mean(), 2),
            "features": available,
        }

        self._save()
        logger.info("OLA Risk treinado: AUC=%.4f, F1=%.4f", metrics["auc_roc"], metrics["f1"])
        return metrics

    def predict(self, df: pd.DataFrame) -> list[dict]:
        """Prediz risco de violação de OLA para incidentes.

        Args:
            df: DataFrame com as features necessárias.

        Returns:
            Lista de dicts com probabilidade e nivel de risco.
        """
        self._load()
        if not self._is_trained or self._model is None:
            return [{"erro": "Modelo não treinado"}]

        available = [f for f in self._feature_names if f in df.columns]
        X = df[available].fillna(0)

        probabilities = self._model.predict(X)
        results = []

        for i, prob in enumerate(probabilities):
            risk_level = self._classify_risk(prob)
            result = {
                "indice": int(i),
                "probabilidade_violacao": round(float(prob), 4),
                "nivel_risco": risk_level,
            }
            if "numero" in df.columns:
                result["incidente"] = str(df.iloc[i]["numero"])
            if "prioridade" in df.columns:
                result["prioridade"] = str(df.iloc[i]["prioridade"])

            results.append(result)

        return results

    def predict_single(self, features: dict) -> dict:
        """Prediz risco para um único incidente.

        Args:
            features: Dict com os valores das features.

        Returns:
            Dict com probabilidade, nível de risco e explicação.
        """
        self._load()
        if not self._is_trained or self._model is None:
            return {"erro": "Modelo não treinado"}

        X = pd.DataFrame([features])
        available = [f for f in self._feature_names if f in X.columns]
        X = X[available].fillna(0)

        prob = float(self._model.predict(X)[0])
        risk_level = self._classify_risk(prob)

        result = {
            "probabilidade_violacao": round(prob, 4),
            "nivel_risco": risk_level,
            "emoji": {"ALTO": "🔴", "MEDIO": "🟠", "BAIXO": "🟡", "MINIMO": "🟢"}[risk_level],
        }

        # Feature importance para explicabilidade
        try:
            importance = dict(zip(available, self._model.feature_importance("gain")))
            top_features = sorted(importance.items(), key=lambda x: -x[1])[:5]
            result["fatores_principais"] = [
                {"feature": feat, "importancia": round(imp, 2)}
                for feat, imp in top_features
            ]
        except Exception:
            pass

        return result

    def get_shap_explanation(self, df: pd.DataFrame, idx: int = 0) -> dict:
        """Gera explicação SHAP para uma previsão específica.

        Args:
            df: DataFrame de features.
            idx: Índice do registro a explicar.

        Returns:
            Dict com SHAP values e visualização.
        """
        self._load()
        if self._model is None:
            return {"erro": "Modelo não treinado"}

        try:
            import shap

            available = [f for f in self._feature_names if f in df.columns]
            X = df[available].fillna(0)

            explainer = shap.TreeExplainer(self._model)
            shap_values = explainer.shap_values(X.iloc[[idx]])

            feature_impact = sorted(
                zip(available, shap_values[0]),
                key=lambda x: abs(x[1]),
                reverse=True,
            )

            return {
                "base_value": round(float(explainer.expected_value), 4),
                "predição": round(float(self._model.predict(X.iloc[[idx]])[0]), 4),
                "fatores": [
                    {
                        "feature": feat,
                        "valor": round(float(X.iloc[idx][feat]), 4),
                        "impacto_shap": round(float(impact), 4),
                        "direcao": "↑ aumenta risco" if impact > 0 else "↓ diminui risco",
                    }
                    for feat, impact in feature_impact[:8]
                ],
            }
        except ImportError:
            return {"erro": "SHAP não instalado"}

    def _calculate_sla_violation(self, df: pd.DataFrame) -> pd.Series:
        """Calcula se o SLA foi violado com base na duração e prioridade."""
        def check_violation(row):
            pri = row.get("prioridade_num", 5)
            dur_hrs = row.get("duracao_horas", 0)
            if pd.isna(pri) or pd.isna(dur_hrs):
                return 0
            limit = SLA_LIMITS_HOURS.get(int(pri), 96)
            return 1 if dur_hrs > limit else 0

        return df.apply(check_violation, axis=1)

    @staticmethod
    def _classify_risk(prob: float) -> str:
        """Classifica a probabilidade em nível de risco."""
        if prob >= 0.75:
            return "ALTO"
        elif prob >= 0.50:
            return "MEDIO"
        elif prob >= 0.25:
            return "BAIXO"
        return "MINIMO"

    def _save(self):
        """Persiste modelo em disco."""
        if self._model:
            joblib.dump(
                {"model": self._model, "features": self._feature_names},
                _MODEL_PATH,
            )

    def _load(self):
        """Carrega modelo do disco."""
        if not self._is_trained and _MODEL_PATH.exists():
            data = joblib.load(_MODEL_PATH)
            self._model = data["model"]
            self._feature_names = data["features"]
            self._is_trained = True


# Singleton
_INSTANCE: Optional[OLARiskClassifier] = None


def get_ola_classifier() -> OLARiskClassifier:
    """Retorna a instância singleton do classificador OLA."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = OLARiskClassifier()
    return _INSTANCE

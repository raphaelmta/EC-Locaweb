"""
Segmentação de incidentes por clusters.

K-Means com seleção automática de K via Silhouette Score.
"""

import logging
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..config import MODEL_DATA_DIR

logger = logging.getLogger(__name__)

_MODEL_PATH = MODEL_DATA_DIR / "clusterer.joblib"

# Features para clustering
CLUSTER_FEATURES = [
    "prioridade_num",
    "hora_abertura",
    "dia_semana",
    "is_weekend",
    "is_business_hours",
    "duracao_horas",
    "sla_ratio",
    "is_monitoramento",
    "is_child_incident",
    "is_sem_intervencao",
    "categoria_encoded",
    "grupo_designado_encoded",
]


class IncidentClusterer:
    """Segmentação de incidentes em clusters comportamentais.

    Usa K-Means com PCA para redução de dimensionalidade e
    Silhouette Score para seleção automática do número de clusters.
    """

    def __init__(self, max_k: int = 8):
        """
        Args:
            max_k: Número máximo de clusters a testar.
        """
        self._model: Optional[KMeans] = None
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._max_k = max_k
        self._best_k = 0
        self._is_trained = False
        self._feature_names: list[str] = []
        self._cluster_profiles: dict = {}

    def train(self, df: pd.DataFrame, n_clusters: Optional[int] = None) -> dict:
        """Treina o modelo de clustering.

        Args:
            df: DataFrame com features de incidentes.
            n_clusters: Número de clusters (se None, seleciona automaticamente).

        Returns:
            Dict com métricas e perfis dos clusters.
        """
        from sklearn.metrics import silhouette_score

        available = [f for f in CLUSTER_FEATURES if f in df.columns]
        X = df[available].fillna(0).copy()
        self._feature_names = available

        if len(X) < 100:
            return {"status": "erro", "mensagem": "Dados insuficientes para clustering"}

        # Amostra para performance (K-Means é lento com 120K+)
        sample_size = min(len(X), 20000)
        X_sample = X.sample(n=sample_size, random_state=42)

        # Normaliza
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_sample)

        # PCA (mantém 95% da variância)
        self._pca = PCA(n_components=0.95, random_state=42)
        X_pca = self._pca.fit_transform(X_scaled)

        logger.info(
            "PCA: %d features → %d componentes (%.1f%% variância)",
            len(available), X_pca.shape[1],
            100 * sum(self._pca.explained_variance_ratio_),
        )

        # ── Seleção automática de K ─────────────────────────────────────
        if n_clusters is None:
            best_score = -1
            best_k = 3
            scores = {}

            for k in range(2, self._max_k + 1):
                km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
                labels = km.fit_predict(X_pca)
                score = silhouette_score(X_pca, labels, sample_size=5000)
                scores[k] = round(score, 4)

                if score > best_score:
                    best_score = score
                    best_k = k

            self._best_k = best_k
            logger.info("Silhouette scores: %s → best K=%d", scores, best_k)
        else:
            self._best_k = n_clusters

        # ── Treina modelo final ─────────────────────────────────────────
        self._model = KMeans(
            n_clusters=self._best_k,
            random_state=42,
            n_init=10,
            max_iter=300,
        )
        cluster_labels = self._model.fit_predict(X_pca)

        # ── Perfis dos clusters ─────────────────────────────────────────
        X_sample_with_labels = X_sample.copy()
        X_sample_with_labels["cluster"] = cluster_labels
        self._cluster_profiles = self._build_profiles(X_sample_with_labels, df)

        self._is_trained = True
        self._save()

        final_score = silhouette_score(X_pca, cluster_labels, sample_size=5000)

        return {
            "status": "treinado",
            "n_clusters": self._best_k,
            "silhouette_score": round(final_score, 4),
            "n_amostras": sample_size,
            "n_componentes_pca": int(X_pca.shape[1]),
            "variancia_explicada": round(100 * sum(self._pca.explained_variance_ratio_), 2),
            "perfis": self._cluster_profiles,
        }

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Atribui clusters a novos incidentes.

        Args:
            df: DataFrame com features.

        Returns:
            DataFrame original com coluna 'cluster' adicionada.
        """
        self._load()
        if not self._is_trained or self._model is None:
            raise ValueError("Modelo não treinado")

        available = [f for f in self._feature_names if f in df.columns]
        X = df[available].fillna(0)
        X_scaled = self._scaler.transform(X)
        X_pca = self._pca.transform(X_scaled)

        df = df.copy()
        df["cluster"] = self._model.predict(X_pca)
        return df

    def get_cluster_profile(self, cluster_id: int) -> dict:
        """Retorna o perfil detalhado de um cluster.

        Args:
            cluster_id: ID do cluster (0-indexed).

        Returns:
            Dict com estatísticas e características do cluster.
        """
        self._load()
        if not self._cluster_profiles:
            return {"erro": "Modelo não treinado ou perfis não disponíveis"}

        key = str(cluster_id)
        if key not in self._cluster_profiles:
            return {"erro": f"Cluster {cluster_id} não encontrado"}

        return self._cluster_profiles[key]

    def get_all_profiles(self) -> dict:
        """Retorna os perfis de todos os clusters, indexados por id (string).

        Returns:
            Dict ``{"0": {...}, "1": {...}}``; vazio se o modelo não foi treinado.
        """
        self._load()
        return self._cluster_profiles or {}

    def get_pca_coordinates(self, df: pd.DataFrame) -> list[dict]:
        """Retorna coordenadas PCA 2D para visualização.

        Args:
            df: DataFrame com features.

        Returns:
            Lista de dicts com x, y, cluster para plotagem.
        """
        self._load()
        if not self._is_trained:
            return []

        available = [f for f in self._feature_names if f in df.columns]
        X = df[available].fillna(0)

        # Amostra para visualização
        sample_size = min(len(X), 5000)
        sample_idx = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X.iloc[sample_idx]

        X_scaled = self._scaler.transform(X_sample)
        X_pca = self._pca.transform(X_scaled)
        labels = self._model.predict(X_pca)

        # Usa apenas 2 primeiros componentes para visualização
        coords = []
        for i in range(len(X_sample)):
            coords.append({
                "x": round(float(X_pca[i, 0]), 4),
                "y": round(float(X_pca[i, 1]), 4) if X_pca.shape[1] > 1 else 0,
                "cluster": int(labels[i]),
            })

        return coords

    def _build_profiles(
        self,
        clustered_df: pd.DataFrame,
        original_df: pd.DataFrame,
    ) -> dict:
        """Constrói perfis descritivos para cada cluster."""
        profiles = {}

        for cluster_id in range(self._best_k):
            mask = clustered_df["cluster"] == cluster_id
            cluster_data = clustered_df[mask]
            n = len(cluster_data)

            profile = {
                "cluster_id": cluster_id,
                "tamanho": n,
                "pct_total": round(100 * n / len(clustered_df), 2),
            }

            # Estatísticas das features
            for feat in self._feature_names:
                if feat in cluster_data.columns:
                    profile[f"media_{feat}"] = round(float(cluster_data[feat].mean()), 3)

            # Nome descritivo automático baseado nas características
            profile["nome_sugerido"] = self._suggest_name(profile)

            profiles[str(cluster_id)] = profile

        self._desambiguar_nomes(profiles)
        return profiles

    @staticmethod
    def _desambiguar_nomes(profiles: dict) -> None:
        """Garante nomes únicos entre clusters, alterando ``profiles`` no local.

        Mesmo com o nome composto, dois clusters podem colidir. Nesse caso
        anexamos o traço que melhor os separa (duração média), preservando a
        legibilidade da legenda.
        """
        from collections import defaultdict

        por_nome = defaultdict(list)
        for cid, prof in profiles.items():
            por_nome[prof["nome_sugerido"]].append(cid)

        for nome, ids in por_nome.items():
            if len(ids) < 2:
                continue
            # Ordena por duração média: o sufixo passa a ter significado.
            ids_ordenados = sorted(ids, key=lambda c: profiles[c].get("media_duracao_horas", 0))
            for pos, cid in enumerate(ids_ordenados, start=1):
                dur = profiles[cid].get("media_duracao_horas", 0)
                profiles[cid]["nome_sugerido"] = f"{nome} (perfil {pos}: ~{dur:.0f}h)"

    @staticmethod
    def _suggest_name(profile: dict) -> str:
        """Sugere um nome descritivo para o cluster.

        O nome é composto por origem + comportamento dominante + janela de
        horário. Um rótulo baseado só na origem não serve: ~85% dos
        incidentes vêm de monitoramento, então quase todos os clusters
        receberiam a mesma etiqueta e a legenda do gráfico perderia sentido.
        """
        pri = profile.get("media_prioridade_num", 3)
        mon = profile.get("media_is_monitoramento", 0)
        dur = profile.get("media_duracao_horas", 0)
        sem_int = profile.get("media_is_sem_intervencao", 0)
        filho = profile.get("media_is_child_incident", 0)
        fds = profile.get("media_is_weekend", 0)
        comercial = profile.get("media_is_business_hours", 0)
        sla = profile.get("media_sla_ratio", 0)

        if mon > 0.7:
            base = "Alertas de Monitoramento"
        elif mon < 0.3:
            base = "Chamados Manuais"
        else:
            base = "Incidentes Mistos"

        if filho > 0.7:
            traco = "em cascata"
        elif sla > 1.0:
            traco = "com OLA estourado"
        elif dur > 12:
            traco = "de longa duração"
        elif sem_int > 0.7:
            traco = "auto-resolvidos"
        elif pri <= 2.5:
            traco = "de alta prioridade"
        elif pri >= 3.8:
            traco = "de baixa prioridade"
        else:
            traco = ""

        if fds > 0.7:
            janela = "— fim de semana"
        elif comercial > 0.85:
            janela = "— horário comercial"
        elif comercial < 0.2:
            janela = "— fora do horário"
        else:
            janela = ""

        return " ".join(p for p in (base, traco, janela) if p)

    def _save(self):
        if self._model and self._scaler and self._pca:
            joblib.dump({
                "model": self._model,
                "scaler": self._scaler,
                "pca": self._pca,
                "features": self._feature_names,
                "best_k": self._best_k,
                "profiles": self._cluster_profiles,
            }, _MODEL_PATH)

    def _load(self):
        if not self._is_trained and _MODEL_PATH.exists():
            data = joblib.load(_MODEL_PATH)
            self._model = data["model"]
            self._scaler = data["scaler"]
            self._pca = data["pca"]
            self._feature_names = data["features"]
            self._best_k = data["best_k"]
            self._cluster_profiles = data["profiles"]
            self._is_trained = True


# Singleton
_INSTANCE: Optional[IncidentClusterer] = None


def get_clusterer() -> IncidentClusterer:
    """Retorna a instância singleton do clusterer."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = IncidentClusterer()
    return _INSTANCE

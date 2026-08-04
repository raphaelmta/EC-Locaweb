"""
Tools ADK para segmentação e clustering de incidentes.
"""

import logging

from ..data.pipeline import get_cached_data
from ..data.feature_engineering import build_features
from ..models.clusterer import get_clusterer
from ..utils.serialization import error_json, to_json

logger = logging.getLogger(__name__)


def segment_incidents(n_clusters: int = 0) -> str:
    """Segmenta os incidentes em clusters comportamentais.

    Utiliza K-Means com PCA para agrupar incidentes similares.
    Se n_clusters=0, seleciona automaticamente o melhor K via
    Silhouette Score. Cada cluster recebe um nome descritivo
    automático baseado nas características predominantes.

    Args:
        n_clusters: Número de clusters desejado. Se 0, seleciona automaticamente (2-8). Default: 0.

    Returns:
        Perfis dos clusters com tamanho, características predominantes,
        nome sugerido e métricas de qualidade (Silhouette Score).
    """
    df = get_cached_data()
    if df is None:
        return error_json("Dados não carregados. Use a tool 'load_dataset' primeiro.")

    df_feat = build_features(df)
    clusterer = get_clusterer()

    n = n_clusters if n_clusters > 0 else None
    result = clusterer.train(df_feat, n_clusters=n)

    return to_json(result)


def cluster_profile(cluster_id: int = 0) -> str:
    """Retorna o perfil detalhado de um cluster específico.

    Apresenta as características predominantes do cluster, incluindo
    distribuição de prioridades, grupos mais frequentes, horários típicos,
    e comparação com a média geral.

    Args:
        cluster_id: ID do cluster a detalhar (0-indexed). Default: 0.

    Returns:
        Perfil completo do cluster com estatísticas descritivas,
        features dominantes e sugestões de nome.
    """
    clusterer = get_clusterer()
    profile = clusterer.get_cluster_profile(cluster_id)

    if "erro" in profile:
        return to_json(profile)

    # Enriquece com dados originais se possível
    df = get_cached_data()
    if df is not None:
        try:
            df_feat = build_features(df)
            df_clustered = clusterer.predict(df_feat)

            cluster_data = df_clustered[df_clustered["cluster"] == cluster_id]

            # Top categorias no cluster
            if "categoria" in cluster_data.columns:
                profile["top_categorias"] = (
                    cluster_data["categoria"].value_counts().head(5).to_dict()
                )

            # Top grupos no cluster
            if "grupo_designado" in cluster_data.columns:
                profile["top_grupos"] = (
                    cluster_data["grupo_designado"].value_counts().head(5).to_dict()
                )

            # Distribuição de prioridade
            if "prioridade" in cluster_data.columns:
                profile["distribuicao_prioridade"] = (
                    cluster_data["prioridade"].value_counts().to_dict()
                )

            # Exemplos de descrições
            if "descricao_resumida" in cluster_data.columns:
                profile["exemplos_descricao"] = (
                    cluster_data["descricao_resumida"]
                    .dropna()
                    .head(5)
                    .tolist()
                )

        except Exception as e:
            profile["nota"] = f"Enriquecimento parcial: {e}"

    return to_json(profile)

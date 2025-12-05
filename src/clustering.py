# src/clustering.py
import numpy as np
from sklearn.cluster import KMeans

def kmeans_clustering(features_list, n_clusters):
    """
    Aplica o algoritmo K-Means aos vetores de características.

    Parâmetros
    ----------
    features_list : list of tuples
        Lista no formato [(y_idx, x_idx, feature_vector), ...]
    n_clusters : int
        Número de clusters para o K-Means.

    Retorna
    -------
    clustered_results : list of tuples
        Lista no formato [(y_idx, x_idx, cluster_id), ...]
        Útil para gerar heatmaps, salvar patches em pastas por cluster, etc.

    kmeans : sklearn.cluster.KMeans
        Objeto KMeans treinado.

    dataset : list of tuples
        Lista no formato:
        [
            (y_idx, x_idx, feature_vector, cluster_id, dist_to_centroid),
            ...
        ]
        Útil para análise posterior, seleção de patches protótipos, etc.
    """

    # 1. Extrai apenas os vetores de características
    # O formato é (N_patches, Feature_Vector_Size)
    feature_vectors = np.array([feat for _, _, feat in features_list])

    # 2. Aplica o K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(feature_vectors)

    # 3. Calcula a distância de cada vetor para TODOS os centróides
    # distances[i, j] = distância do patch i ao centróide do cluster j
    distances = kmeans.transform(feature_vectors)

    # distância do patch i ao centróide do cluster ao qual ele pertence
    idx = np.arange(len(feature_vectors))
    dist_to_own_centroid = distances[idx, cluster_labels]

    # 4. Mostra a distribuição dos clusters
    unique, counts = np.unique(cluster_labels, return_counts=True)
    total = len(cluster_labels)
    print("\n--- Distribuição dos Clusters K-Means ---")
    for u, c in zip(unique, counts):
        print(f"Cluster {u}: {c} patches ({(c / total) * 100:.2f}%)")

    # 5. Combina os rótulos de cluster com as coordenadas originais
    clustered_results = []
    dataset = []

    for i, (y_idx, x_idx, feat) in enumerate(features_list):
        cid = cluster_labels[i]
        d   = dist_to_own_centroid[i]

        # Para uso em heatmaps / save_patches
        # (y_idx, x_idx, cluster_id)
        clustered_results.append((y_idx, x_idx, cid))

        # Dataset enriquecido:
        # (y_idx, x_idx, feature_vector, cluster_id, dist_to_centroid)
        dataset.append((y_idx, x_idx, feat, cid, d))

    return clustered_results, kmeans, dataset

def create_heatmap_matrix(clustered_results, patch_size, width, hight):
    """Cria uma matriz 2D para o mapa de calor com base nos IDs de cluster."""
    
    # Altura e largura da matriz em número de patches
    h_patches = int(hight / patch_size)
    w_patches = int(width / patch_size)
    
    # Inicializa a matriz de calor com zeros
    heatmap_matrix = np.zeros((h_patches, w_patches), dtype=np.float16)
    
    # Preenche a matriz com os IDs de cluster
    for y_idx, x_idx, cluster_id in clustered_results:
        # Note: A matriz armazena o ID do cluster (0, 1, 2, ...)
        heatmap_matrix[y_idx, x_idx] = cluster_id
        
    return heatmap_matrix

def top_patches_por_cluster(kmeans, feature_vectors, N=20):
    """Seleciona os N patches mais próximos do centróide de cada cluster."""
    labels = kmeans.labels_
    distances = kmeans.transform(feature_vectors)
    idx = np.arange(len(feature_vectors))
    dist_own_centroid = distances[idx, labels]

    selecionados = {}

    for c in range(kmeans.n_clusters):
        # indices dos patches que pertencem ao cluster c
        mask_c = (labels == c)
        idx_c = idx[mask_c]
        dist_c = dist_own_centroid[mask_c]

        # ordena por distância crescente (mais perto do centróide primeiro)
        order = np.argsort(dist_c)
        top_idx = idx_c[order[:N]]
        selecionados[c] = top_idx

    return selecionados, dist_own_centroid

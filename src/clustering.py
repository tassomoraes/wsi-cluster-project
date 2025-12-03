# src/clustering.py
import numpy as np
from sklearn.cluster import KMeans

def kmeans_clustering(features_list, n_clusters):
    """Aplica o algoritmo K-Means aos vetores de características."""

    # 1. Extrai apenas os vetores de características
    # O formato é (N_patches, Feature_Vector_Size)
    feature_vectors = np.array([feat for _, _, feat in features_list])

    # 2. Aplica o K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(feature_vectors)

    # 3. Mostra a distribuição dos clusters
    unique, counts = np.unique(cluster_labels, return_counts=True)
    total = len(cluster_labels)
    print("\n--- Distribuição dos Clusters K-Means ---")
    for u, c in zip(unique, counts):
        print(f"Cluster {u}: {c} patches ({(c / total) * 100:.2f}%)")

    # 4. Combina os rótulos de cluster com as coordenadas originais
    clustered_results = []
    for i, (y_idx, x_idx, _) in enumerate(features_list):
        # clustered_results: (y_idx, x_idx, cluster_id)
        clustered_results.append((y_idx, x_idx, cluster_labels[i]))

    return clustered_results, kmeans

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
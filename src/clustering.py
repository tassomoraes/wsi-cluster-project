# src/clustering.py
import numpy as np
from sklearn.cluster import KMeans
import os
import cv2 as cv
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from src.config import *
import pandas as pd
import hdbscan

def kmeans_clustering(features_list, tissue_names, centroids_init=None):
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
    n_init, init = (1, centroids_init) if centroids_init is not None else ('auto', 'k-means++')
    n_clusters = len(tissue_names) if centroids_init is not None else N_CLUSTERS
    for i in range(N_CLUSTERS): tissue_names.append(f"Cluster_{i}")
    
    kmeans = KMeans(
        n_clusters=n_clusters,
        init=init, 
        n_init=n_init, 
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(feature_vectors)

    # mapeamento id -> nome
    id_to_tissue = {i: tissue_names[i] for i in range(len(tissue_names))}

    # 3. Calcula a distância de cada vetor para TODOS os centróides
    # distances[i, j] = distância do patch i ao centróide do cluster j
    distances = kmeans.transform(feature_vectors)

    # distância do patch i ao centróide do cluster ao qual ele pertence
    idx = np.arange(len(feature_vectors))
    dist_to_own_centroid = distances[idx, cluster_labels]

    # 4. Mostra a distribuição dos clusters
    unique, counts = np.unique(cluster_labels, return_counts=True)
    total = len(cluster_labels)

    print("\n--- Distribuição estimada de tecidos ---")
    for cluster_id, count in zip(unique, counts):
        tissue_name = id_to_tissue[cluster_id]   # pega o nome do tecido
        pct = (count / total) * 100
        print(f"Cluster {cluster_id} ({tissue_name}): {count} patches ({pct:.2f}%)")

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


def compute_centroids_from_tissue_folders(
    root_dir,
    model,
    target_size=(224, 224),
    batch_size=32,
    valid_exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff")
):
    """
    Lê pastas do tipo cluster_X dentro de root_dir, extrai features das imagens
    com o modelo fornecido e calcula um centróide (média vetorial) para cada cluster.

    Parâmetros
    ----------
    root_dir : str
        Caminho da pasta raiz que contém subpastas 
    model : keras.Model
        Modelo de feature extraction (ex: MobileNetV2 com pooling='avg').
    target_size : tuple(int, int)
        Tamanho para o qual as imagens serão redimensionadas antes do modelo.
    batch_size : int
        Tamanho do batch para passar as imagens pelo modelo.
    valid_exts : tuple(str)
        Extensões de arquivos de imagem aceitas.

    Retorna
    -------
    centroids : np.ndarray
        Array de shape (n_clusters, feature_dim), pronto para usar em init do KMeans.
    cluster_ids_sorted : list[int]
        Lista com os IDs dos clusters (ex: [0,1,2]) na mesma ordem das linhas de centroids.
    """

    # 1. Descobrir as subpastas
    tissue_dirs = []
    for name in os.listdir(root_dir):
        full_path = os.path.join(root_dir, name)
        if os.path.isdir(full_path):
            tissue_dirs.append((name, full_path))  # name é "tumor", "estroma", etc.

    # define uma ordem estável (ex.: alfabética)
    tissue_dirs.sort(key=lambda x: x[0])

    centroids_dict = {}

    # 2. Para cada pasta de cluster, extrair features e calcular a média
    for tissue_name, folder in tissue_dirs:
        print(f"\nProcessando {folder} (cluster {tissue_name})...")

        # Lista de caminhos das imagens nesse cluster
        image_paths = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(valid_exts)
        ]

        if not image_paths:
            print(f"Aviso: nenhuma imagem válida encontrada em {folder}. Pulando.")
            continue

        features_list = []

        # Processa em batches para não explodir a RAM
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            batch_imgs = []

            for img_path in batch_paths:
                img = cv.imread(img_path)
                if img is None:
                    print(f"Aviso: não consegui ler {img_path}. Ignorando.")
                    continue

                img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
                img = cv.resize(img, target_size, interpolation=cv.INTER_AREA)
                batch_imgs.append(img)

            if not batch_imgs:
                continue

            batch_np = np.array(batch_imgs, dtype=np.float32)
            batch_np = preprocess_input(batch_np)
            feats = model.predict(batch_np, verbose=0)  # shape: (batch_size, feature_dim)
            features_list.append(feats)

        if not features_list:
            print(f"Aviso: nenhuma feature extraída em {folder}. Pulando.")
            continue

        # Junta todos os batches
        features_all = np.vstack(features_list)  # shape: (N_patches_cluster, feature_dim)

        # 3. Calcula o centróide (média vetorial)
        centroid = features_all.mean(axis=0)  # shape: (feature_dim,)
        centroids_dict[tissue_name] = centroid

        # print(f"  -> {features_all.shape[0]} imagens usadas para o centróide do cluster {cluster_id}.")

    if not centroids_dict:
        raise ValueError("Nenhum centróide foi calculado. Verifique as pastas e imagens.")

    # 4. Monta array final de centróides ordenado por cluster_id
    tissue_names_sorted = sorted(centroids_dict.keys())
    centroids = np.vstack([centroids_dict[name] for name in tissue_names_sorted])

    # 5. Salva dataframe de centróides 
    centroids_df = pd.DataFrame(centroids, index=tissue_names_sorted)
    centroids_df.to_csv(f'{root_dir}/init_centroids.csv')

    print(f"\n✅ DataFrame de centróides salvo em: {root_dir}/init_centroids.csv")
    print("\nCentróides calculados para os clusters:", tissue_names_sorted)
    print("Shape dos centróides:", centroids.shape)



    return centroids, tissue_names_sorted


def estimate_num_clusters_hdbscan(
    feature_vectors,
    min_cluster_size=30,
    min_samples=None,
    metric="euclidean",
    cluster_selection_epsilon=0.0,
    print_summary=True
):
    """
    Estima o número de clusters presentes em um conjunto de vetores de características
    utilizando HDBSCAN.

    Parâmetros
    ----------
    feature_vectors : np.ndarray
        Array de shape (N_samples, N_features) com os vetores de características.
    min_cluster_size : int, opcional
        Tamanho mínimo de um cluster. Valores maiores => clusters mais estáveis e menos numerosos.
    min_samples : int ou None, opcional
        Número mínimo de amostras para um ponto ser considerado "core".
        Se None, o HDBSCAN usa min_cluster_size.
    metric : str, opcional
        Métrica de distância (padrão: 'euclidean').
    cluster_selection_epsilon : float, opcional
        Parâmetro de refinamento da seleção de clusters (geralmente deixa 0.0).
    print_summary : bool, opcional
        Se True, imprime o resumo dos clusters.

    Retorna
    -------
    n_clusters : int
        Número de clusters encontrados (excluindo ruído).
    labels : np.ndarray
        Rótulos por amostra. -1 indica ruído.
    hdb : hdbscan.HDBSCAN
        Objeto HDBSCAN treinado, caso queira inspecionar mais coisas (probabilidades, etc.).
    """

    # 1. Ajusta o HDBSCAN
    hdb = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        cluster_selection_epsilon=cluster_selection_epsilon
    )

    labels = hdb.fit_predict(feature_vectors)  # shape (N_samples,)

    # 2. Identifica clusters válidos (rótulos >= 0)
    unique_labels, counts = np.unique(labels, return_counts=True)

    # Exclui o rótulo -1 (ruído)
    mask_valid = unique_labels >= 0
    valid_clusters = unique_labels[mask_valid]
    valid_counts = counts[mask_valid]

    n_clusters = len(valid_clusters)

    if print_summary:
        print("\n--- HDBSCAN: Resumo dos Clusters ---")
        if n_clusters == 0:
            print("Nenhum cluster encontrado. Todas as amostras foram consideradas ruído (-1).")
        else:
            total = len(labels)
            for cid, c in zip(valid_clusters, valid_counts):
                pct = (c / total) * 100
                print(f"Cluster {cid}: {c} amostras ({pct:.2f}%)")
            # ruído
            noise_count = counts[unique_labels == -1].sum() if -1 in unique_labels else 0
            if noise_count > 0:
                print(f"Ruído (-1): {noise_count} amostras ({(noise_count/total)*100:.2f}%)")

    return n_clusters, labels, hdb

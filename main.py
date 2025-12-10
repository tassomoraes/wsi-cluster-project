# src/main.py
import os
import time
import openslide
import numpy as np
from src.config import *
from src.utils import processing_time, save_clustered_patches, save_heatmap, n_patches_by_cluster, salvar_patches_por_cluster_hdbscan
from src.wsi_processing import load_and_preprocess_wsi, get_tissue_coordinates
from src.feature_extraction import load_feature_extractor, extract_features_in_batches
from src.clustering import kmeans_clustering, create_heatmap_matrix, compute_centroids_from_tissue_folders, estimate_num_clusters_hdbscan
from src.data_processing import filter_dataset_by_distance

def main():
    start_time = time.time()
    
    # --- ETAPA 1: Carregamento e Pré-processamento (Filtragem de Tecido) ---
    print("\n--- 1. Pré-processamento e Filtragem de Tecido ---")
    try:
        wsi, w, h, width, hight, mask, downsample = load_and_preprocess_wsi(WSI_PATH, PATCH_SIZE, BLOCK_SIZE_FACTOR)
    except openslide.OpenSlideError as e:
        print(f"ERRO: Não foi possível carregar a WSI. Verifique o caminho. {e}")
        return

    # Calcula as coordenadas absolutas dos patches com tecido
    tissue_coordinates_abs = get_tissue_coordinates(mask, PATCH_SIZE, width, hight, BLOCK_SIZE_FACTOR, downsample)
    
    # --- ETAPA 2: Extração de Features (MobileNetV2) ---
    print("\n--- 2. Extração de Features ---")
    base_model = load_feature_extractor()
    
    # Realiza a inferência em lote
    final_results_features = extract_features_in_batches(
        wsi, 
        tissue_coordinates_abs, 
        PATCH_SIZE,
        BLOCK_SIZE_FACTOR, 
        BATCH_SIZE, 
        base_model, 
        REFERENCE_MACENKO_IMAGE
    )
    
    # feature_vectors = np.array([feat for _, _, feat in final_results_features])

    # print(f"\nTipo do vetor de features: {type(final_results_features)}")
    # print(f"\nDimenção das features extraídas: {np.array(final_results_features).shape}")
    # print(f"Calculando número de clusters com HDBSCAN...")

    # # feature_vectors: np.ndarray (N_patches, feature_dim)
    # n_clusters, labels_hdb, hdb = estimate_num_clusters_hdbscan(
    #     feature_vectors,
    #     min_cluster_size=5,     # ajuste conforme o tamanho típico de região
    #     min_samples=5,        # pode deixar None para começar
    #     print_summary=True
    # )

    # print("\n ✳️ Número de clusters detectados (sem ruído):", n_clusters)
    # print(" ✳️ Número total de clusters (incluindo ruído):", len(labels_hdb))

    # final_results_features = lista [(y_idx, x_idx, feature_vector)]
    # labels_hdb = labels retornados por HDBSCAN
    # slide_dim = PATCH_SIZE * BLOCK_SIZE_FACTOR
    # salvar_patches_por_cluster_hdbscan(
    #     final_results_features=final_results_features,
    #     labels_hdb=labels_hdb,
    #     wsi=wsi,
    #     patch_size=slide_dim,
    #     output_root="data/patches_hdbscan"
    # )


    
    # --- ETAPA 3: Clusterização (K-Means) ---
    print("\n--- 3. Clusterização K-Means ---")

    # # Inicilização de centroides
    # verifica se a pasta de tecidos de referência está vazia
    if len(os.listdir(REFERENCE_TISSUE_FOLDERS)) == 0:
        print(f"A pasta de tecidos de referência '{REFERENCE_TISSUE_FOLDERS}' está vazia. Usando inicialização padrão do K-Means.")
        centroids = None
        tissue_names = []
    # verifica se o arquivo de centroides iniciais existe
    elif not os.path.exists(f'REFERENCE_TISSUE_FOLDERS/init_centroids.csv'):
        print("Computando centroides iniciais a partir das pastas de tecidos de referência...")

        centroids, tissue_names = compute_centroids_from_tissue_folders(
            root_dir=REFERENCE_TISSUE_FOLDERS,
            model=base_model
        )
    else:
        print("Carregando centroides iniciais a partir do arquivo existente...")
        # Carrega os centroides iniciais do arquivo CSV
        centroids_df = pd.read_csv(f'{REFERENCE_TISSUE_FOLDERS}/init_centroids.csv', index_col=0)
        centroids = centroids_df.values
        tissue_names = list(centroids_df.index)
    
    # Libera a memória do modelo (opcional, mas boa prática)
    del base_model

    # Aplica K-Means com os centroides iniciais
    clustered_results, kmeans_model, distances_ds = kmeans_clustering(
        final_results_features, 
        tissue_names = tissue_names,
        centroids_init=centroids
    )

    # Filtra o dataset por distância ao centróide
    filtered_dataset = filter_dataset_by_distance(distances_ds, N_PATCHES)

    # clustered_results_prototipos = n_patches_by_cluster(kmeans_model, feature_vectors)
    # print(f"Patches protótipos selecionados: {len(clustered_results_prototipos)}")
    
    # Salva os patches organizados por cluster
    slide_name_prefix = TCGA_NAME.split('.')[0][:23] # Nome da WSI

    slide_dim = PATCH_SIZE * BLOCK_SIZE_FACTOR
    save_clustered_patches(slide_name_prefix, filtered_dataset, wsi, slide_dim, OUTPUT_PATCHES_FOLDER)

    # --- ETAPA 4: Geração do Mapa de Calor ---
    print("\n--- 4. Geração do Mapa de Calor ---")
    
    # Cria a matriz de índices de cluster
    heatmap_matrix = create_heatmap_matrix(clustered_results, slide_dim, width, hight)
    
    # Gera e salva os arquivos de mapa de calor
    save_heatmap(slide_name_prefix, heatmap_matrix, PATCH_SIZE, width, hight, (wsi, w, h))
    
    # --- FIM ---
    end_time = time.time()
    print("\n--- FIM DA EXECUÇÃO ---")
    processing_time(start_time, end_time)

if __name__ == "__main__":
    main()
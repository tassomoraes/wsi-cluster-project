# src/main.py
import time
import openslide
import numpy as np
from src.config import *
from src.utils import processing_time, save_clustered_patches, save_heatmap, n_patches_by_cluster
from src.wsi_processing import load_and_preprocess_wsi, get_tissue_coordinates
from src.feature_extraction import load_feature_extractor, extract_features_in_batches
from src.clustering import kmeans_clustering, create_heatmap_matrix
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
        base_model
    )
    
    # Libera a memória do modelo (opcional, mas boa prática)
    del base_model
    
    # --- ETAPA 3: Clusterização (K-Means) ---
    print("\n--- 3. Clusterização K-Means ---")
    clustered_results, kmeans_model, distances_ds = kmeans_clustering(final_results_features, N_CLUSTERS)

    # Filtra o dataset por distância ao centróide
    filtered_dataset = filter_dataset_by_distance(distances_ds, N_PATCHES)

    final_results = np.array([feat for _, _, feat in final_results_features])

    # clustered_results_prototipos = n_patches_by_cluster(kmeans_model, final_results)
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
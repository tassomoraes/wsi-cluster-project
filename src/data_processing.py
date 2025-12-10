import pandas as pd
import numpy as np
from src.config import *

def filter_dataset_by_distance(dataset, n_patches):
    """
    Filtra o dataset para incluir apenas os n patches com menor distância ao centróide do cluster.
    
    Parâmetros:
    - dataset: Lista de tuplas (y_idx, x_idx, feature_vector, cluster_id, dist_to_centroid)
    - n_patches: Número de patches a serem selecionados por cluster
    
    Retorna:
    - filtered_dataset: DataFrame pandas com os patches filtrados
    """
    # Converte para DataFrame para facilitar o manuseio
    df = pd.DataFrame(dataset, columns=['y_idx', 'x_idx', 'feature_vector', 'cluster_id', 'dist_to_centroid'])

    # Salva o dataset das distâncias
    # Cada entrada: (y_idx, x_idx, feature_vector, cluster_id, dist_to_centroid)
    df.to_csv(f"{OUTPUT_DATASET_CSV}/{TCGA_NAME[:23]}_distances.csv", index=False)
    print(f"✅ Dataset de distâncias salvo: {OUTPUT_DATASET_CSV}")
    
    # Filtra os n patches mais próximos do centróide para cada cluster
    filtered_dfs = []
    for cluster_id, group in df.groupby('cluster_id'):
        top_n = group.nsmallest(n_patches, 'dist_to_centroid')
        filtered_dfs.append(top_n)
    
    filtered_dataset = pd.concat(filtered_dfs).reset_index(drop=True)

    return filtered_dataset
    
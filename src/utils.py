# src/utils.py
import time
import os
from itertools import product
from PIL import Image
import numpy as np
import cv2 as cv
import tensorflow as tf
from src.clustering import top_patches_por_cluster

def processing_time(start_time, end_time):
    """Calcula e exibe o tempo total de execução."""
    total_time = end_time - start_time
    minutos, segundos = divmod(total_time, 60)
    milisegundos = int((segundos - int(segundos)) * 1000)
    print(f'Tempo de execução:\n00:0{int(minutos)}:{int(segundos)}.{milisegundos}')
    return total_time

def save_heatmap(slide_name, heatmap_matrix, patch_size, width, hight, wsi_level_dims, level_for_superimpose=2):
    """Gera e salva o mapa de calor e a imagem sobreposta."""
    
    # Normaliza a matriz de cluster para 0-1 e cria a imagem colorida
    # Normaliza a matriz de cluster para 0-1 (N clusters: 0 até N-1)
    normalized_matrix = heatmap_matrix / (np.max(heatmap_matrix) if np.max(heatmap_matrix) > 0 else 1)
    heatmap_matrix_uint8 = np.uint8(255 * normalized_matrix)

    # Aplica o mapa de cores JET
    jet_colors = cv.applyColorMap(heatmap_matrix_uint8, cv.COLORMAP_JET)
    
    # Garantir que a pasta exista
    output_folder = "data/heat_maps_images"
    os.makedirs(output_folder, exist_ok=True)
    
    # Salva o mapa de calor puro
    heatmap_filename = f"{slide_name}_kmeans_heatmap.png"
    cv.imwrite(os.path.join(output_folder, heatmap_filename), jet_colors)
    print(f"✅ Mapa de calor salvo: {heatmap_filename}")
    
    # --- Sobreposição ---
    
    # 1. Carrega a imagem da WSI em menor resolução
    wsi = wsi_level_dims[0] # Assumindo que o primeiro elemento é o objeto WSI
    img = wsi.read_region((0, 0), level_for_superimpose, wsi.level_dimensions[level_for_superimpose]).convert('RGB')
    img_array = np.array(img, dtype=np.float32)

    # 2. Carrega e redimensiona o mapa de calor para o tamanho da WSI lida
    jet_heatmap = Image.open(os.path.join(output_folder, heatmap_filename))
    jet_heatmap = jet_heatmap.resize((img_array.shape[1], img_array.shape[0]))
    
    # 3. Superposição (combinação com peso)
    superimposed_img_np = np.array(jet_heatmap, dtype=np.float32) * 0.7 + img_array * 0.3 # Ajuste os pesos conforme necessário
    superimposed_img_np = np.clip(superimposed_img_np, 0, 255).astype(np.uint8) # Garante que os valores estejam em 0-255

    # 4. Salva o resultado
    superimposed_img = Image.fromarray(superimposed_img_np)
    superimposed_filename = f'superimposed_{slide_name}_kmeans_heatmap.png'
    superimposed_img.save(os.path.join(output_folder, superimposed_filename), quality=100)
    print(f"✅ Imagem sobreposta salva: {superimposed_filename}")


def save_clustered_patches(slide_name, final_results, wsi, patch_size, output_folder):
    """Salva os patches da WSI, organizados por cluster ID."""

    try:
        os.makedirs(output_folder, exist_ok=True)
    except Exception as e:
        print(f"Erro ao criar pasta {output_folder}: {e}")
        return 0
    
    # Cria pastas para cada cluster
    # cluster_ids = set([resultado[2] for resultado in final_results])
    cluster_ids = final_results['cluster_id'].unique()
    print(f"Cluster IDs encontrados: {cluster_ids}")

    for cluster_id in cluster_ids:
        cluster_folder = os.path.join(output_folder, f"cluster_{cluster_id}")
        os.makedirs(cluster_folder, exist_ok=True)

    patches_salvos = 0

    # print(f"⚠️ Final reslts: {final_results[['y_idx', 'x_idx', 'cluster_id']]}")
    
    for row in final_results[['y_idx', 'x_idx', 'cluster_id']].itertuples(index=False):
        
        y_idx, x_idx, cluster_id = row
        
        cluster_folder = os.path.join(output_folder, f"cluster_{cluster_id}")
        
        # 2. Calcula as coordenadas absolutas (Nível 0)
        abs_x = x_idx * patch_size
        abs_y = y_idx * patch_size
        
        try:
            # 3. Lê o patch da região usando OpenSlide
            # Parâmetros: (coordenadas absolutas X, Y), nível=0 (resolução máxima), (largura, altura)
            patch_image_pil = wsi.read_region((abs_x, abs_y), 0, (patch_size, patch_size)).convert('RGB')
            
            # 4. Define o nome do arquivo (usando os índices)
            # DICA: Quando você fizer a clusterização, adicione o cluster_ID aqui!
            filename = f"{slide_name}_patch_Y{y_idx}_X{x_idx}.png"
            full_path = os.path.join(cluster_folder, filename)
            
            # 5. Salva o arquivo
            patch_image_pil.save(full_path)
            patches_salvos += 1
            
        except Exception as e:
            # print(f"Erro ao salvar patch em Y={y_idx}, X={x_idx}: {e}")
            continue

    print(f"✅ Concluído! {patches_salvos} patches salvos na pasta '{output_folder}'.")
    return patches_salvos


def n_patches_by_cluster(kmeans_model, final_results):
    """Salva patches dos N patches mais próximos do centróide de cada cluster."""
    
    top_por_cluster, _ = top_patches_por_cluster(kmeans_model, final_results)

    print(f"Final Results: {final_results[0]}")

    clustered_results_prototipos = []
    for c, indices in top_por_cluster.items():
        for i in indices:
            y_idx, x_idx = final_results[i]
            clustered_results_prototipos.append((y_idx, x_idx, c))

    return clustered_results_prototipos


def salvar_patches_por_cluster_hdbscan(
    final_results_features,
    labels_hdb,
    wsi,
    patch_size,
    output_root="clusters_hdb"
):
    """
    Salva patches da WSI em pastas separadas de acordo com os clusters
    definidos pelo HDBSCAN. O cluster -1 é salvo como 'noise'.

    Parâmetros
    ----------
    final_results_features : list
        Lista contendo elementos (y_idx, x_idx, feature_vector, ...)
        Os dois primeiros elementos devem ser as coordenadas do patch.
    
    labels_hdb : np.ndarray
        Rótulos do HDBSCAN para cada patch. -1 indica ruído.
    
    wsi : OpenSlide object
        Objeto da WSI carregada.
    
    patch_size : int
        Tamanho do patch em nível 0 (ex: 896).
    
    output_root : str
        Pasta onde as subpastas dos clusters serão criadas.

    Retorno
    -------
    None
    """

    # 1. Criar pasta raiz
    os.makedirs(output_root, exist_ok=True)

    # 2. Descobrir clusters existentes
    unique_clusters = sorted(set(labels_hdb))

    # 3. Criar pastas: cluster_0, cluster_1, ..., noise/
    cluster_paths = {}

    for cid in unique_clusters:
        if cid == -1:
            folder_name = "noise"
        else:
            folder_name = f"cluster_{cid}"
        
        path = os.path.join(output_root, folder_name)
        os.makedirs(path, exist_ok=True)
        cluster_paths[cid] = path

    # 4. Iterar sobre patches e salvar na pasta adequada
    for i, (y_idx, x_idx, *rest) in enumerate(final_results_features):
        cid = labels_hdb[i]

        # Coordenadas absolutas em nível 0
        abs_y = int(y_idx * patch_size)
        abs_x = int(x_idx * patch_size)

        try:
            patch = wsi.read_region((abs_x, abs_y), 0, (patch_size, patch_size)).convert("RGB")
        except Exception as e:
            print(f"Erro ao ler patch ({y_idx}, {x_idx}): {e}")
            continue

        # Nome do arquivo
        filename = f"patch_y{y_idx}_x{x_idx}.png"
        save_path = os.path.join(cluster_paths[cid], filename)

        # Salvar
        try:
            patch.save(save_path)
        except Exception as e:
            print(f"Erro ao salvar patch em {save_path}: {e}")

    print("\n✓ Patches salvos com sucesso!")
    print(f"Pasta raiz: {output_root}")
    for cid in unique_clusters:
        if cid == -1:
            print(f"  - noise/: {cluster_paths[-1]}")
        else:
            print(f"  - cluster_{cid}/: {cluster_paths[cid]}")

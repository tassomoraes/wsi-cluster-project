# src/wsi_processing.py
import openslide
import numpy as np
import cv2 as cv
from itertools import product
from multiprocessing import Pool

def load_and_preprocess_wsi(wsi_path, patch_size, block_size_factor):
    """Carrega a WSI, aplica o filtro de tecido e calcula as dimensões."""
    
    # 1. Carrega a imagem com o OpenSlide
    wsi = openslide.OpenSlide(wsi_path)
    print(f"✅ WSI carregada: {wsi_path}")
    
    # Pega o nível de menor resolução para a máscara de tecido
    min_level = len(wsi.level_dimensions) - 1
    
    # Fator de ampliação para ajustar a máscara (dependendo do tamanho da WSI)
    downsample = wsi.level_downsamples[min_level]

    # 2. Ler toda a imagem na menor dimensão (para gerar a máscara)
    img = wsi.read_region((0, 0), min_level, wsi.level_dimensions[min_level]).convert('RGB')
    
    # 3. Calcula as dimensões e as torna múltiplas de patch_size
    w, h = wsi.dimensions

    slide_dim = patch_size * block_size_factor

    # Torna as dimenções multiplas de slide_dim
    width = w + (slide_dim - w % slide_dim) % slide_dim
    hight = h + (slide_dim - h % slide_dim) % slide_dim
    
    # 4. Geração da Máscara de Tecido (Tissue Masking)
    # Converte a imagem para tons de cinza
    gray_img = cv.cvtColor(np.array(img), cv.COLOR_RGBA2GRAY)

    # Aplica o limiar global
    _, thresh = cv.threshold(gray_img, 0, 255, cv.THRESH_BINARY_INV+cv.THRESH_OTSU)

    # Aplica uma operação morfológica para remover pequenos objetos e buracos na máscara
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    mask = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
    print("✅ Máscara de tecido gerada.")
    
    return wsi, w, h, width, hight, mask, downsample

def mask_mean_from_level0(y0, x0, h0, w0, downsample, mask):
    """
    Calcula a média da máscara correspondente a uma região definida em nível 0.
    Converte coordenadas do nível 0 para o nível da máscara (min_level).
    """
    
    # Salva dimenções da máscara
    mask_h, mask_w = mask.shape
    
    # --- Converter nível 0 -> nível min_level ---
    y_start = int(y0 / downsample)
    x_start = int(x0 / downsample)
    y_end   = int((y0 + h0) / downsample)
    x_end   = int((x0 + w0) / downsample)

    # --- Garantir que os índices estejam dentro dos limites da máscara ---
    y_start = max(0, y_start)
    x_start = max(0, x_start)
    y_end   = min(mask_h, y_end)
    x_end   = min(mask_w, x_end)

    # --- Extrair a região da máscara ---
    roi = mask[y_start:y_end, x_start:x_end]

    # --- Evitar erro ou NaN caso o ROI esteja vazio ---
    if roi.size == 0:
        return 0.0

    return float(np.mean(roi))

def _process_block(mask, slide_dim, indices, y, x, downsample):
    """Processa um bloco maior e retorna as coordenadas dos sub-patches com tecido."""
    
    return [
        (y + m, x + n)
        for m, n in product(indices, indices)
        if mask_mean_from_level0(y + m, x + n, slide_dim, slide_dim, downsample, mask) > 16
    ]

def get_tissue_coordinates(mask, patch_size, width, hight, block_size_factor, downsample):
    """Calcula e filtra a lista de coordenadas de patches com tecido."""

    slide_dim = patch_size * block_size_factor
    indices = np.arange(0, slide_dim, slide_dim)
    
    # Determinar os índices dos blocos maiores
    y_indices = np.arange(0, hight, slide_dim)
    x_indices = np.arange(0, width, slide_dim)

    # --- FASE DE FILTRAGEM ---
    # 1. Filtra os blocos maiores que contêm algum tecido (otimização)
    results_blocks = [
        (y, x) 
        for y, x in product(y_indices, x_indices) 
            if mask_mean_from_level0(y, x, slide_dim, slide_dim, downsample, mask) > 16
    ]
    print("✅ Blocos maiores com tecido identificados.")

    # 2. Monta argumentos para o pool
    args = [(mask, patch_size, indices, y, x, downsample) for (y, x) in results_blocks]

    # 3. Processa os sub-patches dentro desses blocos em paralelo
    with Pool() as pool:
        results = pool.starmap(_process_block, args)
    print("✅ Sub-patches com tecido processados em paralelo.")

    # 4. Achata lista de listas
    tissue_coordinates_abs = [coord for lista in results for coord in lista]
    
    print(f'Quantidade de patches com tecido a processar: {len(tissue_coordinates_abs)}')
    return tissue_coordinates_abs
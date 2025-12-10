# src/feature_extraction.py
import numpy as np
import cv2 as cv
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from src.macenko import macenko_normalize

def load_feature_extractor():
    """Carrega o modelo MobileNetV2 pré-treinado sem a camada de classificação."""
    # include_top=False: remove a camada de classificação (útil para extração de features)
    # pooling="avg": aplica a Média Global (Global Average Pooling) para achatar o resultado
    base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    base_model.trainable = False
    print("✅ Modelo MobileNetV2 carregado e congelado.")
    return base_model

def extract_features_in_batches(wsi, tissue_coordinates_abs, patch_size, blcok_size_factor, batch_size, base_model, reference_image_path):
    """Realiza a inferência em lote (batching) nas coordenadas de patches com tecido."""

    batch_images = []
    batch_coords = []
    final_results = [] # Lista final para armazenar (y_idx, x_idx, features)
    
    print('Iniciando extração de features em lote (BATCHING)...')

    slide_dim = patch_size * blcok_size_factor
    # fora do loop, no início do script:
    reference_image_bgr = cv.imread(reference_image_path)
    assert reference_image_bgr is not None, "Falha ao carregar imagem de referência"
    reference_image = cv.cvtColor(reference_image_bgr, cv.COLOR_BGR2RGB)


    for abs_y, abs_x in tissue_coordinates_abs:
        
        # 1. Recortar o patch da imagem WSI
        img_block = wsi.read_region((abs_x, abs_y), 0, (slide_dim, slide_dim)).convert('RGB')

        # Converter o bloco para o formato numpy (RGB)
        img_block_np = np.array(img_block, dtype=np.float32)

        # 2. NORMALIZAÇÃO DE COLORAÇÃO (MACENKO)
        img_block_macenko = macenko_normalize(img_block_np, reference_image)
        
        # 2. Redimensionar para 224x224 (entrada do MobileNetV2)
        img_block_resized = cv.resize(img_block_macenko, (224, 224), interpolation=cv.INTER_AREA)

        # 3. Acumular no batch
        batch_images.append(img_block_resized)
        # 4. Acumular as coordenadas normalizadas (índices do tile)
        batch_coords.append((int(abs_y / slide_dim), int(abs_x / slide_dim)))
        
        # --- PONTO DE CONTROLE: Processar quando o lote estiver cheio ---
        if len(batch_images) == batch_size:
            
            batch_np = np.array(batch_images)
            batch_preprocessed = preprocess_input(batch_np) # Normalização (-1 a 1)
            
            # 5. Inferência em Lote (OTIMIZAÇÃO)
            features_batch = base_model.predict(batch_preprocessed, verbose=0)
            
            # 6. Salvar resultados e limpar buffers
            for i in range(batch_size):
                y_idx, x_idx = batch_coords[i]
                final_results.append((y_idx, x_idx, features_batch[i]))
            
            batch_images = []
            batch_coords = []

    # --- PROCESSAR O RESTANTE (ÚLTIMO BATCH) ---
    if len(batch_images) > 0:
        batch_np = np.array(batch_images)
        batch_preprocessed = preprocess_input(batch_np)
        features_batch = base_model.predict(batch_preprocessed, verbose=0)
        
        for i in range(len(batch_images)):
            y_idx, x_idx = batch_coords[i]
            final_results.append((y_idx, x_idx, features_batch[i]))
            
    print(f"✅ Extração de features concluída. Total de resultados: {len(final_results)}")
    return final_results
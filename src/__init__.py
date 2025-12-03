# src/__init__.py

# Expondo funções utilitárias importantes
from .utils import processing_time, save_clustered_patches, save_heatmap

# Expondo funções chave de processamento
from .wsi_processing import load_and_preprocess_wsi, get_tissue_coordinates
from .feature_extraction import load_feature_extractor, extract_features_in_batches
from .clustering import kmeans_clustering, create_heatmap_matrix

# Opcional: Define o que será importado quando alguém fizer 'from src import *'
__all__ = [
    'processing_time', 
    'save_clustered_patches', 
    'save_heatmap',
    'load_and_preprocess_wsi',
    'get_tissue_coordinates',
    'load_feature_extractor',
    'extract_features_in_batches',
    'kmeans_clustering',
    'create_heatmap_matrix'
]
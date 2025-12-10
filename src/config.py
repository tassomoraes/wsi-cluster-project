# src/config.py

# --- GERAIS ---
TCGA_NAME = 'TCGA-RD-A8N6-01A-01-TS1.9CB8ECD5-57A3-4C25-BFAF-26CE9506A31F'
WSI_PATH = 'data/svs/' + TCGA_NAME + '.svs'
REFERENCE_TISSUE_FOLDERS = 'data/reference_cluster'
REFERENCE_MACENKO_IMAGE = 'data/reference_macenko_image.png'
HEATMAP_THRESHOLD = 0.85 # Limiar para Mapa de Calor (85/100)
PATCH_SIZE = 224
N_CLUSTERS = 10 # Número de clusters K-Means
N_PATCHES = 50 # Número de patches protótipos por cluster

# --- OTIMIZAÇÃO/INFERÊNCIA ---
BATCH_SIZE = 128 
BLOCK_SIZE_FACTOR = 4 # c = 4 (slide_dim = patch_size * c)

# --- SAÍDAS ---
OUTPUT_PATCHES_FOLDER = "data/patches_clusterizados"
OUTPUT_HEATMAPS_FOLDER = "data/heat_maps_images"
OUTPUT_DATASET_CSV = "data/dataframes"
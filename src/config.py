# src/config.py

# --- GERAIS ---
TCGA_NAME = 'TCGA-RD-A8N6-01A-01-TS1.9CB8ECD5-57A3-4C25-BFAF-26CE9506A31F'
WSI_PATH = 'data/svs/' + TCGA_NAME + '.svs'
HEATMAP_THRESHOLD = 0.85 # Limiar para Mapa de Calor (85/100)
PATCH_SIZE = 224
N_CLUSTERS = 3
N_PATCHES = 20 # Número de patches protótipos por cluster

# --- OTIMIZAÇÃO/INFERÊNCIA ---
BATCH_SIZE = 128 
BLOCK_SIZE_FACTOR = 4 # c = 4 (slide_dim = patch_size * c)

# --- SAÍDAS ---
OUTPUT_PATCHES_FOLDER = "data/patches_clusterizados"
OUTPUT_HEATMAPS_FOLDER = "data/heat_maps_images"
OUTPUT_DATASET_CSV = "data/distances_dataset.csv"
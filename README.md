# 🔬 Análise de WSI e Clusterização de Features (MobileNetV2 + K-Means)

Este projeto implementa um pipeline de processamento de Imagens de Lâmina Completa (WSI) para:
1. Filtrar regiões contendo tecido.
2. Extrair características (features) dos patches usando o MobileNetV2 pré-treinado.
3. Clusterizar essas features usando o K-Means.
4. Gerar um mapa de calor visualizando os clusters sobre a WSI.

## 📁 Estrutura do Projeto
```
wsi-cluster-project/
├── data/
│   ├── svs/
│   │   └── (Arquivos WSI de entrada, ex: TCGA-***.svs)
│   ├── patches_clusterizados/
│   │   └── (Saída: Pastas cluster_0, cluster_1, ...)
│   └── heat_maps_images/
│       └── (Saída: Mapas de calor e imagens sobrepostas)
├── src/
│   ├── __init__.py               # Transforma 'src' em um pacote Python
│   ├── config.py                 # Variáveis de configuração
│   ├── utils.py                  # Funções utilitárias (tempo, I/O, salvar patches/heatmap)
│   ├── wsi_processing.py         # Carregamento da WSI e filtragem de tecido
│   ├── feature_extraction.py     # Carregamento do modelo e inferência em lote
│   ├── clustering.py             # Lógica do K-Means e criação da matriz de calor
│   └── main.py                   # Ponto de entrada e orquestração do pipeline
├── tests/
│   ├── conftest.py               # Fixtures e mocks de teste
│   ├── test_wsi_processing.py
│   ├── test_feature_extraction.py
│   └── test_clustering.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 💻 1. Configuração do Ambiente (WSL/Ubuntu)

### Pré-requisitos
Certifique-se de ter instalado no seu WSL:
1. **Python 3.x**
2. **VS Code** com a extensão **Remote - WSL**
3. **OpenSlide Library** no Ubuntu:
    ```bash
    sudo apt update
    sudo apt install openslide-tools libopenslide-dev
    ```

### Criação e Ativação do Ambiente Virtual
Execute os seguintes comandos no terminal do WSL na raiz do projeto:

```bash
# 1. Cria o ambiente
python3 -m venv venv

# 2. Ativa o ambiente
source venv/bin/activate

# 3. Instala as dependências
pip install -r requirements.txt

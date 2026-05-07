#!/bin/bash
# 下载病虫害训练数据集
# 使用前请先配置 Kaggle API: https://www.kaggle.com/docs/api
# 将 kaggle.json 放到 ~/.kaggle/kaggle.json 并设置权限 chmod 600

set -e

DATA_DIR="./data"
mkdir -p "$DATA_DIR"

echo "======================================================"
echo "  病虫害图像数据集下载脚本"
echo "======================================================"

# 检查 kaggle 命令
if ! command -v kaggle &> /dev/null; then
    echo "[错误] 未找到 kaggle 命令，请先安装: pip install kaggle"
    exit 1
fi

if [ ! -f ~/.kaggle/kaggle.json ]; then
    echo "[错误] 未找到 ~/.kaggle/kaggle.json"
    echo "请到 https://www.kaggle.com/settings -> API -> Create New Token 下载"
    exit 1
fi

# -------------------------------------------------------
# 数据集 1: New Plant Diseases Dataset (主力，87,848张，38类)
# 来源: PlantVillage 增强版，涵盖14种作物病害
# https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
# -------------------------------------------------------
echo ""
echo "[1/5] 下载 New Plant Diseases Dataset (~87,848张, 38类)..."
mkdir -p "$DATA_DIR/plantvillage"
kaggle datasets download -d vipoooool/new-plant-diseases-dataset \
    -p "$DATA_DIR/plantvillage" --unzip
echo "  完成: $DATA_DIR/plantvillage"

# -------------------------------------------------------
# 数据集 2: PlantDoc Dataset (2,569张，印度IIT团队，真实田间图像)
# https://www.kaggle.com/datasets/pratikkayal/plantdoc-dataset
# -------------------------------------------------------
echo ""
echo "[2/5] 下载 PlantDoc Dataset (~2,569张, 30类, 真实田间图像)..."
mkdir -p "$DATA_DIR/plantdoc"
kaggle datasets download -d pratikkayal/plantdoc-dataset \
    -p "$DATA_DIR/plantdoc" --unzip
echo "  完成: $DATA_DIR/plantdoc"

# -------------------------------------------------------
# 数据集 3: Rice Leaf Diseases (水稻病害，3类核心病害)
# https://www.kaggle.com/datasets/vbookshelf/rice-leaf-diseases
# -------------------------------------------------------
echo ""
echo "[3/5] 下载 Rice Leaf Diseases (~120张高质量图像)..."
mkdir -p "$DATA_DIR/rice_diseases"
kaggle datasets download -d vbookshelf/rice-leaf-diseases \
    -p "$DATA_DIR/rice_diseases" --unzip
echo "  完成: $DATA_DIR/rice_diseases"

# -------------------------------------------------------
# 数据集 4: Paddy Doctor (水稻，16,225张，13类)
# https://www.kaggle.com/datasets/plantdoc/paddy-disease-classification
# -------------------------------------------------------
echo ""
echo "[4/5] 下载 Paddy Doctor Dataset (~16,225张, 13类水稻病害)..."
mkdir -p "$DATA_DIR/paddy_doctor"
kaggle datasets download -d plantdoc/paddy-disease-classification \
    -p "$DATA_DIR/paddy_doctor" --unzip
echo "  完成: $DATA_DIR/paddy_doctor"

# -------------------------------------------------------
# 数据集 5: Cassava Leaf Disease (木薯，21,367张，5类)
# https://www.kaggle.com/competitions/cassava-leaf-disease-classification
# -------------------------------------------------------
echo ""
echo "[5/5] 下载 Cassava Leaf Disease (~21,367张, 5类)..."
mkdir -p "$DATA_DIR/cassava"
kaggle competitions download -c cassava-leaf-disease-classification \
    -p "$DATA_DIR/cassava"
cd "$DATA_DIR/cassava" && unzip -q cassava-leaf-disease-classification.zip && cd -
echo "  完成: $DATA_DIR/cassava"

echo ""
echo "======================================================"
echo "  所有数据集下载完毕！"
echo "  下一步: python prepare_data.py"
echo "======================================================"

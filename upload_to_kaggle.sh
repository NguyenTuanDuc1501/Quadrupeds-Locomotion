#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# Script: Upload Go2 checkpoint 10000 lên Kaggle Dataset
# Chạy: bash upload_to_kaggle.sh
# ═══════════════════════════════════════════════════════════════

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
CHECKPOINT_DIR="$PROJECT_DIR/src/logs/go2-walking"
UPLOAD_DIR="$PROJECT_DIR/kaggle_upload"
DATASET_TITLE="go2-checkpoint-10000"
DATASET_ID="go2-checkpoint-10000"  # slug (no spaces)

echo "════════════════════════════════════════"
echo " Go2 Robot - Upload Checkpoint to Kaggle"
echo "════════════════════════════════════════"

# 1. Check kaggle CLI
if ! command -v kaggle &> /dev/null; then
    echo "📦 Installing kaggle CLI..."
    pip install kaggle -q
fi

# 2. Check API token
KAGGLE_JSON="$HOME/.kaggle/kaggle.json"
if [ ! -f "$KAGGLE_JSON" ]; then
    echo ""
    echo "❌ Kaggle API token not found!"
    echo ""
    echo "Hướng dẫn lấy API token:"
    echo "  1. Vào https://www.kaggle.com/settings"
    echo "  2. Kéo xuống mục 'API' → Click 'Create New Token'"
    echo "  3. File kaggle.json sẽ được tải về"
    echo "  4. Chạy lệnh sau:"
    echo "     mkdir -p ~/.kaggle && cp ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
    echo ""
    exit 1
fi
echo "✅ Kaggle API token found"

# 3. Get Kaggle username
KAGGLE_USERNAME=$(python3 -c "import json; d=json.load(open('$KAGGLE_JSON')); print(d['username'])")
echo "👤 Kaggle username: $KAGGLE_USERNAME"

# 4. Prepare upload directory
echo ""
echo "📁 Preparing files..."
rm -rf "$UPLOAD_DIR"
mkdir -p "$UPLOAD_DIR"

# Copy checkpoint files
CHECKPOINT="$CHECKPOINT_DIR/model_10000.pt"
CFGS="$CHECKPOINT_DIR/cfgs.pkl"

if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Checkpoint not found: $CHECKPOINT"
    exit 1
fi

cp "$CHECKPOINT" "$UPLOAD_DIR/"
echo "✅ Copied model_10000.pt ($(du -h "$CHECKPOINT" | cut -f1))"

if [ -f "$CFGS" ]; then
    cp "$CFGS" "$UPLOAD_DIR/"
    echo "✅ Copied cfgs.pkl"
fi

# Copy notebook
cp "$PROJECT_DIR/kaggle_train.ipynb" "$UPLOAD_DIR/"
echo "✅ Copied kaggle_train.ipynb"

# 5. Create dataset-metadata.json
cat > "$UPLOAD_DIR/dataset-metadata.json" <<EOF
{
  "title": "$DATASET_TITLE",
  "id": "${KAGGLE_USERNAME}/${DATASET_ID}",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF
echo "✅ Created dataset-metadata.json"

# 6. Upload
echo ""
echo "🚀 Uploading to Kaggle..."
echo "   Dataset: ${KAGGLE_USERNAME}/${DATASET_ID}"
echo ""

# Try to create new dataset, if exists then update version
if kaggle datasets create -p "$UPLOAD_DIR" --dir-mode zip 2>/dev/null; then
    echo ""
    echo "✅ Dataset created successfully!"
else
    echo "Dataset may already exist. Creating new version..."
    kaggle datasets version -p "$UPLOAD_DIR" -m "Checkpoint 10000 - $(date '+%Y-%m-%d %H:%M')" --dir-mode zip
    echo "✅ Dataset version updated!"
fi

echo ""
echo "════════════════════════════════════════"
echo " ✅ Upload Complete!"
echo "════════════════════════════════════════"
echo ""
echo "📌 Dataset URL:"
echo "   https://www.kaggle.com/datasets/${KAGGLE_USERNAME}/${DATASET_ID}"
echo ""
echo "📌 Next steps:"
echo "   1. Vào Kaggle → New Notebook"
echo "   2. Upload kaggle_train.ipynb"
echo "   3. Add Data → chọn dataset: ${DATASET_ID}"
echo "   4. Settings → Accelerator → GPU T4"
echo "   5. Run All!"
echo ""

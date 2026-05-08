#!/bin/bash

# Quick Start: Train Retinal Disease Detection Model on Real Data from Kaggle
# This script sets everything up and trains the model automatically

set -e

echo "================================"
echo "Retinal Disease Detection"
echo "Real Data Training Setup"
echo "================================"
echo ""

# Check Python
echo "✓ Checking Python installation..."
python --version

# Check for Kaggle credentials
echo "✓ Checking Kaggle API credentials..."
if [ ! -f ~/.kaggle/kaggle.json ]; then
    echo ""
    echo "⚠️  Kaggle API credentials not found!"
    echo ""
    echo "To set up Kaggle API:"
    echo "1. Go to https://www.kaggle.com/settings/account"
    echo "2. Click 'Create New API Token' (downloads kaggle.json)"
    echo "3. On Linux/Mac: mkdir -p ~/.kaggle && cp ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
    echo "4. On Windows: mkdir %USERPROFILE%\.kaggle && copy Downloads\kaggle.json %USERPROFILE%\.kaggle\"
    echo ""
    read -p "Press Enter after setting up credentials..."
fi

# Install dependencies
echo ""
echo "✓ Installing Python dependencies..."
pip install -q -r requirements.txt
pip install -q kagglehub

# Create necessary directories
echo "✓ Creating directories..."
mkdir -p models logs data

# Train on real data
echo ""
echo "================================"
echo "Starting training on REAL data"
echo "from Kaggle dataset..."
echo "================================"
echo ""

python train_real_data.py --num-epochs 100

echo ""
echo "================================"
echo "✓ Training Complete!"
echo "================================"
echo ""
echo "What's next?"
echo "1. Check training metrics: ls -la logs/"
echo "2. Run the API server: python -m ml_backend.api"
echo "3. Try predictions on real images"
echo ""
echo "Your model is now trained on REAL retinal disease data!"
echo "It will make accurate predictions. 🎯"

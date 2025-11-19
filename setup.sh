#!/bin/bash
# RMPU Installation Script

echo "Installing RMPU dependencies..."

# Check Python version
python3 --version

# Install PyTorch (CPU version for compatibility)
echo "Installing PyTorch..."
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
echo "Installing other dependencies..."
pip3 install numpy matplotlib scikit-learn pyyaml tqdm

# Install Open3D
echo "Installing Open3D..."
pip3 install open3d

echo "✓ Installation complete!"
echo ""
echo "To verify installation, run:"
echo "  python3 -c 'import torch; import open3d; import numpy; print(\"✓ All imports working\")'"

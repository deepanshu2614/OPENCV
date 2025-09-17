#!/bin/bash

# Exit on error
set -e

echo "🔹 Setting up Paint Project environment..."
python3 -m venv paint-env
source paint-env/bin/activate
pip install --upgrade pip
pip install "numpy>=2.0,<2.3" opencv-python
pip freeze > requirements.txt
deactivate
echo "✅ Paint environment ready (paint-env/requirements.txt)"

echo ""

echo "🔹 Setting up ML Project environment..."
python3 -m venv ml-env
source ml-env/bin/activate
pip install --upgrade pip
pip install "numpy<2.0,>=1.23.5" tensorflow-macos torch torchvision
pip freeze > requirements.txt
deactivate
echo "✅ ML environment ready (ml-env/requirements.txt)"

echo ""
echo "🎉 Setup complete!"
echo "👉 To use Paint Project:   source paint-env/bin/activate"
echo "👉 To use ML Project:      source ml-env/bin/activate"

#!/bin/bash
echo "Setting up RAG Semantic Cache project..."

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install -r requirements.txt

python run.py setup

echo ""
echo "Setup complete! Run the following to start the app:"
echo "  source venv/bin/activate"
echo "  python run.py app"
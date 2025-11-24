#!/bin/bash

# Smart-Switch RAG Setup Script

echo "Setting up Smart-Switch RAG System..."
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Found Python $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv
echo "   Virtual environment created"

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate
echo "   Virtual environment activated"

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo "   Dependencies installed"

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data/source_images
mkdir -p data/chroma_db
echo "   Directories created"

# Check for Gemini API key
echo ""
echo "Checking configuration..."
if grep -q "GEMINI_API_KEY = \"\"" config.py; then
    echo "   Warning: Gemini API key not set in config.py"
    echo "   Please edit config.py and add your API key"
else
    echo "   Gemini API key appears to be configured"
fi

# Check for Ollama
echo ""
echo "Checking for Ollama (optional)..."
if command -v ollama &> /dev/null; then
    echo "   Ollama is installed"
    if ollama list | grep -q "llava"; then
        echo "   LLaVA model is available"
    else
        echo "   Warning: LLaVA model not found"
        echo "   To install: ollama pull llava"
    fi
else
    echo "   Info: Ollama not installed (optional)"
    echo "   Install from: https://ollama.ai"
fi

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Add your Gemini API key to config.py"
echo "2. Place 10-20 test images in data/source_images/"
echo "3. Run: jupyter notebook notebooks/01_data_ingestion_factory.ipynb"
echo "4. After ingestion, run: streamlit run app/app.py"
echo ""
echo "See README.md for detailed instructions."

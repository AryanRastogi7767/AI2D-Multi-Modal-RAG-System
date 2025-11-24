#!/bin/bash

# Helper script to run the Smart-Switch RAG application

echo "🚀 Starting Smart-Switch RAG System..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run ./setup.sh first"
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Check if ChromaDB exists
if [ ! -d "data/chroma_db" ]; then
    echo "⚠️  WARNING: ChromaDB not found!"
    echo ""
    echo "Please run the data ingestion notebook first:"
    echo "  jupyter notebook notebooks/01_data_ingestion_factory.ipynb"
    echo ""
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if Gemini API key is set
if grep -q "GEMINI_API_KEY = \"\"" config.py; then
    echo "⚠️  WARNING: Gemini API key not set in config.py"
    echo "Some features may not work properly."
    echo ""
fi

# Run the Streamlit app with venv Python
echo "🎯 Launching application..."
echo ""
./venv/bin/python -m streamlit run app/app.py

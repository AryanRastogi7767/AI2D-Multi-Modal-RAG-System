"""
Local LLM integration using Ollama
"""

import subprocess
import json
import requests
from typing import Optional
import config


def check_ollama_installed() -> bool:
    """Check if Ollama is installed and running"""
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def check_model_available(model_name: str = None) -> bool:
    """Check if the specified model is available in Ollama"""
    model = model_name or config.LOCAL_LLM_MODEL
    
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            return model in result.stdout
        return False
    
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def generate_answer_with_ollama(
    query: str,
    context: str,
    model: str = None,
    temperature: float = 0.7
) -> str:
    """
    Generate answer using local Ollama model
    
    Args:
        query: User's question
        context: Retrieved context
        model: Model name (default from config)
        temperature: Sampling temperature
        
    Returns:
        Generated answer
    """
    model_name = model or config.LOCAL_LLM_MODEL
    
    # Check if Ollama is available
    if not check_ollama_installed():
        return """Warning: Ollama is not installed or running.
        
To use the local model:
1. Install Ollama from https://ollama.ai
2. Run: ollama pull llava
3. Restart this application
        
Using fallback: Context-based answer instead."""
    
    # Check if model is available
    if not check_model_available(model_name):
        return f"""Warning: Model '{model_name}' not found.
        
To install the model, run:
    ollama pull {model_name}
    
Using fallback: Context-based answer instead."""
    
    # Construct prompt
    prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided context.

Context:
{context}

Question: {query}

Instructions:
- Answer based ONLY on the provided context
- Be clear and concise
- If the context doesn't contain enough information, say so
- Provide specific details when available

Answer:"""

    try:
        # Call Ollama API
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': model_name,
                'prompt': prompt,
                'stream': False,
                'options': {
                    'temperature': temperature
                }
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('response', 'Error: No response from model')
        else:
            return f"Error: Ollama API returned status {response.status_code}"
    
    except requests.exceptions.ConnectionError:
        return """Warning: Could not connect to Ollama.

Make sure Ollama is running:
    ollama serve
    
Then restart this application."""
    
    except requests.exceptions.Timeout:
        return "Warning: Request timed out. The model may be processing. Please try again."
    
    except Exception as e:
        return f"Error generating answer: {str(e)}"


def generate_streaming_answer(
    query: str,
    context: str,
    model: str = None
):
    """
    Generate answer with streaming (for better UX)
    Yields chunks of the response as they're generated
    
    Args:
        query: User's question
        context: Retrieved context
        model: Model name (default from config)
        
    Yields:
        Chunks of generated text
    """
    model_name = model or config.LOCAL_LLM_MODEL
    
    prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided context.

Context:
{context}

Question: {query}

Answer:"""

    try:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': model_name,
                'prompt': prompt,
                'stream': True
            },
            stream=True,
            timeout=120
        )
        
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                if 'response' in chunk:
                    yield chunk['response']
    
    except Exception as e:
        yield f"Error: {str(e)}"


def install_model_instructions(model_name: str = None) -> str:
    """Get instructions for installing a model"""
    model = model_name or config.LOCAL_LLM_MODEL
    
    return f"""
To install {model}:

1. Make sure Ollama is installed: https://ollama.ai
2. Open a terminal and run:
   
   ollama pull {model}

3. Wait for the download to complete
4. Restart this application

Available models: llava, llama2, mistral, codellama, and more
See: https://ollama.ai/library
"""

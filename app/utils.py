"""
Utility functions for Smart-Switch RAG
"""

import os
import json
import time
from typing import List, Dict, Any, Tuple
from google import genai
from google.genai import types
import config


def initialize_gemini_client(api_key: str = None):
    """Initialize Gemini API client"""
    key = api_key or config.GEMINI_API_KEY
    if not key:
        raise ValueError("Gemini API key not provided. Please set it in config.py")
    return genai.Client(api_key=key)


def classify_query_difficulty(query: str) -> str:
    """
    Classify query as EASY or HARD based on keyword matching
    
    Args:
        query: User's question
        
    Returns:
        "HARD" or "EASY"
    """
    query_lower = query.lower()
    for keyword in config.HARD_QUERY_KEYWORDS:
        if keyword in query_lower:
            return "HARD"
    return "EASY"


def refine_query_with_gemini(query: str, client) -> str:
    """
    Use Gemini to refine and optimize the user's query
    
    Args:
        query: Original user query
        client: Gemini client instance
        
    Returns:
        Refined query string
    """
    try:
        prompt = config.QUERY_REFINEMENT_PROMPT.format(query=query)
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt
        )
        refined = response.text.strip()
        return refined
    except Exception as e:
        print(f"Error refining query: {e}")
        return query  # Return original if refinement fails


def extract_metadata_from_image(image_path: str, client) -> Dict[str, Any]:
    """
    Extract rich metadata from an image using Gemini
    
    Args:
        image_path: Path to the image file
        client: Gemini client instance
        
    Returns:
        Dictionary containing extracted metadata
    """
    try:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type='image/jpeg',
                ),
                config.METADATA_EXTRACTION_PROMPT
            ]
        )
        
        # Extract JSON from response
        response_text = response.text.strip()
        
        # Try to parse JSON from response
        # Sometimes the model wraps it in markdown code blocks
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            json_str = response_text[json_start:json_end].strip()
        elif "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            json_str = response_text[json_start:json_end].strip()
        else:
            json_str = response_text
        
        metadata = json.loads(json_str)
        return metadata
        
    except Exception as e:
        print(f"Error extracting metadata from {image_path}: {e}")
        # Return minimal metadata on error
        return {
            "caption": f"Image: {os.path.basename(image_path)}",
            "ocr_text": "",
            "topics": [],
            "objects": [],
            "scene_type": "unknown",
            "colors": [],
            "complexity": "unknown"
        }


def create_document_text(metadata: Dict[str, Any], image_path: str) -> str:
    """
    Create a text representation of the document for embedding
    
    Args:
        metadata: Extracted metadata dictionary
        image_path: Path to the image
        
    Returns:
        Combined text string for embedding
    """
    parts = [
        f"Caption: {metadata.get('caption', '')}",
        f"Scene: {metadata.get('scene_type', '')}",
        f"Objects: {', '.join(metadata.get('objects', []))}",
        f"Topics: {', '.join(metadata.get('topics', []))}",
        f"OCR Text: {metadata.get('ocr_text', '')}",
        f"Colors: {', '.join(metadata.get('colors', []))}",
        f"Complexity: {metadata.get('complexity', '')}"
    ]
    
    return "\n".join(parts)


def format_retrieved_context(results: List[Dict]) -> str:
    """
    Format retrieved results into context for LLM
    
    Args:
        results: List of retrieved documents with metadata
        
    Returns:
        Formatted context string
    """
    context_parts = []
    
    for i, result in enumerate(results, 1):
        metadata = result.get('metadata', {})
        context_parts.append(f"--- Document {i} ---")
        context_parts.append(f"Caption: {metadata.get('caption', 'N/A')}")
        context_parts.append(f"Scene: {metadata.get('scene_type', 'N/A')}")
        context_parts.append(f"Objects: {', '.join(metadata.get('objects', []))}")
        context_parts.append(f"Topics: {', '.join(metadata.get('topics', []))}")
        if metadata.get('ocr_text'):
            context_parts.append(f"Text in Image: {metadata.get('ocr_text')}")
        context_parts.append("")
    
    return "\n".join(context_parts)


def generate_answer_with_gemini(query: str, context: str, client) -> str:
    """
    Generate answer using Gemini (cloud model)
    
    Args:
        query: User's question
        context: Retrieved context
        client: Gemini client instance
        
    Returns:
        Generated answer
    """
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
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        return f"Error generating answer: {e}"


def rate_limit_delay():
    """Add delay to respect API rate limits"""
    time.sleep(config.RATE_LIMIT_DELAY)

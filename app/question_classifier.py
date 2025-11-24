"""
Question Classification for Scientific Diagrams
Categorizes questions to optimize retrieval and answer generation
"""

import re
from typing import Dict, List, Tuple
import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).parent.parent.resolve()
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

import config


class QuestionClassifier:
    """
    Classifies questions into types for optimized retrieval.
    Designed for scientific diagram questions (AI2D dataset).
    """
    
    def __init__(self):
        self.patterns = config.QUESTION_PATTERNS
    
    def classify(self, question: str) -> Dict[str, any]:
        """
        Classify question and extract key information.
        
        Args:
            question: User's question text
            
        Returns:
            Dict with:
                - type: Question type (identification, process, etc.)
                - difficulty: EASY/HARD
                - requires_comparison: bool
                - keywords: List of important terms
        """
        question_lower = question.lower()
        
        # Determine question type
        q_type = self._determine_type(question_lower)
        
        # Determine difficulty
        difficulty = self._determine_difficulty(question_lower)
        
        # Check if comparison needed
        requires_comparison = self._needs_comparison(question_lower)
        
        # Extract keywords
        keywords = self._extract_keywords(question)
        
        return {
            "type": q_type,
            "difficulty": difficulty,
            "requires_comparison": requires_comparison,
            "keywords": keywords,
            "original_question": question
        }
    
    def _determine_type(self, question: str) -> str:
        """
        Determine the type of question based on patterns.
        """
        for q_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, question):
                    return q_type
        
        return "general"
    
    def _determine_difficulty(self, question: str) -> str:
        """
        Classify question as EASY or HARD.
        """
        hard_indicators = [
            "analyze", "compare", "contrast", "explain why",
            "relationship between", "evaluate", "interpret",
            "how does", "what causes", "reason for",
            "multiple", "several", "various"
        ]
        
        for indicator in hard_indicators:
            if indicator in question:
                return "HARD"
        
        # Check question length (longer questions often more complex)
        word_count = len(question.split())
        if word_count > 15:
            return "HARD"
        
        return "EASY"
    
    def _needs_comparison(self, question: str) -> bool:
        """
        Determine if question requires comparing multiple diagrams.
        """
        comparison_indicators = [
            "compare", "contrast", "difference between",
            "similar to", "distinguish", "versus", "vs",
            "both", "either", "neither"
        ]
        
        return any(ind in question for ind in comparison_indicators)
    
    def _extract_keywords(self, question: str) -> List[str]:
        """
        Extract important keywords from question.
        Simple implementation - can be enhanced with NER or keyword extraction.
        """
        # Remove common question words
        stopwords = {
            "what", "which", "how", "why", "when", "where",
            "is", "are", "was", "were", "the", "a", "an",
            "of", "in", "to", "for", "and", "or", "but",
            "does", "do", "did", "can", "could", "would"
        }
        
        words = question.lower().split()
        keywords = [w.strip("?,.:;!") for w in words if w not in stopwords and len(w) > 3]
        
        return keywords[:5]  # Top 5 keywords
    
    def get_retrieval_strategy(self, classification: Dict) -> Dict[str, any]:
        """
        Suggest retrieval strategy based on question classification.
        
        Returns:
            Dict with retrieval configuration
        """
        q_type = classification["type"]
        
        strategies = {
            "identification": {
                "prefer_diagram_types": ["anatomy", "labeled", "structure"],
                "top_k": 3,
                "focus": "visual_details"
            },
            "process": {
                "prefer_diagram_types": ["flow_chart", "cycle", "sequence"],
                "top_k": 5,
                "focus": "process_steps"
            },
            "definition": {
                "prefer_diagram_types": ["concept", "simple"],
                "top_k": 3,
                "focus": "text_content"
            },
            "comparison": {
                "prefer_diagram_types": ["any"],
                "top_k": 6,  # Need multiple diagrams
                "focus": "similarities_differences"
            },
            "cause_effect": {
                "prefer_diagram_types": ["flow_chart", "system"],
                "top_k": 4,
                "focus": "relationships"
            },
            "general": {
                "prefer_diagram_types": ["any"],
                "top_k": 5,
                "focus": "overall_match"
            }
        }
        
        return strategies.get(q_type, strategies["general"])


def classify_question(question: str) -> Dict[str, any]:
    """
    Convenience function to classify a question.
    
    Args:
        question: User's question text
        
    Returns:
        Classification dictionary
    """
    classifier = QuestionClassifier()
    return classifier.classify(question)


def get_retrieval_config(question: str) -> Tuple[Dict, Dict]:
    """
    Get both classification and retrieval strategy for a question.
    
    Args:
        question: User's question text
        
    Returns:
        Tuple of (classification, retrieval_strategy)
    """
    classifier = QuestionClassifier()
    classification = classifier.classify(question)
    strategy = classifier.get_retrieval_strategy(classification)
    
    return classification, strategy


# Example usage
if __name__ == "__main__":
    test_questions = [
        "Which part of the cell is responsible for energy production?",
        "How does photosynthesis work in plants?",
        "What is the difference between mitosis and meiosis?",
        "What is a cell membrane?",
        "Why does water evaporate faster in warm weather?"
    ]
    
    classifier = QuestionClassifier()
    
    for q in test_questions:
        result = classifier.classify(q)
        strategy = classifier.get_retrieval_strategy(result)
        
        print(f"\nQuestion: {q}")
        print(f"Type: {result['type']}")
        print(f"Difficulty: {result['difficulty']}")
        print(f"Keywords: {result['keywords']}")
        print(f"Strategy: {strategy}")

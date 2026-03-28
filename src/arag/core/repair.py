"""Repair Retrieval Module.

Classifies uncovered sub-queries into bridge vs. target gaps to dynamically
guide the agent's retrieval strategy.
"""

import json
import logging
from dataclasses import dataclass
from typing import Dict, Tuple

from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class GapClassification:
    gap_type: str  # "bridge_gap" or "target_gap"
    reasoning: str


class GapClassifier:
    """Classifies an uncovered subquery as either a bridge_gap or a target_gap."""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        # Cache to store classifications keyed by (query, subquery) so we don't repeat LLM calls.
        self._cache: Dict[str, GapClassification] = {}
        
    def classify(self, original_query: str, uncovered_subquery: str) -> Tuple[GapClassification, float]:
        """
        Classifies the gap and returns the classification along with the LLM cost.
        """
        cache_key = f"{original_query}|||{uncovered_subquery}"
        if cache_key in self._cache:
            return self._cache[cache_key], 0.0
            
        prompt = (
            "You are a retrieval diagnostician for an advanced Question Answering system.\n"
            "Your task is to classify an 'uncovered sub-query' that the system is currently struggling to find evidence for.\n\n"
            "Based on the original query, classify the uncovered sub-query into one of two categories:\n"
            "1. 'bridge_gap': This sub-query is an intermediate prerequisite. It asks about a connecting entity, relation, or context "
            "that is needed BEFORE the system can find the final answer. (e.g., 'Who is the author of X?' when the original query asks "
            "'Where was the author of X born?')\n"
            "2. 'target_gap': This sub-query asks directly for the final attribute or the ultimate answer to the overall query.\n\n"
            "Original Query: {query}\n"
            "Uncovered Sub-query: {subquery}\n\n"
            "Respond ONLY with a valid JSON block containing 'gap_type' (must be exactly 'bridge_gap' or 'target_gap') "
            "and a brief 'reasoning' string. Do not include markdown formatting or backticks around the JSON."
        ).format(query=original_query, subquery=uncovered_subquery)
        
        messages = [{"role": "user", "content": prompt}]
        
        cost = 0.0
        try:
            response = self.llm.chat(messages=messages, temperature=0.0)
            cost = response.get("cost", 0.0)
            content = response["message"]["content"].strip()
            
            # Clean possible markdown format
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            data = json.loads(content)
            gap_type = data.get("gap_type", "target_gap")
            if gap_type not in ("bridge_gap", "target_gap"):
                gap_type = "target_gap"  # fallback
                
            classification = GapClassification(
                gap_type=gap_type,
                reasoning=data.get("reasoning", "Fallback reasoning")
            )
        except Exception as e:
            logger.warning(f"Error classifying gap: {e}. Defaulting to target_gap.")
            classification = GapClassification(gap_type="target_gap", reasoning=f"Error: {e}")
            
        self._cache[cache_key] = classification
        return classification, cost

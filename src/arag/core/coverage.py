"""Coverage scoring module for ARAG evidence bank.

Evaluates which anchored sub-queries have been adequately answered by the
evidence collected so far. Acts as a "sensor" for the closed-loop system
by identifying exactly what information is still missing (uncovered_subqueries).
"""

from dataclasses import dataclass
from typing import List, TYPE_CHECKING, Dict, Any

if TYPE_CHECKING:
    from arag.core.context import AgentContext


@dataclass
class SubqueryCoverage:
    """Coverage status for a single anchored sub-query."""
    subquery_idx: int
    subquery_text: str
    is_covered: bool
    max_similarity: float
    evidence_count: int
    best_evidence_sentence: str = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "subquery_idx": self.subquery_idx,
            "subquery_text": self.subquery_text,
            "is_covered": self.is_covered,
            "max_similarity": round(self.max_similarity, 4),
            "evidence_count": self.evidence_count,
            "best_evidence_sentence": self.best_evidence_sentence
        }


@dataclass
class CoverageState:
    """Overall coverage state across all anchored sub-queries."""
    ratio: float
    subqueries: List[SubqueryCoverage]
    
    @property
    def uncovered_subqueries(self) -> List[SubqueryCoverage]:
        """Return a list of sub-queries that are not yet adequately covered."""
        return [sq for sq in self.subqueries if not sq.is_covered]
        
    @property
    def is_fully_covered(self) -> bool:
        """True if all sub-queries have sufficient evidence."""
        return self.ratio >= 1.0
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ratio": round(self.ratio, 4),
            "is_fully_covered": self.is_fully_covered,
            "subqueries": [sq.to_dict() for sq in self.subqueries]
        }


class CoverageScorer:
    """Calculates coverage of anchored sub-queries based on the evidence bank.
    
    Uses the similarity scores already computed by the EvidenceBuilder, making it
    computationally inexpensive to run on every loop iteration.
    """
    
    def __init__(self, coverage_threshold: float = 0.5):
        """
        Args:
            coverage_threshold: Minimum cosine similarity required to consider
                                a sub-query "covered" by a sentence in the evidence bank.
        """
        self.coverage_threshold = coverage_threshold

    def score(self, context: 'AgentContext') -> CoverageState:
        """
        Evaluate coverage of all sub-queries using the context's evidence bank.
        This provides a structured assessment of "what I have" vs "what I still need".
        """
        subqueries = context.get_original_subqueries()
        if not subqueries:
            # If no subqueries were decomposed, there's nothing to cover.
            return CoverageState(1.0, [])
            
        sq_coverage = []
        covered_count = 0
        
        for idx, sq_text in enumerate(subqueries):
            evidence_list = context.get_evidence_for_subquery(idx)
            
            if not evidence_list:
                sq_coverage.append(SubqueryCoverage(
                    subquery_idx=idx,
                    subquery_text=sq_text,
                    is_covered=False,
                    max_similarity=0.0,
                    evidence_count=0
                ))
                continue
                
            # Find the best piece of evidence for this sub-query
            best_evidence = max(evidence_list, key=lambda e: e.similarity)
            max_sim = best_evidence.similarity
            
            is_covered = max_sim >= self.coverage_threshold
            if is_covered:
                covered_count += 1
                
            sq_coverage.append(SubqueryCoverage(
                subquery_idx=idx,
                subquery_text=sq_text,
                is_covered=is_covered,
                max_similarity=max_sim,
                evidence_count=len(evidence_list),
                best_evidence_sentence=best_evidence.sentence
            ))
            
        ratio = covered_count / len(subqueries)
        return CoverageState(ratio, sq_coverage)

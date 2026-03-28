"""Agent execution context for ARAG."""

from __future__ import annotations

from typing import Any, Dict, List, Set, TYPE_CHECKING
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from arag.core.evidence import EvidenceEntry


@dataclass
class RetrievalLog:
    """Log entry for a retrieval operation."""
    tool_name: str
    tokens: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentContext:
    """Context manager for agent execution state."""
    
    def __init__(self):
        # Token statistics
        self.total_retrieved_tokens: int = 0
        self.retrieval_logs: List[RetrievalLog] = []
        
        # State management
        self.read_chunk_ids: Set[str] = set()
        self.search_history: List[Dict[str, Any]] = []
        
        # Anchored sub-queries: fixed reference frame for the retrieval process.
        # Set once at the start via decompose, never modified afterwards.
        self.original_subqueries: List[str] = []
        
        # Evidence bank: sentence-level evidence deposited after each chunk_read.
        # Each entry is an EvidenceEntry linking a sentence to a sub-query.
        self.evidence_bank: List[EvidenceEntry] = []
    
    def add_retrieval_log(
        self,
        tool_name: str,
        tokens: int,
        metadata: Dict[str, Any] = None
    ):
        """Add a retrieval log entry."""
        log = RetrievalLog(
            tool_name=tool_name,
            tokens=tokens,
            metadata=metadata or {}
        )
        self.retrieval_logs.append(log)
        self.total_retrieved_tokens += tokens
    
    def mark_chunk_as_read(self, chunk_id: str):
        """Mark chunk as read."""
        self.read_chunk_ids.add(str(chunk_id))
    
    def is_chunk_read(self, chunk_id: str) -> bool:
        """Check if chunk has been read."""
        return str(chunk_id) in self.read_chunk_ids
    
    # Aliases for backward compatibility
    def add_read_chunk(self, chunk_id: str, content: str = None):
        """Alias for mark_chunk_as_read."""
        self.mark_chunk_as_read(chunk_id)
    
    def has_read_chunk(self, chunk_id: str) -> bool:
        """Alias for is_chunk_read."""
        return self.is_chunk_read(chunk_id)
    
    def get_read_chunk(self, chunk_id: str):
        """Check if chunk was read (returns None, content not stored)."""
        return None if not self.is_chunk_read(chunk_id) else ""
    
    def set_original_subqueries(self, subqueries: List[str]):
        """Set the anchored sub-queries (called once at the start)."""
        self.original_subqueries = list(subqueries)
    
    def get_original_subqueries(self) -> List[str]:
        """Get the anchored sub-queries."""
        return self.original_subqueries
    
    # ── Evidence bank operations ─────────────────────────────────────
    
    def add_evidence(self, entry: EvidenceEntry):
        """Deposit a single evidence entry into the bank."""
        self.evidence_bank.append(entry)
    
    def get_evidence_for_subquery(self, subquery_idx: int) -> List[EvidenceEntry]:
        """Return all evidence entries that support a given sub-query."""
        return [
            e for e in self.evidence_bank if e.subquery_idx == subquery_idx
        ]
    
    def get_evidence_for_chunk(self, chunk_id: str) -> List[EvidenceEntry]:
        """Return all evidence entries sourced from a given chunk."""
        return [
            e for e in self.evidence_bank if e.chunk_id == str(chunk_id)
        ]
    
    def get_evidence_summary(self) -> Dict[str, Any]:
        """Summarise the evidence bank grouped by sub-query."""
        by_sq: Dict[int, List[Dict[str, Any]]] = {}
        for entry in self.evidence_bank:
            by_sq.setdefault(entry.subquery_idx, []).append(entry.to_dict())
        return {
            "total_evidence_count": len(self.evidence_bank),
            "by_subquery": by_sq,
        }
    
    def reset(self):
        """Reset context for new query."""
        self.retrieval_logs = []
        self.read_chunk_ids = set()
        self.search_history = []
        self.total_retrieved_tokens = 0
        self.original_subqueries = []
        self.evidence_bank = []
    
    def get_summary(self) -> Dict[str, Any]:
        """Get context summary."""
        return {
            "original_subqueries": self.original_subqueries,
            "evidence_bank": self.get_evidence_summary(),
            "total_retrieved_tokens": self.total_retrieved_tokens,
            "retrieval_logs": [
                {
                    "tool_name": log.tool_name,
                    "tokens": log.tokens,
                    "metadata": log.metadata
                }
                for log in self.retrieval_logs
            ],
            "chunks_read_count": len(self.read_chunk_ids),
            "chunks_read_ids": list(self.read_chunk_ids)
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Export context as dictionary."""
        return self.get_summary()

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
        
        # The verbatim user question, stored for downstream modules.
        self.original_query: str = ""
        
        # Anchored sub-queries: fixed reference frame for the retrieval process.
        # Set once at the start via decompose, never modified afterwards.
        self.original_subqueries: List[str] = []
        
        # Evidence bank: sentence-level evidence deposited after each chunk_read.
        # Each entry is an EvidenceEntry linking a sentence to a sub-query.
        self.evidence_bank: List[EvidenceEntry] = []
        
        # Classifications per subquery (e.g., "bridge_gap", "target_gap")
        self.gap_classifications: Dict[int, str] = {}
        
        # Expansion history: records of gap-aware / bridge query expansions.
        self.expansion_history: List[Dict[str, Any]] = []
        
        # Stop signal: structured record of why retrieval stopped.
        self.stop_signal: Dict[str, Any] = {}
        
        # Maps each generated query to the chunk IDs it retrieved.
        self.query_to_chunks: Dict[str, List[str]] = {}
        
        # Bridge entity tracking: maps role (e.g. "publisher") to entity name
        # (e.g. "Acornsoft"). Populated by BridgeEntityExtractor after read_chunk.
        self.discovered_entities: Dict[str, str] = {}
        
        # Auto-execution tracking: queries already auto-executed by the system
        # (to avoid duplicate auto-execution across loops).
        self.auto_executed_queries: Set[str] = set()
        
        # Resolved sub-queries: pronoun/reference-resolved versions of
        # original_subqueries, updated as bridge entities are discovered.
        # Maps subquery index -> resolved text. If absent, use original.
        self.resolved_subqueries: Dict[int, str] = {}
        
        # Bridge entity chase tracking: roles that have been auto-chased
        # (searched + read) by the system after discovery.
        self.chased_entities: Set[str] = set()
        
        # Per-deposit evidence redundancy statistics.  Each entry records how
        # many candidate evidence sentences were attempted vs. how many were
        # filtered as near-duplicates of existing evidence.
        self.evidence_deposit_stats: List[Dict[str, Any]] = []
    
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
    
    def set_original_query(self, query: str):
        """Store the verbatim user question."""
        self.original_query = query
    
    def set_original_subqueries(self, subqueries: List[str]):
        """Set the anchored sub-queries (called once at the start)."""
        self.original_subqueries = list(subqueries)
    
    def get_original_subqueries(self) -> List[str]:
        """Get the anchored sub-queries."""
        return self.original_subqueries
        
    def set_subquery_classification(self, subquery_idx: int, gap_type: str):
        """Record the gap classification for a given sub-query."""
        self.gap_classifications[subquery_idx] = gap_type
        
    def get_subquery_classification(self, subquery_idx: int) -> str:
        """Get the gap classification. Defaults to 'target_gap' if not found."""
        return self.gap_classifications.get(subquery_idx, "target_gap")
    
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
    
    # ── Expansion history operations ─────────────────────────────────
    
    def add_expansion(self, record: Dict[str, Any]):
        """Record a gap-aware or bridge query expansion round."""
        self.expansion_history.append(record)
    
    def set_stop_signal(self, signal: Dict[str, Any]):
        """Record the structured stop signal."""
        self.stop_signal = signal
    
    # ── Query-to-chunks mapping ──────────────────────────────────────
    
    def record_query_chunks(self, query: str, chunk_ids: List[str]):
        """Map a generated query to the chunk IDs it retrieved."""
        self.query_to_chunks.setdefault(query, []).extend(chunk_ids)
    
    # ── Bridge entity operations ──────────────────────────────────────
    
    def add_discovered_entity(self, role: str, entity_name: str):
        """Record a discovered bridge entity (e.g. role='publisher', name='Acornsoft')."""
        self.discovered_entities[role] = entity_name
    
    def get_discovered_entities(self) -> Dict[str, str]:
        return dict(self.discovered_entities)
    
    def mark_entity_chased(self, role: str):
        """Mark a bridge entity as having been auto-chased (searched + read)."""
        self.chased_entities.add(role)
    
    def get_unchased_entities(self) -> Dict[str, str]:
        """Return discovered entities that haven't been auto-chased yet."""
        return {k: v for k, v in self.discovered_entities.items()
                if k not in self.chased_entities}
    
    # ── Evidence redundancy tracking ────────────────────────────────
    
    def add_evidence_deposit_stats(self, stats: Dict[str, Any]):
        """Record statistics from a single evidence deposit (one chunk read)."""
        self.evidence_deposit_stats.append(stats)
    
    def get_recent_redundancy_ratio(self, window: int = 6) -> float:
        """Compute the redundancy ratio over the last *window* deposits.

        Returns 0.0 when there are no recent deposits or no evidence was
        attempted (avoids division-by-zero).
        """
        recent = self.evidence_deposit_stats[-window:]
        if not recent:
            return 0.0
        total_attempted = sum(s.get("attempted", 0) for s in recent)
        total_redundant = sum(s.get("redundant", 0) for s in recent)
        if total_attempted == 0:
            return 0.0
        return total_redundant / total_attempted
    
    def mark_auto_executed(self, query: str):
        """Mark a query as auto-executed to prevent re-execution."""
        self.auto_executed_queries.add(query.lower().strip())
    
    def is_auto_executed(self, query: str) -> bool:
        return query.lower().strip() in self.auto_executed_queries
    
    def set_resolved_subquery(self, subquery_idx: int, resolved_text: str):
        """Store a resolved (pronoun-replaced) version of a sub-query."""
        self.resolved_subqueries[subquery_idx] = resolved_text
    
    def get_resolved_subquery(self, subquery_idx: int) -> str:
        """Get resolved sub-query text, falling back to original if not resolved."""
        if subquery_idx in self.resolved_subqueries:
            return self.resolved_subqueries[subquery_idx]
        if subquery_idx < len(self.original_subqueries):
            return self.original_subqueries[subquery_idx]
        return ""
    
    def reset(self):
        """Reset context for new query."""
        self.retrieval_logs = []
        self.read_chunk_ids = set()
        self.search_history = []
        self.total_retrieved_tokens = 0
        self.original_query = ""
        self.original_subqueries = []
        self.evidence_bank = []
        self.gap_classifications = {}
        self.expansion_history = []
        self.stop_signal = {}
        self.query_to_chunks = {}
        self.discovered_entities = {}
        self.auto_executed_queries = set()
        self.resolved_subqueries = {}
        self.chased_entities = set()
        self.evidence_deposit_stats = []
    
    def get_summary(self) -> Dict[str, Any]:
        """Get context summary."""
        return {
            "original_query": self.original_query,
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
            "chunks_read_ids": list(self.read_chunk_ids),
            "expansion_history": self.expansion_history,
            "stop_signal": self.stop_signal,
            "query_to_chunks": self.query_to_chunks,
            "discovered_entities": self.discovered_entities,
            "resolved_subqueries": self.resolved_subqueries,
            "evidence_deposit_stats": self.evidence_deposit_stats,
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Export context as dictionary."""
        return self.get_summary()

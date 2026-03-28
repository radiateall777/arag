"""Evidence builder for ARAG.

After each chunk_read, the evidence builder extracts sentence-level evidence
and deposits it into the AgentContext's evidence_bank.  This transforms the
plain "mark-as-read" behaviour into a structured evidence accumulation process.

Design:
  - Uses the **same** SentenceTransformer model that powers semantic_search,
    so no additional model loading is needed.
  - Splits chunk text into sentences → embeds them → compares against the
    (cached) embeddings of the anchored sub-queries → stores sentences whose
    cosine similarity exceeds a threshold.
  - Each evidence entry is tagged with: sentence text, source chunk_id,
    the sub-query index it supports, and the similarity score.
  - Sub-query embeddings are computed lazily on first call and cached for
    the lifetime of the builder instance.
"""

import re
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from arag.core.context import AgentContext

logger = logging.getLogger(__name__)


# ── Data structures ──────────────────────────────────────────────────────

@dataclass
class EvidenceEntry:
    """A single piece of sentence-level evidence."""

    sentence: str          # The evidence sentence text
    chunk_id: str          # Source chunk ID
    subquery_idx: int      # Index into original_subqueries that this supports
    similarity: float      # Cosine similarity to the sub-query
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sentence": self.sentence,
            "chunk_id": self.chunk_id,
            "subquery_idx": self.subquery_idx,
            "similarity": round(self.similarity, 4),
            **self.metadata,
        }


# ── Evidence builder ─────────────────────────────────────────────────────

class EvidenceBuilder:
    """Extract and deposit sentence-level evidence after reading chunks.

    Usage::

        builder = EvidenceBuilder(embedding_model)
        # After each read_chunk:
        builder.extract_and_deposit(chunk_id, chunk_text, context)
    """

    # Minimum similarity to consider a sentence as evidence for a sub-query.
    DEFAULT_THRESHOLD = 0.35

    # Maximum number of evidence sentences to keep per chunk per sub-query.
    MAX_PER_CHUNK_PER_SQ = 3

    def __init__(
        self,
        embedding_model,
        threshold: float = None,
    ):
        """
        Args:
            embedding_model: A SentenceTransformer model instance (shared
                with SemanticSearchTool to avoid duplicate loading).
            threshold: Cosine similarity threshold for evidence extraction.
        """
        self.embedding_model = embedding_model
        self.threshold = threshold or self.DEFAULT_THRESHOLD
        self._lock = threading.Lock()

        # Cache: sub-query text → embedding (computed lazily)
        self._subquery_embeddings: Optional[np.ndarray] = None
        self._cached_subqueries: Optional[List[str]] = None

    # ── Public API ───────────────────────────────────────────────────

    def extract_and_deposit(
        self,
        chunk_id: str,
        chunk_text: str,
        context: "AgentContext",
    ) -> List[EvidenceEntry]:
        """Extract evidence from *chunk_text* and deposit into *context*.

        Returns:
            The list of newly deposited EvidenceEntry objects.
        """
        subqueries = context.get_original_subqueries()
        if not subqueries:
            logger.debug("No original_subqueries set — skipping evidence extraction.")
            return []

        sentences = self._split_sentences(chunk_text)
        if not sentences:
            return []

        # Ensure sub-query embeddings are cached
        sq_embeddings = self._get_subquery_embeddings(subqueries)

        # Embed chunk sentences
        with self._lock:
            sent_embeddings = self.embedding_model.encode(
                sentences, normalize_embeddings=True, show_progress_bar=False
            )

        # Cosine similarity: (num_sentences, num_subqueries)
        sim_matrix = np.dot(sent_embeddings, sq_embeddings.T)

        new_evidence: List[EvidenceEntry] = []

        for sq_idx in range(len(subqueries)):
            # Similarities of all sentences against this sub-query
            sims = sim_matrix[:, sq_idx]

            # Find sentences above threshold, sorted by similarity desc
            above = np.where(sims >= self.threshold)[0]
            if len(above) == 0:
                continue

            ranked = above[np.argsort(sims[above])[::-1]]
            top_indices = ranked[: self.MAX_PER_CHUNK_PER_SQ]

            for sent_idx in top_indices:
                entry = EvidenceEntry(
                    sentence=sentences[sent_idx],
                    chunk_id=str(chunk_id),
                    subquery_idx=sq_idx,
                    similarity=float(sims[sent_idx]),
                )
                new_evidence.append(entry)

        # Deposit into context
        for entry in new_evidence:
            context.add_evidence(entry)

        logger.debug(
            "Extracted %d evidence entries from chunk %s", len(new_evidence), chunk_id
        )
        return new_evidence

    # ── Internal helpers ─────────────────────────────────────────────

    def _get_subquery_embeddings(self, subqueries: List[str]) -> np.ndarray:
        """Compute and cache sub-query embeddings."""
        if (
            self._subquery_embeddings is not None
            and self._cached_subqueries == subqueries
        ):
            return self._subquery_embeddings

        with self._lock:
            # Double-check after acquiring lock
            if (
                self._subquery_embeddings is not None
                and self._cached_subqueries == subqueries
            ):
                return self._subquery_embeddings

            self._subquery_embeddings = self.embedding_model.encode(
                subqueries, normalize_embeddings=True, show_progress_bar=False
            )
            self._cached_subqueries = list(subqueries)

        return self._subquery_embeddings

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split text into sentences.

        Uses a regex that handles common abbreviations better than a
        naive period-split while remaining fast and dependency-free.
        """
        # Split on sentence-ending punctuation followed by whitespace or EOL
        raw = re.split(r'(?<=[.!?])\s+', text)
        sentences = []
        for s in raw:
            s = s.strip()
            # Filter out very short fragments (< 10 chars) which are
            # unlikely to be useful evidence.
            if len(s) >= 10:
                sentences.append(s)
        return sentences

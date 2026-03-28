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

    # If a new evidence sentence has cosine similarity ≥ this value with any
    # existing evidence sentence, it is considered a near-duplicate and
    # filtered out (not deposited).
    DEFAULT_REDUNDANCY_THRESHOLD = 0.9

    def __init__(
        self,
        embedding_model,
        threshold: float = None,
        redundancy_threshold: float = None,
    ):
        """
        Args:
            embedding_model: A SentenceTransformer model instance (shared
                with SemanticSearchTool to avoid duplicate loading).
            threshold: Cosine similarity threshold for evidence extraction.
            redundancy_threshold: Cosine similarity above which a new
                evidence sentence is treated as a near-duplicate of an
                existing one and filtered out.
        """
        self.embedding_model = embedding_model
        self.threshold = threshold or self.DEFAULT_THRESHOLD
        self.redundancy_threshold = (
            redundancy_threshold
            if redundancy_threshold is not None
            else self.DEFAULT_REDUNDANCY_THRESHOLD
        )
        self._lock = threading.Lock()

        # Cache: sub-query text → embedding (computed lazily)
        self._subquery_embeddings: Optional[np.ndarray] = None
        self._cached_subqueries: Optional[List[str]] = None

        # Incremental cache of evidence sentence embeddings.
        # Keeps normalised embeddings for every sentence already in the
        # evidence bank so we never re-encode them.
        self._evidence_emb_cache: Optional[np.ndarray] = None  # (N, dim)
        self._evidence_emb_count: int = 0  # rows cached so far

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
            
            gap_type = context.get_subquery_classification(sq_idx)
            if gap_type == "bridge_gap":
                # s2: Consistency with known evidence chain
                if context.evidence_bank:
                    evidence_sentences = [e.sentence for e in context.evidence_bank]
                    with self._lock:
                        evidence_embeddings = self.embedding_model.encode(
                            evidence_sentences, normalize_embeddings=True, show_progress_bar=False
                        )
                    mean_ev_emb = np.mean(evidence_embeddings, axis=0)
                    mean_ev_emb_norm = np.linalg.norm(mean_ev_emb)
                    if mean_ev_emb_norm > 0:
                        mean_ev_emb = mean_ev_emb / mean_ev_emb_norm
                    s2 = np.dot(sent_embeddings, mean_ev_emb)
                else:
                    s2 = np.zeros_like(sims)
                    
                # s3: Next Hop Connection
                if sq_idx + 1 < len(subqueries):
                    s3 = sim_matrix[:, sq_idx + 1]
                else:
                    s3 = np.zeros_like(sims)
                    
                # Bridge Utility weighting
                w1, w2, w3 = 0.5, 0.2, 0.3
                utility_scores = (w1 * sims) + (w2 * s2) + (w3 * s3)
                eval_scores = utility_scores
            else:
                eval_scores = sims

            # Find sentences above threshold, sorted by similarity desc
            above = np.where(eval_scores >= self.threshold)[0]
            if len(above) == 0:
                continue

            ranked = above[np.argsort(eval_scores[above])[::-1]]
            top_indices = ranked[: self.MAX_PER_CHUNK_PER_SQ]

            for sent_idx in top_indices:
                entry = EvidenceEntry(
                    sentence=sentences[sent_idx],
                    chunk_id=str(chunk_id),
                    subquery_idx=sq_idx,
                    similarity=float(eval_scores[sent_idx]),
                    metadata={"base_sim": float(sims[sent_idx])} if gap_type == "bridge_gap" else {}
                )
                new_evidence.append(entry)

        # ── Redundancy filtering ──────────────────────────────────────
        attempted_count = len(new_evidence)
        redundant_count = 0

        if new_evidence and context.evidence_bank:
            new_texts = [e.sentence for e in new_evidence]
            with self._lock:
                new_embs = self.embedding_model.encode(
                    new_texts, normalize_embeddings=True, show_progress_bar=False
                )

            existing_embs = self._get_evidence_bank_embeddings(context)

            if existing_embs is not None and len(existing_embs) > 0:
                # (num_new, num_existing)
                dup_sim = np.dot(new_embs, existing_embs.T)
                max_dup_sim = np.max(dup_sim, axis=1)

                novel_evidence: List[EvidenceEntry] = []
                novel_embs_list: List[np.ndarray] = []
                for i, entry in enumerate(new_evidence):
                    if max_dup_sim[i] >= self.redundancy_threshold:
                        redundant_count += 1
                    else:
                        novel_evidence.append(entry)
                        novel_embs_list.append(new_embs[i])
                new_evidence = novel_evidence

                # Extend the embedding cache with the novel entries
                if novel_embs_list:
                    novel_block = np.stack(novel_embs_list)
                    self._evidence_emb_cache = np.vstack(
                        [self._evidence_emb_cache, novel_block]
                    ) if self._evidence_emb_cache is not None else novel_block
                    self._evidence_emb_count += len(novel_embs_list)
            else:
                # No existing embeddings — all are novel; seed the cache
                self._evidence_emb_cache = new_embs
                self._evidence_emb_count = len(new_embs)
        elif new_evidence:
            # First deposit ever — seed the embedding cache
            new_texts = [e.sentence for e in new_evidence]
            with self._lock:
                new_embs = self.embedding_model.encode(
                    new_texts, normalize_embeddings=True, show_progress_bar=False
                )
            self._evidence_emb_cache = new_embs
            self._evidence_emb_count = len(new_embs)

        # Record per-deposit redundancy statistics
        context.add_evidence_deposit_stats({
            "chunk_id": str(chunk_id),
            "attempted": attempted_count,
            "redundant": redundant_count,
            "deposited": len(new_evidence),
        })

        # Deposit into context
        for entry in new_evidence:
            context.add_evidence(entry)

        logger.debug(
            "Extracted %d evidence entries from chunk %s "
            "(%d redundant filtered)",
            len(new_evidence), chunk_id, redundant_count,
        )
        return new_evidence

    # ── Internal helpers ─────────────────────────────────────────────

    def _get_evidence_bank_embeddings(
        self, context: "AgentContext"
    ) -> Optional[np.ndarray]:
        """Return normalised embeddings for every sentence in the evidence bank.

        Uses an incremental cache: only encodes sentences added since the last
        call, then appends them to the cached matrix.
        """
        bank = context.evidence_bank
        if not bank:
            return None

        current_count = len(bank)
        cached = self._evidence_emb_count

        if self._evidence_emb_cache is not None and cached >= current_count:
            return self._evidence_emb_cache[:current_count]

        # Encode only the new tail
        new_sentences = [e.sentence for e in bank[cached:]]
        if not new_sentences:
            return self._evidence_emb_cache

        with self._lock:
            new_embs = self.embedding_model.encode(
                new_sentences, normalize_embeddings=True, show_progress_bar=False
            )

        if self._evidence_emb_cache is not None:
            self._evidence_emb_cache = np.vstack(
                [self._evidence_emb_cache, new_embs]
            )
        else:
            self._evidence_emb_cache = new_embs
        self._evidence_emb_count = current_count
        return self._evidence_emb_cache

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

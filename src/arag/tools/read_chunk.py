"""Read chunk tool: hybrid relevance rank → strong/weak split → anchor + bridge extraction (no weak summarization)."""

import json
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from arag.tools.base import BaseTool
from arag.tools.prompts import (
    prompt_read_chunk_bridge_extraction,
    prompt_read_chunk_strong_anchor,
)
from arag.tools.semantic_search import SemanticSearchTool

# 无 semantic 索引时，read_chunk 独占嵌入调用，与并发 worker 串行化
_read_chunk_embed_fallback_lock = threading.Lock()

if TYPE_CHECKING:
    from arag.core.context import AgentContext
    from arag.core.llm import LLMClient
    from sentence_transformers import SentenceTransformer

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

logger = logging.getLogger(__name__)

_BRIDGE_KEYS = (
    "bridge_entities",
    "missing_relations",
    "answer_bearing_facts",
    "followup_queries",
)
_BRIDGE_MAX_ITEMS_PER_FIELD = 12
_BRIDGE_MAX_ITEM_CHARS = 400


def _empty_bridge_info() -> Dict[str, List[str]]:
    return {k: [] for k in _BRIDGE_KEYS}


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Parse first JSON object from LLM output: tolerate pure JSON, fences, or leading/trailing chatter.
    """
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    if "```" in s:
        parts = re.split(r"```(?:json)?\s*", s, flags=re.IGNORECASE)
        for p in parts:
            p = p.strip()
            if not p.startswith("{"):
                continue
            try:
                obj = json.loads(p)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                inner = _extract_first_json_object(p)
                if inner is not None:
                    return inner
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def _log_list_preview(label: str, items: List[str], max_items: int = 8) -> None:
    """Info-level log of string lists (truncated count for large lists)."""
    if not items:
        logger.info("[read_chunk] %s: (empty)", label)
        return
    show = items[:max_items]
    logger.info("[read_chunk] %s (%d total): %s", label, len(items), show)
    if len(items) > max_items:
        logger.info("[read_chunk] %s: ... %d more omitted in log", label, len(items) - max_items)


def _sanitize_bridge_lists(bridge: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Cap list length and item size to discourage abstractive run-on strings."""
    out = _empty_bridge_info()
    for k in _BRIDGE_KEYS:
        items = bridge.get(k) or []
        for item in items[:_BRIDGE_MAX_ITEMS_PER_FIELD]:
            t = str(item).strip()
            if not t:
                continue
            if len(t) > _BRIDGE_MAX_ITEM_CHARS:
                t = t[: _BRIDGE_MAX_ITEM_CHARS - 1] + "…"
            out[k].append(t)
    return out


def _coerce_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        t = val.strip()
        return [t] if t else []
    if isinstance(val, list):
        out: List[str] = []
        for x in val:
            if x is None:
                continue
            t = str(x).strip()
            if t:
                out.append(t)
        return out
    t = str(val).strip()
    return [t] if t else []


def _normalize_bridge_dict(obj: Any) -> Dict[str, List[str]]:
    out = _empty_bridge_info()
    if not isinstance(obj, dict):
        return out
    for k in _BRIDGE_KEYS:
        out[k] = _coerce_str_list(obj.get(k))
    return out


def _normalize_anchor_dict(obj: Any) -> Tuple[str, str]:
    if not isinstance(obj, dict):
        return "", ""
    se = obj.get("strong_evidence")
    notes = obj.get("notes")
    strong_evidence = (se if isinstance(se, str) else str(se or "")).strip()
    notes_s = (notes if isinstance(notes, str) else str(notes or "")).strip()
    return strong_evidence, notes_s


def _tokenize_alnum(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _norm_to_01_with_bounds(val: float, lo: float, hi: float) -> float:
    """用全库（或其它固定）上下界把单点原始分映射到 [0,1]，避免在小候选集上重算分布。"""
    if hi <= lo:
        return 0.5
    x = (float(val) - lo) / (hi - lo)
    return float(max(0.0, min(1.0, x)))


def _bm25_raw_scores(
    query: str,
    doc_texts: List[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Okapi BM25 score per document; same tokenization for query and docs."""
    corpus = [_tokenize_alnum(t) for t in doc_texts]
    q_terms = _tokenize_alnum(query)
    n_docs = len(corpus)
    scores = np.zeros(n_docs, dtype=float)
    if not q_terms or n_docs == 0:
        return scores

    doc_freq: Dict[str, int] = {}
    for doc in corpus:
        for t in set(doc):
            doc_freq[t] = doc_freq.get(t, 0) + 1

    dl = np.array([len(d) for d in corpus], dtype=float)
    avgdl = float(np.mean(dl)) if n_docs else 0.0
    if avgdl <= 0:
        return scores

    idf: Dict[str, float] = {}
    for t in set(q_terms):
        df = doc_freq.get(t, 0)
        idf[t] = float(np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0))

    for i, doc in enumerate(corpus):
        if not doc:
            continue
        tf: Dict[str, int] = {}
        for w in doc:
            tf[w] = tf.get(w, 0) + 1
        dl_i = len(doc)
        s = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f == 0:
                continue
            denom = f + k1 * (1.0 - b + b * (dl_i / avgdl))
            s += idf.get(t, 0.0) * f * (k1 + 1.0) / denom
        scores[i] = s
    return scores


def _default_strong_concat(strong_chunks: List[Dict[str, str]]) -> str:
    return "\n\n".join(
        f"[Chunk {c['id']}]\n{c['text']}" for c in strong_chunks
    )


def _format_final_text_for_agent(
    strong_evidence: str,
    bridge_info: Dict[str, List[str]],
) -> str:
    lines: List[str] = []
    lines.append("--- Strong Evidence ---")
    lines.append(strong_evidence.strip() if strong_evidence.strip() else "(none)")
    lines.append("")
    sections = [
        ("Bridge Entities", "bridge_entities"),
        ("Missing Relations", "missing_relations"),
        ("Answer-Bearing Facts", "answer_bearing_facts"),
        ("Suggested Follow-up Queries", "followup_queries"),
    ]
    for title, key in sections:
        lines.append(f"--- {title} ---")
        items = bridge_info.get(key) or []
        if not items:
            lines.append("(none)")
        else:
            for x in items:
                lines.append(f"- {x}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


class ReadChunkTool(BaseTool):
    """Hybrid rank → strong/weak split → extractive bridge from weak → extractive anchor from strong → structured text."""

    def __init__(
        self,
        chunks_file: str,
        llm_client: "LLMClient",
        embedding_model: "SentenceTransformer",
        strong_weak_k: float = 0.5,
        hybrid_alpha: float = 0.5,
        semantic_search_tool: Optional["SemanticSearchTool"] = None,
    ):
        self.chunks_file = chunks_file
        self.llm_client = llm_client
        self.embedding_model = embedding_model
        self._semantic_search = semantic_search_tool
        self.strong_weak_k = float(strong_weak_k)
        self.hybrid_alpha_constructor = float(max(0.0, min(1.0, hybrid_alpha)))
        env_alpha = os.getenv("READ_CHUNK_HYBRID_ALPHA")
        if env_alpha is not None and str(env_alpha).strip() != "":
            self._fixed_hybrid_alpha: Optional[float] = float(
                max(0.0, min(1.0, float(env_alpha)))
            )
        else:
            self._fixed_hybrid_alpha = None
        self._embed_batch_size = max(
            1, int(os.getenv("READ_CHUNK_EMBED_BATCH", "32"))
        )
        self._bridge_max_input_chars = max(
            2000, int(os.getenv("READ_CHUNK_BRIDGE_MAX_INPUT_CHARS", "28000"))
        )
        self._strong_anchor_max_input_chars = max(
            2000, int(os.getenv("READ_CHUNK_STRONG_ANCHOR_MAX_INPUT_CHARS", "28000"))
        )
        self._last_alpha_meta: Dict[str, Any] = {}

        self.chunks = self._load_chunks()
        self.chunks_dict = {c["id"]: c["text"] for c in self.chunks}

        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    @property
    def _embed_lock(self):
        if self._semantic_search is not None:
            return SemanticSearchTool._embedding_lock
        return _read_chunk_embed_fallback_lock

    def _load_chunks(self) -> List[Dict[str, Any]]:
        with open(self.chunks_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data and isinstance(data[0], dict):
            return data

        chunks = []
        for item in data:
            if isinstance(item, str):
                parts = item.split(":", 1)
                if len(parts) == 2:
                    chunks.append({"id": parts[0], "text": parts[1]})
        return chunks

    @property
    def name(self) -> str:
        return "read_chunk"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "read_chunk",
                "description": """Read the full text of document chunks by their IDs.

Returns structured evidence: **Strong Evidence** (anchor chunks, extractive) and **Bridge** fields (entities, missing relations, answer-bearing facts, suggested follow-up queries) from weaker chunks—without rewriting strong text or abstractively summarizing weak chunks.

Search snippets are incomplete; use this tool before answering when chunk content matters.

Strategy: read promising chunks from search; use bridge entities and follow-up queries to refine additional retrieval.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "The original user query or current research question. "
                                "Used to score chunks (full-corpus BM25 + embedding similarity) and to guide anchor/bridge extraction."
                            ),
                        },
                        "chunk_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of chunk IDs to retrieve (e.g., ['0', '24', '172'])",
                        },
                    },
                    "required": ["query", "chunk_ids"],
                },
            },
        }

    def _corpus_ids_and_texts(self) -> Tuple[List[str], List[str]]:
        ids = [str(c["id"]) for c in self.chunks]
        texts = [str(c.get("text") or "") for c in self.chunks]
        return ids, texts

    def _chunk_semantic_scores_from_index(
        self, query: str, chunk_ids: List[str]
    ) -> np.ndarray:
        st = self._semantic_search
        if st is None:
            raise RuntimeError("semantic_search_tool required for index-based scoring")
        with self._embed_lock:
            q_emb = self.embedding_model.encode(
                query, normalize_embeddings=True, show_progress_bar=False
            )
        qv = np.asarray(q_emb, dtype=float).ravel()
        sims = np.dot(st.embeddings, qv)
        best: Dict[str, float] = {}
        stc = st.sentence_to_chunk
        n = min(len(sims), len(stc))
        for i in range(n):
            key = str(stc[i])
            s = float(sims[i])
            prev = best.get(key)
            if prev is None or s > prev:
                best[key] = s
        return np.array(
            [float(best.get(str(cid), 0.0)) for cid in chunk_ids], dtype=float
        )

    def _corpus_semantic_raw_by_encoding(
        self, query: str, doc_texts: List[str]
    ) -> np.ndarray:
        if not doc_texts:
            return np.zeros(0, dtype=float)
        with self._embed_lock:
            q_emb = self.embedding_model.encode(
                query, normalize_embeddings=True, show_progress_bar=False
            )
            qv = np.asarray(q_emb, dtype=float).ravel()
            parts: List[np.ndarray] = []
            bs = self._embed_batch_size
            for i in range(0, len(doc_texts), bs):
                batch = doc_texts[i : i + bs]
                emb = self.embedding_model.encode(
                    batch,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                parts.append(np.asarray(emb, dtype=float))
        doc_embs = np.vstack(parts)
        return np.dot(doc_embs, qv)

    def _corpus_semantic_raw(
        self, query: str, corpus_ids: List[str], corpus_texts: List[str]
    ) -> np.ndarray:
        if self._semantic_search is not None:
            return self._chunk_semantic_scores_from_index(query, corpus_ids)
        return self._corpus_semantic_raw_by_encoding(query, corpus_texts)

    def _resolve_hybrid_alpha(
        self,
        chunks_data: List[Dict[str, str]],
        corpus_ids: List[str],
        raw_bm25_full: np.ndarray,
        raw_sem_full: np.ndarray,
    ) -> Tuple[float, Dict[str, Any]]:
        if self._fixed_hybrid_alpha is not None:
            alpha = self._fixed_hybrid_alpha
            mode = "fixed_env"
        else:
            alpha = self.hybrid_alpha_constructor
            mode = "query_relevance_fixed_alpha"

        meta: Dict[str, Any] = {
            "hybrid_alpha_mode": mode,
            "keyword_top1_id": None,
            "semantic_top1_id": None,
        }

        if (
            not corpus_ids
            or raw_bm25_full.size != len(corpus_ids)
            or raw_sem_full.shape[0] != len(corpus_ids)
        ):
            meta["hybrid_alpha_mode"] = f"{mode}_no_corpus_scores"
            return alpha, meta

        id_to_idx = {str(corpus_ids[i]): i for i in range(len(corpus_ids))}
        cand_idxs: List[int] = []
        for c in chunks_data:
            cid = str(c["id"])
            if cid in id_to_idx:
                cand_idxs.append(id_to_idx[cid])
        if not cand_idxs:
            meta["hybrid_alpha_mode"] = f"{mode}_no_candidate_in_corpus_map"
            return alpha, meta

        bm25_cand = raw_bm25_full[np.array(cand_idxs, dtype=int)]
        sem_cand = raw_sem_full[np.array(cand_idxs, dtype=int)]
        kw_local = int(np.argmax(bm25_cand))
        sem_local = int(np.argmax(sem_cand))
        kw_i = cand_idxs[kw_local]
        sem_i = cand_idxs[sem_local]
        meta["keyword_top1_id"] = corpus_ids[kw_i]
        meta["semantic_top1_id"] = corpus_ids[sem_i]

        return alpha, meta

    def _step2_hybrid_scores(
        self, query: str, chunks_data: List[Dict[str, str]]
    ) -> List[Tuple[Dict[str, str], float]]:
        if not chunks_data:
            return []

        corpus_ids, corpus_texts = self._corpus_ids_and_texts()
        if not corpus_ids:
            return []

        raw_bm25_full = _bm25_raw_scores(query, corpus_texts)
        try:
            raw_sem_full = self._corpus_semantic_raw(query, corpus_ids, corpus_texts)
        except Exception as e:
            logger.warning("[read_chunk] full-corpus semantic scores failed: %s", e)
            raw_sem_full = np.zeros(len(corpus_ids), dtype=float)

        if raw_sem_full.shape[0] != len(corpus_ids):
            raw_sem_full = np.zeros(len(corpus_ids), dtype=float)

        alpha, meta = self._resolve_hybrid_alpha(
            chunks_data,
            corpus_ids,
            raw_bm25_full,
            raw_sem_full,
        )
        self._last_alpha_meta = dict(meta)
        self._last_alpha_meta["hybrid_alpha_effective"] = alpha

        bm25_lo = float(np.min(raw_bm25_full))
        bm25_hi = float(np.max(raw_bm25_full))
        sem_lo = float(np.min(raw_sem_full))
        sem_hi = float(np.max(raw_sem_full))

        id_to_idx = {str(corpus_ids[i]): i for i in range(len(corpus_ids))}
        hybrid = np.zeros(len(chunks_data), dtype=float)
        for i, c in enumerate(chunks_data):
            idx = id_to_idx.get(str(c["id"]))
            if idx is None:
                hybrid[i] = 0.0
                continue
            bm25_n = _norm_to_01_with_bounds(
                float(raw_bm25_full[idx]), bm25_lo, bm25_hi
            )
            sem_n = _norm_to_01_with_bounds(
                float(raw_sem_full[idx]), sem_lo, sem_hi
            )
            hybrid[i] = alpha * sem_n + (1.0 - alpha) * bm25_n

        order = list(np.argsort(-hybrid))
        ranked = [
            (chunks_data[i]["id"], round(float(hybrid[i]), 4)) for i in order
        ]
        logger.debug(
            "[read_chunk] step2_hybrid: alpha=%.4f kw_top1=%s sem_top1=%s mode=%s order=%s",
            alpha,
            meta.get("keyword_top1_id"),
            meta.get("semantic_top1_id"),
            meta.get("hybrid_alpha_mode"),
            ranked,
        )
        return [(chunks_data[i], float(hybrid[i])) for i in order]

    def _step3_split_strong_weak(
        self, scored_chunks: List[Tuple[Dict[str, str], float]]
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], float]:
        if not scored_chunks:
            return [], [], 0.0

        scores = np.array([s for _, s in scored_chunks], dtype=float)
        s1 = float(np.max(scores))
        sigma = float(np.std(scores))
        if not np.isfinite(sigma):
            sigma = 0.0
        k = self.strong_weak_k
        tau = s1 - k * sigma

        strong: List[Dict[str, str]] = []
        weak: List[Dict[str, str]] = []
        for chunk, score in scored_chunks:
            if score >= tau:
                strong.append(chunk)
            else:
                weak.append(chunk)

        logger.debug(
            "[read_chunk] step3_strong_weak: k=%.3f s1=%.4f sigma=%.4f tau=%.4f | "
            "n_strong=%d n_weak=%d strong_ids=%s weak_ids=%s",
            k,
            s1,
            sigma,
            tau,
            len(strong),
            len(weak),
            [c["id"] for c in strong],
            [c["id"] for c in weak],
        )
        return strong, weak, tau

    def _truncate_for_prompt(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 1] + "…\n\n[truncated for prompt length]"

    def _step4_extract_bridge_evidence(
        self, query: str, weak_chunks: List[Dict[str, str]]
    ) -> Dict[str, List[str]]:
        if not weak_chunks:
            return _empty_bridge_info()

        combined_weak_text = "\n\n".join(
            [f"--- Chunk {c['id']} ---\n{c['text']}" for c in weak_chunks]
        )
        combined_weak_text = self._truncate_for_prompt(
            combined_weak_text, self._bridge_max_input_chars
        )
        user = prompt_read_chunk_bridge_extraction(query, combined_weak_text)
        messages = [{"role": "user", "content": user}]
        try:
            response_text, _ = self.llm_client.generate(
                messages=messages, temperature=0.0
            )
        except Exception as e:
            logger.error("[read_chunk] step4 bridge extraction LLM failed: %s", e)
            return _empty_bridge_info()

        obj = _extract_first_json_object(response_text or "")
        bridge = _sanitize_bridge_lists(_normalize_bridge_dict(obj))
        logger.info(
            "[read_chunk] bridge_extraction: n_entities=%d n_relations=%d n_facts=%d n_queries=%d",
            len(bridge["bridge_entities"]),
            len(bridge["missing_relations"]),
            len(bridge["answer_bearing_facts"]),
            len(bridge["followup_queries"]),
        )
        _log_list_preview("bridge_entities", bridge["bridge_entities"])
        _log_list_preview("missing_relations", bridge["missing_relations"])
        _log_list_preview("answer_bearing_facts", bridge["answer_bearing_facts"])
        _log_list_preview("followup_queries", bridge["followup_queries"])
        logger.debug(
            "[read_chunk] bridge_extraction detail: entities=%s relations=%s facts=%s queries=%s",
            bridge["bridge_entities"],
            bridge["missing_relations"],
            bridge["answer_bearing_facts"],
            bridge["followup_queries"],
        )
        return bridge

    def _step5_prepare_anchor_and_bridge_output(
        self,
        query: str,
        strong_chunks: List[Dict[str, str]],
        bridge_info: Dict[str, List[str]],
        *,
        skip_anchor_llm: bool = False,
    ) -> Tuple[str, str, str, str]:
        """
        Returns (final_text_for_agent, strong_evidence, anchor_notes, strong_anchor_source).
        strong_anchor_source: llm_extract | verbatim_few_chunks | verbatim_fallback_empty | verbatim_fallback_error
        """
        if not strong_chunks:
            strong_evidence = ""
            notes = ""
            final_text = _format_final_text_for_agent(strong_evidence, bridge_info)
            return final_text, strong_evidence, notes, "no_strong_chunks"

        if skip_anchor_llm:
            strong_evidence = _default_strong_concat(strong_chunks)
            notes = "verbatim_concat_few_chunks"
            logger.info(
                "[read_chunk] strong_anchor: source=verbatim_few_chunks (skip LLM, n_chunks<=2)"
            )
            final_text = _format_final_text_for_agent(strong_evidence, bridge_info)
            return final_text, strong_evidence.strip(), notes, "verbatim_few_chunks"

        strong_text = "\n\n".join(
            [f"--- Strong Chunk {c['id']} ---\n{c['text']}" for c in strong_chunks]
        )
        strong_text_prompt = self._truncate_for_prompt(
            strong_text, self._strong_anchor_max_input_chars
        )
        user = prompt_read_chunk_strong_anchor(query, strong_text_prompt)
        messages = [{"role": "user", "content": user}]
        strong_evidence = ""
        notes = ""
        source = "llm_extract"
        try:
            response_text, _ = self.llm_client.generate(
                messages=messages, temperature=0.0
            )
            obj = _extract_first_json_object(response_text or "")
            strong_evidence, notes = _normalize_anchor_dict(obj)
        except Exception as e:
            logger.error("[read_chunk] step5 strong anchor LLM failed: %s", e)
            source = "verbatim_fallback_error"

        if not strong_evidence.strip():
            strong_evidence = _default_strong_concat(strong_chunks)
            notes = (notes + " " if notes else "") + "(fallback: verbatim chunk concat)"
            if source == "llm_extract":
                source = "verbatim_fallback_empty"
            logger.info(
                "[read_chunk] strong_anchor: source=%s (verbatim concat fallback)",
                source,
            )
        else:
            logger.info("[read_chunk] strong_anchor: source=%s", source)

        final_text = _format_final_text_for_agent(strong_evidence, bridge_info)
        return final_text, strong_evidence.strip(), notes.strip(), source

    def execute(
        self,
        context: "AgentContext",
        query: str = None,
        chunk_ids: List[str] = None,
        chunk_id: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if not query:
            return "Error: Missing 'query' argument required for read_chunk.", {
                "error": "missing_query"
            }

        if chunk_ids is None:
            if chunk_id is not None:
                chunk_ids = [str(chunk_id)]
            else:
                return "Error: No chunk IDs provided", {"retrieved_tokens": 0}

        chunk_ids = [str(cid) for cid in chunk_ids]

        chunks_data = []
        new_chunks_read = []
        already_read = []

        for cid in chunk_ids:
            if context.is_chunk_read(cid):
                already_read.append(cid)
            else:
                context.mark_chunk_as_read(cid)
                new_chunks_read.append(cid)

            if cid in self.chunks_dict:
                chunks_data.append({"id": cid, "text": self.chunks_dict[cid]})

        if not chunks_data:
            return f"No chunks found for IDs: {chunk_ids}", {"retrieved_tokens": 0}

        self._last_alpha_meta = {}

        bridge_info = _empty_bridge_info()
        strong_evidence_out = ""
        anchor_notes_out = ""
        strong_anchor_source = ""

        if len(chunks_data) == 1:
            chunk = chunks_data[0]
            final_evidence = f"[Chunk {chunk['id']}]\n{chunk['text']}"
            total_tokens = len(self.tokenizer.encode(final_evidence))

            context.add_retrieval_log(
                tool_name="read_chunk",
                tokens=total_tokens,
                metadata={
                    "query": query,
                    "chunk_ids_requested": chunk_ids,
                    "pipeline_skipped": True,
                    "new_chunks_read": new_chunks_read,
                    "already_read": already_read,
                },
            )
            return final_evidence, {
                "retrieved_tokens": total_tokens,
                "new_chunks_count": len(new_chunks_read),
                "already_read_count": len(already_read),
            }

        strong_chunks: List[Dict[str, str]] = list(chunks_data)
        weak_chunks: List[Dict[str, str]] = []
        threshold = 0.0

        try:
            scored_chunks = self._step2_hybrid_scores(query, chunks_data)
            strong_chunks, weak_chunks, threshold = self._step3_split_strong_weak(
                scored_chunks
            )
            logger.info(
                "[read_chunk] split: strong_ids=%s weak_ids=%s tau=%.4f",
                [c["id"] for c in strong_chunks],
                [c["id"] for c in weak_chunks],
                threshold,
            )
            bridge_info = self._step4_extract_bridge_evidence(query, weak_chunks)
            skip_anchor_llm = len(chunks_data) <= 2
            (
                tool_body,
                strong_evidence_out,
                anchor_notes_out,
                strong_anchor_source,
            ) = self._step5_prepare_anchor_and_bridge_output(
                query,
                strong_chunks,
                bridge_info,
                skip_anchor_llm=skip_anchor_llm,
            )
            tool_result = (
                f"--- Read chunks: {', '.join([c['id'] for c in chunks_data])} ---\n\n"
                f"{tool_body}"
            )
            total_tokens = len(self.tokenizer.encode(tool_result))

        except Exception as e:
            logger.exception(
                "[read_chunk] pipeline failed: %s — falling back to raw concatenation", e
            )
            bridge_info = _empty_bridge_info()
            strong_chunks = chunks_data
            weak_chunks = []
            threshold = 0.0
            strong_evidence_out = _default_strong_concat(chunks_data)
            strong_anchor_source = "verbatim_pipeline_error"
            logger.info(
                "[read_chunk] strong_anchor: source=%s (pipeline exception)",
                strong_anchor_source,
            )
            tool_result = _format_final_text_for_agent(strong_evidence_out, bridge_info)
            tool_result = (
                f"--- Read chunks: {', '.join([c['id'] for c in chunks_data])} ---\n\n"
                f"{tool_result}"
            )
            total_tokens = len(self.tokenizer.encode(tool_result))

        alpha_meta = dict(self._last_alpha_meta)
        eff_alpha = alpha_meta.get(
            "hybrid_alpha_effective",
            self.hybrid_alpha_constructor,
        )

        meta_base: Dict[str, Any] = {
            "query": query,
            "chunk_ids_requested": chunk_ids,
            "strong_weak_threshold": threshold,
            "hybrid_alpha": eff_alpha,
            "hybrid_alpha_mode": alpha_meta.get("hybrid_alpha_mode"),
            "keyword_top1_id": alpha_meta.get("keyword_top1_id"),
            "semantic_top1_id": alpha_meta.get("semantic_top1_id"),
            "strong_count": len(strong_chunks),
            "weak_count": len(weak_chunks),
            "new_chunks_read": new_chunks_read,
            "already_read": already_read,
            "bridge_entities": bridge_info.get("bridge_entities", []),
            "missing_relations": bridge_info.get("missing_relations", []),
            "answer_bearing_facts": bridge_info.get("answer_bearing_facts", []),
            "followup_queries": bridge_info.get("followup_queries", []),
            "anchor_notes": anchor_notes_out,
            "strong_anchor_source": strong_anchor_source,
        }
        context.add_retrieval_log(
            tool_name="read_chunk",
            tokens=total_tokens,
            metadata=meta_base,
        )

        tool_log: Dict[str, Any] = {
            "retrieved_tokens": total_tokens,
            "new_chunks_count": len(new_chunks_read),
            "already_read_count": len(already_read),
            "strong_weak_threshold": threshold,
            "hybrid_alpha": eff_alpha,
            "hybrid_alpha_mode": alpha_meta.get("hybrid_alpha_mode"),
            "keyword_top1_id": alpha_meta.get("keyword_top1_id"),
            "semantic_top1_id": alpha_meta.get("semantic_top1_id"),
            "strong_chunks": [c["id"] for c in strong_chunks],
            "weak_chunks": [c["id"] for c in weak_chunks],
            "bridge_entities": bridge_info.get("bridge_entities", []),
            "missing_relations": bridge_info.get("missing_relations", []),
            "answer_bearing_facts": bridge_info.get("answer_bearing_facts", []),
            "followup_queries": bridge_info.get("followup_queries", []),
            "strong_evidence": strong_evidence_out,
            "anchor_notes": anchor_notes_out,
            "strong_anchor_source": strong_anchor_source,
        }

        return tool_result, tool_log

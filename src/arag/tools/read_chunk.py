"""Read chunk tool - retrieve and summarize document content using MMR."""

import json
import logging
import numpy as np
from typing import Any, Dict, List, Tuple, TYPE_CHECKING
from concurrent.futures import ThreadPoolExecutor

from arag.tools.base import BaseTool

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


class ReadChunkTool(BaseTool):
    """Read and summarize document chunks using a 5-step MMR pipeline."""
    
    def __init__(
        self, 
        chunks_file: str, 
        llm_client: 'LLMClient', 
        embedding_model: 'SentenceTransformer',
        n_sigma: float = 0.5
    ):
        self.chunks_file = chunks_file
        self.llm_client = llm_client
        self.embedding_model = embedding_model
        self.n_sigma = n_sigma
        
        self.chunks = self._load_chunks()
        self.chunks_dict = {c['id']: c['text'] for c in self.chunks}
        
        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")
    
    def _load_chunks(self) -> List[Dict[str, Any]]:
        with open(self.chunks_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if data and isinstance(data[0], dict):
            return data
        
        chunks = []
        for item in data:
            if isinstance(item, str):
                parts = item.split(':', 1)
                if len(parts) == 2:
                    chunks.append({'id': parts[0], 'text': parts[1]})
        return chunks
    
    @property
    def name(self) -> str:
        return "read_chunk"
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "read_chunk",
                "description": """Read the complete content of document chunks by their IDs.

This tool returns the full text of the specified chunks, allowing you to examine the complete context and details that are not visible in search snippets.

IMPORTANT: Search results (keyword_search and semantic_search) only show abbreviated snippets marked with "..." - they are NOT sufficient for answering questions. You MUST use read_chunk to get the full content before formulating your answer.

STRATEGY:
- Always read promising chunks identified by your searches
- Make sure to read the most relevant chunks to gather complete information
- If information seems incomplete or truncated, read adjacent chunks (± 1)
- Reading full text is essential for accurate answers

Note: Previously read chunks will be marked as already seen to avoid redundant information.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The original user query or current research question."
                        },
                        "chunk_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of chunk IDs to retrieve (e.g., ['0', '24', '172'])"
                        }
                    },
                    "required": ["query", "chunk_ids"]
                }
            }
        }
    
    def _step1_determine_lambda(self, query: str) -> float:
        """Step 1: Use LLM to determine the trade-off parameter lambda_q."""
        prompt = f"""Given the following query, determine whether the retrieval should prioritize:
1. High relevance (λ = 0.9) - The query is very specific and needs exact answers.
2. Balanced (λ = 0.7) - The query needs a mix of specific relevance and some context.
3. High diversity / bridging (λ = 0.3) - The query is exploratory or requires synthesizing multi-hop information.

Query: "{query}"

Respond ONLY with the numerical value of λ (e.g. 0.9, 0.7, or 0.3)."""
        messages = [{"role": "user", "content": prompt}]
        try:
            response_text, _ = self.llm_client.generate(messages=messages, temperature=0.0)
            lambda_q = float(response_text.strip())
            # Ensure it's in a reasonable range
            return max(0.0, min(1.0, lambda_q))
        except Exception as e:
            logger.warning(f"Failed to determine lambda with LLM: {e}. Defaulting to 0.7")
            return 0.7

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _step2_mmr_utility_scores(self, query: str, chunks_data: List[Dict[str, str]], lambda_q: float) -> List[Tuple[Dict[str, str], float]]:
        """Step 2: Calculate MMR utility scores iteratively."""
        if not chunks_data:
            return []

        # Encode query and all candidate chunks
        query_emb = self.embedding_model.encode(query, normalize_embeddings=True)
        chunk_texts = [c['text'] for c in chunks_data]
        chunk_embs = self.embedding_model.encode(chunk_texts, normalize_embeddings=True)

        candidates = list(range(len(chunks_data)))
        selected_indices = []
        mmr_scores = {}

        # First iteration: only relevance matters (S is empty)
        rel_scores = [self._cosine_similarity(query_emb, emb) for emb in chunk_embs]
        first_idx = int(np.argmax(rel_scores))
        selected_indices.append(first_idx)
        candidates.remove(first_idx)
        mmr_scores[first_idx] = rel_scores[first_idx] # Max possible score for the first element

        # Precompute chunk-to-chunk similarities to save time
        # This is a small square matrix (len(chunks_data) x len(chunks_data))
        sim_matrix = np.inner(chunk_embs, chunk_embs)

        # Subsequent iterations
        while candidates:
            best_score = -float('inf')
            best_idx = -1
            
            for i in candidates:
                rel = rel_scores[i]
                # max similarity to already selected chunks
                max_sim = max([sim_matrix[i][j] for j in selected_indices])
                
                # MMR formula: u_i = lambda * Rel - (1 - lambda) * Sim
                score = lambda_q * rel - (1 - lambda_q) * max_sim
                
                if score > best_score:
                    best_score = score
                    best_idx = i

            selected_indices.append(best_idx)
            candidates.remove(best_idx)
            mmr_scores[best_idx] = best_score

        # Return in the original order or MMR ranked order. We'll sort by utility score desc.
        scored_chunks = [(chunks_data[i], mmr_scores[i]) for i in selected_indices]
        return scored_chunks

    def _step3_split_strong_weak(self, scored_chunks: List[Tuple[Dict[str, str], float]]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], float]:
        """Step 3: Dynamic thresholding into strong and weak sets."""
        if not scored_chunks:
            return [], [], 0.0

        scores = [score for _, score in scored_chunks]
        mu = float(np.mean(scores))
        sigma = float(np.std(scores))
        
        tau = mu - self.n_sigma * sigma
        
        strong = []
        weak = []
        
        for chunk, score in scored_chunks:
            if score >= tau:
                strong.append(chunk)
            else:
                weak.append(chunk)
                
        # If all end up strong or weak (unlikely with MMR, but possible if scores are identical)
        if not strong and weak:
            # Fallback: take top 50% as strong
            half = max(1, len(scored_chunks) // 2)
            strong = [c for c, _ in scored_chunks[:half]]
            weak = [c for c, _ in scored_chunks[half:]]
            
        return strong, weak, tau

    def _step4_merge_weak(self, query: str, weak_chunks: List[Dict[str, str]]) -> str:
        """Step 4: Symmetric merge of all weak chunks into a single weak_evidence."""
        if not weak_chunks:
            return ""

        combined_weak_text = "\n\n".join([f"--- Chunk {c['id']} ---\n{c['text']}" for c in weak_chunks])
        
        prompt = f"""You are an expert researcher. I have a query and a set of marginally relevant document chunks ('weak chunks').
Please synthesize these weak chunks into a single, concise 'weak_evidence' summary that captures any information that MIGHT be useful for the query, removing redundancies.

Query: "{query}"

Weak Chunks:
{combined_weak_text}

Provide ONLY the synthesized weak_evidence summary."""

        messages = [{"role": "user", "content": prompt}]
        try:
            response_text, _ = self.llm_client.generate(messages=messages, temperature=0.0)
            return response_text.strip()
        except Exception as e:
            logger.error(f"Error in step 4 merge_weak: {e}")
            return "Failed to synthesize weak evidence."

    def _step5_merge_strong_with_weak(self, query: str, strong_chunks: List[Dict[str, str]], weak_evidence: str) -> str:
        """Step 5: Asymmetric merge of strong chunks anchored with weak_evidence."""
        if not strong_chunks:
            return weak_evidence
            
        strong_text = "\n\n".join([f"--- Strong Chunk {c['id']} ---\n{c['text']}" for c in strong_chunks])
        
        prompt = f"""You are an expert at synthesizing context for a research query.
You are given a core set of highly relevant 'strong chunks', and a synthesized 'weak_evidence' summary that contains peripheral but potentially useful context.

Your task is to integrate the weak_evidence into the strong chunks to produce a final, comprehensive, and well-structured evidence text that best answers the query. 
Preserve specific details, entities, and citations from the strong chunks. Interpolate the weak_evidence where it adds context, bridges gaps, or provides alternative perspectives.

Query: "{query}"

Strong Chunks:
{strong_text}

Weak Evidence:
{weak_evidence}

Provide the final synthesized evidence text. Make it factual and directly useful for answering the query."""

        messages = [{"role": "user", "content": prompt}]
        try:
            response_text, _ = self.llm_client.generate(messages=messages, temperature=0.0)
            return response_text.strip()
        except Exception as e:
            logger.error(f"Error in step 5 merge_strong: {e}")
            return strong_text # Fallback to just the strong text

    def execute(self, context: 'AgentContext', query: str = None, chunk_ids: List[str] = None, chunk_id: str = None) -> Tuple[str, Dict[str, Any]]:
        """
        Read chunks and summarize via MMR pipeline.
        
        Args:
            context: Agent execution context
            query: The research query
            chunk_ids: List of chunk IDs to read
            chunk_id: Single chunk ID (for backward compatibility)
        """
        if not query:
            return "Error: Missing 'query' argument required for MMR summarization.", {"error": "missing_query"}
            
        # Handle both single chunk_id and chunk_ids list
        if chunk_ids is None:
            if chunk_id is not None:
                chunk_ids = [str(chunk_id)]
            else:
                return "Error: No chunk IDs provided", {"retrieved_tokens": 0}
        
        chunk_ids = [str(cid) for cid in chunk_ids]
        
        # 1. Fetch chunk texts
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

        # If only 1 chunk, skip pipeline to save LLM calls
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
                    "already_read": already_read
                }
            )
            return final_evidence, {
                "retrieved_tokens": total_tokens, 
                "new_chunks_count": len(new_chunks_read),
                "already_read_count": len(already_read)
            }

        # --- 5-Step MMR Pipeline ---
        try:
            # Step 1: LLM determines lambda
            lambda_q = self._step1_determine_lambda(query)
            
            # Step 2: MMR Utility Scores
            scored_chunks = self._step2_mmr_utility_scores(query, chunks_data, lambda_q)
            
            # Step 3: Split into Strong/Weak
            strong_chunks, weak_chunks, threshold = self._step3_split_strong_weak(scored_chunks)
            
            # Step 4: Symmetric merge of weak chunks
            weak_evidence = self._step4_merge_weak(query, weak_chunks)
            
            # Step 5: Asymmetric merge of strong chunks with weak_evidence
            final_evidence = self._step5_merge_strong_with_weak(query, strong_chunks, weak_evidence)
            
            # Format output
            tool_result = f"--- Synthesized Evidence from Chunks: {', '.join([c['id'] for c in chunks_data])} ---\n\n{final_evidence}"
            total_tokens = len(self.tokenizer.encode(tool_result))
            
        except Exception as e:
            # Fallback if anything in the pipeline fails
            logger.error(f"MMR pipeline failed: {e}. Falling back to raw concatenation.")
            tool_result = "\n".join([f"[Chunk {c['id']}]\n{c['text']}" for c in chunks_data])
            total_tokens = len(self.tokenizer.encode(tool_result))
            lambda_q = -1
            strong_chunks = chunks_data
            weak_chunks = []
            threshold = 0.0

        # Log to context
        context.add_retrieval_log(
            tool_name="read_chunk",
            tokens=total_tokens,
            metadata={
                "query": query,
                "chunk_ids_requested": chunk_ids,
                "lambda_q": lambda_q,
                "threshold": threshold,
                "strong_count": len(strong_chunks),
                "weak_count": len(weak_chunks),
                "new_chunks_read": new_chunks_read,
                "already_read": already_read
            }
        )
        
        tool_log = {
            "retrieved_tokens": total_tokens,
            "new_chunks_count": len(new_chunks_read),
            "already_read_count": len(already_read),
            "lambda_q": lambda_q,
            "strong_chunks": [c['id'] for c in strong_chunks],
            "weak_chunks": [c['id'] for c in weak_chunks]
        }
        
        return tool_result, tool_log

"""Keyword search tool - exact text matching."""

import json
import re
from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from arag.tools.base import BaseTool

if TYPE_CHECKING:
    from arag.core.context import AgentContext

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


class KeywordSearchTool(BaseTool):
    """Keyword search using exact text matching."""
    
    def __init__(self, chunks_file: str):
        self.chunks_file = chunks_file
        self.chunks = self._load_chunks()
        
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
    
    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?\n]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    @property
    def name(self) -> str:
        return "keyword_search"
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "keyword_search",
                "description": """Search for document chunks using keyword-based exact text matching (case-insensitive). Returns chunk IDs and abbreviated sentence snippets where the keywords appear.

IMPORTANT: This tool matches keywords literally in the text. Use SHORT, SPECIFIC terms (1-3 words maximum). Each keyword is matched independently.

Examples of GOOD keywords:
  - Entity names: "Albert Einstein", "Tesla", "Python", "Argentina"
  - Technical terms: "photosynthesis", "quantum mechanics"
  - Key concepts: "climate change", "GDP growth"

Examples of BAD keywords (DO NOT use):
  - Long phrases: "the person who invented the telephone" → use "Alexander Bell" instead
  - Questions: "when did World War 2 start" → use "World War 2", "1939" instead
  - Descriptions: "the country between France and Spain" → use "Andorra" instead
  - Full sentences: "how does the stock market work" → use "stock market", "trading" instead

RETURNS: Abbreviated snippets marked with "..." showing where keywords appear. These snippets help you identify relevant chunks, but you MUST use read_chunk to get the full text for answering questions.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of keywords to search. Each keyword should be 1-3 words maximum (e.g., ['Einstein', 'relativity theory', '1905'])."
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of top-ranked chunks to return (default: 5, max: 20)",
                            "default": 5
                        }
                    },
                    "required": ["keywords"]
                }
            }
        }
    
    _STOPWORDS = frozenset({
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "by",
        "is", "was", "are", "were", "be", "been", "being", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may",
        "might", "shall", "can", "and", "or", "but", "not", "no", "nor",
        "so", "if", "then", "than", "that", "this", "these", "those",
        "it", "its", "with", "from", "as", "into", "about", "between",
        "what", "which", "who", "whom", "whose", "when", "where", "how",
        "there", "here", "s",
    })

    @classmethod
    def _expand_keywords(cls, keywords: List[str], max_words: int = 3) -> List[str]:
        """Expand overly long keywords into matchable sub-phrases.

        Keywords with ≤ max_words are kept as-is.  Longer keywords are broken
        into overlapping sub-phrases (longest first) so the search engine can
        still find the core entity even when the LLM sends phrases like
        "Till dom ensamma performer" (4 words) or "performer of Till dom
        ensamma" (5 words).
        """
        expanded: List[str] = []
        seen: set = set()

        for kw in keywords:
            kw = kw.strip()
            if not kw:
                continue
            words = kw.split()

            if len(words) <= max_words:
                kw_l = kw.lower()
                if kw_l not in seen:
                    expanded.append(kw)
                    seen.add(kw_l)
                continue

            for size in range(max_words, 1, -1):
                for start in range(len(words) - size + 1):
                    sub = " ".join(words[start:start + size])
                    sub_l = sub.lower()
                    stopword_ratio = sum(
                        1 for w in sub_l.split() if w in cls._STOPWORDS
                    ) / size
                    if stopword_ratio >= 0.5:
                        continue
                    if sub_l not in seen and len(sub) >= 3:
                        expanded.append(sub)
                        seen.add(sub_l)

            for w in words:
                if len(w) >= 3 and w.lower() not in cls._STOPWORDS and w.lower() not in seen:
                    expanded.append(w)
                    seen.add(w.lower())

        return expanded

    @staticmethod
    def _rank_sentences(sentences: List[str], matched_keywords: List[str], limit: int = 5) -> List[str]:
        """Rank matched sentences by number of distinct keywords they contain (descending)."""
        scored = []
        for sentence in sentences:
            sentence_lower = sentence.lower()
            kw_count = sum(1 for kw in matched_keywords if kw.lower() in sentence_lower)
            if kw_count > 0:
                scored.append((kw_count, sentence))
        scored.sort(key=lambda x: -x[0])
        return [s for _, s in scored[:limit]]

    def execute(self, context: 'AgentContext', keywords: List[str], top_k: int = 5) -> Tuple[str, Dict[str, Any]]:
        top_k = min(top_k, 20)

        effective_keywords = self._expand_keywords(keywords)

        scored_chunks = []
        for chunk in self.chunks:
            text = chunk['text']
            text_lower = text.lower()
            chunk_id = chunk['id']
            
            matches = []
            total_score = 0
            
            for keyword in effective_keywords:
                keyword_lower = keyword.lower()
                count = text_lower.count(keyword_lower)
                if count > 0:
                    matches.append(keyword)
                    total_score += count * len(keyword)
            
            if total_score > 0:
                sentences = self._split_sentences(text)
                matched_sentences = self._rank_sentences(sentences, matches, limit=5)
                
                scored_chunks.append({
                    'chunk_id': chunk_id,
                    'score': total_score,
                    'matched_sentences': matched_sentences,
                    'keywords_found': matches
                })
        
        scored_chunks.sort(key=lambda x: x['score'], reverse=True)
        top_chunks = scored_chunks[:top_k]
        
        if not top_chunks:
            tool_result = f"No results found for keywords: {keywords}"
            tool_log = {"retrieved_tokens": 0, "chunks_found": 0}
            return tool_result, tool_log
        
        result_parts = []
        for item in top_chunks:
            kw_info = f"(matched: {', '.join(item['keywords_found'])})"
            if item['matched_sentences']:
                matched_text = "... " + " ... ".join(item['matched_sentences']) + " ..."
            else:
                matched_text = "(no exact sentence match)"
            result_parts.append(f"Chunk ID: {item['chunk_id']} {kw_info}, Snippets: {matched_text}")
        
        tool_result = "\n\n".join(result_parts)
        
        all_matched_sentences = []
        for item in top_chunks:
            all_matched_sentences.extend(item['matched_sentences'])
        
        if all_matched_sentences:
            sentences_text = "\n".join(all_matched_sentences)
            retrieved_tokens = len(self.tokenizer.encode(sentences_text))
        else:
            retrieved_tokens = 0
        
        context.add_retrieval_log(
            tool_name="keyword_search",
            tokens=retrieved_tokens,
            metadata={
                "keywords": keywords,
                "chunks_found": len(top_chunks),
                "chunk_ids": [c['chunk_id'] for c in top_chunks]
            }
        )
        
        tool_log = {"retrieved_tokens": retrieved_tokens, "chunks_found": len(top_chunks)}
        return tool_result, tool_log

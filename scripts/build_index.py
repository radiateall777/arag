#!/usr/bin/env python3
"""
Build sentence-level embedding index for semantic search.

Usage:
    python scripts/build_index.py \
        --chunks data/chunks.json \
        --output data/index \
        --model sentence-transformers/all-MiniLM-L6-v2
"""

import os
import json
import re
import pickle
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

from tqdm import tqdm

from arag.tools.embedding_loader import load_sentence_transformer

logger = logging.getLogger(__name__)


def split_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    sentences = re.split(r'[.!?\n]+', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]


def load_chunks(chunks_file: str) -> List[Dict[str, Any]]:
    """Load chunks from file."""
    with open(chunks_file, 'r', encoding='utf-8') as f:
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


def build_index(
    chunks_file: str,
    output_dir: str,
    model_name: str,
    device: str = None,
    batch_size: int = 32,
    local_files_only: bool = False,
):
    """Build sentence-level embedding index."""
    # Load chunks
    logger.info("Loading chunks from: %s", chunks_file)
    chunks = load_chunks(chunks_file)
    logger.info("Loaded %s chunks", len(chunks))
    
    # Create chunk lookup
    chunk_lookup = {c['id']: c for c in chunks}
    
    # Extract sentences
    logger.info("Extracting sentences...")
    sentences = []
    sentence_to_chunk = []
    
    for chunk in tqdm(chunks, desc="Processing chunks"):
        chunk_sentences = split_sentences(chunk['text'])
        for sent in chunk_sentences:
            sentences.append(sent)
            sentence_to_chunk.append(chunk['id'])
    
    logger.info("Total sentences: %s", len(sentences))
    
    # Load model
    if local_files_only:
        logger.info("仅使用本地 HF 缓存加载模型（不访问 Hub）")
    logger.info("Loading model: %s", model_name)
    model = load_sentence_transformer(
        model_name, device=device, local_files_only=local_files_only
    )
    logger.info("Model loaded. Embedding dimension: %s", model.get_sentence_embedding_dimension())
    
    # Encode sentences
    logger.info("Encoding sentences...")
    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    
    # Save index
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    index_file = output_path / "sentence_index.pkl"
    index_data = {
        'sentences': sentences,
        'embeddings': embeddings,
        'sentence_to_chunk': sentence_to_chunk,
        'chunks': chunk_lookup,
        'model_name': model_name
    }
    
    logger.info("Saving index to: %s", index_file)
    with open(index_file, 'wb') as f:
        pickle.dump(index_data, f)
    
    logger.info("Index built successfully!")
    logger.info("  - Chunks: %s", len(chunks))
    logger.info("  - Sentences: %s", len(sentences))
    logger.info("  - Embedding dim: %s", embeddings.shape[1])


def main():
    parser = argparse.ArgumentParser(description="Build semantic search index")
    parser.add_argument("--chunks", "-c", required=True, help="Path to chunks.json")
    parser.add_argument("--output", "-o", required=True, help="Output directory for index")
    parser.add_argument("--model", "-m", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Embedding model name or path")
    parser.add_argument("--device", "-d", default=None, help="Device (cuda:0, cpu, etc.)")
    parser.add_argument("--batch-size", "-b", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地 Hugging Face 缓存，不访问 Hub（模型须已下载）",
    )
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    build_index(
        chunks_file=args.chunks,
        output_dir=args.output,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )


if __name__ == "__main__":
    main()

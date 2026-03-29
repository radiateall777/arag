#!/usr/bin/env python3
"""
Batch Runner for ARAG - Supports concurrent execution and checkpoint resume.

Usage:
    python scripts/batch_runner.py \
        --config configs/example.yaml \
        --questions data/novel/questions.json \
        --output results/ \
        --limit 50
"""

import os
import json
import argparse
import logging
from pathlib import Path
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

from tqdm import tqdm
from arag import LLMClient, BaseAgent, ToolRegistry, Config
from arag.tools.keyword_search import KeywordSearchTool
from arag.tools.semantic_search import SemanticSearchTool
from arag.tools.read_chunk import ReadChunkTool

logger = logging.getLogger(__name__)

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


class BatchRunner:
    """Batch runner with concurrent execution and checkpoint resume."""
    
    def __init__(
        self,
        config: Config,
        questions_file: str,
        output_dir: str,
        limit: int = None,
        num_workers: int = 10,
        verbose: bool = False
    ):
        self.config = config
        self.questions_file = Path(questions_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.limit = limit
        self.num_workers = num_workers
        self.verbose = verbose
        
        self.predictions_file = self.output_dir / "predictions.jsonl"
        self.write_lock = Lock()
        
        self.questions = self._load_questions()
        
        # We defer initialization of shared tools until we have an LLM client
        self._shared_tools = None
        
        # Load system prompt once
        prompt_file = Path(__file__).parent.parent / "src/arag/agent/prompts/default.txt"
        if prompt_file.exists():
            self._system_prompt = prompt_file.read_text()
        else:
            self._system_prompt = "You are a helpful assistant."
    
    def _init_shared_tools(self, client: LLMClient) -> ToolRegistry:
        """Initialize shared tools (embedding model loaded only once)."""
        data_config = self.config.get('data', {})
        chunks_file = data_config.get('chunks_file', 'data/chunks.json')
        index_dir = data_config.get('index_dir', 'data/index')
        
        tools = ToolRegistry()
        tools.register(KeywordSearchTool(chunks_file=chunks_file))
        
        # We need an embedding model for both SemanticSearch and the new ReadChunk MMR pipeline
        embedding_model = None
        
        # Add semantic search if index exists
        index_file = Path(index_dir) / "sentence_index.pkl"
        if index_file.exists():
            embedding_config = self.config.get('embedding', {})
            logger.info(
                "Loading embedding model: %s",
                embedding_config.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
            )
            semantic_search = SemanticSearchTool(
                chunks_file=chunks_file,
                index_dir=index_dir,
                model_name=embedding_config.get('model', 'sentence-transformers/all-MiniLM-L6-v2'),
                device=embedding_config.get('device')
            )
            tools.register(semantic_search)
            embedding_model = semantic_search.embedding_model
            logger.info("Embedding model loaded successfully!")
        else:
            logger.warning("Index not found at %s, semantic search disabled", index_file)
            # If no semantic search but we still need embedding for ReadChunk MMR
            try:
                from sentence_transformers import SentenceTransformer
                embedding_config = self.config.get('embedding', {})
                logger.info(
                    "Loading embedding model for ReadChunk MMR: %s",
                    embedding_config.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
                )
                embedding_model = SentenceTransformer(
                    embedding_config.get('model', 'sentence-transformers/all-MiniLM-L6-v2'),
                    device=embedding_config.get('device')
                )
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed, ReadChunk MMR won't work properly"
                )
        
        tools.register(ReadChunkTool(
            chunks_file=chunks_file,
            llm_client=client,
            embedding_model=embedding_model
        ))
        
        return tools
        
    
    def _load_questions(self) -> List[Dict[str, Any]]:
        """Load questions from file."""
        with open(self.questions_file, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        
        if self.limit:
            questions = questions[:self.limit]
        
        return questions
    
    def _load_completed_qids(self) -> set:
        """Load completed question IDs for checkpoint resume."""
        completed_qids = set()
        
        if not self.predictions_file.exists():
            return completed_qids
        
        try:
            with open(self.predictions_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        if 'question' in data and 'pred_answer' in data:
                            qid = data.get('qid') or data.get('id')
                            if qid is not None:
                                completed_qids.add(qid)
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.warning("Error loading completed data: %s", e)
        
        return completed_qids
    
    def _append_prediction(self, prediction: Dict[str, Any]):
        """Append prediction to file (thread-safe)."""
        with self.write_lock:
            with open(self.predictions_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(prediction, ensure_ascii=False) + '\n')
    
    def _create_agent(self) -> BaseAgent:
        """Create agent instance with shared tools."""
        llm_config = self.config.get('llm', {})
        
        client = LLMClient(
            model=llm_config.get('model') or os.getenv('ARAG_MODEL', 'gpt-4o-mini'),
            api_key=llm_config.get('api_key') or os.getenv('ARAG_API_KEY'),
            base_url=llm_config.get('base_url') or os.getenv('ARAG_BASE_URL', 'https://api.openai.com/v1'),
            reasoning_effort=llm_config.get('reasoning_effort')
        )
        
        agent_config = self.config.get('agent', {})
        
        if self._shared_tools is None:
            self._shared_tools = self._init_shared_tools(client)
        
        return BaseAgent(
            llm_client=client,
            tools=self._shared_tools,  # Use shared tools
            system_prompt=self._system_prompt,
            max_loops=agent_config.get('max_loops', 10),
            max_token_budget=agent_config.get('max_token_budget', 128000),
            verbose=self.verbose
        )
    
    def _process_one(self, item: Dict[str, Any], agent: BaseAgent) -> Dict[str, Any]:
        """Process one question."""
        qid = item.get('qid') or item.get('id')
        question = item.get('question', '')
        gold_answer = item.get('answer', item.get('gold_answer', ''))
        
        try:
            result = agent.run(question)
            
            return {
                'qid': qid,
                'question': question,
                'trajectory': result['trajectory'],
                'gold_answer': gold_answer,
                'pred_answer': result['answer'],
                'total_cost': result['total_cost'],
                'loops': result['loops'],
                'total_retrieved_tokens': result.get('total_retrieved_tokens', 0),
                'retrieval_logs': result.get('retrieval_logs', []),
                'chunks_read_count': result.get('chunks_read_count', 0),
                'chunks_read_ids': result.get('chunks_read_ids', [])
            }
        except Exception as e:
            return {
                'qid': qid,
                'question': question,
                'trajectory': [],
                'gold_answer': gold_answer,
                'pred_answer': f"Error: {str(e)}",
                'total_cost': 0,
                'loops': 0,
                'total_retrieved_tokens': 0,
                'retrieval_logs': [],
                'chunks_read_count': 0,
                'chunks_read_ids': [],
                'error': str(e)
            }
    
    def run(self):
        """Run batch processing."""
        completed_qids = self._load_completed_qids()
        
        # Filter pending questions
        pending = [q for q in self.questions 
                   if (q.get('qid') or q.get('id')) not in completed_qids]
        
        logger.info("Total questions: %s", len(self.questions))
        logger.info("Completed: %s", len(completed_qids))
        logger.info("Pending: %s", len(pending))
        
        if not pending:
            logger.info("All questions completed!")
            return
        
        logger.info("Starting with %s workers...", self.num_workers)
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {}
            
            for item in pending:
                agent = self._create_agent()
                future = executor.submit(self._process_one, item, agent)
                futures[future] = item.get('qid') or item.get('id')
            
            with tqdm(total=len(pending), desc="Processing") as pbar:
                for future in as_completed(futures):
                    qid = futures[future]
                    try:
                        result = future.result()
                        self._append_prediction(result)
                    except Exception as e:
                        logger.exception("Error processing %s", qid)
                    pbar.update(1)
        
        logger.info("Results saved to: %s", self.predictions_file)


def main():
    parser = argparse.ArgumentParser(description="ARAG Batch Runner")
    parser.add_argument("--config", "-c", required=True, help="Config file path")
    parser.add_argument("--questions", "-q", required=True, help="Questions file path")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of questions")
    parser.add_argument("--workers", "-w", type=int, default=10, help="Number of workers")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=_LOG_FORMAT,
        datefmt=_LOG_DATEFMT,
    )
    
    config = Config.from_yaml(args.config)
    
    runner = BatchRunner(
        config=config,
        questions_file=args.questions,
        output_dir=args.output,
        limit=args.limit,
        num_workers=args.workers,
        verbose=args.verbose,
    )
    
    runner.run()


if __name__ == "__main__":
    main()

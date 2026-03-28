"""ARAG - Agentic Retrieval-Augmented Generation Framework."""

__version__ = "0.1.0"

from arag.core.config import Config
from arag.core.context import AgentContext
from arag.core.coverage import CoverageScorer, CoverageState
from arag.core.decomposer import SubqueryDecomposer
from arag.core.llm import LLMClient
from arag.agent.base import BaseAgent
from arag.tools.base import BaseTool
from arag.tools.registry import ToolRegistry

__all__ = [
    "Config",
    "AgentContext",
    "CoverageScorer",
    "CoverageState",
    "SubqueryDecomposer",
    "LLMClient",
    "BaseAgent",
    "BaseTool",
    "ToolRegistry",
    "__version__",
]

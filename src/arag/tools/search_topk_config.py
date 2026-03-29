"""检索 top_k 默认值与上限（环境变量，semantic_search / keyword_search 共用）。"""

import os
from typing import Optional, Tuple


def search_top_k_limits() -> Tuple[int, int]:
    """返回 (default, max)，均 >= 1，且 default <= max。"""
    default = max(1, int(os.getenv("ARAG_SEARCH_TOP_K_DEFAULT", "10")))
    max_k = max(1, int(os.getenv("ARAG_SEARCH_TOP_K_MAX", "30")))
    if default > max_k:
        default = max_k
    return default, max_k


def resolve_top_k(requested: Optional[int]) -> int:
    """模型传入的 top_k 与 env 默认/上限合并。"""
    d, m = search_top_k_limits()
    if requested is None:
        return d
    try:
        k = int(requested)
    except (TypeError, ValueError):
        return d
    return max(1, min(k, m))

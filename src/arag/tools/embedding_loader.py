"""SentenceTransformer 加载：可选仅本地缓存，避免每次连 Hugging Face Hub 做元数据检查。"""

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


def load_sentence_transformer(
    model_name: str,
    device: Optional[str] = None,
    *,
    local_files_only: bool = False,
) -> Any:
    """
    加载 SentenceTransformer。

    local_files_only=True 时传 local_files_only=True；若库版本过旧不支持该参数，
    则临时设置 HF_HUB_OFFLINE=1 再加载（仅用本地缓存）。
    """
    from sentence_transformers import SentenceTransformer

    if not local_files_only:
        if device is not None:
            return SentenceTransformer(model_name, device=device)
        return SentenceTransformer(model_name)

    try:
        if device is not None:
            return SentenceTransformer(model_name, device=device, local_files_only=True)
        return SentenceTransformer(model_name, local_files_only=True)
    except TypeError as e:
        if "local_files_only" not in str(e):
            raise
        logger.warning(
            "sentence-transformers 不支持 local_files_only，改用 HF_HUB_OFFLINE=1 仅读缓存"
        )
        previous = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            if device is not None:
                return SentenceTransformer(model_name, device=device)
            return SentenceTransformer(model_name)
        finally:
            if previous is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = previous


def embedding_local_files_only_from_config(embedding_config: dict) -> bool:
    """从 embedding 配置与环境变量解析是否仅本地。"""
    v = embedding_config.get("local_files_only")
    if v is True:
        return True
    if v is False:
        return False
    return os.getenv("ARAG_EMBEDDING_LOCAL_FILES_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

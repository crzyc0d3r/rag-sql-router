"""OpenRouter LLM and HuggingFace embedding factories for LlamaIndex (real mode).

The default model is a tool-calling capable Qwen3 model served by OpenRouter
(``qwen/qwen3-coder``). Override it with ``OPENROUTER_MODEL`` or the ``model``
argument; any OpenRouter model that supports function calling works.
"""

from __future__ import annotations

import os
from typing import Any

from . import require
from ..config import DEFAULT_OPENROUTER_MODEL

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


def create_openrouter_llm(
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    context_window: int = 32768,
    **kwargs: Any,
):
    """Return a LlamaIndex ``OpenRouter`` LLM configured for tool calling."""
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set; export it or add it to .env (see .env.example)")
    model = model or os.environ.get("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL
    openrouter = require("llama_index.llms.openrouter", "llama-index-llms-openrouter", __name__)
    return openrouter.OpenRouter(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        context_window=context_window,
        is_chat_model=True,
        is_function_calling_model=True,
        **kwargs,
    )


def create_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Return the HuggingFace embedding model used for the Milvus index (dim 384)."""
    hf = require("llama_index.embeddings.huggingface", "llama-index-embeddings-huggingface", __name__)
    return hf.HuggingFaceEmbedding(model_name=model_name)


def configure_llamaindex_settings(llm=None, embed_model=None, **llm_kwargs: Any):
    """Set LlamaIndex global ``Settings.llm`` / ``Settings.embed_model`` and return them."""
    core = require("llama_index.core", "llama-index", __name__)
    llm = llm or create_openrouter_llm(**llm_kwargs)
    embed_model = embed_model or create_embedding_model()
    core.Settings.llm = llm
    core.Settings.embed_model = embed_model
    return llm, embed_model

"""
src/chunkers/_tokenizer.py
────────────────────────────────────────────────────────────────
Shared token counting for all chunkers.

Uses tiktoken when available (exact counts for OpenAI models) and
falls back to whitespace "tokens" when tiktoken or its vocabulary
download is unavailable (e.g. offline CI).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

logger = logging.getLogger(__name__)

_FALLBACK_ENCODING = "cl100k_base"


@dataclass(frozen=True)
class Tokenizer:
    encode: Callable[[str], list[Any]]
    decode: Callable[[list[Any]], str]
    exact: bool  # False when using the word-count fallback

    def count(self, text: str) -> int:
        return len(self.encode(text))


@lru_cache(maxsize=None)
def get_tokenizer(model: str) -> Tokenizer:
    """Return a (cached) tokenizer for *model*."""
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            # Unknown model name: use the encoding of current OpenAI models.
            enc = tiktoken.get_encoding(_FALLBACK_ENCODING)

        # disallowed_special=() treats strings like "<|endoftext|>" as plain
        # text. tiktoken's default raises ValueError on them, which would crash
        # ingestion of any document that merely mentions such a token.
        return Tokenizer(
            encode=lambda text: enc.encode(text, disallowed_special=()),
            decode=enc.decode,
            exact=True,
        )
    except Exception as exc:  # ImportError, or vocab download failure offline
        logger.warning(
            "tiktoken unavailable (%s); falling back to approximate word-based token counts",
            exc,
        )
        return Tokenizer(encode=str.split, decode=" ".join, exact=False)

"""Token counting using the BAAI/bge-base-en-v1.5 embedding tokenizer."""

from functools import lru_cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"


@lru_cache(maxsize=1)
def get_tokenizer() -> PreTrainedTokenizerBase:
    """Load and cache the embedding model tokenizer."""
    return AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)


def count_tokens(text: str) -> int:
    """Count tokens using the embedding model tokenizer."""
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=False))

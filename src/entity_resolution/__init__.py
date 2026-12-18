from ._version import __version__
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    Adjudication,
    OpenRouterAPIError,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterError,
    OpenRouterResponseError,
)
from .models import Mention
from .resolver import (
    UnionFind,
    adjudicate_pair,
    llm_adjudicate,
    resolve_mentions,
    retrieve_candidates,
)

__all__ = [
    "Adjudication",
    "DEFAULT_BASE_URL",
    "DEFAULT_CHAT_MODEL",
    "DEFAULT_EMBED_MODEL",
    "Mention",
    "OpenRouterAPIError",
    "OpenRouterClient",
    "OpenRouterConfigError",
    "OpenRouterError",
    "OpenRouterResponseError",
    "UnionFind",
    "__version__",
    "adjudicate_pair",
    "llm_adjudicate",
    "resolve_mentions",
    "retrieve_candidates",
]

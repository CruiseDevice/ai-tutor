"""Lists the chat models each of a user's saved provider keys can access."""

import asyncio
import hashlib
import logging
import time
from typing import Dict, List, Tuple

from ..models.user import User
from .llm.llm_factory import get_client
from .llm.provider import Provider

logger = logging.getLogger(__name__)

# A provider's model list is reused for this long before being fetched again.
LIST_CACHE_TTL_SECONDS = 600

# The SDK default is several minutes, which would hold the model picker open
# when a provider is unreachable.
LIST_TIMEOUT_SECONDS = 10

# OpenAI's catalog also lists embedding, image, audio and legacy models that
# cannot answer a chat request.
OPENAI_NON_CHAT_MARKERS = (
    "embedding", "whisper", "tts", "dall-e", "image", "moderation",
    "transcribe", "realtime", "audio", "davinci", "babbage", "ft:",
    "sora", "computer-use",
)


def _is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(marker in lowered for marker in OPENAI_NON_CHAT_MARKERS)


class ModelCatalogService:
    """Builds the model picker's contents from the user's saved provider keys."""

    def __init__(self):
        # (provider, key fingerprint) -> (expires_at, model ids). Only successful
        # lookups are cached, so a replaced key takes effect immediately.
        self._cache: Dict[Tuple[str, str], Tuple[float, List[str]]] = {}

    async def list_models_for_user(self, user: User) -> Dict[str, object]:
        """Return the models reachable with the user's keys, grouped by provider.

        A provider whose list cannot be fetched is reported in `errors` by code
        ("invalid_key" or "unavailable") instead of failing the whole list.
        """
        models = []
        errors = {}
        for provider in Provider:
            api_key = user.get_decrypted_key(provider.value)
            if not api_key:
                continue
            try:
                model_ids = await self._list_models(provider, api_key)
            except Exception as e:
                status = getattr(e, "status_code", None)
                # SDK error text can echo key fragments, so only the class is logged.
                logger.warning(
                    "Could not list models for %s: %s (status %s)",
                    provider.value, type(e).__name__, status,
                )
                errors[provider.value] = "invalid_key" if status in (401, 403) else "unavailable"
                continue
            models.extend({"id": model_id, "provider": provider.value} for model_id in model_ids)
        return {"models": models, "errors": errors}

    async def _list_models(self, provider: Provider, api_key: str) -> List[str]:
        cache_key = (provider.value, hashlib.sha256(api_key.encode()).hexdigest())
        cached = self._cache.get(cache_key)
        if cached and cached[0] > time.monotonic():
            return cached[1]

        client = get_client(provider, api_key)
        page = await asyncio.wait_for(client.models.list(), timeout=LIST_TIMEOUT_SECONDS)
        found = [model async for model in page]
        # Providers do not return a stable order; newest first is the most useful default.
        found.sort(key=lambda model: getattr(model, "created", 0) or 0, reverse=True)
        model_ids = [
            model.id for model in found
            if provider is not Provider.OPENAI or _is_chat_model(model.id)
        ]

        now = time.monotonic()
        self._cache = {key: value for key, value in self._cache.items() if value[0] > now}
        self._cache[cache_key] = (now + LIST_CACHE_TTL_SECONDS, model_ids)
        return model_ids


_model_catalog_service: ModelCatalogService | None = None


def get_model_catalog_service() -> ModelCatalogService:
    """Get or create the shared service, so its list cache spans requests."""
    global _model_catalog_service
    if _model_catalog_service is None:
        _model_catalog_service = ModelCatalogService()
    return _model_catalog_service

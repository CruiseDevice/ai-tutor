"""Tests for the model list built from a user's saved provider keys."""
import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.schemas.chat import MessageCreate
from app.services import model_catalog
from app.services.chat_service import ChatService
from app.services.llm.provider import Provider, resolve_provider


class FakeUser:
    def __init__(self, keys):
        self._keys = keys

    def get_decrypted_key(self, provider):
        return self._keys.get(provider)


class FakePage:
    def __init__(self, items):
        self._items = items

    def __aiter__(self):
        async def iterate():
            for item in self._items:
                yield item

        return iterate()


class FakeSDKError(Exception):
    def __init__(self, status_code=None):
        super().__init__("provider error")
        self.status_code = status_code


def model(created, model_id):
    return SimpleNamespace(id=model_id, created=created)


def install_clients(monkeypatch, pages, errors=None):
    """Serve fake SDK clients and return the (provider, key) pairs they were built with."""
    used_keys = []

    def fake_get_client(provider, api_key, base_url=None):
        used_keys.append((provider, api_key))
        error = (errors or {}).get(provider)

        async def list_models():
            if error is not None:
                raise error
            return FakePage(pages[provider])

        return SimpleNamespace(models=SimpleNamespace(list=list_models))

    monkeypatch.setattr(model_catalog, "get_client", fake_get_client)
    return used_keys


@pytest.mark.asyncio
async def test_no_saved_keys_means_no_models():
    result = await model_catalog.ModelCatalogService().list_models_for_user(FakeUser({}))

    assert result == {"models": [], "errors": {}}


@pytest.mark.asyncio
async def test_lists_models_only_for_providers_with_a_saved_key(monkeypatch):
    used_keys = install_clients(monkeypatch, {Provider.OLLAMA: [model(1, "kimi-k2.7-code")]})

    result = await model_catalog.ModelCatalogService().list_models_for_user(
        FakeUser({"ollama": "ollama-key"})
    )

    assert result == {"models": [{"id": "kimi-k2.7-code", "provider": "ollama"}], "errors": {}}
    assert used_keys == [(Provider.OLLAMA, "ollama-key")]


@pytest.mark.asyncio
async def test_newest_models_come_first(monkeypatch):
    install_clients(
        monkeypatch,
        {Provider.ANTHROPIC: [model(10, "claude-a"), model(30, "claude-c"), model(20, "claude-b")]},
    )

    result = await model_catalog.ModelCatalogService().list_models_for_user(
        FakeUser({"anthropic": "anthropic-key"})
    )

    assert [m["id"] for m in result["models"]] == ["claude-c", "claude-b", "claude-a"]


@pytest.mark.asyncio
async def test_openai_list_skips_models_that_cannot_chat(monkeypatch):
    install_clients(
        monkeypatch,
        {Provider.OPENAI: [
            model(3, "gpt-5.1"),
            model(2, "text-embedding-3-small"),
            model(1, "gpt-4o-audio-preview"),
            model(0, "gpt-4o-mini"),
        ]},
    )

    result = await model_catalog.ModelCatalogService().list_models_for_user(
        FakeUser({"openai": "openai-key"})
    )

    assert [m["id"] for m in result["models"]] == ["gpt-5.1", "gpt-4o-mini"]


@pytest.mark.asyncio
async def test_rejected_key_is_reported_without_hiding_other_providers(monkeypatch):
    install_clients(
        monkeypatch,
        {Provider.ANTHROPIC: [model(1, "claude-sonnet-5")]},
        errors={Provider.OPENAI: FakeSDKError(status_code=401)},
    )

    result = await model_catalog.ModelCatalogService().list_models_for_user(
        FakeUser({"openai": "bad", "anthropic": "good"})
    )

    assert result["errors"] == {"openai": "invalid_key"}
    assert [m["provider"] for m in result["models"]] == ["anthropic"]


@pytest.mark.asyncio
async def test_unreachable_provider_is_reported_as_unavailable(monkeypatch):
    install_clients(monkeypatch, {}, errors={Provider.OPENAI: TimeoutError()})

    result = await model_catalog.ModelCatalogService().list_models_for_user(
        FakeUser({"openai": "openai-key"})
    )

    assert result == {"models": [], "errors": {"openai": "unavailable"}}


@pytest.mark.asyncio
async def test_list_is_reused_for_the_same_key_until_it_expires(monkeypatch):
    used_keys = install_clients(monkeypatch, {Provider.OPENAI: [model(1, "gpt-5.1")]})
    service = model_catalog.ModelCatalogService()
    user = FakeUser({"openai": "first-key"})

    await service.list_models_for_user(user)
    await service.list_models_for_user(user)
    assert [key for _, key in used_keys] == ["first-key"]

    await service.list_models_for_user(FakeUser({"openai": "second-key"}))
    assert [key for _, key in used_keys] == ["first-key", "second-key"]

    # Expire what is cached; the provider must then be asked again.
    now = time.monotonic()
    service._cache = {key: (now - 1, ids) for key, (_, ids) in service._cache.items()}
    await service.list_models_for_user(user)
    assert [key for _, key in used_keys] == ["first-key", "second-key", "first-key"]


def test_provider_hint_routes_model_ids_missing_from_the_catalog():
    """Ollama Cloud lists ids without the ":cloud" suffix the built-in catalog uses."""
    assert resolve_provider("glm-5.2") is Provider.OPENAI
    assert resolve_provider("glm-5.2", "ollama") is Provider.OLLAMA
    assert ChatService()._resolve_provider_for_model("glm-5.2", "ollama") is Provider.OLLAMA


def test_chat_request_accepts_only_known_providers():
    request = MessageCreate(conversation_id="c", document_id="d", content="hi", provider="ollama")
    assert request.provider == "ollama"

    with pytest.raises(ValidationError):
        MessageCreate(conversation_id="c", document_id="d", content="hi", provider="groq")

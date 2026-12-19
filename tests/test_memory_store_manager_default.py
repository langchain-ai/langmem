"""Regression tests for MemoryStoreManager's "default" memory fallback.

`create_memory_store_manager(..., default=...)` documents that the initial memory
lives under the "default" key of the configured namespace, and `MemoryStoreManager.get`
/ `aget` document that they return the item or `None` if it is not found. Both getters
synthesize the configured default when the key has not been persisted yet.
"""

import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.store.memory import InMemoryStore

from langmem import create_memory_store_manager


def _manager(**kwargs):
    return create_memory_store_manager(
        FakeListChatModel(responses=[]),
        namespace=("memories", "user-1"),
        store=InMemoryStore(),
        **kwargs,
    )


def test_get_returns_configured_default():
    manager = _manager(default="Prefers concise replies")

    item = manager.get("default")

    assert item is not None
    assert item.key == "default"
    assert item.value.content == "Prefers concise replies"


def test_aget_returns_configured_default():
    manager = _manager(default="Prefers concise replies")

    item = asyncio.run(manager.aget("default"))

    assert item is not None
    assert item.key == "default"
    assert item.value.content == "Prefers concise replies"


def test_get_missing_default_without_default_factory_returns_none():
    manager = _manager()

    assert manager.get("default") is None


def test_aget_missing_default_without_default_factory_returns_none():
    manager = _manager()

    assert asyncio.run(manager.aget("default")) is None

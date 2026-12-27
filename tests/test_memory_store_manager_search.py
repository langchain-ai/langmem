"""Regression tests for MemoryStoreManager default-fallback on search (issue #245).

The configured ``default``/``default_factory`` value must only be returned when
the namespace is genuinely empty. Later pages, filtered searches, and query
misses must not re-materialize the factory default, which used to make
pagination loops over memories fail to terminate and could return stale data
next to an updated stored "default" memory.
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.store.memory import InMemoryStore

from langmem import create_memory_store_manager


def _manager(store):
    return create_memory_store_manager(
        FakeListChatModel(responses=[]),
        default="User age: unknown",
        namespace=("memories", "u1"),
        store=store,
    )


def _seeded_store():
    store = InMemoryStore()
    store.put(
        ("memories", "u1"), "default", {"content": "User age: 42", "kind": "Person"}
    )
    store.put(("memories", "u1"), "m1", {"content": "Alice", "kind": "Person"})
    return store


class _VectorMissStore(InMemoryStore):
    """InMemoryStore whose semantic query always misses.

    Mimics a vector store that has not indexed the stored memories yet, so a
    query returns nothing even though the namespace is not empty.
    """

    def search(
        self,
        namespace_prefix,
        /,
        *,
        query=None,
        filter=None,
        limit=100,
        offset=0,
        refresh_ttl=None,
    ):
        if query is not None:
            return []
        return super().search(
            namespace_prefix,
            query=None,
            filter=filter,
            limit=limit,
            offset=offset,
            refresh_ttl=refresh_ttl,
        )

    async def asearch(
        self,
        namespace_prefix,
        /,
        *,
        query=None,
        filter=None,
        limit=100,
        offset=0,
        refresh_ttl=None,
    ):
        if query is not None:
            return []
        return await super().asearch(
            namespace_prefix,
            query=None,
            filter=filter,
            limit=limit,
            offset=offset,
            refresh_ttl=refresh_ttl,
        )


def _vector_miss_store():
    store = _VectorMissStore()
    store.put(("memories", "u1"), "m1", {"content": "Alice", "kind": "Person"})
    return store


def test_search_default_not_returned_on_later_pages():
    manager = _manager(_seeded_store())
    page1 = manager.search(limit=10, offset=0)
    assert [it.value["content"] for it in page1] == ["User age: 42", "Alice"]
    # A page beyond the last item must be empty, not a re-materialized default.
    assert manager.search(limit=10, offset=10) == []
    # A filter that matches nothing must not resurrect the default either.
    assert manager.search(limit=10, filter={"kind": "Other"}) == []
    # Pagination over the namespace must terminate after a single page.
    offset, pages = 0, 0
    while pages < 5:
        page = manager.search(limit=10, offset=offset)
        if not page:
            break
        pages += 1
        offset += 10
    assert pages == 1


@pytest.mark.anyio
async def test_asearch_default_not_returned_on_later_pages():
    manager = _manager(_seeded_store())
    page1 = await manager.asearch(limit=10, offset=0)
    assert [it.value["content"] for it in page1] == ["User age: 42", "Alice"]
    assert await manager.asearch(limit=10, offset=10) == []
    assert await manager.asearch(limit=10, filter={"kind": "Other"}) == []


def test_search_query_miss_does_not_fabricate_default():
    # The namespace is not empty, but the (unindexed) semantic query misses it.
    manager = _manager(_vector_miss_store())
    assert manager.search(query="alice", limit=10) == []


@pytest.mark.anyio
async def test_asearch_query_miss_does_not_fabricate_default():
    manager = _manager(_vector_miss_store())
    assert await manager.asearch(query="alice", limit=10) == []


def test_search_still_returns_factory_default_for_empty_namespace():
    # Existing behavior must be preserved: an empty namespace gets the default.
    manager = _manager(InMemoryStore())
    results = manager.search(limit=10)
    assert len(results) == 1
    assert results[0].key == "default"
    assert results[0].value.content == "User age: unknown"


@pytest.mark.anyio
async def test_asearch_still_returns_factory_default_for_empty_namespace():
    manager = _manager(InMemoryStore())
    results = await manager.asearch(limit=10)
    assert len(results) == 1
    assert results[0].key == "default"
    assert results[0].value.content == "User age: unknown"


def test_search_limit_zero_does_not_return_default():
    manager = _manager(InMemoryStore())
    assert manager.search(limit=0) == []

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from langmem.knowledge.extraction import ExtractedMemory, MemoryStoreManager


class UserProfile(BaseModel):
    name: str = ""
    role: str = ""
    location: str = ""


class Fact(BaseModel):
    topic: str
    value: str


def _make_manager(
    store: InMemoryStore,
    *,
    schemas: list[type[BaseModel]],
    namespace: tuple[str, ...],
    extract_fn,
) -> MemoryStoreManager:
    mgr = MemoryStoreManager(
        GenericFakeChatModel(messages=iter([])),
        schemas=schemas,
        namespace=namespace,
        store=store,
    )
    mgr.memory_manager = RunnableLambda(extract_fn)
    return mgr


def test_concurrent_ainvoke_preserves_orthogonal_updates():
    """Concurrent updates to distinct fields in one namespace must not overwrite each other."""

    async def _run():
        store = InMemoryStore()
        ns = ("memories", "user-1")
        await store.aput(
            ns,
            "default",
            {
                "kind": "UserProfile",
                "content": {"name": "Ada", "role": "", "location": ""},
            },
        )

        async def extract(inp):
            msg = inp["messages"][0]["content"]
            sid, _kind, content = inp["existing"][0]
            updated = dict(content)
            if msg == "set_role":
                await asyncio.sleep(0.05)
                updated["role"] = "engineer"
            elif msg == "set_location":
                await asyncio.sleep(0.01)
                updated["location"] = "Chicago"
            return [ExtractedMemory(id=sid, content=UserProfile(**updated))]

        mgr = _make_manager(
            store, schemas=[UserProfile], namespace=ns, extract_fn=extract
        )
        await asyncio.gather(
            mgr.ainvoke({"messages": [{"role": "user", "content": "set_role"}]}),
            mgr.ainvoke({"messages": [{"role": "user", "content": "set_location"}]}),
        )
        saved = await store.aget(ns, "default")
        assert saved is not None
        assert saved.value["content"] == {
            "name": "Ada",
            "role": "engineer",
            "location": "Chicago",
        }

    asyncio.run(_run())


def test_concurrent_ainvoke_cold_start_avoids_contradictory_duplicates():
    """Concurrent cold-start calls should patch the first insert rather than inserting duplicates."""

    async def _run():
        store = InMemoryStore()
        ns = ("memories", "user-cold")

        async def extract(inp):
            msg = inp["messages"][0]["content"]
            existing = inp["existing"]
            await asyncio.sleep(0.02)
            if existing:
                sid, _kind, _content = existing[0]
                return [ExtractedMemory(id=sid, content=Fact(topic="city", value=msg))]
            return [
                ExtractedMemory(id=f"new-{msg}", content=Fact(topic="city", value=msg))
            ]

        mgr = _make_manager(store, schemas=[Fact], namespace=ns, extract_fn=extract)
        await asyncio.gather(
            mgr.ainvoke({"messages": [{"role": "user", "content": "Boston"}]}),
            mgr.ainvoke({"messages": [{"role": "user", "content": "Austin"}]}),
        )
        items = await store.asearch(ns)
        assert len(items) == 1

    asyncio.run(_run())


def test_concurrent_ainvoke_different_namespaces_run_in_parallel():
    """Locking is scoped per namespace so distinct users do not block each other."""

    async def _run():
        store = InMemoryStore()
        both_entered = asyncio.Event()
        in_flight = 0

        async def extract(inp):
            nonlocal in_flight
            in_flight += 1
            if in_flight >= 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=1.0)
            return []

        mgr = _make_manager(
            store,
            schemas=[Fact],
            namespace=("memories", "{user_id}"),
            extract_fn=extract,
        )
        await asyncio.gather(
            mgr.ainvoke(
                {"messages": [{"role": "user", "content": "a"}]},
                config={"configurable": {"user_id": "u1"}},
            ),
            mgr.ainvoke(
                {"messages": [{"role": "user", "content": "b"}]},
                config={"configurable": {"user_id": "u2"}},
            ),
        )
        assert both_entered.is_set()

    asyncio.run(_run())


def test_concurrent_sync_invoke_preserves_orthogonal_updates():
    """Sync invoke serializes read-modify-write within the same namespace."""
    store = InMemoryStore()
    ns = ("memories", "user-sync")
    store.put(
        ns,
        "default",
        {
            "kind": "UserProfile",
            "content": {"name": "Ada", "role": "", "location": ""},
        },
    )

    def extract(inp):
        msg = inp["messages"][0]["content"]
        sid, _kind, content = inp["existing"][0]
        updated = dict(content)
        if msg == "set_role":
            time.sleep(0.05)
            updated["role"] = "engineer"
        else:
            time.sleep(0.01)
            updated["location"] = "Chicago"
        return [ExtractedMemory(id=sid, content=UserProfile(**updated))]

    mgr = MemoryStoreManager(
        GenericFakeChatModel(messages=iter([])),
        schemas=[UserProfile],
        namespace=ns,
        store=store,
    )
    mgr.memory_manager = RunnableLambda(extract)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            mgr.invoke, {"messages": [{"role": "user", "content": "set_role"}]}
        )
        f2 = pool.submit(
            mgr.invoke, {"messages": [{"role": "user", "content": "set_location"}]}
        )
        f1.result()
        f2.result()

    saved = store.get(ns, "default")
    assert saved is not None
    assert saved.value["content"] == {
        "name": "Ada",
        "role": "engineer",
        "location": "Chicago",
    }

from uuid import UUID

import pytest
from langgraph.store.memory import InMemoryStore

from langmem import create_manage_memory_tool


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("content", [{}, {"content": None}])
async def test_missing_content_does_not_overwrite_memory(use_async, content):
    store = InMemoryStore()
    namespace = ("memories",)
    key = str(UUID(int=1))
    original = {"content": "Keep this"}
    store.put(namespace, key, original)
    tool = create_manage_memory_tool(namespace, store=store)

    async def invoke(args):
        if use_async:
            return await tool.ainvoke(args)
        return tool.invoke(args)

    with pytest.raises(ValueError, match="content"):
        await invoke({"action": "update", "id": key, **content})
    assert store.get(namespace, key).value == original
    with pytest.raises(ValueError, match="content"):
        await invoke({"action": "create", **content})
    assert len(store.search(namespace)) == 1

    await invoke({"action": "delete", "id": key})
    assert store.get(namespace, key) is None

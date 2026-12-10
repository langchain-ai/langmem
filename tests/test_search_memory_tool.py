import json
from datetime import datetime, timezone
from uuid import UUID

import pytest
from langgraph.store.memory import InMemoryStore

from langmem import create_search_memory_tool


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_search_memory_serializes_store_results(use_async):
    store = InMemoryStore()
    namespace = ("memories",)
    memory_id = UUID(int=1)
    store.put(namespace, "1", {"id": memory_id, "text": "café"})
    tool = create_search_memory_tool(namespace, store=store)

    result = (
        await tool.ainvoke({"query": "café"})
        if use_async
        else tool.invoke({"query": "café"})
    )

    (memory,) = json.loads(result)
    assert memory["value"] == {"id": str(memory_id), "text": "café"}
    assert memory["namespace"] == list(namespace)
    assert (
        datetime.fromisoformat(memory["created_at"].replace("Z", "+00:00")).tzinfo
        == timezone.utc
    )

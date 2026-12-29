import json
from datetime import date

import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from langmem import create_manage_memory_tool


class Reminder(BaseModel):
    due: date


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_manage_memory_serializes_models_inside_collections(use_async):
    store = InMemoryStore()
    namespace = ("reminders",)
    tool = create_manage_memory_tool(
        namespace, schema=dict[str, list[Reminder]], store=store
    )
    content = {"pending": [{"due": "2026-04-15"}], "done": []}

    if use_async:
        await tool.ainvoke({"content": content})
    else:
        tool.invoke({"content": content})

    (memory,) = store.search(namespace)
    assert json.loads(json.dumps(memory.value)) == {"content": content}

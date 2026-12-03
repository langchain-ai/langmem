import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from langmem import create_manage_memory_tool


@pytest.mark.anyio
@pytest.mark.parametrize("actions", [["create", "update"], ("create", "update")])
async def test_manage_memory_tool_permitted_actions(actions):
    store = InMemoryStore()
    namespace = ("profiles",)
    tool = create_manage_memory_tool(namespace, actions_permitted=actions, store=store)

    tool.invoke({"action": "create", "content": "tea"})
    (memory,) = store.search(namespace)
    assert memory.value == {"content": "tea"}

    await tool.ainvoke({"action": "update", "id": memory.key, "content": "coffee"})
    assert store.get(namespace, memory.key).value == {"content": "coffee"}

    action = tool.tool_call_schema.model_json_schema()["properties"]["action"]
    assert action["type"] == "string"
    assert action["enum"] == ["create", "update"]
    with pytest.raises(ValidationError):
        tool.invoke({"action": "delete", "id": memory.key})

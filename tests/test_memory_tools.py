from itertools import combinations

import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from langmem import create_manage_memory_tool

ACTIONS = ("create", "update", "delete")
MEMORY_ID = "00000000-0000-4000-8000-000000000001"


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


@pytest.mark.parametrize(
    "permitted",
    [
        group
        for size in range(1, len(ACTIONS) + 1)
        for group in combinations(ACTIONS, size)
    ],
    ids="-".join,
)
@pytest.mark.parametrize("action", ACTIONS)
def test_action_schema_accepts_only_permitted_actions(permitted, action):
    tool = create_manage_memory_tool(("profiles",), actions_permitted=list(permitted))
    schema = tool.tool_call_schema

    if action in permitted:
        assert schema.model_validate({"action": action}).action == action
    else:
        with pytest.raises(ValidationError) as error:
            schema.model_validate({"action": action})
        assert error.value.errors()[0]["loc"] == ("action",)


@pytest.mark.parametrize(
    ("permitted", "inputs", "expected_contents"),
    [
        (["update", "create"], {"content": "coffee"}, ["coffee", "tea"]),
        (["update", "delete"], {"id": MEMORY_ID, "content": "coffee"}, ["coffee"]),
        (["delete", "update"], {"id": MEMORY_ID}, []),
    ],
    ids=["defaults-to-create", "defaults-to-update", "defaults-to-delete"],
)
def test_omitted_action_uses_permitted_default(permitted, inputs, expected_contents):
    namespace = ("profiles",)
    store = InMemoryStore()
    store.put(namespace, MEMORY_ID, {"content": "tea"})
    tool = create_manage_memory_tool(
        namespace, actions_permitted=permitted, store=store
    )

    tool.invoke(inputs)

    assert (
        sorted(item.value["content"] for item in store.search(namespace))
        == expected_contents
    )

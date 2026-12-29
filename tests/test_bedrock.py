"""Exercise the optional AWS integration without sending data to Bedrock."""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from langmem import create_memory_store_manager


class Preference(BaseModel):
    """Remember the user's favorite color."""

    color: str


def test_bedrock_converse_memory_extraction(monkeypatch):
    pytest.importorskip("langchain_aws")
    from botocore.client import BaseClient

    for name in (
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    def converse(client, operation_name, api_params):
        assert operation_name == "Converse"
        assert client.meta.region_name == "us-east-1"
        assert api_params["modelId"] == "us.amazon.nova-lite-v1:0"
        assert "teal" in api_params["messages"][-1]["content"][0]["text"]
        assert api_params["toolConfig"]["tools"][0]["toolSpec"]["name"] == "Preference"
        tool = {
            "toolUseId": "call_1",
            "name": "Preference",
            "input": {"color": "teal"},
        }
        return {
            "output": {
                "message": {"role": "assistant", "content": [{"toolUse": tool}]}
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 33, "outputTokens": 12, "totalTokens": 45},
            "metrics": {"latencyMs": 45},
        }

    monkeypatch.setattr(BaseClient, "_make_api_call", converse)
    store = InMemoryStore()
    manager = create_memory_store_manager(
        "bedrock_converse:us.amazon.nova-lite-v1:0",
        schemas=[Preference],
        store=store,
        namespace=("preferences",),
        query_limit=0,
    )
    message = HumanMessage(content="My favorite color is teal.")
    manager.invoke({"messages": [message], "max_steps": 1})

    (memory,) = store.search(("preferences",))
    assert memory.value == {"kind": "Preference", "content": {"color": "teal"}}

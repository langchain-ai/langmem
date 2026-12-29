import pytest
from langchain_core.runnables import RunnableLambda

from langmem.prompts.stateless import (
    MultipleMemoryInput,
    PromptMemory,
    PromptMemoryMultiple,
    SingleMemoryInput,
)


class JsonSchemaModel:
    """Accept the schema forms supported by ChatBedrockConverse."""

    def with_structured_output(self, schema, *, method):
        assert method == "json_schema"
        assert isinstance(schema, dict)
        assert schema["type"] == "object"
        assert set(schema["required"]) == {"logic", "update_prompt", "new_prompt"}
        assert schema["properties"]["update_prompt"]["type"] == "boolean"
        return RunnableLambda(
            lambda _: {
                "logic": "The user prefers metric units.",
                "update_prompt": True,
                "new_prompt": "Use metric units.",
            }
        )


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_prompt_memory_accepts_dictionary_output(use_async):
    memory = PromptMemory(JsonSchemaModel())
    data: SingleMemoryInput = {
        "messages": [{"role": "user", "content": "Use kilometres."}]
    }
    result = await memory.ainvoke(data) if use_async else memory.invoke(data)
    assert result == "Use metric units."


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_multiple_trajectories_use_json_schema(use_async):
    memory = PromptMemoryMultiple(JsonSchemaModel())
    data: MultipleMemoryInput = {
        "prompt": "Be concise.",
        "trajectories": "User requested kilometres.",
    }
    result = await memory.ainvoke(data) if use_async else memory.invoke(data)
    assert result == "Use metric units."

"""Tests for handling provider refusals (e.g. Anthropic ``stop_reason="refusal"``)."""

from typing import Any, Optional, Sequence

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore

from langmem import (
    create_memory_manager,
    create_memory_store_manager,
    create_prompt_optimizer,
    create_thread_extractor,
)
from langmem.errors import ModelRefusalError

REFUSAL_CATEGORY = "reasoning_extraction"


def _refusal_message() -> AIMessage:
    return AIMessage(
        content="",
        response_metadata={
            "stop_reason": "refusal",
            "stop_details": {
                "type": "refusal",
                "category": REFUSAL_CATEGORY,
                "explanation": "The request appears to ask for internal reasoning.",
            },
        },
    )


class ScriptedChatModel(BaseChatModel):
    """Minimal chat model that replays predefined AIMessages."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def bind_tools(
        self,
        tools: Sequence[Any],
        **kwargs: Any,
    ) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        response = self.responses[index].model_copy(deep=True)
        return ChatResult(generations=[ChatGeneration(message=response)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _tool_message(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        response_metadata={"stop_reason": "tool_use"},
    )


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_memory_manager_skips_refusal_and_keeps_existing(use_async: bool):
    model = ScriptedChatModel(responses=[_refusal_message()])
    manager = create_memory_manager(model)
    existing = [("memory-1", "Memory", {"content": "existing memory"})]

    payload = {
        "messages": [HumanMessage(content="I like tea.")],
        "existing": existing,
    }
    result = await manager.ainvoke(payload) if use_async else manager.invoke(payload)

    assert [(memory.id, memory.content) for memory in result] == [
        ("memory-1", {"content": "existing memory"})
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_memory_manager_refusal_during_patch_keeps_existing(use_async: bool):
    # An invalid extraction triggers trustcall's patch node; a refusal there is
    # the path that used to raise AttributeError: 'ExtractionState' object has
    # no attribute 'tool_call_id'.
    model = ScriptedChatModel(
        responses=[
            _tool_message("Memory", {}, "call-1"),
            _refusal_message(),
        ]
    )
    manager = create_memory_manager(model)
    payload = {
        "messages": [HumanMessage(content="I like tea.")],
        "existing": [("memory-1", "Memory", {"content": "existing memory"})],
    }

    result = await manager.ainvoke(payload) if use_async else manager.invoke(payload)

    assert [(memory.id, memory.content) for memory in result] == [
        ("memory-1", {"content": "existing memory"})
    ]


@pytest.mark.anyio
async def test_memory_store_manager_refusal_does_not_empty_store():
    store = InMemoryStore()
    namespace = ("memories", "user-1")
    store.put(
        namespace,
        "existing",
        {"kind": "Memory", "content": {"content": "keep me"}},
    )
    manager = create_memory_store_manager(
        ScriptedChatModel(responses=[_refusal_message()]),
        namespace=namespace,
        store=store,
    )

    result = await manager.ainvoke({"messages": [HumanMessage(content="I like tea.")]})

    assert result == []
    stored = await store.asearch(namespace)
    assert [item.key for item in stored] == ["existing"]
    assert stored[0].value["content"]["content"] == "keep me"


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_prompt_optimizer_raises_clear_refusal_error(use_async: bool):
    model = ScriptedChatModel(responses=[_refusal_message()])
    optimizer = create_prompt_optimizer(
        model,
        config={"max_reflection_steps": 1, "min_reflection_steps": 1},
    )
    payload = {
        "trajectories": [([HumanMessage(content="hi")], "bad answer")],
        "prompt": "Be helpful.",
    }

    with pytest.raises(ModelRefusalError) as exc_info:
        if use_async:
            await optimizer.ainvoke(payload)
        else:
            optimizer.invoke(payload)

    assert exc_info.value.category == REFUSAL_CATEGORY
    assert "refusal" in str(exc_info.value)
    assert model.calls == 1


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_memory_manager_normal_response_still_extracts(use_async: bool):
    model = ScriptedChatModel(
        responses=[_tool_message("Memory", {"content": "likes tea"}, "call-1")]
    )
    manager = create_memory_manager(model)
    payload = {"messages": [HumanMessage(content="I like tea.")]}

    result = await manager.ainvoke(payload) if use_async else manager.invoke(payload)

    assert len(result) == 1
    assert result[0].content.content == "likes tea"


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_prompt_optimizer_normal_response_is_unchanged(use_async: bool):
    model = ScriptedChatModel(
        responses=[
            _tool_message(
                "recommend",
                {"warrants_adjustment": False},
                "call-1",
            )
        ]
    )
    optimizer = create_prompt_optimizer(
        model,
        config={"max_reflection_steps": 1, "min_reflection_steps": 1},
    )
    payload = {"trajectories": "a session", "prompt": "Be helpful."}

    result = (
        await optimizer.ainvoke(payload) if use_async else optimizer.invoke(payload)
    )

    assert result == "Be helpful."


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
async def test_thread_extractor_raises_clear_refusal_error(use_async: bool):
    extractor = create_thread_extractor(
        ScriptedChatModel(responses=[_refusal_message()])
    )
    payload = {"messages": [HumanMessage(content="hello")]}

    with pytest.raises(ModelRefusalError):
        if use_async:
            await extractor.ainvoke(payload)
        else:
            extractor.invoke(payload)

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from langmem import create_multi_prompt_optimizer


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("kind", ["gradient", "metaprompt"])
async def test_multi_prompt_optimizer_uses_portable_tool_choice(kind, use_async):
    calls = []
    responses = {
        "Classify": {"reasoning": "The answer was too long.", "which": ["style"]},
        "recommend": {"warrants_adjustment": True},
        "OptimizedPromptOutput": {
            "analysis": "Prefer shorter answers.",
            "improved_prompt": "Be concise.",
        },
    }

    class LocalChat(ChatOpenAI):
        # Use ChatOpenAI's real tool binding, stopping before the HTTP request.
        def invoke(self, input, config=None, **kwargs):
            (tool,) = kwargs["tools"]
            name = tool["function"]["name"]
            calls.append((name, kwargs["tool_choice"]))
            return AIMessage(
                content="",
                tool_calls=[{"name": name, "args": responses[name], "id": name}],
            )

        async def ainvoke(self, input, config=None, **kwargs):
            return self.invoke(input, config, **kwargs)

    optimizer = create_multi_prompt_optimizer(
        LocalChat(model="local", api_key="unused"),
        kind=kind,
        config={"max_reflection_steps": 1},
    )
    style = {"name": "style", "prompt": "Write clearly."}
    facts = {"name": "facts", "prompt": "Cite sources."}
    inputs = {"trajectories": "The answer was too long.", "prompts": [style, facts]}

    result = await optimizer.ainvoke(inputs) if use_async else optimizer.invoke(inputs)

    expected = ["Classify", "OptimizedPromptOutput"]
    if kind == "gradient":
        expected.insert(1, "recommend")
    assert calls == [(name, "required") for name in expected]
    assert result == [{"name": "style", "prompt": "Be concise."}, facts]

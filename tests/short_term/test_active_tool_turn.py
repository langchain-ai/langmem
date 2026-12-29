import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langmem.short_term.summarization import SummarizationNode
from tests.short_term.utils import FakeChatModel


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("max_summary_tokens", [1, 2])
async def test_keep_active_tool_turn_when_it_fits(use_async, max_summary_tokens):
    messages = [
        SystemMessage(content="Be concise.", id="system"),
        HumanMessage(content="Hello", id="1"),
        AIMessage(content="Hi", id="2"),
        HumanMessage(content="Where is the train?", id="3"),
        AIMessage(
            content="",
            tool_calls=[{"name": "lookup", "args": {}, "id": "call"}],
            id="4",
        ),
        ToolMessage(content="Platform 7", tool_call_id="call", id="5"),
    ]
    node = SummarizationNode(
        model=FakeChatModel(responses=[AIMessage(content="Summary")]),
        token_counter=len,
        max_tokens=5,
        max_summary_tokens=max_summary_tokens,
        output_messages_key="messages",
    )
    state = {"messages": messages}
    result = await node.ainvoke(state) if use_async else node.invoke(state)

    # After the remove marker, system prompt and summary, three slots remain
    # only when the summary reserves a single token.
    summary = result["context"]["running_summary"]
    if max_summary_tokens == 1:
        assert result["messages"][3:] == messages[3:]
        assert summary.summarized_message_ids == {"1", "2"}
        assert summary.last_summarized_message_id == "2"
    else:
        assert result["messages"][3:] == []
        assert summary.last_summarized_message_id == "5"

from langchain_core.messages import AIMessage, HumanMessage

from langmem.prompts.types import AnnotatedTrajectory
from langmem.utils import format_sessions


def test_format_sessions_string_is_one_session_of_text():
    result = format_sessions("hello")
    assert "\nhello\n" in result
    assert result.count("<session_") == 1


def test_format_sessions_flat_message_list_is_one_session():
    result = format_sessions([HumanMessage(content="hi"), AIMessage(content="yo")])
    assert result.count("<session_") == 1
    assert "hi" in result
    assert "yo" in result
    assert "FEEDBACK" not in result


def test_format_sessions_nested_sessions_keep_every_message():
    result = format_sessions(
        [
            [HumanMessage(content="hi"), AIMessage(content="yo")],
            [
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": "sure"},
            ],
        ]
    )
    assert result.count("<session_") == 2
    for text in ("hi", "yo", "again", "sure"):
        assert text in result
    assert "FEEDBACK" not in result


def test_format_sessions_pairs_keep_feedback():
    result = format_sessions(
        [
            AnnotatedTrajectory(
                messages=[{"role": "user", "content": "hi"}],
                feedback={"score": 0},
            ),
            ([HumanMessage(content="hello")], "too short"),
        ]
    )
    assert result.count("<session_") == 2
    assert "{'score': 0}" in result
    assert "too short" in result

import pytest

from langmem import errors
from langmem.utils import NamespaceTemplate


def test_whole_segment_placeholder_still_resolves():
    ns = NamespaceTemplate(("memories", "{langgraph_user_id}"))
    assert ns({"configurable": {"langgraph_user_id": "alice"}}) == (
        "memories",
        "alice",
    )


def test_prefixed_placeholder_is_templated_per_user():
    ns = NamespaceTemplate(("memories", "user-{langgraph_user_id}"))
    assert ns({"configurable": {"langgraph_user_id": "alice"}}) == (
        "memories",
        "user-alice",
    )
    assert ns({"configurable": {"langgraph_user_id": "bob"}}) == (
        "memories",
        "user-bob",
    )


def test_suffixed_placeholder_is_templated():
    ns = NamespaceTemplate(("memories", "{langgraph_user_id}-notes"))
    assert ns({"configurable": {"langgraph_user_id": "alice"}}) == (
        "memories",
        "alice-notes",
    )


def test_multiple_placeholders_in_one_segment():
    ns = NamespaceTemplate(("{org}-{langgraph_user_id}",))
    assert ns({"configurable": {"org": "acme", "langgraph_user_id": "alice"}}) == (
        "acme-alice",
    )


def test_literal_segments_are_unchanged():
    ns = NamespaceTemplate(("memories", "shared"))
    assert ns({"configurable": {"langgraph_user_id": "alice"}}) == (
        "memories",
        "shared",
    )


def test_missing_inline_key_raises_configuration_error():
    ns = NamespaceTemplate(("memories", "user-{langgraph_user_id}"))
    with pytest.raises(errors.ConfigurationError, match="langgraph_user_id"):
        ns({"configurable": {}})

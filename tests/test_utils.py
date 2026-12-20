import pytest

from langmem import errors
from langmem.utils import (
    NamespaceTemplate,
    _get_key,
    get_prompt_extraction_schema,
    get_var_healer,
)


def test_var_healer_strips_to_optimize_tags_when_no_vars():
    healer = get_var_healer(set())
    assert (
        healer("<TO_OPTIMIZE>Return {json} cleanly.</TO_OPTIMIZE>")
        == "Return {{json}} cleanly."
    )


def test_var_healer_ignores_escaped_double_braces_in_template():
    healer = get_var_healer("Respond as {{json}} for {user}", all_required=True)
    result = healer("<TO_OPTIMIZE>Respond as {{json}} for {user}</TO_OPTIMIZE>")
    assert result == "Respond as {{json}} for {user}"
    # Output must remain a valid Python format string with only `user` as a placeholder
    assert result.format(user="alice") == "Respond as {json} for alice"


def test_var_healer_preserves_escaped_var_alongside_real_var():
    healer = get_var_healer({"user"}, all_required=True)
    result = healer("Literal {{user}} and real {user}")
    assert result == "Literal {{user}} and real {user}"
    assert result.format(user="alice") == "Literal {user} and real alice"


def test_prompt_extraction_schema_ignores_escaped_double_braces():
    schema = get_prompt_extraction_schema("Use {{literal}} with {topic}")
    parsed = schema.model_validate(
        {
            "analysis": "Clarified phrasing.",
            "improved_prompt": "<TO_OPTIMIZE>Explain {topic} as {{literal}}</TO_OPTIMIZE>",
        }
    )
    assert parsed.improved_prompt == "Explain {topic} as {{literal}}"
    assert parsed.improved_prompt.format(topic="RAG") == "Explain RAG as {literal}"


def test_namespace_template_handles_none_configurable():
    ns = NamespaceTemplate(("org", "{user_id}"))
    with pytest.raises(errors.ConfigurationError, match="Missing key"):
        ns({"configurable": None})


@pytest.mark.parametrize("literal", ["{unclosed", "{}", "plain", "unopened}"])
def test_namespace_template_ignores_malformed_or_empty_braces(literal):
    assert _get_key(literal) is None
    ns = NamespaceTemplate(("org", literal))
    assert ns({}) == ("org", literal)

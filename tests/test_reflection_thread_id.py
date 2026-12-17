from unittest.mock import Mock
from uuid import UUID

import pytest

from langmem import ReflectionExecutor


@pytest.mark.parametrize(
    ("config", "kwargs", "expected"),
    [
        ({"configurable": {}}, {}, None),
        ({}, {}, None),
        ({"configurable": {"thread_id": "parent"}}, {}, "parent"),
        ({"configurable": {}}, {"thread_id": UUID(int=1)}, str(UUID(int=1))),
        ({"configurable": {"thread_id": "parent"}}, {"thread_id": None}, None),
        ({"configurable": {"thread_id": "parent"}}, {"thread_id": "child"}, "child"),
    ],
)
def test_remote_reflection_thread_id(config, kwargs, expected):
    client = Mock()
    with ReflectionExecutor(
        "reflect", ("facts",), sync_client=client, client=Mock()
    ) as executor:
        executor.submit({}, config=config, **kwargs).result(timeout=5)
    request = client.runs.create.call_args.kwargs
    assert request["thread_id"] == expected
    assert request["config"]["configurable"]["thread_id"] == expected


def test_local_threadless_submissions_are_independent():
    reflector = Mock(namespace=("facts",))
    executor = ReflectionExecutor(reflector, store=Mock())
    try:
        first = executor.submit({}, config={"configurable": {}}, after_seconds=60)
        second = executor.submit({}, config={"configurable": {}}, after_seconds=60)
        assert not first.cancelled()
        assert not second.cancelled()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

import re
import typing
import uuid

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AnyMessage, BaseMessage
from langchain_core.messages.utils import merge_message_runs
from langchain_core.outputs import LLMResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.utils.config import get_config
from pydantic import BaseModel, Field, TypeAdapter, model_validator

from langmem import errors


class NamespaceTemplate:
    """Utility for templating namespace strings from configuration.

    Takes a namespace template with optional variables in curly braces and
    substitutes values from the RunnableConfig's 'configurable' field.

    !!! example "Examples"
        Basic fixed namespace.
        ```python
        ns = NamespaceTemplate("user_123")
        ns()  # Returns: ('user_123',)
        ```

        Variable namespaceing. This will substitute values from the 'configurable' field
        in the RunnableConfig.

        ```python
        ns = NamespaceTemplate(("org", "{user_id}"))
        ns({"configurable": {"user_id": "alice"}})
        # Returns: ('org', 'alice')
        ```

        If called within a "Runnable" context (e.g., in a langgraph instance),
        the 'configurable' field will be automatically retrieved from the context.

        ```python
        from langgraph.func import entrypoint

        ns = NamespaceTemplate(("org", "{user_id}"))


        @entrypoint()
        def my_agent(messages):
            print(ns({"configurable": {"user_id": "alice"}}))


        my_agent.invoke([])
        # Returns: ('org', 'alice')
        ```
    """

    __slots__ = ("template", "vars")

    def __init__(
        self, template: typing.Union[tuple[str, ...], str, "NamespaceTemplate"]
    ):
        if isinstance(template, NamespaceTemplate):
            self.template = template.template
            self.vars = template.vars
            return

        self.template = template if isinstance(template, tuple) else (template,)
        self.vars = {
            ix: _get_key(ns)
            for ix, ns in enumerate(self.template)
            if _get_key(ns) is not None
        }

    def __call__(self, config: RunnableConfig | None = None):
        try:
            config = config or get_config()
        except RuntimeError:
            config = {}
        if self.vars:
            configurable = config["configurable"] if "configurable" in config else {}
            try:
                return tuple(
                    configurable[self.vars[ix]] if ix in self.vars else ns  # type: ignore
                    for ix, ns in enumerate(self.template)
                )
            except KeyError as e:
                raise errors.ConfigurationError(
                    f"Missing key in 'configurable' field: {e.args[0]}."
                    f" Available keys: {list(configurable.keys())}"
                )
        else:
            return self.template


def _get_key(ns: str):
    return ns.strip(r"{}") if isinstance(ns, str) and ns.startswith("{") else None


class RefusalDetails(typing.NamedTuple):
    """Provider-agnostic refusal metadata."""

    category: str | None
    explanation: str | None


def _get_refusal_details(
    metadata: typing.Mapping[str, typing.Any],
) -> RefusalDetails | None:
    stop_reason = (
        metadata.get("stop_reason")
        or metadata.get("finish_reason")
        or metadata.get("normalized_finish_reason")
    )
    if stop_reason != "refusal":
        return None
    details = metadata.get("stop_details") or {}
    if isinstance(details, typing.Mapping):
        category = details.get("category")
        explanation = details.get("explanation")
    else:
        category = getattr(details, "category", None)
        explanation = getattr(details, "explanation", None)
    return RefusalDetails(category=category, explanation=explanation)


def get_refusal_details(message: typing.Any) -> RefusalDetails | None:
    """Return refusal details when ``message`` reports a model refusal."""
    if not isinstance(message, BaseMessage):
        return None
    return _get_refusal_details(message.response_metadata or {})


def find_refusal(
    outputs: typing.Mapping[str, typing.Any] | None,
) -> RefusalDetails | None:
    """Return the first refusal found in an extractor's output messages."""
    if not isinstance(outputs, typing.Mapping):
        return None
    for message in reversed(outputs.get("messages") or []):
        details = get_refusal_details(message)
        if details is not None:
            return details
    return None


class RefusalCaptureHandler(BaseCallbackHandler):
    """Capture the first refusal reported by a model call.

    Trustcall can discard the original AIMessage while it builds an extraction
    result. Listening to the model callback preserves the refusal metadata even
    when that happens.
    """

    def __init__(self) -> None:
        self.refusal: RefusalDetails | None = None

    def on_llm_end(self, response: LLMResult, **kwargs: typing.Any) -> None:
        if self.refusal is not None:
            return
        for generation_group in response.generations:
            for generation in generation_group:
                details = get_refusal_details(getattr(generation, "message", None))
                if details is not None:
                    self.refusal = details
                    return
        self.refusal = _get_refusal_details(response.llm_output or {})


def _model_refusal_error(
    details: RefusalDetails, operation: str
) -> errors.ModelRefusalError:
    return errors.ModelRefusalError(
        operation=operation,
        category=details.category,
        explanation=details.explanation,
    )


class RefusalCheckedRunnable(Runnable[typing.Any, typing.Any]):
    """Wrap an extractor so a model refusal fails with a clear error.

    Normal responses are returned unchanged. The wrapper only inspects refusal
    metadata, either from the extractor output or from the model callback when
    trustcall dropped it.
    """

    def __init__(
        self, runnable: Runnable[typing.Any, typing.Any], *, operation: str
    ) -> None:
        self._runnable = runnable
        self._operation = operation

    def invoke(
        self,
        input: typing.Any,
        config: RunnableConfig | None = None,
        **kwargs: typing.Any,
    ) -> typing.Any:
        capture = RefusalCaptureHandler()
        try:
            result = self._runnable.invoke(
                input,
                config=merge_configs(config, {"callbacks": [capture]}),
                **kwargs,
            )
        except Exception as exc:
            if capture.refusal is not None:
                raise _model_refusal_error(capture.refusal, self._operation) from exc
            raise
        details = capture.refusal or find_refusal(result)
        if details is not None:
            raise _model_refusal_error(details, self._operation)
        return result

    async def ainvoke(
        self,
        input: typing.Any,
        config: RunnableConfig | None = None,
        **kwargs: typing.Any,
    ) -> typing.Any:
        capture = RefusalCaptureHandler()
        try:
            result = await self._runnable.ainvoke(
                input,
                config=merge_configs(config, {"callbacks": [capture]}),
                **kwargs,
            )
        except Exception as exc:
            if capture.refusal is not None:
                raise _model_refusal_error(capture.refusal, self._operation) from exc
            raise
        details = capture.refusal or find_refusal(result)
        if details is not None:
            raise _model_refusal_error(details, self._operation)
        return result


def with_refusal_check(
    runnable: Runnable[typing.Any, typing.Any], *, operation: str
) -> RefusalCheckedRunnable:
    """Wrap an extractor with :class:`RefusalCheckedRunnable`."""
    return RefusalCheckedRunnable(runnable, operation=operation)


def get_conversation(messages: list, delimiter="\n\n"):
    merged = merge_message_runs(messages)
    return delimiter.join(m.pretty_repr() for m in merged)


def get_dialated_windows(messages: list, N: int = 5, delimiter="\n\n"):
    if not messages:
        return []
    M = len(messages)
    seen = set()
    result = []
    for i in range(N):
        size = min(M, 1 << i)
        if size > M:
            break
        query = get_conversation(messages[M - size :], delimiter=delimiter)
        if size not in seen:
            seen.add(size)
            result.append(query)
        else:
            break
    return result


# List[Tuple[List[AnyMessage], Dict[str, Any]]]


def format_sessions(
    sessions: (
        list[list[AnyMessage]]
        | list[AnyMessage]
        | list[tuple[list[AnyMessage], str | dict[str, typing.Any]]]
        | tuple[list[AnyMessage], str | dict[str, typing.Any]]
        | str
    ),
):
    if not sessions:
        return ""

    if isinstance(sessions, str):
        sessions = [(sessions, "")]
    elif isinstance(sessions, tuple) and isinstance(sessions[0], list):
        sessions = [sessions]
    if not isinstance(sessions, list):
        raise ValueError(
            f"Expected list of session, feedback pairs, but got: {type(sessions)} {sessions}"
        )
    collected = []
    for session_ in sessions:
        if isinstance(session_, (list, tuple)) and len(session_) > 1:
            collected.append((session_[0], session_[1]))
        else:
            collected.append((session_, ""))

    acc = []
    ids_ = [uuid.uuid4().hex for _ in sessions]
    for id_, (session, feedback) in zip(ids_, collected):
        if feedback:
            feedback = (
                f"\n\nFeedback for session {id_}:\n<FEEDBACK>\n{feedback}\n</FEEDBACK>"
            )
        acc.append(
            f"<session_{id_}>\n{get_conversation(session)}{feedback}\n</session_{id_}>"
        )
    return "\n\n".join(acc)


def get_var_healer(vars: set[str] | str, all_required: bool = False):
    if isinstance(vars, str):
        vars = set(re.findall(r"\{(.+?)\}", vars, re.MULTILINE))
    var_to_uuid = {f"{{{v}}}": uuid.uuid4().hex for v in vars}
    uuid_to_var = {v: k for k, v in var_to_uuid.items()}

    def escape(input_string: str) -> str:
        result = re.sub(r"(?<!\{)\{(?!\{)", "{{", input_string)
        result = re.sub(r"(?<!\})\}(?!\})", "}}", result)
        return result

    if not vars:
        return escape

    mask_pattern = re.compile("|".join(map(re.escape, var_to_uuid.keys())))
    unmask_pattern = re.compile("|".join(map(re.escape, var_to_uuid.values())))

    strip_to_optimize_pattern = re.compile(
        r"<TO_OPTIMIZE.*?>|</TO_OPTIMIZE>", re.MULTILINE | re.DOTALL
    )

    def assert_all_required(input_string: str) -> str:
        if not all_required:
            return input_string

        missing = [var for var in vars if f"{{{var}}}" not in input_string]
        if missing:
            raise ValueError(f"Missing required variable: {', '.join(missing)}")

        return input_string

    def mask(input_string: str) -> str:
        return mask_pattern.sub(lambda m: var_to_uuid[m.group(0)], input_string)

    def unmask(input_string: str) -> str:
        return unmask_pattern.sub(lambda m: uuid_to_var[m.group(0)], input_string)

    def pipe(input_string: str) -> str:
        return unmask(
            strip_to_optimize_pattern.sub(
                "", escape(mask(assert_all_required(input_string)))
            )
        )

    return pipe


def get_prompt_extraction_schema(
    original_prompt: str,
):
    required_variables = set(re.findall(r"\{(.+?)\}", original_prompt, re.MULTILINE))
    if required_variables:
        variables_str = ", ".join(f"{{{var}}}" for var in required_variables)
        prompt_description = (
            f" The prompt section being optimized contains the following f-string variables to be templated in: {variables_str}."
            " You must retain all of these variables in your improved prompt. No other input variables are allowed."
        )
    else:
        prompt_description = (
            " The prompt section being optimized contains no input f-string variables."
            " Any brackets {{ foo }} you emit will be escaped and not used."
        )

    pipeline = get_var_healer(set(required_variables), all_required=True)

    class OptimizedPromptOutput(BaseModel):
        """Schema for the optimized prompt output."""

        analysis: str = Field(
            description="First, analyze the current results and plan improvements to reconcile them."
        )
        improved_prompt: typing.Optional[str] = Field(
            description="Finally, generate the full updated prompt to address the identified issues. "
            f" {prompt_description}"
        )

        @model_validator(mode="before")
        @classmethod
        def validate_input_variables(cls, data: typing.Any) -> typing.Any:
            assert "improved_prompt" in data
            data["improved_prompt"] = pipeline(data["improved_prompt"])
            return data

    return OptimizedPromptOutput


_JSON_ADAPTER = TypeAdapter(typing.Any)


def dumps(obj: typing.Any) -> str:
    return _JSON_ADAPTER.dump_json(obj).decode("utf-8")

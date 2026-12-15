from langchain_core.exceptions import LangChainException


class ConfigurationError(BaseException):
    """Base class for configuration errors.

    Subclasses BaseException to avoid being caught by the default
    exception handler in the ToolNode.
    """


class ModelRefusalError(LangChainException):
    """Raised when a model refuses a request instead of answering it.

    Anthropic reports refusals as ``stop_reason="refusal"`` with a
    ``stop_details.category`` such as ``"reasoning_extraction"``. Passing such
    a response to a tool-calling extractor yields no tool calls, which
    downstream code can mistake for an empty but valid result.
    """

    def __init__(
        self,
        *,
        operation: str,
        category: str | None = None,
        explanation: str | None = None,
    ) -> None:
        self.operation = operation
        self.category = category
        self.explanation = explanation
        message = f"The model refused the {operation} request"
        if category:
            message += f" (refusal category: {category})"
        if explanation:
            message += f": {explanation.rstrip('.')}"
        message += "."
        super().__init__(message)

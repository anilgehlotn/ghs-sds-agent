"""A chat model that answers from a script. For tests only; never reaches a network.

It stands in for a LangChain chat model closely enough to exercise the real client: it
implements ``with_structured_output`` and ``ainvoke``, records the messages it was sent so a
test can assert what the prompt contained, and can be told to fail in the ways a real provider
fails.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


class FakeRateLimit(RuntimeError):
    """Looks to the client like a provider returning 429."""

    def __init__(self, message: str = "429 Too Many Requests") -> None:
        super().__init__(message)


class FakeServerError(RuntimeError):
    """Looks to the client like a provider returning 503."""

    def __init__(self, message: str = "503 Service Unavailable") -> None:
        super().__init__(message)


@dataclass
class FakeChatModel:
    """Returns scripted answers, in order, and remembers what it was asked.

    ``answers`` may hold a value to return or an exception to raise. An exception instance is
    raised rather than returned, which is how a test simulates a rate limit. The last answer
    repeats once the script runs out, so a test need not count calls it does not care about.
    """

    answers: Sequence[Any] = field(default_factory=list)
    calls: list[list[dict[str, str]]] = field(default_factory=list)
    schemas: list[type] = field(default_factory=list)
    _index: int = 0

    def with_structured_output(self, schema: type) -> "FakeStructuredModel":
        """Bind an output schema, as the LangChain integrations do."""
        self.schemas.append(schema)
        return FakeStructuredModel(parent=self, schema=schema)

    def _next(self, messages: list[dict[str, str]]) -> Any:
        """The next scripted answer, raising it if it is an exception."""
        self.calls.append(messages)
        if not self.answers:
            raise AssertionError("FakeChatModel was called with no scripted answers")
        answer = self.answers[min(self._index, len(self.answers) - 1)]
        self._index += 1
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer) and not isinstance(answer, type):
            return answer(messages)
        return answer

    @property
    def call_count(self) -> int:
        """How many times the model was invoked."""
        return len(self.calls)

    @property
    def last_prompt(self) -> str:
        """Every message of the most recent call, joined, for substring assertions."""
        if not self.calls:
            return ""
        return "\n".join(message.get("content", "") for message in self.calls[-1])

    def prompt_at(self, index: int) -> str:
        """The joined prompt of one call, by index."""
        return "\n".join(message.get("content", "") for message in self.calls[index])


@dataclass
class FakeStructuredModel:
    """The structured-output view of a :class:`FakeChatModel`."""

    parent: FakeChatModel
    schema: type

    async def ainvoke(self, messages: Any) -> Any:
        """Return the next scripted answer."""
        return self.parent._next(list(messages))


def answering(build: Callable[[list[dict[str, str]]], Any]) -> Callable[..., Any]:
    """Script an answer computed from the prompt it was asked with.

    Useful for the retry tests, where the second answer should depend on the feedback that the
    second prompt carries.
    """
    return build

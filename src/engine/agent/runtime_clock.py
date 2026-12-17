"""Per-run step numbers shared by the graph's async and synchronous nodes."""

from contextvars import ContextVar
from itertools import count

# LangGraph copies the context when dispatching a node. Share the counter
# within those copies, but allocate a separate one for each incoming request.
_steps: ContextVar[count | None] = ContextVar("runtime_steps", default=None)


def reset_runtime_steps() -> None:
    _steps.set(count(1))


def increment_runtime_step() -> int:
    counter = _steps.get()
    if counter is None:
        counter = count(1)
        _steps.set(counter)
    return next(counter)

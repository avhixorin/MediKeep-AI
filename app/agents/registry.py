from typing import Callable, TypeVar

from app.agents.base import BaseAgent

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {}

T = TypeVar("T", bound=type[BaseAgent])


def register_agent(name: str) -> Callable[[T], T]:
    def decorator(cls: T) -> T:
        AGENT_REGISTRY[name] = cls
        return cls

    return decorator

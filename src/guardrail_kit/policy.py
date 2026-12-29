"""Load guard pipelines from a YAML policy, so rules can change without code changes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import guards
from .core import Guard, Pipeline

_REGISTRY: dict[str, Callable[..., Guard]] = {
    "credential_request": guards.CredentialRequestGuard,
    "grounding": guards.GroundingGuard,
    "injection_model": guards.InjectionModelGuard,
    "json_schema": guards.JSONSchemaGuard,
    "max_length": guards.MaxLengthGuard,
    "pii": guards.PIIGuard,
    "prompt_injection": guards.PromptInjectionGuard,
    "prompt_leak": guards.PromptLeakGuard,
    "secrets": guards.SecretsGuard,
    "topics": guards.TopicGuard,
}
_STAGES = ("input", "documents", "output")


class PolicyError(ValueError):
    """The policy file is invalid. Raised at load time, never while serving a request."""


def register_guard(name: str, factory: Callable[..., Guard]) -> None:
    """Make a custom guard available to policy files."""
    _REGISTRY[name] = factory


@dataclass(frozen=True, slots=True)
class Policy:
    input: Pipeline = field(default_factory=Pipeline)
    documents: Pipeline = field(default_factory=Pipeline)
    output: Pipeline = field(default_factory=Pipeline)

    @classmethod
    def from_file(cls, path: str | Path) -> Policy:
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise PolicyError(f"invalid YAML in {path}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Any) -> Policy:
        if not isinstance(data, Mapping):
            raise PolicyError("a policy must be a mapping")
        # A typo such as 'inputs:' must not silently disable every input guard.
        unknown = set(data) - {*_STAGES, "fail_closed"}
        if unknown:
            raise PolicyError(f"unknown policy keys: {sorted(map(str, unknown))}")
        fail_closed = data.get("fail_closed", True)
        if not isinstance(fail_closed, bool):
            raise PolicyError("fail_closed must be true or false")
        return cls(
            **{
                stage: Pipeline(
                    [_build(stage, entry) for entry in data.get(stage) or []],
                    fail_closed=fail_closed,
                )
                for stage in _STAGES
            }
        )


def _build(stage: str, entry: Any) -> Guard:
    """Build a guard from ``name`` or ``{name: {option: value}}``."""
    options: Mapping[str, Any] | None
    if isinstance(entry, str):
        name, options = entry, None
    elif isinstance(entry, Mapping) and len(entry) == 1:
        name, options = next(iter(entry.items()))
    else:
        raise PolicyError(f"{stage}: expected a guard name or a single-key mapping")
    if name not in _REGISTRY:
        raise PolicyError(f"{stage}: unknown guard '{name}'")
    try:
        return _REGISTRY[name](**(options or {}))
    except Exception as exc:
        raise PolicyError(f"{stage}: invalid options for '{name}': {exc}") from exc

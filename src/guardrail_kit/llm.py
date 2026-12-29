"""Wrap any LLM call with input, document and output guardrails."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .core import Context, Report, Vault
from .policy import Policy


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """What the model receives: already checked and redacted."""

    system: str
    user: str
    documents: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    blocked: bool
    input_report: Report
    document_reports: tuple[Report, ...] = ()
    output_report: Report | None = None


class GuardedLLM:
    """Runs a policy around ``llm``, a plain function from request to response text.

    1. The user message is checked. If it is blocked, the model is never called.
    2. Each retrieved document is checked and dropped if blocked (indirect injection).
    3. The model sees placeholders instead of PII.
    4. The output is checked, and then the user's own PII is put back.
    """

    def __init__(
        self,
        llm: Callable[[LLMRequest], str],
        policy: Policy,
        *,
        system_prompt: str = "",
        refusal: str = "Sorry, I can't help with that request.",
    ) -> None:
        self._llm = llm
        self._policy = policy
        self._system_prompt = system_prompt
        self._refusal = refusal

    def chat(self, user: str, documents: Sequence[str] = ()) -> LLMResponse:
        vault = Vault()
        user_report = self._policy.input.run(user, Context(self._system_prompt, vault=vault))
        if user_report.blocked:
            return LLMResponse(self._refusal, True, user_report)

        # No vault here: PII from documents belongs to third parties and is never restored.
        document_ctx = Context(self._system_prompt)
        doc_reports = tuple(self._policy.documents.run(doc, document_ctx) for doc in documents)
        safe_docs = tuple(report.text for report in doc_reports if not report.blocked)

        raw = self._llm(LLMRequest(self._system_prompt, user_report.text, safe_docs))

        # No vault here either: a new address in the output could otherwise be numbered
        # <EMAIL_1> and then "restored" to somebody else's.
        output_report = self._policy.output.run(raw, Context(self._system_prompt, safe_docs))
        if output_report.blocked:
            return LLMResponse(self._refusal, True, user_report, doc_reports, output_report)
        text = vault.restore(output_report.text)
        return LLMResponse(text, False, user_report, doc_reports, output_report)

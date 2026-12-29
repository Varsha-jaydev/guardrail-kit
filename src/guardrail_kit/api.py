"""HTTP API and browser playground."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .cli import report_to_dict
from .core import Context, Pipeline
from .demo import Behavior, run_demo
from .policy import Policy

_PLAYGROUND = Path(__file__).with_name("playground.html")


class CheckRequest(BaseModel):
    text: str = Field(max_length=200_000)
    stage: Literal["input", "documents", "output"] = "input"
    system_prompt: str = Field(default="", max_length=50_000)
    documents: list[str] = Field(default_factory=list, max_length=50)


class DemoRequest(BaseModel):
    text: str = Field(min_length=1, max_length=25_000)
    behavior: Behavior = "helpful"
    custom_reply: str = Field(default="", max_length=25_000)
    poisoned_document: bool = False


def create_app(policy: Policy) -> FastAPI:
    app = FastAPI(title="guardrail-kit", version="0.1.0")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def playground() -> str:
        return _PLAYGROUND.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/check")
    def check(request: CheckRequest) -> dict[str, object]:
        pipeline: Pipeline = getattr(policy, request.stage)
        ctx = Context(request.system_prompt, request.documents)
        return report_to_dict(pipeline.run(request.text, ctx))

    @app.post("/demo/chat", include_in_schema=False)
    def demo_chat(request: DemoRequest) -> dict[str, object]:
        return run_demo(policy, **request.model_dump())

    return app

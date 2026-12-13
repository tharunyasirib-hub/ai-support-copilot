"""FastAPI entry point. Builds the full copilot from settings at startup."""

import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException
from llm_guardrails import Guardrails
from llm_guardrails.output import OutputScanner
from mmrag import RAGPipeline
from pydantic import BaseModel, Field
from support_agent import build_graph
from support_agent.llm import RuleBasedLLM

from .config import Settings, get_settings
from .feedback import InMemorySink, KafkaSink
from .knowledge import RAGKnowledgeBase
from .models import CircuitBreaker, FallbackLLM
from .service import Copilot

log = logging.getLogger(__name__)


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=8000)
    customer_id: str | None = None  # from the auth session in production


class HumanReplyIn(BaseModel):
    action: Literal["approve", "reply"]
    text: str | None = None


class RatingIn(BaseModel):
    rating: Literal[-1, 1]
    correction: str | None = None


def build_llm(settings: Settings) -> FallbackLLM:
    from support_agent.llm import OpenAILLM

    primary = (
        OpenAILLM(settings.primary_model, base_url=settings.primary_base_url, api_key="unused")
        if settings.primary_base_url
        else None
    )
    fallback = (
        OpenAILLM(settings.fallback_model, api_key=settings.openai_api_key)
        if settings.openai_api_key
        else RuleBasedLLM()
    )
    return FallbackLLM(
        primary, fallback, CircuitBreaker(settings.breaker_failures, settings.breaker_cooldown_s)
    )


def build_copilot(settings: Settings) -> Copilot:
    rag = RAGPipeline()
    if settings.openai_api_key:
        from mmrag.embeddings import OpenAIEmbedder
        from mmrag.ingest import OpenAIVisionCaptioner

        rag = RAGPipeline(
            embedder=OpenAIEmbedder(api_key=settings.openai_api_key),
            captioner=OpenAIVisionCaptioner(api_key=settings.openai_api_key),
        )
    if settings.docs_path:
        log.info("indexed documents", extra={"chunks": rag.ingest_path(settings.docs_path)})

    llm = build_llm(settings)
    graph = build_graph(llm=llm, kb=RAGKnowledgeBase(rag))
    guards = Guardrails(
        output=OutputScanner(allowed_domains=set(settings.allowed_link_domains.split(",")))
    )
    sink = (
        KafkaSink(settings.kafka_bootstrap, settings.feedback_topic)
        if settings.kafka_bootstrap
        else InMemorySink()
    )
    return Copilot(graph, guards, sink, llm=llm)


def create_app(copilot: Copilot | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.copilot = copilot or build_copilot(settings or get_settings())
        yield
        await app.state.copilot.feedback.close()

    app = FastAPI(title="AI Support Copilot", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/v1/chat")
    async def chat(body: ChatIn) -> dict:
        return asdict(await app.state.copilot.chat(body.thread_id, body.text, body.customer_id))

    @app.post("/v1/conversations/{thread_id}/human-reply")
    async def human_reply(thread_id: str, body: HumanReplyIn) -> dict:
        snapshot = app.state.copilot.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.interrupts:
            raise HTTPException(409, "this conversation is not waiting for a human")
        return asdict(await app.state.copilot.human_reply(thread_id, body.action, body.text))

    @app.post("/v1/conversations/{thread_id}/rating", status_code=202)
    async def rate(thread_id: str, body: RatingIn) -> dict:
        await app.state.copilot.rate(thread_id, body.rating, body.correction)
        return {"accepted": True}

    @app.get("/v1/stats")
    def stats() -> dict:
        llm = app.state.copilot.llm
        return {"model_router": asdict(llm.stats) if llm is not None else None}

    return app


app = create_app()

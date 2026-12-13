"""The copilot's request path: guard → agent graph → guard → feedback."""

import logging
from dataclasses import dataclass

from llm_guardrails import Guardrails
from support_agent.graph import resume_with_human, run_turn

from .feedback import FeedbackEvent, FeedbackSink

log = logging.getLogger(__name__)


@dataclass
class ChatResult:
    status: str  # resolved | pending_human | blocked
    reply: str | None
    resolved_by: str | None = None
    path: list[str] | None = None
    guard_findings: list[dict] | None = None


class Copilot:
    def __init__(self, graph, guards: Guardrails, feedback: FeedbackSink, llm=None):
        self.graph = graph
        self.llm = llm  # the FallbackLLM, kept for routing stats
        self.guards = guards
        self.feedback = feedback
        self._questions: dict[str, str] = {}  # last question per thread, for feedback events

    def _findings(self, result) -> list[dict]:
        return result.to_dict()["findings"]

    async def chat(self, thread_id: str, text: str, customer_id: str | None = None) -> ChatResult:
        inbound = self.guards.check_input(text)
        if not inbound.allowed:
            await self.feedback.send(
                FeedbackEvent(
                    type="answer",
                    thread_id=thread_id,
                    resolved_by="guardrails",
                    meta={"blocked": True, "rules": [f.rule for f in inbound.findings]},
                )
            )
            return ChatResult("blocked", inbound.text, "guardrails", [], self._findings(inbound))

        # The agent only ever sees the redacted question.
        question = inbound.text
        self._questions[thread_id] = question
        out = run_turn(self.graph, thread_id, question, customer_id)

        if out["status"] == "pending_human":
            await self.feedback.send(
                FeedbackEvent(
                    type="escalation",
                    thread_id=thread_id,
                    question=question,
                    meta={"reason": out["handoff"].get("reason"), "path": out["path"]},
                )
            )
            return ChatResult("pending_human", None, None, out["path"], self._findings(inbound))

        return await self._deliver(thread_id, question, out, inbound)

    async def human_reply(self, thread_id: str, action: str, text: str | None) -> ChatResult:
        out = resume_with_human(self.graph, thread_id, action, text)
        question = self._questions.get(thread_id)
        result = await self._deliver(thread_id, question, out, None)
        await self.feedback.send(
            FeedbackEvent(
                type="human_reply",
                thread_id=thread_id,
                question=question,
                reply=result.reply,
                resolved_by="human",
                meta={"action": action},
            )
        )
        return result

    async def rate(self, thread_id: str, rating: int, correction: str | None = None) -> None:
        await self.feedback.send(
            FeedbackEvent(
                type="rating",
                thread_id=thread_id,
                rating=rating,
                correction=correction,
                question=self._questions.get(thread_id),
            )
        )

    async def _deliver(self, thread_id, question, out, inbound) -> ChatResult:
        outbound = self.guards.check_output(out["reply"])
        findings = (self._findings(inbound) if inbound else []) + self._findings(outbound)
        reply = outbound.text
        if not outbound.allowed:
            log.warning("reply blocked by output guard", extra={"thread": thread_id})
        if out.get("resolved_by") != "human":
            await self.feedback.send(
                FeedbackEvent(
                    type="answer",
                    thread_id=thread_id,
                    question=question,
                    reply=reply,
                    resolved_by=out.get("resolved_by"),
                    confidence=out.get("confidence"),
                    meta={"path": out.get("path"), "output_blocked": not outbound.allowed},
                )
            )
        return ChatResult("resolved", reply, out.get("resolved_by"), out.get("path"), findings)

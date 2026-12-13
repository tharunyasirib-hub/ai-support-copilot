"""Feedback loop: every answer, rating and human correction becomes an event on Kafka.

Downstream consumers use the stream for monitoring (escalation rate, thumbs-down rate, fallback
rate) and to build the next fine-tuning set: replies a human edited or wrote are gold examples.
"""

import json
import logging
import time
import uuid
from typing import Literal, Protocol

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

EventType = Literal["answer", "escalation", "human_reply", "rating"]


class FeedbackEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = Field(default_factory=time.time)
    type: EventType
    thread_id: str
    question: str | None = None
    reply: str | None = None
    resolved_by: str | None = None
    confidence: float | None = None
    rating: int | None = Field(default=None, ge=-1, le=1)  # -1 thumbs down, +1 thumbs up
    correction: str | None = None
    meta: dict = Field(default_factory=dict)


class FeedbackSink(Protocol):
    async def send(self, event: FeedbackEvent) -> None: ...
    async def close(self) -> None: ...


class InMemorySink:
    def __init__(self):
        self.events: list[FeedbackEvent] = []

    async def send(self, event: FeedbackEvent) -> None:
        self.events.append(event)

    async def close(self) -> None:
        return None


class KafkaSink:
    """Async Kafka producer (``pip install .[kafka]``). Keyed by thread so a conversation's
    events stay ordered within a partition."""

    def __init__(self, bootstrap: str, topic: str):
        from aiokafka import AIOKafkaProducer

        self.topic = topic
        self._producer = AIOKafkaProducer(
            bootstrap_servers=bootstrap,
            value_serializer=lambda v: json.dumps(v).encode(),
            key_serializer=lambda k: k.encode(),
            acks="all",
            enable_idempotence=True,
        )
        self._started = False

    async def send(self, event: FeedbackEvent) -> None:
        if not self._started:
            await self._producer.start()
            self._started = True
        try:
            await self._producer.send_and_wait(self.topic, event.model_dump(), key=event.thread_id)
        except Exception:
            # Feedback must never break the user's request; log and move on.
            log.exception("failed to publish feedback event", extra={"type": event.type})

    async def close(self) -> None:
        if self._started:
            await self._producer.stop()


def to_training_example(event: FeedbackEvent) -> dict | None:
    """Turn a human-written or corrected reply into a chat SFT example."""
    if event.type == "human_reply" and event.reply and event.question:
        answer = event.reply
    elif event.type == "rating" and event.correction and event.question:
        answer = event.correction
    else:
        return None
    return {
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful, accurate customer support assistant.",
            },
            {"role": "user", "content": event.question},
            {"role": "assistant", "content": answer},
        ]
    }

"""Build a supervised fine-tuning set from the feedback stream.

Reads feedback events (from a Kafka topic, or a JSONL export of it), keeps the replies a human
wrote or corrected, de-duplicates them, and writes chat-format train/eval files for
``finetune_lora.py``.

    python training/build_dataset.py --jsonl feedback_export.jsonl --out data/sft
    python training/build_dataset.py --kafka localhost:9092 --topic copilot.feedback --out data/sft
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from copilot.feedback import FeedbackEvent, to_training_example


def read_jsonl(path: str):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield FeedbackEvent.model_validate_json(line)


def read_kafka(bootstrap: str, topic: str, timeout_ms: int = 10_000):
    from kafka import KafkaConsumer  # pip install kafka-python

    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        consumer_timeout_ms=timeout_ms,
        value_deserializer=lambda v: json.loads(v),
    )
    for msg in consumer:
        yield FeedbackEvent.model_validate(msg.value)


def build(events, eval_fraction: float = 0.1, seed: int = 13) -> tuple[list, list]:
    seen, examples = set(), []
    for event in events:
        ex = to_training_example(event)
        if ex is None:
            continue
        key = hashlib.sha256(json.dumps(ex["messages"][1:]).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            examples.append(ex)
    random.Random(seed).shuffle(examples)
    n_eval = max(1, int(len(examples) * eval_fraction)) if len(examples) > 10 else 0
    return examples[n_eval:], examples[:n_eval]


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl")
    src.add_argument("--kafka")
    p.add_argument("--topic", default="copilot.feedback")
    p.add_argument("--out", default="data/sft")
    args = p.parse_args()

    events = read_jsonl(args.jsonl) if args.jsonl else read_kafka(args.kafka, args.topic)
    train, evaluation = build(events)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("eval", evaluation)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(train)} train and {len(evaluation)} eval examples to {out}")


if __name__ == "__main__":
    main()

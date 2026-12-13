"""Compare a candidate model with the current one on held-out support questions before promoting it.

Scores each reply with an LLM judge (GPT-4o by default) for correctness against the reference
answer, and reports the win rate. Promote the new adapter in MLflow only if it wins.

    python training/eval_replies.py --eval data/sft/eval.jsonl \
        --candidate http://vllm:8000/v1:support-llama3-lora-v2 --baseline http://vllm:8000/v1:support-llama3-lora
"""

import argparse
import json
import os

import httpx

JUDGE_PROMPT = """You grade customer-support replies. Given a question, a reference answer and a
candidate reply, answer with JSON {"score": 0-2} where 2 = correct and complete, 1 = partly
correct, 0 = wrong, unsafe or invented."""


def chat(base_url: str, model: str, messages: list[dict], api_key: str | None = None, **kw) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = httpx.post(
        f"{base_url}/chat/completions",
        headers=headers,
        timeout=120,
        json={"model": model, "messages": messages, "temperature": 0, **kw},
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def judge(question: str, reference: str, reply: str) -> int:
    content = chat(
        "https://api.openai.com/v1",
        "gpt-4o",
        [
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"question": question, "reference": reference, "reply": reply}
                ),
            },
        ],
        api_key=os.environ["OPENAI_API_KEY"],
        response_format={"type": "json_object"},
    )
    return int(json.loads(content)["score"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", required=True)
    p.add_argument("--candidate", required=True, help="base_url:model")
    p.add_argument("--baseline", required=True, help="base_url:model")
    args = p.parse_args()

    cand_url, cand_model = args.candidate.rsplit(":", 1)
    base_url, base_model = args.baseline.rsplit(":", 1)
    wins = losses = ties = 0
    for line in open(args.eval):
        ex = json.loads(line)
        prompt, reference = ex["messages"][:-1], ex["messages"][-1]["content"]
        question = prompt[-1]["content"]
        c = judge(question, reference, chat(cand_url, cand_model, prompt))
        b = judge(question, reference, chat(base_url, base_model, prompt))
        wins, losses, ties = wins + (c > b), losses + (c < b), ties + (c == b)
    total = max(wins + losses + ties, 1)
    print(
        json.dumps(
            {"wins": wins, "losses": losses, "ties": ties, "win_rate": round(wins / total, 3)}
        )
    )


if __name__ == "__main__":
    main()

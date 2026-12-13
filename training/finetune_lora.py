"""LoRA / QLoRA fine-tuning of an open model (Llama-3 or Mistral) on support conversations.

Needs a GPU and ``pip install -e ".[training]"``. Llama-3 weights are gated: accept the license
on Hugging Face and run ``huggingface-cli login`` first. Runs are tracked in MLflow, and the
adapter is registered so the inference layer can be pointed at a new version by alias.

    python training/finetune_lora.py --data data/sft --base meta-llama/Meta-Llama-3-8B-Instruct --qlora

Serve the result with vLLM (the copilot's primary model):

    vllm serve meta-llama/Meta-Llama-3-8B-Instruct --enable-lora \
        --lora-modules support-llama3-lora=outputs/support-llama3-lora
"""

import argparse
import os

import mlflow
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sft", help="folder with train.jsonl and eval.jsonl")
    p.add_argument("--base", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--out", default="outputs/support-llama3-lora")
    p.add_argument("--qlora", action="store_true", help="load the base model in 4-bit")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument(
        "--register-as", default="support-llama3-lora", help="MLflow registered model name"
    )
    return p.parse_args()


def main():
    args = parse_args()
    files = {"train": os.path.join(args.data, "train.jsonl")}
    eval_path = os.path.join(args.data, "eval.jsonl")
    if os.path.exists(eval_path) and os.path.getsize(eval_path) > 0:
        files["eval"] = eval_path
    data = load_dataset("json", data_files=files)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if args.qlora:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch" if "eval" in data else "no",
        save_strategy="epoch",
        max_length=args.max_length,
        assistant_only_loss=False,
        report_to=["mlflow"],
    )

    mlflow.set_experiment("support-copilot-lora")
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "base": args.base,
                "rank": args.rank,
                "qlora": args.qlora,
                "train_examples": len(data["train"]),
            }
        )
        trainer = SFTTrainer(
            model=model,
            args=config,
            train_dataset=data["train"],
            eval_dataset=data.get("eval"),
            peft_config=lora,
            processing_class=tokenizer,
        )
        trainer.train()
        trainer.save_model(args.out)  # saves only the LoRA adapter (tens of MB)
        tokenizer.save_pretrained(args.out)
        if "eval" in data:
            mlflow.log_metrics(
                {
                    f"final_{k}": v
                    for k, v in trainer.evaluate().items()
                    if isinstance(v, (int, float))
                }
            )
        mlflow.log_artifacts(args.out, artifact_path="adapter")
        mlflow.register_model(f"runs:/{run.info.run_id}/adapter", args.register_as)
    print(f"adapter saved to {args.out} and registered as '{args.register_as}' in MLflow")


if __name__ == "__main__":
    main()

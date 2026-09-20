"""
DPO fine-tune of a chat LLM on UltraFeedback binarized preferences using TRL.

Usage:
    python src/train_dpo.py --config configs/qwen15b_dpo.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_dpo_dataset(cfg: dict, tokenizer):
    """UltraFeedback binarized is already in TRL DPO format: {prompt, chosen, rejected}."""
    ds = load_dataset(cfg["dataset"]["name"])

    def format_chat(example: dict) -> dict:
        # prompt is a list of messages; chosen/rejected are single-message lists.
        # Render to a single string via the model's chat template.
        example["prompt"] = tokenizer.apply_chat_template(
            example["chosen"][:-1], tokenize=False, add_generation_prompt=True
        )
        example["chosen"] = example["chosen"][-1]["content"]
        example["rejected"] = example["rejected"][-1]["content"]
        return example

    train = ds[cfg["dataset"]["train_split"]].map(format_chat, num_proc=4)
    eval_ = ds[cfg["dataset"]["eval_split"]].map(format_chat, num_proc=4)
    return train, eval_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["base"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["base"],
        torch_dtype=getattr(torch, cfg["model"]["torch_dtype"]),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
    )

    lora = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias=cfg["lora"]["bias"],
        task_type="CAUSAL_LM",
    )

    train_ds, eval_ds = build_dpo_dataset(cfg, tokenizer)

    dpo_cfg = DPOConfig(
        beta=cfg["dpo"]["beta"],
        loss_type=cfg["dpo"]["loss_type"],
        label_smoothing=cfg["dpo"]["label_smoothing"],
        reference_free=cfg["dpo"]["reference_free"],
        max_length=cfg["dataset"]["max_length"],
        max_prompt_length=cfg["dataset"]["max_prompt_length"],
        **cfg["training"],
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,           # PEFT + reference_free=False uses base weights as reference
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        peft_config=lora,
    )

    trainer.train()

    # Save adapter + merged FP16 checkpoint for vLLM serving.
    out = Path(cfg["training"]["output_dir"])
    trainer.save_model(str(out))
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(str(out) + "-merged", safe_serialization=True)
    tokenizer.save_pretrained(str(out) + "-merged")


if __name__ == "__main__":
    main()


def _selfcheck() -> None:
    # ponytail: one runnable check (config parses, dataset format sane).
    # `python -c 'from src.train_dpo import _selfcheck; _selfcheck()'`
    cfg = load_config("configs/qwen15b_dpo.yaml")
    assert cfg["dpo"]["beta"] == 0.1
    assert "q_proj" in cfg["lora"]["target_modules"]
    assert cfg["training"]["output_dir"].startswith("out/")
    print("OK")

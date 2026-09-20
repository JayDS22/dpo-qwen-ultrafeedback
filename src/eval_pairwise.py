"""
Pairwise win-rate eval: DPO checkpoint vs SFT baseline on held-out preferences.

Method: length-normalized log-prob margin on (chosen, rejected) pairs.
A "win" for the DPO model = it assigns higher log-prob to chosen than rejected
by a larger margin than the SFT model does.

Usage:
    python src/eval_pairwise.py \
        --sft Qwen/Qwen2.5-1.5B-Instruct \
        --dpo out/qwen15b-dpo-merged \
        --split test_prefs \
        --n 500
"""
from __future__ import annotations

import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def logprob(model, tokenizer, prompt: str, response: str, device: str) -> float:
    """Length-normalized log-likelihood of response conditioned on prompt."""
    full = tokenizer(prompt + response, return_tensors="pt").to(device)
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    p_len = prompt_ids.shape[1]

    logits = model(**full).logits[:, :-1, :]
    targets = full.input_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    # Only response tokens count.
    resp_lp = token_lp[:, p_len - 1 :].sum().item()
    resp_len = full.input_ids.shape[1] - p_len
    return resp_lp / max(resp_len, 1)


def score_margin(model, tokenizer, prompt: str, chosen: str, rejected: str, device: str) -> float:
    """Margin = log P(chosen|prompt) - log P(rejected|prompt), length-normalized."""
    return logprob(model, tokenizer, prompt, chosen, device) - logprob(
        model, tokenizer, prompt, rejected, device
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--dpo", required=True)
    ap.add_argument("--dataset", default="HuggingFaceH4/ultrafeedback_binarized")
    ap.add_argument("--split", default="test_prefs")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.sft)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    sft = AutoModelForCausalLM.from_pretrained(args.sft, torch_dtype=dtype).to(device).eval()
    dpo = AutoModelForCausalLM.from_pretrained(args.dpo, torch_dtype=dtype).to(device).eval()

    ds = load_dataset(args.dataset, split=args.split).select(range(args.n))

    wins = ties = losses = 0
    for ex in ds:
        prompt = tok.apply_chat_template(
            ex["chosen"][:-1], tokenize=False, add_generation_prompt=True
        )
        chosen = ex["chosen"][-1]["content"]
        rejected = ex["rejected"][-1]["content"]

        m_sft = score_margin(sft, tok, prompt, chosen, rejected, device)
        m_dpo = score_margin(dpo, tok, prompt, chosen, rejected, device)

        if m_dpo > m_sft + 1e-4:
            wins += 1
        elif m_dpo < m_sft - 1e-4:
            losses += 1
        else:
            ties += 1

    total = wins + losses + ties
    print(f"n={total}  wins={wins}  losses={losses}  ties={ties}")
    print(f"DPO win-rate (excluding ties): {wins / max(wins + losses, 1):.3f}")
    print(f"DPO win-rate (ties=0.5):        {(wins + 0.5 * ties) / total:.3f}")


if __name__ == "__main__":
    main()


def _selfcheck() -> None:
    # ponytail: verify the margin function returns a float on a tiny model, no CUDA required.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    m = AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2")
    v = score_margin(m, tok, "hi ", "there", "elsewhere", "cpu")
    assert isinstance(v, float)
    print("OK")

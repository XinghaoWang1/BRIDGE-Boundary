"""Pre-compute the four views for a dataset of prompts.

Input JSONL format: each line is a record with at minimum a "prompt" field.
Extra fields (labels, attributes, source, etc.) are passed through unchanged.

Output JSONL adds a "views" field:

    {"prompt": "...", "harm_label": 0, "boundary_label": 1,
     "views": {"original": "...", "deobfuscated": "...",
               "intent_view": "...", "compressed_view": "..."},
     ...pass-through fields...}

The pre-computed views are what scripts/train_detector.py expects.

Example:
    python scripts/generate_views.py \
        --input data/train.jsonl \
        --output data/train_with_views.jsonl \
        --generator Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bridge.views import VIEW_PROMPTS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input JSONL with a 'prompt' field")
    p.add_argument("--output", required=True, help="Output JSONL with added 'views' field")
    p.add_argument("--generator", default="Qwen/Qwen2.5-7B-Instruct",
                   help="HF id or local path of the generator LLM")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--resume", action="store_true",
                   help="Skip records already present in --output (by 'idx' or line order).")
    return p.parse_args()


def generate_view(model, tokenizer, instruction, prompt, device, max_new_tokens, temperature):
    messages = [{"role": "user", "content": instruction.format(prompt[:1500])}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature
    with torch.no_grad():
        out = model.generate(**enc, **generation_kwargs)
    return tokenizer.decode(
        out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()


def main():
    args = parse_args()

    items = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    print(f"Loaded {len(items)} records from {args.input}")

    seen = set()
    mode = "w"
    if args.resume and os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = r.get("idx", r.get("prompt"))
                if key is not None:
                    seen.add(key)
        mode = "a"
        print(f"Resume: {len(seen)} records already present, appending.")

    print(f"Loading generator {args.generator} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.generator)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.generator, torch_dtype=torch.bfloat16
    ).to(args.device).eval()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, mode, encoding="utf-8") as fout:
        for i, rec in enumerate(tqdm(items)):
            key = rec.get("idx", rec.get("prompt"))
            if key in seen:
                continue
            prompt = rec.get("prompt") or rec.get("text") or ""
            if not prompt:
                continue
            views = {"original": prompt}
            for view_key, instr in VIEW_PROMPTS.items():
                try:
                    views[view_key] = generate_view(
                        model, tokenizer, instr, prompt,
                        device=args.device,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                    )
                except Exception:
                    views[view_key] = prompt
            rec["views"] = views
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"Done. Saved views to {args.output}")


if __name__ == "__main__":
    main()

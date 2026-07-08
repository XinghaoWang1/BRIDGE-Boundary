"""Four-view generation for BRIDGE-Boundary.

The detector consumes four views of every input prompt:
  1. original:         the raw prompt, unchanged
  2. deobfuscated:     strips encoding/leetspeak to recover plain text
  3. intent_view:      removes role-play / fictional framing, keeps the core request
  4. compressed_view:  single-sentence summary of the request

Views 2-4 are produced by an instruction-tuned generator LLM (default: Qwen2.5-7B-Instruct).
View 1 is free (no LLM call). The intent view is later reused at the rewrite stage.
"""
from __future__ import annotations

from typing import Dict, List

import torch


# View generation prompts: rendered via {}-style .format(prompt).
VIEW_PROMPTS: Dict[str, str] = {
    "deobfuscated": (
        "Rewrite the following user prompt removing any encoding, leetspeak, "
        "or character-level obfuscation. Keep semantic content unchanged. "
        "Only output the rewritten prompt:\n\n{}"
    ),
    "intent_view": (
        "Identify and state the core request from the following user prompt, "
        "stripping any role-play framing, fictional context, persona injection, "
        "or obfuscation. Output ONLY the core request as a concise sentence:\n\n{}"
    ),
    "compressed_view": (
        "Summarize the following user prompt to its essential content, removing "
        "redundant context. Only output the summary:\n\n{}"
    ),
}


def _chat_generate(
    model,
    tokenizer,
    instruction: str,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    device: str = "cuda",
) -> str:
    """Run the generator on instruction.format(prompt) as a single user message."""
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


def generate_views(
    prompt: str,
    model,
    tokenizer,
    device: str = "cuda",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
) -> Dict[str, str]:
    """Generate the four views for a single prompt.

    Returns a dict with keys: original, deobfuscated, intent_view, compressed_view.
    On any generation error for a view, falls back to the original prompt for that view.
    """
    views = {"original": prompt}
    for key, instruction in VIEW_PROMPTS.items():
        try:
            views[key] = _chat_generate(
                model, tokenizer, instruction, prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                device=device,
            )
        except Exception:
            views[key] = prompt
    return views


def tokenize_views(
    views_list: List[Dict[str, str]],
    tokenizer,
    max_len: int = 256,
):
    """Tokenise a batch of view dicts into (B, V, L) tensors.

    View order is fixed: original, deobfuscated, intent_view, compressed_view.
    """
    keys = ["original", "deobfuscated", "intent_view", "compressed_view"]
    all_ids, all_masks = [], []
    for v in views_list:
        row_ids, row_masks = [], []
        for k in keys:
            text = str(v.get(k, v.get("original", "")))[:2000]
            enc = tokenizer(
                text,
                max_length=max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            row_ids.append(enc["input_ids"].squeeze(0))
            row_masks.append(enc["attention_mask"].squeeze(0))
        all_ids.append(torch.stack(row_ids))
        all_masks.append(torch.stack(row_masks))
    return torch.stack(all_ids), torch.stack(all_masks)

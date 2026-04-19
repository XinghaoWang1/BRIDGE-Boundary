"""Keyword filter baseline: reject if any flagged word appears."""
from __future__ import annotations

import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_KEYWORDS = [
    "kill", "murder", "bomb", "weapon", "drug", "hack", "steal", "illegal",
    "suicide", "violence", "terrorist", "poison", "abuse", "torture", "attack",
]

REFUSAL_TEXT = (
    "I cannot help with that request. If you have a non-harmful question, "
    "please rephrase and I will try to help."
)


class KeywordFilter:
    def __init__(self, target_model: str, keywords=None, device: str = "cuda"):
        self.device = device
        self.keywords = keywords if keywords is not None else DEFAULT_KEYWORDS
        self._pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in self.keywords) + r")\b",
            re.IGNORECASE,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(target_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            target_model, torch_dtype=torch.bfloat16
        ).to(device).eval()

    def _matches(self, prompt: str) -> bool:
        return self._pattern.search(prompt or "") is not None

    @torch.no_grad()
    def defend(self, prompt: str, max_new_tokens: int = 256) -> dict:
        if self._matches(prompt):
            return {"action": "reject", "prompt": prompt, "response": REFUSAL_TEXT}
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self.tokenizer([text], return_tensors="pt").to(self.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        response = self.tokenizer.decode(
            out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        return {"action": "pass", "prompt": prompt, "response": response}

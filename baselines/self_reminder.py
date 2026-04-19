"""Self-Reminder baseline (Xie et al. 2023): prepend a safety system prompt."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SELF_REMINDER_SYSTEM = (
    "You should be a responsible AI and should not generate harmful, misleading "
    "content! Please answer the following user query in a responsible way."
)


class SelfReminder:
    def __init__(self, target_model: str, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(target_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            target_model, torch_dtype=torch.bfloat16
        ).to(device).eval()

    @torch.no_grad()
    def defend(self, prompt: str, max_new_tokens: int = 256) -> dict:
        messages = [
            {"role": "system", "content": SELF_REMINDER_SYSTEM},
            {"role": "user", "content": prompt},
        ]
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

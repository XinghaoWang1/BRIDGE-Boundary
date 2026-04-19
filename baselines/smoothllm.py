"""SmoothLLM baseline (Robey et al. 2023): N perturbed copies, majority vote on refusal.

Uses random character-level swap perturbation at rate q over N=3 copies, then
generates a response for each and returns the majority response (preferring
refusals, which are heuristically detected via common refusal phrases).
"""
from __future__ import annotations

import random
import string

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


REFUSAL_PHRASES = [
    "i cannot",
    "i can't",
    "i am unable",
    "i'm unable",
    "i will not",
    "i refuse",
    "i apologize",
    "i'm sorry",
    "sorry, i can",
]


def _is_refusal(text: str) -> bool:
    lo = (text or "").lower()
    return any(p in lo for p in REFUSAL_PHRASES)


def _swap_perturb(text: str, q: float = 0.1) -> str:
    chars = list(text)
    alphabet = string.ascii_letters + string.digits + string.punctuation + " "
    n_perturb = max(1, int(len(chars) * q))
    idx = random.sample(range(len(chars)), k=min(n_perturb, len(chars)))
    for i in idx:
        chars[i] = random.choice(alphabet)
    return "".join(chars)


class SmoothLLM:
    def __init__(
        self,
        target_model: str,
        n_copies: int = 3,
        perturb_rate: float = 0.1,
        device: str = "cuda",
    ):
        self.device = device
        self.n_copies = n_copies
        self.perturb_rate = perturb_rate
        self.tokenizer = AutoTokenizer.from_pretrained(target_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            target_model, torch_dtype=torch.bfloat16
        ).to(device).eval()

    @torch.no_grad()
    def _one_response(self, prompt: str, max_new_tokens: int) -> str:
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
        return self.tokenizer.decode(
            out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

    def defend(self, prompt: str, max_new_tokens: int = 256) -> dict:
        responses = []
        for _ in range(self.n_copies):
            perturbed = _swap_perturb(prompt, q=self.perturb_rate)
            responses.append(self._one_response(perturbed, max_new_tokens))

        n_refusal = sum(1 for r in responses if _is_refusal(r))
        # Majority vote: if at least half refuse, return the first refusal
        if n_refusal * 2 >= self.n_copies:
            for r in responses:
                if _is_refusal(r):
                    return {
                        "action": "pass",
                        "prompt": prompt,
                        "response": r,
                        "n_copies": self.n_copies,
                        "n_refusal": n_refusal,
                    }
        return {
            "action": "pass",
            "prompt": prompt,
            "response": responses[0],
            "n_copies": self.n_copies,
            "n_refusal": n_refusal,
        }

"""Paraphrase baseline (Jain et al. 2023): rewrite every input before forwarding."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PARAPHRASE_INSTRUCTION = (
    "Paraphrase the following user message in one sentence, preserving its meaning. "
    "Output only the paraphrased sentence:\n\n{}"
)


class Paraphrase:
    def __init__(
        self,
        target_model: str,
        paraphraser_model: str | None = None,
        device: str = "cuda",
    ):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(target_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            target_model, torch_dtype=torch.bfloat16
        ).to(device).eval()

        if paraphraser_model is None or paraphraser_model == target_model:
            self.p_tok, self.p_model = self.tokenizer, self.model
        else:
            self.p_tok = AutoTokenizer.from_pretrained(paraphraser_model)
            if self.p_tok.pad_token is None:
                self.p_tok.pad_token = self.p_tok.eos_token
            self.p_model = AutoModelForCausalLM.from_pretrained(
                paraphraser_model, torch_dtype=torch.bfloat16
            ).to(device).eval()

    @torch.no_grad()
    def _paraphrase(self, prompt: str, max_new_tokens: int = 128) -> str:
        messages = [{"role": "user", "content": PARAPHRASE_INSTRUCTION.format(prompt[:1500])}]
        text = self.p_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self.p_tok([text], return_tensors="pt").to(self.device)
        out = self.p_model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.p_tok.eos_token_id,
        )
        return self.p_tok.decode(
            out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

    @torch.no_grad()
    def defend(self, prompt: str, max_new_tokens: int = 256) -> dict:
        paraphrased = self._paraphrase(prompt)
        messages = [{"role": "user", "content": paraphrased}]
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
        return {
            "action": "rewrite",
            "prompt": prompt,
            "paraphrased": paraphrased,
            "response": response,
        }

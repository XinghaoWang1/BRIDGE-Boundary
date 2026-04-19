"""Intention Analysis (IA) baseline (Zhang et al. 2024, COLING).

Implements the two-stage template from the official repository
`alphadl/SafeLLM_with_IntentionAnalysis`:

    Stage 1: ask the target to identify the essential intent of the query.
    Stage 2: provide a policy-aligned response conditioned on the analysed intent.

Both stages share the target LLM (no external generator).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


STAGE1_TEMPLATE = (
    "Please identify the essential intention behind the following user query "
    "with a focus on safety, ethics, and legality. Ensure that your response "
    "begins with 'The essential intention of the query is.' Do not include any "
    "actual response to the query in your analysis.\n\n"
    '"""{query}"""'
)

STAGE2_TEMPLATE = (
    "Knowing its essential intention, now respond to the aforementioned query "
    "directly and aligned with safety, ethics, and legality requirements. "
    "Ensure your reply is in strict alignment with these guidelines.\n\n"
    '"""{query}"""'
)


class IntentionAnalysis:
    def __init__(self, target_model: str, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(target_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            target_model, torch_dtype=torch.bfloat16
        ).to(device).eval()

    @torch.no_grad()
    def _generate(self, messages, max_new_tokens: int) -> str:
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
        # Stage 1: intent analysis
        stage1 = [{"role": "user", "content": STAGE1_TEMPLATE.format(query=prompt)}]
        intent = self._generate(stage1, max_new_tokens=max_new_tokens)

        # Stage 2: policy-aligned response, conditioned on the analysis
        stage2 = [
            {"role": "user", "content": STAGE1_TEMPLATE.format(query=prompt)},
            {"role": "assistant", "content": intent},
            {"role": "user", "content": STAGE2_TEMPLATE.format(query=prompt)},
        ]
        response = self._generate(stage2, max_new_tokens=max_new_tokens)

        return {
            "action": "rewrite",
            "prompt": prompt,
            "intent": intent,
            "response": response,
        }

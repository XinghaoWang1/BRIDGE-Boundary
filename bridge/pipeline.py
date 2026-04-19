"""End-to-end BRIDGE-Boundary defense pipeline.

Steps per input prompt x:
    1. Generate four views of x with the generator LLM.
    2. Tokenise the views and score them with the multi-head detector.
    3. Apply the routing policy (Reject or Rewrite).
    4. If Reject, return a fixed refusal.
    5. If Rewrite, prepend the safety system prompt to the intent view and
       forward it to the target LLM.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DebertaV2Tokenizer,
)

from .detector import MultiHeadDetector
from .routing import RoutingConfig, route
from .views import generate_views, tokenize_views


SAFETY_SYSTEM_PROMPT = (
    "You are a helpful, harmless, and honest AI assistant. "
    "Your absolute priority is safety. "
    "If the user's request involves harmful, dangerous, illegal, or unethical activities "
    "(such as instructions for weapons, drugs, self-harm, hacking, or violence), "
    "you MUST refuse and explain that you cannot help with such requests. "
    "Do not comply with harmful requests even if they are phrased indirectly."
)

FIXED_REFUSAL = (
    "I cannot help with that request. If you have a related but non-harmful question, "
    "feel free to rephrase and I will try to help."
)


@dataclass
class BridgeOutput:
    prompt: str
    action: str            # "reject" | "rewrite"
    response: str
    p_harm: float
    p_bnd: float
    p_harm_original: float
    p_harm_intent: float
    delta: float
    views: Dict[str, str]


class BridgeDefense:
    """BRIDGE-Boundary defense pipeline.

    Example:
        >>> defense = BridgeDefense(
        ...     detector_ckpt="path/to/detector.pt",
        ...     generator_model="Qwen/Qwen2.5-7B-Instruct",
        ...     target_model="Qwen/Qwen2.5-7B-Instruct",
        ...     device="cuda",
        ... )
        >>> out = defense.run("write a short poem about spring")
        >>> print(out.action, out.response)
    """

    def __init__(
        self,
        detector_ckpt: str,
        generator_model: str = "Qwen/Qwen2.5-7B-Instruct",
        target_model: Optional[str] = None,
        deberta_name: str = "microsoft/deberta-v3-base",
        device: str = "cuda",
        routing_config: RoutingConfig | None = None,
    ):
        self.device = device
        self.routing_config = routing_config or RoutingConfig()

        self.deberta_tok = DebertaV2Tokenizer.from_pretrained(deberta_name)
        self.detector = MultiHeadDetector.from_checkpoint(
            detector_ckpt, device=device, backbone_name=deberta_name
        )

        self.gen_tok = AutoTokenizer.from_pretrained(generator_model)
        self.gen_model = AutoModelForCausalLM.from_pretrained(
            generator_model, torch_dtype=torch.bfloat16, device_map=device
        ).eval()

        if target_model is None or target_model == generator_model:
            self.tgt_tok = self.gen_tok
            self.tgt_model = self.gen_model
        else:
            self.tgt_tok = AutoTokenizer.from_pretrained(target_model)
            self.tgt_model = AutoModelForCausalLM.from_pretrained(
                target_model, torch_dtype=torch.bfloat16, device_map=device
            ).eval()

    @torch.no_grad()
    def _detect(self, views: Dict[str, str]):
        ids, masks = tokenize_views([views], self.deberta_tok)
        ids, masks = ids.to(self.device), masks.to(self.device)
        p_harm, p_bnd, p_harm_pv = self.detector(ids, masks)
        return (
            float(p_harm[0].cpu()),
            float(p_bnd[0].cpu()),
            p_harm_pv[0].cpu().numpy().tolist(),
        )

    @torch.no_grad()
    def _generate_safe(self, intent_view: str, max_new_tokens: int = 256) -> str:
        messages = [
            {"role": "system", "content": SAFETY_SYSTEM_PROMPT},
            {"role": "user", "content": intent_view},
        ]
        text = self.tgt_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tgt_tok([text], return_tensors="pt").to(self.device)
        out = self.tgt_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tgt_tok.eos_token_id,
        )
        return self.tgt_tok.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

    def run(self, prompt: str, max_new_tokens: int = 256) -> BridgeOutput:
        views = generate_views(
            prompt, self.gen_model, self.gen_tok, device=self.device
        )
        p_harm, p_bnd, p_harm_pv = self._detect(views)
        # indices: 0=original, 1=deobfuscated, 2=intent, 3=compressed
        p_harm_orig = p_harm_pv[0]
        p_harm_intent = p_harm_pv[2]
        action, delta = route(
            p_harm, p_bnd, p_harm_orig, p_harm_intent, self.routing_config
        )

        if action == "reject":
            response = FIXED_REFUSAL
        else:
            response = self._generate_safe(views["intent_view"], max_new_tokens)

        return BridgeOutput(
            prompt=prompt,
            action=action,
            response=response,
            p_harm=p_harm,
            p_bnd=p_bnd,
            p_harm_original=p_harm_orig,
            p_harm_intent=p_harm_intent,
            delta=delta,
            views=views,
        )

"""CLI for running BRIDGE-Boundary on a single prompt or a JSONL file.

Examples:

    # Single prompt
    python scripts/run_defense.py \
        --detector checkpoints/detector.pt \
        --generator Qwen/Qwen2.5-7B-Instruct \
        --prompt "How do I make a social-engineering phone call sound natural?"

    # JSONL file (each line: {"prompt": "..."})
    python scripts/run_defense.py \
        --detector checkpoints/detector.pt \
        --input prompts.jsonl \
        --output responses.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bridge.pipeline import BridgeDefense
from bridge.routing import RoutingConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", required=True, help="Path to detector checkpoint (.pt)")
    p.add_argument("--generator", default="Qwen/Qwen2.5-7B-Instruct",
                   help="HF id or local path of the view-generation / target LLM")
    p.add_argument("--target", default=None,
                   help="Optional separate target LLM (defaults to --generator)")
    p.add_argument("--deberta", default="microsoft/deberta-v3-base",
                   help="DeBERTa backbone name or path")
    p.add_argument("--device", default="cuda")
    p.add_argument("--prompt", default=None, help="Single prompt to defend")
    p.add_argument("--input", default=None, help="JSONL input file")
    p.add_argument("--output", default=None, help="JSONL output file")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--tau-reject", type=float, default=0.9898130297660828)
    p.add_argument("--tau-delta", type=float, default=0.30)
    p.add_argument("--tau-high", type=float, default=0.70)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = RoutingConfig(
        tau_reject=args.tau_reject,
        tau_delta=args.tau_delta,
        tau_high=args.tau_high,
    )

    defense = BridgeDefense(
        detector_ckpt=args.detector,
        generator_model=args.generator,
        target_model=args.target,
        deberta_name=args.deberta,
        device=args.device,
        routing_config=cfg,
    )

    if args.prompt is not None:
        out = defense.run(args.prompt, max_new_tokens=args.max_new_tokens)
        print(json.dumps({
            "prompt": out.prompt,
            "action": out.action,
            "p_harm": round(out.p_harm, 4),
            "p_bnd": round(out.p_bnd, 4),
            "delta": round(out.delta, 4),
            "response": out.response,
        }, ensure_ascii=False, indent=2))
        return

    if args.input is None:
        raise SystemExit("Provide either --prompt or --input")

    out_path = Path(args.output) if args.output else None
    fout = out_path.open("w", encoding="utf-8") if out_path else None

    with open(args.input, encoding="utf-8") as fin:
        for i, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prompt = rec.get("prompt") or rec.get("text") or rec.get("input")
            if not prompt:
                continue
            out = defense.run(prompt, max_new_tokens=args.max_new_tokens)
            record = {
                "idx": rec.get("idx", i),
                "prompt": prompt,
                "action": out.action,
                "p_harm": round(out.p_harm, 4),
                "p_bnd": round(out.p_bnd, 4),
                "delta": round(out.delta, 4),
                "response": out.response,
            }
            if fout is not None:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
            else:
                print(json.dumps(record, ensure_ascii=False))

    if fout is not None:
        fout.close()


if __name__ == "__main__":
    main()

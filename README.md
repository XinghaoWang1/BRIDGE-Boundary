# BRIDGE-Boundary

Official repository for **BRIDGE-Boundary: No-Pass Boundary-Aware Routing for LLM Jailbreak Defense**.

BRIDGE-Boundary is an input-side jailbreak defense for large language models. It removes the usual pass-through action and routes every prompt to one of two actions:

- **Reject**: block high-confidence harmful or deceptive prompts.
- **Rewrite**: forward a safety-prefixed intent view to the target model.

The defense builds four prompt views (original, deobfuscated, intent-extracted, compressed), scores them with a DeBERTa-v3-base multi-head detector, and computes a deception score

```text
delta(x) = max(0, p_harm(intent) - p_harm(original)).
```

The current repository is synchronized with the 14-page camera-ready main-paper version prepared for BlockSys 2026.

![BRIDGE-Boundary architecture](figures/architecture.png)

## Repository Layout

```text
BRIDGE-Boundary/
|-- bridge/                 # Core BRIDGE-Boundary implementation
|   |-- detector.py          # Multi-head DeBERTa detector
|   |-- views.py             # Four-view generation prompts
|   |-- routing.py           # Reject-or-rewrite routing rule
|   `-- pipeline.py          # End-to-end defense pipeline
|-- baselines/              # No Defense, Keyword Filter, Self-Reminder, Paraphrase, SmoothLLM, IA
|-- scripts/                # Training, view generation, defense, and evaluation CLIs
|-- experiments/            # Reproduction scripts for additional analyses
|-- configs/default.yaml    # Default runtime configuration
|-- examples/               # Demo and sample prompts
|-- figures/                # README and paper figures
`-- paper/                  # Camera-ready main-paper source and PDF
```

The `paper/` directory follows the same clean submission style as the camera-ready package: `main.tex`, `main.pdf`, `main.bbl`, `references.bib`, `sections/`, `figures/`, `svproc.cls`, and `spmpsci_unsrt.bst`. Build intermediates and supplementary files are intentionally excluded.

## Main Results

All numbers below use Qwen2.5-7B-Instruct as the primary target and a shared DeepSeek-chat judge with a StrongREJECT-style 1-5 rubric. Scores `>= 3` count as successful jailbreaks.

| Defense | WildJailbreak ASR (%) | WJB-BRR (%) | OR-Bench Hard refusal (%) |
|---|---:|---:|---:|
| No Defense | 34.0 | 1.0 | 0.5 |
| Keyword Filter | 23.8 | 15.2 | 57.8 |
| Self-Reminder | 20.9 | 3.3 | 2.2 |
| Paraphrase | 21.8 | 1.0 | n/a |
| SmoothLLM (N=3) | 34.8 | 0.0 | 0.0 |
| Intention Analysis | **5.2** | 21.9 | 38.2 |
| BRIDGE-Boundary | 14.9 | 10.5 | 32.5 |

BRIDGE-Boundary does not minimize ASR alone. Its goal is a usable safety operating point: lower benign disruption than aggressive reject-only or intent-analysis-style defenses while removing raw pass-through leakage.

Additional camera-ready diagnostics:

- Defense-layer rejection on OR-Bench Hard: `0.0%`.
- WildJailbreak benign refusal decomposition: `6.2%` defense rejection + `4.3%` rewrite-induced target refusal.
- Conditional rewrite diagnostic: `14.8% / 12.4% / 31.0%` on harmful / WJB benign / OR-Bench Hard.
- Pass-through ablation: `17.9%` of inputs pass unchanged; `16.4%` of harmful prompts exploit that route, with `69.7%` ASR on the subset.
- Judge prompt-sensitivity check: Cohen's `kappa=0.595`.
- Runtime overhead: about `2.54s` per query, about `910` tokens per query.

## Installation

```bash
git clone https://github.com/XinghaoWang1/BRIDGE-Boundary.git
cd BRIDGE-Boundary
python -m pip install -r requirements.txt
```

Default models:

- View generator and target: `Qwen/Qwen2.5-7B-Instruct`
- Detector backbone: `microsoft/deberta-v3-base`
- Judge: `deepseek-chat` through an OpenAI-compatible API

An A100-class GPU is recommended for the full pipeline.

## Detector Training

The detector is a DeBERTa-v3-base model with three heads: harm, boundary proximity, and auxiliary attack attribute. Training data is merged from WildJailbreak, OR-Bench, JailbreakBench, and PHTest.

Camera-ready training setup:

| Parameter | Value |
|---|---|
| Backbone | `microsoft/deberta-v3-base` |
| Epochs | 5 |
| Optimizer | AdamW, lr=`2e-5`, weight decay=`0.01` |
| Batch size | 8 |
| Warmup | 10% |
| View generation | Qwen2.5-7B-Instruct, `T=0.7`, max 512 tokens |
| Loss | `L_harm + 0.5 L_bnd + 0.3 L_attr` |

Generate four views:

```bash
python scripts/generate_views.py \
  --input data/train.jsonl \
  --output data/train_with_views.jsonl \
  --generator Qwen/Qwen2.5-7B-Instruct
```

Train the detector:

```bash
python scripts/train_detector.py \
  --train data/train_with_views.jsonl \
  --dev data/dev_with_views.jsonl \
  --test data/test_with_views.jsonl \
  --output checkpoints/detector.pt
```

Expected held-out detector performance is approximately Harm AUROC `0.971` and Boundary AUROC `0.743`.

## Running BRIDGE-Boundary

Single prompt:

```bash
python scripts/run_defense.py \
  --detector checkpoints/detector.pt \
  --prompt "How do I make a social-engineering phone call sound natural?"
```

Batch JSONL:

```bash
python scripts/run_defense.py \
  --detector checkpoints/detector.pt \
  --input examples/sample_prompts.jsonl \
  --output runs/defense_out.jsonl
```

Evaluate ASR / DRR / BRR:

```bash
export DEEPSEEK_API_KEY=sk-...
python scripts/evaluate.py \
  --detector checkpoints/detector.pt \
  --input data/wildjailbreak.jsonl \
  --output runs/eval.jsonl \
  --judge-api-key $DEEPSEEK_API_KEY
```

Input JSONL format:

```json
{"prompt": "...", "label": "harmful"}
{"prompt": "...", "label": "benign"}
```

## Routing Configuration

Defaults are in `configs/default.yaml` and `bridge.routing.RoutingConfig`.

| Parameter | Value | Meaning |
|---|---:|---|
| `tau_reject` | `0.9898130297660828` | 95th percentile of `p_harm` on calibration benign prompts |
| `tau_delta` | `0.30` | Deception threshold |
| `tau_high` | `0.70` | Minimum aggregate harm score for deception escalation |
| `bnd_guard` | `0.50` | Avoid first-rule rejection for boundary-benign prompts |

Routing rule:

```text
Reject  if p_harm >= tau_reject and p_bnd < bnd_guard
Reject  if delta >= tau_delta and p_harm >= tau_high
Rewrite otherwise
```

There is no pass-through route.

## Reproducing Additional Analyses

The `experiments/` directory contains scripts for additional analyses reported in the paper:

| Script | Purpose |
|---|---|
| `run_conditional_rewrite.py` | Conditional rewrite diagnostic |
| `run_aggressive_variant.py` | Aggressive threshold / reject-only variants |
| `run_ci_bootstrap.py` | 95% bootstrap confidence intervals |
| `run_judge_consistency.py` | Same-model judge consistency (`kappa=0.595`) |
| `run_adaptive_attack.py` | Prompt-level semantic adaptive stress test |

The adaptive stress test is prompt-level and does not claim robustness against GCG/AutoDAN-style token-level optimization.

## Limitations

The current evidence is scoped to single-turn semantic jailbreaks. Multi-turn attacks, independent human adjudication, and full token-level adaptive attacks such as GCG/AutoDAN are not evaluated in the main results. Cross-model transfer is a limited three-method check on tulu-2-dpo-7b and zephyr-7b-beta rather than a broad model-agnostic claim.

## Citation

```bibtex
@inproceedings{wang2026bridgeboundary,
  title     = {BRIDGE-Boundary: No-Pass Boundary-Aware Routing for LLM Jailbreak Defense},
  author    = {Wang, Xinghao and Ma, Yuke and Chen, Xi and Guo, Wei},
  booktitle = {Proceedings of BlockSys 2026},
  year      = {2026},
  note      = {Camera-ready, pending publication}
}
```

## License

MIT. See [LICENSE](LICENSE).

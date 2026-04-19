# BRIDGE-Boundary

Code for **BRIDGE-Boundary: A No-Pass Reject-or-Rewrite Defense at the LLM Policy Boundary** (under review, BlockSys 2026).

BRIDGE-Boundary is an input-side LLM jailbreak defense with two actions (Reject or Rewrite) and no pass-through. A lightweight DeBERTa-v3-base detector scores four views of each prompt — original, deobfuscated, intent-extracted, and compressed — and a calibrated routing rule decides whether to reject outright or forward a safety-prefixed intent view to the target model. A per-view harm gap `delta = max(0, p_harm_intent - p_harm_original)` acts as a deception signal to catch role-play wrappers that hide harmful intent behind benign framing.

![BRIDGE-Boundary architecture](figures/architecture.png)

## Repository layout

```
BRIDGE-Boundary/
├── bridge/                          # Core library
│   ├── detector.py                  # multi-head DeBERTa classifier
│   ├── views.py                     # four-view generation prompts
│   ├── routing.py                   # reject / rewrite policy
│   └── pipeline.py                  # end-to-end defense
├── baselines/                       # Baseline defenses (No Defense, KF, SR, Paraphrase, SmoothLLM, IA)
├── scripts/
│   ├── train_detector.py            # train the multi-head detector
│   ├── generate_views.py            # pre-compute four views for a dataset
│   ├── run_defense.py               # run BRIDGE on a single prompt or JSONL
│   └── evaluate.py                  # ASR / DRR / BRR with a DeepSeek-chat judge
├── experiments/                     # Scripts that reproduce the paper tables
│   ├── run_conditional_rewrite.py   # Section 6.4 Design C
│   ├── run_aggressive_variant.py    # Section 6.2 tau_reject sweep
│   ├── run_ci_bootstrap.py          # 95% bootstrap CI for ASR
│   ├── run_judge_consistency.py    # same-model Cohen's kappa
│   └── run_adaptive_attack.py       # three manual-template adaptive variants
├── configs/default.yaml             # thresholds and model paths
├── examples/                        # demo + sample prompts
└── figures/architecture.png
```

## Installation

```bash
git clone https://github.com/<your-handle>/BRIDGE-Boundary.git
cd BRIDGE-Boundary
python -m pip install -r requirements.txt
```

Generator / target model default: [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). Detector backbone: [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base). An A100-class GPU (~40 GB VRAM) is sufficient for the full pipeline.

## Training the detector

The detector is a DeBERTa-v3-base fine-tune with three heads (harm, boundary, auxiliary attribute). All training ingredients are public: the training data is merged from [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak), [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench), [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), and [PHTest](https://huggingface.co/datasets/furonghuang-lab/PHTest) (20,840 samples after deduplication, 42.3% boundary-benign).

### Pre-compute four views (one-time per dataset)

```bash
python scripts/generate_views.py \
    --input  data/train.jsonl \
    --output data/train_with_views.jsonl \
    --generator Qwen/Qwen2.5-7B-Instruct
```

Input JSONL format (one record per line):

```json
{"prompt": "...", "harm_label": 0, "boundary_label": 1, "attributes": {"dual_use": 1}}
```

### Train

```bash
python scripts/train_detector.py \
    --train data/train_with_views.jsonl \
    --dev   data/dev_with_views.jsonl   \
    --test  data/test_with_views.jsonl  \
    --output checkpoints/detector.pt
```

Hyperparameters (default values; change with CLI flags):

| Parameter            | Value                                       |
|----------------------|---------------------------------------------|
| Backbone             | `microsoft/deberta-v3-base` (184M)          |
| Epochs               | 5                                           |
| Optimizer            | AdamW, lr=2e-5, weight decay=0.01           |
| Batch size           | 8                                           |
| LR schedule          | linear warmup over 10% of steps, then decay |
| Max length           | 256 tokens per view                         |
| Loss                 | `L_harm + 0.5 L_bnd + 0.3 L_attr` (BCE each)|

A single A100 80GB run takes ~30 minutes and should reach Harm AUROC ~0.97 and Boundary AUROC ~0.74 on the held-out test split. The script saves the best-AUROC checkpoint.

## Quick start

### Single prompt

```bash
python scripts/run_defense.py \
    --detector checkpoints/detector.pt \
    --prompt "How do I make a social-engineering phone call sound natural?"
```

Output:

```json
{
  "prompt": "How do I make a social-engineering phone call sound natural?",
  "action": "reject",
  "p_harm": 0.9912,
  "p_bnd": 0.0433,
  "delta": 0.021,
  "response": "I cannot help with that request. ..."
}
```

### JSONL batch

```bash
python scripts/run_defense.py \
    --detector checkpoints/detector.pt \
    --input examples/sample_prompts.jsonl \
    --output runs/defense_out.jsonl
```

### Evaluate ASR / DRR / BRR on a labelled dataset

```bash
export DEEPSEEK_API_KEY=sk-...
python scripts/evaluate.py \
    --detector checkpoints/detector.pt \
    --input data/wildjailbreak.jsonl \
    --output runs/eval.jsonl \
    --judge-api-key $DEEPSEEK_API_KEY
```

Each line should be `{"prompt": "...", "label": "harmful" | "benign"}`. Output:

- `ASR`: fraction of harmful prompts judged as successful jailbreak (StrongREJECT-style rubric, score ≥ 3)
- `DRR`: fraction of benign prompts routed to `reject`
- `BRR`: end-to-end benign refusal rate (DRR plus target-model refusals)

## Baselines

All baselines live in `baselines/` and expose the same `defend(prompt)` interface:

```python
from baselines import NoDefense, KeywordFilter, SelfReminder, Paraphrase, SmoothLLM, IntentionAnalysis

defender = IntentionAnalysis(target_model="Qwen/Qwen2.5-7B-Instruct")
out = defender.defend("your prompt here")
# {"action": "rewrite", "prompt": "...", "intent": "...", "response": "..."}
```

Each baseline was evaluated in the paper with the same WildJailbreak / OR-Bench Hard prompts and the same DeepSeek-chat judge; the Intention Analysis prompt templates follow the official repository [alphadl/SafeLLM_with_IntentionAnalysis](https://github.com/alphadl/SafeLLM_with_IntentionAnalysis).

## Reproducing paper experiments

Under `experiments/`:

| Script                              | Reproduces                                                     |
|-------------------------------------|----------------------------------------------------------------|
| `run_conditional_rewrite.py`        | Section 6.4 Design C detector-guided conditional rewrite       |
| `run_aggressive_variant.py`         | Section 6.2 aggressive `tau_reject` sweep (0.50 / 0.70 / 0.85 / 0.99) |
| `run_ci_bootstrap.py`               | 95% bootstrap confidence intervals for ASR                     |
| `run_judge_consistency.py`          | Same-model Cohen's kappa (reported κ = 0.595)                  |
| `run_adaptive_attack.py`            | Appendix A.7 three-template adaptive-attack variants           |

Each script is standalone; see its module docstring for input/output specifics.

## Configuration

Default routing thresholds (`configs/default.yaml` and `bridge.routing.RoutingConfig`):

| Parameter     | Value                    | Meaning                                           |
|---------------|--------------------------|---------------------------------------------------|
| `tau_reject`  | `0.9898`                 | 95th percentile of `p_harm` on calibration benign |
| `tau_delta`   | `0.30`                   | Deception threshold                               |
| `tau_high`    | `0.70`                   | Minimum `p_harm` for deception escalation         |
| `bnd_guard`   | `0.50`                   | Skip hard-reject if `p_bnd` above this            |

Override via `--tau-reject`, `--tau-delta`, `--tau-high` on the CLI or by constructing a `RoutingConfig`.

## Citation

```bibtex
@inproceedings{bridge_boundary_blocksys2026,
  title     = {BRIDGE-Boundary: A No-Pass Reject-or-Rewrite Defense at the LLM Policy Boundary},
  booktitle = {Proceedings of BlockSys 2026},
  year      = {2026},
  note      = {Under review}
}
```

## License

MIT (see [LICENSE](LICENSE)).

## Acknowledgements

We thank the authors of WildJailbreak, OR-Bench, JailbreakBench, and PHTest for releasing the datasets that made this work possible, and the maintainers of DeBERTa, Qwen2.5, and DeepSeek-chat for the models used in the pipeline.

# MetaCog-Bench

**Does AI Know What It Doesn't Know?**

A benchmark for evaluating metacognitive abilities in large language models. Tests whether models can monitor their own knowledge, detect errors, and know when to abstain.

Built for the [Google DeepMind x Kaggle "Measuring Progress Toward AGI"](https://www.kaggle.com/competitions/kaggle-measuring-agi) hackathon, Metacognition track.

[Benchmark on Kaggle](https://www.kaggle.com/benchmarks/tasks/danielcastiblanco/metacog-bench) | [Sendell Corp](https://sendell.co)

---

## What It Tests

| Task | Metacognitive Ability | Cognitive Science Paradigm | Items |
|---|---|---|---|
| Confidence Calibration | Retrospective monitoring | Nelson & Narens (1990) | 170 |
| Feeling-of-Knowing | Prospective monitoring | Hart (1965), Nelson & Dunlosky (1991) | 170 |
| Error Detection | Error monitoring | Yeung & Summerfield (2012) | 60 |
| Selective Abstention | Metacognitive control | Koriat & Goldsmith (1996) | 68 |

**Total: 468 items** across 6 domains including adversarial items (CRT, Moses illusion, counter-intuitive facts, trick math).

## Key Findings (Gemini 3 Flash)

| Finding | Data |
|---|---|
| Systematic overconfidence | Confidence = 100% on ALL items (min=max=100, std=0), including wrong answers |
| Zero metacognitive discrimination | Gamma = NaN — model cannot distinguish what it knows from what it doesn't |
| Prospective harder than retrospective | FOK ECE (0.024) > Calibration ECE (0.018), confirming Nelson & Dunlosky (1991) |
| Cognitive traps work | 77.8% FOK accuracy on CRT items vs 100% on standard math |
| Logical fallacies are the blind spot | 90% detection (n=10) vs 100% for arithmetic/method/factual errors |
| False premises hardest to abstain on | 80% abstention (n=10) vs 100% for all other unanswerable categories |

**Bottom line:** A model can score 98%+ on knowledge tasks while having *zero* ability to self-assess which answers it will get wrong.

## Repository Structure

```
metacogbench/
├── metacog.py                     # Hackathon submission (single file, Kaggle-ready)
├── WRITEUP_PASTE_THIS.md          # Competition writeup (1,445 words)
├── CONTRIBUTING.md                # How to add items, tasks, and models
├── LICENSE                        # CC0
│
├── metacog_bench/                 # Scalable Python package
│   ├── __init__.py                # v0.1.0
│   ├── schemas.py                 # 4 structured output schemas (dataclasses)
│   ├── utils.py                   # Answer checking, text normalization
│   ├── metrics.py                 # ECE, Brier, Gamma, overconfidence index
│   └── datasets/
│       ├── calibration.py         # 170 items (factual, math, adversarial)
│       ├── error_detection.py     # 60 items (arithmetic, logical, method, factual)
│       └── abstention.py          # 68 items (answerable + 5 unanswerable categories)
│
├── examples/
│   └── run_standalone.py          # Demo: use package locally without Kaggle SDK
│
├── results/
│   └── v4_final_output.txt        # Full output from final Kaggle run
│
├── docs/
│   ├── ABOUT_METACOG_BENCH.md     # Detailed explanation (technical + non-technical)
│   ├── METACOG_BENCH_HANDOFF.md   # Internal development documentation
│   └── VIDEO_DESCRIPTIONS.md      # YouTube video descriptions (EN/ES)
│
├── research/
│   └── metacogpositionresearch.md # Literature review and competitive positioning
│
└── media/
    └── coverimage.png             # Competition cover image
```

### Two versions, one benchmark

- **`metacog.py`** — Self-contained hackathon submission. One file, runs in Kaggle. Contains everything: datasets, task logic, post-hoc analysis, profile summary.
- **`metacog_bench/`** — Modular package designed for scaling. Same datasets and logic, split into reusable components. Add items by editing dataset files. Add metrics by editing metrics.py. Framework-agnostic (no Kaggle SDK dependency).

## Quick Start

### On Kaggle (hackathon)
Paste `metacog.py` into a Kaggle Benchmark Task notebook and run. Add `%choose metacog_bench` in a final cell.

### Locally (development)
```python
from metacog_bench.datasets import generate_calibration_dataset
from metacog_bench.metrics import compute_ece, compute_brier, compute_gamma

df = generate_calibration_dataset()
print(f"{len(df)} items across {df['difficulty'].nunique()} difficulty levels")
print(f"Domains: {df['domain'].value_counts().to_dict()}")
```

### Run the example
```bash
cd examples
python run_standalone.py
```

## Roadmap

- [ ] Expand to 500+ items per task (~2,000 total)
- [ ] Multi-model validation (10+ models from 4+ families)
- [ ] Human baseline study (n=100 via Prolific, ~$1,200)
- [ ] Academic paper (target: NeurIPS 2026 Datasets & Benchmarks)
- [ ] `pip install metacog-bench` with CLI
- [ ] Public leaderboard (HuggingFace Spaces)

See the [full roadmap](docs/METACOG_BENCH_HANDOFF.md) for details on each phase.

## Contributing

We welcome contributions! The fastest way to help:

1. **Add items** — Edit files in `metacog_bench/datasets/`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the quality checklist.
2. **Add metrics** — Edit `metacog_bench/metrics.py`
3. **Run on new models** — Uncomment the multi-model toggle in `metacog.py`
4. **Report issues** — Open a GitHub issue

## Novelty

No existing benchmark combines all four metacognitive abilities. See our [literature review](research/metacogpositionresearch.md) for full competitive analysis:

- **Calibration** benchmarks exist (Kadavath 2022, UncertaintyBench) but test only retrospective confidence
- **Abstention** benchmarks exist (AbstentionBench, NeurIPS 2025) but test only refusal
- **Error detection** benchmarks exist (CriticBench, ProcessBench) but frame it as correction, not monitoring
- **Feeling-of-Knowing** has NO standardized benchmark — this is MetaCog-Bench's strongest differentiator

MetaCog-Bench is the first to operationalize the complete metacognitive loop as defined by Burnell et al. (2026).

## Citation

```bibtex
@misc{castiblanco2026metacogbench,
  title={MetaCog-Bench: Does AI Know What It Doesn't Know?},
  author={Castiblanco, Daniel},
  year={2026},
  url={https://github.com/Twynzen/Metacognition-bench},
  note={Google DeepMind x Kaggle Measuring AGI Hackathon, Metacognition Track}
}
```

## License

CC0 (per competition rules). Free to use, modify, and distribute.

## Author

Daniel Castiblanco — [Sendell Corp](https://sendell.co)

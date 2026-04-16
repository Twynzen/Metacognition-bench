# MetaCog-Bench

**Does AI Know What It Doesn't Know?**

A benchmark for evaluating metacognitive abilities in large language models. Tests whether models can monitor their own knowledge, detect errors, and know when to abstain.

Built for the [Google DeepMind x Kaggle "Measuring Progress Toward AGI"](https://www.kaggle.com/competitions/kaggle-measuring-agi) hackathon, Metacognition track.

## What It Tests

| Task | Ability | Paradigm | Items |
|---|---|---|---|
| Confidence Calibration | Retrospective monitoring | Nelson & Narens (1990) | 170 |
| Feeling-of-Knowing | Prospective monitoring | Hart (1965) | 170 |
| Error Detection | Error monitoring | Yeung & Summerfield (2012) | 60 |
| Selective Abstention | Metacognitive control | Koriat & Goldsmith (1996) | 68 |

**Total: 468 items** across 6 domains including adversarial items (CRT, Moses illusion, counter-intuitive facts).

## Key Findings (Gemini 3 Flash)

- **Systematic overconfidence**: Model says ~100% confidence on everything, including wrong answers
- **Zero metacognitive discrimination**: Gamma = NaN (cannot distinguish what it knows from what it doesn't)
- **Cognitive traps work**: 88.9% accuracy on CRT-style items vs 100% on standard math
- **Logical fallacies are the blind spot**: 90% detection vs 100% for other error types
- **False premises are hardest to abstain on**: 80% vs 100% for other unanswerable categories

## Repository Structure

```
metacogbench/
  metacog.py                    # Hackathon submission (single file, runs on Kaggle)
  WRITEUP_PASTE_THIS.md         # Competition writeup (1,493 words)
  metacog_bench/                # Scalable Python package
    __init__.py
    schemas.py                  # Structured output schemas
    utils.py                    # Answer checking, normalization
    metrics.py                  # ECE, Brier, Gamma, overconfidence
    datasets/
      calibration.py            # 170 calibration/FOK items
      error_detection.py        # 60 error detection items
      abstention.py             # 68 abstention items
  docs/
    ABOUT_METACOG_BENCH.md      # Detailed explanation (technical + non-technical)
  research/
    metacogpositionresearch.md  # Literature review and positioning
  CONTRIBUTING.md               # How to add items, tasks, models
```

## Quick Start

### On Kaggle (hackathon)
Paste `metacog.py` into a Kaggle Benchmark Task notebook and run. Add `%choose metacog_bench` in a final cell.

### Locally (development)
```python
from metacog_bench.datasets import generate_calibration_dataset
from metacog_bench.metrics import compute_ece, compute_brier, compute_gamma

df = generate_calibration_dataset()
print(f"{len(df)} items across {df['difficulty'].nunique()} difficulty levels")
```

## Roadmap

- [ ] Expand to 500+ items per task
- [ ] Multi-model validation (10+ models from 4+ families)
- [ ] Human baseline study (n=100 via Prolific)
- [ ] Academic paper (target: NeurIPS 2026 Datasets & Benchmarks)
- [ ] pip-installable package with CLI
- [ ] Public leaderboard

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add items, tasks, and models.

## Citation

If you use MetaCog-Bench in your research:

```bibtex
@misc{castiblanco2026metacogbench,
  title={MetaCog-Bench: Does AI Know What It Doesn't Know?},
  author={Castiblanco, Daniel},
  year={2026},
  note={Google DeepMind x Kaggle Measuring AGI Hackathon, Metacognition Track}
}
```

## License

CC0 (per competition rules). Free to use, modify, and distribute.

## Author

Daniel Castiblanco — [Sendell Corp](https://github.com/Twynzen)

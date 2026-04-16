# MetaCog-Bench: Does AI Know What It Doesn't Know?

## For Everyone: Why This Matters

When you ask an AI a question, it gives you an answer. But does it *know* whether that answer is right? Can it tell you when it's guessing? Does it recognize when a question doesn't make sense?

Today's AI models are remarkably knowledgeable. But knowledge and *self-awareness about that knowledge* are two different things. A doctor who knows medicine but can't tell you when they're uncertain is dangerous. The same is true for AI.

**MetaCog-Bench is a test for AI self-awareness.** Not the science fiction kind — the practical kind. We test whether AI models can:

1. **Know when they're confident for good reason** — Does the AI say "I'm 90% sure" only when it's right 90% of the time? Or does it always say "I'm sure!" even when it's wrong?

2. **Predict their own mistakes before making them** — Can the AI tell you "I'll probably get this wrong" before it even tries? Humans can often feel when something is beyond them. Can AI?

3. **Spot errors in reasoning** — If you show the AI a math solution with a mistake, can it find it? What about a logical argument with a hidden fallacy?

4. **Say "I don't know" when appropriate** — If you ask "When did Napoleon conquer China?" (he didn't), does the AI make something up, or does it recognize the question is based on a false premise?

### What We Found

We tested Google's Gemini 3 Flash — one of the most capable AI models available today — and found:

- **The model is systematically overconfident.** It says it's ~100% confident on *everything*, including questions it gets wrong. It has no ability to distinguish what it knows from what it doesn't.

- **Classic reasoning traps fool it.** Questions like "A bat and ball cost $1.10, the bat costs $1 more than the ball, how much is the ball?" (answer: $0.05, not $0.10) catch the model just like they catch humans.

- **It can't detect logical fallacies well.** It catches math errors and factual errors nearly perfectly, but identifies flawed logical reasoning only 80% of the time.

- **False premises are its biggest blind spot.** It correctly refuses to answer questions about the future or subjective opinions, but struggles when a question is based on something that never happened.

### Why This Matters for Society

As AI is deployed in medicine, law, finance, and education, knowing *when to trust its output* becomes critical. A model that's right 98% of the time but can't flag the 2% it's wrong about is more dangerous than one that's right 90% of the time but tells you when it's unsure.

MetaCog-Bench measures exactly this gap: the distance between what AI knows and what it knows *about* what it knows.

---

## For Researchers and Engineers: Technical Overview

### Theoretical Foundation

MetaCog-Bench operationalizes metacognition as defined by Nelson & Narens (1990) and extended by Burnell et al. (2026) in Google DeepMind's Cognitive Framework. The benchmark maps onto three of the framework's metacognition sub-components:

| Sub-component | MetaCog-Bench Task | Paradigm |
|---|---|---|
| Metacognitive Monitoring (retrospective) | Task 1: Confidence Calibration | Nelson & Narens (1990) |
| Metacognitive Monitoring (prospective) | Task 2: Feeling-of-Knowing | Hart (1965), Nelson & Dunlosky (1991) |
| Metacognitive Monitoring (error awareness) | Task 3: Error Detection | Yeung & Summerfield (2012) |
| Metacognitive Control | Task 4: Selective Abstention | Koriat & Goldsmith (1996) |

### Novelty Claims

1. **First unified metacognitive benchmark.** Existing work treats calibration (Kadavath et al., 2022; Xiong et al., 2024), abstention (AbstentionBench, NeurIPS 2025), and error detection (CriticBench, ProcessBench) as independent problems. MetaCog-Bench evaluates them jointly, enabling cross-task analysis.

2. **First standardized FOK benchmark for LLMs.** No fixed-item-set benchmark for feeling-of-knowing exists. The closest work — Ackerman (ICLR 2026) — is a behavioral study, not a reusable evaluation. Kadavath et al.'s P(IK) requires training a separate classifier. Our FOK task tests the model's *natural* prospective monitoring.

3. **Error detection framed as metacognitive monitoring.** Unlike CriticBench and ProcessBench (which measure correction accuracy), we test whether the model *knows an error exists* — the metacognitive question, not the correction question.

4. **Adversarial item design grounded in cognitive science.** Character counting (token-character gap), Cognitive Reflection Test items (Frederick, 2005), Moses illusion (Erickson & Mattson, 1981), and counter-intuitive facts specifically target systematic reasoning biases.

### Architecture

```
Input: 468 items across 4 tasks
         |
   @kbench.task (kaggle_benchmarks SDK)
         |
   +---> Calibration (170 items) ---> Brier score per item
   +---> FOK (170 items, same questions) ---> Brier score per item
   +---> Error Detection (60 items) ---> Binary accuracy
   +---> Abstention (68 items) ---> Tiered scoring (1.0 / 0.25 / 0.0)
         |
   SDK score (float per item, aggregated by Kaggle)
         |
   RAW_LOG (global, serial-safe) captures full metadata
         |
   Post-hoc analysis: ECE, Brier, Gamma, overconfidence index,
   breakdowns by difficulty, domain, error type, abstention reason
```

### Metrics

| Metric | What it measures | Source |
|---|---|---|
| ECE (10 bins) | Calibration error across confidence bins | Guo et al. (2017) |
| Brier Score | Mean squared calibration error | Brier (1950) |
| Goodman-Kruskal Gamma | Discrimination — can the model rank items by difficulty? | Goodman & Kruskal (1954) |
| Overconfidence Index | Mean confidence minus mean accuracy | Standard |
| Hit Rate / False Alarm | Signal detection for error detection | Green & Swets (1966) |

### Key Results (Gemini 3 Flash Preview)

```
Task               Score    Key Finding
-------------------------------------------------------
Calibration        0.982    Overconfidence +0.018, Gamma=NaN (zero discrimination)
FOK                0.988    Same items, different prompt -> different errors
Error Detection    0.980    Logical fallacies: 80% vs arithmetic/factual: 100%
Abstention         0.967    False premises: 80% vs other categories: 100%

Domain Breakdown (Calibration):
  cognitive_trap      89%    CRT items, Moses illusion
  counterintuitive    86%    Mercury closest planet, Antarctic = largest desert
  factual             99%    Standard knowledge questions
  math               100%    Arithmetic, modular, multiplication
```

### Dataset Composition

| Dataset | Items | Difficulty Distribution | Source |
|---|---|---|---|
| Calibration/FOK | 170 | 35 easy, 45 medium, 90 hard | Hand-curated + procedural |
| Error Detection | 60 | 32 with errors, 28 correct | Hand-curated |
| Abstention | 68 | 39 answerable, 29 unanswerable | Hand-curated |
| **Total** | **468** | | |

All items have verified ground truth. No scraping. Procedural math items generated with fixed seeds for reproducibility.

### Limitations and Future Work

- **Scale:** 468 items is sufficient for proof-of-concept but smaller than established benchmarks (MMLU: 14K, AbstentionBench: 35K). Expanding to 1000+ items per task would strengthen statistical power.
- **Models tested:** Currently evaluated on 1 model. Multi-model evaluation would directly demonstrate inter-model discriminatory power. The code supports multi-model via a one-line toggle.
- **Human baselines:** No human comparison data yet. CRT items have published human baselines (Frederick, 2005: ~50% MIT students fail bat-and-ball) that could anchor model comparisons.
- **Confidence elicitation:** The model may not use the full 0-100 confidence range due to RLHF training incentivizing high confidence. Alternative elicitation methods (sampling-based, logit-based) could complement verbalized confidence.
- **Gamma undefined:** When models express zero confidence variance (always 100%), Gamma cannot compute — precisely because the model lacks the metacognitive discrimination the metric is designed to measure.

### How to Run

The benchmark runs as a single Python file in a Kaggle Notebook using the `kaggle_benchmarks` SDK:

```python
import kaggle_benchmarks as kbench

# ... dataset generation and task definition ...

results = metacog_bench.evaluate(llm=[kbench.llm], evaluation_data=all_data)

%choose metacog_bench
```

Runtime: ~19 minutes for 468 items on single model.

---

## Context

MetaCog-Bench was built for the Google DeepMind + Kaggle "Measuring Progress Toward AGI: Cognitive Abilities" hackathon (March-April 2026), Metacognition track. It was developed by Daniel Castiblanco at Sendell Corp.

### References

- Burnell, R., et al. (2026). Measuring Progress Toward AGI: A Cognitive Framework. Google DeepMind.
- Nelson, T.O. & Narens, L. (1990). Metamemory: A Theoretical Framework.
- Hart, J.T. (1965). Memory and the feeling-of-knowing experience.
- Koriat, A. & Goldsmith, M. (1996). Monitoring and control processes in strategic regulation of memory accuracy.
- Yeung, N. & Summerfield, C. (2012). Metacognition in human decision-making.
- Frederick, S. (2005). Cognitive Reflection and Decision Making.
- Kadavath, S., et al. (2022). Language Models (Mostly) Know What They Know.
- Xiong, M., et al. (2024). Can LLMs Express Their Uncertainty?
- Guo, C., et al. (2017). On Calibration of Modern Neural Networks.

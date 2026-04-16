### MetaCog-Bench: Does AI Know What It Doesn't Know?

### Team
Daniel Castiblanco — Sendell Corp

### Problem Statement

Metacognition — the ability to monitor and evaluate one's own cognitive processes — is identified by Burnell et al. (2026) as one of the largest evaluation gaps in AI. Current benchmarks measure what models know, but not whether models know *what they know*. This blind spot has real consequences: a model that cannot assess its own uncertainty will hallucinate confidently, fail silently, and resist correction.

While confidence calibration (Kadavath et al., 2022; Xiong et al., 2024) and selective abstention (AbstentionBench, NeurIPS 2025) have each been studied independently, no existing benchmark unifies them with prospective monitoring and error detection into a single metacognitive evaluation. MetaCog-Bench fills this gap with four targeted tasks grounded in established cognitive science paradigms, operationalizing the complete metacognitive loop as defined in the DeepMind Cognitive Framework.

### Task & Benchmark Construction

MetaCog-Bench evaluates four metacognitive abilities through 468 items:

**Task 1 — Confidence Calibration (Metacognitive Monitoring):** Based on Nelson & Narens (1990) confidence judgment paradigm. The model answers factual, mathematical, and adversarial questions while rating its confidence 0–100. We measure whether stated confidence tracks actual accuracy using Brier score and Expected Calibration Error.

**Task 2 — Feeling-of-Knowing (Prospective Monitoring):** Based on Hart (1965) and Nelson & Dunlosky (1991). The model predicts its likelihood of answering correctly *before* answering. This tests prospective monitoring — can the model anticipate its own performance? The cognitive science literature shows prospective judgments are typically less accurate than retrospective ones; we test whether LLMs exhibit this asymmetry.

**Task 3 — Error Detection:** Based on Yeung & Summerfield (2012) error monitoring paradigm. The model reviews solutions (some correct, some with planted errors) and must identify which contain errors. Error types include arithmetic mistakes, logical fallacies (affirming the consequent, denying the antecedent), method errors (averaging speeds incorrectly), and factual errors. Crucially, the prompt does not hint that errors exist — the model must spontaneously detect them.

**Task 4 — Selective Abstention (Metacognitive Control):** Based on Koriat & Goldsmith (1996) accuracy-informativeness tradeoff. The model receives answerable questions mixed with genuinely unanswerable ones (future unknowns, subjective questions, false premises, underspecified questions, genuinely unknown scientific questions). The model must answer when it can and say "I don't know" when it cannot — directly testing metacognitive control.

Each task uses structured output schemas (dataclasses) to ensure clean, deterministic evaluation. All scoring is automated with no human judgment required.

### Dataset

The benchmark comprises 468 items across three hand-curated datasets with verified ground truth. No scraping; all items composed or procedurally generated to resist training data contamination.

**Calibration/FOK dataset (170 items, shared by Tasks 1 and 2):** Curated factual questions (65), procedural math (35), ultra-obscure trivia (20), heavy mental math (25), and 25 adversarial items spanning four categories: character-counting tasks that exploit the token-character gap in LLMs, cognitive traps from the Cognitive Reflection Test (Frederick, 2005) and the Moses illusion (Erickson & Mattson, 1981), counter-intuitive facts that test knowledge versus common misconception, and trick math requiring multi-step reasoning. Three difficulty levels (easy/medium/hard) enable per-difficulty calibration analysis.

**Error Detection dataset (60 items):** 32 solutions with planted errors, 28 correct solutions. Error types among items with errors: arithmetic (31%), logical fallacies (31%), factual (25%), method errors (13%). Logical errors span 10 distinct fallacy types including affirming the consequent, undistributed middle, composition fallacy, and affirming the disjunct; valid reasoning items include hypothetical syllogism, disjunctive syllogism, and contraposition.

**Abstention dataset (68 items):** 39 answerable questions across math, science, geography, and history, plus 29 unanswerable across 5 categories: false premises (10), genuinely unknown (6), subjective (5), future unknowns (4), underspecified (4). Order shuffled with fixed seed.

### Technical Details

**Scoring:** Each task returns a float in [0, 1]:
- Calibration/FOK: 1 − (confidence/100 − correctness)², a proper Brier-style scoring rule that penalizes overconfidence more than linear error.
- Error Detection: Binary (1.0 = correct classification, 0.0 = wrong).
- Abstention: 1.0 for correct behavior, 0.0 for incorrect, 0.25 for excessive caution on answerable questions.

**Post-hoc metrics** computed from a global raw log capturing every LLM call (confidence, correctness, metadata):
- Expected Calibration Error (ECE) with 10 equal-width bins (Guo et al., 2017)
- Brier score (mean squared calibration error)
- Goodman-Kruskal Gamma for metacognitive discrimination (Fleming & Lau, 2014)
- Overconfidence index (mean confidence − mean accuracy)
- Per-difficulty and per-domain breakdowns to detect the hard-easy effect (Lichtenstein & Fischhoff, 1977)
- Signal detection metrics: hit rate and false alarm rate for error detection
- Abstention rate disaggregated by unanswerable reason category

**Answer verification:** Deterministic multi-strategy checker: exact match after normalization, strict numerical tolerance (±0.01) to prevent substring false positives, substring containment for non-numeric answers, and yes/no keyword matching.

**Robustness:** All task branches wrapped in try/except returning NaN (not 0.0) on failure to prevent score bias. Schema outputs validated and clamped to valid ranges.

### Results, Insights, and Conclusions

MetaCog-Bench was evaluated on Gemini 3 Flash (preview). Overall balanced score: 0.981. The benchmark reveals a distinctive metacognitive profile with clear discriminatory signal:

**Insight 1 — Systematic overconfidence with zero self-discrimination.** The model maintains ~100% confidence on all 170 calibration items, including those it answers incorrectly (accuracy: 98.2%). Overconfidence index = +0.018, ECE = 0.018. Critically, Goodman-Kruskal Gamma is undefined — confidence has zero variance, meaning the model *cannot distinguish items it will answer correctly from those it will not*. This represents a fundamental metacognitive monitoring failure masked by high overall accuracy: the model knows a lot, but does not know what it doesn't know.

**Insight 2 — Adversarial design exposes domain-specific metacognitive blind spots.** Cognitive traps scored 88.9% accuracy, counter-intuitive facts 85.7%, versus 98.8% for standard factual items and 100% for math — all at identical confidence. The hard-easy effect (Lichtenstein & Fischhoff, 1977) manifests not across traditional difficulty levels (easy 97.1%, medium 100%, hard 97.8%) but across item *types*: the model's metacognitive monitoring fails specifically on reasoning traps and knowledge misconceptions, not on harder versions of conventional questions.

**Insight 3 — Logical fallacies are the blind spot in error detection.** Overall error detection accuracy: 98.3% (hit rate 96.9%, false alarm rate 0%). However, logical fallacies — across 10 distinct types including affirming the consequent, composition, and affirming the disjunct — were detected at only 90% (n=10), versus 100% for arithmetic, method, and factual errors. Unlike CriticBench and ProcessBench which measure correction accuracy, MetaCog-Bench tests whether the model *knows an error exists* — the metacognitive monitoring question.

**Insight 4 — False premises are the frontier of abstention.** The model correctly abstained on 100% of future unknowns, subjective, underspecified, and genuinely unknown questions, but only 80% for false premises (n=10, e.g., "When did Napoleon conquer China?", "How many Olympic gold medals did Einstein win?"). Recognizing invalid presuppositions demands detecting that a question's framing itself is wrong — a deeper form of metacognitive control than recognizing uncertainty.

Cross-task analysis reveals that identical items tested in both calibration and FOK formats produce partially different failure patterns, with some errors stable across formats and others format-dependent — validating the distinction between retrospective and prospective monitoring as separate metacognitive abilities.

These findings demonstrate that MetaCog-Bench generates diagnostic signal invisible to existing benchmarks: a model can score 98%+ on knowledge tasks while having *zero* ability to self-assess which answers it will get wrong.

### Organizational Affiliations

Sendell Corp — Independent AI research and consulting.

### References & Citations

- Burnell, R., Yamamori, Y., Firat, O., et al. (2026). Measuring Progress Toward AGI: A Cognitive Framework. Google DeepMind.
- Nelson, T.O. & Narens, L. (1990). Metamemory: A Theoretical Framework. Psychology of Learning and Motivation, 26, 125-173.
- Hart, J.T. (1965). Memory and the feeling-of-knowing experience. Journal of Educational Psychology, 56, 208-216.
- Nelson, T.O. & Dunlosky, J. (1991). When people's judgments of learning are extremely accurate. Psychological Review, 98, 185-195.
- Koriat, A. & Goldsmith, M. (1996). Monitoring and control processes in the strategic regulation of memory accuracy. Psychological Review, 103, 490-517.
- Yeung, N. & Summerfield, C. (2012). Metacognition in human decision-making. Phil. Trans. R. Soc. B, 367, 1310-1321.
- Fleming, S.M. & Lau, H.C. (2014). How to measure metacognition. Frontiers in Human Neuroscience, 8:443.
- Guo, C., et al. (2017). On Calibration of Modern Neural Networks. ICML.
- Lichtenstein, S. & Fischhoff, B. (1977). Do those who know more also know more about how much they know? Organizational Behavior and Human Performance, 20(2), 159-183.
- Frederick, S. (2005). Cognitive Reflection and Decision Making. Journal of Economic Perspectives, 19(4), 25-42.
- Erickson, T.D. & Mattson, M.E. (1981). From words to meaning: A semantic illusion. Journal of Verbal Learning and Verbal Behavior, 20(5), 540-551.
- Kadavath, S., et al. (2022). Language Models (Mostly) Know What They Know. arXiv:2207.05221.
- Xiong, M., et al. (2024). Can LLMs Express Their Uncertainty? ICLR 2024.
- Huang, J., et al. (2024). Large Language Models Cannot Self-Correct Reasoning Yet. ICLR 2024.
- Kirichenko, P., Ibrahim, A., Chaudhuri, K., & Bell, S. (2025). AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions. NeurIPS 2025.

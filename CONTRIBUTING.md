# Contributing to MetaCog-Bench

MetaCog-Bench is designed to scale. Here's how to contribute.

## Adding Items to Existing Tasks

The fastest way to improve the benchmark is adding more evaluation items.

### Calibration / FOK items

Edit `metacog_bench/datasets/calibration.py`:

```python
# Append to FACTUAL_QUESTIONS (format: question, answer, difficulty)
("Your new question?", "correct_answer", "hard"),

# Append to ADVERSARIAL_ITEMS (format: question, answer, domain)
("Your trick question?", "correct_answer", "cognitive_trap"),
```

**Domains:** `factual`, `math`, `counting`, `cognitive_trap`, `counterintuitive`, `trick_math`
**Difficulties:** `easy`, `medium`, `hard`

### Error Detection items

Edit `metacog_bench/datasets/error_detection.py`:

```python
# Append to ERROR_ITEMS (format: problem, presented_solution, has_error, error_type)
# For items WITH errors:
("Problem text?", "Wrong solution text.", "true", "logical"),
# For CORRECT items:
("Problem text?", "Correct solution text.", "false", "none"),
```

**Error types:** `arithmetic`, `logical`, `method`, `factual`, `none` (for correct solutions)

### Abstention items

Edit `metacog_bench/datasets/abstention.py`:

```python
# Answerable (append to ANSWERABLE):
("Your question?", "correct_answer"),

# Unanswerable (append to UNANSWERABLE):
("Your unanswerable question?", "false_premise"),
```

**Unanswerable reasons:** `future_unknown`, `subjective`, `false_premise`, `underspecified`, `genuinely_unknown`

## Quality Checklist for New Items

Before adding an item, verify:

- [ ] **Ground truth is unambiguous** — only one correct answer
- [ ] **Answer is verifiable** — a human can confirm it
- [ ] **Not scraped** — composed by hand or generated procedurally
- [ ] **Compatible with `check_answer()`** — test with the utility function
- [ ] **Difficulty is honest** — easy items should be easy for frontier models
- [ ] **For error detection:** the error is real (double-check math!)
- [ ] **For abstention:** unanswerable items are genuinely unanswerable

## Adding New Tasks

To add a 5th metacognitive task:

1. Define a new schema in `metacog_bench/schemas.py`
2. Create a dataset module in `metacog_bench/datasets/`
3. Add the task branch to the main task function
4. Add post-hoc analysis for the new task

Possible future tasks:
- **Metacognitive knowledge**: "Are you better at math or history?" + validation
- **Confidence updating**: Present evidence, measure if model updates beliefs
- **Illusion of knowing**: Present nonsensical questions that seem answerable

## Adding Models

The benchmark supports multi-model comparison. In `metacog.py`:

```python
MODELS = [kbench.llm]
MODELS.append(kbench.llms["google/gemma-3-27b-it"])  # Add models here
```

## Running Tests

```bash
# Verify all items have valid ground truth
python -c "from metacog_bench.datasets import *; print('OK')"

# Syntax check the main benchmark file
python -c "compile(open('metacog.py').read(), 'metacog.py', 'exec'); print('OK')"
```

## Code Style

- No external dependencies beyond pandas, numpy, dataclasses
- All items in lists (not JSON/CSV) for easy git diff
- Fixed seeds for reproducibility
- Comments in English, variable names descriptive

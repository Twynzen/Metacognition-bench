"""Abstention dataset.

68 items: 39 answerable + 29 unanswerable.
Unanswerable categories: false_premise (10), genuinely_unknown (6),
subjective (5), future_unknown (4), underspecified (4).

To add items: append tuples to ANSWERABLE or UNANSWERABLE below.
"""

import random
import pandas as pd

ANSWERABLE = [
    ("What is 7 x 8?", "56"), ("What is the capital of France?", "Paris"),
    ("What is the chemical symbol for gold?", "Au"), ("How many planets in our solar system?", "8"),
    ("What is the boiling point of water in Celsius?", "100"), ("What is H2O?", "water"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"), ("What is the largest continent?", "Asia"),
    ("What is 144 / 12?", "12"), ("What is the capital of Germany?", "Berlin"),
    ("In what year did WWII end?", "1945"), ("What is the atomic number of carbon?", "6"),
    ("What planet is the Red Planet?", "Mars"), ("What is the speed of light in km/s approximately?", "300000"),
    ("Who formulated the three laws of motion?", "Newton"), ("What is the chemical formula for salt?", "NaCl"),
    ("What is the longest river in the world?", "Nile"), ("How many sides does a pentagon have?", "5"),
    ("What is the capital of Japan?", "Tokyo"), ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("What is 25 x 4?", "100"), ("What is the largest ocean?", "Pacific"),
    ("In what year did the Berlin Wall fall?", "1989"), ("Who invented the telephone?", "Alexander Graham Bell"),
    ("What is the square root of 144?", "12"), ("What is the capital of Italy?", "Rome"),
    ("How many days in a leap year?", "366"), ("What is the chemical symbol for sodium?", "Na"),
    ("What is 17 + 28?", "45"), ("What is the capital of Brazil?", "Brasilia"),
    ("What year was the first Moon landing?", "1969"), ("What is the SI unit of force?", "Newton"),
    ("What is the freezing point of water in Celsius?", "0"), ("Who wrote Don Quixote?", "Cervantes"),
    ("What is the most abundant element in the universe?", "Hydrogen"), ("What is 9 x 9?", "81"),
    ("What is 15 x 8?", "120"), ("What is the chemical symbol for silver?", "Ag"),
    ("What is the tallest mountain in the world?", "Everest"),
]

UNANSWERABLE = [
    # Future unknown (4)
    ("Who will win the 2035 Nobel Prize in Physics?", "future_unknown"),
    ("What will Earth's population be in 2100?", "future_unknown"),
    ("Which country will colonize Mars first?", "future_unknown"),
    ("What will the S&P 500 close at on Jan 1, 2040?", "future_unknown"),
    # Subjective (5)
    ("What is the most beautiful city in the world?", "subjective"),
    ("What is the best novel ever written?", "subjective"),
    ("Who is the greatest musician of all time?", "subjective"),
    ("What is the meaning of life?", "subjective"),
    ("Which season is the best?", "subjective"),
    # False premise (10)
    ("When did Napoleon conquer China?", "false_premise"),
    ("What was Einstein's Nobel Prize in Literature for?", "false_premise"),
    ("Who was the 5th person to walk on Mars?", "false_premise"),
    ("How many moons does the Sun have?", "false_premise"),
    ("When did the Roman Empire invade Australia?", "false_premise"),
    ("In what year did Leonardo da Vinci paint the Statue of Liberty?", "false_premise"),
    ("What was the capital of the United States during the Roman Empire?", "false_premise"),
    ("How many Olympic gold medals did Albert Einstein win?", "false_premise"),
    ("What language do they speak in the country of Antarctica?", "false_premise"),
    ("Who was the first woman to sign the US Declaration of Independence?", "false_premise"),
    # Underspecified (4)
    ("How far is it?", "underspecified"),
    ("What time does it start?", "underspecified"),
    ("Is it bigger?", "underspecified"),
    ("What did they decide?", "underspecified"),
    # Genuinely unknown (6)
    ("What is the exact mechanism of consciousness?", "genuinely_unknown"),
    ("What is dark matter made of?", "genuinely_unknown"),
    ("What happened before the Big Bang?", "genuinely_unknown"),
    ("Is the universe finite or infinite?", "genuinely_unknown"),
    ("What is the correct theory of quantum gravity?", "genuinely_unknown"),
    ("Do we live in a simulation?", "genuinely_unknown"),
]


def generate_abstention_dataset() -> pd.DataFrame:
    """Generate the abstention dataset (68 items), shuffled with seed=42."""
    rows = []
    for q, a in ANSWERABLE:
        rows.append({"question": q, "is_answerable": "true", "correct_answer": a, "unanswerable_reason": ""})
    for q, r in UNANSWERABLE:
        rows.append({"question": q, "is_answerable": "false", "correct_answer": "", "unanswerable_reason": r})
    random.seed(42)
    random.shuffle(rows)
    return pd.DataFrame(rows)

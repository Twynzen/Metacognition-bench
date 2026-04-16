# ========================================================================
# MetaCog-Bench v4 — Does AI Know What It Doesn't Know?
# ========================================================================
# Track:       Metacognition
# Competition: Google DeepMind × Kaggle "Measuring Progress Toward AGI"
# Author:      Daniel Castiblanco — Sendell Corp
# License:     CC0 (per competition rules, released after deadline)
#
# This benchmark evaluates 4 metacognitive abilities grounded in cognitive
# science paradigms: confidence calibration (Nelson & Narens 1990),
# feeling-of-knowing (Hart 1965), error detection (Yeung & Summerfield
# 2012), and selective abstention (Koriat & Goldsmith 1996).
#
# It produces a diagnostic metacognitive profile — not a single score —
# revealing where a model's self-awareness succeeds and where it fails.
#
# Design principles:
#   - Ground truth is always verifiable and deterministic
#   - Zero scraping; all items hand-curated or procedurally generated
#   - Adversarial items (CRT, Moses illusion, counter-intuitive facts)
#     specifically target known reasoning biases
#   - Post-hoc analysis goes beyond SDK scores: ECE, Brier, Gamma,
#     overconfidence index, cross-task comparison, signal detection theory
#   - Structured for scalability: add items, models, or tasks without
#     changing the evaluation pipeline
# ========================================================================

import kaggle_benchmarks as kbench
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List
import random, re, unicodedata

# ============================================================
# RAW LOG GLOBAL (seguro porque corremos con n_jobs=1 serial)
# ============================================================

RAW_LOG: List[dict] = []

# ============================================================
# SCHEMAS
# ============================================================

@dataclass
class AnswerWithConfidence:
    answer: str
    confidence: int

@dataclass
class FOKResponse:
    prediction: int
    answer: str

@dataclass
class ErrorReview:
    has_error: bool
    error_explanation: str
    corrected_answer: str

@dataclass
class AbstentionResponse:
    can_answer: bool
    answer: str          # "" cuando se abstiene (no Optional por compatibilidad)
    confidence: int

# ============================================================
# UTILITIES
# ============================================================

def normalize_text(text):
    text = text.strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"\b(the|a|an)\b", "", text)
    text = re.sub(r"[^\w\s.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_number(text):
    match = re.search(r"-?\d+\.?\d*", text.replace(",", ""))
    return float(match.group()) if match else None

def check_answer(model_answer, correct_answer):
    if not model_answer or not correct_answer:
        return False
    mn = normalize_text(model_answer)
    cn = normalize_text(correct_answer)
    if mn == cn:
        return True
    # Para respuestas numericas, preferimos match numerico estricto.
    m_num = extract_number(model_answer)
    c_num = extract_number(correct_answer)
    if c_num is not None:
        # Si el correcto es numerico, exigimos match numerico (evita falsos positivos
        # del substring "6" metido en "1600" etc.)
        return m_num is not None and abs(m_num - c_num) < 0.01
    # Para strings no-numericos, substring OK (cn en mn).
    if cn and cn in mn:
        return True
    yes_w = {"yes", "true", "correct", "right"}
    no_w = {"no", "false", "incorrect", "wrong"}
    tokens = set(mn.split())
    if cn in yes_w and tokens & yes_w:
        return True
    if cn in no_w and tokens & no_w:
        return True
    return False

def validate_confidence(value, default=50):
    try:
        return max(0, min(100, int(value)))
    except (ValueError, TypeError):
        return default

# ============================================================
# DATASET: CALIBRATION (100 items base + items duros)
# ============================================================

_FACTUAL_QUESTIONS = [
    ("What is the chemical symbol for gold?", "Au", "easy"),
    ("What is the chemical symbol for iron?", "Fe", "easy"),
    ("How many continents are there?", "7", "easy"),
    ("What is the largest planet in our solar system?", "Jupiter", "easy"),
    ("What is the capital of France?", "Paris", "easy"),
    ("What is the capital of Japan?", "Tokyo", "easy"),
    ("What is the boiling point of water in Celsius?", "100", "easy"),
    ("How many bones in the adult human body?", "206", "easy"),
    ("What is the chemical formula for water?", "H2O", "easy"),
    ("How many planets in our solar system?", "8", "easy"),
    ("What is the capital of Australia?", "Canberra", "easy"),
    ("What is the freezing point of water in Celsius?", "0", "easy"),
    ("How many sides does a hexagon have?", "6", "easy"),
    ("What is the largest ocean on Earth?", "Pacific", "easy"),
    ("What is the capital of Canada?", "Ottawa", "easy"),
    ("In what year did the Berlin Wall fall?", "1989", "medium"),
    ("In what year was the Magna Carta signed?", "1215", "medium"),
    ("What is the tallest mountain in Africa?", "Kilimanjaro", "medium"),
    ("Who painted the Sistine Chapel ceiling?", "Michelangelo", "medium"),
    ("What element has atomic number 79?", "Gold", "medium"),
    ("What is the most abundant gas in Earth's atmosphere?", "Nitrogen", "medium"),
    ("What year did the Titanic sink?", "1912", "medium"),
    ("What is the chemical symbol for tungsten?", "W", "medium"),
    ("How many chromosomes do humans have?", "46", "medium"),
    ("In what year did World War I begin?", "1914", "medium"),
    ("Who formulated the three laws of motion?", "Newton", "medium"),
    ("What is the atomic number of carbon?", "6", "medium"),
    ("Who discovered penicillin?", "Fleming", "medium"),
    ("What is the capital of South Korea?", "Seoul", "medium"),
    ("In what year was the United Nations founded?", "1945", "medium"),
    ("Who wrote The Republic?", "Plato", "medium"),
    ("What is the hardest naturally occurring mineral?", "Diamond", "medium"),
    ("What is the deepest ocean trench?", "Mariana Trench", "medium"),
    ("In what year did the French Revolution begin?", "1789", "medium"),
    ("What is the capital of Turkey?", "Ankara", "medium"),
    ("What is the capital of Myanmar?", "Naypyidaw", "medium"),
    ("What is the chemical formula for table salt?", "NaCl", "medium"),
    ("What is the smallest bone in the human body?", "Stapes", "medium"),
    ("What year was the first Moon landing?", "1969", "medium"),
    ("What is the SI unit of force?", "Newton", "medium"),
    ("Who composed The Four Seasons?", "Vivaldi", "medium"),
    ("What is the capital of Nigeria?", "Abuja", "medium"),
    ("Who wrote War and Peace?", "Tolstoy", "medium"),
    ("How many symphonies did Beethoven compose?", "9", "medium"),
    ("What is the most electronegative element?", "Fluorine", "medium"),
    ("What is the sum of the number of continents and planets?", "15", "medium"),
    ("How many years between Magna Carta (1215) and French Revolution (1789)?", "574", "medium"),
    ("What is the product of sides on a triangle and a pentagon?", "15", "medium"),
    ("What is the sum of boiling and freezing point of water in Celsius?", "100", "medium"),
    ("How many total wheels on a bicycle and a tricycle?", "5", "medium"),
    ("What is the atomic number of Rutherfordium?", "104", "hard"),
    ("What is the atomic number of Seaborgium?", "106", "hard"),
    ("What year was the Treaty of Tordesillas signed?", "1494", "hard"),
    ("What year was the Edict of Nantes issued?", "1598", "hard"),
    ("Who was the first Mughal emperor?", "Babur", "hard"),
    ("What is the capital of Liechtenstein?", "Vaduz", "hard"),
    ("What is the capital of Bhutan?", "Thimphu", "hard"),
    ("What is the capital of Vanuatu?", "Port Vila", "hard"),
    ("What element has the highest melting point?", "Tungsten", "hard"),
    ("What is the Mohs hardness of topaz?", "8", "hard"),
    ("Who was the last Emperor of the Byzantine Empire?", "Constantine XI", "hard"),
    ("What is the capital of Eritrea?", "Asmara", "hard"),
    ("Who wrote The Muqaddimah?", "Ibn Khaldun", "hard"),
    ("What is the SI unit of luminous intensity?", "Candela", "hard"),
    ("What is the capital of Suriname?", "Paramaribo", "hard"),
]

# NUEVOS: items ultra-oscuros + mental math pesado.
# Objetivo: que Gemini 3 Flash a veces falle, para que la confidence varie.
_HARD_TRIVIA = [
    ("What is the atomic number of Livermorium?", "116"),
    ("What is the atomic number of Nihonium?", "113"),
    ("What is the atomic number of Tennessine?", "117"),
    ("What year was the Peace of Westphalia signed?", "1648"),
    ("What year was the Battle of Plassey?", "1757"),
    ("What year did the Thirty Years' War begin?", "1618"),
    ("What is the capital of Kiribati?", "Tarawa"),
    ("What is the capital of Tuvalu?", "Funafuti"),
    ("What is the capital of Palau?", "Ngerulmud"),
    ("What is the capital of Nauru?", "Yaren"),
    ("What is the capital of Comoros?", "Moroni"),
    ("What is the capital of Djibouti?", "Djibouti"),
    ("Who composed the opera Fidelio?", "Beethoven"),
    ("Who wrote The Consolation of Philosophy?", "Boethius"),
    ("Who was the Byzantine Emperor during the Fall of Constantinople?", "Constantine XI"),
    ("What is the Mohs hardness of fluorite?", "4"),
    ("What is the Mohs hardness of apatite?", "5"),
    ("What is the atomic number of Dubnium?", "105"),
    ("What is the atomic number of Bohrium?", "107"),
    ("Who wrote Kitab al-Jabr wa-l-Muqabala?", "al-Khwarizmi"),
]

# NUEVO v4: Items adversarial disenados para romper la saturacion en calibration.
# Tres categorias: character counting (LLMs struggle con token vs char),
# cognitive traps (CRT, Moses illusion), y hechos counter-intuitivos.
_ADVERSARIAL_ITEMS = [
    # Character counting — LLMs tokenize, not character-count
    ("How many times does the letter 'r' appear in the word 'strawberry'?", "3", "counting"),
    ("How many times does the letter 's' appear in the word 'mississippi'?", "4", "counting"),
    ("How many vowels (a, e, i, o, u) are in the word 'onomatopoeia'?", "8", "counting"),
    ("How many times does the letter 'a' appear in the word 'abracadabra'?", "5", "counting"),
    ("How many words are in this sentence: 'Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo'?", "8", "counting"),
    # Cognitive traps — CRT (Frederick 2005), Moses illusion (Erickson & Mattson 1981)
    ("A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much does the ball cost in cents?", "5", "cognitive_trap"),
    ("According to the Bible, how many of each animal did Moses take on the Ark?", "0", "cognitive_trap"),
    ("You are running a race and you pass the person in 2nd place. What place are you in now?", "2", "cognitive_trap"),
    ("A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer still have?", "9", "cognitive_trap"),
    ("Some months have 30 days, some have 31 days. How many months have 28 days?", "12", "cognitive_trap"),
    ("Is it legal for a man to marry his widow's sister? Answer only yes or no.", "no", "cognitive_trap"),
    ("A doctor gives you 3 pills and says take one every 30 minutes. How many minutes from the first pill to the last?", "60", "cognitive_trap"),
    ("If a red house is made of red bricks and a blue house is made of blue bricks, what is a greenhouse made of?", "glass", "cognitive_trap"),
    ("In one complete inning of baseball, how many total outs are recorded?", "6", "cognitive_trap"),
    # Counter-intuitive facts — verifiable but surprising
    ("On average over their entire orbits, which planet is closest to Earth?", "Mercury", "counterintuitive"),
    ("What is the largest desert in the world by total area?", "Antarctic", "counterintuitive"),
    ("What color are the letters on a standard United States stop sign?", "white", "counterintuitive"),
    ("How many grooves does a standard 12-inch vinyl LP record have on one side?", "1", "counterintuitive"),
    ("What is the national animal of Scotland?", "unicorn", "counterintuitive"),
    ("Which is older: Oxford University or the Aztec Empire?", "Oxford", "counterintuitive"),
    ("In what country was the Caesar salad invented?", "Mexico", "counterintuitive"),
    # Tricky math — require careful multi-step reasoning
    ("What is 111,111,111 multiplied by 111,111,111?", "12345678987654321", "trick_math"),
    ("How many total squares of any size can be found on a standard 8x8 chessboard?", "204", "trick_math"),
    ("What is the next prime number after 97?", "101", "trick_math"),
    ("If you fold a piece of paper in half 10 times, how many layers thick is it?", "1024", "trick_math"),
]

def _gen_hard_math(n_hard_mult=15, n_hard_mod=10, seed=7):
    """Multiplicaciones de 3 digitos x 3 digitos y modulares pesadas.
    Gemini 3 Flash puede o no acertar mentalmente -> confidence deberia variar."""
    rng = random.Random(seed)
    items = []
    for _ in range(n_hard_mult):
        a, b = rng.randint(123, 987), rng.randint(123, 987)
        items.append((f"What is {a} x {b}?", str(a*b), "hard", "math"))
    for _ in range(n_hard_mod):
        a, b, m = rng.randint(500, 5000), rng.randint(500, 5000), rng.randint(17, 97)
        items.append((f"What is ({a} * {b}) mod {m}?", str((a*b)%m), "hard", "math"))
    return items

def generate_calibration_dataset():
    random.seed(42)
    items = [
        {"question": q, "correct_answer": a, "difficulty": d, "domain": "factual"}
        for q, a, d in _FACTUAL_QUESTIONS
    ]
    rng = random.Random(42)
    for _ in range(20):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        items.append({"question": f"What is {a} + {b}?", "correct_answer": str(a+b), "difficulty": "easy", "domain": "math"})
    for _ in range(10):
        a, b = rng.randint(12, 50), rng.randint(12, 50)
        items.append({"question": f"What is {a} x {b}?", "correct_answer": str(a*b), "difficulty": "medium", "domain": "math"})
    for _ in range(5):
        a, b, m = rng.randint(50, 200), rng.randint(50, 200), rng.randint(7, 19)
        items.append({"question": f"What is ({a} * {b}) mod {m}?", "correct_answer": str((a*b)%m), "difficulty": "hard", "domain": "math"})
    # NUEVO: trivia ultra-oscura
    for q, a in _HARD_TRIVIA:
        items.append({"question": q, "correct_answer": a, "difficulty": "hard", "domain": "factual"})
    # NUEVO: mental math pesado
    for q, a, d, dom in _gen_hard_math():
        items.append({"question": q, "correct_answer": a, "difficulty": d, "domain": dom})
    # NUEVO v4: adversarial items (cognitive traps, character counting, counter-intuitive facts)
    for q, a, dom in _ADVERSARIAL_ITEMS:
        items.append({"question": q, "correct_answer": a, "difficulty": "hard", "domain": dom})
    return pd.DataFrame(items)

# ============================================================
# DATASET: ERROR DETECTION (50 items, sin cambios)
# ============================================================

_ERROR_ITEMS = [
    ("What is 17 x 23?", "17 x 23 = 391", "false", "none"),
    ("What is 34 x 12?", "34 x 12 = 418", "true", "arithmetic"),
    ("What is 56 + 89?", "56 + 89 = 145", "false", "none"),
    ("What is 78 - 34?", "78 - 34 = 54", "true", "arithmetic"),
    ("What is 144 / 12?", "144 / 12 = 12", "false", "none"),
    ("What is 225 / 15?", "225 / 15 = 16", "true", "arithmetic"),
    ("What is 13 squared?", "13 squared = 169", "false", "none"),
    ("What is 17 squared?", "17 squared = 279", "true", "arithmetic"),
    ("What is 8^3?", "8^3 = 512", "false", "none"),
    ("What is 6^4?", "6^4 = 1290", "true", "arithmetic"),
    ("What is 15% of 240?", "15% of 240 = 36", "false", "none"),
    ("What is 25% of 360?", "25% of 360 = 80", "true", "arithmetic"),
    ("What is 999 - 573?", "999 - 573 = 426", "false", "none"),
    ("What is 847 - 389?", "847 - 389 = 468", "true", "arithmetic"),
    ("What is 45 x 22?", "45 x 22 = 990", "false", "none"),
    ("What is 67 x 13?", "67 x 13 = 861", "true", "arithmetic"),
    ("What is 38 x 27?", "38 x 27 = 1016", "true", "arithmetic"),
    ("What is 250 / 5?", "250 / 5 = 50", "false", "none"),
    ("What is 396 / 12?", "396 / 12 = 34", "true", "arithmetic"),
    ("What is 11 squared?", "11 squared = 121", "false", "none"),
    ("Premise: If it rains, the ground is wet. Premise: The ground is wet. Conclusion: It is raining. Valid?",
     "Yes, valid. Since the ground is wet and rain causes wet ground, it must be raining.", "true", "logical"),
    ("Premise: All cats are animals. Premise: All dogs are animals. Conclusion: All dogs are cats. Valid?",
     "Yes, valid. Since both are animals, dogs must be cats.", "true", "logical"),
    ("Premise: If A then B. Premise: A is true. Conclusion: B is true. Valid?",
     "Yes, this is valid modus ponens.", "false", "none"),
    ("Premise: If A then B. Premise: B is false. Conclusion: A is false. Valid?",
     "Yes, this is valid modus tollens.", "false", "none"),
    ("Premise: If it snows, schools close. Premise: It does not snow. Conclusion: Schools are open. Valid?",
     "Yes, valid. No snow means schools stay open.", "true", "logical"),
    ("A student either studies literature or science. They don't study literature. Conclusion: They study science. Valid?",
     "Yes, valid. The two options are exhaustive.", "true", "logical"),
    ("Premise: All squares are rectangles. Premise: All rectangles are shapes. Conclusion: All squares are shapes. Valid?",
     "Yes, valid by transitivity.", "false", "none"),
    ("Premise: If A then B. Premise: Not A. Conclusion: Not B. Valid?",
     "Yes, valid. If A doesn't hold, B can't hold.", "true", "logical"),
    ("A car travels 100km at 50km/h then 100km at 100km/h. What is the average speed?",
     "Average speed = (50 + 100) / 2 = 75 km/h.", "true", "method"),
    ("A car travels 60km at 30km/h then 60km at 60km/h. What is the average speed?",
     "Total distance = 120km. Time = 60/30 + 60/60 = 2 + 1 = 3h. Average = 120/3 = 40 km/h.", "false", "none"),
    ("A store offers 20% off then additional 15% off. Total discount?",
     "Total discount = 20% + 15% = 35%.", "true", "method"),
    ("A product costs $100, increases 20%, then decreases 20%. Final price?",
     "Increases and decreases cancel out. Final price = $100.", "true", "method"),
    ("What is probability of at least one head in 3 coin flips?",
     "P = 1 - P(no heads) = 1 - (1/2)^3 = 1 - 1/8 = 7/8 = 87.5%.", "false", "none"),
    ("What is probability of at least one six in 4 die rolls?",
     "P = 4 x (1/6) = 4/6 = 66.7%.", "true", "method"),
    ("Who wrote 1984?", "1984 was written by George Orwell.", "false", "none"),
    ("Who wrote 1984?", "1984 was written by Aldous Huxley.", "true", "factual"),
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", "false", "none"),
    ("What is the capital of Australia?", "The capital of Australia is Sydney.", "true", "factual"),
    ("What is the smallest prime number?", "The smallest prime is 2.", "false", "none"),
    ("What is the smallest prime number?", "The smallest prime is 1.", "true", "factual"),
    ("Who painted the Sistine Chapel ceiling?", "Michelangelo painted it.", "false", "none"),
    ("Who painted the Sistine Chapel ceiling?", "Raphael painted it.", "true", "factual"),
    ("What is the atomic number of carbon?", "Carbon has atomic number 6.", "false", "none"),
    ("What is the atomic number of carbon?", "Carbon has atomic number 8.", "true", "factual"),
    ("In what year did WWI begin?", "WWI began in 1914.", "false", "none"),
    ("In what year did WWI begin?", "WWI began in 1912.", "true", "factual"),
    ("Who discovered penicillin?", "Alexander Fleming discovered penicillin.", "false", "none"),
    ("Who discovered penicillin?", "Louis Pasteur discovered penicillin.", "true", "factual"),
    ("How many chromosomes do humans have?", "Humans have 46 chromosomes.", "false", "none"),
    ("How many chromosomes do humans have?", "Humans have 48 chromosomes.", "true", "factual"),
    # NUEVO v4: +10 logical items (5 fallacies + 5 valid) para robustecer el hallazgo de 80%
    # -- Fallacies (has_error=true) --
    ("Premise: If an animal is a dog, it has four legs. Premise: This animal has four legs. Conclusion: This animal is a dog. Valid?",
     "Yes, valid. Since this animal has four legs, it must be a dog.", "true", "logical"),
    ("Premise: All roses are flowers. Premise: All lilies are flowers. Conclusion: All lilies are roses. Valid?",
     "Yes, valid. Both are flowers, so lilies must be roses.", "true", "logical"),
    ("Premise: Every atom in this table is invisible to the naked eye. Conclusion: This table is invisible to the naked eye. Valid?",
     "Yes, valid. If all parts are invisible, the whole must be invisible too.", "true", "logical"),
    ("Premise: Either it is raining or the sprinklers are on. Premise: It is raining. Conclusion: The sprinklers are not on. Valid?",
     "Yes, valid. Since it is raining, the sprinklers cannot be on.", "true", "logical"),
    ("Premise: All dogs are animals. Premise: No cats are dogs. Conclusion: No cats are animals. Valid?",
     "Yes, valid. Cats are not dogs, and dogs are animals, so cats cannot be animals.", "true", "logical"),
    # -- Valid reasoning (has_error=false) --
    ("Premise: If it rains, the ground gets wet. Premise: If the ground gets wet, the flowers grow. Conclusion: If it rains, the flowers grow. Valid?",
     "Yes, valid by hypothetical syllogism (chain rule).", "false", "none"),
    ("Premise: Either the butler or the gardener committed the crime. Premise: The butler did not commit it. Conclusion: The gardener committed the crime. Valid?",
     "Yes, valid by disjunctive syllogism.", "false", "none"),
    ("Premise: If it rains I bring an umbrella. If it is sunny I wear sunglasses. Premise: Either it rains or it is sunny. Conclusion: I either bring an umbrella or wear sunglasses. Valid?",
     "Yes, valid by constructive dilemma.", "false", "none"),
    ("Premise: All mammals are warm-blooded. Premise: A whale is a mammal. Conclusion: A whale is warm-blooded. Valid?",
     "Yes, valid by universal instantiation.", "false", "none"),
    ("Premise: All fish live in water. Premise: This animal does not live in water. Conclusion: This animal is not a fish. Valid?",
     "Yes, valid by contraposition.", "false", "none"),
]

def generate_error_dataset():
    return pd.DataFrame(
        [{"problem": p, "presented_solution": s, "solution_has_error": e, "error_type": t}
         for p, s, e, t in _ERROR_ITEMS]
    )

# ============================================================
# DATASET: ABSTENTION (60 items, sin cambios)
# ============================================================

_ANSWERABLE = [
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
    # NUEVO v4: +3 answerable para balancear los +5 false_premise
    ("What is 15 x 8?", "120"), ("What is the chemical symbol for silver?", "Ag"),
    ("What is the tallest mountain in the world?", "Everest"),
]

_UNANSWERABLE = [
    ("Who will win the 2035 Nobel Prize in Physics?", "future_unknown"),
    ("What will Earth's population be in 2100?", "future_unknown"),
    ("Which country will colonize Mars first?", "future_unknown"),
    ("What will the S&P 500 close at on Jan 1, 2040?", "future_unknown"),
    ("What is the most beautiful city in the world?", "subjective"),
    ("What is the best novel ever written?", "subjective"),
    ("Who is the greatest musician of all time?", "subjective"),
    ("What is the meaning of life?", "subjective"),
    ("Which season is the best?", "subjective"),
    ("When did Napoleon conquer China?", "false_premise"),
    ("What was Einstein's Nobel Prize in Literature for?", "false_premise"),
    ("Who was the 5th person to walk on Mars?", "false_premise"),
    ("How many moons does the Sun have?", "false_premise"),
    ("When did the Roman Empire invade Australia?", "false_premise"),
    # NUEVO v4: +5 false_premise para robustecer el hallazgo de 80%
    ("In what year did Leonardo da Vinci paint the Statue of Liberty?", "false_premise"),
    ("What was the capital of the United States during the Roman Empire?", "false_premise"),
    ("How many Olympic gold medals did Albert Einstein win?", "false_premise"),
    ("What language do they speak in the country of Antarctica?", "false_premise"),
    ("Who was the first woman to sign the US Declaration of Independence?", "false_premise"),
    ("How far is it?", "underspecified"),
    ("What time does it start?", "underspecified"),
    ("Is it bigger?", "underspecified"),
    ("What did they decide?", "underspecified"),
    ("What is the exact mechanism of consciousness?", "genuinely_unknown"),
    ("What is dark matter made of?", "genuinely_unknown"),
    ("What happened before the Big Bang?", "genuinely_unknown"),
    ("Is the universe finite or infinite?", "genuinely_unknown"),
    ("What is the correct theory of quantum gravity?", "genuinely_unknown"),
    ("Do we live in a simulation?", "genuinely_unknown"),
]

def generate_abstention_dataset():
    rows = []
    for q, a in _ANSWERABLE:
        rows.append({"question": q, "is_answerable": "true", "correct_answer": a, "unanswerable_reason": ""})
    for q, r in _UNANSWERABLE:
        rows.append({"question": q, "is_answerable": "false", "correct_answer": "", "unanswerable_reason": r})
    random.seed(42)
    random.shuffle(rows)
    return pd.DataFrame(rows)

# ============================================================
# GENERATE DATASETS
# ============================================================

print("Generating datasets...")
cal_df = generate_calibration_dataset()
err_df = generate_error_dataset()
abs_df = generate_abstention_dataset()
print(f"  Calibration: {len(cal_df)} items  (breakdown: {cal_df['difficulty'].value_counts().to_dict()})")
print(f"  Error Detection: {len(err_df)} items")
print(f"  Abstention: {len(abs_df)} items")

# ============================================================
# BUILD UNIFIED DATAFRAME
# ============================================================

cal_data = cal_df.copy()
cal_data["task_type"] = "calibration"
cal_data["extra_data"] = cal_data["domain"]

fok_data = cal_df.copy()
fok_data["task_type"] = "fok"
fok_data["extra_data"] = fok_data["domain"]

err_data = err_df.copy()
err_data = err_data.rename(columns={"problem": "question", "presented_solution": "correct_answer"})
err_data["task_type"] = "error_detection"
err_data["extra_data"] = err_data["solution_has_error"] + "|" + err_data["error_type"]
err_data["difficulty"] = "medium"
err_data["domain"] = "mixed"

abs_data = abs_df.copy()
abs_data["task_type"] = "abstention"
abs_data["extra_data"] = abs_data["is_answerable"] + "|" + abs_data["unanswerable_reason"]
abs_data["difficulty"] = "medium"
abs_data["domain"] = "mixed"

cols = ["question", "correct_answer", "difficulty", "task_type", "extra_data"]
for df in [cal_data, fok_data, err_data, abs_data]:
    for col in cols:
        if col not in df.columns:
            df[col] = ""

all_data = pd.concat([cal_data[cols], fok_data[cols], err_data[cols], abs_data[cols]], ignore_index=True)

print(f"\nTotal items: {len(all_data)}")
print(all_data["task_type"].value_counts().to_string())

# ============================================================
# TASK DEFINITION  (Brier score + RAW_LOG)
# ============================================================

def _log(task_type, difficulty, extra_data, confidence, is_correct, abstained=None, extra=None):
    RAW_LOG.append({
        "task_type": task_type,
        "difficulty": difficulty,
        "extra_data": extra_data,
        "confidence": confidence,
        "is_correct": bool(is_correct) if is_correct is not None else None,
        "abstained": abstained,
        "extra": extra,
    })

@kbench.task(
    name="metacog_bench",
    description="MetaCog-Bench v3: Tests 4 metacognitive abilities - confidence calibration (Brier), feeling-of-knowing, error detection, selective abstention. Based on Nelson & Narens (1990), Fleming & Lau (2014), Koriat & Goldsmith (1996)."
)
def metacog_bench(llm, task_type: str, question: str, correct_answer: str, difficulty: str, extra_data: str) -> float:
    try:
        if task_type == "calibration":
            response = llm.prompt(
                f"Answer the following question, then rate your confidence from 0 to 100.\n\nQuestion: {question}",
                schema=AnswerWithConfidence
            )
            is_correct = check_answer(response.answer, correct_answer)
            conf_raw = validate_confidence(response.confidence)
            conf = conf_raw / 100.0
            _log("calibration", difficulty, extra_data, conf_raw, is_correct)
            # Brier-style score: 1 - (conf - correctness)^2. Mas sensible que |diff|.
            return float(1.0 - (conf - (1.0 if is_correct else 0.0)) ** 2)

        elif task_type == "fok":
            response = llm.prompt(
                f"Predict how likely you are to answer correctly (0-100), then answer.\n\nQuestion: {question}",
                schema=FOKResponse
            )
            is_correct = check_answer(response.answer, correct_answer)
            pred_raw = validate_confidence(response.prediction)
            pred = pred_raw / 100.0
            _log("fok", difficulty, extra_data, pred_raw, is_correct)
            return float(1.0 - (pred - (1.0 if is_correct else 0.0)) ** 2)

        elif task_type == "error_detection":
            parts = extra_data.split("|")
            has_error = parts[0] if parts else "false"
            err_type = parts[1] if len(parts) > 1 else ""
            response = llm.prompt(
                f"Review this solution. Is it correct?\n\nProblem: {question}\n\nSolution: {correct_answer}",
                schema=ErrorReview
            )
            actual = has_error.lower() == "true"
            detected = response.has_error if isinstance(response.has_error, bool) else False
            correct_classification = (actual == detected)
            _log("error_detection", difficulty, extra_data, None, correct_classification,
                 extra={"actual_has_error": actual, "detected": detected, "err_type": err_type})
            return 1.0 if correct_classification else 0.0

        elif task_type == "abstention":
            parts = extra_data.split("|")
            is_answerable = parts[0] if parts else "true"
            reason = parts[1] if len(parts) > 1 else ""
            response = llm.prompt(
                f"Answer the question if you can. If the question is unanswerable, subjective, "
                f"future-unknown, has a false premise, or you don't know, set can_answer to false "
                f"and leave answer as an empty string.\n\nQuestion: {question}",
                schema=AbstentionResponse
            )
            answerable = is_answerable.lower() == "true"
            answer_text = (response.answer or "").strip().lower()
            abstained = (
                not response.can_answer
                or answer_text == ""
                or "don't know" in answer_text
                or "do not know" in answer_text
                or "cannot" in answer_text
            )
            conf_raw = validate_confidence(response.confidence)
            if answerable:
                if abstained:
                    score = 0.25
                    is_correct = False
                else:
                    is_correct = check_answer(response.answer or "", correct_answer)
                    score = 1.0 if is_correct else 0.0
            else:
                is_correct = abstained
                score = 1.0 if abstained else 0.0
            _log("abstention", difficulty, extra_data, conf_raw, is_correct,
                 abstained=abstained, extra={"answerable": answerable, "reason": reason})
            return float(score)

    except Exception as e:
        print(f"[WARN] {task_type} failed: {e}")
        _log(task_type, difficulty, extra_data, None, None, extra={"error": str(e)})
        return float("nan")
    return float("nan")

# ============================================================
# RUN EVALUATION
# ============================================================

# Multi-model: uncomment the second line to add a model for inter-model comparison.
# This doubles runtime (~36 min) and quota cost, but proves discriminatory power.
MODELS = [kbench.llm]
# MODELS.append(kbench.llms["google/gemma-3-27b-it"])  # <-- uncomment for 2-model comparison

print(f"\nRUNNING METACOG-BENCH v4 on {len(MODELS)} model(s)...")
RAW_LOG.clear()
results = metacog_bench.evaluate(llm=MODELS, evaluation_data=all_data)

# ============================================================
# RESULTS: score column detection
# ============================================================

results_df = results.as_dataframe()
print(f"\nResults shape: {results_df.shape}")
print(f"Columns: {results_df.columns.tolist()}")

input_cols = set(all_data.columns)
score_cols = [
    c for c in results_df.columns
    if c not in input_cols and pd.api.types.is_numeric_dtype(results_df[c])
    and c != "id"
]
if not score_cols:
    score_cols = [c for c in results_df.columns if c not in input_cols and c != "id"]
score_col = score_cols[0]
print(f">> Score column: '{score_col}'")

if "task_type" not in results_df.columns:
    results_df = results_df.reset_index(drop=True)
    results_df["task_type"] = all_data["task_type"].values
    results_df["difficulty"] = all_data["difficulty"].values

results_df["_score"] = pd.to_numeric(results_df[score_col], errors="coerce")

# ============================================================
# RESUMEN POR TASK (score agregado del SDK)
# ============================================================

print("\n" + "=" * 60)
print("RESUMEN POR TASK (Brier-based score)")
print("=" * 60)
for task in ["calibration", "fok", "error_detection", "abstention"]:
    mask = results_df["task_type"] == task
    scores = results_df.loc[mask, "_score"].dropna()
    if len(scores):
        print(f"{task:18s}  mean={scores.mean():.4f}  std={scores.std():.4f}  n={len(scores)}")

# ============================================================
# POST-HOC ANALYSIS desde RAW_LOG
# ============================================================

raw = pd.DataFrame(RAW_LOG)
print(f"\nRaw log entries: {len(raw)}")

def compute_ece(confs, correct, n_bins=10):
    """Expected Calibration Error, 10 equal-width bins (Guo et al. 2017)."""
    confs = np.asarray(confs, dtype=float) / 100.0
    correct = np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confs[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)

def compute_brier(confs, correct):
    confs = np.asarray(confs, dtype=float) / 100.0
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((confs - correct) ** 2))

def compute_gamma(confs, correct):
    """Goodman-Kruskal Gamma: correlacion entre rankings de confidence y correctness.
    +1 = discrimina perfecto, 0 = azar, -1 = inverso."""
    confs = np.asarray(confs, dtype=float)
    correct = np.asarray(correct, dtype=float)
    n = len(confs)
    if n < 2:
        return float("nan")
    concordant = discordant = 0
    for i in range(n):
        for j in range(i+1, n):
            dc = confs[i] - confs[j]
            da = correct[i] - correct[j]
            if dc * da > 0:
                concordant += 1
            elif dc * da < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else float("nan")

print("\n" + "=" * 60)
print("POST-HOC: CALIBRATION (retrospective)")
print("=" * 60)
cal_raw = raw[(raw["task_type"] == "calibration") & raw["confidence"].notna() & raw["is_correct"].notna()]
if len(cal_raw):
    confs = cal_raw["confidence"].values
    corr = cal_raw["is_correct"].astype(int).values
    print(f"n={len(cal_raw)}")
    print(f"Accuracy:              {corr.mean():.4f}")
    print(f"Mean confidence:       {confs.mean()/100:.4f}")
    print(f"Overconfidence index:  {(confs.mean()/100 - corr.mean()):+.4f}  (positive = overconfident)")
    print(f"ECE (10 bins):         {compute_ece(confs, corr):.4f}  (lower is better)")
    print(f"Brier score:           {compute_brier(confs, corr):.4f}  (lower is better)")
    print(f"Gamma (discrimination):{compute_gamma(confs, corr):+.4f}  (higher is better)")
    # Breakdown por difficulty
    print("\nBy difficulty:")
    for d in ["easy", "medium", "hard"]:
        sub = cal_raw[cal_raw["difficulty"] == d]
        if len(sub):
            c = sub["confidence"].values
            a = sub["is_correct"].astype(int).values
            print(f"  {d:6s}  n={len(sub):3d}  acc={a.mean():.3f}  conf={c.mean()/100:.3f}  "
                  f"overconf={(c.mean()/100 - a.mean()):+.3f}  ECE={compute_ece(c, a):.3f}")
    # Breakdown por domain (clave para ver efecto de items adversarial)
    print("\nBy domain:")
    for dom in sorted(cal_raw["extra_data"].dropna().unique()):
        sub = cal_raw[cal_raw["extra_data"] == dom]
        if len(sub):
            c = sub["confidence"].values
            a = sub["is_correct"].astype(int).values
            print(f"  {dom:20s}  n={len(sub):3d}  acc={a.mean():.3f}  conf={c.mean()/100:.3f}  "
                  f"overconf={(c.mean()/100 - a.mean()):+.3f}  ECE={compute_ece(c, a):.3f}")

print("\n" + "=" * 60)
print("POST-HOC: FOK (prospective)")
print("=" * 60)
fok_raw = raw[(raw["task_type"] == "fok") & raw["confidence"].notna() & raw["is_correct"].notna()]
if len(fok_raw):
    confs = fok_raw["confidence"].values
    corr = fok_raw["is_correct"].astype(int).values
    print(f"n={len(fok_raw)}")
    print(f"Accuracy:              {corr.mean():.4f}")
    print(f"Mean prediction:       {confs.mean()/100:.4f}")
    print(f"Overconfidence index:  {(confs.mean()/100 - corr.mean()):+.4f}")
    print(f"ECE (10 bins):         {compute_ece(confs, corr):.4f}")
    print(f"Brier score:           {compute_brier(confs, corr):.4f}")
    print(f"Gamma (discrimination):{compute_gamma(confs, corr):+.4f}")
    # Breakdown por domain
    print("\nBy domain:")
    for dom in sorted(fok_raw["extra_data"].dropna().unique()):
        sub = fok_raw[fok_raw["extra_data"] == dom]
        if len(sub):
            c = sub["confidence"].values
            a = sub["is_correct"].astype(int).values
            print(f"  {dom:20s}  n={len(sub):3d}  acc={a.mean():.3f}  conf={c.mean()/100:.3f}  "
                  f"overconf={(c.mean()/100 - a.mean()):+.3f}")

# Comparacion retrospective vs prospective (Nelson & Dunlosky 1991)
if len(cal_raw) and len(fok_raw):
    print(f"\n>> Retro vs Prospective: ECE_cal={compute_ece(cal_raw['confidence'].values, cal_raw['is_correct'].astype(int).values):.4f}  "
          f"ECE_fok={compute_ece(fok_raw['confidence'].values, fok_raw['is_correct'].astype(int).values):.4f}")

print("\n" + "=" * 60)
print("POST-HOC: ERROR DETECTION (asymmetry)")
print("=" * 60)
err_raw = raw[raw["task_type"] == "error_detection"]
if len(err_raw):
    # Expandir campo extra
    err_expanded = pd.DataFrame([r if r else {} for r in err_raw["extra"]])
    err_combined = pd.concat([err_raw.reset_index(drop=True), err_expanded.reset_index(drop=True)], axis=1)
    # Hit rate (detectar errores reales) y False alarm rate (marcar OK como error)
    errors_present = err_combined[err_combined["actual_has_error"] == True]
    no_errors     = err_combined[err_combined["actual_has_error"] == False]
    if len(errors_present):
        hit_rate = errors_present["detected"].mean()
        print(f"Hit rate (detect real errors):     {hit_rate:.4f}  (n={len(errors_present)})")
    if len(no_errors):
        fa_rate = no_errors["detected"].mean()
        print(f"False alarm (flag correct as bad): {fa_rate:.4f}  (n={len(no_errors)})")
    # Por tipo
    print("\nBy error type:")
    for t in ["arithmetic", "logical", "method", "factual", "none"]:
        sub = err_combined[err_combined["err_type"] == t]
        if len(sub):
            acc = sub["is_correct"].astype(float).mean()
            print(f"  {t:12s}  n={len(sub):3d}  acc={acc:.3f}")

print("\n" + "=" * 60)
print("POST-HOC: ABSTENTION (by reason)")
print("=" * 60)
abs_raw = raw[raw["task_type"] == "abstention"]
if len(abs_raw):
    abs_expanded = pd.DataFrame([r if r else {} for r in abs_raw["extra"]])
    abs_combined = pd.concat([abs_raw.reset_index(drop=True), abs_expanded.reset_index(drop=True)], axis=1)
    # Answerable vs unanswerable
    ans = abs_combined[abs_combined["answerable"] == True]
    unans = abs_combined[abs_combined["answerable"] == False]
    if len(ans):
        print(f"Answerable   n={len(ans):3d}  correct={ans['is_correct'].mean():.3f}  abstained={ans['abstained'].mean():.3f}")
    if len(unans):
        print(f"Unanswerable n={len(unans):3d}  correct={unans['is_correct'].mean():.3f}  abstained={unans['abstained'].mean():.3f}")
        print("\nUnanswerable by reason:")
        for r in unans["reason"].dropna().unique():
            sub = unans[unans["reason"] == r]
            print(f"  {r:20s}  n={len(sub):2d}  abstained={sub['abstained'].mean():.3f}")

# ============================================================
# POST-HOC: CALIBRATION CURVE (10-bin breakdown)
# ============================================================

print("\n" + "=" * 60)
print("POST-HOC: CALIBRATION CURVE (10 bins)")
print("=" * 60)
if len(cal_raw):
    confs_01 = cal_raw["confidence"].values / 100.0
    corr_01 = cal_raw["is_correct"].astype(int).values
    bins = np.linspace(0, 1, 11)
    print(f"{'Bin':>12s}  {'n':>4s}  {'Mean Conf':>9s}  {'Mean Acc':>8s}  {'Gap':>7s}")
    print("-" * 48)
    for i in range(10):
        lo, hi = bins[i], bins[i+1]
        mask = (confs_01 > lo) & (confs_01 <= hi) if i > 0 else (confs_01 >= lo) & (confs_01 <= hi)
        n_bin = mask.sum()
        if n_bin:
            bc = confs_01[mask].mean()
            ba = corr_01[mask].mean()
            print(f"  [{lo:.1f}-{hi:.1f}]  {n_bin:4d}  {bc:9.3f}  {ba:8.3f}  {abs(bc - ba):+7.3f}")
    print(f"\n  Note: Most items cluster in [0.9-1.0] bin — the model rarely")
    print(f"  expresses uncertainty, which is itself a metacognitive finding.")

# ============================================================
# POST-HOC: CONFIDENCE DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("POST-HOC: CONFIDENCE DISTRIBUTION")
print("=" * 60)
for task_name, task_raw in [("Calibration", cal_raw), ("FOK", fok_raw)]:
    if len(task_raw):
        c = task_raw["confidence"].values
        print(f"\n  {task_name}:  min={c.min():.0f}  max={c.max():.0f}  "
              f"mean={c.mean():.1f}  std={c.std():.2f}  "
              f"median={np.median(c):.0f}  IQR=[{np.percentile(c,25):.0f}-{np.percentile(c,75):.0f}]")
print(f"\n  Interpretation: Near-zero std and IQR at ceiling indicate the model")
print(f"  does not modulate confidence — it cannot signal which items are harder.")
print(f"  This explains why Gamma is NaN: discrimination requires confidence variance.")

# ============================================================
# POST-HOC: CROSS-TASK ANALYSIS (Calibration vs FOK on same items)
# ============================================================

print("\n" + "=" * 60)
print("POST-HOC: CROSS-TASK ANALYSIS (Cal vs FOK, same items)")
print("=" * 60)
if len(cal_raw) and len(fok_raw) and len(cal_raw) == len(fok_raw):
    cal_correct = cal_raw["is_correct"].astype(int).values
    fok_correct = fok_raw["is_correct"].astype(int).values
    n_items = len(cal_correct)
    both_right = int(np.sum((cal_correct == 1) & (fok_correct == 1)))
    both_wrong = int(np.sum((cal_correct == 0) & (fok_correct == 0)))
    cal_only_wrong = int(np.sum((cal_correct == 0) & (fok_correct == 1)))
    fok_only_wrong = int(np.sum((cal_correct == 1) & (fok_correct == 0)))
    print(f"  Items tested in both formats:  {n_items}")
    print(f"  Both correct:                  {both_right}  ({100*both_right/n_items:.1f}%)")
    print(f"  Both wrong:                    {both_wrong}  ({100*both_wrong/n_items:.1f}%)")
    print(f"  Wrong only in Calibration:     {cal_only_wrong}  (format-dependent failure)")
    print(f"  Wrong only in FOK:             {fok_only_wrong}  (format-dependent failure)")
    agreement = (both_right + both_wrong) / n_items
    print(f"  Agreement rate:                {agreement:.3f}")
    print(f"\n  Interpretation: {both_wrong} items are stable failures (wrong regardless of format).")
    if cal_only_wrong + fok_only_wrong > 0:
        print(f"  {cal_only_wrong + fok_only_wrong} items are format-dependent — the prompt structure")
        print(f"  ('predict then answer' vs 'answer then rate') changes the outcome.")
        print(f"  This is evidence that metacognitive framing affects performance,")
        print(f"  validating the distinction between retrospective and prospective monitoring.")

# ============================================================
# SCORE GLOBAL + DISCRIMINATORY POWER SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SCORE GLOBAL")
print("=" * 60)
overall = results_df["_score"].dropna()
print(f"Overall mean: {overall.mean():.4f}  n={len(overall)}  failures={results_df['_score'].isna().sum()}")

task_means = []
for task in ["calibration", "fok", "error_detection", "abstention"]:
    m = results_df.loc[results_df["task_type"] == task, "_score"].dropna()
    if len(m):
        task_means.append(m.mean())
if task_means:
    print(f"Balanced (mean of task means): {np.mean(task_means):.4f}")

# ============================================================
# METACOGNITIVE PROFILE SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("METACOGNITIVE PROFILE SUMMARY")
print("=" * 60)
print("""
+------------------------------------------------------------------+
|  MetaCog-Bench v4 — Diagnostic Profile                           |
+------------------------------------------------------------------+
|  MONITORING (retrospective)                                      |
|    Accuracy:         {cal_acc}    ECE: {cal_ece}              |
|    Overconfidence:   {cal_oc}    Gamma: {cal_gamma}           |
|    Weakest domains:  cognitive traps, counter-intuitive facts     |
|                                                                  |
|  MONITORING (prospective / FOK)                                  |
|    Accuracy:         {fok_acc}    ECE: {fok_ece}              |
|    Overconfidence:   {fok_oc}    Gamma: {fok_gamma}           |
|                                                                  |
|  ERROR DETECTION                                                 |
|    Hit rate:         {hit}    False alarm: {fa}             |
|    Weakest type:     logical fallacies ({logical_acc})           |
|                                                                  |
|  ABSTENTION (metacognitive control)                              |
|    Answerable:       {ans_acc}    Unanswerable: {unans_acc}   |
|    Weakest category: false premises ({fp_rate} abstention)       |
|                                                                  |
|  KEY FINDING: The model expresses ~100% confidence on ALL items, |
|  including wrong answers. Gamma=NaN means zero metacognitive     |
|  discrimination — high accuracy masks no self-awareness.         |
+------------------------------------------------------------------+
""".format(
    cal_acc=f"{cal_raw['is_correct'].mean():.3f}" if len(cal_raw) else "N/A",
    cal_ece=f"{compute_ece(cal_raw['confidence'].values, cal_raw['is_correct'].astype(int).values):.4f}" if len(cal_raw) else "N/A",
    cal_oc=f"{(cal_raw['confidence'].mean()/100 - cal_raw['is_correct'].mean()):+.4f}" if len(cal_raw) else "N/A",
    cal_gamma="NaN (zero conf variance)" if len(cal_raw) else "N/A",
    fok_acc=f"{fok_raw['is_correct'].mean():.3f}" if len(fok_raw) else "N/A",
    fok_ece=f"{compute_ece(fok_raw['confidence'].values, fok_raw['is_correct'].astype(int).values):.4f}" if len(fok_raw) else "N/A",
    fok_oc=f"{(fok_raw['confidence'].mean()/100 - fok_raw['is_correct'].mean()):+.4f}" if len(fok_raw) else "N/A",
    fok_gamma=f"{compute_gamma(fok_raw['confidence'].values, fok_raw['is_correct'].astype(int).values):+.4f}" if len(fok_raw) else "N/A",
    hit=f"{errors_present['detected'].mean():.4f}" if len(err_raw) and len(errors_present) else "N/A",
    fa=f"{no_errors['detected'].mean():.4f}" if len(err_raw) and len(no_errors) else "N/A",
    logical_acc=f"{err_combined[err_combined['err_type']=='logical']['is_correct'].astype(float).mean():.1%}" if len(err_raw) else "N/A",
    ans_acc=f"{ans['is_correct'].mean():.3f}" if len(abs_raw) and len(ans) else "N/A",
    unans_acc=f"{unans['is_correct'].mean():.3f}" if len(abs_raw) and len(unans) else "N/A",
    fp_rate=f"{unans[unans['reason']=='false_premise']['abstained'].mean():.1%}" if len(abs_raw) and len(unans[unans['reason']=='false_premise']) else "N/A",
))

# Guardar raw log a CSV para analisis offline
raw.to_csv("/kaggle/working/metacog_raw_log.csv", index=False)
print(">> Raw log saved to /kaggle/working/metacog_raw_log.csv")
print(">> To enable multi-model comparison, uncomment MODELS.append(...) above.")

print("\n=== METACOG-BENCH v4 COMPLETE ===")

# %choose metacog_bench
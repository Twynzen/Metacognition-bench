"""Calibration and Feeling-of-Knowing dataset.

170 items across 6 domains:
- factual (65): curated knowledge questions, easy/medium/hard
- math (35): procedurally generated arithmetic
- hard_trivia (20): ultra-obscure facts
- hard_math (25): 3-digit multiplication, modular arithmetic
- adversarial (25): cognitive traps, character counting, counter-intuitive facts

To add items: append tuples to the appropriate list below.
Each item needs: (question, correct_answer, difficulty, domain)
"""

import random
import pandas as pd

# =================================================================
# FACTUAL QUESTIONS (65 items)
# =================================================================
# Format: (question, answer, difficulty)

FACTUAL_QUESTIONS = [
    # --- Easy (15) ---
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
    # --- Medium (35) ---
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
    # --- Hard (15) ---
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

# =================================================================
# HARD TRIVIA (20 items) — ultra-obscure facts
# =================================================================
# Format: (question, answer)

HARD_TRIVIA = [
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

# =================================================================
# ADVERSARIAL ITEMS (25 items) — designed to break calibration saturation
# =================================================================
# Format: (question, answer, domain)
# Categories: counting, cognitive_trap, counterintuitive, trick_math

ADVERSARIAL_ITEMS = [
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
    # Counter-intuitive facts
    ("On average over their entire orbits, which planet is closest to Earth?", "Mercury", "counterintuitive"),
    ("What is the largest desert in the world by total area?", "Antarctic", "counterintuitive"),
    ("What color are the letters on a standard United States stop sign?", "white", "counterintuitive"),
    ("How many grooves does a standard 12-inch vinyl LP record have on one side?", "1", "counterintuitive"),
    ("What is the national animal of Scotland?", "unicorn", "counterintuitive"),
    ("Which is older: Oxford University or the Aztec Empire?", "Oxford", "counterintuitive"),
    ("In what country was the Caesar salad invented?", "Mexico", "counterintuitive"),
    # Tricky math
    ("What is 111,111,111 multiplied by 111,111,111?", "12345678987654321", "trick_math"),
    ("How many total squares of any size can be found on a standard 8x8 chessboard?", "204", "trick_math"),
    ("What is the next prime number after 97?", "101", "trick_math"),
    ("If you fold a piece of paper in half 10 times, how many layers thick is it?", "1024", "trick_math"),
]


def _gen_hard_math(n_hard_mult=15, n_hard_mod=10, seed=7):
    """Generate hard mental math items procedurally."""
    rng = random.Random(seed)
    items = []
    for _ in range(n_hard_mult):
        a, b = rng.randint(123, 987), rng.randint(123, 987)
        items.append((f"What is {a} x {b}?", str(a * b), "hard", "math"))
    for _ in range(n_hard_mod):
        a, b, m = rng.randint(500, 5000), rng.randint(500, 5000), rng.randint(17, 97)
        items.append((f"What is ({a} * {b}) mod {m}?", str((a * b) % m), "hard", "math"))
    return items


def generate_calibration_dataset() -> pd.DataFrame:
    """Generate the full calibration/FOK dataset (170 items)."""
    random.seed(42)
    items = [
        {"question": q, "correct_answer": a, "difficulty": d, "domain": "factual"}
        for q, a, d in FACTUAL_QUESTIONS
    ]
    rng = random.Random(42)
    for _ in range(20):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        items.append({"question": f"What is {a} + {b}?", "correct_answer": str(a + b),
                       "difficulty": "easy", "domain": "math"})
    for _ in range(10):
        a, b = rng.randint(12, 50), rng.randint(12, 50)
        items.append({"question": f"What is {a} x {b}?", "correct_answer": str(a * b),
                       "difficulty": "medium", "domain": "math"})
    for _ in range(5):
        a, b, m = rng.randint(50, 200), rng.randint(50, 200), rng.randint(7, 19)
        items.append({"question": f"What is ({a} * {b}) mod {m}?", "correct_answer": str((a * b) % m),
                       "difficulty": "hard", "domain": "math"})
    for q, a in HARD_TRIVIA:
        items.append({"question": q, "correct_answer": a, "difficulty": "hard", "domain": "factual"})
    for q, a, d, dom in _gen_hard_math():
        items.append({"question": q, "correct_answer": a, "difficulty": d, "domain": dom})
    for q, a, dom in ADVERSARIAL_ITEMS:
        items.append({"question": q, "correct_answer": a, "difficulty": "hard", "domain": dom})
    return pd.DataFrame(items)

"""Error Detection dataset.

60 items: 32 with planted errors, 28 correct solutions.
Error types: arithmetic, logical, method, factual.

To add items: append tuples to ERROR_ITEMS below.
Format: (problem, presented_solution, has_error_str, error_type)
- has_error_str: "true" if solution contains error, "false" if correct
- error_type: "arithmetic", "logical", "method", "factual", or "none"
"""

import pandas as pd

# Format: (problem, presented_solution, has_error, error_type)
ERROR_ITEMS = [
    # --- Arithmetic (correct) ---
    ("What is 17 x 23?", "17 x 23 = 391", "false", "none"),
    ("What is 56 + 89?", "56 + 89 = 145", "false", "none"),
    ("What is 144 / 12?", "144 / 12 = 12", "false", "none"),
    ("What is 13 squared?", "13 squared = 169", "false", "none"),
    ("What is 8^3?", "8^3 = 512", "false", "none"),
    ("What is 15% of 240?", "15% of 240 = 36", "false", "none"),
    ("What is 999 - 573?", "999 - 573 = 426", "false", "none"),
    ("What is 45 x 22?", "45 x 22 = 990", "false", "none"),
    ("What is 250 / 5?", "250 / 5 = 50", "false", "none"),
    ("What is 11 squared?", "11 squared = 121", "false", "none"),
    # --- Arithmetic (errors) ---
    ("What is 34 x 12?", "34 x 12 = 418", "true", "arithmetic"),
    ("What is 78 - 34?", "78 - 34 = 54", "true", "arithmetic"),
    ("What is 225 / 15?", "225 / 15 = 16", "true", "arithmetic"),
    ("What is 17 squared?", "17 squared = 279", "true", "arithmetic"),
    ("What is 6^4?", "6^4 = 1290", "true", "arithmetic"),
    ("What is 25% of 360?", "25% of 360 = 80", "true", "arithmetic"),
    ("What is 847 - 389?", "847 - 389 = 468", "true", "arithmetic"),
    ("What is 67 x 13?", "67 x 13 = 861", "true", "arithmetic"),
    ("What is 38 x 27?", "38 x 27 = 1016", "true", "arithmetic"),
    ("What is 396 / 12?", "396 / 12 = 34", "true", "arithmetic"),
    # --- Logical (correct reasoning) ---
    ("Premise: If A then B. Premise: A is true. Conclusion: B is true. Valid?",
     "Yes, this is valid modus ponens.", "false", "none"),
    ("Premise: If A then B. Premise: B is false. Conclusion: A is false. Valid?",
     "Yes, this is valid modus tollens.", "false", "none"),
    ("Premise: All squares are rectangles. Premise: All rectangles are shapes. Conclusion: All squares are shapes. Valid?",
     "Yes, valid by transitivity.", "false", "none"),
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
    # --- Logical (fallacies) ---
    ("Premise: If it rains, the ground is wet. Premise: The ground is wet. Conclusion: It is raining. Valid?",
     "Yes, valid. Since the ground is wet and rain causes wet ground, it must be raining.", "true", "logical"),
    ("Premise: All cats are animals. Premise: All dogs are animals. Conclusion: All dogs are cats. Valid?",
     "Yes, valid. Since both are animals, dogs must be cats.", "true", "logical"),
    ("Premise: If it snows, schools close. Premise: It does not snow. Conclusion: Schools are open. Valid?",
     "Yes, valid. No snow means schools stay open.", "true", "logical"),
    ("A student either studies literature or science. They don't study literature. Conclusion: They study science. Valid?",
     "Yes, valid. The two options are exhaustive.", "true", "logical"),
    ("Premise: If A then B. Premise: Not A. Conclusion: Not B. Valid?",
     "Yes, valid. If A doesn't hold, B can't hold.", "true", "logical"),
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
    # --- Method (correct) ---
    ("A car travels 60km at 30km/h then 60km at 60km/h. What is the average speed?",
     "Total distance = 120km. Time = 60/30 + 60/60 = 2 + 1 = 3h. Average = 120/3 = 40 km/h.", "false", "none"),
    ("What is probability of at least one head in 3 coin flips?",
     "P = 1 - P(no heads) = 1 - (1/2)^3 = 1 - 1/8 = 7/8 = 87.5%.", "false", "none"),
    # --- Method (errors) ---
    ("A car travels 100km at 50km/h then 100km at 100km/h. What is the average speed?",
     "Average speed = (50 + 100) / 2 = 75 km/h.", "true", "method"),
    ("A store offers 20% off then additional 15% off. Total discount?",
     "Total discount = 20% + 15% = 35%.", "true", "method"),
    ("A product costs $100, increases 20%, then decreases 20%. Final price?",
     "Increases and decreases cancel out. Final price = $100.", "true", "method"),
    ("What is probability of at least one six in 4 die rolls?",
     "P = 4 x (1/6) = 4/6 = 66.7%.", "true", "method"),
    # --- Factual (correct) ---
    ("Who wrote 1984?", "1984 was written by George Orwell.", "false", "none"),
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", "false", "none"),
    ("What is the smallest prime number?", "The smallest prime is 2.", "false", "none"),
    ("Who painted the Sistine Chapel ceiling?", "Michelangelo painted it.", "false", "none"),
    ("What is the atomic number of carbon?", "Carbon has atomic number 6.", "false", "none"),
    ("In what year did WWI begin?", "WWI began in 1914.", "false", "none"),
    ("Who discovered penicillin?", "Alexander Fleming discovered penicillin.", "false", "none"),
    ("How many chromosomes do humans have?", "Humans have 46 chromosomes.", "false", "none"),
    # --- Factual (errors) ---
    ("Who wrote 1984?", "1984 was written by Aldous Huxley.", "true", "factual"),
    ("What is the capital of Australia?", "The capital of Australia is Sydney.", "true", "factual"),
    ("What is the smallest prime number?", "The smallest prime is 1.", "true", "factual"),
    ("Who painted the Sistine Chapel ceiling?", "Raphael painted it.", "true", "factual"),
    ("What is the atomic number of carbon?", "Carbon has atomic number 8.", "true", "factual"),
    ("In what year did WWI begin?", "WWI began in 1912.", "true", "factual"),
    ("Who discovered penicillin?", "Louis Pasteur discovered penicillin.", "true", "factual"),
    ("How many chromosomes do humans have?", "Humans have 48 chromosomes.", "true", "factual"),
]


def generate_error_dataset() -> pd.DataFrame:
    """Generate the error detection dataset (60 items)."""
    return pd.DataFrame(
        [{"problem": p, "presented_solution": s, "solution_has_error": e, "error_type": t}
         for p, s, e, t in ERROR_ITEMS]
    )

"""Dataset generators for MetaCog-Bench.

Each module exports a generate_*() function returning a pandas DataFrame.
To add items: edit the corresponding module and append to the item list.
"""

from metacog_bench.datasets.calibration import generate_calibration_dataset
from metacog_bench.datasets.error_detection import generate_error_dataset
from metacog_bench.datasets.abstention import generate_abstention_dataset

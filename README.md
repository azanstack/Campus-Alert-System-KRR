# KRR-A42  Explainable Campus Safety Alert System
Student: Muhammad Azan Ali (17554)

## Run
    pip install pandas numpy
    python campus_alert.py      # rules, 14 tests, explanations, dataset run -> output/
    python experiments.py       # threshold sensitivity + baseline comparison

## IMPORTANT: dataset
The UCI Occupancy Detection files could not be downloaded where this was built (no internet).
To use the REAL data: download from https://archive.ics.uci.edu/dataset/357/occupancy+detection,
put datatest.txt (and/or datatraining.txt, datatest2.txt) in ./data/ and re-run both scripts.
Without them the program uses a clearly labelled SYNTHETIC STAND-IN with the same schema.
Then update the numbers in report Sections 7.3 / 7.5.2 / 7.5.3 (they come from output/*.json).
Door/badge/camera/zone columns are SIMULATED in every case.

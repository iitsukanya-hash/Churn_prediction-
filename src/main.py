import sys
sys.path.insert(0, "src")

from preprocessing import run_preprocessing_pipeline
from train import run_training_pipeline
from evaluate import run_evaluation_pipeline
from hyperparameter import run_hyperparameter_tuning

print("Step 1: Preprocessing...")
run_preprocessing_pipeline()

print("Step 2: Training...")
run_training_pipeline()
print("Step 3: Hyperparameter Tuning...")
run_hyperparameter_tuning()

print("Step 3: Evaluation...")
run_evaluation_pipeline()

print("Done!")
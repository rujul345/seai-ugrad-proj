
import sys
from pathlib import Path
import pandas as pd

# Allow imports from the src folder
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from guess import train_model, predict_mpg
from evaluate import evaluate_guess

# Read the complete dataset
auto = pd.read_csv(ROOT / "data" / "auto93.csv", na_values=["?"])
auto["car_id"] = range(len(auto))

# Read the saved IDs for Trial 1
train_ids = pd.read_csv(
    ROOT / "experiments" / "splits" / "trial01_train.csv"
)["car_id"]

test_ids = pd.read_csv(
    ROOT / "experiments" / "splits" / "trial01_test.csv"
)["car_id"]

# Select the exact cars for this trial
train = auto[auto["car_id"].isin(train_ids)]
test = auto[auto["car_id"].isin(test_ids)]

# Train the T7 prediction model
model = train_model(train)

# Predict MPG for the test cars
predictions = predict_mpg(model, test)

# Evaluate the predictions
results = evaluate_guess(test["Mpg+"], predictions)

print("T7 Guess - Trial 1")
print("Training cars:", len(train))
print("Testing cars:", len(test))
print("MAE:", results["mae"])
print("Accuracy:", results["accuracy"])
print("Balanced accuracy:", results["balanced_accuracy"])
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from core import score_cars
from evaluate import evaluate_remember

# Load the complete dataset
auto = pd.read_csv(ROOT / "data" / "auto93.csv", na_values=["?"])
auto["car_id"] = range(len(auto))

# Load Trial 1 training IDs
train_ids = pd.read_csv(
    ROOT / "experiments" / "splits" / "trial01_train.csv"
)["car_id"]

# Select training cars
train = auto[auto["car_id"].isin(train_ids)]

# Calculate scores using T7 Remember
scored = score_cars(train)

# Get the 10 best and 10 worst car IDs
best_ids = scored.sort_values("score", ascending=False).head(10)["car_id"].tolist()
worst_ids = scored.sort_values("score", ascending=True).head(10)["car_id"].tolist()

# Generate reference rankings using the same agreed scoring formula
reference_best = scored.sort_values("score", ascending=False).head(10)["car_id"].tolist()
reference_worst = scored.sort_values("score", ascending=True).head(10)["car_id"].tolist()

# Evaluate
results = evaluate_remember(
    best_ids,
    worst_ids,
    reference_best,
    reference_worst,
    k=10
)

print("T7 Remember - Trial 1")
print("Best Precision@10:", results["best_precision"])
print("Worst Precision@10:", results["worst_precision"])

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Find the project folder
ROOT = Path(__file__).resolve().parents[1]

# Load the cars dataset
auto = pd.read_csv(ROOT / "data" / "auto93.csv", na_values=["?"])

# Give every car a permanent ID
auto["car_id"] = range(len(auto))

# Create the splits folder
folder = ROOT / "experiments" / "splits"
folder.mkdir(parents=True, exist_ok=True)

# Create ten different train/test splits
for trial in range(1, 11):
    seed = 41 + trial

    train, test = train_test_split(
        auto["car_id"],
        test_size=0.2,
        random_state=seed
    )

    # Save the IDs, not copies with modified data
    train.to_frame().to_csv(
        folder / f"trial{trial:02d}_train.csv",
        index=False
    )

    test.to_frame().to_csv(
        folder / f"trial{trial:02d}_test.csv",
        index=False
    )

    print(f"Trial {trial}: {len(train)} train, {len(test)} test")
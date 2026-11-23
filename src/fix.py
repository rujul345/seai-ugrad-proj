# Suggest changes for unsuitable cars and find better alternatives

import pandas as pd
import flow


def fix_changes(car, reference, requirements=flow.REQUIREMENTS):
    # Find the smallest numerical changes needed to meet buyer requirements
    changes = []
    # Reuse flow.py to find which requirements the car fails
    for column in flow.failed_requirements(car, requirements):
        op, target = requirements[column]
        current = car[column]
        # Use training ranges so changes can be compared fairly
        spread = reference[column].max() - reference[column].min()
        if spread <= 0:
            raise ValueError(f"reference range for {column} must be positive")
        # This is change size, not actual repair cost or feasibility
        changes.append({
            "attribute": column,
            "current": float(current),
            "target": float(target),
            "change": float(target - current),
            "relative_change": float(abs(target - current) / spread),
        })
    return changes


def find_alternative(car, lot, reference, requirements=flow.REQUIREMENTS):
    # Find the closest existing car that passes all buyer requirements
    # Keep only cars that pass the requirements from flow.py
    eligible = lot.loc[lot.apply(
        lambda row: not flow.failed_requirements(row, requirements), axis=1
    )]
    # Return nothing if no available car meets the requirements
    if eligible.empty:
        return None

    # Compare the buyer goals using the training ranges
    goals = list(requirements)
    spans = reference[goals].max() - reference[goals].min()
    if (spans <= 0).any():
        raise ValueError("reference ranges for buyer goals must be positive")

    # Compare weight, acceleration, and MPG on the same scale
    distances = ((eligible[goals] - car[goals]).abs() / spans).sum(axis=1)
    # Return the eligible car with the smallest total difference
    return eligible.loc[distances.idxmin()]


def main():
    from sklearn.model_selection import train_test_split

    # Keep test cars separate from available training-car alternatives
    auto = pd.read_csv("data/auto93.csv")
    train, test = train_test_split(auto, test_size=0.2, random_state=42)
    # Pick the first unsuitable test car for a reproducible demonstration.
    unsuitable = test.loc[test.apply(
        lambda row: bool(flow.failed_requirements(row)), axis=1
    )]
    if unsuitable.empty:
        print("No unsuitable test cars found")
        return
    car = unsuitable.iloc[0]
    print("Original car:", car.to_dict())
    print("Minimum numerical changes:")
    for change in fix_changes(car, train):
        print(change)
    # Recommend an existing car that already passes the requirements
    alternative = find_alternative(car, train, train)
    print("Closest eligible training car:",
          alternative.to_dict() if alternative is not None else "none")


if __name__ == "__main__":
    main()

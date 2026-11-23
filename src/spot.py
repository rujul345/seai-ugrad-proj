# Find unusual car records and suspicious MPG claims

import pandas as pd
from guess import train_model, predict_mpg

# Car details used to check whether a record looks unusual
FEATURES = ["Clndrs", "Volume", "Model", "Lbs-", "Acc+"]


def unusual_cars(train, cars, cutoff=0.95):
    # Compare each car with typical cars in the training data
    if not 0 < cutoff < 1:
        raise ValueError("cutoff must be between 0 and 1")

    # Find the average value of each feature in the training cars
    center = train[FEATURES].mean()
    # Use standard deviation to put different units on the same scale
    spread = train[FEATURES].std().replace(0, 1)

    # A large standardized difference on any attribute is unusual
    train_scores = ((train[FEATURES] - center) / spread).abs().max(axis=1)
    # Score the cars we want to check using the same training averages
    scores = ((cars[FEATURES] - center) / spread).abs().max(axis=1)
    # At 0.95, the threshold is the 95th percentile of training scores
    threshold = train_scores.quantile(cutoff)

    # Keep the original car data and add results in new columns
    result = cars.copy()
    result["unusual_score"] = scores
    # True means the car is farther from typical values than the cutoff
    result["unusual"] = scores > threshold
    return result


def suspicious_mpg(train, cars, cutoff=0.95):
    # Reuse Guess to estimate MPG from the car's other attributes
    if not 0 < cutoff < 1:
        raise ValueError("cutoff must be between 0 and 1")

    # Train only on the reference cars, not on the cars being checked
    model = train_model(train)

    # Learn the normal size of prediction errors using training data only
    train_errors = abs(train["Mpg+"] - predict_mpg(model, train))
    # Use the chosen percentile of training errors as the warning limit
    threshold = train_errors.quantile(cutoff)

    # Flag reported MPG values that differ unusually far from predictions
    predicted = pd.Series(predict_mpg(model, cars), index=cars.index)
    # Compare each reported MPG with the model estimate; ignore error direction
    errors = (cars["Mpg+"] - predicted).abs()

    # Keep the original car data and add results in new columns
    result = cars.copy()
    result["predicted_mpg"] = predicted
    result["mpg_error"] = errors
    # A warning means the claim is unusual, not necessarily false
    result["suspicious_mpg"] = errors > threshold
    return result


def main():
    from sklearn.model_selection import train_test_split

    # Keep the test cars separate from the training reference
    auto = pd.read_csv("data/auto93.csv")
    train, test = train_test_split(auto, test_size=0.2, random_state=42)

    # Run both checks on the held-out cars
    unusual = unusual_cars(train, test)
    suspicious = suspicious_mpg(train, test)

    # Show the number of warnings and up to ten examples of each kind
    print("Unusual test cars:", int(unusual["unusual"].sum()))
    print(unusual.loc[unusual["unusual"], ["unusual_score"]].head(10))
    print("Suspicious MPG claims:", int(suspicious["suspicious_mpg"].sum()))
    print(suspicious.loc[suspicious["suspicious_mpg"],
                         ["Mpg+", "predicted_mpg", "mpg_error"]].head(10))


if __name__ == "__main__":
    main()

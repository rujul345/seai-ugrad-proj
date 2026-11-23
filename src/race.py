
import pandas as pd


# Weak baseline: predict the average MPG of all training cars
def weak_baseline(train, test):
    average = train["Mpg+"].mean()
    return [average] * len(test)


# Predict MPG using cars with the same cylinder count
def cylinder_baseline(train, test):
    averages = train.groupby("Clndrs")["Mpg+"].mean()
    predictions = []

    for _, car in test.iterrows():
        cylinders = car["Clndrs"]

        if cylinders in averages.index:
            predictions.append(averages[cylinders])
        else:
            predictions.append(train["Mpg+"].mean())

    return predictions


# Predict MPG using cars from the same model year
def year_baseline(train, test):
    averages = train.groupby("Model")["Mpg+"].mean()
    predictions = []

    for _, car in test.iterrows():
        year = car["Model"]

        if year in averages.index:
            predictions.append(averages[year])
        else:
            predictions.append(train["Mpg+"].mean())

    return predictions


# Calculate average absolute prediction error
def calculate_mae(actual, predicted):
    total_error = 0

    for real, prediction in zip(actual, predicted):
        total_error += abs(real - prediction)

    return total_error / len(actual)


# Compare each approach
def compare_models(train, test):
    actual = test["Mpg+"].tolist()

    weak = weak_baseline(train, test)
    cylinders = cylinder_baseline(train, test)
    years = year_baseline(train, test)

    print("Weak baseline MAE:",
          round(calculate_mae(actual, weak), 3))

    print("Cylinder baseline MAE:",
          round(calculate_mae(actual, cylinders), 3))

    print("Year baseline MAE:",
          round(calculate_mae(actual, years), 3))


def main():
    auto = pd.read_csv("data/auto93.csv")

    # Randomly shuffle the cars
    shuffled = auto.sample(frac=1, random_state=42)

    # Split into 80% training and 20% testing
    split = int(len(shuffled) * 0.8)

    train = shuffled.iloc[:split]
    test = shuffled.iloc[split:]

    compare_models(train, test)


if __name__ == "__main__":
    main()

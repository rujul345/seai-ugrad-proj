import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Train a model to predict MPG
def train_model(auto):
    X = auto[["Clndrs", "Volume", "Model", "Lbs-", "Acc+"]]
    y = auto["Mpg+"]

    model = LinearRegression()
    model.fit(X, y)

    return model


# Use the trained model to predict MPG
def predict_mpg(model, auto):
    X = auto[["Clndrs", "Volume", "Model", "Lbs-", "Acc+"]]

    return model.predict(X)


if __name__ == "__main__":

    # Read in the cars dataset
    auto = pd.read_csv("data/auto93.csv")

    # Split the dataset into 80% training and 20% testing
    train, test = train_test_split(auto, test_size=0.2, random_state=42)

    # Train the model using only the training data
    model = train_model(train)

    # Predict the MPG for the test cars
    predictions = predict_mpg(model, test)

    # Calculate the average prediction error
    error = mean_absolute_error(test["Mpg+"], predictions)

    print("Mean Absolute Error:", error)

    # Compare the first 10 predictions with their actual MPG
    print("\nActual MPG vs Predicted MPG:")

    for actual, predicted in zip(test["Mpg+"].iloc[:10], predictions[:10]):
        print("Actual:", actual, "Predicted:", round(predicted, 2))

    # Predict which cars will get at least 30 MPG
    predicted_good = predictions >= 30

    # Check which cars actually get at least 30 MPG
    actual_good = test["Mpg+"] >= 30

    # Calculate how often our predictions are correct
    accuracy = (predicted_good == actual_good).mean()

    print("\nAccuracy for 30 MPG requirement:", accuracy)
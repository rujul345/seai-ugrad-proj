import sys
sys.path.append("src")

import pandas as pd
from sklearn.model_selection import train_test_split
from guess import train_model, predict_mpg

def test_guess():
    auto = pd.read_csv("data/auto93.csv")
    train, test = train_test_split(auto, test_size=0.2, random_state=42)

    model = train_model(train)
    predictions = predict_mpg(model, test)

    # Make sure we predict MPG for all test cars
    assert len(predictions) == len(test)

    # Make sure none of the predictions are missing
    assert pd.notna(predictions).all()

    # Make sure the predictions can be checked against 30 MPG
    predicted_good = predictions >= 30
    assert len(predicted_good) == len(test)
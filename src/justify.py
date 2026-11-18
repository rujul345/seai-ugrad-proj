import blame
import core
import flow
import pandas as pd

# A car is a good buy if it scores better than at least half the lot
GOOD_BUY = 0.5


# Verdict: rank this car's score against every other car (reuses core.py)
def verdict(auto, i):
    scores = core.score_cars(auto)["score"]
    beaten = (scores < scores.iloc[i]).mean()

    if beaten >= GOOD_BUY:
        return "good buy", beaten
    return "bad buy", beaten


# Which of the buyer's requirements this car fails, with the numbers (reuses flow.py)
def wrong_for_buyer(car):
    lines = []

    for column in flow.failed_requirements(car):
        op, limit = flow.REQUIREMENTS[column]
        lines.append(f"{column} needs {op} {limit}, this car has {car[column]}")

    return lines


# Is this car on the side of a build fact that blame found in bad cars?
def on_bad_side(auto, car, fact, gap):
    if fact == "origin":
        high = car["origin"] == 1
    else:
        high = car[fact] > auto[fact].median()

    # A positive gap means bad cars are high on this fact
    if gap > 0:
        return high
    return not high


# Explain each problem the car has using blame's findings (reuses blame.py)
def why(auto, car):
    explanations = []

    for problem, goal in blame.PROBLEMS.items():
        # Only explain problems this car actually has
        if goal not in flow.failed_requirements(car):
            continue

        traits = []
        for _, row in blame.blame(auto, problem).iterrows():
            # Keep the meaningful bad traits that this car has
            if row["size"] > blame.THRESHOLD and on_bad_side(auto, car, row["fact"], row["gap"]):
                high, low = blame.WORDS[row["fact"]]
                traits.append(high if row["gap"] > 0 else low)

        explanations.append(f"{problem} because: " + ", ".join(traits))

    return explanations


def main():
    auto = pd.read_csv("data/auto93.csv")
    scores = core.score_cars(auto)["score"]

    # Justify the best car, the worst car, and one in the middle
    picks = [scores.idxmax(), scores.idxmin(), (scores - scores.median()).abs().idxmin()]

    for i in picks:
        car = auto.iloc[i]
        label, beaten = verdict(auto, i)

        print(f"Car {i}: {car['Model']} model, {car['Clndrs']} cyl, {car['Volume']} volume")
        print(f"  Verdict: {label} (scores better than {beaten:.0%} of cars)")

        for line in wrong_for_buyer(car) + why(auto, car):
            print("  -", line)
        print()


if __name__ == "__main__":
    main()

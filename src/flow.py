import core
import certify
import pandas as pd

# The buyer's requirements: a car must meet all of these to be bought
REQUIREMENTS = {
    "Mpg+": (">=", 30),    # same 30 MPG line used in guess.py
    "Lbs-": ("<=", 3000),
    "Acc+": (">=", 15),
}

# Put the cars in a random arrival order
def arrival_order(auto, seed=1):
    # The csv is sorted by MPG, so shuffle it to act like real arrivals
    return auto.sample(frac=1, random_state=seed).reset_index(drop=True)


# Check one car against the buyer's requirements
def failed_requirements(car, requirements=REQUIREMENTS):
    failed = []

    for column, (op, limit) in requirements.items():
        if op == ">=" and car[column] < limit:
            failed.append(column)
        elif op == "<=" and car[column] > limit:
            failed.append(column)

    return failed


# Decide on the newest car (last row of lot) using only the cars that arrived before it
def decide(lot, warmup=20, top=0.25):
    # Watch the first few contenders before buying anything
    if len(lot) <= warmup:
        return "watch"

    # Score the newest car against everything seen so far (reuses core.py)
    scores = core.score_cars(lot)["score"]
    newest = scores.iloc[-1]
    earlier = scores.iloc[:-1]

    # Buy if the newest car beats most of the cars seen so far
    beaten = (earlier < newest).mean()

    if beaten >= 1 - top:
        return "buy"
    return "pass"


# Stream every car through the yard, one at a time
def flow(auto, requirements=REQUIREMENTS, warmup=20, top=0.25):
    stream = arrival_order(auto)
    decisions = []
    reasons = []
    contenders = []  # positions of earlier cars that met the requirements
    for i in range(len(stream)):
        car = stream.iloc[i]
        # Reject straight away if the car fails the buyer's requirements
        failed = failed_requirements(car, requirements)
        if failed:
            decisions.append("reject")
            reasons.append(", ".join(failed))
        else:
            # Only compare against earlier cars that also met the requirements
            contenders.append(i)
            decisions.append(decide(stream.iloc[contenders], warmup, top))
            reasons.append("")

    stream["decision"] = decisions
    stream["failed"] = reasons
    return stream


def main():
    auto = pd.read_csv("data/auto93.csv")
    stream = flow(auto)
    # Show the first cars as they arrive
    print("First 10 cars to arrive:")
    print(stream[["Clndrs", "Model", "Lbs-", "Acc+", "Mpg+", "decision", "failed"]].head(10))
    # Count each kind of decision
    print("\nDecisions over all", len(stream), "cars:")
    print(stream["decision"].value_counts().to_string())
    # Check after the fact that the bought cars really score higher (reuses certify.py)
    print("\nCertify: newer = bought on the spot, older = every other car")
    certify_bought(stream)

# Reuse certify's compare_groups to compare bought cars against the rest
def certify_bought(stream):
    # compare_groups splits cars on "Model" at the median, so relabel Model:
    # bought cars become 1 ("newer") and every other car becomes 0 ("older").
    # This works while fewer than half the cars are bought, so the median is 0.
    relabeled = stream.copy()
    relabeled["Model"] = (relabeled["decision"] == "buy").astype(int)

    return certify.compare_groups(relabeled)

if __name__ == "__main__":
    main()

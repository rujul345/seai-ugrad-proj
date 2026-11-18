import core
import flow
import pandas as pd

# Build facts: the parts of a car a buyer could blame
BUILD = ["Clndrs", "Volume", "Model", "origin"]

# The two problems the customer asks about, and the goal each one fails in flow.py
PROBLEMS = {"thirsty": "Mpg+", "slow": "Acc+"}

# The good side of each problem, for describing the good cars
GOOD_NAMES = {"thirsty": "fuel-efficient", "slow": "fast"}

# How to say a fact is high or low, in buyer words
WORDS = {
    "Clndrs": ("more cylinders", "fewer cylinders"),
    "Volume": ("bigger engines", "smaller engines"),
    "Model": ("newer models", "older models"),
    "origin": ("built in the US", "built outside the US"),
}

# Same line certify.py uses for a meaningful difference
THRESHOLD = 0.05


# Split cars into bad and good on one goal, using flow's requirements
def split_on_goal(auto, goal):
    failed = auto.apply(lambda car: goal in flow.failed_requirements(car), axis=1)
    return auto[failed], auto[~failed]


# How much higher one build fact is in the bad cars than in the good cars
def fact_gap(auto, bad, good, fact):
    if fact == "origin":
        # origin is a category, so compare the share of US-built cars instead
        scaled = (auto["origin"] == 1).astype(int)
    else:
        # Scale the fact between 0 and 1 so facts can be compared (reuses core.py)
        scaled = core.normalize(auto[fact])

    return scaled[bad.index].mean() - scaled[good.index].mean()


# Rank the build facts by how strongly they separate bad cars from good cars
def blame(auto, problem):
    bad, good = split_on_goal(auto, PROBLEMS[problem])

    rows = []
    for fact in BUILD:
        gap = fact_gap(auto, bad, good, fact)
        rows.append({"fact": fact, "gap": gap, "size": abs(gap)})

    # Biggest difference first
    table = pd.DataFrame(rows)
    return table.sort_values("size", ascending=False).reset_index(drop=True)


# Turn the blame table into reasons for the bad cars and for the good cars
def reasons(table):
    bad_reasons = []
    good_reasons = []

    for _, row in table.iterrows():
        # Skip facts that barely differ between bad and good cars
        if row["size"] <= THRESHOLD:
            continue

        high, low = WORDS[row["fact"]]

        if row["gap"] > 0:
            bad_reasons.append(high)
            good_reasons.append(low)
        else:
            bad_reasons.append(low)
            good_reasons.append(high)

    return bad_reasons, good_reasons


def main():
    auto = pd.read_csv("data/auto93.csv")

    for problem in PROBLEMS:
        bad, good = split_on_goal(auto, PROBLEMS[problem])
        table = blame(auto, problem)

        print(f"{problem} cars ({len(bad)}) vs {GOOD_NAMES[problem]} cars ({len(good)}):")
        print(table[["fact", "gap"]].round(3).to_string(index=False))

        bad_reasons, good_reasons = reasons(table)
        print(f"Why the bad cars are {problem}:", ", ".join(bad_reasons))
        print(f"Why the good cars are {GOOD_NAMES[problem]}:", ", ".join(good_reasons))
        print()


if __name__ == "__main__":
    main()

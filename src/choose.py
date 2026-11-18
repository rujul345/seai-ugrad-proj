"""Choose strong and weak cars with a limited evaluation budget."""

import pandas as pd
import core
import flow


def choose(auto, budget=20, seed=1, reference=None):
    """Return the best and worst evaluated cars, plus the evaluated sample.

    Reference is a training DataFrame used only to fix scoring ranges.
    """
    if not 1 <= budget <= len(auto):
        raise ValueError("budget must be between 1 and the number of cars")
    if reference is None:
        raise ValueError("provide training data as the scoring reference")

    # Inspect only the first 'budget' cars in a reproducible random arrival order.
    sample = flow.arrival_order(auto, seed).head(budget).copy()
    sample = core.score_cars(sample, reference=reference)
    best = sample.loc[sample["score"].idxmax()]
    worst = sample.loc[sample["score"].idxmin()]
    return best, worst, sample


def evaluate(auto, budget=20, seed=1, reference=None):
    """Measure quality against the entire evaluation set (after choosing)."""
    best, worst, sample = choose(auto, budget, seed, reference)
    full = core.score_cars(auto, reference=reference)
    return {
        "budget": budget,
        "evaluated": len(sample),
        "best_percentile": float((full["score"] <= best["score"]).mean()),
        "worst_percentile": float((full["score"] >= worst["score"]).mean()),
        "best_regret": float(full["score"].max() - best["score"]),
        "worst_regret": float(worst["score"] - full["score"].min()),
    }


def main():
    from sklearn.model_selection import train_test_split

    auto = pd.read_csv("data/auto93.csv")
    train, test = train_test_split(auto, test_size=0.2, random_state=42)
    for budget in (5, 10, 20):
        print(evaluate(test, budget=budget, reference=train))


if __name__ == "__main__":
    main()

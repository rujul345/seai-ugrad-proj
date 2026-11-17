import pandas as pd

if __name__ == "__main__":
    auto=pd.read_csv("data/auto93.csv")
    print(auto.head())
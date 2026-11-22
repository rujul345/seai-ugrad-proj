# Shared Evaluation Specification

All seven treatments (T1-T7) use the same input/output contracts.

## Data Format

All car datasets passed to treatment implementations must be
plain Python lists of dictionaries.

Each dictionary represents one car.

Example:

train = [
    {
        "car_id": 0,
        "Clndrs": 8,
        "Volume": 307,
        "HpX": 130,
        "Model": 70,
        "origin": 1,
        "Lbs-": 3504,
        "Acc+": 12.0,
        "Mpg+": 20
    }
]

Each treatment may convert this data into its own internal representation using the libraries allowed for that treatment.

T1/T2: Python standard library only.
T3/T4: Python and scikit-learn.
T5/T6: Python and ezr.
T7: Human implementation with adapters where necessary.

Every treatment must return the specified outputs using plain Python types.

The evaluation framework itself may use pandas, NumPy, and scikit-learn.

Test answers must not be included in inputs where the skill is required to predict or discover them.
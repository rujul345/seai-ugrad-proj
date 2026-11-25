from fix_cases import make_fix_cases, check_fix


def test_fix_cases():
    data = make_fix_cases(1)

    assert len(data["train"]) == 318
    assert len(data["cases"]) == 10

    case = data["cases"][0]

    # Check the standardized input format
    assert case["target"] == {
        "Mpg+": 30,
        "Lbs-": 3000
    }

    assert isinstance(case["allowed_changes"], dict)

    # A valid output with no modifications
    result = {
        "changes": {},
        "alternative_id": None
    }

    measurements = check_fix(data, case, result)

    assert measurements["change_cost"] == 0
    assert measurements["has_changes"] is False
    assert measurements["alternative_valid"] is False


def test_fix_alternative():
    data = make_fix_cases(1)
    case = data["cases"][0]

    # Find a real training car that meets both targets
    eligible = [
        car for car in data["train"]
        if car["Mpg+"] >= 30 and car["Lbs-"] <= 3000
    ]

    assert len(eligible) > 0

    alternative = eligible[0]

    result = {
        "changes": {},
        "alternative_id": alternative["car_id"]
    }

    measurements = check_fix(data, case, result)

    assert measurements["alternative_valid"] is True
    assert measurements["target_met_by_alternative"] == 1
    assert measurements["change_cost"] == 0
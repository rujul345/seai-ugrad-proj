from data_utils import load_split, to_records


def test_data_format():
    train, test = load_split(1)

    train_input = to_records(train)
    test_input = to_records(
        test.drop(columns=["Mpg+"])
    )

    # Training and test sets have the expected sizes
    assert len(train_input) == 318
    assert len(test_input) == 80

    # Every car is a dictionary
    assert isinstance(train_input[0], dict)
    assert isinstance(test_input[0], dict)

    # Training data has actual MPG
    assert "Mpg+" in train_input[0]

    # Test data does not reveal MPG
    assert "Mpg+" not in test_input[0]

    # Every car has an ID
    assert "car_id" in train_input[0]
    assert "car_id" in test_input[0]
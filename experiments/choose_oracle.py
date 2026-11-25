class ChooseOracle:
    def __init__(self, cars, budget=10):
        self.cars = {
            int(car["car_id"]): car
            for car in cars
        }
        self.budget = budget
        self.inspected_ids = []

    def __call__(self, car_id):
        car_id = int(car_id)

        if car_id not in self.cars:
            raise ValueError("Unknown car ID")

        if car_id not in self.inspected_ids:
            if len(self.inspected_ids) >= self.budget:
                raise ValueError("Inspection budget exceeded")
            self.inspected_ids.append(car_id)

        car = self.cars[car_id]

        return {
            "Lbs-": car["Lbs-"],
            "Acc+": car["Acc+"],
            "Mpg+": car["Mpg+"]
        }
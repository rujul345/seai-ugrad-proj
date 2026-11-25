from math import isfinite, log
from statistics import median


def spot(train, test):
    """Score measurement and MPG anomalies using comparable training cars."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    # Distance scales and minimum residual scales use the transformed units.
    distance_scales = (1.5, 0.30, 3.0, 0.22, 0.20, 7.0)
    residual_floors = (0.75, 0.09, 1.5, 0.075, 0.085, 3.0)

    def measurements(car):
        values = tuple(car[column] for column in columns)
        if any(value is None or not isfinite(value) or value <= 0 for value in values):
            return None
        cylinders, volume, year, weight, acceleration, mpg = values
        if cylinders % 1 or year % 1 or car["origin"] not in (1, 2, 3):
            return None
        return cylinders, log(volume), year, log(weight), log(acceleration), mpg

    rows = []
    for car in train:
        values = measurements(car)
        if values is not None:
            rows.append((car["car_id"], car["origin"], values))

    def score(car_id, origin, values):
        if values is None:
            return 20.0

        peers = []
        for peer_id, peer_origin, peer_values in rows:
            if peer_id == car_id:
                continue
            offsets = tuple(
                ((value - other) / scale) ** 2
                for value, other, scale in zip(values, peer_values, distance_scales)
            )
            peers.append((offsets, 0.7 * (origin != peer_origin), peer_values))

        if not peers:
            return 0.0

        strongest = 0.0
        for index, (value, floor) in enumerate(zip(values, residual_floors)):
            # Exclude the measurement being checked from the peer comparison.
            nearest = sorted(
                peers,
                key=lambda peer: peer[1] + sum(
                    offset for j, offset in enumerate(peer[0]) if j != index
                ),
            )[:15]
            nearby = [peer[2][index] for peer in nearest]
            center = median(nearby)
            spread = 1.4826 * median(abs(other - center) for other in nearby)
            residual = abs(value - center) / max(floor, spread)

            observed = [peer[2][index] for peer in peers]
            outside = max(0.0, min(observed) - value, value - max(observed))
            strongest = max(strongest, residual, outside / floor)

        return float(strongest)

    # Calibrate on training cars scored without using their own measurements.
    baseline = sorted(score(car_id, origin, values) for car_id, origin, values in rows)
    threshold = 3.0
    if len(baseline) >= 20:
        upper_tail = baseline[(len(baseline) - 1) * 95 // 100]
        threshold = max(threshold, upper_tail)

    scores = []
    flags = []
    for car in test:
        values = measurements(car)
        result = score(car["car_id"], car["origin"], values)
        if values is None:
            result = max(result, threshold + 1.0)
        scores.append(result)
        flags.append(result > threshold)

    return {"scores": scores, "flags": flags}

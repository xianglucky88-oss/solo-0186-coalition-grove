"""Exact empirical conditioning with superset-summed support and score mass."""
from .matcher import matching_mask
from .transforms import superset_sum


def values(model, target, rows, budget):
    width, size = len(target), 1 << len(target)
    mass = [0] * size
    weighted = [0] * size
    predictions = {}
    for row, probability in rows:
        mask = matching_mask(row.values, target)
        if row.values not in predictions:
            predictions[row.values] = budget.score(model, row.values)
        mass[mask] += probability
        weighted[mask] += probability * predictions[row.values]
    mass = superset_sum(mass, width)
    weighted = superset_sum(weighted, width)
    for mask, (coverage, score) in enumerate(zip(mass, weighted)):
        if coverage:
            yield score / coverage, coverage
        elif mask == size - 1:
            yield budget.score(model, target), 0
        else:
            yield None, 0

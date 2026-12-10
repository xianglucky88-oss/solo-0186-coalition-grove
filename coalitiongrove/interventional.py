"""Replacement semantics preserve the joint distribution of hidden features."""
from .coalitions import masks


def values(model, target, rows, budget):
    predictions = {}
    for mask in masks(len(target)):
        score = 0
        for row, probability in rows:
            hybrid = tuple(value if mask & (1 << i) else row.values[i] for i, value in enumerate(target))
            if hybrid not in predictions:
                predictions[hybrid] = budget.score(model, hybrid)
            score += probability * predictions[hybrid]
        yield score, 1

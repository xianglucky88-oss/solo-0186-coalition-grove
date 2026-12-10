"""Centralized exact reference for named batches of empirical conditional games."""
from dataclasses import dataclass
from fractions import Fraction

from .budget import Budget


@dataclass(frozen=True)
class SampleReference:
    key: str
    prediction: Fraction
    values: tuple
    support_mass: tuple
    score_mass: tuple


@dataclass(frozen=True)
class BatchReference:
    samples: tuple
    total_weight: Fraction
    predictions: int


def _sample(key, target, prediction, background_scores, selections):
    support_mass, score_mass = [], []
    for indices in selections:
        mass = weighted = Fraction(0)
        for vector, weight, weighted_score in background_scores:
            if all(vector[i] == target[i] for i in indices):
                mass += weight
                weighted += weighted_score
        support_mass.append(mass)
        score_mass.append(weighted)
    values = [score / mass if mass else None for mass, score in zip(support_mass, score_mass)]
    if not support_mass[-1]:
        values[-1] = prediction
    return SampleReference(key, prediction, tuple(values), tuple(support_mass), tuple(score_mass))


def conditional_batch_reference(model, samples, background, *, max_predictions=100000):
    """Evaluate (sample key, feature vector) pairs in order against one full background.

    The direct mask-by-mask scan deliberately has no dependency on the production
    conditional table transform. The prediction budget covers distinct vectors
    across the batch, including positive-weight background rows.
    """
    if model.schema != background.schema:
        raise ValueError('model/reference schema mismatch')
    budget = Budget(max_predictions)
    queries = {}
    for key, vector in samples:
        if not isinstance(key, str) or not key or key in queries:
            raise ValueError('sample keys must be distinct nonempty strings')
        queries[key] = model.schema.normalize(vector)
    total = sum((row.weight for row in background.rows), Fraction(0))
    if not queries:
        return BatchReference((), total, budget.used)

    predictions = {}

    def score(vector):
        if vector not in predictions:
            predictions[vector] = budget.score(model, vector)
        return predictions[vector]

    background_scores = tuple(
        (row.values, row.weight, row.weight * score(row.values))
        for row in background.rows if row.weight > 0
    )
    width = len(model.schema.names)
    selections = tuple(tuple(i for i in range(width) if mask & (1 << i))
                       for mask in range(1 << width))
    results = tuple(_sample(key, target, score(target), background_scores, selections)
                    for key, target in queries.items())
    return BatchReference(results, total, budget.used)

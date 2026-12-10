"""Find the smallest reference-supported replacement achieving a target score."""
from dataclasses import dataclass
from .budget import Budget
from .coalitions import masks
from .reference import support


@dataclass(frozen=True)
class Change:
    feature_count: int
    donor: str
    mask: int
    prediction: object
    values: tuple


def best_change(model, instance, background, threshold, max_predictions=100000):
    if model.schema != background.schema:
        raise ValueError('model/reference schema mismatch')
    values = model.schema.normalize(instance)
    budget = Budget(max_predictions)
    rows = support(background)
    predictions = {}
    for mask in sorted(masks(len(values)), key=lambda x: (x.bit_count(), x)):
        for row, _ in sorted(rows, key=lambda entry: entry[0].key):
            changed = tuple(row.values[i] if mask & 1 << i else x for i, x in enumerate(values))
            if changed not in predictions:
                predictions[changed] = budget.score(model, changed)
            score = predictions[changed]
            if score >= threshold:
                return Change(mask.bit_count(), row.key, mask, score, changed)
    return None
